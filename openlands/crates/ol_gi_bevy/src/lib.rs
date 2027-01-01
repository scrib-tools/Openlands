//! Dynamic probe GI on the raster path (`docs/specs/gi.md`, `lighting-v2.md` Stage 3).
//!
//! Supports both static fitted interior grids ([`GiVolume`]) and camera-following toroidal
//! multi-cascade open-world grids ([`GiCascades`]) through one unified GPU pipeline, stacked
//! irradiance/visibility atlases, and per-probe relocation/backface-classification state buffer.
//!
//! Each frame a budget of probes is re-traced with hardware ray queries through Bevy Solari's
//! ray-tracing scene (`RaytracingScenePlugin` only: no `SolariLightingPlugin`, the renderer stays
//! forward): hits are shaded with our light list (sun with a shadow ray, point and spot lights
//! with a visibility ray, Bevy's units and falloff: `ol_gi::GiLight`), emissive and last frame's
//! probes (second bounce); misses read the sky environment map. Results blend into DDGI's
//! octahedral irradiance (rgb + directional sky visibility in alpha) and visibility atlases,
//! which vendored `bevy_pbr` samples per pixel (`GiProbeVolumeView`, `gi_probes.wesl`).
//!
//! GPU timer: `render/gi/probe_update/elapsed_gpu` (Bevy's `RenderDiagnosticsPlugin`, added by
//! the app); [`GiPlugin`] logs it once per second (`gi: probe_update ...`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use bevy_app::{App, Plugin, Update};
use bevy_asset::embedded_asset;
use bevy_camera::CameraMainTextureUsages;
use bevy_diagnostic::{DiagnosticPath, DiagnosticsStore};
use bevy_ecs::prelude::*;
use bevy_math::{DVec3, UVec3};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology};
use bevy_render::render_resource::TextureUsages;
use bevy_render::renderer::RenderDevice;
use bevy_render::RenderApp;
use bevy_shader::load_shader_library;
use bevy_solari::scene::RaytracingScenePlugin;
use bevy_solari::SolariPlugins;
use bevy_time::{Real, Time};
use bevy_transform::components::Transform;
use ol_gi::{CascadeDesc, GiSettings, DEFAULT_CASCADE_DIMS, DEFAULT_CASCADE_SPACINGS, MAX_CASCADES};
use ol_tunables_bevy::TunablesAppExt;

mod gather;
#[cfg(test)]
mod gather_tests;
mod reflections;
mod render;
pub mod tunables;
mod world_cache;

pub use bevy_solari::scene::RaytracingMesh3d;
pub use ol_gi;
/// Per-mesh flag: GI hits on it take no emission (`ol_sky_bevy` traces it with an emission-free material copy).
pub use ol_sky_bevy::GiSkipEmissive;
pub use tunables::{
    BLAS_MAX_BUILDS_PER_FRAME, CASCADES_AMBIENT_SCALE, CASCADES_ENABLED, CASCADES_HYSTERESIS, CASCADES_INTENSITY,
    CASCADES_PROBES_PER_FRAME, CASCADES_RAYS, CASCADES_SWITCH, DEBUG_VIEW, GATHER_BLUR_PASSES, GATHER_CACHE_BOUNCE,
    GATHER_DIRECTIONAL, GATHER_ENABLED, GATHER_HISTORY_FRAMES, GATHER_PROBE_RAYS, GATHER_RESOLUTION, GATHER_SPECK_GUARD,
    GATHER_SWITCH, GATHER_WORLD_CACHE, REFLECTIONS_ENABLED, REFLECTIONS_SWITCH, RELOCATION_ENABLED, TUNABLES,
};

/// Live GI-only debug view packed into `GiProbeVolumeUniform.counts.w` (`gi_probes.wesl`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum GiDebugView {
    #[default]
    Off = 0,
    Irradiance = 1,
    Diffuse = 2,
    SkyVis = 3,
    /// Heat-map visualization of accumulated gather temporal history length (`moments.z / history_frames`).
    History = 4,
    /// Primary ray against Solari's TLAS vs `depth_prepass` (magenta highlights RT proxy mismatches).
    TracedMismatch = 5,
    /// Progressive 1-spp multi-bounce Lambertian path-traced ground truth in `irradiance / pi` units.
    Reference = 6,
}

impl GiDebugView {
    #[must_use]
    pub fn from_choice(s: &str) -> Self {
        match s {
            "irradiance" => Self::Irradiance,
            "diffuse" => Self::Diffuse,
            "sky_vis" => Self::SkyVis,
            "history" => Self::History,
            "traced_mismatch" => Self::TracedMismatch,
            "reference" => Self::Reference,
            _ => Self::Off,
        }
    }
}

/// Whether this GPU can run the GI (Solari's required ray-query and binding-array features).
/// Set at plugin `finish`; false: the system is absent.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GiSupport(pub bool);

/// The final gather's live settings (`gi.gather.*`, `docs/specs/gi-final-gather.md`).
#[allow(clippy::struct_excessive_bools)] // one per switch
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherSettings {
    pub enabled: bool,
    /// View pixels per ray, along one side.
    pub pixels_per_ray: u32,
    /// The hit adds secondary bounces (from `world_cache` when on, else DDGI probes).
    pub cache_bounce: bool,
    /// A hit asks one probe by a ray to it, the probes' own hits too (used only when `world_cache` is off).
    pub probe_rays: bool,
    /// Spatial-hash world-space radiance cache at gather hits instead of DDGI probes.
    pub world_cache: bool,
    /// L1 Zonal Harmonics directional gather for full-resolution normal-map indirect relief.
    pub directional: bool,
    /// Lone bright cells held down, newly seen surfaces blurred wider.
    pub speck_guard: bool,
    pub history_frames: u32,
    pub blur_passes: u32,
}

/// `gi.gather.resolution`'s choice as view pixels per ray, along one side.
fn pixels_per_ray(choice: &str) -> u32 {
    match choice {
        "1/2" => 2,
        "1/4" => 4,
        _ => 3,
    }
}

impl GatherSettings {
    pub(crate) fn asks_probes(self) -> bool {
        self.enabled && self.probe_rays && !self.world_cache
    }
}

impl Default for GatherSettings {
    fn default() -> Self {
        Self {
            enabled: GATHER_ENABLED.default_value(),
            pixels_per_ray: pixels_per_ray(GATHER_RESOLUTION.default_value()),
            cache_bounce: GATHER_CACHE_BOUNCE.default_value(),
            probe_rays: GATHER_PROBE_RAYS.default_value(),
            world_cache: GATHER_WORLD_CACHE.default_value(),
            directional: GATHER_DIRECTIONAL.default_value(),
            speck_guard: GATHER_SPECK_GUARD.default_value(),
            history_frames: u32::try_from(GATHER_HISTORY_FRAMES.default_value()).unwrap_or(32),
            blur_passes: u32::try_from(GATHER_BLUR_PASSES.default_value()).unwrap_or(4),
        }
    }
}

/// On a camera whose normal prepass only the gather wants.
#[derive(Component)]
struct GatherNormals;

/// The gather and glossy reflections read the normal prepass: ask for it on the GI's cameras while either is on.
#[allow(clippy::type_complexity)]
fn gather_normals(
    mut commands: Commands,
    support: Res<GiSupport>,
    config: Res<GiRuntimeConfig>,
    volumes: Query<(), AnyGi>,
    mut views: Query<(Entity, &mut ol_sky_bevy::ViewPrepassBase, Has<GatherNormals>), With<ol_sky_bevy::RenderPathCamera>>,
) {
    let wanted = support.0 && (config.gather.enabled || config.reflections_enabled) && !volumes.is_empty();
    for (entity, mut base, ours) in &mut views {
        if wanted && !base.normal {
            base.normal = true;
            commands.entity(entity).insert(GatherNormals);
        } else if !wanted && ours {
            base.normal = false;
            commands.entity(entity).remove::<GatherNormals>();
        }
    }
}

/// Ensures `COPY_SRC` on `CameraMainTextureUsages` for GI cameras while glossy reflections are on
/// so `reflections::copy_history` can copy the pre-tonemap HDR color into `prev_hdr`.
fn reflections_camera_usages(
    mut commands: Commands,
    support: Res<GiSupport>,
    config: Res<GiRuntimeConfig>,
    volumes: Query<(), AnyGi>,
    mut views: Query<(Entity, Option<&mut CameraMainTextureUsages>), With<ol_sky_bevy::RenderPathCamera>>,
) {
    if !support.0 || !config.reflections_enabled || volumes.is_empty() {
        return;
    }
    for (entity, usages) in &mut views {
        match usages {
            Some(mut u) => {
                if !u.0.contains(TextureUsages::COPY_SRC) {
                    u.0 |= TextureUsages::COPY_SRC;
                }
            }
            None => {
                commands.entity(entity).insert(CameraMainTextureUsages::default().with(TextureUsages::COPY_SRC));
            }
        }
    }
}

/// Live runtime settings bound from [`TUNABLES`] (`gi.cascades.*`, `gi.relocation.enabled`, `gi.debug`).
#[derive(Resource, Clone, Copy, Debug)]
pub struct GiRuntimeConfig {
    pub cascades_enabled: bool,
    pub relocation_enabled: bool,
    pub cascades_probes_per_frame: u32,
    pub cascades_rays: u32,
    pub cascades_hysteresis: f32,
    pub cascades_intensity: f32,
    pub cascades_ambient_scale: f32,
    pub blas_max_builds_per_frame: usize,
    pub debug_view: GiDebugView,
    pub gather: GatherSettings,
    pub reflections_enabled: bool,
}

impl Default for GiRuntimeConfig {
    fn default() -> Self {
        Self {
            cascades_enabled: CASCADES_ENABLED.default_value(),
            relocation_enabled: RELOCATION_ENABLED.default_value(),
            cascades_probes_per_frame: u32::try_from(CASCADES_PROBES_PER_FRAME.default_value()).unwrap_or(512),
            cascades_rays: u32::try_from(CASCADES_RAYS.default_value()).unwrap_or(64),
            cascades_hysteresis: CASCADES_HYSTERESIS.default_value(),
            cascades_intensity: CASCADES_INTENSITY.default_value(),
            cascades_ambient_scale: CASCADES_AMBIENT_SCALE.default_value(),
            blas_max_builds_per_frame: usize::try_from(BLAS_MAX_BUILDS_PER_FRAME.default_value()).unwrap_or(16),
            debug_view: GiDebugView::from_choice(DEBUG_VIEW.default_value()),
            gather: GatherSettings::default(),
            reflections_enabled: REFLECTIONS_ENABLED.default_value(),
        }
    }
}

/// World-space coordinates (m, f64) of render-space `(0, 0, 0)` (the active floating-origin
/// cell's corner). Hosts with a floating origin update this each frame so toroidal cascades
/// stay locked to the world across origin rebases with zero history resets.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct GiWorldOrigin(pub DVec3);

/// Shared by both worlds: upper-hemisphere sky visibility `[0, 1]` at the camera position from
/// exterior DDGI cascades (`NaN` when exterior cascades are absent or not yet read back).
/// Used by [`sync_camera_sky_share`] for zero-raycast indoor exposure adaptation.
#[derive(Resource, Clone)]
pub struct GiCameraSkyVis(pub Arc<AtomicU32>);

impl Default for GiCameraSkyVis {
    fn default() -> Self {
        Self(Arc::new(AtomicU32::new(f32::NAN.to_bits())))
    }
}

impl GiCameraSkyVis {
    /// Returns the latest finite sky visibility in `[0, 1]`, or `None` while unavailable.
    #[must_use]
    pub fn get(&self) -> Option<f32> {
        let v = f32::from_bits(self.0.load(Ordering::Relaxed));
        v.is_finite().then_some(v.clamp(0.0, 1.0))
    }

    pub(crate) fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
}

/// Feeds exterior DDGI camera sky visibility into `ol_sky_bevy::CameraSkyShare` before
/// `SkySystems::Apply` so indoor exposure adaptation needs zero physics raycasts while GI runs.
#[allow(clippy::type_complexity)]
fn sync_camera_sky_share(
    sky_vis: Res<GiCameraSkyVis>,
    config: Option<Res<ol_sky_bevy::CameraEnclosureConfig>>,
    time: Res<Time<Real>>,
    mut cameras: Query<
        (
            Entity,
            Option<&ol_sky_bevy::CameraPlace>,
            Option<&ol_sky_bevy::ExposureReadout>,
            Option<&mut ol_sky_bevy::CameraSkyShare>,
        ),
        With<ol_sky_bevy::RenderPathCamera>,
    >,
    mut state: Local<(Option<f32>, u32)>,
    mut commands: Commands,
) {
    let Some(raw) = sky_vis.get() else {
        state.0 = None;
        return;
    };
    let Some(cfg) = config.as_ref().filter(|c| c.0.enabled) else {
        state.0 = None;
        return;
    };
    let step = if cfg.0.ease_s > 0.0 {
        1.0 - (-time.delta_secs().max(0.0) / cfg.0.ease_s).exp()
    } else {
        1.0
    };
    for (entity, place, readout, share) in &mut cameras {
        if !matches!(place, None | Some(ol_sky_bevy::CameraPlace::Sky)) {
            continue;
        }
        let cuts = readout.map_or(0, |r| r.cuts);
        if cuts != state.1 {
            *state = (None, cuts);
        }
        let eased = state.0.map_or(raw, |prev| prev + (raw - prev) * step);
        state.0 = Some(eased);
        match share {
            Some(mut s) => {
                s.set_if_neq(ol_sky_bevy::CameraSkyShare(eased));
            }
            None => {
                commands.entity(entity).insert(ol_sky_bevy::CameraSkyShare(eased));
            }
        }
    }
}

/// Shared by both worlds: set by the render world once every probe of the volume/cascades has
/// been traced at least once; the main world then shows it.
#[derive(Resource, Clone, Default)]
pub(crate) struct GiTraced(pub(crate) Arc<AtomicBool>);

/// Shared by both worlds: set by the render world when the probe pipeline failed to build (the
/// volume will never be traced, so it never holds a reveal).
#[derive(Resource, Clone, Default)]
pub(crate) struct GiFailed(pub(crate) Arc<AtomicBool>);

/// Reveal readiness (pipeline-warmup.md §5.4, W4b1-fix): `pending` while a volume that will be
/// traced (GPU support, GI on, pipeline not failed) is not traced whole yet.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GiReadiness {
    pub pending: bool,
}

/// Frames [`GiReadiness`] stays pending after the volume shows (extract, then the render frame
/// whose sample the reveal gate reads a frame later).
pub const READINESS_TAIL_FRAMES: u8 = 2;

/// Whether a reveal waits on the GI: a volume that will be traced is not shown yet. Pure.
#[must_use]
pub fn gi_pending(supported: bool, enabled: bool, failed: bool, unshown_volumes: usize) -> bool {
    supported && enabled && !failed && unshown_volumes > 0
}

/// The volume or cascade rig is attached: the render world traces it (its atlases live there).
#[derive(Component, Clone, Copy)]
pub(crate) struct GiVoxels;

/// Marks a volume or cascade rig whose initial trace completed: from then on the cameras' views
/// sample it (`GiProbeVolumeView` in the render world). Removed with [`GiVoxels`].
#[derive(Component, Clone, Copy, Debug)]
pub struct GiShown;

/// A static probe grid centred on its entity's translation (fitted to a single interior).
#[derive(Component, Clone, Copy, Debug)]
#[require(Transform)]
pub struct GiVolume {
    pub settings: GiSettings,
    /// Multiplier on the sampled probe irradiance (1: the traced radiance as is).
    pub intensity: f32,
    /// Second bounce: hits read last frame's probes.
    pub bounce: bool,
    /// Multiplier on the flat ambient light (`AmbientLight`) for surfaces inside the volume.
    pub ambient_scale: f32,
}

impl Default for GiVolume {
    fn default() -> Self {
        Self { settings: GiSettings::default(), intensity: 1.0, bounce: true, ambient_scale: 0.0 }
    }
}

/// Camera-following toroidal DDGI probe cascades for seamless open worlds (`lighting-v2.md` Stage 3).
#[derive(Component, Clone, Copy, Debug)]
pub struct GiCascades {
    pub dims: UVec3,
    pub spacings: [f32; MAX_CASCADES],
    pub count: usize,
    pub rays: u32,
    pub probes_per_frame: u32,
    pub hysteresis: f32,
    pub changed_hysteresis: f32,
    pub max_lights: u32,
    pub intensity: f32,
    pub bounce: bool,
    pub ambient_scale: f32,
}

impl Default for GiCascades {
    fn default() -> Self {
        let base = GiSettings::default();
        Self {
            dims: DEFAULT_CASCADE_DIMS,
            spacings: DEFAULT_CASCADE_SPACINGS,
            count: MAX_CASCADES,
            rays: u32::try_from(CASCADES_RAYS.default_value()).unwrap_or(64),
            probes_per_frame: u32::try_from(CASCADES_PROBES_PER_FRAME.default_value()).unwrap_or(512),
            hysteresis: CASCADES_HYSTERESIS.default_value(),
            changed_hysteresis: base.changed_hysteresis,
            max_lights: base.max_lights,
            intensity: CASCADES_INTENSITY.default_value(),
            bounce: true,
            ambient_scale: CASCADES_AMBIENT_SCALE.default_value(),
        }
    }
}

impl GiCascades {
    #[must_use]
    pub fn descs(&self) -> Vec<CascadeDesc> {
        let count = self.count.clamp(1, MAX_CASCADES);
        (0..count).map(|i| CascadeDesc { dims: self.dims, spacing: self.spacings[i] }).collect()
    }

    #[must_use]
    pub fn total_probes(&self) -> u32 {
        let count = u32::try_from(self.count.clamp(1, MAX_CASCADES)).unwrap_or(1);
        self.dims.x * self.dims.y * self.dims.z * count
    }
}

/// The GI plugin. Add it before `ol_sky_bevy::SkyPlugin`, so the sky finds Solari's scene
/// plugin present and does not add the full `SolariPlugins` (lighting included).
#[derive(Default)]
pub struct GiPlugin;

impl Plugin for GiPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "probe_update.wesl");
        embedded_asset!(app, "camera_sky_vis.wesl");
        load_shader_library!(app, "hit_shading.wesl");
        load_shader_library!(app, "gather_types.wesl");
        load_shader_library!(app, "world_cache_types.wesl");
        load_shader_library!(app, "world_cache_query.wesl");
        embedded_asset!(app, "world_cache_compact.wesl");
        embedded_asset!(app, "world_cache_update.wesl");
        embedded_asset!(app, "gather_trace.wesl");
        embedded_asset!(app, "gather_denoise.wesl");
        embedded_asset!(app, "gather_debug.wesl");
        embedded_asset!(app, "reflections_trace.wesl");
        embedded_asset!(app, "reflections_denoise.wesl");
        // Absent without the GPU features: the scene plugin itself warns and stays empty.
        if !app.is_plugin_added::<RaytracingScenePlugin>() {
            app.add_plugins(RaytracingScenePlugin);
        }
        app.init_resource::<GiSupport>()
            .init_resource::<GiRuntimeConfig>()
            .init_resource::<GiWorldOrigin>()
            .init_resource::<ol_sky_bevy::GiActive>()
            .init_resource::<ol_sky_bevy::GiSkyOcclusionActive>()
            .init_resource::<GiLog>()
            .init_resource::<GiTraced>()
            .init_resource::<GiFailed>()
            .init_resource::<GiCameraSkyVis>()
            .init_resource::<GiReadiness>()
            .init_resource::<GiSceneStats>()
            .add_systems(Update, sync_camera_sky_share.before(ol_sky_bevy::SkySystems::Apply))
            .add_systems(
                Update,
                (
                    disable_volumes,
                    attach_volumes,
                    attach_cascades,
                    sync_cascades_config,
                    show_volumes,
                    update_readiness,
                    update_active,
                    gather_normals,
                    reflections_camera_usages,
                    log_gi,
                )
                    .chain(),
            );
        let _ = app.add_tunable(&CASCADES_ENABLED).bind_resource(|c: &mut GiRuntimeConfig, v| c.cascades_enabled = v);
        let _ = app
            .add_tunable(&RELOCATION_ENABLED)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.relocation_enabled = v);
        let _ = app
            .add_tunable(&CASCADES_PROBES_PER_FRAME)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.cascades_probes_per_frame = u32::try_from(v.max(1)).unwrap_or(1));
        let _ = app
            .add_tunable(&CASCADES_RAYS)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.cascades_rays = u32::try_from(v.max(1)).unwrap_or(1).min(ol_gi::MAX_RAYS));
        let _ = app
            .add_tunable(&CASCADES_HYSTERESIS)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.cascades_hysteresis = v);
        let _ = app
            .add_tunable(&CASCADES_INTENSITY)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.cascades_intensity = v);
        let _ = app
            .add_tunable(&CASCADES_AMBIENT_SCALE)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.cascades_ambient_scale = v);
        let _ = app
            .add_tunable(&BLAS_MAX_BUILDS_PER_FRAME)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.blas_max_builds_per_frame = usize::try_from(v.max(1)).unwrap_or(1));
        let _ = app
            .add_tunable(&DEBUG_VIEW)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.debug_view = GiDebugView::from_choice(v));
        let _ = app
            .add_tunable(&GATHER_ENABLED)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.enabled = v);
        let _ = app
            .add_tunable(&GATHER_RESOLUTION)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.pixels_per_ray = pixels_per_ray(v));
        let _ = app
            .add_tunable(&GATHER_CACHE_BOUNCE)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.cache_bounce = v);
        let _ = app.add_tunable(&GATHER_SPECK_GUARD).bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.speck_guard = v);
        let _ = app.add_tunable(&GATHER_PROBE_RAYS).bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.probe_rays = v);
        let _ = app.add_tunable(&GATHER_WORLD_CACHE).bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.world_cache = v);
        let _ = app.add_tunable(&GATHER_DIRECTIONAL).bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.directional = v);
        let _ = app
            .add_tunable(&GATHER_HISTORY_FRAMES)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.history_frames = u32::try_from(v.max(1)).unwrap_or(1));
        let _ = app
            .add_tunable(&GATHER_BLUR_PASSES)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.gather.blur_passes = u32::try_from(v.max(0)).unwrap_or(0));
        let _ = app
            .add_tunable(&REFLECTIONS_ENABLED)
            .bind_resource(|c: &mut GiRuntimeConfig, v| c.reflections_enabled = v);
        app.add_feature_switch(&CASCADES_SWITCH);
        app.add_feature_switch(&GATHER_SWITCH);
        app.add_feature_switch(&REFLECTIONS_SWITCH);
    }

    fn finish(&self, app: &mut App) {
        let supported = app
            .get_sub_app(RenderApp)
            .and_then(|render| render.world().get_resource::<RenderDevice>())
            .is_some_and(|device| device.features().contains(SolariPlugins::required_wgpu_features()));
        app.insert_resource(GiSupport(supported));
        if supported {
            app.insert_resource(ol_sky_bevy::GiEnabled(true));
            render::build(app);
        } else {
            log::info!("gi: ray-tracing features missing on this GPU; dynamic GI off");
        }
    }
}

type AnyGi = Or<(With<GiVolume>, With<GiCascades>)>;

/// [`ol_sky_bevy::GiEnabled`] off: volumes and cascades lose `GiVoxels`/`GiShown`.
fn disable_volumes(
    mut commands: Commands,
    enabled: Option<Res<ol_sky_bevy::GiEnabled>>,
    volumes: Query<Entity, (AnyGi, With<GiVoxels>)>,
) {
    let Some(enabled) = enabled else { return };
    if !enabled.is_changed() || enabled.0 {
        return;
    }
    for entity in &volumes {
        commands.entity(entity).remove::<(GiVoxels, GiShown)>();
    }
    log::info!("gi: off (volumes kept, not traced)");
}

/// Attaches each new static [`GiVolume`].
fn attach_volumes(
    mut commands: Commands,
    support: Res<GiSupport>,
    enabled: Option<Res<ol_sky_bevy::GiEnabled>>,
    traced: Res<GiTraced>,
    mut volumes: Query<(Entity, &GiVolume, &mut Transform), Without<GiVoxels>>,
) {
    if !support.0 || enabled.is_some_and(|e| !e.0) {
        return;
    }
    for (entity, volume, mut transform) in &mut volumes {
        traced.0.store(false, Ordering::Relaxed);
        transform.rotation = bevy_math::Quat::IDENTITY;
        transform.scale = volume.settings.grid().extent();
        commands.entity(entity).insert(GiVoxels);
        log::info!(
            "gi: volume {}x{}x{} probes at {} m, {} rays, {} per frame, hysteresis {}",
            volume.settings.dims.x,
            volume.settings.dims.y,
            volume.settings.dims.z,
            volume.settings.spacing,
            volume.settings.rays(),
            volume.settings.probes_per_frame,
            volume.settings.hysteresis
        );
    }
}

/// Attaches each new [`GiCascades`] rig.
fn attach_cascades(
    mut commands: Commands,
    support: Res<GiSupport>,
    enabled: Option<Res<ol_sky_bevy::GiEnabled>>,
    traced: Res<GiTraced>,
    cascades: Query<(Entity, &GiCascades), Without<GiVoxels>>,
) {
    if !support.0 || enabled.is_some_and(|e| !e.0) {
        return;
    }
    for (entity, c) in &cascades {
        traced.0.store(false, Ordering::Relaxed);
        commands.entity(entity).insert(GiVoxels);
        log::info!(
            "gi: {} toroidal cascades ({}x{}x{} probes each, spacings {:?} m), {} rays, {} per frame",
            c.count.clamp(1, MAX_CASCADES),
            c.dims.x,
            c.dims.y,
            c.dims.z,
            &c.spacings[..c.count.clamp(1, MAX_CASCADES)],
            c.rays.clamp(1, ol_gi::MAX_RAYS),
            c.probes_per_frame,
        );
    }
}

/// Syncs live tunable changes (`gi.cascades.*`) onto active [`GiCascades`] entities.
fn sync_cascades_config(config: Res<GiRuntimeConfig>, mut cascades: Query<&mut GiCascades>) {
    if !config.is_changed() {
        return;
    }
    for mut c in &mut cascades {
        c.probes_per_frame = config.cascades_probes_per_frame;
        c.rays = config.cascades_rays;
        c.hysteresis = config.cascades_hysteresis;
        c.intensity = config.cascades_intensity;
        c.ambient_scale = config.cascades_ambient_scale;
    }
}

/// Marks the traced volumes/cascades [`GiShown`] once the initial trace finished.
fn show_volumes(
    mut commands: Commands,
    traced: Res<GiTraced>,
    volumes: Query<Entity, (With<GiVoxels>, Without<GiShown>)>,
) {
    if volumes.is_empty() || !traced.0.load(Ordering::Relaxed) {
        return;
    }
    for entity in &volumes {
        commands.entity(entity).insert(GiShown);
        log::info!("gi: probe grid traced, sampled by the PBR shader (DDGI probes)");
    }
}

/// [`GiReadiness`] from the volumes/cascades (after `show_volumes`), with its tail.
fn update_readiness(
    support: Res<GiSupport>,
    enabled: Option<Res<ol_sky_bevy::GiEnabled>>,
    failed: Res<GiFailed>,
    unshown: Query<(), (AnyGi, Without<GiShown>)>,
    mut readiness: ResMut<GiReadiness>,
    mut tail: Local<u8>,
) {
    let now = gi_pending(support.0, enabled.is_none_or(|e| e.0), failed.0.load(Ordering::Relaxed), unshown.iter().count());
    let pending = readiness_step(now, &mut tail);
    if readiness.pending != pending {
        readiness.pending = pending;
    }
}

/// One frame of [`GiReadiness`]: pending while `now`, then for [`READINESS_TAIL_FRAMES`] more.
fn readiness_step(now: bool, tail: &mut u8) -> bool {
    if now {
        *tail = READINESS_TAIL_FRAMES;
        true
    } else if *tail > 0 {
        *tail -= 1;
        true
    } else {
        false
    }
}

/// The ray-traced scene is needed (meshes mirrored, `ol_sky_bevy` `path.rs`) while any GI volume or cascade exists,
/// and RT GI supplies 3D sky occlusion (`ol_sky_bevy::GiSkyOcclusionActive`) while an exterior `GiCascades` rig is
/// shown and not overridden by a fixed interior `GiVolume`.
#[allow(clippy::type_complexity)]
fn update_active(
    support: Res<GiSupport>,
    enabled: Option<Res<ol_sky_bevy::GiEnabled>>,
    volumes: Query<(), AnyGi>,
    fixed_volumes: Query<(), (With<GiVolume>, With<GiVoxels>)>,
    shown_cascades: Query<(), (With<GiCascades>, With<GiVoxels>, With<GiShown>)>,
    mut active: ResMut<ol_sky_bevy::GiActive>,
    mut sky_occlusion: ResMut<ol_sky_bevy::GiSkyOcclusionActive>,
) {
    let wanted = support.0 && !volumes.is_empty();
    if active.0 != wanted {
        active.0 = wanted;
    }
    let sky_occ = support.0 && enabled.is_none_or(|e| e.0) && fixed_volumes.is_empty() && !shown_cascades.is_empty();
    if sky_occlusion.0 != sky_occ {
        sky_occlusion.0 = sky_occ;
    }
}

#[derive(Resource, Default)]
struct GiLog {
    next: f64,
}

/// Once per second: `gi: probe_update N ms, P probes, R rays` plus the render world's scene counts.
fn log_gi(
    time: Res<Time<Real>>,
    mut state: ResMut<GiLog>,
    support: Res<GiSupport>,
    diagnostics: Option<Res<DiagnosticsStore>>,
    volumes: Query<&GiVolume, With<GiVoxels>>,
    cascades: Query<&GiCascades, With<GiVoxels>>,
    scene: Res<GiSceneStats>,
) {
    let now = time.elapsed_secs_f64();
    if !support.0 || now < state.next || (volumes.is_empty() && cascades.is_empty()) {
        return;
    }
    state.next = now + 1.0;
    let (mut probes, mut rays) = (0u32, 0u32);
    let mut tiles = bevy_math::UVec2::ZERO;
    if let Some(c) = cascades.iter().next() {
        let count = c.probes_per_frame.min(c.total_probes());
        probes = count;
        rays = count * c.rays.clamp(1, ol_gi::MAX_RAYS);
        let rig = ol_gi::CascadeRig::new(&c.descs());
        tiles = rig.atlas_tiles();
    } else {
        for v in &volumes {
            let count = v.settings.probes_per_frame.min(v.settings.grid().probe_count());
            probes += count;
            rays += count * v.settings.rays();
            tiles = ol_gi::AtlasLayout::irradiance(v.settings.dims).tiles();
        }
    }
    let path = DiagnosticPath::const_new("render/gi/probe_update/elapsed_gpu");
    let ms = diagnostics.as_ref().and_then(|d| d.get(&path)).and_then(bevy_diagnostic::Diagnostic::smoothed);
    let ms = ms.map_or_else(|| "n/a (no GPU timing yet, or no RenderDiagnosticsPlugin)".to_owned(), |ms| format!("{ms:.3} ms"));
    let s = scene.get();
    log::info!(
        "gi: probe_update {ms}, {probes} probes, {rays} rays, atlas {}x{} tiles; ray-traced meshes {} mirrored, {} accepted (BLAS), rejected {} \
         (not enabled {}, attributes {}, topology {}, not u32 indices {}), unclassified {}; Solari lights {}; \
         lights {} ({} changed), sun {}",
        tiles.x,
        tiles.y,
        s.mirrored,
        s.accepted,
        s.rejected(),
        s.disabled,
        s.attributes,
        s.topology,
        s.indices,
        s.unclassified,
        s.lights,
        s.gi_lights,
        s.gi_lights_changed,
        if s.sun { "yes" } else { "no" }
    );
}

/// Render-world scene counts, refreshed every frame (`render.rs` `scene_stats`), read by the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SceneCounts {
    pub(crate) mirrored: u32,
    pub(crate) accepted: u32,
    pub(crate) disabled: u32,
    pub(crate) attributes: u32,
    pub(crate) topology: u32,
    pub(crate) indices: u32,
    pub(crate) unclassified: u32,
    pub(crate) lights: u32,
    pub(crate) gi_lights: u32,
    pub(crate) gi_lights_changed: u32,
    pub(crate) sun: bool,
}

impl SceneCounts {
    fn rejected(&self) -> u32 {
        self.disabled + self.attributes + self.topology + self.indices
    }
}

/// Shared by both worlds (the render world writes, the log reads).
#[derive(Resource, Clone, Default)]
pub(crate) struct GiSceneStats(pub(crate) Arc<Mutex<SceneCounts>>);

impl GiSceneStats {
    fn get(&self) -> SceneCounts {
        self.0.lock().map(|s| *s).unwrap_or_default()
    }
}

/// Why Solari would not build a BLAS for a mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Compatible,
    Disabled,
    Attributes,
    Topology,
    Indices,
}

/// Solari's BLAS filter (`bevy_solari` 0.20 `scene/blas.rs` `is_mesh_raytracing_compatible`).
pub(crate) fn solari_verdict(mesh: &Mesh) -> Option<Verdict> {
    let attributes = mesh.try_attributes().ok()?.map(|(attribute, _)| (attribute.id, attribute.format)).eq([
        (Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_POSITION.format),
        (Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_NORMAL.format),
        (Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_UV_0.format),
        (Mesh::ATTRIBUTE_TANGENT.id, Mesh::ATTRIBUTE_TANGENT.format),
    ]);
    let indices = mesh.try_indices_option().ok()?;
    Some(if !mesh.enable_raytracing {
        Verdict::Disabled
    } else if !attributes {
        Verdict::Attributes
    } else if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        Verdict::Topology
    } else if !matches!(indices, Some(Indices::U32(..))) {
        Verdict::Indices
    } else {
        Verdict::Compatible
    })
}

/// An app without a renderer (`scrib playtest`, headless whole-game tests) carries the plugin too:
/// outdoor starts register it since lighting-v2 slice 1b.
#[cfg(test)]
mod headless_tests {
    use super::*;
    use bevy_asset::AssetApp;

    #[test]
    fn the_plugin_finishes_and_runs_without_a_render_app() {
        let mut app = App::new();
        app.add_plugins((
            bevy_app::TaskPoolPlugin::default(),
            bevy_time::TimePlugin,
            bevy_asset::AssetPlugin::default(),
            ol_tunables_bevy::TunablesPlugin,
        ))
        .init_asset::<bevy_shader::Shader>()
        .add_plugins(GiPlugin);
        assert!(app.is_plugin_added::<RaytracingScenePlugin>(), "Solari's scene plugin comes with it");
        assert!(app.get_sub_app(RenderApp).is_none(), "the case under test");
        app.world_mut().spawn(GiVolume::default());
        app.finish();
        app.cleanup();
        app.update();
        app.update();
        assert!(!app.world().resource::<GiSupport>().0, "no device: no support");
        assert!(!app.world().resource::<GiReadiness>().pending, "nothing will trace the volume: no reveal waits");

        // Overriding `gi.debug` in `Tunables` updates `GiRuntimeConfig::debug_view` live.
        assert_eq!(app.world().resource::<GiRuntimeConfig>().debug_view, GiDebugView::Off);
        {
            let mut tunables = app.world_mut().resource_mut::<ol_tunables_bevy::Tunables>();
            let id = tunables.id_of(&DEBUG_VIEW).expect("gi.debug registered");
            tunables
                .set(id.untyped(), ol_tunables::Value::Str("irradiance".into()))
                .expect("gi.debug accepts irradiance");
        }
        app.update();
        assert_eq!(app.world().resource::<GiRuntimeConfig>().debug_view, GiDebugView::Irradiance);
        {
            let mut tunables = app.world_mut().resource_mut::<ol_tunables_bevy::Tunables>();
            let id = tunables.id_of(&DEBUG_VIEW).expect("gi.debug registered");
            tunables
                .set(id.untyped(), ol_tunables::Value::Str("sky_vis".into()))
                .expect("gi.debug accepts sky_vis");
        }
        app.update();
        assert_eq!(app.world().resource::<GiRuntimeConfig>().debug_view, GiDebugView::SkyVis);
        for (choice, expected) in [
            ("history", GiDebugView::History),
            ("traced_mismatch", GiDebugView::TracedMismatch),
            ("reference", GiDebugView::Reference),
        ] {
            {
                let mut tunables = app.world_mut().resource_mut::<ol_tunables_bevy::Tunables>();
                let id = tunables.id_of(&DEBUG_VIEW).expect("gi.debug registered");
                tunables
                    .set(id.untyped(), ol_tunables::Value::Str(choice.into()))
                    .expect("gi.debug accepts new choice");
            }
            app.update();
            assert_eq!(app.world().resource::<GiRuntimeConfig>().debug_view, expected);
        }
    }
}

/// W4b1-fix: [`GiReadiness`] is pending exactly while a volume that will be traced is not shown,
/// plus its tail; GI off (no support, switched off, pipeline failed, no volume) never holds.
#[cfg(test)]
mod readiness_tests {
    use super::*;

    fn app(supported: bool) -> App {
        let mut app = App::new();
        app.insert_resource(GiSupport(supported))
            .init_resource::<GiFailed>()
            .init_resource::<GiReadiness>()
            .add_systems(Update, update_readiness);
        app
    }

    fn pending(app: &mut App) -> bool {
        app.update();
        app.world().resource::<GiReadiness>().pending
    }

    #[test]
    fn pending_until_shown_then_the_tail() {
        let mut app = app(true);
        assert!(!pending(&mut app), "no volume: no hold");
        let volume = app.world_mut().spawn(GiVolume::default()).id();
        assert!(pending(&mut app) && pending(&mut app), "untraced volume holds");
        app.world_mut().entity_mut(volume).insert(GiShown);
        let tail: Vec<bool> = (0..=READINESS_TAIL_FRAMES).map(|_| pending(&mut app)).collect();
        assert_eq!(tail, [true, true, false], "shown: pending for the tail frames, then clear");
        app.world_mut().spawn(GiCascades::default());
        assert!(pending(&mut app), "a new cascade rig holds again");
        app.world().resource::<GiFailed>().0.store(true, Ordering::Relaxed);
        let after: Vec<bool> = (0..=READINESS_TAIL_FRAMES).map(|_| pending(&mut app)).collect();
        assert_eq!(after, [true, true, false], "pipeline failed: never traced, clears");
    }

    #[test]
    fn gi_off_never_holds() {
        let mut unsupported = app(false);
        unsupported.world_mut().spawn(GiVolume::default());
        assert!(!pending(&mut unsupported), "no ray-tracing GPU");
        let mut switched_off = app(true);
        switched_off.insert_resource(ol_sky_bevy::GiEnabled(false));
        switched_off.world_mut().spawn(GiVolume::default());
        assert!(!pending(&mut switched_off), "GI switched off");
        assert!(!gi_pending(true, true, false, 0) && gi_pending(true, true, false, 1));
    }
}
