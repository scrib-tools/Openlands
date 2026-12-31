//! Render world: extraction, buffers, the `gi/probe_update` compute pass (`probe_update.wesl`).
//!
//! Unifies static interior volumes ([`GiVolume`], 1 fixed cascade) and camera-following open-world
//! toroidal cascades ([`GiCascades`], up to 4 stacked cascades) through [`ol_gi::CascadeRig`].
//!
//! The pass binds Solari's scene bind group at group 0 (`RaytracingSceneBindings`) and ours at
//! group 1: uniforms (sun + up to 4 cascades), Fibonacci directions, per-probe irradiance and
//! visibility history, the stacked DDGI atlases (storage textures), our light list, per-probe
//! relocation/state storage buffer (`probe_states`), and this frame's packed `dispatch_list`.
//! One workgroup per dispatched probe, one ray per lane.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use bevy_app::App;
use bevy_asset::{load_embedded_asset, AssetId, AssetServer, Handle};
use bevy_camera::visibility::{InheritedVisibility, RenderLayers};
use bevy_core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy_ecs::prelude::*;
use bevy_light::{AmbientLight, DirectionalLight, GlobalAmbientLight, PointLight, SpotLight};
use bevy_math::{DVec3, Mat3, UVec3, UVec4, Vec3, Vec4};
use bevy_mesh::Mesh;
use bevy_pbr::{GiCascadeUniform, GiProbeBindings, GiProbeVolumeUniform, GiProbeVolumeView, MAX_GI_CASCADES};
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::mesh::RenderMesh;
use bevy_render::render_asset::{prepare_assets, ExtractedAssets};
use bevy_render::render_resource::binding_types::{
    storage_buffer_read_only_sized, storage_buffer_sized, texture_storage_2d, uniform_buffer_sized,
};
use bevy_render::render_resource::{
    encase, AddressMode, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferDescriptor, BufferInitDescriptor, BufferUsages, CachedComputePipelineId, CachedPipelineState,
    ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, FilterMode, PipelineCache, SamplerDescriptor, ShaderStages,
    StorageTextureAccess, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};
use bevy_render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy_render::sync_world::RenderEntity;
use bevy_render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bevy_shader::Shader;
use bevy_solari::scene::{
    prepare_raytracing_scene_bind_group, BlasBuildBudget, ExtractedEnvironmentMapLight, RaytracingMesh3d,
    RaytracingSceneBindings,
};
use bevy_transform::components::GlobalTransform;
use ol_gi::{CascadeDesc, CascadeRig, GiLight, LightTracker, MAX_CASCADES};
use ol_sky_bevy::RenderPathCamera;

use crate::gather::{self, Gather};

use crate::{
    solari_verdict, GatherSettings, GiCascades, GiDebugView, GiFailed, GiRuntimeConfig, GiSceneStats, GiTraced, GiVolume, GiVoxels,
    GiWorldOrigin, SceneCounts, Verdict,
};

/// Uniform block size (7 x vec4 + 4 x 3 x vec4 = 19 x 16 = 304 bytes, `GiUniforms` in shader).
const UNIFORM_BYTES: u64 = 304;
/// Both atlases: filterable, storage-writable (`Rg16Float` and `Rgb9e5Ufloat` are not core
/// storage formats).
const ATLAS_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
const FLAG_SUN: u32 = 1;
const FLAG_BOUNCE: u32 = 2;
const FLAG_RELOCATION: u32 = 4;
const FLAG_PROBE_RAYS: u32 = 8;

pub(crate) fn build(app: &mut App) {
    let traced = app.world().resource::<GiTraced>().clone();
    let failed = app.world().resource::<GiFailed>().clone();
    let stats = app.world().resource::<GiSceneStats>().clone();
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
    render_app
        .insert_resource(traced)
        .insert_resource(failed)
        .insert_resource(stats)
        .init_resource::<MeshVerdicts>()
        .init_resource::<ExtractedGi>()
        .init_resource::<GiLightTracker>()
        .add_systems(
            RenderStartup,
            (init_pipeline, ApplyDeferred, gather::init)
                .chain()
                .after(bevy_render::init_gpu_resource::<RaytracingSceneBindings>),
        )
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Render,
            (
                classify_meshes.in_set(RenderSystems::PrepareAssets).before(prepare_assets::<RenderMesh>),
                (gather::prepare, prepare)
                    .chain()
                    .in_set(RenderSystems::PrepareBindGroups)
                    .after(prepare_raytracing_scene_bind_group),
                scene_stats.in_set(RenderSystems::PrepareBindGroups),
            ),
        )
        .add_systems(
            Core3d,
            (probe_update, gather::gather).chain().after(Core3dSystems::Prepass).before(Core3dSystems::MainPass),
        );
}

/// Solari's BLAS verdict per mesh asset, classified from the extracted mesh data, for the status log.
#[derive(Resource, Default)]
struct MeshVerdicts(HashMap<AssetId<Mesh>, Verdict>);

fn classify_meshes(extracted: Res<ExtractedAssets<RenderMesh>>, mut verdicts: ResMut<MeshVerdicts>) {
    for id in &extracted.removed {
        verdicts.0.remove(id);
    }
    for (id, mesh) in &extracted.extracted {
        if let Some(verdict) = solari_verdict(mesh) {
            verdicts.0.insert(*id, verdict);
        }
    }
}

/// This frame's scene counts for the main-world log.
fn scene_stats(
    meshes: Query<&RaytracingMesh3d>,
    verdicts: Res<MeshVerdicts>,
    scene: Res<RaytracingSceneBindings>,
    stats: Res<GiSceneStats>,
    extracted: Res<ExtractedGi>,
) {
    let mut counts = SceneCounts {
        accepted: scene.instance_count(),
        lights: u32::try_from(scene.light_count()).unwrap_or(u32::MAX),
        gi_lights: u32::try_from(extracted.lights.len()).unwrap_or(u32::MAX),
        gi_lights_changed: extracted.changed,
        sun: extracted.sun.is_some(),
        ..SceneCounts::default()
    };
    for mesh in &meshes {
        counts.mirrored += 1;
        match verdicts.0.get(&mesh.id()) {
            Some(Verdict::Compatible) => {}
            Some(Verdict::Disabled) => counts.disabled += 1,
            Some(Verdict::Attributes) => counts.attributes += 1,
            Some(Verdict::Topology) => counts.topology += 1,
            Some(Verdict::Indices) => counts.indices += 1,
            None => counts.unclassified += 1,
        }
    }
    if let Ok(mut shared) = stats.0.lock() {
        *shared = counts;
    }
}

#[derive(Clone, PartialEq)]
enum GridKind {
    FixedVolume { centre: Vec3, dims: UVec3, spacing: f32 },
    ToroidalCascades { dims: UVec3, spacings: [f32; MAX_CASCADES], count: usize },
}

#[derive(Clone)]
pub(crate) struct RigExtract {
    entity: Entity,
    kind: GridKind,
    rays: u32,
    probes_per_frame: u32,
    hysteresis: f32,
    changed_hysteresis: f32,
    max_lights: u32,
    bounce: bool,
    intensity: f32,
    ambient_scale: f32,
    relocation: bool,
    debug_view: GiDebugView,
}

impl RigExtract {
    fn key(&self) -> AtlasKey {
        match &self.kind {
            GridKind::FixedVolume { centre, dims, spacing } => AtlasKey::Fixed {
                entity: self.entity,
                dims: *dims,
                spacing: *spacing,
                centre: *centre,
            },
            GridKind::ToroidalCascades { dims, spacings, count } => AtlasKey::Cascades {
                entity: self.entity,
                dims: *dims,
                spacings: *spacings,
                count: *count,
            },
        }
    }

    fn light_bounds(&self, camera_render: Vec3) -> (Vec3, Vec3) {
        match &self.kind {
            GridKind::FixedVolume { centre, dims, spacing } => {
                let half = dims.as_vec3() * (*spacing * 0.5);
                (*centre - half, *centre + half)
            }
            GridKind::ToroidalCascades { dims, spacings, count } => {
                let c = (*count).clamp(1, MAX_CASCADES);
                let max_spacing = spacings[c - 1];
                let half = dims.as_vec3() * (max_spacing * 0.5);
                (camera_render - half, camera_render + half)
            }
        }
    }
}

/// Active GI rig this frame (either a fitted interior `GiVolume` or exterior `GiCascades`) and lights.
#[derive(Resource, Default)]
pub(crate) struct ExtractedGi {
    pub(crate) rig: Option<RigExtract>,
    pub(crate) gather: GatherSettings,
    /// World-space coordinates (f64) of render-space `(0, 0, 0)`.
    pub(crate) world_origin: DVec3,
    /// Active render-path camera position in render space.
    pub(crate) camera_render: Vec3,
    lights: Vec<GiLight>,
    changed: u32,
    sun: Option<(Vec3, Vec3)>,
    sky_ev100: Option<f32>,
    ambient_brightness: f32,
}

/// Each light's position and power last frame, by main-world entity.
#[derive(Resource, Default)]
struct GiLightTracker(LightTracker<Entity>);

type VolumeQuery<'w, 's> =
    Extract<'w, 's, Query<'static, 'static, (Entity, &'static GiVolume, &'static GlobalTransform), With<GiVoxels>>>;
type CascadeQuery<'w, 's> = Extract<'w, 's, Query<'static, 'static, (Entity, &'static GiCascades), With<GiVoxels>>>;
type CameraQuery<'w, 's> = Extract<
    'w,
    's,
    Query<
        'static,
        'static,
        (
            &'static RenderEntity,
            &'static GlobalTransform,
            Option<&'static RenderLayers>,
            Option<&'static AmbientLight>,
        ),
        With<RenderPathCamera>,
    >,
>;
type ExtractResources<'w, 's> = Extract<
    'w,
    's,
    (
        Option<Res<'static, GiRuntimeConfig>>,
        Option<Res<'static, GiWorldOrigin>>,
        Option<Res<'static, ol_sky_bevy::CurrentSky>>,
        Option<Res<'static, GlobalAmbientLight>>,
    ),
>;
type LightQuery<'w, 's, L> = Extract<
    'w,
    's,
    Query<'static, 'static, (Entity, &'static L, &'static GlobalTransform, &'static InheritedVisibility, Option<&'static RenderLayers>)>,
>;
type SpotQuery<'w, 's> = Extract<
    'w,
    's,
    Query<
        'static,
        'static,
        (Entity, &'static SpotLight, &'static GlobalTransform, &'static InheritedVisibility, Option<&'static RenderLayers>),
        Without<ol_sky_bevy::face_light::FaceKey>,
    >,
>;

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn extract(
    volumes: VolumeQuery,
    cascades: CascadeQuery,
    resources: ExtractResources,
    cameras: CameraQuery,
    (pipeline, gathered): (Option<Res<GiPipeline>>, Option<Res<Gather>>),
    traced: Res<GiTraced>,
    mut blas_budget: Option<ResMut<BlasBuildBudget>>,
    mut commands: Commands,
    points: LightQuery<PointLight>,
    spawn_near: Extract<Query<&'static ol_sky_bevy::SpawnShadowBias>>,
    spots: SpotQuery,
    suns: LightQuery<DirectionalLight>,
    decks: Extract<Query<&'static bevy_pbr::DirectionalLightAtmosphereScatter, With<ol_sky_bevy::SunLight>>>,
    mut tracker: ResMut<GiLightTracker>,
    mut out: ResMut<ExtractedGi>,
) {
    let (config, world_origin, sky, global_ambient) = &*resources;
    let relocation = config.as_ref().is_none_or(|c| c.relocation_enabled);
    let debug_view = config.as_ref().map_or(GiDebugView::Off, |c| c.debug_view);
    if let (Some(cfg), Some(budget)) = (config.as_ref(), blas_budget.as_deref_mut()) {
        let cap = cfg.blas_max_builds_per_frame.max(1);
        if budget.max_meshes_per_frame != cap {
            budget.max_meshes_per_frame = cap;
        }
    }
    out.gather = config.as_ref().map_or_else(GatherSettings::default, |c| c.gather);
    out.world_origin = world_origin.as_ref().map_or(DVec3::ZERO, |o| o.0);
    out.camera_render = cameras.iter().next().map_or(Vec3::ZERO, |(_, t, _, _)| t.translation());

    // Static fitted interior volume takes precedence if present alongside anything else.
    out.rig = volumes
        .iter()
        .next()
        .map(|(entity, v, transform)| RigExtract {
            entity,
            kind: GridKind::FixedVolume {
                centre: transform.translation(),
                dims: v.settings.dims,
                spacing: v.settings.spacing,
            },
            rays: v.settings.rays(),
            probes_per_frame: v.settings.probes_per_frame,
            hysteresis: v.settings.hysteresis,
            changed_hysteresis: v.settings.changed_hysteresis,
            max_lights: v.settings.max_lights,
            bounce: v.bounce,
            intensity: v.intensity,
            ambient_scale: v.ambient_scale,
            relocation,
            debug_view,
        })
        .or_else(|| {
            cascades.iter().next().map(|(entity, c)| RigExtract {
                entity,
                kind: GridKind::ToroidalCascades {
                    dims: c.dims,
                    spacings: c.spacings,
                    count: c.count.clamp(1, MAX_CASCADES),
                },
                rays: c.rays.clamp(1, ol_gi::MAX_RAYS),
                probes_per_frame: c.probes_per_frame,
                hysteresis: c.hysteresis,
                changed_hysteresis: c.changed_hysteresis,
                max_lights: c.max_lights,
                bounce: c.bounce,
                intensity: c.intensity,
                ambient_scale: c.ambient_scale,
                relocation,
                debug_view,
            })
        });

    let bindings = pipeline.as_ref().and_then(|gi| gi.atlases.as_ref()).filter(|atlases| {
        traced.0.load(Ordering::Relaxed) && out.rig.as_ref().is_some_and(|r| atlases.key == r.key())
    });
    for (render_entity, _, _, _) in &cameras {
        let Ok(mut view) = commands.get_entity(render_entity.id()) else { continue };
        match bindings {
            Some(atlases) => {
                let mut bindings = atlases.bindings.clone();
                if let Some(output) = gathered.as_ref().and_then(|g| g.output()) {
                    bindings.gather = output.clone();
                }
                view.try_insert(GiProbeVolumeView(bindings));
            }
            None => {
                view.try_remove::<GiProbeVolumeView>();
            }
        }
    }

    out.lights.clear();
    out.changed = 0;
    out.sun = None;
    out.sky_ev100 = sky.as_ref().map(|s| s.0.ev100);
    out.ambient_brightness = cameras
        .iter()
        .find_map(|(_, _, _, a)| a.map(|l| l.brightness))
        .unwrap_or_else(|| global_ambient.as_ref().map_or(0.0, |a| a.brightness));
    let Some(rig) = out.rig.as_ref() else {
        return;
    };
    let view = cameras
        .iter()
        .fold(RenderLayers::none(), |all, (_, _, layers, _)| all.union(layers.unwrap_or(&RenderLayers::default())));
    let seen = |visible: &InheritedVisibility, layers: Option<&RenderLayers>| {
        visible.get() && view.intersects(layers.unwrap_or(&RenderLayers::default()))
    };
    let linear = |c: bevy_color::Color| {
        let c = c.to_linear();
        Vec3::new(c.red, c.green, c.blue)
    };
    let tracker = &mut tracker.0;
    tracker.begin_frame();
    let mut lights = Vec::new();
    for (entity, light, transform, visible, layers) in &points {
        if !seen(visible, layers) {
            continue;
        }
        let position = transform.translation();
        let near = spawn_near.get(entity).map_or(light.shadow_map_near_z, |s| s.near_m);
        let mut l = GiLight::point(position, linear(light.color), light.intensity, light.range, near);
        l.changed = tracker.observe(entity, position, light.intensity, light.range);
        lights.push(l);
    }
    for (entity, light, transform, visible, layers) in &spots {
        if !seen(visible, layers) {
            continue;
        }
        let position = transform.translation();
        let mut l = GiLight::point(position, linear(light.color), light.intensity, light.range, light.shadow_map_near_z)
            .with_spot(transform.forward().as_vec3(), light.inner_angle, light.outer_angle);
        l.changed = tracker.observe(entity, position, light.intensity, light.range);
        lights.push(l);
    }
    lights.extend(tracker.end_frame());
    let (lo, hi) = rig.light_bounds(out.camera_render);
    let max = usize::try_from(rig.max_lights).unwrap_or(usize::MAX);
    ol_gi::select_nearest(&mut lights, lo, hi, max);
    out.changed = u32::try_from(lights.iter().filter(|l| l.changed).count()).unwrap_or(u32::MAX);
    out.lights = lights;
    out.sun = suns
        .iter()
        .filter(|(_, light, _, visible, layers)| light.illuminance > 0.0 && seen(visible, *layers))
        .max_by(|a, b| a.1.illuminance.total_cmp(&b.1.illuminance))
        .map(|(entity, light, transform, _, _)| {
            (
                transform.back().as_vec3(),
                linear(light.color) * light.illuminance * decks.get(entity).map_or(1.0, |s| s.0),
            )
        });
}

/// What the atlases were made for: a new entity or topology makes new ones.
#[derive(Clone, Copy, PartialEq)]
enum AtlasKey {
    Fixed { entity: Entity, dims: UVec3, spacing: f32, centre: Vec3 },
    Cascades { entity: Entity, dims: UVec3, spacings: [f32; MAX_CASCADES], count: usize },
}

/// The rig's GPU state: stacked atlases, history buffers, probe states, CPU cascade rig, and view bindings.
struct Atlases {
    key: AtlasKey,
    rig: CascadeRig,
    irradiance_history: Buffer,
    visibility_history: Buffer,
    irradiance_storage: bevy_render::render_resource::TextureView,
    visibility_storage: bevy_render::render_resource::TextureView,
    bindings: GiProbeBindings,
    uniform_bytes: Vec<u8>,
}

/// Global sun + sky/ambient snapshot used to detect abrupt lighting jumps (time-of-day
/// snap, noon->night, twilight/weather switch) that should reset DDGI irradiance history and
/// fast-refresh probes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct LightingSnapshot {
    sun: Option<(Vec3, Vec3)>,
    env_intensity: f32,
    sky_ev100: Option<f32>,
    ambient_brightness: f32,
}

fn lighting_jumped(prev: LightingSnapshot, curr: LightingSnapshot) -> bool {
    let sun_jumped = match (prev.sun, curr.sun) {
        (None, None) => false,
        (Some(_), None) | (None, Some(_)) => true,
        (Some((pd, pe)), Some((cd, ce))) => {
            let dir_dot = pd.normalize_or_zero().dot(cd.normalize_or_zero());
            if dir_dot < 0.9985 {
                true
            } else {
                let pm = pe.length();
                let cm = ce.length();
                (cm - pm).abs() > pm.max(cm) * 0.25 + 1.0
            }
        }
    };
    let env_jumped =
        (curr.env_intensity - prev.env_intensity).abs() > prev.env_intensity.max(curr.env_intensity) * 0.25 + 1.0;
    let sky_ev_jumped = match (prev.sky_ev100, curr.sky_ev100) {
        (Some(p), Some(c)) => (c - p).abs() > 0.25,
        (None, None) => false,
        _ => true,
    };
    let ambient_jumped = (curr.ambient_brightness - prev.ambient_brightness).abs()
        > prev.ambient_brightness.max(curr.ambient_brightness) * 0.25 + 1.0;
    sun_jumped || env_jumped || sky_ev_jumped || ambient_jumped
}

#[derive(Resource)]
pub(crate) struct GiPipeline {
    pub(crate) layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    frame: u32,
    atlases: Option<Atlases>,
    directions: Option<(u32, Buffer)>,
    status: String,
    covered: u32,
    last_lighting: Option<LightingSnapshot>,
    last_asks: bool,
    clear_irradiance_history: bool,
    settle_refresh_frames: u8,
    pending: Option<(BindGroup, u32, u32)>,
    /// This frame's bind group, for the gather's rays.
    pub(crate) group: Option<BindGroup>,
}

impl GiPipeline {
    /// The light jumped and the probes start over: what was gathered before is stale too.
    pub(crate) fn lighting_changed(&self) -> bool {
        self.clear_irradiance_history
    }
}

fn init_pipeline(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    scene: Res<RaytracingSceneBindings>,
    assets: Res<AssetServer>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "gi_probe_update",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, std::num::NonZeroU64::new(UNIFORM_BYTES)),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_storage_2d(ATLAS_FORMAT, StorageTextureAccess::WriteOnly),
                texture_storage_2d(ATLAS_FORMAT, StorageTextureAccess::WriteOnly),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );
    let shader: Handle<Shader> = load_embedded_asset!(assets.as_ref(), "probe_update.wesl");
    let pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_probe_update".into()),
        layout: vec![scene.bind_group_layout.clone(), layout.clone()],
        shader,
        entry_point: Some("update".into()),
        ..ComputePipelineDescriptor::default()
    });
    commands.insert_resource(GiPipeline {
        layout,
        pipeline,
        frame: 0,
        atlases: None,
        directions: None,
        status: String::new(),
        covered: 0,
        last_lighting: None,
        last_asks: false,
        clear_irradiance_history: false,
        settle_refresh_frames: 0,
        pending: None,
        group: None,
    });
}

/// Builds the PBR view uniform (`GiProbeVolumeUniform`) from the current cascade rig state.
/// `sky_occlusion`: true for exterior `GiCascades` (where DDGI sky-hit visibility occludes
/// outdoor sky IBL specular and aerial/fog), false for separate-interior `GiVolume`.
/// `gathered`: opaque surfaces read the final gather instead of the probes.
#[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments)]
fn volume_uniform(
    rig: &CascadeRig,
    world_origin: DVec3,
    intensity: f32,
    ambient_scale: f32,
    relocation: bool,
    sky_occlusion: bool,
    gathered: bool,
    debug_view: GiDebugView,
) -> GiProbeVolumeUniform {
    let mut cascades = [GiCascadeUniform::default(); MAX_GI_CASCADES];
    for (i, c) in rig.cascades().iter().enumerate().take(MAX_GI_CASCADES) {
        let origin = c.origin_render(world_origin);
        let scroll = c.scroll();
        cascades[i] = GiCascadeUniform {
            origin_spacing: origin.extend(c.spacing),
            dims_row_offset: UVec4::new(c.dims.x, c.dims.y, c.dims.z, rig.row_offset(i)),
            scroll_base: UVec4::new(scroll.x, scroll.y, scroll.z, rig.state_base(i)),
        };
    }
    let count = u32::try_from(rig.len().min(MAX_GI_CASCADES)).unwrap_or(0);
    let flags = u32::from(relocation) | (u32::from(sky_occlusion) << 1) | (u32::from(gathered) << 2);
    #[allow(clippy::cast_precision_loss)] // 14
    GiProbeVolumeUniform {
        params: Vec4::new(
            0.75 * ol_gi::SELF_SHADOW_BIAS,
            intensity,
            ol_gi::VISIBILITY_TEXELS as f32,
            ambient_scale,
        ),
        counts: UVec4::new(count, ol_gi::IRRADIANCE_TEXELS, flags, debug_view as u32),
        cascades,
    }
}

/// `volume_uniform`, encoded as the shader reads it (224 bytes).
fn uniform_bytes(uniform: &GiProbeVolumeUniform) -> Vec<u8> {
    let mut bytes = encase::UniformBuffer::new(Vec::<u8>::new());
    bytes.write(uniform).expect("GiProbeVolumeUniform encodes");
    bytes.into_inner()
}

/// Re-upload bytes whenever the volume uniform differs from `uploaded` (cascade scroll, origin
/// shift, or live gain/ambient/relocation change).
fn uniform_update(uploaded: &[u8], uniform: &GiProbeVolumeUniform) -> Option<Vec<u8>> {
    let bytes = uniform_bytes(uniform);
    (bytes != uploaded).then_some(bytes)
}

/// Creates stacked atlases, history buffers, and probe state buffer for `extract`.
fn make_atlases(device: &RenderDevice, extract: &RigExtract, world_origin: DVec3, camera_render: Vec3) -> Atlases {
    let mut rig = match &extract.kind {
        GridKind::FixedVolume { centre, dims, spacing } => {
            let extent = dims.as_vec3() * *spacing;
            CascadeRig::single_fixed(*dims, *spacing, *centre - extent * 0.5)
        }
        GridKind::ToroidalCascades { dims, spacings, count } => {
            let descs: Vec<CascadeDesc> =
                (0..(*count).clamp(1, MAX_CASCADES)).map(|i| CascadeDesc { dims: *dims, spacing: spacings[i] }).collect();
            let mut r = CascadeRig::new(&descs);
            r.update_camera(world_origin + camera_render.as_dvec3());
            r
        }
    };
    // Ensure fixed volumes start clean too (no dirty entries needed; round-robin traces all).
    let total = u64::from(rig.total_probes().max(1));
    let (irr_size, vis_size) = rig.atlas_sizes();
    let texture = |label: &'static str, size: bevy_math::UVec2| {
        device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width: size.x.max(1), height: size.y.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: ATLAS_FORMAT,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let irradiance_texture = texture("gi_irradiance_atlas", irr_size);
    let visibility_texture = texture("gi_visibility_atlas", vis_size);
    let storage_buf = |label: &'static str, bytes: u64| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let texels = |inner: u32| u64::from(inner * inner);
    let sky_occlusion = matches!(extract.kind, GridKind::ToroidalCascades { .. });
    let u = volume_uniform(
        &rig,
        world_origin,
        extract.intensity,
        extract.ambient_scale,
        extract.relocation,
        sky_occlusion,
        false,
        extract.debug_view,
    );
    let u_bytes = uniform_bytes(&u);
    let uniform = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("gi_probe_volume"),
        contents: &u_bytes,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let states = storage_buf("gi_probe_states", total * 16);
    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("gi_probe_sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..SamplerDescriptor::default()
    });
    let view = |t: &bevy_render::render_resource::Texture| t.create_view(&TextureViewDescriptor::default());
    // Clear any unused warning on `mut rig`.
    let _ = &mut rig;
    Atlases {
        key: extract.key(),
        rig,
        irradiance_history: storage_buf("gi_irradiance_history", total * texels(ol_gi::IRRADIANCE_TEXELS) * 16),
        visibility_history: storage_buf("gi_visibility_history", total * texels(ol_gi::VISIBILITY_TEXELS) * 8),
        irradiance_storage: view(&irradiance_texture),
        visibility_storage: view(&visibility_texture),
        bindings: GiProbeBindings {
            irradiance: view(&irradiance_texture),
            visibility: view(&visibility_texture),
            sampler,
            uniform,
            states,
            gather: view(&device.create_texture(&TextureDescriptor {
                label: Some("gi_gather_none"),
                size: Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: ATLAS_FORMAT,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })),
        },
        uniform_bytes: u_bytes,
    }
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[allow(clippy::too_many_arguments)]
fn pack_compute_uniforms(
    cascade_count: u32,
    rays: u32,
    fixed_rays: u32,
    light_count: u32,
    flags: u32,
    sun_dir: Vec3,
    sun_e: Vec3,
    hysteresis: f32,
    changed_hysteresis: f32,
    rotation: Mat3,
    view_uniform: &GiProbeVolumeUniform,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(usize::try_from(UNIFORM_BYTES).unwrap_or(304));
    bytes.extend(u32s(&[cascade_count, rays, light_count, flags]));
    bytes.extend(floats(&[sun_dir.x, sun_dir.y, sun_dir.z, hysteresis.clamp(0.0, 1.0)]));
    bytes.extend(floats(&[sun_e.x, sun_e.y, sun_e.z, changed_hysteresis.clamp(0.0, 1.0)]));
    for col in [rotation.x_axis, rotation.y_axis, rotation.z_axis] {
        bytes.extend(floats(&[col.x, col.y, col.z, 0.0]));
    }
    #[allow(clippy::cast_precision_loss)]
    let fixed_f = fixed_rays as f32;
    bytes.extend(floats(&[0.75 * ol_gi::SELF_SHADOW_BIAS, 1.5 * 3f32.sqrt(), fixed_f, 0.0]));
    for cas in &view_uniform.cascades {
        bytes.extend(floats(&[
            cas.origin_spacing.x,
            cas.origin_spacing.y,
            cas.origin_spacing.z,
            cas.origin_spacing.w,
        ]));
        bytes.extend(u32s(&[
            cas.dims_row_offset.x,
            cas.dims_row_offset.y,
            cas.dims_row_offset.z,
            cas.dims_row_offset.w,
        ]));
        bytes.extend(u32s(&[
            cas.scroll_base.x,
            cas.scroll_base.y,
            cas.scroll_base.z,
            cas.scroll_base.w,
        ]));
    }
    debug_assert_eq!(bytes.len() as u64, UNIFORM_BYTES);
    bytes
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn prepare(
    extracted: Res<ExtractedGi>,
    pipeline: Option<ResMut<GiPipeline>>,
    gathered: Option<Res<Gather>>,
    solari_scene: Option<Res<RaytracingSceneBindings>>,
    env_map: Option<Res<ExtractedEnvironmentMapLight>>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    traced: Res<GiTraced>,
) {
    let Some(mut gi) = pipeline else { return };
    gi.pending = None;
    gi.group = None;
    let Some(extract) = extracted.rig.as_ref() else {
        gi.atlases = None;
        gi.last_lighting = None;
        gi.clear_irradiance_history = false;
        gi.settle_refresh_frames = 0;
        return;
    };
    if cache.get_compute_pipeline(gi.pipeline).is_none() {
        return;
    }
    let curr_lighting = LightingSnapshot {
        sun: extracted.sun,
        env_intensity: env_map.as_ref().map_or(0.0, |e| e.intensity),
        sky_ev100: extracted.sky_ev100,
        ambient_brightness: extracted.ambient_brightness,
    };
    let key = extract.key();
    let mut created_atlases = false;
    if gi.atlases.as_ref().is_none_or(|a| a.key != key) {
        gi.atlases = Some(make_atlases(&device, extract, extracted.world_origin, extracted.camera_render));
        gi.covered = 0;
        gi.last_lighting = Some(curr_lighting);
        gi.clear_irradiance_history = false;
        gi.settle_refresh_frames = 0;
        created_atlases = true;
        traced.0.store(false, Ordering::Relaxed);
    }
    let rays = extract.rays.clamp(1, ol_gi::MAX_RAYS);
    let fixed_rays = ol_gi::fixed_ray_count(rays);
    if gi.directions.as_ref().is_none_or(|d| d.0 != rays) {
        let dirs: Vec<f32> = ol_gi::probe_directions(rays).iter().flat_map(|d| [d.x, d.y, d.z, 0.0]).collect();
        let buffer = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("gi_directions"),
            contents: &floats(&dirs),
            usage: BufferUsages::STORAGE,
        });
        gi.directions = Some((rays, buffer));
    }

    gi.frame = gi.frame.wrapping_add(1);
    let rotation: Mat3 = ol_gi::frame_rotation(gi.frame);
    let (sun_dir, sun_e, sun_flag) = extracted.sun.map_or((Vec3::Y, Vec3::ZERO, 0), |(d, e)| (d, e, FLAG_SUN));
    let flags = sun_flag
        | if extract.bounce { FLAG_BOUNCE } else { 0 }
        | if extract.relocation { FLAG_RELOCATION } else { 0 }
        | if extracted.gather.asks_probes() { FLAG_PROBE_RAYS } else { 0 };
    let light_count = u32::try_from(extracted.lights.len()).unwrap_or(u32::MAX);

    let gi = &mut *gi;
    let (Some(atlases), Some((_, directions))) = (gi.atlases.as_mut(), &gi.directions) else { return };
    let total = atlases.rig.total_probes();
    if total == 0 {
        return;
    }

    // Update toroidal camera snap before building the dispatch list and uniforms.
    let camera_world = extracted.world_origin + extracted.camera_render.as_dvec3();
    let full_resets = atlases.rig.update_camera(camera_world);
    for (k, &reset) in full_resets.iter().enumerate().take(atlases.rig.len()) {
        if !reset {
            continue;
        }
        // Mark only the reset cascade's probes inactive until freshly traced, leaving coarser
        // cascades intact on moderate jumps (e.g. an 8 m vertical leap).
        let base = atlases.rig.state_base(k);
        let count = atlases.rig.cascades()[k].probe_count();
        let inactive: Vec<u8> = (0..count)
            .flat_map(|_| [0.0f32, 0.0, 0.0, ol_gi::STATE_INACTIVE])
            .flat_map(f32::to_le_bytes)
            .collect();
        queue.write_buffer(&atlases.bindings.states, u64::from(base) * 16, &inactive);
    }
    if full_resets.iter().any(|&r| r) && !traced.0.load(Ordering::Relaxed) {
        gi.covered = 0;
    }

    let mut jumped_this_frame = false;
    if !created_atlases {
        // Other visibility at the hits: the light the probes hold is no longer right either.
        let asks = extracted.gather.asks_probes();
        let switched = std::mem::replace(&mut gi.last_asks, asks) != asks;
        if switched || gi.last_lighting.is_some_and(|prev| lighting_jumped(prev, curr_lighting)) {
            atlases.rig.schedule_lighting_refresh();
            gi.clear_irradiance_history = true;
            gi.settle_refresh_frames = 3;
            jumped_this_frame = true;
        }
        gi.last_lighting = Some(curr_lighting);
    }

    // Refresh view uniform whenever cascades scrolled, floating origin shifted, or tunables changed.
    let sky_occlusion = matches!(extract.kind, GridKind::ToroidalCascades { .. });
    let view_uniform = volume_uniform(
        &atlases.rig,
        extracted.world_origin,
        extract.intensity,
        extract.ambient_scale,
        extract.relocation,
        sky_occlusion,
        gathered.as_ref().is_some_and(|g| g.active()),
        extract.debug_view,
    );
    if let Some(bytes) = uniform_update(&atlases.uniform_bytes, &view_uniform) {
        queue.write_buffer(&atlases.bindings.uniform, 0, &bytes);
        atlases.uniform_bytes = bytes;
    }

    // Do not drain the dirty probe queue if Solari's scene bind group is not ready yet; otherwise
    // `probe_update` would skip dispatching and lose the dirty reset work.
    if solari_scene.as_ref().is_none_or(|s| s.bind_group.is_none()) {
        return;
    }

    if !jumped_this_frame && gi.settle_refresh_frames > 0 {
        gi.settle_refresh_frames -= 1;
        if gi.settle_refresh_frames == 1 {
            // Two frames after the lighting jump the newly rendered & filtered
            // `AtmosphereEnvironmentMap` cubemap is guaranteed live in Solari's bindings: purge
            // any Frame-1 pre-filter cubemap samples across all cascades.
            atlases.rig.schedule_lighting_refresh();
            gi.clear_irradiance_history = true;
        }
    }

    // Guarantee freshly scrolled boundary slices are traced on the exact frame they enter (up to
    // 2048 probes) so toroidal wrap never exposes stale opposite-edge probes.
    let dirty = atlases.rig.dirty_count();
    let budget = if atlases.rig.refresh_remaining() > 0 {
        extract.probes_per_frame.max(2560)
    } else {
        extract.probes_per_frame.max(dirty.min(2048))
    };
    let dispatch = atlases.rig.build_dispatch(budget);
    let workgroups = u32::try_from(dispatch.len()).unwrap_or(0);
    if workgroups == 0 {
        return;
    }

    let cascade_count = u32::try_from(atlases.rig.len().min(MAX_GI_CASCADES)).unwrap_or(0);
    let bytes = pack_compute_uniforms(
        cascade_count,
        rays,
        fixed_rays,
        light_count,
        flags,
        sun_dir,
        sun_e,
        extract.hysteresis,
        extract.changed_hysteresis,
        rotation,
        &view_uniform,
    );
    let uniforms = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("gi_uniforms"),
        contents: &bytes,
        usage: BufferUsages::UNIFORM,
    });

    let mut words: Vec<u32> = extracted.lights.iter().flat_map(GiLight::to_gpu).collect();
    if words.is_empty() {
        words.resize(ol_gi::GPU_LIGHT_WORDS, 0);
    }
    let light_buffer = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("gi_lights"),
        contents: &u32s(&words),
        usage: BufferUsages::STORAGE,
    });
    let dispatch_buffer = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("gi_dispatch_list"),
        contents: &u32s(&dispatch),
        usage: BufferUsages::STORAGE,
    });

    let group = device.create_bind_group(
        "gi_probe_update",
        &cache.get_bind_group_layout(&gi.layout),
        &BindGroupEntries::sequential((
            uniforms.as_entire_binding(),
            directions.as_entire_binding(),
            atlases.irradiance_history.as_entire_binding(),
            atlases.visibility_history.as_entire_binding(),
            &atlases.irradiance_storage,
            &atlases.visibility_storage,
            light_buffer.as_entire_binding(),
            atlases.bindings.states.as_entire_binding(),
            dispatch_buffer.as_entire_binding(),
        )),
    );
    gi.group = Some(group.clone());
    gi.pending = Some((group, workgroups, total));
}

/// The dispatch with its GPU timer (`render/gi/probe_update/elapsed_gpu`); once per frame
/// (the first view to run takes it), after the prepass, before the main opaque pass.
fn probe_update(
    pipeline: Option<ResMut<GiPipeline>>,
    cache: Res<PipelineCache>,
    scene: Res<RaytracingSceneBindings>,
    traced: Res<GiTraced>,
    failed: Res<GiFailed>,
    mut ctx: RenderContext,
) {
    let Some(mut gi) = pipeline else { return };
    let status = match cache.get_compute_pipeline_state(gi.pipeline) {
        CachedPipelineState::Err(bevy_shader::ShaderCacheError::ShaderNotLoaded(_)) => {
            "waiting: shader loading".to_owned()
        }
        CachedPipelineState::Err(e) => format!("pipeline error: {e}"),
        CachedPipelineState::Ok(_) if scene.bind_group.is_none() => {
            "waiting: Solari scene empty (no RaytracingMesh3d with a BLAS yet)".to_owned()
        }
        CachedPipelineState::Ok(_) => "dispatching".to_owned(),
        _ => "waiting: pipeline compiling".to_owned(),
    };
    if gi.status != status && (gi.pending.is_some() || status != "dispatching") {
        if status.starts_with("pipeline error") {
            failed.0.store(true, Ordering::Relaxed);
            log::error!("gi: {status}");
        } else {
            log::info!("gi: {status}");
        }
        gi.status = status;
    }
    let (Some(compute), Some(scene_group)) = (cache.get_compute_pipeline(gi.pipeline), &scene.bind_group) else {
        return;
    };
    let Some((group, workgroups, total)) = gi.pending.take() else { return };
    if gi.clear_irradiance_history {
        if let Some(atlases) = &gi.atlases {
            ctx.command_encoder().clear_buffer(&atlases.irradiance_history, 0, None);
        }
        gi.clear_irradiance_history = false;
    }
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor { label: Some("gi/probe_update"), timestamp_writes: None });
    let span = diagnostics.pass_span(&mut pass, "gi/probe_update");
    pass.set_pipeline(compute);
    pass.set_bind_group(0, scene_group, &[]);
    pass.set_bind_group(1, &group, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
    span.end(&mut pass);
    gi.covered = gi.covered.saturating_add(workgroups);
    if gi.covered >= total {
        traced.0.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    fn single_rig() -> CascadeRig {
        let grid = ol_gi::GiSettings::default().grid();
        CascadeRig::single_fixed(grid.dims, grid.spacing, Vec3::new(1.0, 2.0, 3.0) - grid.extent() * 0.5)
    }

    /// `params.w` (ambient scale, byte 12) and `params.y` (intensity, byte 4) reach the encoded
    /// `GiProbeVolumeUniform` (224 bytes) cleanly.
    #[test]
    fn ambient_scale_and_cascades_reach_the_uniform() {
        let rig = single_rig();
        for scale in [0.0, 0.25, 1.0] {
            let uniform = volume_uniform(&rig, DVec3::ZERO, 1.5, scale, true, false, false, GiDebugView::Irradiance);
            assert_eq!(uniform.params.w, scale);
            assert_eq!(uniform.params.y, 1.5);
            assert_eq!(uniform.counts.x, 1);
            assert_eq!(uniform.counts.y, ol_gi::IRRADIANCE_TEXELS);
            assert_eq!(uniform.counts.z, 1);
            assert_eq!(uniform.counts.w, 1);
            let bytes = uniform_bytes(&uniform);
            assert_eq!(bytes.len(), 224);
            assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1.5);
            assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), scale);
            assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 1);
        }
    }

    /// A changed gain on the same rig triggers a uniform re-upload; an unchanged one does not.
    #[test]
    fn changed_gain_reaches_the_uniform_through_the_update() {
        let rig = single_rig();
        let before = volume_uniform(&rig, DVec3::ZERO, 1.5, 0.0, true, false, false, GiDebugView::Off);
        let uploaded = uniform_bytes(&before);
        assert_eq!(uniform_update(&uploaded, &before), None);
        let tuned = volume_uniform(&rig, DVec3::ZERO, 3.0, 0.1, true, false, false, GiDebugView::Diffuse);
        let bytes = uniform_update(&uploaded, &tuned).expect("a changed gain re-uploads");
        assert_eq!(bytes.len(), 224);
        assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3.0);
        assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), 0.1);
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 2);
        assert_eq!(bytes[32..], uploaded[32..], "cascade descriptors unchanged");
        assert_eq!(uniform_update(&bytes, &tuned), None);
    }

    /// Multi-cascade open-world rig encodes all 4 cascades with distinct spacings and row offsets.
    #[test]
    fn multi_cascade_rig_encodes_four_stacked_cascades() {
        let mut rig = CascadeRig::default_open_world();
        rig.update_camera(DVec3::new(10.0, 2.0, -5.0));
        let u = volume_uniform(&rig, DVec3::ZERO, 1.0, 0.0, true, true, false, GiDebugView::Off);
        assert_eq!(u.counts.x, 4);
        assert_eq!(u.counts.z, 3);
        let gathered = volume_uniform(&rig, DVec3::ZERO, 1.0, 0.0, true, true, true, GiDebugView::Off);
        assert_eq!(gathered.counts.z, 7);
        assert_eq!(u.cascades[0].origin_spacing.w, 1.0);
        assert_eq!(u.cascades[1].origin_spacing.w, 2.0);
        assert_eq!(u.cascades[2].origin_spacing.w, 5.0);
        assert_eq!(u.cascades[3].origin_spacing.w, 14.0);
        assert_eq!(u.cascades[0].dims_row_offset.w, 0);
        assert_eq!(u.cascades[1].dims_row_offset.w, 20);
        assert_eq!(u.cascades[2].dims_row_offset.w, 40);
        assert_eq!(u.cascades[3].dims_row_offset.w, 60);
        assert_eq!(u.cascades[3].scroll_base.w, 9600);
    }

    /// The default volume replaces the ambient inside its box.
    #[test]
    fn default_volume_replaces_the_ambient() {
        assert_eq!(GiVolume::default().ambient_scale, 0.0);
    }

    /// Global lighting jump detection triggers on noon->night, sun-angle jumps, sky EV100 jumps
    /// (twilight/night without sun), and large sun/env-map/ambient intensity steps, while ignoring
    /// steady frames and tiny gradual steps.
    #[test]
    fn lighting_jumped_detects_tod_and_weather_jumps() {
        let noon = LightingSnapshot {
            sun: Some((Vec3::Y, Vec3::splat(80_000.0))),
            env_intensity: 5_000.0,
            sky_ev100: Some(14.0),
            ambient_brightness: 4.0,
        };
        let night = LightingSnapshot {
            sun: None,
            env_intensity: 5.0,
            sky_ev100: Some(4.5),
            ambient_brightness: 4.0,
        };

        assert!(!lighting_jumped(noon, noon), "identical noon frame");
        assert!(!lighting_jumped(night, night), "identical night frame");
        assert!(lighting_jumped(noon, night), "noon -> night jump");
        assert!(lighting_jumped(night, noon), "night -> noon jump");

        // Small 1-degree sun step: dot(cos 1 deg) ≈ 0.99985 >= 0.9985 -> no jump.
        let one_deg = Vec3::new(1f32.to_radians().sin(), 1f32.to_radians().cos(), 0.0);
        let tiny_step = LightingSnapshot {
            sun: Some((one_deg, Vec3::splat(82_000.0))),
            env_intensity: 5_100.0,
            sky_ev100: Some(14.05),
            ambient_brightness: 4.1,
        };
        assert!(!lighting_jumped(noon, tiny_step), "gradual sun/env/ev drift stays steady");

        // 5-degree sun angle jump: dot(cos 5 deg) ≈ 0.9962 < 0.9985 -> jump.
        let five_deg = Vec3::new(5f32.to_radians().sin(), 5f32.to_radians().cos(), 0.0);
        let angle_jump = LightingSnapshot { sun: Some((five_deg, Vec3::splat(80_000.0))), ..noon };
        assert!(lighting_jumped(noon, angle_jump), "5-degree sun snap triggers jump");

        // Large sun irradiance drop (> 25% + 1.0) -> jump.
        let overcast_sun = LightingSnapshot { sun: Some((Vec3::Y, Vec3::splat(30_000.0))), ..noon };
        assert!(lighting_jumped(noon, overcast_sun), "large sun irradiance drop triggers jump");

        // Large env-map intensity jump (> 25% + 1.0) at night -> jump.
        let bright_night = LightingSnapshot { env_intensity: 500.0, ..night };
        assert!(lighting_jumped(night, bright_night), "env-map intensity jump triggers jump");

        // Twilight sky EV100 jump with no sun and constant env_intensity -> jump.
        let dusk = LightingSnapshot { sky_ev100: Some(8.0), ..night };
        assert!(lighting_jumped(night, dusk), "twilight/night EV100 jump triggers jump");

        // Ambient brightness jump with no sky -> jump.
        let dark_ambient = LightingSnapshot { sun: None, env_intensity: 1.0, sky_ev100: None, ambient_brightness: 4.0 };
        let bright_ambient = LightingSnapshot { ambient_brightness: 300.0, ..dark_ambient };
        assert!(lighting_jumped(dark_ambient, bright_ambient), "ambient jump triggers jump");
    }
}
