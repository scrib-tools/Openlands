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
use bevy_light::{DirectionalLight, PointLight, SpotLight};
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
use bevy_solari::scene::{BlasBuildBudget, RaytracingMesh3d, RaytracingSceneBindings};
use bevy_transform::components::GlobalTransform;
use ol_gi::{CascadeDesc, CascadeRig, GiLight, LightTracker, MAX_CASCADES};
use ol_sky_bevy::RenderPathCamera;

use crate::{
    solari_verdict, GiCascades, GiFailed, GiRuntimeConfig, GiSceneStats, GiTraced, GiVolume, GiVoxels, GiWorldOrigin,
    SceneCounts, Verdict,
};

/// Uniform block size (7 x vec4 + 4 x 3 x vec4 = 19 x 16 = 304 bytes, `GiUniforms` in shader).
const UNIFORM_BYTES: u64 = 304;
/// Both atlases: filterable, storage-writable (`Rg16Float` and `Rgb9e5Ufloat` are not core
/// storage formats).
const ATLAS_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
const FLAG_SUN: u32 = 1;
const FLAG_BOUNCE: u32 = 2;
const FLAG_RELOCATION: u32 = 4;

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
            init_pipeline.after(bevy_render::init_gpu_resource::<RaytracingSceneBindings>),
        )
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Render,
            (
                classify_meshes.in_set(RenderSystems::PrepareAssets).before(prepare_assets::<RenderMesh>),
                prepare.in_set(RenderSystems::PrepareBindGroups),
                scene_stats.in_set(RenderSystems::PrepareBindGroups),
            ),
        )
        .add_systems(Core3d, probe_update.after(Core3dSystems::Prepass).before(Core3dSystems::MainPass));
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
struct RigExtract {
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
struct ExtractedGi {
    rig: Option<RigExtract>,
    /// World-space coordinates (f64) of render-space `(0, 0, 0)`.
    world_origin: DVec3,
    /// Active render-path camera position in render space.
    camera_render: Vec3,
    lights: Vec<GiLight>,
    changed: u32,
    sun: Option<(Vec3, Vec3)>,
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
    Query<'static, 'static, (&'static RenderEntity, &'static GlobalTransform, Option<&'static RenderLayers>), With<RenderPathCamera>>,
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
    config: Extract<Option<Res<GiRuntimeConfig>>>,
    world_origin: Extract<Option<Res<GiWorldOrigin>>>,
    cameras: CameraQuery,
    pipeline: Option<Res<GiPipeline>>,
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
    let relocation = config.as_ref().is_none_or(|c| c.relocation_enabled);
    if let (Some(cfg), Some(budget)) = (config.as_ref(), blas_budget.as_deref_mut()) {
        let cap = cfg.blas_max_builds_per_frame.max(1);
        if budget.max_meshes_per_frame != cap {
            budget.max_meshes_per_frame = cap;
        }
    }
    out.world_origin = world_origin.as_ref().map_or(DVec3::ZERO, |o| o.0);
    out.camera_render = cameras.iter().next().map_or(Vec3::ZERO, |(_, t, _)| t.translation());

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
            })
        });

    let bindings = pipeline.as_ref().and_then(|gi| gi.atlases.as_ref()).filter(|atlases| {
        traced.0.load(Ordering::Relaxed) && out.rig.as_ref().is_some_and(|r| atlases.key == r.key())
    });
    for (render_entity, _, _) in &cameras {
        let Ok(mut view) = commands.get_entity(render_entity.id()) else { continue };
        match bindings {
            Some(atlases) => {
                view.try_insert(GiProbeVolumeView(atlases.bindings.clone()));
            }
            None => {
                view.try_remove::<GiProbeVolumeView>();
            }
        }
    }

    out.lights.clear();
    out.changed = 0;
    out.sun = None;
    let Some(rig) = out.rig.as_ref() else {
        return;
    };
    let view = cameras
        .iter()
        .fold(RenderLayers::none(), |all, (_, _, layers)| all.union(layers.unwrap_or(&RenderLayers::default())));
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

#[derive(Resource)]
struct GiPipeline {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    frame: u32,
    atlases: Option<Atlases>,
    directions: Option<(u32, Buffer)>,
    status: String,
    covered: u32,
    pending: Option<(BindGroup, u32, u32)>,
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
        pending: None,
    });
}

/// Builds the PBR view uniform (`GiProbeVolumeUniform`) from the current cascade rig state.
/// `sky_occlusion`: true for exterior `GiCascades` (where DDGI sky-hit visibility occludes
/// outdoor sky IBL specular and aerial/fog), false for separate-interior `GiVolume`.
fn volume_uniform(
    rig: &CascadeRig,
    world_origin: DVec3,
    intensity: f32,
    ambient_scale: f32,
    relocation: bool,
    sky_occlusion: bool,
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
    let flags = u32::from(relocation) | (u32::from(sky_occlusion) << 1);
    #[allow(clippy::cast_precision_loss)] // 14
    GiProbeVolumeUniform {
        params: Vec4::new(
            0.75 * ol_gi::SELF_SHADOW_BIAS,
            intensity,
            ol_gi::VISIBILITY_TEXELS as f32,
            ambient_scale,
        ),
        counts: UVec4::new(count, ol_gi::IRRADIANCE_TEXELS, flags, 0),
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
    let u = volume_uniform(&rig, world_origin, extract.intensity, extract.ambient_scale, extract.relocation, sky_occlusion);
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
    bytes.extend(floats(&[0.75 * ol_gi::SELF_SHADOW_BIAS, 1.5 * 3f32.sqrt(), 0.0, 0.0]));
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
    solari_scene: Option<Res<RaytracingSceneBindings>>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    traced: Res<GiTraced>,
) {
    let Some(mut gi) = pipeline else { return };
    gi.pending = None;
    let Some(extract) = extracted.rig.as_ref() else {
        gi.atlases = None;
        return;
    };
    if cache.get_compute_pipeline(gi.pipeline).is_none() {
        return;
    }
    let key = extract.key();
    if gi.atlases.as_ref().is_none_or(|a| a.key != key) {
        gi.atlases = Some(make_atlases(&device, extract, extracted.world_origin, extracted.camera_render));
        gi.covered = 0;
        traced.0.store(false, Ordering::Relaxed);
    }
    let rays = extract.rays.clamp(1, ol_gi::MAX_RAYS);
    if gi.directions.as_ref().is_none_or(|d| d.0 != rays) {
        let dirs: Vec<f32> = ol_gi::fibonacci_sphere(rays).iter().flat_map(|d| [d.x, d.y, d.z, 0.0]).collect();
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
        | if extract.relocation { FLAG_RELOCATION } else { 0 };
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

    // Refresh view uniform whenever cascades scrolled, floating origin shifted, or tunables changed.
    let sky_occlusion = matches!(extract.kind, GridKind::ToroidalCascades { .. });
    let view_uniform = volume_uniform(
        &atlases.rig,
        extracted.world_origin,
        extract.intensity,
        extract.ambient_scale,
        extract.relocation,
        sky_occlusion,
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

    let dispatch = atlases.rig.build_dispatch(extract.probes_per_frame);
    let workgroups = u32::try_from(dispatch.len()).unwrap_or(0);
    if workgroups == 0 {
        return;
    }

    let cascade_count = u32::try_from(atlases.rig.len().min(MAX_GI_CASCADES)).unwrap_or(0);
    let bytes = pack_compute_uniforms(
        cascade_count,
        rays,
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
            let uniform = volume_uniform(&rig, DVec3::ZERO, 1.5, scale, true, false);
            assert_eq!(uniform.params.w, scale);
            assert_eq!(uniform.params.y, 1.5);
            assert_eq!(uniform.counts.x, 1);
            assert_eq!(uniform.counts.y, ol_gi::IRRADIANCE_TEXELS);
            assert_eq!(uniform.counts.z, 1);
            let bytes = uniform_bytes(&uniform);
            assert_eq!(bytes.len(), 224);
            assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1.5);
            assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), scale);
        }
    }

    /// A changed gain on the same rig triggers a uniform re-upload; an unchanged one does not.
    #[test]
    fn changed_gain_reaches_the_uniform_through_the_update() {
        let rig = single_rig();
        let before = volume_uniform(&rig, DVec3::ZERO, 1.5, 0.0, true, false);
        let uploaded = uniform_bytes(&before);
        assert_eq!(uniform_update(&uploaded, &before), None);
        let tuned = volume_uniform(&rig, DVec3::ZERO, 3.0, 0.1, true, false);
        let bytes = uniform_update(&uploaded, &tuned).expect("a changed gain re-uploads");
        assert_eq!(bytes.len(), 224);
        assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3.0);
        assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), 0.1);
        assert_eq!(bytes[32..], uploaded[32..], "cascade descriptors unchanged");
        assert_eq!(uniform_update(&bytes, &tuned), None);
    }

    /// Multi-cascade open-world rig encodes all 4 cascades with distinct spacings and row offsets.
    #[test]
    fn multi_cascade_rig_encodes_four_stacked_cascades() {
        let mut rig = CascadeRig::default_open_world();
        rig.update_camera(DVec3::new(10.0, 2.0, -5.0));
        let u = volume_uniform(&rig, DVec3::ZERO, 1.0, 0.0, true, true);
        assert_eq!(u.counts.x, 4);
        assert_eq!(u.counts.z, 3);
        assert_eq!(u.cascades[0].origin_spacing.w, 1.0);
        assert_eq!(u.cascades[1].origin_spacing.w, 2.5);
        assert_eq!(u.cascades[2].origin_spacing.w, 6.0);
        assert_eq!(u.cascades[3].origin_spacing.w, 16.0);
        assert_eq!(u.cascades[0].dims_row_offset.w, 0);
        assert_eq!(u.cascades[1].dims_row_offset.w, 16);
        assert_eq!(u.cascades[2].dims_row_offset.w, 32);
        assert_eq!(u.cascades[3].dims_row_offset.w, 48);
        assert_eq!(u.cascades[3].scroll_base.w, 6144);
    }

    /// The default volume replaces the ambient inside its box.
    #[test]
    fn default_volume_replaces_the_ambient() {
        assert_eq!(GiVolume::default().ambient_scale, 0.0);
    }
}
