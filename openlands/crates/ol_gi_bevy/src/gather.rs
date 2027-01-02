//! The final gather (`docs/specs/gi-final-gather.md`): one ray per low-resolution pixel, its hit lit via
//! `hit_shading.wesl` + spatial-hash `world_cache` (or DDGI probes), then denoised with chroma-preserving L1 ZH
//! direction and upsampled into the textures forward materials read in place of the probes. Runs after `gi/probe_update`.

use bevy_asset::{load_embedded_asset, AssetServer, RenderAssetUsages};
use bevy_camera::MainPassResolutionOverride;
use bevy_core_pipeline::prepass::ViewPrepassTextures;
use bevy_ecs::prelude::*;
use bevy_image::{CompressedImageFormats, Image, ImageSampler, ImageType};
use bevy_math::{DVec3, UVec2, UVec4, Vec3, Vec4};
use bevy_pbr::GiProbeVolumeView;
use bevy_render::camera::{ExtractedCamera, TemporalJitter};
use bevy_render::diagnostic::{DiagnosticsRecorder, RecordDiagnostics};
use bevy_render::render_resource::binding_types::{
    texture_2d, texture_2d_array, texture_depth_2d, texture_storage_2d, uniform_buffer, uniform_buffer_sized,
};
use bevy_render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor, BufferInitDescriptor,
    BufferUsages, CachedComputePipelineId, CommandEncoder, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
    PipelineCache, ShaderStages, StorageTextureAccess, TextureDataOrder, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};
use bevy_render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy_render::view::{ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy_solari::scene::RaytracingSceneBindings;

use crate::render::{ExtractedGi, GatherReset, GiPipeline};
use crate::world_cache::{WorldCacheBuffers, WorldCachePipelines};
use crate::{GatherSettings, GiDebugView};

/// `GatherUniforms` in `gather_types.wesl` (6 x vec4 = 96 bytes).
const UNIFORM_BYTES: u64 = 96;
/// `debug_params` in `gather_debug.wesl` (1 x vec4<u32> = 16 bytes).
// tunables: const (uniform size)
const DEBUG_PARAMS_BYTES: u64 = 16;
/// Bounce limit for `gi.debug = reference` progressive Lambertian path tracer.
// tunables: const (reference path tracer bounce limit)
const REFERENCE_MAX_BOUNCES: u32 = 8;
const FLAG_RESET: u32 = 1;
const FLAG_CACHE_BOUNCE: u32 = 2;
const FLAG_SPECK_GUARD: u32 = 4;
const FLAG_WORLD_CACHE: u32 = 8;
/// Most a-trous passes (tap spacings 1, 2, 4, 8, 16 cells).
// tunables: const (capacity)
pub(crate) const MAX_BLUR_PASSES: u32 = 5;
/// Floor for `view.exposure` when pre-exposing and rescaling temporal history.
// tunables: const (numerical floor)
const MIN_EXPOSURE: f32 = 1e-6;

/// Spatio-temporal blue noise (NVIDIA STBN, 128² × 32 layers, Wolfe et al. 2022), read from our
/// vendored Bevy copy (MIT/Apache with Bevy) so it is ready on frame 0 even when `bevy_pbr`'s
/// `bluenoise_texture` feature is off.
const STBN_KTX2: &[u8] = include_bytes!("../../../vendor/bevy_pbr/src/bluenoise/stbn.ktx2");

/// Cells for a view of `size` pixels, `per_ray` pixels a cell along one side.
pub(crate) fn cells(size: UVec2, per_ray: u32) -> UVec2 {
    UVec2::new(size.x.div_ceil(per_ray), size.y.div_ceil(per_ray)).max(UVec2::ONE)
}

/// Deterministic cell center offset inside a `side x side` cell (`side / 2`), keeping stationary
/// reprojection 1:1 on integer cell coordinates (no grid-phase swimming) while STBN + R2 rotates
/// ray directions across frames.
pub(crate) fn cell_jitter(side: u32, _frame: u32) -> UVec2 {
    UVec2::splat(side / 2)
}

/// Uploads the embedded 128² × 32 STBN 2D array texture synchronously on `RenderStartup` (falls
/// back to a 1×1×2 dummy if KTX2 decode is unavailable; the trace shader then uses R2).
fn make_blue_noise(device: &RenderDevice, queue: &RenderQueue) -> TextureView {
    let decoded = Image::from_buffer(
        STBN_KTX2,
        ImageType::Extension("ktx2"),
        CompressedImageFormats::NONE,
        false,
        ImageSampler::Default,
        RenderAssetUsages::RENDER_WORLD,
    );
    let (desc, data) = match decoded {
        Ok(image) if image.data.is_some() => {
            let mut desc = image.texture_descriptor;
            desc.label = Some("gi_gather_stbn");
            desc.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
            (desc, image.data.unwrap_or_default())
        }
        Err(e) => {
            log::warn!("gi gather blue noise: {e}; trace falls back to R2 sequence");
            (
                TextureDescriptor {
                    label: Some("gi_gather_stbn_fallback"),
                    size: Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                vec![0u8; 8],
            )
        }
        Ok(_) => (
            TextureDescriptor {
                label: Some("gi_gather_stbn_fallback"),
                size: Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            vec![0u8; 8],
        ),
    };
    device
        .create_texture_with_data(queue, &desc, TextureDataOrder::LayerMajor, &data)
        .create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..TextureViewDescriptor::default()
        })
}

struct Targets {
    trace: TextureView,
    trace_dir: TextureView,
    /// Last and this frame's, swapped each frame.
    guide: [TextureView; 2],
    light: [TextureView; 2],
    light_l1: [TextureView; 2],
    moments: [TextureView; 2],
    noise: TextureView,
    /// What each blur pass leaves of it.
    noise_left: [TextureView; 2],
    blur: [TextureView; 2],
    blur_l1: [TextureView; 2],
    full: TextureView,
    full_l1: TextureView,
}

/// Lazily allocated progressive ground-truth path-tracer accumulator (`gi.debug = reference`).
struct ReferenceState {
    accum: [TextureView; 2],
    flip: usize,
    samples: u32,
    size: UVec2,
    last_camera: [Vec4; 3],
    last_origin: DVec3,
}

/// One view's textures and what its last frame looked like.
struct GatherView {
    entity: Entity,
    /// The full viewport and the cell size the textures were made for.
    key: (UVec2, u32),
    targets: Targets,
    world_cache: WorldCacheBuffers,
    reference: Option<ReferenceState>,
    /// The render world binds the full-size textures at the next extraction; only then may the materials read them.
    bound: bool,
    flip: usize,
    last_cells: UVec2,
    last_origin: DVec3,
    last_jitter: UVec2,
    last_cam_jitter: bevy_math::Vec2,
    last_debug_view: GiDebugView,
    /// Exposure the stored `light` / `light_l1` / `moments` history was pre-exposed with.
    prev_exposure: Option<f32>,
    fresh: bool,
}

/// This frame's numbers, set by [`prepare`] for [`gather`].
struct GatherFrame {
    size: UVec2,
    cells: UVec2,
    blur_passes: u32,
    world_cache: bool,
    wc_clear: bool,
    debug_view: GiDebugView,
}

#[derive(Resource)]
pub(crate) struct Gather {
    trace_layout: BindGroupLayoutDescriptor,
    temporal_layout: BindGroupLayoutDescriptor,
    blur_layout: BindGroupLayoutDescriptor,
    upsample_layout: BindGroupLayoutDescriptor,
    debug_history_layout: BindGroupLayoutDescriptor,
    debug_mismatch_layout: BindGroupLayoutDescriptor,
    reference_layout: BindGroupLayoutDescriptor,
    trace: CachedComputePipelineId,
    temporal: CachedComputePipelineId,
    history_fix: CachedComputePipelineId,
    blur: CachedComputePipelineId,
    upsample: CachedComputePipelineId,
    debug_history: CachedComputePipelineId,
    debug_mismatch: CachedComputePipelineId,
    reference: CachedComputePipelineId,
    world_cache: WorldCachePipelines,
    blue_noise: TextureView,
    uniform: Buffer,
    debug_params: Buffer,
    steps: Vec<Buffer>,
    view: Option<GatherView>,
    frame: Option<GatherFrame>,
    count: u32,
    warned: bool,
}

impl Gather {
    /// The L0 gather texture the view binds beside the probes, once it exists.
    pub(crate) fn output(&self) -> Option<&TextureView> {
        self.view.as_ref().map(|v| &v.targets.full)
    }

    /// The L1 directional gather texture the view binds beside the probes, once it exists.
    pub(crate) fn output_l1(&self) -> Option<&TextureView> {
        self.view.as_ref().map(|v| &v.targets.full_l1)
    }

    /// Embedded STBN spatiotemporal blue noise shared with glossy reflections.
    pub(crate) fn blue_noise(&self) -> &TextureView {
        &self.blue_noise
    }

    fn pipelines_ready(&self, cache: &PipelineCache) -> bool {
        [
            self.trace,
            self.temporal,
            self.history_fix,
            self.blur,
            self.upsample,
            self.debug_history,
            self.debug_mismatch,
            self.reference,
        ]
        .iter()
        .all(|p| cache.get_compute_pipeline(*p).is_some())
            && self.world_cache.ready(cache)
    }

    /// Whether the materials read the gather this frame.
    pub(crate) fn active(&self) -> bool {
        self.frame.is_some() && self.view.as_ref().is_some_and(|v| v.bound)
    }
}

fn make_layouts() -> [BindGroupLayoutDescriptor; 4] {
    let float = || texture_2d(TextureSampleType::Float { filterable: false });
    let float_array = || texture_2d_array(TextureSampleType::Float { filterable: false });
    let uint = || texture_2d(TextureSampleType::Uint);
    let write = |format| texture_storage_2d(format, StorageTextureAccess::WriteOnly);
    let block = || uniform_buffer_sized(false, std::num::NonZeroU64::new(UNIFORM_BYTES));
    let compute = ShaderStages::COMPUTE;
    let half4 = TextureFormat::Rgba16Float;
    let trace_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_trace",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                write(half4),
                float_array(),
                write(TextureFormat::Rgba8Unorm),
            ),
        ),
    );
    let temporal_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_temporal",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                float(),
                float(),
                uint(),
                float(),
                float(),
                write(TextureFormat::Rgba32Uint),
                write(half4),
                write(TextureFormat::Rgba32Float),
                write(TextureFormat::R32Float),
                float(),
                float(),
                write(half4),
            ),
        ),
    );
    let blur_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_blur",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                block(),
                uniform_buffer_sized(false, std::num::NonZeroU64::new(16)),
                uint(),
                float(),
                float(),
                write(half4),
                write(TextureFormat::R32Float),
                float(),
                float(),
                write(half4),
            ),
        ),
    );
    let upsample_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_upsample",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                uint(),
                float(),
                write(half4),
                float(),
                float(),
                write(half4),
            ),
        ),
    );
    [trace_layout, temporal_layout, blur_layout, upsample_layout]
}

fn make_debug_layouts() -> [BindGroupLayoutDescriptor; 3] {
    let float = || texture_2d(TextureSampleType::Float { filterable: false });
    let write = |format| texture_storage_2d(format, StorageTextureAccess::WriteOnly);
    let block = || uniform_buffer_sized(false, std::num::NonZeroU64::new(UNIFORM_BYTES));
    let params = || uniform_buffer_sized(false, std::num::NonZeroU64::new(DEBUG_PARAMS_BYTES));
    let compute = ShaderStages::COMPUTE;
    let half4 = TextureFormat::Rgba16Float;
    let history_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_debug_history",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                write(half4),
            ),
        ),
    );
    let mismatch_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_debug_mismatch",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                params(),
                texture_depth_2d(),
                float(),
                write(half4),
            ),
        ),
    );
    let reference_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_reference",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                params(),
                texture_depth_2d(),
                float(),
                write(half4),
                float(),
                write(TextureFormat::Rgba32Float),
            ),
        ),
    );
    [history_layout, mismatch_layout, reference_layout]
}

pub(crate) fn init(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    scene: Res<RaytracingSceneBindings>,
    probes: Res<GiPipeline>,
    assets: Res<AssetServer>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let [trace_layout, temporal_layout, blur_layout, upsample_layout] = make_layouts();
    let [debug_history_layout, debug_mismatch_layout, reference_layout] = make_debug_layouts();
    let world_cache = WorldCachePipelines::new(&cache, &scene, &probes, assets.as_ref());
    let trace_shader = load_embedded_asset!(assets.as_ref(), "gather_trace.wesl");
    let denoise_shader = load_embedded_asset!(assets.as_ref(), "gather_denoise.wesl");
    let debug_shader = load_embedded_asset!(assets.as_ref(), "gather_debug.wesl");
    let trace = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_gather_trace".into()),
        layout: vec![
            scene.bind_group_layout.clone(),
            probes.layout.clone(),
            world_cache.query_layout.clone(),
            trace_layout.clone(),
        ],
        shader: trace_shader,
        entry_point: Some("trace".into()),
        ..ComputePipelineDescriptor::default()
    });
    let denoise = |label: &'static str, entry: &'static str, layout: &BindGroupLayoutDescriptor| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![layout.clone()],
            shader: denoise_shader.clone(),
            entry_point: Some(entry.into()),
            ..ComputePipelineDescriptor::default()
        })
    };
    let temporal = denoise("gi_gather_temporal", "temporal", &temporal_layout);
    let history_fix = denoise("gi_gather_history_fix", "history_fix", &blur_layout);
    let blur = denoise("gi_gather_blur", "atrous", &blur_layout);
    let upsample = denoise("gi_gather_upsample", "upsample", &upsample_layout);
    let debug_history = denoise("gi_gather_debug_history", "debug_history", &debug_history_layout);
    let debug_rt = |label: &'static str, entry: &'static str, layout: &BindGroupLayoutDescriptor| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![scene.bind_group_layout.clone(), probes.layout.clone(), layout.clone()],
            shader: debug_shader.clone(),
            entry_point: Some(entry.into()),
            ..ComputePipelineDescriptor::default()
        })
    };
    let debug_mismatch = debug_rt("gi_gather_debug_mismatch", "debug_mismatch", &debug_mismatch_layout);
    let reference = debug_rt("gi_gather_reference", "reference_trace", &reference_layout);
    let blue_noise = make_blue_noise(&device, &queue);
    let uniform = device.create_buffer(&BufferDescriptor {
        label: Some("gi_gather"),
        size: UNIFORM_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let debug_params = device.create_buffer(&BufferDescriptor {
        label: Some("gi_gather_debug_params"),
        size: DEBUG_PARAMS_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let steps = (0..MAX_BLUR_PASSES)
        .map(|i| {
            device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("gi_gather_blur_step"),
                contents: &[1u32 << i, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                usage: BufferUsages::UNIFORM,
            })
        })
        .collect();
    commands.insert_resource(Gather {
        trace_layout,
        temporal_layout,
        blur_layout,
        upsample_layout,
        debug_history_layout,
        debug_mismatch_layout,
        reference_layout,
        trace,
        temporal,
        history_fix,
        blur,
        upsample,
        debug_history,
        debug_mismatch,
        reference,
        world_cache,
        blue_noise,
        uniform,
        debug_params,
        steps,
        view: None,
        frame: None,
        count: 0,
        warned: false,
    });
}

fn make_reference_state(device: &RenderDevice, size: UVec2, camera: [Vec4; 3], origin: DVec3) -> ReferenceState {
    let tex = |label: &'static str| {
        device
            .create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d { width: size.x.max(1), height: size.y.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default())
    };
    ReferenceState {
        accum: [tex("gi_gather_ref_a"), tex("gi_gather_ref_b")],
        flip: 0,
        samples: 0,
        size,
        last_camera: camera,
        last_origin: origin,
    }
}

fn make_targets(device: &RenderDevice, size: UVec2, per_ray: u32) -> Targets {
    let texture = |label: &'static str, size: UVec2, format: TextureFormat| {
        device
            .create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default())
    };
    let low = cells(size, per_ray);
    let half4 = TextureFormat::Rgba16Float;
    let pair = |label, format| [texture(label, low, format), texture(label, low, format)];
    Targets {
        trace: texture("gi_gather_trace", low, half4),
        trace_dir: texture("gi_gather_trace_dir", low, TextureFormat::Rgba8Unorm),
        guide: pair("gi_gather_guide", TextureFormat::Rgba32Uint),
        light: pair("gi_gather_light", half4),
        light_l1: pair("gi_gather_light_l1", half4),
        moments: pair("gi_gather_moments", TextureFormat::Rgba32Float),
        noise: texture("gi_gather_noise", low, TextureFormat::R32Float),
        noise_left: pair("gi_gather_noise_left", TextureFormat::R32Float),
        blur: pair("gi_gather_blur", half4),
        blur_l1: pair("gi_gather_blur_l1", half4),
        full: texture("gi_gather_full", size, half4),
        full_l1: texture("gi_gather_full_l1", size, half4),
    }
}

type GatherViews<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ExtractedCamera,
        &'static ViewPrepassTextures,
        Option<&'static MainPassResolutionOverride>,
        Option<&'static TemporalJitter>,
    ),
    With<GiProbeVolumeView>,
>;

fn ensure_gather_view<'a>(
    slot: &'a mut Option<GatherView>,
    entity: Entity,
    key: (UVec2, u32),
    sizes: (UVec2, UVec2),
    extracted: &ExtractedGi,
    count: u32,
    device: &RenderDevice,
) -> &'a mut GatherView {
    let (full, per_ray) = key;
    let (size, low) = sizes;
    if slot.as_ref().is_none_or(|v| v.entity != entity || v.key != key) {
        *slot = Some(GatherView {
            entity,
            key,
            targets: make_targets(device, full.max(UVec2::ONE), per_ray),
            world_cache: WorldCacheBuffers::new(device),
            reference: None,
            bound: false,
            flip: 0,
            last_cells: low,
            last_origin: extracted.world_origin,
            last_jitter: cell_jitter(per_ray, count),
            last_cam_jitter: bevy_math::Vec2::ZERO,
            last_debug_view: extracted.debug_view,
            prev_exposure: None,
            fresh: true,
        });
        log::info!("gi: final gather {}x{} rays for {}x{} pixels", low.x, low.y, size.x, size.y);
    } else if let Some(view) = slot.as_mut() {
        view.bound = true;
    }
    slot.as_mut().expect("gather view initialized")
}

/// Lazily allocates `Rgba32Float` reference accumulator textures while `gi.debug = reference`
/// and frees them immediately when another debug view is active. Returns the 1-based sample index.
fn update_reference_state(
    view: &mut GatherView,
    debug_view: GiDebugView,
    size: UVec2,
    probe_reset: GatherReset,
    extracted: &ExtractedGi,
    device: &RenderDevice,
) -> u32 {
    if debug_view != GiDebugView::Reference {
        view.reference = None;
        return 0;
    }
    if view.reference.as_ref().is_none_or(|r| r.size != size) {
        view.reference = Some(make_reference_state(device, size, extracted.camera_affine, extracted.world_origin));
    }
    let r = view.reference.as_mut().expect("reference state allocated");
    let ref_reset = probe_reset != GatherReset::None
        || r.last_camera != extracted.camera_affine
        || r.last_origin != extracted.world_origin
        || r.samples == 0;
    r.samples = if ref_reset { 1 } else { r.samples.saturating_add(1) };
    r.flip ^= 1;
    r.last_camera = extracted.camera_affine;
    r.last_origin = extracted.world_origin;
    r.samples
}

fn history_exposure_ratio(prev: Option<f32>, cur: f32, reset: bool) -> f32 {
    if reset {
        return 1.0;
    }
    prev.map(|p| cur / p.max(MIN_EXPOSURE)).filter(|r| r.is_finite() && *r > 0.0).unwrap_or(1.0)
}

#[allow(clippy::too_many_arguments)]
/// Runs immediately after the probes' `prepare` so same-frame lighting/worldspace resets fire
/// without lag, then syncs [`Gather::active`] and directional mode into the view uniform.
pub(crate) fn prepare(
    extracted: Res<ExtractedGi>,
    probes: Option<ResMut<GiPipeline>>,
    scene: Res<RaytracingSceneBindings>,
    gather: Option<ResMut<Gather>>,
    views: GatherViews,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let (Some(mut gather), Some(mut probes)) = (gather, probes) else { return };
    gather.frame = None;
    let probe_reset = probes.take_gather_reset();
    let settings: GatherSettings = extracted.gather;
    let on = settings.enabled && extracted.rig.is_some() && scene.bind_group.is_some();
    let Some((entity, camera, prepass, scaled, temporal_jitter)) = views.iter().next().filter(|_| on) else {
        // Off: the memory goes back, and the next start is a fresh one.
        gather.view = None;
        probes.sync_gather_flag(false, false, &queue);
        return;
    };
    let textures = (prepass.depth_only_view(), &prepass.normal, &prepass.motion_vectors);
    let (Some(_), Some(normal), Some(_), Some(full)) = (textures.0, textures.1, textures.2, camera.physical_viewport_size) else {
        probes.sync_gather_flag(false, false, &queue);
        return;
    };
    if normal.texture.texture.sample_count() != 1 {
        if !gather.warned {
            gather.warned = true;
            log::warn!("gi: the final gather needs MSAA off; surfaces read the probes");
        }
        probes.sync_gather_flag(false, false, &queue);
        return;
    }
    if !gather.pipelines_ready(&cache) {
        probes.sync_gather_flag(false, false, &queue);
        return;
    }
    let per_ray = settings.pixels_per_ray.max(1);
    let size = scaled.map_or(full, |s| s.0).min(full).max(UVec2::ONE);
    let low = cells(size, per_ray);
    let debug_view = extracted.debug_view;
    let init_count = gather.count;
    let _ = ensure_gather_view(&mut gather.view, entity, (full, per_ray), (size, low), &extracted, init_count, &device);
    gather.count = gather.count.wrapping_add(1);
    let count = gather.count;
    let cur_jitter = cell_jitter(per_ray, count);
    let cur_cam_jitter = temporal_jitter.map_or(bevy_math::Vec2::ZERO, |j| j.offset);
    let Some(view) = gather.view.as_mut() else { return };
    view.flip ^= 1;
    let left_override = matches!(view.last_debug_view, GiDebugView::Reference | GiDebugView::TracedMismatch)
        && !matches!(debug_view, GiDebugView::Reference | GiDebugView::TracedMismatch);
    let reset = view.fresh || probe_reset != GatherReset::None || left_override;
    let use_wc = settings.cache_bounce && settings.world_cache;
    // Full buffer clear only on cold start / worldspace change; lighting jumps keep existing
    // world_cache geometry and reset cached radiance in-place (`wc_reset`) for 1-frame recovery.
    let wc_clear = use_wc && (view.fresh || probe_reset == GatherReset::Full || !view.world_cache.was_enabled);
    let wc_reset = use_wc && reset && !wc_clear;
    let flags = if reset { FLAG_RESET } else { 0 }
        | if settings.cache_bounce { FLAG_CACHE_BOUNCE } else { 0 }
        | if settings.speck_guard { FLAG_SPECK_GUARD } else { 0 }
        | if use_wc { FLAG_WORLD_CACHE } else { 0 };
    let cur_exposure = camera.exposure.max(MIN_EXPOSURE);
    let exposure_ratio = history_exposure_ratio(view.prev_exposure, cur_exposure, reset);
    let shift: Vec3 = (view.last_origin - extracted.world_origin).as_vec3();
    let cam_jitter = Vec4::new(cur_cam_jitter.x, cur_cam_jitter.y, view.last_cam_jitter.x, view.last_cam_jitter.y);
    let bytes = pack(
        UVec4::new(low.x, low.y, per_ray, count),
        UVec4::new(view.last_cells.x, view.last_cells.y, settings.history_frames.max(1), flags),
        shift,
        exposure_ratio,
        extracted.camera_render,
        UVec4::new(cur_jitter.x, cur_jitter.y, view.last_jitter.x, view.last_jitter.y),
        cam_jitter,
    );
    let ref_sample = update_reference_state(view, debug_view, size, probe_reset, &extracted, &device);
    let debug_bytes: Vec<u8> = [ref_sample, REFERENCE_MAX_BOUNCES, count, 0u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    view.world_cache.write_uniform(&queue, extracted.camera_render, shift, extracted.world_origin, count, wc_clear || wc_reset);
    view.world_cache.was_enabled = use_wc;
    view.fresh = false;
    view.last_cells = low;
    view.last_origin = extracted.world_origin;
    view.last_jitter = cur_jitter;
    view.last_cam_jitter = cur_cam_jitter;
    view.last_debug_view = debug_view;
    view.prev_exposure = Some(cur_exposure);
    queue.write_buffer(&gather.debug_params, 0, &debug_bytes);
    queue.write_buffer(&gather.uniform, 0, &bytes);
    gather.frame = Some(GatherFrame {
        size,
        cells: low,
        blur_passes: settings.blur_passes.min(MAX_BLUR_PASSES),
        world_cache: use_wc,
        wc_clear,
        debug_view,
    });
    probes.sync_gather_flag(gather.active(), settings.directional && debug_view != GiDebugView::Reference, &queue);
}

fn pack(
    grid: UVec4,
    history: UVec4,
    origin_shift: Vec3,
    exposure_ratio: f32,
    camera: Vec3,
    jitter: UVec4,
    cam_jitter: Vec4,
) -> Vec<u8> {
    let mut bytes: Vec<u8> = grid.to_array().into_iter().chain(history.to_array()).flat_map(u32::to_le_bytes).collect();
    bytes.extend(
        [origin_shift.extend(exposure_ratio), camera.extend(0.0)]
            .iter()
            .flat_map(Vec4::to_array)
            .flat_map(f32::to_le_bytes),
    );
    bytes.extend(jitter.to_array().into_iter().flat_map(u32::to_le_bytes));
    bytes.extend(cam_jitter.to_array().into_iter().flat_map(f32::to_le_bytes));
    debug_assert_eq!(bytes.len() as u64, UNIFORM_BYTES);
    bytes
}

#[allow(clippy::too_many_arguments)]
fn dispatch_debug_override(
    gather: &Gather,
    state: &GatherView,
    frame: &GatherFrame,
    offset: u32,
    scene_group: &BindGroup,
    probe_group: &BindGroup,
    view_uniform: &bevy_render::render_resource::BindingResource,
    depth: &TextureView,
    normal: &TextureView,
    cache: &PipelineCache,
    device: &RenderDevice,
    encoder: &mut CommandEncoder,
    diagnostics: Option<&DiagnosticsRecorder>,
) -> bool {
    let full = frame.size.map(|v| v.div_ceil(8));
    let block = gather.uniform.as_entire_binding();
    let params = gather.debug_params.as_entire_binding();
    match frame.debug_view {
        GiDebugView::TracedMismatch => {
            let Some(pipe) = cache.get_compute_pipeline(gather.debug_mismatch) else { return true };
            let bg = device.create_bind_group(
                "gi_gather_debug_mismatch",
                &cache.get_bind_group_layout(&gather.debug_mismatch_layout),
                &BindGroupEntries::sequential((view_uniform.clone(), block, params, depth, normal, &state.targets.full)),
            );
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("gi/debug_mismatch"),
                timestamp_writes: None,
            });
            let span = diagnostics.pass_span(&mut pass, "gi/debug_mismatch");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, scene_group, &[]);
            pass.set_bind_group(1, probe_group, &[]);
            pass.set_bind_group(2, &bg, &[offset]);
            pass.dispatch_workgroups(full.x, full.y, 1);
            span.end(&mut pass);
            true
        }
        GiDebugView::Reference => {
            let (Some(pipe), Some(r)) = (cache.get_compute_pipeline(gather.reference), state.reference.as_ref()) else {
                return true;
            };
            let (r_now, r_prev) = (r.flip, r.flip ^ 1);
            let bg = device.create_bind_group(
                "gi_gather_reference",
                &cache.get_bind_group_layout(&gather.reference_layout),
                &BindGroupEntries::sequential((
                    view_uniform.clone(),
                    block,
                    params,
                    depth,
                    normal,
                    &state.targets.full,
                    &r.accum[r_prev],
                    &r.accum[r_now],
                )),
            );
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("gi/reference_trace"),
                timestamp_writes: None,
            });
            let span = diagnostics.pass_span(&mut pass, "gi/reference_trace");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, scene_group, &[]);
            pass.set_bind_group(1, probe_group, &[]);
            pass.set_bind_group(2, &bg, &[offset]);
            pass.dispatch_workgroups(full.x, full.y, 1);
            span.end(&mut pass);
            true
        }
        _ => false,
    }
}

/// World cache update, trace, denoise, upsample, each with its GPU timer (`render/gi/*/elapsed_gpu`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // one bind group per pass, in order
pub(crate) fn gather(
    view: ViewQuery<(Entity, &ViewPrepassTextures, &ViewUniformOffset), With<GiProbeVolumeView>>,
    gather: Option<Res<Gather>>,
    probes: Option<Res<GiPipeline>>,
    scene: Res<RaytracingSceneBindings>,
    uniforms: Res<ViewUniforms>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (Some(gather), Some(probes)) = (gather, probes) else { return };
    let (entity, prepass, offset) = view.into_inner();
    let (Some(frame), Some(state)) = (&gather.frame, gather.view.as_ref().filter(|v| v.entity == entity)) else { return };
    let (Some(scene_group), Some(probe_group)) = (&scene.bind_group, &probes.group) else { return };
    let (Some(depth), Some(normal), Some(motion)) = (prepass.depth_only_view(), &prepass.normal, &prepass.motion_vectors) else { return };
    let (normal, motion) = (&normal.texture.default_view, &motion.texture.default_view);
    let Some(view_uniform) = uniforms.uniforms.binding() else { return };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();
    if dispatch_debug_override(
        &gather,
        state,
        frame,
        offset.offset,
        scene_group,
        probe_group,
        &view_uniform,
        depth,
        normal,
        &cache,
        &device,
        encoder,
        diagnostics,
    ) {
        return;
    }

    let (Some(trace), Some(temporal), Some(history_fix), Some(blur), Some(upsample)) = (
        cache.get_compute_pipeline(gather.trace),
        cache.get_compute_pipeline(gather.temporal),
        cache.get_compute_pipeline(gather.history_fix),
        cache.get_compute_pipeline(gather.blur),
        cache.get_compute_pipeline(gather.upsample),
    ) else {
        return;
    };
    let t = &state.targets;
    let (now, last) = (state.flip, state.flip ^ 1);
    let block = gather.uniform.as_entire_binding();
    let group = |label, layout: &BindGroupLayoutDescriptor, entries: &[_]| {
        device.create_bind_group(label, &cache.get_bind_group_layout(layout), entries)
    };
    let wc_query_group = state.world_cache.query_bind_group(&device, &cache, &gather.world_cache);
    let trace_group = group(
        "gi_gather_trace",
        &gather.trace_layout,
        &BindGroupEntries::sequential((
            view_uniform.clone(),
            block.clone(),
            depth,
            normal,
            &t.trace,
            &gather.blue_noise,
            &t.trace_dir,
        )),
    );
    let temporal_group = group(
        "gi_gather_temporal",
        &gather.temporal_layout,
        &BindGroupEntries::sequential((
            view_uniform.clone(),
            block.clone(),
            depth,
            normal,
            motion,
            &t.trace,
            &t.guide[last],
            &t.light[last],
            &t.moments[last],
            &t.guide[now],
            &t.light[now],
            &t.moments[now],
            &t.noise,
            &t.trace_dir,
            &t.light_l1[last],
            &t.light_l1[now],
        )),
    );
    let mut source = &t.light[now];
    let mut source_l1 = &t.light_l1[now];
    let mut noise = &t.noise;
    let history_fix_group = (frame.blur_passes > 0).then(|| {
        let to = &t.blur[1];
        let to_l1 = &t.blur_l1[1];
        let to_noise = &t.noise_left[1];
        let bg = group(
            "gi_gather_history_fix",
            &gather.blur_layout,
            &BindGroupEntries::sequential((
                block.clone(),
                gather.steps[0].as_entire_binding(),
                &t.guide[now],
                noise,
                source,
                to,
                to_noise,
                &t.moments[now],
                source_l1,
                to_l1,
            )),
        );
        source = to;
        source_l1 = to_l1;
        noise = to_noise;
        bg
    });
    let mut blur_groups = Vec::new();
    for (i, step) in gather.steps.iter().enumerate().take(frame.blur_passes as usize) {
        let to = &t.blur[i % 2];
        let to_l1 = &t.blur_l1[i % 2];
        blur_groups.push(group(
            "gi_gather_blur",
            &gather.blur_layout,
            &BindGroupEntries::sequential((
                block.clone(),
                step.as_entire_binding(),
                &t.guide[now],
                noise,
                source,
                to,
                &t.noise_left[i % 2],
                &t.moments[now],
                source_l1,
                to_l1,
            )),
        ));
        source = to;
        source_l1 = to_l1;
        noise = &t.noise_left[i % 2];
    }
    let low = frame.cells.map(|v| v.div_ceil(8));
    let full = frame.size.map(|v| v.div_ceil(8));
    if frame.world_cache {
        state.world_cache.dispatch_update(
            encoder,
            diagnostics,
            &gather.world_cache,
            &cache,
            &device,
            scene_group,
            probe_group,
            &wc_query_group,
            frame.wc_clear,
        );
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/gather_trace"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/gather_trace");
        pass.set_pipeline(trace);
        pass.set_bind_group(0, scene_group, &[]);
        pass.set_bind_group(1, probe_group, &[]);
        pass.set_bind_group(2, &wc_query_group, &[]);
        pass.set_bind_group(3, &trace_group, &[offset.offset]);
        pass.dispatch_workgroups(low.x, low.y, 1);
        span.end(&mut pass);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/gather_denoise"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/gather_denoise");
        pass.set_pipeline(temporal);
        pass.set_bind_group(0, &temporal_group, &[offset.offset]);
        pass.dispatch_workgroups(low.x, low.y, 1);
        if let Some(hf_group) = &history_fix_group {
            pass.set_pipeline(history_fix);
            pass.set_bind_group(0, hf_group, &[]);
            pass.dispatch_workgroups(low.x, low.y, 1);
        }
        pass.set_pipeline(blur);
        for group in &blur_groups {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(low.x, low.y, 1);
        }
        span.end(&mut pass);
    }
    if frame.debug_view == GiDebugView::History {
        if let Some(pipe) = cache.get_compute_pipeline(gather.debug_history) {
            let bg = group(
                "gi_gather_debug_history",
                &gather.debug_history_layout,
                &BindGroupEntries::sequential((view_uniform, block, depth, &t.moments[now], &t.full)),
            );
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("gi/debug_history"),
                timestamp_writes: None,
            });
            let span = diagnostics.pass_span(&mut pass, "gi/debug_history");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[offset.offset]);
            pass.dispatch_workgroups(full.x, full.y, 1);
            span.end(&mut pass);
        }
        return;
    }
    let upsample_group = group(
        "gi_gather_upsample",
        &gather.upsample_layout,
        &BindGroupEntries::sequential((
            view_uniform,
            block,
            depth,
            normal,
            &t.guide[now],
            source,
            &t.full,
            source_l1,
            &t.moments[now],
            &t.full_l1,
        )),
    );
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/gather_upsample"), timestamp_writes: None });
    let span = diagnostics.pass_span(&mut pass, "gi/gather_upsample");
    pass.set_pipeline(upsample);
    pass.set_bind_group(0, &upsample_group, &[offset.offset]);
    pass.dispatch_workgroups(full.x, full.y, 1);
    span.end(&mut pass);
}
