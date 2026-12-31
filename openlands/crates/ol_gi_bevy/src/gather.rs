//! The final gather (`docs/specs/gi-final-gather.md`): one ray per low-resolution pixel, its hit lit as the probes' rays are, then
//! denoised and upsampled into the texture the forward materials read in place of the probes. Runs after `gi/probe_update`.

use bevy_camera::MainPassResolutionOverride;
use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_core_pipeline::prepass::ViewPrepassTextures;
use bevy_ecs::prelude::*;
use bevy_math::{DVec3, UVec2, UVec4, Vec3};
use bevy_pbr::GiProbeVolumeView;
use bevy_render::camera::ExtractedCamera;
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::render_resource::binding_types::{
    texture_2d, texture_depth_2d, texture_storage_2d, uniform_buffer, uniform_buffer_sized,
};
use bevy_render::render_resource::{
    BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages,
    CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, PipelineCache, ShaderStages, StorageTextureAccess,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
};
use bevy_render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy_render::view::{ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy_solari::scene::RaytracingSceneBindings;

use crate::render::{ExtractedGi, GiPipeline};
use crate::GatherSettings;

/// `GatherUniforms` in `gather_types.wesl`.
const UNIFORM_BYTES: u64 = 64;
const FLAG_RESET: u32 = 1;
const FLAG_CACHE_BOUNCE: u32 = 2;
const FLAG_SPECK_GUARD: u32 = 4;
/// Most a-trous passes (tap spacings 1, 2, 4, 8, 16 cells).
// tunables: const (capacity)
pub(crate) const MAX_BLUR_PASSES: u32 = 5;

/// Cells for a view of `size` pixels, `per_ray` pixels a cell along one side.
pub(crate) fn cells(size: UVec2, per_ray: u32) -> UVec2 {
    UVec2::new(size.x.div_ceil(per_ray), size.y.div_ceil(per_ray)).max(UVec2::ONE)
}

struct Targets {
    trace: TextureView,
    /// Last and this frame's, swapped each frame.
    guide: [TextureView; 2],
    light: [TextureView; 2],
    moments: [TextureView; 2],
    noise: TextureView,
    /// What each blur pass leaves of it.
    noise_left: [TextureView; 2],
    blur: [TextureView; 2],
    full: TextureView,
}

/// One view's textures and what its last frame looked like.
struct GatherView {
    entity: Entity,
    /// The full viewport and the cell size the textures were made for.
    key: (UVec2, u32),
    targets: Targets,
    /// The render world binds the full-size texture at the next extraction; only then may the materials read it.
    bound: bool,
    flip: usize,
    last_cells: UVec2,
    last_origin: DVec3,
    fresh: bool,
}

/// This frame's numbers, set by [`prepare`] for [`gather`].
struct GatherFrame {
    size: UVec2,
    cells: UVec2,
    blur_passes: u32,
}

#[derive(Resource)]
pub(crate) struct Gather {
    trace_layout: BindGroupLayoutDescriptor,
    temporal_layout: BindGroupLayoutDescriptor,
    blur_layout: BindGroupLayoutDescriptor,
    upsample_layout: BindGroupLayoutDescriptor,
    trace: CachedComputePipelineId,
    temporal: CachedComputePipelineId,
    blur: CachedComputePipelineId,
    upsample: CachedComputePipelineId,
    uniform: Buffer,
    steps: Vec<Buffer>,
    view: Option<GatherView>,
    frame: Option<GatherFrame>,
    count: u32,
    warned: bool,
}

impl Gather {
    /// The texture the view binds beside the probes, once it exists.
    pub(crate) fn output(&self) -> Option<&TextureView> {
        self.view.as_ref().map(|v| &v.targets.full)
    }

    /// Whether the materials read the gather this frame.
    pub(crate) fn active(&self) -> bool {
        self.frame.is_some() && self.view.as_ref().is_some_and(|v| v.bound)
    }
}

pub(crate) fn init(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    scene: Res<RaytracingSceneBindings>,
    probes: Res<GiPipeline>,
    assets: Res<AssetServer>,
    device: Res<RenderDevice>,
) {
    let float = || texture_2d(TextureSampleType::Float { filterable: false });
    let uint = || texture_2d(TextureSampleType::Uint);
    let write = |format| texture_storage_2d(format, StorageTextureAccess::WriteOnly);
    let block = || uniform_buffer_sized(false, std::num::NonZeroU64::new(UNIFORM_BYTES));
    let compute = ShaderStages::COMPUTE;
    let half4 = TextureFormat::Rgba16Float;
    let trace_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_trace",
        &BindGroupLayoutEntries::sequential(
            compute,
            (uniform_buffer::<ViewUniform>(true), block(), texture_depth_2d(), float(), write(half4)),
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
            ),
        ),
    );
    let blur_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_blur",
        &BindGroupLayoutEntries::sequential(
            compute,
            (block(), uniform_buffer_sized(false, std::num::NonZeroU64::new(16)), uint(), float(), float(), write(half4), write(TextureFormat::R32Float)),
        ),
    );
    let upsample_layout = BindGroupLayoutDescriptor::new(
        "gi_gather_upsample",
        &BindGroupLayoutEntries::sequential(
            compute,
            (uniform_buffer::<ViewUniform>(true), block(), texture_depth_2d(), float(), uint(), float(), write(half4)),
        ),
    );
    let trace_shader = load_embedded_asset!(assets.as_ref(), "gather_trace.wesl");
    let denoise_shader = load_embedded_asset!(assets.as_ref(), "gather_denoise.wesl");
    let trace = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_gather_trace".into()),
        layout: vec![scene.bind_group_layout.clone(), probes.layout.clone(), trace_layout.clone()],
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
    let blur = denoise("gi_gather_blur", "atrous", &blur_layout);
    let upsample = denoise("gi_gather_upsample", "upsample", &upsample_layout);
    let uniform = device.create_buffer(&BufferDescriptor {
        label: Some("gi_gather"),
        size: UNIFORM_BYTES,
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
        trace,
        temporal,
        blur,
        upsample,
        uniform,
        steps,
        view: None,
        frame: None,
        count: 0,
        warned: false,
    });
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
        guide: pair("gi_gather_guide", TextureFormat::Rgba32Uint),
        light: pair("gi_gather_light", half4),
        moments: pair("gi_gather_moments", TextureFormat::Rgba32Float),
        noise: texture("gi_gather_noise", low, TextureFormat::R32Float),
        noise_left: pair("gi_gather_noise_left", TextureFormat::R32Float),
        blur: pair("gi_gather_blur", half4),
        full: texture("gi_gather_full", size, half4),
    }
}

type GatherViews<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static ExtractedCamera, &'static ViewPrepassTextures, Option<&'static MainPassResolutionOverride>),
    With<GiProbeVolumeView>,
>;

#[allow(clippy::too_many_arguments)]
/// Before the probes' `prepare`, which puts [`Gather::active`] into the view's uniform.
pub(crate) fn prepare(
    extracted: Res<ExtractedGi>,
    probes: Option<Res<GiPipeline>>,
    scene: Res<RaytracingSceneBindings>,
    gather: Option<ResMut<Gather>>,
    views: GatherViews,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let (Some(mut gather), Some(probes)) = (gather, probes) else { return };
    gather.frame = None;
    let settings: GatherSettings = extracted.gather;
    let on = settings.enabled && extracted.rig.is_some() && scene.bind_group.is_some();
    let Some((entity, camera, prepass, scaled)) = views.iter().next().filter(|_| on) else {
        // Off: the memory goes back, and the next start is a fresh one.
        gather.view = None;
        return;
    };
    let ready = [gather.trace, gather.temporal, gather.blur, gather.upsample].iter().all(|p| cache.get_compute_pipeline(*p).is_some());
    let textures = (prepass.depth_only_view(), &prepass.normal, &prepass.motion_vectors);
    let (Some(_), Some(normal), Some(_), Some(full)) = (textures.0, textures.1, textures.2, camera.physical_viewport_size) else { return };
    if normal.texture.texture.sample_count() != 1 {
        if !gather.warned {
            gather.warned = true;
            log::warn!("gi: the final gather needs MSAA off; surfaces read the probes");
        }
        return;
    }
    if !ready {
        return;
    }
    let per_ray = settings.pixels_per_ray.max(1);
    let size = scaled.map_or(full, |s| s.0).min(full).max(UVec2::ONE);
    let low = cells(size, per_ray);
    if gather.view.as_ref().is_none_or(|v| v.entity != entity || v.key != (full, per_ray)) {
        gather.view = Some(GatherView {
            entity,
            key: (full, per_ray),
            targets: make_targets(&device, full.max(UVec2::ONE), per_ray),
            bound: false,
            flip: 0,
            last_cells: low,
            last_origin: extracted.world_origin,
            fresh: true,
        });
        log::info!("gi: final gather {}x{} rays for {}x{} pixels", low.x, low.y, size.x, size.y);
    } else if let Some(view) = gather.view.as_mut() {
        view.bound = true;
    }
    gather.count = gather.count.wrapping_add(1);
    let count = gather.count;
    let Some(view) = gather.view.as_mut() else { return };
    view.flip ^= 1;
    let reset = view.fresh || probes.lighting_changed();
    let flags = if reset { FLAG_RESET } else { 0 } | if settings.cache_bounce { FLAG_CACHE_BOUNCE } else { 0 }
        | if settings.speck_guard { FLAG_SPECK_GUARD } else { 0 };
    let shift: Vec3 = (view.last_origin - extracted.world_origin).as_vec3();
    let bytes = pack(
        UVec4::new(low.x, low.y, per_ray, count),
        UVec4::new(view.last_cells.x, view.last_cells.y, settings.history_frames.max(1), flags),
        shift,
        extracted.camera_render,
    );
    view.fresh = false;
    view.last_cells = low;
    view.last_origin = extracted.world_origin;
    queue.write_buffer(&gather.uniform, 0, &bytes);
    gather.frame = Some(GatherFrame { size, cells: low, blur_passes: settings.blur_passes.min(MAX_BLUR_PASSES) });
}

fn pack(grid: UVec4, history: UVec4, origin_shift: Vec3, camera: Vec3) -> Vec<u8> {
    let mut bytes: Vec<u8> = grid.to_array().into_iter().chain(history.to_array()).flat_map(u32::to_le_bytes).collect();
    bytes.extend([origin_shift.extend(0.0), camera.extend(0.0)].iter().flat_map(bevy_math::Vec4::to_array).flat_map(f32::to_le_bytes));
    debug_assert_eq!(bytes.len() as u64, UNIFORM_BYTES);
    bytes
}

/// Trace, denoise, upsample, each with its GPU timer (`render/gi/gather_*/elapsed_gpu`).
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
    let (Some(trace), Some(temporal), Some(blur), Some(upsample)) = (
        cache.get_compute_pipeline(gather.trace),
        cache.get_compute_pipeline(gather.temporal),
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
    let trace_group = group(
        "gi_gather_trace",
        &gather.trace_layout,
        &BindGroupEntries::sequential((view_uniform.clone(), block.clone(), depth, normal, &t.trace)),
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
        )),
    );
    let mut source = &t.light[now];
    let mut noise = &t.noise;
    let mut blur_groups = Vec::new();
    for (i, step) in gather.steps.iter().enumerate().take(frame.blur_passes as usize) {
        let to = &t.blur[i % 2];
        blur_groups.push(group(
            "gi_gather_blur",
            &gather.blur_layout,
            &BindGroupEntries::sequential((block.clone(), step.as_entire_binding(), &t.guide[now], noise, source, to, &t.noise_left[i % 2])),
        ));
        source = to;
        noise = &t.noise_left[i % 2];
    }
    let upsample_group = group(
        "gi_gather_upsample",
        &gather.upsample_layout,
        &BindGroupEntries::sequential((view_uniform, block, depth, normal, &t.guide[now], source, &t.full)),
    );

    let low = frame.cells.map(|v| v.div_ceil(8));
    let full = frame.size.map(|v| v.div_ceil(8));
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/gather_trace"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/gather_trace");
        pass.set_pipeline(trace);
        pass.set_bind_group(0, scene_group, &[]);
        pass.set_bind_group(1, probe_group, &[]);
        pass.set_bind_group(2, &trace_group, &[offset.offset]);
        pass.dispatch_workgroups(low.x, low.y, 1);
        span.end(&mut pass);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/gather_denoise"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/gather_denoise");
        pass.set_pipeline(temporal);
        pass.set_bind_group(0, &temporal_group, &[offset.offset]);
        pass.dispatch_workgroups(low.x, low.y, 1);
        pass.set_pipeline(blur);
        for group in &blur_groups {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(low.x, low.y, 1);
        }
        span.end(&mut pass);
    }
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/gather_upsample"), timestamp_writes: None });
    let span = diagnostics.pass_span(&mut pass, "gi/gather_upsample");
    pass.set_pipeline(upsample);
    pass.set_bind_group(0, &upsample_group, &[offset.offset]);
    pass.dispatch_workgroups(full.x, full.y, 1);
    span.end(&mut pass);
}
