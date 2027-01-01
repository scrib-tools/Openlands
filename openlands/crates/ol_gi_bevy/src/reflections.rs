//! Forward+ glossy reflections (`docs/specs/gi-final-gather.md`): half-res GGX screen-space depth
//! march with Solari HWRT fallback (`gi/refl_trace`), full-res spatial reconstruction + temporal
//! accumulation with variance clamp (`gi/refl_resolve`), and separable specular-lobe-footprint
//! bilateral denoiser (`gi/refl_denoise`). Output binds at `@group(0) @binding(63)` (`counts.z` bit 4).
//!
//! Ported from Oxide `patina/shaders/reflections.wesl` @ 0f3f098 (MIT/Apache-2.0).

use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_camera::MainPassResolutionOverride;
use bevy_core_pipeline::prepass::ViewPrepassTextures;
use bevy_ecs::prelude::*;
use bevy_math::{UVec2, UVec4, Vec3, Vec4};
use bevy_pbr::GiProbeVolumeView;
use bevy_render::camera::ExtractedCamera;
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::render_resource::binding_types::{
    texture_2d, texture_2d_array, texture_depth_2d, texture_storage_2d, uniform_buffer, uniform_buffer_sized,
};
use bevy_render::render_resource::{
    BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor, BufferUsages,
    CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, Origin3d, PipelineCache,
    ShaderStages, StorageTextureAccess, TexelCopyTextureInfo, Texture, TextureAspect, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
};
use bevy_render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy_render::view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy_solari::scene::RaytracingSceneBindings;

use crate::gather::Gather;
use crate::render::{ExtractedGi, GiPipeline};

/// `ReflectionParams` uniform size (3 x vec4 = 48 bytes).
// tunables: const (uniform size)
const PARAMS_BYTES: u64 = 48;
/// Maximum perceptual roughness traced for glossy reflections.
// tunables: const (roughness cutoff matching pbr_functions.wesl)
const MAX_ROUGHNESS: f32 = 0.55;
/// Maximum ray distance (m); rays returning this value are treated as sky misses (`covered = 0`).
// tunables: const (max ray length)
const MAX_DISTANCE: f32 = 80.0;
/// Maximum frames blended by temporal accumulation.
// tunables: const (temporal history length)
const MAX_HISTORY_FRAMES: u32 = 16;
/// Separable specular-lobe bilateral denoiser strength.
// tunables: const (bilateral filter scale)
const DENOISE_STRENGTH: f32 = 1.0;
/// Exposure floor for pre-exposure and history rescaling.
// tunables: const (numerical floor)
const MIN_EXPOSURE: f32 = 1e-6;
const FLAG_HAS_PREV_HDR: u32 = 1;
const FLAG_RESET: u32 = 2;

struct ReflTargets {
    rays: TextureView,
    history: [TextureView; 2],
    frames: [TextureView; 2],
    denoise_tmp: TextureView,
    output: TextureView,
    prev_hdr_tex: Texture,
    prev_hdr_view: TextureView,
}

struct ReflView {
    entity: Entity,
    size: UVec2,
    targets: ReflTargets,
    /// Becomes true on the frame after creation once `extract` has bound `targets.output`.
    bound: bool,
    /// True once `copy_history` has copied at least one pre-tonemap HDR frame into `prev_hdr_tex`.
    has_prev_hdr: bool,
    flip: usize,
    prev_exposure: Option<f32>,
    fresh: bool,
}

struct ReflFrame {
    size: UVec2,
}

#[derive(Resource)]
pub(crate) struct Reflections {
    trace_layout: BindGroupLayoutDescriptor,
    resolve_layout: BindGroupLayoutDescriptor,
    denoise_layout: BindGroupLayoutDescriptor,
    trace: CachedComputePipelineId,
    resolve: CachedComputePipelineId,
    denoise_h: CachedComputePipelineId,
    denoise_v: CachedComputePipelineId,
    params: Buffer,
    view: Option<ReflView>,
    frame: Option<ReflFrame>,
    count: u32,
    warned: bool,
}

impl Reflections {
    /// Full-res glossy reflections texture (`rgba16float`: rgb = pre-exposed radiance, a = coverage or -1), once allocated.
    pub(crate) fn output(&self) -> Option<&TextureView> {
        self.view.as_ref().map(|v| &v.targets.output)
    }

    fn pipelines_ready(&self, cache: &PipelineCache) -> bool {
        [self.trace, self.resolve, self.denoise_h, self.denoise_v]
            .iter()
            .all(|p| cache.get_compute_pipeline(*p).is_some())
    }

    pub(crate) fn active(&self) -> bool {
        self.frame.is_some() && self.view.as_ref().is_some_and(|v| v.bound)
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn init(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    scene: Res<RaytracingSceneBindings>,
    probes: Res<GiPipeline>,
    assets: Res<AssetServer>,
    device: Res<RenderDevice>,
) {
    let float = || texture_2d(TextureSampleType::Float { filterable: false });
    let float_array = || texture_2d_array(TextureSampleType::Float { filterable: false });
    let write = || texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly);
    let block = || uniform_buffer_sized(false, std::num::NonZeroU64::new(PARAMS_BYTES));
    let compute = ShaderStages::COMPUTE;

    let trace_layout = BindGroupLayoutDescriptor::new(
        "gi_refl_trace",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                float(),
                float(),
                float_array(),
                write(),
            ),
        ),
    );
    let resolve_layout = BindGroupLayoutDescriptor::new(
        "gi_refl_resolve",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                float(),
                float(),
                float(),
                write(),
                float(),
                write(),
            ),
        ),
    );
    let denoise_layout = BindGroupLayoutDescriptor::new(
        "gi_refl_denoise",
        &BindGroupLayoutEntries::sequential(
            compute,
            (
                uniform_buffer::<ViewUniform>(true),
                block(),
                texture_depth_2d(),
                float(),
                float(),
                float(),
                write(),
            ),
        ),
    );

    let trace_shader = load_embedded_asset!(assets.as_ref(), "reflections_trace.wesl");
    let denoise_shader = load_embedded_asset!(assets.as_ref(), "reflections_denoise.wesl");

    let trace = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_refl_trace".into()),
        layout: vec![scene.bind_group_layout.clone(), probes.layout.clone(), trace_layout.clone()],
        shader: trace_shader,
        entry_point: Some("trace".into()),
        ..ComputePipelineDescriptor::default()
    });
    let resolve = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_refl_resolve".into()),
        layout: vec![resolve_layout.clone()],
        shader: denoise_shader.clone(),
        entry_point: Some("resolve".into()),
        ..ComputePipelineDescriptor::default()
    });
    let denoise_h = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_refl_denoise_h".into()),
        layout: vec![denoise_layout.clone()],
        shader: denoise_shader.clone(),
        entry_point: Some("denoise_horizontal".into()),
        ..ComputePipelineDescriptor::default()
    });
    let denoise_v = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gi_refl_denoise_v".into()),
        layout: vec![denoise_layout.clone()],
        shader: denoise_shader,
        entry_point: Some("denoise_vertical".into()),
        ..ComputePipelineDescriptor::default()
    });

    let params = device.create_buffer(&BufferDescriptor {
        label: Some("gi_refl_params"),
        size: PARAMS_BYTES,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    commands.insert_resource(Reflections {
        trace_layout,
        resolve_layout,
        denoise_layout,
        trace,
        resolve,
        denoise_h,
        denoise_v,
        params,
        view: None,
        frame: None,
        count: 0,
        warned: false,
    });
}

fn make_targets(device: &RenderDevice, size: UVec2) -> ReflTargets {
    let half = UVec2::new(size.x.div_ceil(2), size.y.div_ceil(2)).max(UVec2::ONE);
    let storage_tex = |label: &'static str, s: UVec2| {
        device
            .create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d { width: s.x, height: s.y, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default())
    };
    let prev_hdr_tex = device.create_texture(&TextureDescriptor {
        label: Some("gi_refl_prev_hdr"),
        size: Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let prev_hdr_view = prev_hdr_tex.create_view(&TextureViewDescriptor::default());
    ReflTargets {
        rays: storage_tex("gi_refl_rays", half),
        history: [storage_tex("gi_refl_hist_a", size), storage_tex("gi_refl_hist_b", size)],
        frames: [storage_tex("gi_refl_frames_a", size), storage_tex("gi_refl_frames_b", size)],
        denoise_tmp: storage_tex("gi_refl_denoise_tmp", size),
        output: storage_tex("gi_refl_output", size),
        prev_hdr_tex,
        prev_hdr_view,
    }
}

fn pack_params(counts: UVec4, values: Vec4, camera: Vec3, exposure: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(usize::try_from(PARAMS_BYTES).unwrap_or(48));
    for w in counts.to_array() {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for f in values.to_array() {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    for f in [camera.x, camera.y, camera.z, exposure] {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    debug_assert_eq!(bytes.len() as u64, PARAMS_BYTES);
    bytes
}

type ReflViews<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static ExtractedCamera, &'static ViewPrepassTextures, Option<&'static MainPassResolutionOverride>),
    With<GiProbeVolumeView>,
>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    extracted: Res<ExtractedGi>,
    probes: Option<ResMut<GiPipeline>>,
    scene: Res<RaytracingSceneBindings>,
    refl: Option<ResMut<Reflections>>,
    views: ReflViews,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let (Some(mut refl), Some(mut probes)) = (refl, probes) else { return };
    refl.frame = None;
    let on = extracted.reflections_enabled && extracted.rig.is_some() && scene.bind_group.is_some();
    let Some((entity, camera, prepass, scaled)) = views.iter().next().filter(|_| on) else {
        refl.view = None;
        probes.sync_reflections_flag(false, &queue);
        return;
    };
    let (Some(_), Some(normal), Some(_), Some(full)) = (
        prepass.depth_only_view(),
        &prepass.normal,
        &prepass.motion_vectors,
        camera.physical_viewport_size,
    ) else {
        probes.sync_reflections_flag(false, &queue);
        return;
    };
    if normal.texture.texture.sample_count() != 1 {
        if !refl.warned {
            refl.warned = true;
            log::warn!("gi: glossy reflections require MSAA off; falling back to cubemap specular");
        }
        probes.sync_reflections_flag(false, &queue);
        return;
    }
    if !refl.pipelines_ready(&cache) {
        probes.sync_reflections_flag(false, &queue);
        return;
    }
    let size = scaled.map_or(full, |s| s.0).min(full).max(UVec2::ONE);
    if refl.view.as_ref().is_none_or(|v| v.entity != entity || v.size != size) {
        refl.view = Some(ReflView {
            entity,
            size,
            targets: make_targets(&device, size),
            bound: false,
            has_prev_hdr: false,
            flip: 0,
            prev_exposure: None,
            fresh: true,
        });
        log::info!("gi: glossy reflections active at {}x{}", size.x, size.y);
    } else if let Some(v) = refl.view.as_mut() {
        v.bound = true;
    }
    refl.count = refl.count.wrapping_add(1);
    let count = refl.count;
    let Some(v) = refl.view.as_mut() else { return };
    v.flip ^= 1;
    let cur_exposure = camera.exposure.max(MIN_EXPOSURE);
    let exposure_ratio = if v.fresh {
        1.0
    } else {
        v.prev_exposure
            .map(|p| cur_exposure / p.max(MIN_EXPOSURE))
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(1.0)
    };
    let flags = if v.has_prev_hdr { FLAG_HAS_PREV_HDR } else { 0 } | if v.fresh { FLAG_RESET } else { 0 };
    let bytes = pack_params(
        UVec4::new(count, flags, MAX_HISTORY_FRAMES, 0),
        Vec4::new(MAX_ROUGHNESS, MAX_DISTANCE, exposure_ratio, DENOISE_STRENGTH),
        extracted.camera_render,
        cur_exposure,
    );
    v.fresh = false;
    v.prev_exposure = Some(cur_exposure);
    queue.write_buffer(&refl.params, 0, &bytes);
    refl.frame = Some(ReflFrame { size });
    probes.sync_reflections_flag(refl.active(), &queue);
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run(
    view: ViewQuery<(Entity, &ViewPrepassTextures, &ViewUniformOffset), With<GiProbeVolumeView>>,
    refl: Option<Res<Reflections>>,
    gather: Option<Res<Gather>>,
    probes: Option<Res<GiPipeline>>,
    scene: Res<RaytracingSceneBindings>,
    uniforms: Res<ViewUniforms>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (Some(refl), Some(gather), Some(probes)) = (refl, gather, probes) else { return };
    let (entity, prepass, offset) = view.into_inner();
    let (Some(frame), Some(state)) = (&refl.frame, refl.view.as_ref().filter(|v| v.entity == entity)) else { return };
    let (Some(scene_group), Some(probe_group)) = (&scene.bind_group, &probes.group) else { return };
    let (Some(depth), Some(normal), Some(motion)) = (prepass.depth_only_view(), &prepass.normal, &prepass.motion_vectors) else { return };
    let (normal, motion) = (&normal.texture.default_view, &motion.texture.default_view);
    let Some(view_uniform) = uniforms.uniforms.binding() else { return };
    let (Some(trace_pipe), Some(resolve_pipe), Some(horiz_pipe), Some(vert_pipe)) = (
        cache.get_compute_pipeline(refl.trace),
        cache.get_compute_pipeline(refl.resolve),
        cache.get_compute_pipeline(refl.denoise_h),
        cache.get_compute_pipeline(refl.denoise_v),
    ) else {
        return;
    };

    let t = &state.targets;
    let (now, prev) = (state.flip, state.flip ^ 1);
    let params_binding = refl.params.as_entire_binding();

    let trace_bg = device.create_bind_group(
        "gi_refl_trace",
        &cache.get_bind_group_layout(&refl.trace_layout),
        &BindGroupEntries::sequential((
            view_uniform.clone(),
            params_binding.clone(),
            depth,
            normal,
            motion,
            &t.prev_hdr_view,
            gather.blue_noise(),
            &t.rays,
        )),
    );
    let resolve_bg = device.create_bind_group(
        "gi_refl_resolve",
        &cache.get_bind_group_layout(&refl.resolve_layout),
        &BindGroupEntries::sequential((
            view_uniform.clone(),
            params_binding.clone(),
            depth,
            normal,
            motion,
            &t.rays,
            &t.history[prev],
            &t.history[now],
            &t.frames[prev],
            &t.frames[now],
        )),
    );
    let horiz_bg = device.create_bind_group(
        "gi_refl_denoise_h",
        &cache.get_bind_group_layout(&refl.denoise_layout),
        &BindGroupEntries::sequential((
            view_uniform.clone(),
            params_binding.clone(),
            depth,
            normal,
            &t.history[now],
            &t.frames[now],
            &t.denoise_tmp,
        )),
    );
    let vert_bg = device.create_bind_group(
        "gi_refl_denoise_v",
        &cache.get_bind_group_layout(&refl.denoise_layout),
        &BindGroupEntries::sequential((
            view_uniform,
            params_binding,
            depth,
            normal,
            &t.denoise_tmp,
            &t.frames[now],
            &t.output,
        )),
    );

    let half_wg = UVec2::new(frame.size.x.div_ceil(2), frame.size.y.div_ceil(2)).map(|v| v.div_ceil(8));
    let full_wg = frame.size.map(|v| v.div_ceil(8));
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();

    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/refl_trace"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/refl_trace");
        pass.set_pipeline(trace_pipe);
        pass.set_bind_group(0, scene_group, &[]);
        pass.set_bind_group(1, probe_group, &[]);
        pass.set_bind_group(2, &trace_bg, &[offset.offset]);
        pass.dispatch_workgroups(half_wg.x, half_wg.y, 1);
        span.end(&mut pass);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/refl_resolve"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/refl_resolve");
        pass.set_pipeline(resolve_pipe);
        pass.set_bind_group(0, &resolve_bg, &[offset.offset]);
        pass.dispatch_workgroups(full_wg.x, full_wg.y, 1);
        span.end(&mut pass);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("gi/refl_denoise"), timestamp_writes: None });
        let span = diagnostics.pass_span(&mut pass, "gi/refl_denoise");
        pass.set_pipeline(horiz_pipe);
        pass.set_bind_group(0, &horiz_bg, &[offset.offset]);
        pass.dispatch_workgroups(full_wg.x, full_wg.y, 1);
        pass.set_pipeline(vert_pipe);
        pass.set_bind_group(0, &vert_bg, &[offset.offset]);
        pass.dispatch_workgroups(full_wg.x, full_wg.y, 1);
        span.end(&mut pass);
    }
}

/// Copies the pre-tonemap HDR `ViewTarget::main_texture()` into `prev_hdr_tex` after the main/transparent
/// passes and before `EarlyPostProcess` (DLSS / TAA / tonemapping) so next frame's screen-space
/// reflections can sample lit on-screen surfaces.
pub(crate) fn copy_history(
    view: ViewQuery<(Entity, &ViewTarget, &ExtractedCamera), With<GiProbeVolumeView>>,
    refl: Option<ResMut<Reflections>>,
    mut ctx: RenderContext,
) {
    let Some(mut refl) = refl else { return };
    let (entity, target, camera) = view.into_inner();
    let Some(state) = refl.view.as_mut().filter(|v| v.entity == entity) else { return };
    let src_tex = target.main_texture();
    if src_tex.format() != TextureFormat::Rgba16Float
        || src_tex.sample_count() != 1
        || !src_tex.usage().contains(TextureUsages::COPY_SRC)
    {
        return;
    }
    let origin = camera.viewport.as_ref().map_or(UVec2::ZERO, |v| v.physical_position);
    let src_size = src_tex.size();
    let copy_w = state.size.x.min(src_size.width.saturating_sub(origin.x));
    let copy_h = state.size.y.min(src_size.height.saturating_sub(origin.y));
    if copy_w == 0 || copy_h == 0 {
        return;
    }
    ctx.command_encoder().copy_texture_to_texture(
        TexelCopyTextureInfo {
            texture: src_tex,
            mip_level: 0,
            origin: Origin3d { x: origin.x, y: origin.y, z: 0 },
            aspect: TextureAspect::All,
        },
        TexelCopyTextureInfo {
            texture: &state.targets.prev_hdr_tex,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        Extent3d { width: copy_w, height: copy_h, depth_or_array_layers: 1 },
    );
    state.has_prev_hdr = true;
}
