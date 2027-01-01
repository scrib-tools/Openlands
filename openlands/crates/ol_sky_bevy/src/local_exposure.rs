//! Patry bilateral-grid Local Exposure GPU pass (`exposure-tonemap.md` Slice 3, `lighting-v2.md` Stage 4b).
//!
//! Runs after bloom and before tonemapping in `Core3dSystems::PostProcess` (`"local_exposure"` GPU span).
//! Off by default (`exposure.local.enabled = false`): skips completely with zero GPU cost.

use bevy_app::App;
use bevy_asset::{AssetServer, Handle, embedded_asset, load_embedded_asset};
use bevy_core_pipeline::FullscreenShader;
use bevy_core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy_core_pipeline::tonemapping::tonemapping;
use bevy_ecs::prelude::*;
use bevy_math::Vec4;
use bevy_post_process::auto_exposure::AutoExposureSystems;
use bevy_post_process::bloom::bloom;
use bevy_render::camera::ExtractedCamera;
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::{Extract, ExtractSchedule, RenderApp, RenderStartup};
use bevy_render::render_resource::binding_types::{
    sampler, storage_buffer_sized, texture_2d, texture_3d, texture_storage_2d, texture_storage_3d, uniform_buffer,
    uniform_buffer_sized,
};
use bevy_render::render_resource::{
    AddressMode, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor,
    BufferInitDescriptor, BufferUsages, CachedComputePipelineId, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, FilterMode, FragmentState, LoadOp, MultisampleState,
    Operations, PipelineCache, PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, StorageTextureAccess,
    StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension,
};
use bevy_render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy_render::view::{ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy_shader::Shader;
use ol_sky::local_exposure::{
    GRID_X, GRID_Y, GRID_Z, LOCAL_BLEND, LOCAL_DETAIL, LOCAL_ENABLED, LOCAL_HIGHLIGHT_CONTRAST, LOCAL_MIDDLE_GREY,
    LOCAL_SHADOW_CONTRAST, LOCAL_SWITCH, LOG_LUM_MAX, LOG_LUM_MIN, LocalExposureSettings,
};
use ol_tunables_bevy::TunablesAppExt;

/// Uniform block size (2 x vec4 = 32 bytes).
const UNIFORM_BYTES: u64 = 32;
const GRID_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
// tunables: const (matches SPLAT_STRIDE in local_exposure_grid.wesl)
const SPLAT_STRIDE: u32 = 4;

/// Live runtime settings bound from `exposure.local.*` tunables and extracted to the render world.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalExposureConfig(pub LocalExposureSettings);

fn extract_config(src: Extract<Res<LocalExposureConfig>>, mut dst: ResMut<LocalExposureConfig>) {
    dst.set_if_neq(**src);
}

pub(crate) fn build(app: &mut App) {
    embedded_asset!(app, "shaders/local_exposure_grid.wesl");
    embedded_asset!(app, "shaders/local_exposure_apply.wesl");

    app.init_resource::<LocalExposureConfig>();

    let _b = app.add_tunable(&LOCAL_ENABLED).bind_resource(|c: &mut LocalExposureConfig, v| c.0.enabled = v);
    let _b = app
        .add_tunable(&LOCAL_HIGHLIGHT_CONTRAST)
        .bind_resource(|c: &mut LocalExposureConfig, v| c.0.highlight_contrast = v);
    let _b = app
        .add_tunable(&LOCAL_SHADOW_CONTRAST)
        .bind_resource(|c: &mut LocalExposureConfig, v| c.0.shadow_contrast = v);
    let _b = app.add_tunable(&LOCAL_DETAIL).bind_resource(|c: &mut LocalExposureConfig, v| c.0.detail = v);
    let _b = app
        .add_tunable(&LOCAL_MIDDLE_GREY)
        .bind_resource(|c: &mut LocalExposureConfig, v| c.0.middle_grey = v);
    let _b = app.add_tunable(&LOCAL_BLEND).bind_resource(|c: &mut LocalExposureConfig, v| c.0.blend = v);
    app.add_feature_switch(&LOCAL_SWITCH);

    let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
    render_app
        .init_resource::<LocalExposureConfig>()
        .add_systems(ExtractSchedule, extract_config)
        .add_systems(RenderStartup, init_pipelines)
        .add_systems(
            Core3d,
            local_exposure_pass
                .after(AutoExposureSystems)
                .after(bloom)
                .before(tonemapping)
                .in_set(Core3dSystems::PostProcess),
        );
}

#[derive(Resource)]
struct LocalExposurePipelines {
    grid_layout: BindGroupLayoutDescriptor,
    apply_layout: BindGroupLayoutDescriptor,
    clear_pipeline: CachedComputePipelineId,
    splat_pipeline: CachedComputePipelineId,
    blur_pipeline: CachedComputePipelineId,
    apply_pipeline: CachedRenderPipelineId,
    grid_3d: Buffer,
    grid_2d: Buffer,
    bilateral_view: TextureView,
    gaussian_view: TextureView,
    sampler: Sampler,
}

#[allow(clippy::too_many_lines)]
fn init_pipelines(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    assets: Res<AssetServer>,
    fullscreen: Res<FullscreenShader>,
) {
    let grid_layout = BindGroupLayoutDescriptor::new(
        "local_exposure_grid",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, std::num::NonZeroU64::new(UNIFORM_BYTES)),
                texture_2d(TextureSampleType::Float { filterable: false }),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_storage_3d(GRID_FORMAT, StorageTextureAccess::WriteOnly),
                texture_storage_2d(GRID_FORMAT, StorageTextureAccess::WriteOnly),
                uniform_buffer::<ViewUniform>(true),
            ),
        ),
    );
    let apply_layout = BindGroupLayoutDescriptor::new(
        "local_exposure_apply",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                uniform_buffer_sized(false, std::num::NonZeroU64::new(UNIFORM_BYTES)),
                texture_2d(TextureSampleType::Float { filterable: true }),
                texture_3d(TextureSampleType::Float { filterable: true }),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<ViewUniform>(true),
            ),
        ),
    );

    let grid_shader: Handle<Shader> = load_embedded_asset!(assets.as_ref(), "shaders/local_exposure_grid.wesl");
    let apply_shader: Handle<Shader> = load_embedded_asset!(assets.as_ref(), "shaders/local_exposure_apply.wesl");

    let mk_compute = |label: &'static str, entry: &'static str| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![grid_layout.clone()],
            shader: grid_shader.clone(),
            entry_point: Some(entry.into()),
            ..ComputePipelineDescriptor::default()
        })
    };
    let clear_pipeline = mk_compute("local_exposure_clear", "clear_grid");
    let splat_pipeline = mk_compute("local_exposure_splat", "splat_grid");
    let blur_pipeline = mk_compute("local_exposure_blur", "blur_grid");

    let apply_pipeline = cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("local_exposure_apply".into()),
        layout: vec![apply_layout.clone()],
        vertex: fullscreen.to_vertex_state(),
        fragment: Some(FragmentState {
            shader: apply_shader,
            entry_point: Some("fragment".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..FragmentState::default()
        }),
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        immediate_size: 0,
        zero_initialize_workgroup_memory: false,
    });

    let cells_3d = u64::from(GRID_X * GRID_Y * GRID_Z);
    let cells_2d = u64::from(GRID_X * GRID_Y);
    let grid_3d = device.create_buffer(&BufferDescriptor {
        label: Some("local_exposure_grid_3d"),
        size: cells_3d * 8,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let grid_2d = device.create_buffer(&BufferDescriptor {
        label: Some("local_exposure_grid_2d"),
        size: cells_2d * 8,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let bilateral_tex = device.create_texture(&TextureDescriptor {
        label: Some("local_exposure_bilateral"),
        size: Extent3d { width: GRID_X, height: GRID_Y, depth_or_array_layers: GRID_Z },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format: GRID_FORMAT,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let gaussian_tex = device.create_texture(&TextureDescriptor {
        label: Some("local_exposure_gaussian"),
        size: Extent3d { width: GRID_X, height: GRID_Y, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: GRID_FORMAT,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let bilateral_view = bilateral_tex.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D3),
        ..TextureViewDescriptor::default()
    });
    let gaussian_view = gaussian_tex.create_view(&TextureViewDescriptor::default());
    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("local_exposure_sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..SamplerDescriptor::default()
    });

    commands.insert_resource(LocalExposurePipelines {
        grid_layout,
        apply_layout,
        clear_pipeline,
        splat_pipeline,
        blur_pipeline,
        apply_pipeline,
        grid_3d,
        grid_2d,
        bilateral_view,
        gaussian_view,
        sampler,
    });
}

fn pack_uniform(s: &LocalExposureSettings) -> [u8; 32] {
    let range = (LOG_LUM_MAX - LOG_LUM_MIN).max(1.0);
    let params0 = Vec4::new(
        s.highlight_contrast,
        s.shadow_contrast,
        s.detail,
        s.middle_grey.max(1e-4).log2(),
    );
    let params1 = Vec4::new(s.blend.clamp(0.0, 1.0), LOG_LUM_MIN, 1.0 / range, range);
    let mut out = [0u8; 32];
    for (i, v) in [
        params0.x, params0.y, params0.z, params0.w, params1.x, params1.y, params1.z, params1.w,
    ]
    .iter()
    .enumerate()
    {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn local_exposure_pass(
    view: ViewQuery<(&ExtractedCamera, &ViewTarget, &ViewUniformOffset)>,
    config: Res<LocalExposureConfig>,
    pipelines: Option<Res<LocalExposurePipelines>>,
    view_uniforms: Res<ViewUniforms>,
    cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    if !config.0.enabled {
        return;
    }
    let (camera, view_target, view_offset) = view.into_inner();
    if !camera.hdr {
        return;
    }
    let (Some(res), Some(view_binding)) = (pipelines, view_uniforms.uniforms.binding()) else { return };
    let (Some(clear), Some(splat), Some(blur), Some(apply)) = (
        cache.get_compute_pipeline(res.clear_pipeline),
        cache.get_compute_pipeline(res.splat_pipeline),
        cache.get_compute_pipeline(res.blur_pipeline),
        cache.get_render_pipeline(res.apply_pipeline),
    ) else {
        return;
    };

    let bytes = pack_uniform(&config.0);
    let uniform = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
        label: Some("local_exposure_uniform"),
        contents: &bytes,
        usage: BufferUsages::UNIFORM,
    });

    let post_process = view_target.post_process_write();
    let grid_bg = ctx.render_device().create_bind_group(
        "local_exposure_grid_bg",
        &cache.get_bind_group_layout(&res.grid_layout),
        &BindGroupEntries::sequential((
            uniform.as_entire_binding(),
            post_process.source,
            res.grid_3d.as_entire_binding(),
            res.grid_2d.as_entire_binding(),
            &res.bilateral_view,
            &res.gaussian_view,
            view_binding.clone(),
        )),
    );
    let apply_bg = ctx.render_device().create_bind_group(
        "local_exposure_apply_bg",
        &cache.get_bind_group_layout(&res.apply_layout),
        &BindGroupEntries::sequential((
            uniform.as_entire_binding(),
            post_process.source,
            &res.bilateral_view,
            &res.gaussian_view,
            &res.sampler,
            view_binding,
        )),
    );

    let size = camera.physical_target_size.unwrap_or(bevy_math::UVec2::new(1280, 720));
    let splat_x = size.x.div_ceil(SPLAT_STRIDE).div_ceil(8);
    let splat_y = size.y.div_ceil(SPLAT_STRIDE).div_ceil(8);
    let clear_groups = (GRID_X * GRID_Y * GRID_Z).div_ceil(64);

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "local_exposure");

    {
        let mut cpass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor { label: Some("local_exposure_grid"), timestamp_writes: None });
        cpass.set_bind_group(0, &grid_bg, &[view_offset.offset]);
        cpass.set_pipeline(clear);
        cpass.dispatch_workgroups(clear_groups, 1, 1);
        cpass.set_pipeline(splat);
        cpass.dispatch_workgroups(splat_x.max(1), splat_y.max(1), 1);
        cpass.set_pipeline(blur);
        cpass.dispatch_workgroups(GRID_X.div_ceil(8), GRID_Y.div_ceil(4), GRID_Z.div_ceil(2));
    }

    {
        let mut rpass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("local_exposure_apply"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: post_process.destination,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_render_pipeline(apply);
        rpass.set_bind_group(0, &apply_bg, &[view_offset.offset]);
        rpass.draw(0..3, 0..1);
    }

    time_span.end(ctx.command_encoder());
}
