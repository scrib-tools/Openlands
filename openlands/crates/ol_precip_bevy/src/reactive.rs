//! Precipitation reactive mask pass (`RO-6`, `openlands/docs/specs/render-order.md`).
//!
//! Draws active visible [`PrecipLayer`] meshes into a cached `R8Unorm` render-resolution texture
//! in [`FrameStage::TranslucentMotion`] (after `main_transparent_pass_3d`, before
//! `Core3dSystems::EarlyPostProcess` / DLSS) using `BlendOperation::Max` and read-only reverse-Z
//! depth testing (`GreaterEqual`). Publishes [`ViewReactiveMask`] onto the render-world view so
//! DLSS Super Resolution (`bias`) and Ray Reconstruction (`responsivity_mask`) suppress temporal
//! ghosting behind fast-moving rain streaks and snow/ash flakes.

use std::any::TypeId;

use bevy_app::App;
use bevy_asset::{AssetId, AssetServer};
use bevy_camera::visibility::ViewVisibility;
use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::IntoScheduleConfigs;
use bevy_mesh::{Mesh, Mesh3d, MeshVertexBufferLayouts};
use bevy_pbr::{MeshMaterial3d, PreparedMaterial};
use bevy_render::camera::{ExtractedCamera, TemporalJitter};
use bevy_render::erased_render_asset::ErasedRenderAssets;
use bevy_render::material_bind_groups::MaterialBindGroupAllocators;
use bevy_render::mesh::allocator::MeshAllocator;
use bevy_render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy_render::render_asset::RenderAssets;
use bevy_render::render_resource::binding_types::uniform_buffer;
use bevy_render::render_resource::{
    AsBindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BlendComponent, BlendFactor,
    BlendOperation, BlendState, CachedRenderPipelineId, ColorTargetState, ColorWrites, CompareFunction,
    DepthBiasState, DepthStencilState, Extent3d, FragmentState, LoadOp, MultisampleState, Operations, PipelineCache, PrimitiveState,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipelineDescriptor,
    ShaderStages, StencilState, StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    VertexState,
};
use bevy_render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy_render::texture::{CachedTexture, TextureCache};
use bevy_render::view::{Msaa, ViewDepthStencilTexture, ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy_shader::ShaderDefVal;
use ol_render_order_bevy::{add_pass, FrameStage, ViewReactiveMask, CORE_3D_DEPTH_FORMAT};
use bevy_render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};

use crate::{drop_mesh, PrecipLayer, PrecipMaterial, ATTRIBUTE_DROP, PRECIP_SHADER};

#[derive(Resource, Default)]
struct ExtractedPrecipReactive {
    draws: Vec<(AssetId<Mesh>, AssetId<PrecipMaterial>)>,
}

#[derive(Resource)]
struct PrecipReactivePipeline {
    view_layout: BindGroupLayoutDescriptor,
    pipeline: CachedRenderPipelineId,
}

#[derive(Component)]
struct PrecipReactiveTarget(CachedTexture);

pub(crate) fn build(app: &mut App) {
    if app.get_sub_app(RenderApp).is_none() {
        return;
    }
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
    render_app
        .init_resource::<ExtractedPrecipReactive>()
        .add_systems(RenderStartup, init_pipeline)
        .add_systems(ExtractSchedule, extract_layers)
        .add_systems(Render, prepare_reactive_mask.in_set(RenderSystems::PrepareResources));
    add_pass(
        app,
        FrameStage::TranslucentMotion,
        reactive_pass.into_system_set().intern(),
        &[],
        reactive_pass,
    );
}

#[allow(clippy::needless_pass_by_value)]
fn init_pipeline(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    assets: Res<AssetServer>,
) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "precip_reactive_view",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (uniform_buffer::<ViewUniform>(true),),
        ),
    );
    let material_layout = PrecipMaterial::bind_group_layout_descriptor(&device);
    let mut layouts = MeshVertexBufferLayouts::default();
    let sample_mesh = drop_mesh(1, 0);
    let layout_ref = sample_mesh.get_mesh_vertex_buffer_layout(&mut layouts);
    let vertex_layout = layout_ref
        .0
        .get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            ATTRIBUTE_DROP.at_shader_location(2),
        ])
        .expect("precip drop mesh vertex layout");

    let shader = assets.load(PRECIP_SHADER);
    let defs = vec![
        ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 1),
        ShaderDefVal::Bool("PRECIP_REACTIVE".into(), true),
    ];
    let pipeline = cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("precip_reactive_mask".into()),
        layout: vec![view_layout.clone(), material_layout],
        vertex: VertexState {
            shader: shader.clone(),
            shader_defs: defs.clone(),
            entry_point: Some("vertex".into()),
            buffers: vec![vertex_layout],
            constants: Vec::default(),
        },
        fragment: Some(FragmentState {
            shader,
            shader_defs: defs,
            entry_point: Some("reactive".into()),
            constants: Vec::default(),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Max,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Max,
                    },
                }),
                write_mask: ColorWrites::RED,
            })],
        }),
        primitive: PrimitiveState::default(),
        depth_stencil: Some(DepthStencilState {
            format: CORE_3D_DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(CompareFunction::GreaterEqual),
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState::default(),
        ..Default::default()
    });
    commands.insert_resource(PrecipReactivePipeline { view_layout, pipeline });
}

#[allow(clippy::type_complexity)]
fn extract_layers(
    mut out: ResMut<ExtractedPrecipReactive>,
    layers: Extract<
        Query<
            (&Mesh3d, &MeshMaterial3d<PrecipMaterial>, &ViewVisibility),
            With<PrecipLayer>,
        >,
    >,
) {
    out.draws.clear();
    for (mesh, mat, vis) in &layers {
        if vis.get() {
            out.draws.push((mesh.id(), mat.id()));
        }
    }
}

#[allow(clippy::type_complexity, clippy::needless_pass_by_value)]
fn prepare_reactive_mask(
    mut commands: Commands,
    extracted: Res<ExtractedPrecipReactive>,
    pipeline_res: Option<Res<PrecipReactivePipeline>>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut cache: ResMut<TextureCache>,
    views: Query<(
        Entity,
        &ExtractedCamera,
        &Msaa,
        Has<TemporalJitter>,
    )>,
) {
    let pipeline_ready = pipeline_res
        .as_ref()
        .is_some_and(|p| pipeline_cache.get_render_pipeline(p.pipeline).is_some());
    let active = !extracted.draws.is_empty() && pipeline_ready;
    for (entity, camera, msaa, has_jitter) in &views {
        if active
            && has_jitter
            && msaa.samples() == 1
            && let Some(target_size) = camera.physical_target_size
            && target_size.x > 0
            && target_size.y > 0
        {
            // Match the full target texture size of `ViewDepthStencilTexture` and DLSS inputs
            // (`partial_texture_size` selects the active render sub-rect inside it).
            let cached = cache.get(
                &device,
                TextureDescriptor {
                    label: Some("precip_reactive_mask"),
                    size: Extent3d { width: target_size.x, height: target_size.y, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::R8Unorm,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            );
            let view = cached.default_view.clone();
            commands.entity(entity).insert((
                PrecipReactiveTarget(cached),
                ViewReactiveMask { view, written: false },
            ));
        } else {
            commands.entity(entity).remove::<(PrecipReactiveTarget, ViewReactiveMask)>();
        }
    }
}

type ReactiveViewData<'a> = (
    &'a PrecipReactiveTarget,
    &'a mut ViewReactiveMask,
    &'a ViewDepthStencilTexture,
    &'a ViewUniformOffset,
    &'a ExtractedCamera,
    Option<&'a MainPassResolutionOverride>,
);

#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
fn reactive_pass(
    view: ViewQuery<ReactiveViewData<'static>>,
    extracted: Res<ExtractedPrecipReactive>,
    pipeline_res: Option<Res<PrecipReactivePipeline>>,
    pipeline_cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    meshes: Res<RenderAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    allocators: Res<MaterialBindGroupAllocators>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (target, mut reactive_mask, depth, view_offset, camera, res_override) = view.into_inner();
    reactive_mask.written = false;

    let clear_only = |ctx: &mut RenderContext| {
        let _pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
            label: Some("precip_reactive_mask_clear"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &target.0.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    #[allow(clippy::default_trait_access)]
                    load: LoadOp::Clear(Default::default()),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    };

    if extracted.draws.is_empty() || target.0.texture.size() != depth.texture().size() {
        clear_only(&mut ctx);
        return;
    }
    let Some(pipeline_res) = pipeline_res else {
        clear_only(&mut ctx);
        return;
    };
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_res.pipeline) else {
        clear_only(&mut ctx);
        return;
    };
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        clear_only(&mut ctx);
        return;
    };
    let Some(mat_allocator) = allocators.get(&TypeId::of::<PrecipMaterial>()) else {
        clear_only(&mut ctx);
        return;
    };

    let view_bg = device.create_bind_group(
        "precip_reactive_view",
        &pipeline_cache.get_bind_group_layout(&pipeline_res.view_layout),
        &BindGroupEntries::sequential((view_binding,)),
    );

    let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
        label: Some("precip_reactive_mask"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &target.0.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                #[allow(clippy::default_trait_access)]
                load: LoadOp::Clear(Default::default()),
                store: StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
            view: &depth.attachment.texture.default_view,
            depth_ops: None,
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(v) = Viewport::from_viewport_and_override(camera.viewport.as_ref(), res_override) {
        #[allow(clippy::cast_precision_loss)]
        pass.set_viewport(
            v.physical_position.x as f32,
            v.physical_position.y as f32,
            v.physical_size.x as f32,
            v.physical_size.y as f32,
            v.depth.start,
            v.depth.end,
        );
    }
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &view_bg, &[view_offset.offset]);

    for &(mesh_id, mat_id) in &extracted.draws {
        let Some(gpu_mesh) = meshes.get(mesh_id) else { continue };
        let Some(vslice) = mesh_allocator.mesh_vertex_slice(&mesh_id) else { continue };
        let Some(prepared) = materials.get(mat_id.untyped()) else { continue };
        let Some(mat_bg) = mat_allocator.get(prepared.binding.group).and_then(|g| g.bind_group()) else { continue };
        pass.set_bind_group(1, mat_bg, &[]);
        pass.set_vertex_buffer(0, *vslice.buffer.slice(..));
        match &gpu_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed { index_format, count } => {
                let Some(islice) = mesh_allocator.mesh_index_slice(&mesh_id) else { continue };
                pass.set_index_buffer(*islice.buffer.slice(..), *index_format);
                pass.draw_indexed(islice.range.clone(), vslice.range.start.cast_signed(), 0..1);
                let _ = count;
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vslice.range.clone(), 0..1);
            }
        }
    }
    reactive_mask.written = true;
}
