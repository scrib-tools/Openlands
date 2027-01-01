//! Render-world half of cached static sun shadows: draws in-flight static bakes (`BAKE = 32 +
//! cascade`), blits active bakes into the live cascade depth slice (`lay_down_bakes`), and
//! hands only dynamic movers to the `LIVE = 16 + cascade` shadow views.
//!
//! Ported from Renzora (`crates/renzora_lighting/src/baked/render.rs`, commit `0568699`,
//! MIT OR Apache-2.0) and adapted to Bevy 0.20.1 / wgpu 30.0.2 + Openlands' SH-44 shadow
//! completeness (`PreprocessPipelines::pipelines_are_loaded` and `PreprocessBindGroups`) and
//! stock fallback when `current` is not yet ready.

use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

use bevy_app::App;
use bevy_asset::{AssetServer, Handle, embedded_asset};
use bevy_camera::primitives::Frustum;
use bevy_camera::visibility::RenderLayers;
use bevy_core_pipeline::{Core3d, FullscreenShader};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemChangeTick;
use bevy_math::UVec4;
use bevy_mesh::Mesh3d;
use bevy_pbr::{
    CORE_3D_SHADOW_MAP_FORMAT, EARLY_SHADOW_PASS, LightEntity, LightKeyCache, MeshPipelineKey,
    PbrPlugin, PendingShadowQueues, PreprocessBindGroups, PreprocessPipelines, Shadow, ShadowView,
    SpecializedShadowMaterialPipelineCache, SpecializedShadowMaterialViewPipelineCache,
    ViewLightEntities, check_views_lights_need_specialization, per_view_shadow_pass,
    prepare_lights,
};
use bevy_render::batching::gpu_preprocessing::{GpuPreprocessingMode, GpuPreprocessingSupport};
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::render_phase::{BinnedRenderPhase, ViewBinnedRenderPhases};
use bevy_render::render_resource::binding_types::texture_depth_2d;
use bevy_render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    CachedRenderPipelineId, CompareFunction, DepthBiasState, DepthStencilState, Extent3d,
    FragmentState, PipelineCache, RenderPassDescriptor, RenderPipelineDescriptor, ShaderStages,
    StencilState, StoreOp, TextureDescriptor, TextureDimension, TextureUsages, TextureView,
    TextureViewDescriptor,
};
use bevy_render::renderer::{RenderContext, RenderDevice, ViewQuery, render_system};
use bevy_render::sync_world::MainEntity;
use bevy_render::texture::{DepthStencilViewAttachment, DepthStencilViews};
use bevy_render::view::{
    ColorGrading, ExtractedView, NoIndirectDrawing, RenderShadowMapVisibleEntities,
    RenderVisibleEntities, RetainedViewEntity,
};
use bevy_render::{Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems};
use bevy_shader::Shader;
use bevy_shape::{HalfSpace, ViewFrustum};
use bevy_transform::components::GlobalTransform;

use super::cells::{Cell, CellId, FinishedBakes, ShadowPlan};

/// Subview index bases (`16 + cascade` for live movers, `32 + cascade` for static bake).
/// Non-overlapping with Bevy's `0..4`, `sun_view.rs`'s `0xFA..`, and skipped by Openlands'
/// `takes_gpu_culled_meshes` patch (`vendor/bevy_pbr/src/render/mesh.rs`).
// tunables: const (subview index base for live mover sun cascades)
const LIVE: u32 = 16;
// tunables: const (subview index base for static bake sun cascades)
const BAKE: u32 = 32;

/// Frames to wait for pending shadow assets before accepting the bake anyway.
// tunables: const (max frames to wait on pending shadow assets before committing bake)
const PATIENCE: u32 = 90;

pub(super) fn finish(app: &mut App) {
    if cfg!(target_arch = "wasm32") {
        return;
    }
    let Some(finished) = app.world().get_resource::<FinishedBakes>().cloned() else {
        return;
    };
    if !app.is_plugin_added::<PbrPlugin>() || app.get_sub_app(RenderApp).is_none() {
        return;
    }
    embedded_asset!(app, "lay_down.wesl");
    let shader = app
        .world()
        .resource::<AssetServer>()
        .load("embedded://ol_sky_bevy/baked_sun/lay_down.wesl");
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .insert_resource(finished)
        .insert_resource(LayDownShader(shader))
        .init_resource::<Planned>()
        .init_gpu_resource::<LayDown>()
        .init_gpu_resource::<ShadowViews>()
        .init_gpu_resource::<Bakes>()
        .add_systems(ExtractSchedule, extract_plan)
        .add_systems(
            Render,
            (
                take_our_views_out
                    .in_set(RenderSystems::CreateViews)
                    .before(prepare_lights),
                make_our_views
                    .in_set(RenderSystems::CreateViews)
                    .after(prepare_lights),
                publish_casters
                    .in_set(RenderSystems::Specialize)
                    .before(check_views_lights_need_specialization),
                take_casters_back.in_set(RenderSystems::QueueSweep),
                // After `PrepareBindGroups` (`PreprocessBindGroups` present) and before `render_system`.
                check_bakes
                    .in_set(RenderSystems::Render)
                    .before(render_system),
                report_bakes.in_set(RenderSystems::Cleanup),
            ),
        )
        // Chained in `bevy_pbr`: `per_view_shadow_pass::<EARLY_SHADOW_PASS>` precedes
        // `cascade1..3` and all `LATE_SHADOW_PASS` systems.
        .add_systems(
            Core3d,
            lay_down_bakes.before(per_view_shadow_pass::<EARLY_SHADOW_PASS>),
        );
}

struct PlannedView {
    light: MainEntity,
    camera: MainEntity,
    cascade: u32,
    current: Option<CellId>,
    next: Option<Cell>,
    casters: Vec<(Entity, MainEntity)>,
}

impl PlannedView {
    fn id(&self, base: u32) -> RetainedViewEntity {
        RetainedViewEntity::new(self.light, Some(self.camera), base + self.cascade)
    }
}

#[derive(Resource, Default)]
struct Planned {
    views: Vec<PlannedView>,
    kept: HashSet<CellId>,
}

fn as_caster(entity: Entity) -> (Entity, MainEntity) {
    (Entity::PLACEHOLDER, MainEntity::from(entity))
}

fn extract_plan(plan: Extract<Res<ShadowPlan>>, mut planned: ResMut<Planned>) {
    planned.kept.clear();
    planned.kept.extend(plan.bakes());
    let mut spare: Vec<_> = planned.views.drain(..).map(|v| v.casters).collect();
    planned.views.extend(plan.cascades().map(|c| {
        let mut casters = spare.pop().unwrap_or_default();
        casters.clear();
        casters.extend(c.casters.iter().copied().map(as_caster));
        PlannedView {
            light: c.key.light.into(),
            camera: c.key.camera.into(),
            cascade: c.key.cascade,
            current: c.current,
            next: c.next.cloned(),
            casters,
        }
    }));
}

#[derive(Default)]
struct ViewState {
    light: Option<Entity>,
    casters: RenderVisibleEntities,
    phase: Option<BinnedRenderPhase<Shadow>>,
    key: Option<MeshPipelineKey>,
    pipelines: Option<SpecializedShadowMaterialViewPipelineCache>,
    used: bool,
}

#[derive(Resource, Default)]
struct ShadowViews(HashMap<RetainedViewEntity, ViewState>);

fn take_our_views_out(
    mut views: ResMut<ShadowViews>,
    mut phases: ResMut<ViewBinnedRenderPhases<Shadow>>,
    mut keys: ResMut<LightKeyCache>,
    mut pipelines: ResMut<SpecializedShadowMaterialPipelineCache>,
) {
    views.0.retain(|id, view| {
        view.phase = phases.remove(id);
        view.key = keys.remove(id);
        view.pipelines = pipelines.remove(id);
        std::mem::take(&mut view.used)
    });
}

struct Baked {
    view: TextureView,
    bind_group: BindGroup,
    texels: u32,
    ready: bool,
    reported: bool,
    waited: u32,
    drawer: Option<Entity>,
    id: RetainedViewEntity,
    drawn: AtomicBool,
}

#[derive(Resource, Default)]
struct Bakes {
    maps: HashMap<CellId, Baked>,
    spare: Option<(TextureView, BindGroup, u32)>,
    laid: HashMap<Entity, BindGroup>,
}

impl Bakes {
    fn drawing(&self) -> impl Iterator<Item = &Baked> {
        self.maps.values().filter(|b| b.drawer.is_some())
    }
}

type LiveView = (
    &'static LightEntity,
    &'static mut ExtractedView,
    &'static RenderLayers,
    Has<NoIndirectDrawing>,
);

#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn make_our_views(
    mut commands: Commands,
    planned: Res<Planned>,
    mut views: ResMut<ShadowViews>,
    mut bakes: ResMut<Bakes>,
    mut phases: ResMut<ViewBinnedRenderPhases<Shadow>>,
    mut keys: ResMut<LightKeyCache>,
    mut pipelines: ResMut<SpecializedShadowMaterialPipelineCache>,
    mut cameras: Query<(&MainEntity, &mut ViewLightEntities)>,
    mut live_views: Query<LiveView>,
    preprocessing: Res<GpuPreprocessingSupport>,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    lay_down: Res<LayDown>,
) {
    let bakes = &mut *bakes;
    bakes.laid.clear();
    bakes.maps.retain(|id, map| {
        if let Some(drawer) = map.drawer.take() {
            commands.entity(drawer).despawn();
        }
        let keep = planned.kept.contains(id);
        if !keep {
            bakes.spare = Some((map.view.clone(), map.bind_group.clone(), map.texels));
        }
        keep
    });

    let mut use_view = |id: RetainedViewEntity,
                        light: Entity,
                        mode: GpuPreprocessingMode,
                        instead_of: Option<RetainedViewEntity>| {
        if let Some(bevys) = instead_of {
            phases.remove(&bevys);
            keys.remove(&bevys);
            pipelines.remove(&bevys);
        }
        let view = views.0.entry(id).or_default();
        view.used = true;
        view.light = Some(light);
        if let Some(phase) = view.phase.take() {
            phases.insert(id, phase);
        }
        phases.prepare_for_new_frame(id, mode);
        if let Some(key) = view.key.take() {
            keys.insert(id, key);
        }
        if let Some(cache) = view.pipelines.take() {
            pipelines.insert(id, cache);
        }
    };

    for (camera, mut lights) in &mut cameras {
        let mut drawers = Vec::new();
        for &live_entity in &lights.lights {
            let Ok((light, mut live, layers, no_indirect)) = live_views.get_mut(live_entity) else {
                continue;
            };
            let LightEntity::Directional { light_entity, .. } = light else {
                continue;
            };
            let Some(plan) = planned
                .views
                .iter()
                .find(|p| p.camera == *camera && p.id(0) == live.retained_view_entity)
            else {
                continue;
            };
            let mode = preprocessing.min(if no_indirect {
                GpuPreprocessingMode::PreprocessingOnly
            } else {
                GpuPreprocessingMode::Culling
            });

            // Only remap the live view to `LIVE` (dynamic movers only) once an active baked static
            // map exists; while waiting for the first bake or after a jump/sun turn, Bevy's stock
            // cascade view (`plan.id(0)`) draws seamlessly with zero missing shadows.
            if let Some(map) = plan.current.and_then(|id| bakes.maps.get(&id)) {
                live.retained_view_entity = plan.id(LIVE);
                use_view(plan.id(LIVE), *light_entity, mode, Some(plan.id(0)));
                bakes.laid.insert(live_entity, map.bind_group.clone());
            }

            let Some(next) = &plan.next else {
                continue;
            };
            let map = bakes.maps.entry(next.id).or_insert_with(|| {
                let (view, bind_group) = match bakes.spare.take_if(|s| s.2 == next.bounds.texels) {
                    Some((view, bind_group, _)) => (view, bind_group),
                    None => new_map(&device, &pipeline_cache, &lay_down, next.bounds.texels),
                };
                Baked {
                    view,
                    bind_group,
                    texels: next.bounds.texels,
                    ready: false,
                    reported: false,
                    waited: 0,
                    drawer: None,
                    id: plan.id(BAKE),
                    drawn: AtomicBool::new(false),
                }
            });
            if map.reported {
                continue;
            }
            let drawer_id = spawn_bake_drawer(
                &mut commands,
                plan,
                next,
                &map.view,
                *light_entity,
                live.target_format,
                layers,
                no_indirect,
            );
            map.drawer = Some(drawer_id);
            drawers.push(drawer_id);
            use_view(plan.id(BAKE), *light_entity, mode, None);
        }
        lights.lights.extend(drawers);
    }
}

#[allow(clippy::too_many_arguments, reason = "spawn helper")]
fn spawn_bake_drawer(
    commands: &mut Commands,
    plan: &PlannedView,
    next: &Cell,
    depth_view: &TextureView,
    light_entity: Entity,
    target_format: bevy_render::render_resource::TextureFormat,
    layers: &RenderLayers,
    no_indirect: bool,
) -> Entity {
    let cascade = &next.cascade;
    let mut frustum = Frustum(ViewFrustum::from_clip_from_world(&cascade.clip_from_world));
    let near = &mut frustum.half_spaces[ViewFrustum::NEAR_PLANE_IDX];
    *near = HalfSpace::new(near.normal().extend(f32::INFINITY));
    let mut drawer = commands.spawn((
        ShadowView {
            depth_attachment: DepthStencilViewAttachment::new(
                DepthStencilViews::DepthOnly {
                    depth_view: depth_view.clone(),
                },
                Some(0.0),
                None,
            ),
            pass_name: format!("bake_shadow_cascade_{}", plan.cascade),
        },
        ExtractedView {
            retained_view_entity: plan.id(BAKE),
            viewport: UVec4::new(0, 0, next.bounds.texels, next.bounds.texels),
            world_from_view: GlobalTransform::from(cascade.world_from_cascade),
            clip_from_view: cascade.clip_from_cascade,
            clip_from_world: Some(cascade.clip_from_world),
            target_format,
            color_grading: ColorGrading::default(),
            invert_culling: false,
        },
        frustum,
        LightEntity::Directional {
            light_entity,
            cascade_index: plan.cascade as usize,
        },
        layers.clone(),
    ));
    if no_indirect {
        drawer.insert(NoIndirectDrawing);
    }
    drawer.id()
}

fn new_map(
    device: &RenderDevice,
    pipeline_cache: &PipelineCache,
    lay_down: &LayDown,
    texels: u32,
) -> (TextureView, BindGroup) {
    let view = device
        .create_texture(&TextureDescriptor {
            label: Some("baked_shadow_map"),
            size: Extent3d {
                width: texels,
                height: texels,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: CORE_3D_SHADOW_MAP_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(
        "baked_shadow_map",
        &pipeline_cache.get_bind_group_layout(&lay_down.layout),
        &BindGroupEntries::single(&view),
    );
    (view, bind_group)
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn publish_casters(
    ticks: SystemChangeTick,
    planned: Res<Planned>,
    mut views: ResMut<ShadowViews>,
    mut lights: Query<&mut RenderShadowMapVisibleEntities>,
) {
    let mut bake_list = Vec::new();
    for plan in &planned.views {
        for base in [LIVE, BAKE] {
            let id = plan.id(base);
            let Some(view) = views.0.get_mut(&id).filter(|v| v.used) else {
                continue;
            };
            let casters = match &plan.next {
                Some(next) if base == BAKE => {
                    bake_list.clear();
                    bake_list.extend(next.casters.iter().copied().map(as_caster));
                    &bake_list
                }
                _ => &plan.casters,
            };
            let mut list = std::mem::take(&mut view.casters);
            let meshes = list.classes.entry(TypeId::of::<Mesh3d>()).or_default();
            meshes.prepare_for_new_frame();
            meshes.update_cpu_culled_entities(casters);
            if let Some(mut light) = view.light.and_then(|l| lights.get_mut(l).ok()) {
                let now: Tick = ticks.this_run();
                light.subviews.insert(id, (now, list));
            }
        }
    }
}

fn take_casters_back(
    mut views: ResMut<ShadowViews>,
    mut lights: Query<&mut RenderShadowMapVisibleEntities>,
) {
    for (id, view) in views.0.iter_mut().filter(|(_, v)| v.used) {
        if let Some((_, list)) = view
            .light
            .and_then(|l| lights.get_mut(l).ok())
            .and_then(|mut l| l.subviews.remove(id))
        {
            view.casters = list;
        }
    }
}

/// Verifies SH-44 truthful completeness before committing a static bake: `lay_down` pipeline,
/// specialized shadow pipelines, GPU preprocessing pipelines + bind groups, and `PendingShadowQueues`.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn check_bakes(
    mut bakes: ResMut<Bakes>,
    pending: Res<PendingShadowQueues>,
    pipelines: Res<SpecializedShadowMaterialPipelineCache>,
    pipeline_cache: Res<PipelineCache>,
    preprocess: Option<Res<PreprocessPipelines>>,
    support: Res<GpuPreprocessingSupport>,
    drawer_views: Query<Has<PreprocessBindGroups>, With<ShadowView>>,
    lay_down: Res<LayDown>,
) {
    let preprocess_ready = preprocess
        .as_deref()
        .is_none_or(|p| p.pipelines_are_loaded(&pipeline_cache, &support));
    let needs_bg = support.max_supported_mode != GpuPreprocessingMode::None;

    for map in bakes.maps.values_mut().filter(|m| m.drawer.is_some()) {
        map.waited += 1;
        let has_bg = !needs_bg
            || map
                .drawer
                .is_some_and(|d| drawer_views.get(d).unwrap_or(false));
        let compiled = preprocess_ready
            && has_bg
            && pipeline_cache.get_render_pipeline(lay_down.pipeline).is_some()
            && pipelines.get(&map.id).is_none_or(|p| {
                p.values()
                    .all(|(id, ..)| pipeline_cache.get_render_pipeline(*id).is_some())
            });
        let no_pending = pending
            .get(&map.id)
            .is_none_or(|p| p.current_frame.is_empty());
        map.ready = compiled && (map.waited > PATIENCE || no_pending);
        map.drawn.store(false, Ordering::Relaxed);
    }
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn report_bakes(mut bakes: ResMut<Bakes>, finished: Res<FinishedBakes>) {
    for (id, map) in &mut bakes.maps {
        if map.drawer.is_some()
            && map.ready
            && !map.reported
            && map.drawn.load(Ordering::Relaxed)
        {
            map.reported = true;
            if let Ok(mut finished) = finished.0.lock() {
                finished.push(*id);
            }
        }
    }
}

#[derive(Resource)]
struct LayDownShader(Handle<Shader>);

#[derive(Resource)]
struct LayDown {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedRenderPipelineId,
}

impl FromWorld for LayDown {
    fn from_world(world: &mut World) -> Self {
        let layout = BindGroupLayoutDescriptor::new(
            "lay_down_baked_shadows",
            &BindGroupLayoutEntries::single(ShaderStages::FRAGMENT, texture_depth_2d()),
        );
        let pipeline = world
            .resource::<PipelineCache>()
            .queue_render_pipeline(RenderPipelineDescriptor {
                label: Some("lay_down_baked_shadows".into()),
                layout: vec![layout.clone()],
                vertex: world.resource::<FullscreenShader>().to_vertex_state(),
                depth_stencil: Some(DepthStencilState {
                    format: CORE_3D_SHADOW_MAP_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::Always),
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                fragment: Some(FragmentState {
                    shader: world.resource::<LayDownShader>().0.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            });
        Self { layout, pipeline }
    }
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn lay_down_bakes(
    view: ViewQuery<&ViewLightEntities>,
    shadow_views: Query<&ShadowView>,
    bakes: Res<Bakes>,
    lay_down: Res<LayDown>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let lights = view.into_inner();
    for map in bakes.drawing() {
        if map.drawer.is_some_and(|d| lights.lights.contains(&d)) {
            map.drawn.store(true, Ordering::Relaxed);
        }
    }
    if !lights.lights.iter().any(|l| bakes.laid.contains_key(l)) {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(lay_down.pipeline) else {
        return;
    };
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(ctx.command_encoder(), "baked_shadows");
    for light in &lights.lights {
        let (Some(bind_group), Ok(shadow)) = (bakes.laid.get(light), shadow_views.get(*light))
        else {
            continue;
        };
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("lay_down_baked_shadows"),
            color_attachments: &[],
            depth_stencil_attachment: Some(shadow.depth_attachment.get_attachment(StoreOp::Store)),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    span.end(ctx.command_encoder());
}
