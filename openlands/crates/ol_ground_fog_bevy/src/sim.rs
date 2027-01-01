//! Render-world 2D Stable Fluids compute solver (`docs/specs/ground-fog.md`, `shaders/fluid.wgsl`).

use std::num::NonZeroU64;

use bevy_asset::{AssetId, Assets, Handle, uuid_handle};
use bevy_core_pipeline::schedule::camera_driver;
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_math::{IVec2, IVec4, Vec2, Vec4};
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::render_asset::RenderAssets;
use bevy_render::render_resource::binding_types::{texture_2d, texture_storage_2d, uniform_buffer_sized};
use bevy_render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor,
    BufferUsages, CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, Origin3d,
    PipelineCache, ShaderStages, ShaderType, StorageTextureAccess, TexelCopyBufferLayout, TexelCopyTextureInfo,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewId,
};
use bevy_render::renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue};
use bevy_render::texture::GpuImage;
use bevy_render::{Extract, Render, RenderStartup, RenderSystems};
use bevy_shader::Shader;
use ol_diag_bevy::texview::{DebugTexture, DebugTextureAppExt};
use ol_ground_fog::{HEIGHT_SIZE, Impulse, MAX_IMPULSES, SIM_SIZE, ToroidalWindow};

const FLUID_SHADER: Handle<Shader> = uuid_handle!("4a6d8e12-3b7c-4f91-a205-8c7e1f4d9b23");
const FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Render-graph system set for the fluid simulation pass (runs before `camera_driver`).
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GroundFogSimSystems;

/// Main-world frame payload extracted into the render world each frame.
#[derive(Resource, Clone, Debug, Default)]
pub(crate) struct FluidFrame {
    pub on: bool,
    pub window: Option<ToroidalWindow>,
    pub height_min: IVec2,
    pub corner: Vec2,
    pub dt: f32,
    pub vorticity: f32,
    pub viscosity: f32,
    pub flow_speed: f32,
    pub refill_s: f32,
    pub pressure_iters: u32,
    pub wind: Vec2,
    pub impulses: Vec<Impulse>,
    pub field_image: AssetId<Image>,
    pub height_image: AssetId<Image>,
    /// Dirty heightmap upload: full `128 × 128 × 4` f16 RGBA bytes when any height cell updated.
    pub height_upload: Option<Vec<u8>>,
    pub height_generation: u64,
}

#[derive(Clone, Copy, Debug, Default, ShaderType)]
struct ImpulseGpu {
    pos_vel: Vec4,
    shape: Vec4,
}

#[derive(Clone, Copy, Debug, ShaderType)]
pub(crate) struct FluidParamsGpu {
    corner_cell: Vec4,
    window_cells: IVec4,
    sim_dt: Vec4,
    wind_meta: Vec4,
    grid_meta: IVec4,
    flow_meta: Vec4,
    impulses: [ImpulseGpu; MAX_IMPULSES],
}

impl FluidParamsGpu {
    fn from_frame(frame: &FluidFrame, prev_window: Option<ToroidalWindow>) -> Self {
        let win = frame.window.unwrap_or(ToroidalWindow { min_cell: IVec2::ZERO, range_m: 32.0, cells: SIM_SIZE });
        #[allow(clippy::cast_possible_truncation)]
        let cell_m = win.cell_m() as f32;
        let inv_cell_m = if cell_m > 1e-6 { 1.0 / cell_m } else { 8.0 };
        let compatible_prev = prev_window.filter(|p| p.cells == win.cells && (p.range_m - win.range_m).abs() <= 1e-3);
        let (prev_min, has_prev) = compatible_prev.map_or((win.min_cell, 0.0), |p| (p.min_cell, 1.0));
        let mut impulses = [ImpulseGpu::default(); MAX_IMPULSES];
        let count = frame.impulses.len().min(MAX_IMPULSES);
        for (dst, src) in impulses.iter_mut().zip(frame.impulses.iter().take(count)) {
            let [a, b] = src.to_words();
            *dst = ImpulseGpu { pos_vel: Vec4::from_array(a), shape: Vec4::from_array(b) };
        }
        #[allow(clippy::cast_precision_loss)]
        let count_f = count as f32;
        Self {
            corner_cell: Vec4::new(frame.corner.x, frame.corner.y, cell_m, inv_cell_m),
            window_cells: IVec4::new(prev_min.x, prev_min.y, win.min_cell.x, win.min_cell.y),
            sim_dt: Vec4::new(frame.dt.clamp(1.0 / 240.0, 1.0 / 20.0), frame.vorticity, frame.viscosity, frame.refill_s),
            wind_meta: Vec4::new(frame.wind.x, frame.wind.y, count_f, has_prev),
            grid_meta: IVec4::new(frame.height_min.x, frame.height_min.y, SIM_SIZE, HEIGHT_SIZE),
            flow_meta: Vec4::new(frame.flow_speed.clamp(0.1, 6.0), 0.0, 0.0, 0.0),
            impulses,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::min_size().get() as usize);
        let push_floats = |out: &mut Vec<u8>, v: Vec4| {
            for f in v.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
        };
        let push_ints = |out: &mut Vec<u8>, v: IVec4| {
            for i in v.to_array() {
                out.extend_from_slice(&i.to_le_bytes());
            }
        };
        push_floats(&mut out, self.corner_cell);
        push_ints(&mut out, self.window_cells);
        push_floats(&mut out, self.sim_dt);
        push_floats(&mut out, self.wind_meta);
        push_ints(&mut out, self.grid_meta);
        push_floats(&mut out, self.flow_meta);
        for imp in &self.impulses {
            push_floats(&mut out, imp.pos_vel);
            push_floats(&mut out, imp.shape);
        }
        out
    }
}

struct Pipelines {
    splat_vel: CachedComputePipelineId,
    splat_dens: CachedComputePipelineId,
    curl: CachedComputePipelineId,
    advect_vel: CachedComputePipelineId,
    divergence: CachedComputePipelineId,
    pressure: CachedComputePipelineId,
    project: CachedComputePipelineId,
    advect_density: CachedComputePipelineId,
}

impl Pipelines {
    fn queue(cache: &PipelineCache, layout: &BindGroupLayoutDescriptor) -> Self {
        let make = |entry: &'static str| {
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(format!("ground_fog_{entry}").into()),
                layout: vec![layout.clone()],
                shader: FLUID_SHADER,
                entry_point: Some(entry.into()),
                zero_initialize_workgroup_memory: false,
                ..ComputePipelineDescriptor::default()
            })
        };
        Self {
            splat_vel: make("splat_vel"),
            splat_dens: make("splat_dens"),
            curl: make("curl"),
            advect_vel: make("advect_vel"),
            divergence: make("divergence"),
            pressure: make("pressure"),
            project: make("project"),
            advect_density: make("advect_density"),
        }
    }

    fn ready(&self, cache: &PipelineCache) -> bool {
        [
            self.splat_vel,
            self.splat_dens,
            self.curl,
            self.advect_vel,
            self.divergence,
            self.pressure,
            self.project,
            self.advect_density,
        ]
        .iter()
        .all(|&id| cache.get_compute_pipeline(id).is_some())
    }
}

/// Reusable GPU bind groups cached across frames (rebuilt only if `field` or `height` `TextureView` changes).
struct CachedBindGroups {
    field_id: TextureViewId,
    height_id: TextureViewId,
    splat_vel: BindGroup,
    splat_dens: BindGroup,
    curl: BindGroup,
    advect_vel: BindGroup,
    div: [BindGroup; 2],
    jacobi_0_to_1: BindGroup,
    jacobi_1_to_0: BindGroup,
    project: [BindGroup; 2],
    advect_dens: BindGroup,
}

struct PreparedStep {
    pressure_iters: u32,
}

/// Render-world GPU buffers and compute pipelines for the 2D Stable Fluids solver.
#[derive(Resource)]
pub(crate) struct GroundFogGpu {
    params_buf: Buffer,
    vel: [TextureView; 2],
    pressure: [TextureView; 2],
    dens_tmp: TextureView,
    pressure_prev_idx: usize,
    held_window: Option<ToroidalWindow>,
    uploaded_height_gen: u64,
    last_field_view: Option<TextureView>,
    layout: BindGroupLayoutDescriptor,
    pipelines: Pipelines,
    bind_groups: Option<CachedBindGroups>,
    pending: Option<FluidFrame>,
    prepared: Option<PreparedStep>,
}

fn make_sim_tex(device: &RenderDevice, label: &'static str) -> TextureView {
    let edge = SIM_SIZE.unsigned_abs();
    device
        .create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d { width: edge, height: edge, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: FORMAT,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default())
}

impl FromWorld for GroundFogGpu {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("ground_fog_fluid_params"),
            size: FluidParamsGpu::min_size().get(),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vel = [make_sim_tex(device, "ground_fog_vel_0"), make_sim_tex(device, "ground_fog_vel_1")];
        let pressure = [make_sim_tex(device, "ground_fog_pressure_0"), make_sim_tex(device, "ground_fog_pressure_1")];
        let dens_tmp = make_sim_tex(device, "ground_fog_dens_tmp");
        let layout = BindGroupLayoutDescriptor::new(
            "ground_fog_fluid",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    uniform_buffer_sized(false, NonZeroU64::new(FluidParamsGpu::min_size().get())),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    texture_storage_2d(FORMAT, StorageTextureAccess::WriteOnly),
                ),
            ),
        );
        let pipelines = Pipelines::queue(world.resource::<PipelineCache>(), &layout);
        Self {
            params_buf,
            vel,
            pressure,
            dens_tmp,
            pressure_prev_idx: 0,
            held_window: None,
            uploaded_height_gen: 0,
            last_field_view: None,
            layout,
            pipelines,
            bind_groups: None,
            pending: None,
            prepared: None,
        }
    }
}

pub(crate) fn build(app: &mut bevy_app::App) {
    let edge = SIM_SIZE.unsigned_abs();
    app.register_debug_texture(DebugTexture::render(
        "ground_fog.field",
        "interactive ground fog 2D fluid field: R density (0..1.5), G vx (m/s), B vz (m/s), A swirl (0..1)",
        (edge, edge),
        FORMAT,
        |world| world.get_resource::<GroundFogGpu>().and_then(|g| g.last_field_view.clone()),
    ));
    if let Some(mut shaders) = app.world_mut().get_resource_mut::<Assets<Shader>>() {
        shaders
            .insert(&FLUID_SHADER, Shader::from_wgsl(include_str!("shaders/fluid.wgsl"), "embedded://ol_ground_fog_bevy/shaders/fluid.wgsl"))
            .expect("uuid handles always insert");
    }
    let Some(render_app) = app.get_sub_app_mut(bevy_render::RenderApp) else { return };
    render_app
        .add_systems(RenderStartup, bevy_render::init_gpu_resource::<GroundFogGpu>)
        .add_systems(bevy_render::ExtractSchedule, extract)
        .add_systems(Render, prepare.in_set(RenderSystems::PrepareBindGroups))
        .add_systems(RenderGraph, sim_pass.in_set(GroundFogSimSystems).in_set(RenderGraphSystems::Render).before(camera_driver));
}

#[allow(clippy::needless_pass_by_value)]
fn extract(frame: Extract<Res<FluidFrame>>, gpu: Option<ResMut<GroundFogGpu>>, cache: Res<PipelineCache>) {
    let Some(mut gpu) = gpu else { return };
    gpu.prepared = None;
    if !frame.on || frame.window.is_none() {
        gpu.pending = None;
        if !frame.on {
            gpu.held_window = None;
        }
        return;
    }
    if !gpu.pipelines.ready(&cache) {
        return;
    }
    gpu.pending = Some(frame.clone());
}

#[allow(clippy::needless_pass_by_value)]
fn prepare(
    gpu: Option<ResMut<GroundFogGpu>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
) {
    let Some(mut gpu) = gpu else { return };
    let Some(frame) = gpu.pending.take() else { return };
    let (Some(field_gpu), Some(height_gpu)) = (images.get(frame.field_image), images.get(frame.height_image)) else {
        return;
    };

    // Upload updated coarse height + obstacle map if changed on the CPU.
    if frame.height_generation != gpu.uploaded_height_gen
        && let Some(bytes) = frame.height_upload.as_deref()
    {
        let edge = HEIGHT_SIZE.unsigned_abs();
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &height_gpu.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            bytes,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(edge * 8), rows_per_image: Some(edge) },
            Extent3d { width: edge, height: edge, depth_or_array_layers: 1 },
        );
        gpu.uploaded_height_gen = frame.height_generation;
    }

    // Write fluid uniforms into the persistent GPU buffer (zero per-frame allocations).
    let params = FluidParamsGpu::from_frame(&frame, gpu.held_window);
    queue.write_buffer(&gpu.params_buf, 0, &params.to_bytes());
    gpu.held_window = frame.window;

    // Build reusable bind groups once per `(field_view, height_view)` identity.
    let field_id = field_gpu.texture_view.id();
    let height_id = height_gpu.texture_view.id();
    let needs_bg = gpu.bind_groups.as_ref().is_none_or(|bg| bg.field_id != field_id || bg.height_id != height_id);
    if needs_bg {
        let layout = cache.get_bind_group_layout(&gpu.layout);
        let mk = |label: &'static str, a: &TextureView, b: &TextureView, dst: &TextureView| {
            device.create_bind_group(
                label,
                &layout,
                &BindGroupEntries::sequential((
                    gpu.params_buf.as_entire_binding(),
                    a,
                    b,
                    &height_gpu.texture_view,
                    dst,
                )),
            )
        };
        let fv = &field_gpu.texture_view;
        gpu.bind_groups = Some(CachedBindGroups {
            field_id,
            height_id,
            splat_vel: mk("gf_splat_vel", &gpu.vel[0], fv, &gpu.vel[1]),
            splat_dens: mk("gf_splat_dens", fv, &gpu.vel[1], &gpu.dens_tmp),
            curl: mk("gf_curl", &gpu.vel[1], &gpu.dens_tmp, &gpu.vel[0]),
            advect_vel: mk("gf_advect_vel", &gpu.vel[0], &gpu.dens_tmp, &gpu.vel[1]),
            // div[0]: prev pressure in [0] -> write to [1]; div[1]: prev pressure in [1] -> write to [0]
            div: [
                mk("gf_div_01", &gpu.vel[1], &gpu.pressure[0], &gpu.pressure[1]),
                mk("gf_div_10", &gpu.vel[1], &gpu.pressure[1], &gpu.pressure[0]),
            ],
            jacobi_0_to_1: mk("gf_p_01", &gpu.pressure[0], &gpu.vel[1], &gpu.pressure[1]),
            jacobi_1_to_0: mk("gf_p_10", &gpu.pressure[1], &gpu.vel[1], &gpu.pressure[0]),
            project: [
                mk("gf_project_0", &gpu.vel[1], &gpu.pressure[0], &gpu.vel[0]),
                mk("gf_project_1", &gpu.vel[1], &gpu.pressure[1], &gpu.vel[0]),
            ],
            advect_dens: mk("gf_advect_dens", &gpu.dens_tmp, &gpu.vel[0], fv),
        });
    }

    gpu.last_field_view = Some(field_gpu.texture_view.clone());
    gpu.prepared = Some(PreparedStep { pressure_iters: frame.pressure_iters.clamp(2, 32) });
}

#[allow(clippy::needless_pass_by_value)]
fn sim_pass(gpu: Option<ResMut<GroundFogGpu>>, cache: Res<PipelineCache>, mut ctx: RenderContext) {
    let Some(mut gpu) = gpu else { return };
    let Some(step) = gpu.prepared.take() else { return };
    let Some(bgs) = gpu.bind_groups.as_ref() else { return };
    let (
        Some(p_splat_vel),
        Some(p_splat_dens),
        Some(p_curl),
        Some(p_advect_vel),
        Some(p_div),
        Some(p_pressure),
        Some(p_project),
        Some(p_advect_dens),
    ) = (
        cache.get_compute_pipeline(gpu.pipelines.splat_vel),
        cache.get_compute_pipeline(gpu.pipelines.splat_dens),
        cache.get_compute_pipeline(gpu.pipelines.curl),
        cache.get_compute_pipeline(gpu.pipelines.advect_vel),
        cache.get_compute_pipeline(gpu.pipelines.divergence),
        cache.get_compute_pipeline(gpu.pipelines.pressure),
        cache.get_compute_pipeline(gpu.pipelines.project),
        cache.get_compute_pipeline(gpu.pipelines.advect_density),
    )
    else {
        return;
    };

    let p_prev = gpu.pressure_prev_idx;
    let p_a = p_prev ^ 1;
    let p_b = p_prev;
    let final_p = if step.pressure_iters.is_multiple_of(2) { p_a } else { p_b };

    let groups = SIM_SIZE.unsigned_abs().div_ceil(8);
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor { label: Some("ground_fog_sim"), timestamp_writes: None });
    let span = diagnostics.pass_span(&mut pass, "ground_fog_sim");

    // 1. Splat velocity & clear border: vel[0] -> vel[1]
    pass.set_pipeline(p_splat_vel);
    pass.set_bind_group(0, &bgs.splat_vel, &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    // 2. Splat density & clear border: field -> dens_tmp
    pass.set_pipeline(p_splat_dens);
    pass.set_bind_group(0, &bgs.splat_dens, &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    // 3. Curl (vorticity): vel[1] -> vel[0]
    pass.set_pipeline(p_curl);
    pass.set_bind_group(0, &bgs.curl, &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    // 4. Vorticity confinement + velocity advection: vel[0] -> vel[1]
    pass.set_pipeline(p_advect_vel);
    pass.set_bind_group(0, &bgs.advect_vel, &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    // 5. Divergence + warm-start pressure + cached solid flag: vel[1], pressure[p_prev] -> pressure[p_a]
    pass.set_pipeline(p_div);
    pass.set_bind_group(0, &bgs.div[p_prev], &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    // 6. Jacobi pressure iterations: ping-pong starting from pressure[p_a]
    let (bg_even, bg_odd) = if p_a == 0 {
        (&bgs.jacobi_0_to_1, &bgs.jacobi_1_to_0)
    } else {
        (&bgs.jacobi_1_to_0, &bgs.jacobi_0_to_1)
    };
    pass.set_pipeline(p_pressure);
    for iter in 0..step.pressure_iters {
        pass.set_bind_group(0, if iter % 2 == 0 { bg_even } else { bg_odd }, &[]);
        pass.dispatch_workgroups(groups, groups, 1);
    }

    // 7. Subtract pressure gradient: vel[1], pressure[final_p] -> vel[0]
    pass.set_pipeline(p_project);
    pass.set_bind_group(0, &bgs.project[final_p], &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    // 8. Advect density + refill: dens_tmp, vel[0] -> output_field
    pass.set_pipeline(p_advect_dens);
    pass.set_bind_group(0, &bgs.advect_dens, &[]);
    pass.dispatch_workgroups(groups, groups, 1);

    span.end(&mut pass);

    gpu.pressure_prev_idx = final_p;
}
