//! Terrain Runtime Virtual Texture (RVT) Bevy + GPU render-world integration.
//!
//! Ported from `OxideEngine` (`crates/oxide_render/src/ground_pages.rs`,
//! `virtual_texture/{cache,compress,requests}.rs`, commit `0f3f098`, MIT OR Apache-2.0) and
//! adapted to Openlands:
//! - Y-up XZ coordinates + `big_space` floating-origin invariance (`origin_render_xz` per level).
//! - No `var<immediate>` dependency (16-byte uniform buffer for feedback pixel offset).
//! - Live toggle `terrain.rvt.enabled` (default `false`): zero RVT passes and `< 1 KiB` dummy
//!   assets while off; zero pipeline recompiles when toggled live.
//! - Steep cliffs (`cliff_w > 0.01`), `SURFACE_WEATHER` (with height packed in BC7 alpha),
//!   `GROUND_WINDOW` / `SAND_LOOK`, `CANOPY`, and vertex displacement all stay live.

mod compress;
mod requests;

#[cfg(test)]
mod tests;

use bevy_app::App;
use bevy_asset::{AssetId, Assets, Handle, RenderAssetUsages, embedded_asset, load_embedded_asset};
use bevy_camera::MainPassResolutionOverride;
use bevy_core_pipeline::prepass::ViewPrepassTextures;
use bevy_core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy_ecs::prelude::*;
use bevy_image::{
    CompressedImageFormatSupport, CompressedImageFormats, Image, ImageAddressMode, ImageFilterMode,
    ImageSampler, ImageSamplerDescriptor,
};
use bevy_math::DVec2;
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::render_asset::RenderAssets;
use bevy_render::render_resource::binding_types::{
    sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d_array,
    texture_depth_2d, uniform_buffer,
};
use bevy_render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferDescriptor, BufferUsages, CachedComputePipelineId, CachedRenderPipelineId,
    ColorTargetState, ColorWrites, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
    FragmentState, LoadOp, Operations, PipelineCache, PrimitiveState, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipelineDescriptor, SamplerBindingType, ShaderStages, StoreOp,
    TextureDimension, TextureSampleType, TextureUsages, TextureViewDescriptor, TextureViewDimension,
    VertexState, WgpuFeatures,
};
use bevy_render::renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue, ViewQuery};
use bevy_render::storage::{GpuShaderBuffer, ShaderBuffer};
use bevy_render::sync_world::MainEntity;
use bevy_render::texture::GpuImage;
use bevy_render::view::{ExtractedView, ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy_render::{ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems};
use bevy_shader::{Shader, ShaderDefVal};
use ol_terrain::rvt::{
    ATLAS_BUDGET_MIB, ATLAS_SIDE, AtlasSize, FINEST_TEXEL_M, HEADER_BYTES, HEADER_WORDS,
    MAX_SCRATCH_PAGES, PlannedPage, RvtCache, TABLE_WORDS, TableChanges, pack_header,
};

use crate::{TerrainMaterial, TerrainSettings, TerrainState};

use compress::{DRAWN_FORMATS, PageDrawing, atlas_formats};
use requests::Requests;

// tunables: const (feedback pass pixel stride; matches feedback.wesl STEP)
const FEEDBACK_STEP: u32 = 8;
// tunables: const (frames without depth feedback before falling back to camera-centered pyramid)
const FEEDBACK_QUIET_FRAMES: u32 = 16;

/// Main-world handles for the RVT atlas textures and page-table buffer bound on [`TerrainMaterial`].
#[derive(Resource, Clone)]
pub(crate) struct RvtAssets {
    pub(crate) allocated: bool,
    pub(crate) compressed: bool,
    pub(crate) atlas: AtlasSize,
    pub(crate) params: Handle<ShaderBuffer>,
    pub(crate) albedo_height: Handle<Image>,
    pub(crate) normal: Handle<Image>,
    pub(crate) surface: Handle<Image>,
}

impl RvtAssets {
    pub(crate) fn new_dummy(
        images: &mut Assets<Image>,
        buffers: &mut Assets<ShaderBuffer>,
    ) -> Self {
        let mut dummy_img = |format| {
            let mut img = Image::new_fill(
                Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                &[0, 0, 0, 255][..format_pixel_bytes(format)],
                format,
                RenderAssetUsages::RENDER_WORLD,
            );
            img.texture_view_descriptor = Some(TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2Array),
                ..TextureViewDescriptor::default()
            });
            img.sampler = rvt_sampler();
            images.add(img)
        };
        // `RvtGpuParams` has 16-byte struct alignment (`vec4<f32>`), so WGSL's `min_binding_size`
        // is `roundUp(16, HEADER_BYTES + 4) = 240` bytes (`HEADER_WORDS + 4` = 60 `u32`s), not 228.
        let mut header = vec![0u32; HEADER_WORDS + 4];
        header[0] = 0; // enabled = false
        let mut buf = ShaderBuffer::new(header, RenderAssetUsages::RENDER_WORLD);
        buf.buffer_usage |= BufferUsages::COPY_DST;
        Self {
            allocated: false,
            compressed: false,
            atlas: AtlasSize {
                layers: 1,
                compressed: false,
            },
            params: buffers.add(buf),
            albedo_height: dummy_img(DRAWN_FORMATS[0]),
            normal: dummy_img(DRAWN_FORMATS[1]),
            surface: dummy_img(DRAWN_FORMATS[2]),
        }
    }

    pub(crate) fn ensure_allocated(
        &mut self,
        compressed: bool,
        images: &mut Assets<Image>,
        buffers: &mut Assets<ShaderBuffer>,
    ) -> bool {
        if self.allocated && self.compressed == compressed {
            return false;
        }
        let atlas = AtlasSize::for_budget(ATLAS_BUDGET_MIB, compressed);
        let formats = atlas_formats(compressed);
        let extent = Extent3d {
            width: ATLAS_SIDE,
            height: ATLAS_SIDE,
            depth_or_array_layers: atlas.layers.max(1),
        };
        let mut make_atlas = |format| {
            let mut img = Image::new_uninit(extent, TextureDimension::D2, format, RenderAssetUsages::RENDER_WORLD);
            img.texture_descriptor.label = Some("terrain_rvt_atlas");
            img.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
            img.texture_view_descriptor = Some(TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2Array),
                ..TextureViewDescriptor::default()
            });
            img.sampler = rvt_sampler();
            images.add(img)
        };
        let words = vec![0u32; HEADER_WORDS + TABLE_WORDS as usize];
        let mut buf = ShaderBuffer::new(words, RenderAssetUsages::RENDER_WORLD);
        buf.buffer_usage |= BufferUsages::COPY_DST;

        self.allocated = true;
        self.compressed = compressed;
        self.atlas = atlas;
        self.params = buffers.add(buf);
        self.albedo_height = make_atlas(formats[0]);
        self.normal = make_atlas(formats[1]);
        self.surface = make_atlas(formats[2]);
        true
    }
}

fn format_pixel_bytes(format: bevy_render::render_resource::TextureFormat) -> usize {
    match format {
        bevy_render::render_resource::TextureFormat::Rg8Unorm => 2,
        _ => 4,
    }
}

fn rvt_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        // tunables: const (RVT atlas anisotropy matching rvt.wesl RVT_ANISOTROPY)
        anisotropy_clamp: 4,
        ..ImageSamplerDescriptor::default()
    })
}

/// Main-world per-frame snapshot extracted to the render world.
#[derive(Resource, Clone, Default)]
#[allow(clippy::struct_excessive_bools, reason = "independent snapshot flags")]
pub(crate) struct RvtMain {
    pub(crate) enabled: bool,
    pub(crate) pages_per_frame: u32,
    pub(crate) allocated: bool,
    pub(crate) compressed: bool,
    pub(crate) atlas: Option<AtlasSize>,
    pub(crate) camera: Option<Entity>,
    pub(crate) eye_abs_xz: DVec2,
    pub(crate) world_origin_abs_xz: DVec2,
    pub(crate) terrain_rev: u64,
    pub(crate) invalidations: Vec<(DVec2, DVec2)>,
    pub(crate) invalidate_all: bool,
    pub(crate) assets: Option<RvtAssetIds>,
}

#[derive(Clone, Copy)]
pub(crate) struct RvtAssetIds {
    pub(crate) rvt_params: AssetId<ShaderBuffer>,
    pub(crate) rvt_albedo_height: AssetId<Image>,
    pub(crate) rvt_normal: AssetId<Image>,
    pub(crate) rvt_surface: AssetId<Image>,
    pub(crate) terrain_params: AssetId<ShaderBuffer>,
    pub(crate) heights: AssetId<Image>,
    pub(crate) normals: AssetId<Image>,
    pub(crate) layer_ids: AssetId<Image>,
    pub(crate) layer_weights: AssetId<Image>,
    pub(crate) macro_albedo: AssetId<Image>,
    pub(crate) albedo_height: AssetId<Image>,
    pub(crate) normal: AssetId<Image>,
    pub(crate) ao_roughness: AssetId<Image>,
}

#[derive(Resource, Clone)]
struct RvtShaders {
    compress: Handle<Shader>,
    feedback: Handle<Shader>,
    page_render: Handle<Shader>,
}

/// Lazily allocates the physical RVT atlas images and page-table buffer the first time
/// `terrain.rvt.enabled` becomes `true`, attaching them to the active [`TerrainMaterial`].
#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
pub(crate) fn attach_rvt_assets(
    settings: Res<TerrainSettings>,
    state: Option<ResMut<TerrainState>>,
    mut rvt: Option<ResMut<RvtAssets>>,
    compressed_support: Option<Res<CompressedImageFormatSupport>>,
    mut images: ResMut<Assets<Image>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut materials: ResMut<Assets<TerrainMaterial>>,
) {
    if !settings.rvt.enabled {
        return;
    }
    let Some(mut state) = state else {
        return;
    };
    let Some(rvt) = rvt.as_deref_mut() else {
        return;
    };
    let bc = compressed_support.is_some_and(|c| c.0.contains(CompressedImageFormats::BC));
    let changed = rvt.ensure_allocated(bc, &mut images, &mut buffers);
    if changed || state.ground.rvt_params != rvt.params {
        state.ground.rvt_params = rvt.params.clone();
        state.ground.rvt_albedo_height = rvt.albedo_height.clone();
        state.ground.rvt_normal = rvt.normal.clone();
        state.ground.rvt_surface = rvt.surface.clone();
        if let Some(mut mat) = materials.get_mut(&state.material) {
            mat.rvt_params = rvt.params.clone();
            mat.rvt_albedo_height = rvt.albedo_height.clone();
            mat.rvt_normal = rvt.normal.clone();
            mat.rvt_surface = rvt.surface.clone();
        }
    }
}

pub(crate) fn build(app: &mut App) {
    embedded_asset!(app, "compress.wesl");
    embedded_asset!(app, "feedback.wesl");
    embedded_asset!(app, "page_render.wesl");
    let shaders = RvtShaders {
        compress: load_embedded_asset!(app, "compress.wesl"),
        feedback: load_embedded_asset!(app, "feedback.wesl"),
        page_render: load_embedded_asset!(app, "page_render.wesl"),
    };
    app.init_resource::<RvtMain>();

    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .insert_resource(shaders)
        .init_resource::<RvtRender>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Render,
            prepare
                .in_set(RenderSystems::PrepareResources)
                .after(crate::render::write_clipmaps)
                .after(crate::gpu_fill::prepare),
        )
        .add_systems(
            RenderGraph,
            run_pages_and_compress
                .in_set(RenderGraphSystems::Begin)
                .after(crate::gpu_fill::run),
        )
        .add_systems(
            Core3d,
            run_feedback
                .after(Core3dSystems::Prepass)
                .before(Core3dSystems::MainPass),
        );
}

#[derive(Resource)]
struct RvtRender {
    main: RvtMain,
    cache: RvtCache,
    terrain_rev: u64,
    atlas: Option<AtlasSize>,
    was_enabled: bool,
    frame: u32,
    frames_since_feedback: u32,
    drawing: Option<PageDrawing>,
    requests: Option<Requests>,
    page_pipeline: Option<CachedRenderPipelineId>,
    feedback_pipeline: Option<CachedComputePipelineId>,
    pages_buffer: Option<Buffer>,
    feedback_uniform: Option<Buffer>,
    frame_plan: Option<FramePlan>,
}

impl Default for RvtRender {
    fn default() -> Self {
        Self {
            main: RvtMain::default(),
            cache: RvtCache::new(1, FINEST_TEXEL_M),
            // tunables: const (initial revision counter)
            terrain_rev: 0,
            atlas: None,
            was_enabled: false,
            frame: 0,
            frames_since_feedback: FEEDBACK_QUIET_FRAMES,
            drawing: None,
            requests: None,
            page_pipeline: None,
            feedback_pipeline: None,
            pages_buffer: None,
            feedback_uniform: None,
            frame_plan: None,
        }
    }
}

struct FramePlan {
    terrain_group: BindGroup,
    pages_group: BindGroup,
    slots: Vec<u32>,
    compressed: bool,
    rvt_albedo_height: AssetId<Image>,
    rvt_normal: AssetId<Image>,
    rvt_surface: AssetId<Image>,
}

fn extract(mut main_world: ResMut<MainWorld>, mut render: ResMut<RvtRender>) {
    if let Some(mut main) = main_world.get_resource_mut::<RvtMain>() {
        let invalidations = std::mem::take(&mut main.invalidations);
        let invalidate_all = std::mem::take(&mut main.invalidate_all);
        let mut snap = main.clone();
        snap.invalidations = invalidations;
        snap.invalidate_all = invalidate_all;
        render.main = snap;
    } else {
        render.main = RvtMain::default();
    }
}

fn terrain_group_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "terrain_rvt_page_terrain",
        &[
            storage_buffer_read_only_sized(false, None).build(100, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: false }).build(101, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Uint).build(102, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: true }).build(103, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: true }).build(104, ShaderStages::FRAGMENT),
            sampler(SamplerBindingType::Filtering).build(105, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: true }).build(106, ShaderStages::FRAGMENT),
            sampler(SamplerBindingType::Filtering).build(107, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: true }).build(108, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: true }).build(109, ShaderStages::FRAGMENT),
            sampler(SamplerBindingType::Filtering).build(110, ShaderStages::FRAGMENT),
            texture_2d_array(TextureSampleType::Float { filterable: true }).build(113, ShaderStages::FRAGMENT),
        ],
    )
}

fn pages_group_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "terrain_rvt_page_draws",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            storage_buffer_read_only_sized(false, None),
        ),
    )
}

fn feedback_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "terrain_rvt_feedback",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<ViewUniform>(true),
                texture_depth_2d(),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                texture_2d_array(TextureSampleType::Float { filterable: false }),
                uniform_buffer::<[u32; 4]>(false),
                storage_buffer_sized(false, None),
            ),
        ),
    )
}

fn encode_page_draws(pages: &[PlannedPage]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pages.len() * 32);
    for p in pages {
        #[allow(clippy::cast_precision_loss)]
        let words: [u32; 8] = [
            (p.scratch_corner.x as f32).to_bits(),
            (p.scratch_corner.y as f32).to_bits(),
            p.texel_m.to_bits(),
            (p.page.level as f32).to_bits(),
            p.origin_render_xz.x.to_bits(),
            p.origin_render_xz.y.to_bits(),
            0,
            0,
        ];
        for w in words {
            bytes.extend_from_slice(&w.to_ne_bytes());
        }
    }
    bytes
}

fn u32_slice_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_ne_bytes());
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    reason = "Bevy render-world prepare system"
)]
fn prepare(
    mut rvt: ResMut<RvtRender>,
    shaders: Res<RvtShaders>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    buffers: Res<RenderAssets<GpuShaderBuffer>>,
) {
    rvt.frame_plan = None;
    let main = rvt.main.clone();
    let Some(ids) = main.assets else {
        return;
    };
    let Some(rvt_params_gpu) = buffers.get(ids.rvt_params) else {
        return;
    };

    if !main.enabled || !main.allocated {
        if rvt.was_enabled {
            let header = pack_header(false, &rvt.cache, main.world_origin_abs_xz);
            queue.write_buffer(&rvt_params_gpu.buffer, 0, &u32_slice_to_bytes(&header));
            rvt.was_enabled = false;
        }
        return;
    }
    let Some(atlas) = main.atlas else {
        return;
    };
    let bc_hw = device.features().contains(WgpuFeatures::TEXTURE_COMPRESSION_BC);
    let compressed = main.compressed && bc_hw;

    if rvt.atlas != Some(atlas) || rvt.terrain_rev != main.terrain_rev {
        rvt.cache.clear(atlas.slots());
        rvt.atlas = Some(atlas);
        rvt.terrain_rev = main.terrain_rev;
    }

    // Lazily initialize GPU resources once enabled.
    let drawing = rvt
        .drawing
        .get_or_insert_with(|| PageDrawing::new(&device, &pipeline_cache, shaders.compress.clone()));
    let drawing_ready = drawing.ready(&pipeline_cache, compressed);

    let page_pipeline_id = *rvt.page_pipeline.get_or_insert_with(|| {
        let targets = DRAWN_FORMATS.map(|format| {
            Some(ColorTargetState {
                format,
                blend: None,
                write_mask: ColorWrites::ALL,
            })
        });
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("terrain_rvt_page_render".into()),
            layout: vec![terrain_group_layout(), pages_group_layout()],
            vertex: VertexState {
                shader: shaders.page_render.clone(),
                shader_defs: vec![ShaderDefVal::Bool("RVT_PAGE_RENDER".into(), true)],
                entry_point: Some("vertex".into()),
                buffers: Vec::new(),
                constants: Vec::new(),
            },
            primitive: PrimitiveState::default(),
            fragment: Some(FragmentState {
                shader: shaders.page_render.clone(),
                shader_defs: vec![ShaderDefVal::Bool("RVT_PAGE_RENDER".into(), true)],
                entry_point: Some("fragment".into()),
                targets: targets.to_vec(),
                constants: Vec::new(),
            }),
            ..RenderPipelineDescriptor::default()
        })
    });

    if !drawing_ready || pipeline_cache.get_render_pipeline(page_pipeline_id).is_none() {
        return;
    }

    // Verify all terrain & atlas textures exist on GPU before baking any pages.
    let (
        Some(terrain_params),
        Some(heights),
        Some(normals),
        Some(layer_ids),
        Some(layer_weights),
        Some(macro_albedo),
        Some(albedo_height),
        Some(normal),
        Some(ao_roughness),
    ) = (
        buffers.get(ids.terrain_params),
        images.get(ids.heights),
        images.get(ids.normals),
        images.get(ids.layer_ids),
        images.get(ids.layer_weights),
        images.get(ids.macro_albedo),
        images.get(ids.albedo_height),
        images.get(ids.normal),
        images.get(ids.ao_roughness),
    )
    else {
        return;
    };
    if images.get(ids.rvt_albedo_height).is_none()
        || images.get(ids.rvt_normal).is_none()
        || images.get(ids.rvt_surface).is_none()
    {
        return;
    }

    // Drain GPU feedback words and update the LRU cache.
    let asked = rvt
        .requests
        .as_ref()
        .map_or_else(Vec::new, Requests::drain);
    if asked.is_empty() {
        rvt.frames_since_feedback = rvt.frames_since_feedback.saturating_add(1);
    } else {
        rvt.frames_since_feedback = 0;
    }
    rvt.cache.follow(main.eye_abs_xz);
    rvt.cache.begin_frame();
    if main.invalidate_all {
        rvt.cache.invalidate_all();
    } else {
        for (lo, hi) in main.invalidations {
            rvt.cache.invalidate_rect(lo, hi);
        }
    }
    let quiet_feedback = rvt.frames_since_feedback >= FEEDBACK_QUIET_FRAMES;
    rvt.cache
        .ask_fallback_ring(main.eye_abs_xz, quiet_feedback);
    for word in asked {
        rvt.cache.ask_request_word(word);
    }

    let budget = (main.pages_per_frame as usize).clamp(1, MAX_SCRATCH_PAGES);
    let planned = rvt.cache.plan(budget, main.world_origin_abs_xz);

    // Upload GPU header + dirty page-table words.
    let header = pack_header(true, &rvt.cache, main.world_origin_abs_xz);
    queue.write_buffer(&rvt_params_gpu.buffer, 0, &u32_slice_to_bytes(&header));
    match rvt.cache.take_changes() {
        TableChanges::Whole => {
            queue.write_buffer(
                &rvt_params_gpu.buffer,
                HEADER_BYTES as u64,
                &u32_slice_to_bytes(rvt.cache.table()),
            );
        }
        TableChanges::Ranges(ranges) => {
            let table = rvt.cache.table();
            for range in ranges {
                let offset = HEADER_BYTES as u64 + range.start as u64 * 4;
                queue.write_buffer(&rvt_params_gpu.buffer, offset, &u32_slice_to_bytes(&table[range]));
            }
        }
    }
    rvt.was_enabled = true;

    if planned.is_empty() {
        return;
    }

    let pages_buffer = rvt
        .pages_buffer
        .get_or_insert_with(|| {
            device.create_buffer(&BufferDescriptor {
                label: Some("terrain_rvt_page_draws"),
                size: (MAX_SCRATCH_PAGES * 32) as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .clone();
    queue.write_buffer(&pages_buffer, 0, &encode_page_draws(&planned));

    let terrain_group = device.create_bind_group(
        "terrain_rvt_page_terrain",
        &pipeline_cache.get_bind_group_layout(&terrain_group_layout()),
        &[
            bevy_render::render_resource::BindGroupEntry {
                binding: 100,
                resource: terrain_params.buffer.as_entire_binding(),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 101,
                resource: bevy_render::render_resource::BindingResource::TextureView(&heights.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 102,
                resource: bevy_render::render_resource::BindingResource::TextureView(&layer_ids.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 103,
                resource: bevy_render::render_resource::BindingResource::TextureView(&layer_weights.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 104,
                resource: bevy_render::render_resource::BindingResource::TextureView(&macro_albedo.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 105,
                resource: bevy_render::render_resource::BindingResource::Sampler(&macro_albedo.sampler),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 106,
                resource: bevy_render::render_resource::BindingResource::TextureView(&albedo_height.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 107,
                resource: bevy_render::render_resource::BindingResource::Sampler(&albedo_height.sampler),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 108,
                resource: bevy_render::render_resource::BindingResource::TextureView(&normal.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 109,
                resource: bevy_render::render_resource::BindingResource::TextureView(&normals.texture_view),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 110,
                resource: bevy_render::render_resource::BindingResource::Sampler(&normals.sampler),
            },
            bevy_render::render_resource::BindGroupEntry {
                binding: 113,
                resource: bevy_render::render_resource::BindingResource::TextureView(&ao_roughness.texture_view),
            },
        ],
    );
    let pages_group = device.create_bind_group(
        "terrain_rvt_page_draws",
        &pipeline_cache.get_bind_group_layout(&pages_group_layout()),
        &BindGroupEntries::single(pages_buffer.as_entire_binding()),
    );

    rvt.frame_plan = Some(FramePlan {
        terrain_group,
        pages_group,
        slots: planned.iter().map(|p| p.slot).collect(),
        compressed,
        rvt_albedo_height: ids.rvt_albedo_height,
        rvt_normal: ids.rvt_normal,
        rvt_surface: ids.rvt_surface,
    });
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn run_pages_and_compress(
    rvt: Res<RvtRender>,
    pipeline_cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (Some(plan), Some(drawing), Some(page_id)) = (&rvt.frame_plan, &rvt.drawing, rvt.page_pipeline) else {
        return;
    };
    let Some(pipeline) = pipeline_cache.get_render_pipeline(page_id) else {
        return;
    };
    let (Some(a0), Some(a1), Some(a2)) = (
        images.get(plan.rvt_albedo_height),
        images.get(plan.rvt_normal),
        images.get(plan.rvt_surface),
    ) else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(ctx.command_encoder(), "terrain/rvt_pages");
    {
        let attachments = drawing.targets.each_ref().map(|view| {
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })
        });
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("terrain/rvt_pages"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, &plan.terrain_group, &[]);
        pass.set_bind_group(1, &plan.pages_group, &[]);
        let instances = u32::try_from(plan.slots.len()).unwrap_or(0);
        pass.draw(0..6, 0..instances);
    }
    span.end(ctx.command_encoder());

    drawing.store(
        &mut ctx,
        &pipeline_cache,
        plan.compressed,
        [&a0.texture, &a1.texture, &a2.texture],
        &plan.slots,
    );
}

#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn run_feedback(
    view: ViewQuery<(
        &MainEntity,
        &ExtractedView,
        Option<&MainPassResolutionOverride>,
        &ViewPrepassTextures,
        &ViewUniformOffset,
    )>,
    view_uniforms: Res<ViewUniforms>,
    mut rvt: ResMut<RvtRender>,
    shaders: Res<RvtShaders>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    images: Res<RenderAssets<GpuImage>>,
    buffers: Res<RenderAssets<GpuShaderBuffer>>,
    mut ctx: RenderContext,
) {
    let (entity, extracted_view, res_override, prepass, offset) = view.into_inner();
    if !rvt.main.enabled || !rvt.main.allocated || rvt.main.camera != Some(entity.id()) {
        return;
    }
    let Some(ids) = rvt.main.assets else {
        return;
    };
    let (
        Some(depth_view),
        Some(depth_tex),
        Some(view_binding),
        Some(rvt_params),
        Some(terrain_params),
        Some(heights),
    ) = (
        prepass.depth_only_view(),
        prepass.depth.as_ref(),
        view_uniforms.uniforms.binding(),
        buffers.get(ids.rvt_params),
        buffers.get(ids.terrain_params),
        images.get(ids.heights),
    )
    else {
        return;
    };

    let layout = feedback_layout();
    let id = *rvt.feedback_pipeline.get_or_insert_with(|| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("terrain_rvt_feedback".into()),
            layout: vec![layout.clone()],
            shader: shaders.feedback.clone(),
            entry_point: Some("rvt_feedback".into()),
            ..ComputePipelineDescriptor::default()
        })
    });
    let Some(pipeline) = pipeline_cache.get_compute_pipeline(id) else {
        return;
    };

    let rvt = &mut *rvt;
    rvt.frame = rvt.frame.wrapping_add(1);
    let k = rvt.frame.wrapping_mul(37) % (FEEDBACK_STEP * FEEDBACK_STEP);
    let uniform_data = [k % FEEDBACK_STEP, k / FEEDBACK_STEP, 0, 0];
    let uniform = rvt.feedback_uniform.get_or_insert_with(|| {
        device.create_buffer(&BufferDescriptor {
            label: Some("terrain_rvt_feedback_uniform"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    queue.write_buffer(uniform, 0, &u32_slice_to_bytes(&uniform_data));

    let requests = rvt.requests.get_or_insert_with(|| Requests::new(&device));
    let group = device.create_bind_group(
        "terrain_rvt_feedback",
        &pipeline_cache.get_bind_group_layout(&layout),
        &BindGroupEntries::sequential((
            view_binding,
            depth_view,
            rvt_params.buffer.as_entire_binding(),
            terrain_params.buffer.as_entire_binding(),
            &heights.texture_view,
            uniform.as_entire_binding(),
            requests.buffer.as_entire_binding(),
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(ctx.command_encoder(), "terrain/rvt_feedback");
    requests.clear(&mut ctx);
    {
        let (raw_w, raw_h) = res_override
            .map(|r| (r.0.x, r.0.y))
            .filter(|&(w, h)| w > 0 && h > 0)
            .or_else(|| {
                (extracted_view.viewport.z > 0 && extracted_view.viewport.w > 0)
                    .then_some((extracted_view.viewport.z, extracted_view.viewport.w))
            })
            .unwrap_or_else(|| (depth_tex.texture.texture.width(), depth_tex.texture.texture.height()));
        let width = raw_w.min(depth_tex.texture.texture.width());
        let height = raw_h.min(depth_tex.texture.texture.height());
        let gx = width.div_ceil(FEEDBACK_STEP).div_ceil(8);
        let gy = height.div_ceil(FEEDBACK_STEP).div_ceil(8);
        let mut pass = ctx.command_encoder().begin_compute_pass(&ComputePassDescriptor {
            label: Some("terrain/rvt_feedback"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[offset.offset]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    requests.copy(&mut ctx);
    span.end(ctx.command_encoder());
}
