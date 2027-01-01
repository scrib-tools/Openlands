//! GPU scratch render targets and BC7/BC5 compute compressor for terrain RVT pages.
//!
//! Ported from `OxideEngine` (`crates/oxide_render/src/virtual_texture/compress.rs`,
//! commit `0f3f098`, MIT OR Apache-2.0) and adapted to Bevy 0.20.1 / wgpu 30.0.2.

use bevy_asset::Handle;
use bevy_render::diagnostic::RecordDiagnostics;
use bevy_render::render_resource::binding_types::{storage_buffer_sized, texture_2d};
use bevy_render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferDescriptor, BufferUsages, CachedComputePipelineId, ComputePassDescriptor,
    ComputePipelineDescriptor, Extent3d, Origin3d, PipelineCache, ShaderStages,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor,
};
use bevy_render::renderer::{RenderContext, RenderDevice};
use bevy_shader::Shader;
use ol_terrain::rvt::{PART_BYTES, ROW_BYTES, SCRATCH_PAGES, SCRATCH_SIDE, SLOT, scratch_origin, slot_origin};

/// Formats of the 3 scratch render targets:
/// - 0 (`Rgba8UnormSrgb`): `rgb = albedo` (sRGB), `a = height` (linear, for puddles & cliff blend)
/// - 1 (`Rg8Unorm`): `rg = Y-up shading normal XZ * 0.5 + 0.5`
/// - 2 (`Rg8Unorm`): `r = roughness`, `g = ao`
pub const DRAWN_FORMATS: [TextureFormat; 3] = [
    TextureFormat::Rgba8UnormSrgb,
    TextureFormat::Rg8Unorm,
    TextureFormat::Rg8Unorm,
];

const COMPRESSED_FORMATS: [TextureFormat; 3] = [
    TextureFormat::Bc7RgbaUnormSrgb,
    TextureFormat::Bc5RgUnorm,
    TextureFormat::Bc5RgUnorm,
];

/// GPU formats of the 3 physical RVT atlas array textures.
#[must_use]
pub const fn atlas_formats(compressed: bool) -> [TextureFormat; 3] {
    if compressed {
        COMPRESSED_FORMATS
    } else {
        DRAWN_FORMATS
    }
}

fn compress_layout() -> BindGroupLayoutDescriptor {
    let page = || texture_2d(TextureSampleType::Float { filterable: false });
    BindGroupLayoutDescriptor::new(
        "terrain_rvt_compress",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (page(), page(), page(), storage_buffer_sized(false, None)),
        ),
    )
}

pub(super) struct PageDrawing {
    textures: [Texture; 3],
    pub(super) targets: [TextureView; 3],
    blocks: Buffer,
    group: BindGroup,
    pipeline: CachedComputePipelineId,
}

impl PageDrawing {
    pub(super) fn new(device: &RenderDevice, cache: &PipelineCache, shader: Handle<Shader>) -> Self {
        let textures = DRAWN_FORMATS.map(|format| {
            let srgb_view = [TextureFormat::Rgba8Unorm];
            let view_formats: &[TextureFormat] = if format == TextureFormat::Rgba8UnormSrgb {
                &srgb_view
            } else {
                &[]
            };
            device.create_texture(&TextureDescriptor {
                label: Some("terrain_rvt_scratch"),
                size: Extent3d {
                    width: SCRATCH_SIDE,
                    height: SCRATCH_SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_SRC,
                view_formats,
            })
        });
        let read = textures.each_ref().map(|texture| {
            texture.create_view(&TextureViewDescriptor {
                format: Some(texture.format().remove_srgb_suffix()),
                ..TextureViewDescriptor::default()
            })
        });
        let blocks = device.create_buffer(&BufferDescriptor {
            label: Some("terrain_rvt_blocks"),
            size: PART_BYTES * 3,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let layout = compress_layout();
        let group = device.create_bind_group(
            "terrain_rvt_compress",
            &cache.get_bind_group_layout(&layout),
            &BindGroupEntries::sequential((&read[0], &read[1], &read[2], blocks.as_entire_binding())),
        );
        let pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("terrain_rvt_compress".into()),
            layout: vec![layout],
            shader,
            entry_point: Some("compress".into()),
            ..ComputePipelineDescriptor::default()
        });
        let targets = textures
            .each_ref()
            .map(|texture| texture.create_view(&TextureViewDescriptor::default()));
        Self {
            textures,
            targets,
            blocks,
            group,
            pipeline,
        }
    }

    pub(super) fn ready(&self, cache: &PipelineCache, compressed: bool) -> bool {
        !compressed || cache.get_compute_pipeline(self.pipeline).is_some()
    }

    /// Compresses the drawn scratch pages (when `compressed`) and copies each cell `i` into its
    /// physical atlas slot `slots[i]`.
    pub(super) fn store(
        &self,
        ctx: &mut RenderContext,
        cache: &PipelineCache,
        compressed: bool,
        atlas: [&Texture; 3],
        slots: &[u32],
    ) {
        if slots.is_empty() {
            return;
        }
        let expected = atlas_formats(compressed);
        if atlas.iter().enumerate().any(|(part, tex)| {
            tex.format() != expected[part] || (!compressed && tex.format() != self.textures[part].format())
        }) {
            return;
        }
        let diagnostics = ctx.diagnostic_recorder();
        let diagnostics = diagnostics.as_deref();
        let span = diagnostics.time_span(ctx.command_encoder(), "terrain/rvt_compress");
        if compressed {
            let Some(pipeline) = cache.get_compute_pipeline(self.pipeline) else {
                span.end(ctx.command_encoder());
                return;
            };
            let count = u32::try_from(slots.len()).unwrap_or(u32::MAX);
            let rows = count.div_ceil(SCRATCH_PAGES) * SLOT / 4;
            let columns = count.min(SCRATCH_PAGES) * SLOT / 4;
            let mut pass = ctx.command_encoder().begin_compute_pass(&ComputePassDescriptor {
                label: Some("terrain/rvt_compress"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(columns.div_ceil(8), rows.div_ceil(8), 1);
        }
        let size = Extent3d {
            width: SLOT,
            height: SLOT,
            depth_or_array_layers: 1,
        };
        for (part, texture) in atlas.into_iter().enumerate() {
            for (cell, &slot) in slots.iter().enumerate() {
                let from = scratch_origin(u32::try_from(cell).unwrap_or(0));
                let [ox, oy, oz] = slot_origin(slot);
                let to = TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: Origin3d { x: ox, y: oy, z: oz },
                    aspect: TextureAspect::All,
                };
                if compressed {
                    let offset = part as u64 * PART_BYTES
                        + u64::from(from.y / 4 * ROW_BYTES + from.x / 4 * 16);
                    let layout = TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(ROW_BYTES),
                        rows_per_image: None,
                    };
                    ctx.command_encoder().copy_buffer_to_texture(
                        TexelCopyBufferInfo {
                            buffer: &self.blocks,
                            layout,
                        },
                        to,
                        size,
                    );
                } else {
                    let from_info = TexelCopyTextureInfo {
                        texture: &self.textures[part],
                        mip_level: 0,
                        origin: Origin3d {
                            x: from.x,
                            y: from.y,
                            z: 0,
                        },
                        aspect: TextureAspect::All,
                    };
                    ctx.command_encoder().copy_texture_to_texture(from_info, to, size);
                }
            }
        }
        span.end(ctx.command_encoder());
    }
}
