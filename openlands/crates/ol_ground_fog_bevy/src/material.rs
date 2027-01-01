//! Single deformed volumetric parallax mesh & PBR-lit material for interactive ground fog (`docs/specs/ground-fog.md`).

use bevy_asset::{Asset, Assets, Handle, RenderAssetUsages};
use bevy_image::{Image, ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy_material::AlphaMode;
use bevy_math::Vec4;
use bevy_mesh::{Indices, Mesh, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy_pbr::{Material, MaterialPipeline, MaterialPipelineKey};
use bevy_reflect::TypePath;
use bevy_render::render_resource::{
    AsBindGroup, Extent3d, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError, TextureDimension, TextureFormat,
    TextureUsages,
};
use bevy_shader::ShaderRef;
use ol_ground_fog::{HEIGHT_SIZE, MESH_SUBDIVS, SIM_SIZE};
use ol_render_order_bevy::{DrawBand, MEDIUM_TEXELS, NO_MEDIUM};

pub const GROUND_FOG_SHADER: &str = "embedded://ol_ground_fog_bevy/shaders/ground_fog.wesl";

/// Overlay sort band: after opaque/water/sky and before kickup (-3) and precipitation (-2..0).
pub const GROUND_FOG_BAND: DrawBand = DrawBand::Overlay { order: -4 };

/// Uniform layout mirrored in `shaders/ground_fog.wesl` (`GroundFogParams`).
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct GroundFogParams {
    /// `xy` = render-space window min corner XZ (m), `z` = `range_m`, `w` = `1 / range_m`.
    pub window: Vec4,
    /// `xy` = sim toroidal wrap UV (0..1), `zw` = height toroidal wrap UV (0..1).
    pub torus_uv: Vec4,
    /// `x` = active layers (1..6), `y` = `height_m`, `z` = density, `w` = `soft_depth_m`.
    pub shape: Vec4,
    /// `x` = elapsed time (s), `y` = `wind_x`, `z` = `wind_z`, `w` = `light_scatter`.
    pub look: Vec4,
    /// `rgb` = linear mist albedo, `a` = reserved.
    pub tint: Vec4,
    /// `xy` = world-space window corner XZ (mod 256 m, for world-anchored noise), `z` = relief (0..1), `w` = patchiness (0..1).
    pub world_phase: Vec4,
    /// `x` = `relief_scale` (0.25..3.0), `y` = `patch_scale` (0.25..3.0), `zw` = reserved.
    pub scale: Vec4,
}

/// The ground-fog shell material (`Transparent3d`, depth-tested, no depth write, no shadow cast).
#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct GroundFogMaterial {
    #[uniform(0)]
    pub params: GroundFogParams,
    /// `128²` `Rgba16Float` toroidal output written by `fluid.wgsl` (`R` density, `GB` velocity, `A` swirl),
    /// with its linear repeating sampler shared by `height`.
    #[texture(1)]
    #[sampler(2)]
    pub field: Handle<Image>,
    /// `128²` `Rgba16Float` toroidal ground height (`R`) & solid obstacle mask (`G`) covering `2 × range_m`.
    #[texture(3)]
    pub height: Handle<Image>,
    /// `TranslucentFog::params` (render-order.md rule 1).
    #[uniform(4)]
    pub atmo_params: Vec4,
    /// `TranslucentFog::volume`.
    #[texture(5, dimension = "3d")]
    #[sampler(6)]
    pub atmo_volume: Handle<Image>,
    /// `TranslucentMedium::texels`.
    #[texture(7, sample_type = "float", filterable = false)]
    pub atmo_medium: Handle<Image>,
}

impl Material for GroundFogMaterial {
    fn vertex_shader() -> ShaderRef {
        GROUND_FOG_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        GROUND_FOG_SHADER.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // Double-sided so crouching below an upper fog shell still shows mist overhead.
        descriptor.primitive.cull_mode = None;
        descriptor.vertex.buffers = vec![layout.0.get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])?];
        Ok(())
    }
}

/// Builds one contiguous world-locked deformed top-surface mesh:
/// - Inner `MESH_SUBDIVS × MESH_SUBDIVS` (`64 × 64`) core spanning `u, v ∈ [0, 1]` (`range_m × range_m`,
///   exact 0.5 m vertices matching the interactive fluid window).
/// - Medium-resolution outer rings across `u, v ∈ [-0.5, 1.5]` (`1.0–2.0 m` world-locked vertices
///   covering the full `2 × range_m` heightmap so distant stairs, ramps, and terraces stay conformed).
/// - Far fade skirt extending to `u, v ∈ [-2.0, +3.0]` (`5×` span = `160 m × 160 m`, `80 m` radius)
///   so interactive fluid fades seamlessly into distant ambient noise fog.
///
/// Total: `92 × 92` quads = 16,928 triangles, zero T-junctions, 1× overdraw.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn ground_fog_mesh() -> Mesh {
    // Skirt offsets in exact coarse-cell multiples outside [0, 64] so all vertices stay world-locked:
    // 2..16 = 1 m steps across 16..24 m, 20..32 = 2 m steps across 24..32 m (full 64 m heightmap),
    // 56 & 128 = far fade skirt out to 80 m radius.
    // tunables: const (mesh skirt geometry: resolves stairs/terraces to 32 m and fades out to 80 m)
    const SKIRT_CELLS: [f32; 14] = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 32.0, 56.0, 128.0];
    let inv = 1.0 / MESH_SUBDIVS as f32;
    let mut axis: Vec<f32> = Vec::with_capacity(MESH_SUBDIVS as usize + 1 + SKIRT_CELLS.len() * 2);
    for &c in SKIRT_CELLS.iter().rev() {
        axis.push(-c * inv);
    }
    for i in 0..=MESH_SUBDIVS {
        axis.push(i as f32 * inv);
    }
    for &c in &SKIRT_CELLS {
        axis.push((MESH_SUBDIVS as f32 + c) * inv);
    }

    let verts_per_side = axis.len() as u32;
    let quads_per_side = verts_per_side - 1;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity((verts_per_side * verts_per_side) as usize);
    let mut indices: Vec<u32> = Vec::with_capacity((quads_per_side * quads_per_side * 6) as usize);

    for &v in &axis {
        for &u in &axis {
            positions.push([u, v, 0.0]);
        }
    }
    for iz in 0..quads_per_side {
        for ix in 0..quads_per_side {
            let i00 = iz * verts_per_side + ix;
            let i10 = i00 + 1;
            let i01 = i00 + verts_per_side;
            let i11 = i01 + 1;
            // Upward-facing winding (+Y normal in right-handed coordinates: CCW from above is 00 -> 01 -> 10).
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Repeating bilinear sampler descriptor for toroidal fluid & height textures.
fn repeat_linear_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..Default::default()
    })
}

/// Creates the `128²` `Rgba16Float` toroidal fluid output image (`STORAGE_BINDING | TEXTURE_BINDING`).
#[must_use]
pub(crate) fn field_image() -> Image {
    let edge = SIM_SIZE.unsigned_abs();
    let mut image = Image::new_uninit(
        Extent3d { width: edge, height: edge, depth_or_array_layers: 1 },
        TextureDimension::D2,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::all(),
    );
    image.texture_descriptor.usage = TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    image.sampler = repeat_linear_sampler();
    image
}

/// Creates the `128²` `Rgba16Float` toroidal ground-height & obstacle image (`COPY_DST | TEXTURE_BINDING`).
#[must_use]
pub(crate) fn height_image() -> Image {
    let edge = HEIGHT_SIZE.unsigned_abs();
    let mut image = Image::new_uninit(
        Extent3d { width: edge, height: edge, depth_or_array_layers: 1 },
        TextureDimension::D2,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::all(),
    );
    image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    image.sampler = repeat_linear_sampler();
    image
}

/// Creates a 1×1×1 fallback 3D atmospheric fog volume (zero in-scatter, 1 transmittance) when `TranslucentFog` is absent.
#[must_use]
pub(crate) fn clear_atmo_volume(images: &mut Assets<Image>) -> Handle<Image> {
    let bytes: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut image = Image::new(
        Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        TextureDimension::D3,
        bytes,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::all(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::linear());
    images.add(image)
}

/// Creates a 3×1 `NO_MEDIUM` fallback texture when `TranslucentMedium` is absent.
#[must_use]
pub(crate) fn clear_atmo_medium(images: &mut Assets<Image>) -> Handle<Image> {
    let bytes: Vec<u8> = NO_MEDIUM.iter().flat_map(Vec4::to_array).flat_map(f32::to_le_bytes).collect();
    images.add(Image::new(
        Extent3d { width: MEDIUM_TEXELS, height: 1, depth_or_array_layers: 1 },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::all(),
    ))
}
