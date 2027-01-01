//! openlands patch (own, GI): DDGI probe-volume bindings in the mesh view bind group.
//!
//! A view with a [`GiProbeVolumeView`] component gets [`MeshPipelineViewLayoutKey::GI_PROBES`]
//! (and the `GI_PROBES` shader def): bindings 39-42 and 60 of the mesh view bind group hold the
//! volume's octahedral irradiance and visibility atlases, a linear clamp sampler, a
//! [`GiProbeVolumeUniform`] (1..=4 cascades, toroidal scroll, stacked atlas row offsets) and the
//! per-probe relocation/state storage buffer (`vec4<f32>`: xyz offset, w state `< 0` inactive).
//! `gi_probes.wesl` samples the finest containing cascade with smooth edge blending into the next
//! cascade (`apply_pbr_lighting`, eight probes, trilinear x back-face x Chebyshev visibility,
//! Majercik et al. 2019), replacing the environment map's diffuse inside the volume and scaling
//! the flat ambient light there by the uniform's ambient scale. The probe system (openlands
//! `ol_gi_bevy`) owns the textures/buffers and inserts the component on its cameras' render-world
//! view entities; it is the only coupling. The bindings travel with the component, so a view's
//! layout key and its bind group can never disagree.
//!
//! [`MeshPipelineViewLayoutKey::GI_PROBES`]: crate::MeshPipelineViewLayoutKey::GI_PROBES

use bevy_ecs::component::Component;
use bevy_math::{UVec4, Vec4};
use bevy_render::render_resource::{Buffer, Sampler, ShaderType, TextureView};

/// Binding numbers in the mesh view bind group (group 0), after the last stock one (38);
/// binding 60 sits after surface weather (57-59) and before terrain blend (100+).
pub const GI_PROBE_IRRADIANCE_BINDING: u32 = 39;
pub const GI_PROBE_VISIBILITY_BINDING: u32 = 40;
pub const GI_PROBE_SAMPLER_BINDING: u32 = 41;
pub const GI_PROBE_UNIFORM_BINDING: u32 = 42;
pub const GI_PROBE_STATE_BINDING: u32 = 60;
pub const GI_GATHER_BINDING: u32 = 61;
pub const GI_GATHER_L1_BINDING: u32 = 62;
pub const GI_REFLECTIONS_BINDING: u32 = 63;

/// Maximum simultaneous DDGI cascades supported in [`GiProbeVolumeUniform`] (`ol_gi::MAX_CASCADES`).
pub const MAX_GI_CASCADES: usize = 4;

/// One cascade's geometry and toroidal layout, as `GiCascade` in `mesh_view_types.wesl`.
#[derive(Clone, Copy, Debug, Default, ShaderType)]
pub struct GiCascadeUniform {
    /// xyz: grid min corner in render space (probe (0,0,0) sits half a spacing inside); w: spacing (m).
    pub origin_spacing: Vec4,
    /// xyz: probes per axis; w: atlas tile row offset (tiles along Y in the stacked 2D atlases).
    pub dims_row_offset: UVec4,
    /// xyz: toroidal scroll offset (`0..dims`); w: base linear probe index in `gi_probe_states`.
    pub scroll_base: UVec4,
}

/// The probe volume's constants, as `GiProbeVolume` in `mesh_view_types.wesl`.
#[derive(Clone, Copy, Debug, Default, ShaderType)]
pub struct GiProbeVolumeUniform {
    /// x: self-shadow bias factor (`0.75 * SELF_SHADOW_BIAS`, scaled by each cascade's spacing),
    /// y: intensity multiplier, z: interior texels per visibility tile side (14),
    /// w: multiplier on the flat ambient light inside the volume (0: probes replace it).
    pub params: Vec4,
    /// x: active cascade count (`0` absent, `1..=4` active), y: interior texels per irradiance
    /// tile side (6), z: flags (bit 0: relocation offsets active, bit 1: sky occlusion, bit 2: final gather,
    /// bit 3: directional L1 ZH gather, bit 4: forward glossy reflections), w: debug view (`GiDebugView`).
    pub counts: UVec4,
    /// Cascades ordered finest (`0`) to coarsest (`counts.x - 1`).
    pub cascades: [GiCascadeUniform; MAX_GI_CASCADES],
}

/// What a view samples: `Rgba16Float` atlases (irradiance rgb + sky_vis a; visibility r = mean
/// distance, g = mean squared distance), stacked vertically across cascades; a filtering
/// clamp-to-edge sampler; the volume uniform buffer; and the per-probe relocation/state storage
/// buffer (`array<vec4<f32>>`: xyz relocation offset in metres, w state `< 0` inactive).
#[derive(Clone)]
pub struct GiProbeBindings {
    pub irradiance: TextureView,
    pub visibility: TextureView,
    pub sampler: Sampler,
    pub uniform: Buffer,
    pub states: Buffer,
    /// The final gather at view size (rgb pre-exposed irradiance / pi, a sky share, a < 0 no surface), read by opaque
    /// surfaces while `counts.z` has bit 2; any 1x1 texture otherwise.
    pub gather: TextureView,
    /// Directional L1 luminance vector (`xyz`) + mean hit distance (`a`) for Geomerics ZH shading while `counts.z`
    /// has bit 3; any 1x1 texture otherwise.
    pub gather_l1: TextureView,
    /// Full-res forward glossy reflections (rgb pre-exposed radiance, a coverage in [0, 1], a < 0 invalid) while
    /// `counts.z` has bit 4 (16u); any 1x1 texture otherwise.
    pub reflections: TextureView,
}

/// On a render-world view entity: the view samples this probe volume.
#[derive(Component, Clone)]
pub struct GiProbeVolumeView(pub GiProbeBindings);
