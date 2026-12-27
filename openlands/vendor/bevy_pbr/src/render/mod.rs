mod fog;
mod gi_probes; // openlands patch (own, GI)
mod surface_weather; // openlands patch (own, SW)
mod terrain_blend; // openlands patch (own, TB)
mod gpu_preprocess;
mod light;
pub(crate) mod mesh;
mod mesh_bindings;
mod mesh_view_bindings;
mod morph;
mod point_face_cull; // openlands patch (own: point shadow face culling)
mod point_shadow_atlas; // openlands patch (own, CW-13b: 2D point shadow atlas)
mod point_shadow_cache; // openlands patch (own, CW-4: lamp shadow cache)
pub(crate) mod skin;

pub use fog::*;
pub use gi_probes::*; // openlands patch (own, GI)
pub use surface_weather::*; // openlands patch (own, SW)
pub use terrain_blend::*; // openlands patch (own, TB)
pub use gpu_preprocess::*;
pub use light::*;
pub use mesh::*;
pub use mesh_bindings::MeshLayouts;
pub use mesh_view_bindings::*;
pub use morph::*;
pub use point_face_cull::*; // openlands patch (own: point shadow face culling)
pub use point_shadow_atlas::*; // openlands patch (own, CW-13b: 2D point shadow atlas)
pub use point_shadow_cache::*; // openlands patch (own, CW-4: lamp shadow cache)
pub use skin::{
    extract_skins, prepare_skins, skins_use_uniform_buffers, SkinJointBlocks, SkinUniforms, MAX_JOINTS,
    // openlands patch (own, CW-7: skip unchanged skins).
    QuerySkinTree, SkinTree, SkinUploadPlan, SkinUploadSettings, SkinUploadStats,
};

pub const CORE_3D_SHADOW_MAP_FORMAT: wgpu_types::TextureFormat =
    wgpu_types::TextureFormat::Depth32Float;
