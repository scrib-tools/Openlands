//! Interactive ground fog, Bevy-free (`docs/specs/ground-fog.md`): toroidal fluid-window math,
//! body and blade impulse packing, spike-free ground/obstacle heightfield filtering, and the
//! `ground_fog.*` tunables. `ol_ground_fog_bevy` runs the GPU Stable Fluids compute passes and
//! draws the single deformed volumetric parallax mesh. Nothing here knows any game's names or conventions.

mod grid;
mod settings;

pub use grid::{
    HEIGHT_SIZE, Impulse, MAX_IMPULSES, MAX_LAYERS, MESH_SUBDIVS, RawGroundSample, SIM_SIZE, ToroidalWindow,
    classify_ground_hit, filter_height_field, pack_blade_impulses, pack_body_impulse,
};
pub use settings::*;

#[cfg(test)]
mod tests;
