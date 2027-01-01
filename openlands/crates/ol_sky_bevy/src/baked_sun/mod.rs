//! Cached static sun shadows (`openlands/docs/specs/shadows.md`), Bevy plugin wiring.
//!
//! Ported from Renzora (`crates/renzora_lighting/src/baked`, commit `0568699`, MIT OR Apache-2.0)
//! and adapted to Openlands:
//! - Cascade 0 stays live (stock Bevy, `shadow.sun.anchor` compatible).
//! - Cascades `1..N` bake static casters (`GpuBatchedMesh3d`, terrain, static `Mesh3d`) once per
//!   walk-padded box (at most 1 cascade per frame) into persistent `Depth32Float` maps, blit the
//!   cached depth via [`render::lay_down_bakes`], and draw only dynamic movers live on top.
//! - Zero per-frame O(N) static scan: static casters are collected only when a bake starts,
//!   invalidation watches `StaticCastersChanged` AABBs + changed static entities, and `big_space`
//!   floating-origin shifts rebase cached cells bit-exactly with zero rebakes.
//! - Live toggle: `shadow.sun.baked` (`ol_sky::baked_sun::BAKED`, default `false`).

mod casters;
mod cells;
mod render;

use bevy_app::{App, PostUpdate};
use bevy_camera::visibility::VisibilitySystems;
use bevy_ecs::prelude::*;
use bevy_light::SimulationLightSystems;
use bevy_transform::TransformSystems;
use ol_tunables_bevy::TunablesAppExt;
use ol_world_bevy::StaticCastersReport;

pub use cells::{BakedSunShadows, BakedSunStats};

/// Marks a non-skinned, non-morphed mesh as a dynamic sun shadow caster even when it carries no
/// [`crate::LampShadowMobility::Movable`].
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicShadowCaster;

/// Registers and binds `shadow.sun.baked` into [`BakedSunShadows`] (called by
/// `quality::ShadowQualityPlugin`, or directly by tests/labs).
pub fn bind_tunables(app: &mut App) {
    app.register_tunables(ol_sky::baked_sun::TUNABLES);
    let _bound = app
        .add_tunable(&ol_sky::baked_sun::BAKED)
        .bind_resource(|s: &mut BakedSunShadows, v| s.enabled = v);
}

pub(crate) fn build(app: &mut App) {
    app.init_resource::<BakedSunShadows>()
        .init_resource::<BakedSunStats>()
        .init_resource::<cells::ShadowPlan>()
        .init_resource::<cells::FinishedBakes>()
        .add_systems(
            PostUpdate,
            (
                cells::plan_shadows
                    .after(TransformSystems::Propagate)
                    .after(VisibilitySystems::CalculateBounds)
                    .after(VisibilitySystems::VisibilityPropagate)
                    .after(StaticCastersReport)
                    .after(SimulationLightSystems::UpdateDirectionalLightCascades)
                    .before(SimulationLightSystems::UpdateLightFrusta)
                    .run_if(baked_enabled),
                cells::forget_shadows.run_if(not(baked_enabled)),
                cells::show_what_is_being_baked
                    .after(SimulationLightSystems::CheckLightVisibility)
                    .before(VisibilitySystems::MarkNewlyHiddenEntitiesInvisible)
                    .run_if(baked_enabled),
            ),
        );
}

pub(crate) fn finish(app: &mut App) {
    render::finish(app);
}

fn baked_enabled(settings: Option<Res<BakedSunShadows>>) -> bool {
    settings.is_some_and(|s| s.enabled)
}

#[cfg(test)]
mod tests;
