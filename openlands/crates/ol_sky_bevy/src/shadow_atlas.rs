//! Bevy integration for the 2D Point Shadow Atlas (`CW-13b`, ROADMAP 1.25 CW-13).
//!
//! Policy and buddy allocator live Bevy-free in [`ol_sky::shadow_atlas`]; the render-world atlas
//! pass and shader live in vendored `bevy_pbr::point_shadow_atlas`. This module declares the Bevy
//! resources, live tunable bindings (`shadow.lamp.atlas.*` and `shadow.lamp.contact_max`), and
//! diagnostics gauges (`shadow_atlas/render/*`). The per-lamp caster tracking and the plans are
//! [`crate::local_shadows`]' (its gauges: `local_shadows/*`).

use bevy_app::{App, PostUpdate};
use bevy_ecs::prelude::*;
use bevy_pbr::{
    AtlasPointShadowReport, PointShadowAtlasConfig, PointShadowAtlasFeedback,
    PointShadowAtlasStats,
};
use bevy_render::{Render, RenderApp, RenderSystems};
use ol_diag_bevy::DiagCounters;
use ol_sky::shadow_atlas::{self as policy, ShadowAtlasConfig};
use ol_tunables_bevy::TunablesAppExt;

use crate::shadow_budget::{PointShadowBudget, budget_shadows};

/// Main-world switch and policy config for the 2D Point Shadow Atlas, bound live to
/// `shadow.lamp.atlas.*` tunables.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LampShadowAtlas {
    /// `shadow.lamp.atlas.enabled`: budgeted point lights use the unified Static + Live 2D Shadow
    /// Atlas instead of Bevy's cube array.
    pub enabled: bool,
    pub config: ShadowAtlasConfig,
}

/// Render-world reports from elsewhere (a host's own renderer, tests), read with
/// `bevy_pbr::PointShadowAtlasFeedback`.
#[derive(Resource, Default)]
pub struct LampShadowAtlasReports(pub Vec<(Entity, AtlasPointShadowReport)>);

pub(crate) fn add(app: &mut App) {
    app.register_tunables(policy::TUNABLES);
    bind(app, &policy::ENABLED, |a, v| a.enabled = v);
    app.add_feature_switch(&policy::ATLAS);
    bind(app, &policy::STATIC_SIZE_PX, |a, v| a.config.static_size_px = v);
    bind(app, &policy::LIVE_SIZE_PX, |a, v| a.config.live_size_px = v);
    bind(app, &policy::GUARD_TEXELS, |a, v| a.config.guard_texels = v);
    bind(app, &policy::SCREEN_TIERS, |a, v| a.config.screen_tiers = v);
    bind(app, &policy::TEXELS_PER_PIXEL, |a, v| a.config.texels_per_pixel = v);
    bind(app, &policy::MAX_TILE_PX, |a, v| a.config.max_tile_px = v);
    bind(app, &policy::PCF_REF_TILE_PX, |a, v| a.config.pcf_ref_tile_px = v);
    bind(app, &policy::TIER_512_M, |a, v| a.config.tier_512_m = v);
    bind(app, &policy::TIER_256_M, |a, v| a.config.tier_256_m = v);
    bind(app, &policy::TIER_HYSTERESIS, |a, v| a.config.tier_hysteresis = v);
    bind(app, &policy::MAX_LAMPS, |a, v| a.config.max_lamps = v);
    bind(app, &policy::HANDOVER_SPARES, |a, v| a.config.handover_spares = v);
    bind(app, &policy::SOFT_PCF_RADIUS, |a, v| a.config.soft_pcf_radius = v);
    bind(app, &policy::TEXEL_BIAS, |a, v| a.config.texel_bias = v);
    bind(app, &policy::DEPTH_BIAS_TEXELS, |a, v| a.config.depth_bias_texels = v);
    bind(app, &policy::SLOPE_BIAS, |a, v| a.config.slope_bias = v);
    bind(app, &policy::SLOPE_BIAS_MAX_TEXELS, |a, v| a.config.slope_bias_max_texels = v);
    bind(app, &policy::NEAR_M, |a, v| a.config.near_m = v);
    bind(app, &policy::FIXTURE_OUT, |a, v| a.config.fixture_out = v);
    bind(app, &policy::MERGE_PASSES, |a, v| a.config.merge_passes = v);
    let _contact = app
        .add_tunable(&policy::CONTACT_MAX)
        .bind_resource(|b: &mut PointShadowBudget, v| b.contact_max = v as usize);

    app.init_resource::<LampShadowAtlas>()
        .init_resource::<LampShadowAtlasReports>()
        .init_resource::<PointShadowAtlasConfig>()
        .init_resource::<PointShadowAtlasFeedback>()
        .add_systems(PostUpdate, sync_atlas_render_config.run_if(resource_changed::<LampShadowAtlas>).before(budget_shadows));
}

pub(crate) fn finish(app: &mut App) {
    let Some(counters) = app.world().get_resource::<DiagCounters>().cloned() else {
        return;
    };
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        if !render_app.world().contains_resource::<DiagCounters>() {
            render_app.insert_resource(counters);
        }
        render_app.add_systems(Render, render_atlas_gauges.in_set(RenderSystems::Cleanup));
    }
}

fn bind<T: ol_tunables::Type + Sync + Send>(
    app: &mut App,
    def: &ol_tunables::Def<T>,
    apply: impl for<'v> Fn(&mut LampShadowAtlas, T::Read<'v>) + Send + Sync + 'static,
) {
    let _bound = app.add_tunable(def).bind_resource(apply);
}

/// Syncs [`LampShadowAtlas`] into vendored `bevy_pbr::PointShadowAtlasConfig` (extracted to render world).
fn sync_atlas_render_config(
    atlas: Res<LampShadowAtlas>,
    mut render_cfg: ResMut<PointShadowAtlasConfig>,
) {
    let desired = PointShadowAtlasConfig {
        enabled: atlas.enabled,
        static_size: u32::from(atlas.config.clamped_static_size()),
        live_size: u32::from(atlas.config.clamped_live_size()),
        guard_texels: atlas.config.guard_texels,
        soft_pcf_radius: atlas.config.soft_pcf_radius,
        // Each tile's radius is `soft_pcf_radius` scaled by its size over this (F4); 0: as is.
        pcf_ref_tile_px: if atlas.config.screen_tiers { atlas.config.pcf_ref_tile_px } else { 0 },
        max_lamps: atlas.config.max_lamps + atlas.config.handover_spares,
        depth_bias_texels: atlas.config.tile_bias().0,
        slope_bias: atlas.config.tile_bias().1,
        slope_bias_max_texels: atlas.config.tile_bias().2,
        merge_passes: atlas.config.merge_passes,
    };
    render_cfg.set_if_neq(desired);
}

fn render_atlas_gauges(
    stats: Option<Res<PointShadowAtlasStats>>,
    counters: Res<DiagCounters>,
    mut active: Local<bool>,
) {
    let Some(s) = stats else { return };
    let idle = *s == PointShadowAtlasStats::default();
    if idle && !*active {
        return;
    }
    *active = !idle;
    let count = ol_diag_bevy::ol_diag::unit::COUNT;
    for (name, value) in [
        ("lamps", s.lamps),
        ("views", s.views),
        ("static_draws", s.static_draws),
        ("live_indirect", s.live_indirect_draws),
        ("live_direct", s.live_direct_draws),
        ("blits", s.blits),
        ("clears", s.clears),
    ] {
        counters.set_named(&format!("shadow_atlas/render/{name}"), count, f64::from(value));
    }
}
