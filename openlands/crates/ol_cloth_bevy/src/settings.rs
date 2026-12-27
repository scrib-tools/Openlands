//! The tunables of `ol_cloth`, live.

use bevy_app::App;
use bevy_ecs::prelude::*;
use ol_cloth::{BendSettings, SimSettings};
use ol_tunables_bevy::TunablesAppExt;

/// What the player and the content set (bound from the tunables by the plugin).
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
#[expect(clippy::struct_excessive_bools, reason = "independent switches")]
pub struct ClothSettings {
    pub enabled: bool,
    pub strength: f32,
    pub roughness: f32,
    pub thickness_m: f32,
    /// The soft bright edge, and how bright.
    pub sheen: bool,
    pub sheen_strength: f32,
    /// Lights behind it show in it: the glow, how wide, and the sun's disc.
    pub through: bool,
    pub through_glow: f32,
    pub through_width: f32,
    pub through_sun: f32,
    pub bend: BendSettings,
    pub touch: bool,
    pub touch_distance_m: f32,
    pub touch_keep_m: f32,
    pub blend_m: f32,
    pub blend_s: f32,
    pub max_near: i64,
    pub push_fastest_mps: f32,
    pub sim: SimSettings,
}

impl Default for ClothSettings {
    fn default() -> Self {
        Self {
            enabled: ol_cloth::ENABLED.default_value(),
            strength: ol_cloth::STRENGTH.default_value(),
            roughness: ol_cloth::ROUGHNESS.default_value(),
            thickness_m: ol_cloth::THICKNESS_M.default_value(),
            sheen: ol_cloth::SHEEN.default_value(),
            sheen_strength: ol_cloth::SHEEN_STRENGTH.default_value(),
            through: ol_cloth::THROUGH.default_value(),
            through_glow: ol_cloth::THROUGH_GLOW.default_value(),
            through_width: ol_cloth::THROUGH_WIDTH.default_value(),
            through_sun: ol_cloth::THROUGH_SUN.default_value(),
            bend: BendSettings::default(),
            touch: ol_cloth::TOUCH.default_value(),
            touch_distance_m: ol_cloth::TOUCH_DISTANCE_M.default_value(),
            touch_keep_m: ol_cloth::TOUCH_KEEP_M.default_value(),
            blend_m: ol_cloth::BLEND_M.default_value(),
            blend_s: ol_cloth::BLEND_S.default_value(),
            max_near: ol_cloth::MAX_NEAR.default_value(),
            push_fastest_mps: ol_cloth::PUSH_FASTEST_MPS.default_value(),
            sim: SimSettings::default(),
        }
    }
}

type Field = fn(&mut ClothSettings) -> &mut f32;

pub(crate) fn bind(app: &mut App) {
    use ClothSettings as S;
    app.init_resource::<S>();
    let _bound = app.add_tunable(&ol_cloth::ENABLED).bind_resource(|s: &mut S, v| s.enabled = v);
    let _bound = app.add_tunable(&ol_cloth::MAX_CELLS).bind_resource(|s: &mut S, v| s.bend.max_cells = v);
    let _bound = app.add_tunable(&ol_cloth::SHEEN).bind_resource(|s: &mut S, v| s.sheen = v);
    let _bound = app.add_tunable(&ol_cloth::THROUGH).bind_resource(|s: &mut S, v| s.through = v);
    let _bound = app.add_tunable(&ol_cloth::TOUCH).bind_resource(|s: &mut S, v| s.touch = v);
    let _bound = app.add_tunable(&ol_cloth::MAX_NEAR).bind_resource(|s: &mut S, v| s.max_near = v);
    let _bound = app.add_tunable(&ol_cloth::MAX_STEPS).bind_resource(|s: &mut S, v| s.sim.max_steps = v);
    let _bound = app.add_tunable(&ol_cloth::SIM_PARTICLES).bind_resource(|s: &mut S, v| s.sim.max_particles = v);
    let floats: [(_, Field); 41] = [
        (&ol_cloth::TOUCH_DISTANCE_M, |s| &mut s.touch_distance_m),
        (&ol_cloth::TOUCH_KEEP_M, |s| &mut s.touch_keep_m),
        (&ol_cloth::BLEND_M, |s| &mut s.blend_m),
        (&ol_cloth::BLEND_S, |s| &mut s.blend_s),
        (&ol_cloth::PUSH_FASTEST_MPS, |s| &mut s.push_fastest_mps),
        (&ol_cloth::STEP_HZ, |s| &mut s.sim.step_hz),
        (&ol_cloth::SPACING_M, |s| &mut s.sim.spacing_m),
        (&ol_cloth::STRETCH, |s| &mut s.sim.stretch),
        (&ol_cloth::SHEAR_SOFT, |s| &mut s.sim.shear_soft),
        (&ol_cloth::SHEAR_STIFF, |s| &mut s.sim.shear_stiff),
        (&ol_cloth::BEND_SOFT, |s| &mut s.sim.bend_soft),
        (&ol_cloth::BEND_STIFF, |s| &mut s.sim.bend_stiff),
        (&ol_cloth::BROADSIDE_GRIP, |s| &mut s.sim.broadside_grip),
        (&ol_cloth::FLUTTER, |s| &mut s.sim.flutter),
        (&ol_cloth::EDDY_MPS, |s| &mut s.sim.eddy_mps),
        (&ol_cloth::DAMPING, |s| &mut s.sim.damping),
        (&ol_cloth::INNER_FRICTION, |s| &mut s.sim.inner_friction),
        (&ol_cloth::GAP_M, |s| &mut s.sim.gap_m),
        (&ol_cloth::THIN_PUSH, |s| &mut s.sim.thin_push),
        (&ol_cloth::SNAP_DEG, |s| &mut s.sim.snap_deg),
        (&ol_cloth::STRENGTH, |s| &mut s.strength),
        (&ol_cloth::ROUGHNESS, |s| &mut s.roughness),
        (&ol_cloth::THICKNESS_M, |s| &mut s.thickness_m),
        (&ol_cloth::SHEEN_STRENGTH, |s| &mut s.sheen_strength),
        (&ol_cloth::THROUGH_GLOW, |s| &mut s.through_glow),
        (&ol_cloth::THROUGH_WIDTH, |s| &mut s.through_width),
        (&ol_cloth::THROUGH_SUN, |s| &mut s.through_sun),
        (&ol_cloth::LIGHT_WIND_MPS, |s| &mut s.bend.light_wind_mps),
        (&ol_cloth::STRONG_WIND_MPS, |s| &mut s.bend.strong_wind_mps),
        (&ol_cloth::LIGHT_WAVES, |s| &mut s.bend.light_waves),
        (&ol_cloth::STRONG_WAVES, |s| &mut s.bend.strong_waves),
        (&ol_cloth::WAVE_SPEED, |s| &mut s.bend.wave_speed),
        (&ol_cloth::MAX_HZ, |s| &mut s.bend.max_hz),
        (&ol_cloth::CREST_SLANT, |s| &mut s.bend.crest_slant),
        (&ol_cloth::ALONG_GRIP, |s| &mut s.bend.along_grip),
        (&ol_cloth::FOLDS, |s| &mut s.bend.folds),
        (&ol_cloth::FOLD_DEG, |s| &mut s.bend.fold_deg),
        (&ol_cloth::FOLD_TURN_DEG, |s| &mut s.bend.fold_turn_deg),
        (&ol_cloth::SHIVER, |s| &mut s.bend.shiver),
        (&ol_cloth::POINT_HOLD, |s| &mut s.bend.point_hold),
        (&ol_cloth::CELLS_PER_WAVE, |s| &mut s.bend.cells_per_wave),
    ];
    for (def, field) in floats {
        let _bound = app.add_tunable(def).bind_resource(move |s: &mut S, v| *field(s) = v);
    }
}
