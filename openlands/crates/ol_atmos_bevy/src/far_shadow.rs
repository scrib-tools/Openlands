//! The terrain far shadow's rule (penumbra, bias, border fade) in the haze and the fog: one set of
//! tunables (`sky.far_shadow.*`, [`FarShadowShape`]) for the froxels and the sun-visibility march
//! (`shaders/sun_visibility.wesl` `far_visibility`), which read [`crate::FogShadowHeights`].

use bevy_app::App;
use bevy_ecs::prelude::*;
use bevy_math::Vec4;
use ol_tunables::{Def, Group, Source, Unit, def};
use ol_tunables_bevy::TunablesAppExt;

/// `sky.far_shadow.penumbra_per_m`: the far shadow's penumbra half width per meter of occluder
/// distance (a soft edge widening with the occluder's distance, as a real penumbra).
pub const FAR_SHADOW_PENUMBRA_PER_M: Def<f32> = def!(float "sky.far_shadow.penumbra_per_m" = 0.012)
    .range(0.0, 0.1)
    .unit(Unit::Ratio)
    .help("Penumbra half width per meter of occluder distance of the terrain's far shadow in the fog and haze")
    .source(Source::Reference("ol_lod_bevy far_shadow_map.wesl FAR_PENUMBRA (the far field's rule, kept in step)"))
    .group(Group::Sky);

/// `sky.far_shadow.penumbra_min_m`: the far shadow's penumbra half width floor.
pub const FAR_SHADOW_PENUMBRA_MIN: Def<f32> = def!(float "sky.far_shadow.penumbra_min_m" = 2.0)
    .range(0.0, 50.0)
    .unit(Unit::Meters)
    .help("Smallest penumbra half width of the terrain's far shadow in the fog and haze")
    .source(Source::Reference("ol_lod_bevy far_shadow_map.wesl FAR_PENUMBRA_MIN (kept in step)"))
    .group(Group::Sky);

/// `sky.far_shadow.bias_m`: height added to a point before the far shadow test (no self-shadowing
/// of the 24 m texels on slopes).
pub const FAR_SHADOW_BIAS: Def<f32> = def!(float "sky.far_shadow.bias_m" = 6.0)
    .range(0.0, 100.0)
    .unit(Unit::Meters)
    .help("Height bias of the terrain's far shadow test in the fog and haze")
    .source(Source::Reference("ol_lod_bevy far_shadow_map.wesl FAR_BIAS (kept in step)"))
    .group(Group::Sky);

/// `sky.far_shadow.bias_per_m`: the far shadow's bias growth per meter of distance from the camera.
pub const FAR_SHADOW_BIAS_PER_M: Def<f32> = def!(float "sky.far_shadow.bias_per_m" = 0.0015)
    .range(0.0, 0.05)
    .unit(Unit::Ratio)
    .help("Height bias growth per meter of view distance of the terrain's far shadow test in the fog and haze")
    .source(Source::Reference("ol_lod_bevy far_shadow_map.wesl FAR_BIAS_PER_M (kept in step)"))
    .group(Group::Sky);

/// `sky.far_shadow.fade_start`: where the far shadow starts fading to lit, as a fraction of the
/// map's half extent (no hard edge where the map ends).
pub const FAR_SHADOW_FADE_START: Def<f32> = def!(float "sky.far_shadow.fade_start" = 0.85)
    .range(0.0, 1.0)
    .unit(Unit::Ratio)
    .help("Fraction of the far shadow map's half extent where its shadow starts fading to lit")
    .source(Source::Reference("ol_lod_bevy far_shadow_map.wesl FAR_FADE_START (kept in step)"))
    .group(Group::Sky);

/// The far-shadow visibility rule's values (bound from the `sky.far_shadow.*` tunables), read by
/// the froxels and the sun-visibility march.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct FarShadowShape {
    /// Penumbra half width per meter of occluder distance.
    pub penumbra_per_m: f32,
    /// Penumbra half width floor, meters.
    pub penumbra_min: f32,
    /// Height bias, meters.
    pub bias: f32,
    /// Bias growth per meter of distance from the camera.
    pub bias_per_m: f32,
    /// Fade to lit from this fraction of the map's half extent.
    pub fade_start: f32,
}

impl Default for FarShadowShape {
    fn default() -> Self {
        Self {
            penumbra_per_m: FAR_SHADOW_PENUMBRA_PER_M.default_value(),
            penumbra_min: FAR_SHADOW_PENUMBRA_MIN.default_value(),
            bias: FAR_SHADOW_BIAS.default_value(),
            bias_per_m: FAR_SHADOW_BIAS_PER_M.default_value(),
            fade_start: FAR_SHADOW_FADE_START.default_value(),
        }
    }
}

impl FarShadowShape {
    /// The froxels' `far_vis` (penumbra per m, penumbra floor, bias, bias per m).
    pub(crate) fn froxel_vec(self) -> Vec4 {
        Vec4::new(self.penumbra_per_m, self.penumbra_min, self.bias, self.bias_per_m)
    }
}

/// Registers the tunables and binds them.
pub(crate) fn build(app: &mut App) {
    app.init_resource::<FarShadowShape>();
    let _bound = app.add_tunable(&FAR_SHADOW_PENUMBRA_PER_M).bind_resource(|s: &mut FarShadowShape, v| s.penumbra_per_m = v);
    let _bound = app.add_tunable(&FAR_SHADOW_PENUMBRA_MIN).bind_resource(|s: &mut FarShadowShape, v| s.penumbra_min = v);
    let _bound = app.add_tunable(&FAR_SHADOW_BIAS).bind_resource(|s: &mut FarShadowShape, v| s.bias = v);
    let _bound = app.add_tunable(&FAR_SHADOW_BIAS_PER_M).bind_resource(|s: &mut FarShadowShape, v| s.bias_per_m = v);
    let _bound = app.add_tunable(&FAR_SHADOW_FADE_START).bind_resource(|s: &mut FarShadowShape, v| s.fade_start = v);
}
