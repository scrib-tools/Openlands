//! Patry bilateral-grid Local Exposure & standard histogram compensation curve
//! (`openlands/docs/specs/exposure-tonemap.md` Slice 3, `openlands/docs/specs/lighting-v2.md` Stage 4b;
//! Patry, SIGGRAPH 2021, *Ghost of Tsushima*).
//!
//! Splits HDR log2 luminance into a halo-free base layer (blend of a 3D bilateral grid and a wide
//! 2D Gaussian) and a detail layer (`log_lum - base`), compresses highlights and/or lifts shadows
//! around `log2(middle_grey)`, and recombines with `detail`. Neutral settings (`1.0, 1.0, 1.0`)
//! are an exact multiplicative identity (`gain == 1.0`).
//!
//! The GPU pass (`ol_sky_bevy::local_exposure`, `local_exposure.wesl`) mirrors [`local_exposure_gain`],
//! [`bilateral_z`], and the grid dimensions here.

use ol_tunables::{AnyDef, Category, Cost, Def, Effect, FeatureSwitch, Group, Net, Scope, Source, Unit, def};

/// Bilateral grid dimensions (16:9 spatial × 32 log-luminance slices = 18,432 cells).
// tunables: const (fixed L2-resident bilateral grid layout shared with local_exposure.wesl)
pub const GRID_X: u32 = 32;
// tunables: const (fixed 16:9 bilateral grid height shared with local_exposure.wesl)
pub const GRID_Y: u32 = 18;
// tunables: const (fixed bilateral log-luminance slice count shared with local_exposure.wesl)
pub const GRID_Z: u32 = 32;
/// Fixed log2-luminance window mapped to `0..GRID_Z` in exposed HDR space.
// tunables: const (covers 14 stops of exposed HDR luminance from 2^-8 to 2^+6)
pub const LOG_LUM_MIN: f32 = -8.0;
// tunables: const (upper bound of exposed HDR bilateral grid)
pub const LOG_LUM_MAX: f32 = 6.0;

const fn post_f(d: Def<f32>) -> Def<f32> {
    d.group(Group::Post).scope(Scope::Player).net(Net::Presentation)
}

/// `exposure.local.enabled`: Patry bilateral-grid Local Exposure post pass (off in game until owner sign-off).
// spec: openlands/docs/specs/lighting-v2.md
pub const LOCAL_ENABLED: Def<bool> = def!(bool "exposure.local.enabled" = false)
    .help("Bilateral-grid Local Exposure (Patry 2021): compresses bright doorways and lifts deep shadows locally without halos")
    .source(Source::Industry("Patry SIGGRAPH 2021 (Ghost of Tsushima) / UE5 Local Exposure"))
    .group(Group::Post)
    .scope(Scope::Player)
    .net(Net::Presentation);

/// Feature switch for [`LOCAL_ENABLED`].
// spec: openlands/docs/specs/lighting-v2.md
pub const LOCAL_SWITCH: FeatureSwitch = FeatureSwitch::new(&LOCAL_ENABLED)
    .label("Bilateral-grid Local Exposure")
    .category(Category::Lighting)
    .effect(Effect::Skips)
    .cost(&[Cost::Gpu("local_exposure")])
    .at(file!(), line!());

/// `exposure.local.highlight_contrast`: contrast applied to base luminance above middle grey (< 1 compresses brights).
pub const LOCAL_HIGHLIGHT_CONTRAST: Def<f32> = post_f(
    def!(float "exposure.local.highlight_contrast" = 0.75)
        .range(0.2, 1.5)
        .unit(Unit::Ratio)
        .help("Local exposure highlight contrast (< 1 compresses sunlit doorways/sky, 1 = neutral)")
        .source(Source::Industry("Patry SIGGRAPH 2021 / UE5 LocalExposureHighlightContrastScale")),
);

/// `exposure.local.shadow_contrast`: contrast applied to base luminance below middle grey (near 1 keeps shade dark).
pub const LOCAL_SHADOW_CONTRAST: Def<f32> = post_f(
    def!(float "exposure.local.shadow_contrast" = 0.90)
        .range(0.2, 1.5)
        .unit(Unit::Ratio)
        .help("Local exposure shadow contrast (< 1 lifts dark shadows; kept near 1 so shade stays rich)")
        .source(Source::Owner("2026-12-13 exposure-tonemap.md: keep shadow contrast near 1")),
);

/// `exposure.local.detail`: preservation weight on local high-frequency detail (`log_lum - base`).
pub const LOCAL_DETAIL: Def<f32> = post_f(
    def!(float "exposure.local.detail" = 1.0)
        .range(0.5, 2.0)
        .unit(Unit::Ratio)
        .help("Local exposure high-frequency detail strength (1 = exact preservation)")
        .source(Source::Industry("Patry SIGGRAPH 2021")),
);

/// `exposure.local.middle_grey`: pivot linear luminance in exposed HDR space (`log2(0.18)`).
pub const LOCAL_MIDDLE_GREY: Def<f32> = post_f(
    def!(float "exposure.local.middle_grey" = 0.18)
        .range(0.05, 0.5)
        .help("Local exposure middle-grey pivot in exposed linear HDR space")
        .source(Source::Industry("Patry SIGGRAPH 2021 / photographic 18% grey")),
);

/// `exposure.local.blend`: blend between bilateral base (0) and wide 2D Gaussian base (1) to prevent halos.
pub const LOCAL_BLEND: Def<f32> = post_f(
    def!(float "exposure.local.blend" = 0.5)
        .range(0.0, 1.0)
        .unit(Unit::Ratio)
        .help("Blend from bilateral base (0) toward wide Gaussian base (1) to suppress halos and ringing")
        .source(Source::Industry("Patry SIGGRAPH 2021")),
);

/// Every tunable declared by `ol_sky::local_exposure`.
pub const TUNABLES: &[&dyn AnyDef] = &[
    &LOCAL_ENABLED,
    &LOCAL_HIGHLIGHT_CONTRAST,
    &LOCAL_SHADOW_CONTRAST,
    &LOCAL_DETAIL,
    &LOCAL_MIDDLE_GREY,
    &LOCAL_BLEND,
];

/// Runtime settings for the bilateral-grid Local Exposure pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalExposureSettings {
    pub enabled: bool,
    pub highlight_contrast: f32,
    pub shadow_contrast: f32,
    pub detail: f32,
    pub middle_grey: f32,
    pub blend: f32,
}

impl Default for LocalExposureSettings {
    fn default() -> Self {
        Self {
            enabled: LOCAL_ENABLED.default_value(),
            highlight_contrast: LOCAL_HIGHLIGHT_CONTRAST.default_value(),
            shadow_contrast: LOCAL_SHADOW_CONTRAST.default_value(),
            detail: LOCAL_DETAIL.default_value(),
            middle_grey: LOCAL_MIDDLE_GREY.default_value(),
            blend: LOCAL_BLEND.default_value(),
        }
    }
}

/// Maps exposed `log2(lum)` to normalized `[0, 1]` bilateral Z coordinate (`local_exposure.wesl`).
#[must_use]
pub fn bilateral_z(log_lum: f32) -> f32 {
    ((log_lum - LOG_LUM_MIN) / (LOG_LUM_MAX - LOG_LUM_MIN)).clamp(0.0, 1.0)
}

/// Multiplicative linear HDR gain applied to a pixel of exposed `log2(lum)` given its halo-free
/// base `base_log_lum` and `middle_log_lum = log2(middle_grey)`.
///
/// Mirrors `local_exposure_gain` in `ol_sky_bevy/src/local_exposure.wesl`.
#[must_use]
pub fn local_exposure_gain(
    log_lum: f32,
    base_log_lum: f32,
    middle_log_lum: f32,
    highlight_contrast: f32,
    shadow_contrast: f32,
    detail: f32,
) -> f32 {
    let base_diff = base_log_lum - middle_log_lum;
    let contrast = if base_diff >= 0.0 { highlight_contrast } else { shadow_contrast };
    let detail_diff = log_lum - base_log_lum;
    let target_log = middle_log_lum + base_diff * contrast + detail_diff * detail;
    let delta_log = (target_log - log_lum).clamp(-3.0, 3.0);
    delta_log.exp2()
}

/// Control points `(scene_ev100, display_compensation_stops)` for `ExposureMode::Standard`:
/// keeps daytime scenes crisp around photographic 18% grey (`log2(0.18) ≈ -2.47` stops in Bevy's
/// compensation units, where `0` puts the metered average at `1.0`) while letting very dim night
/// scenes (EV <= 4) stay naturally darker (~1.2 stops) so night looks like night without any
/// sun-schedule anchoring or camera enclosure raycasts.
#[must_use]
pub fn standard_compensation_points(compensation_stops: f32) -> [(f32, f32); 5] {
    // Bevy's `target_ev100 = avg_ev100 - 3 - log2(1.2) - compensation`.
    // Putting average scene luminance at 0.18 linear means compensation = log2(0.18) ≈ -2.4739.
    const MID_GREY_LOG2: f32 = -2.473_931; // tunables: const (log2(0.18), photographic 18% grey)
    let day = MID_GREY_LOG2 + compensation_stops;
    [
        (-4.0, day - 2.60),
        (2.0, day - 2.20),
        (6.0, day - 1.50),
        (10.0, day - 0.45),
        (18.0, day - 0.15),
    ]
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn neutral_settings_are_an_exact_identity() {
        let mid = 0.18_f32.log2();
        for log_lum in [-6.0_f32, -2.5, 0.0, 2.5, 5.0] {
            for base in [-4.0_f32, -2.5, 1.0, 4.0] {
                let g = local_exposure_gain(log_lum, base, mid, 1.0, 1.0, 1.0);
                assert!((g - 1.0).abs() < 1e-6, "log={log_lum} base={base} gave gain {g}");
            }
        }
    }

    #[test]
    fn doorway_highlights_compress_while_midtones_stay_put() {
        let mid = 0.18_f32.log2(); // ~ -2.47
        // Pixel right at middle grey: unchanged.
        let at_mid = local_exposure_gain(mid, mid, mid, 0.65, 0.90, 1.0);
        assert!((at_mid - 1.0).abs() < 1e-5);

        // Bright sunlit street (+5 stops above middle grey) compresses by (1 - 0.65) * 5 = 1.75 stops.
        let bright_gain = local_exposure_gain(mid + 5.0, mid + 5.0, mid, 0.65, 0.90, 1.0);
        let expected = (-1.75_f32).exp2();
        assert!((bright_gain - expected).abs() < 1e-4, "expected {expected}, got {bright_gain}");

        // Deep shadow (-3 stops below middle grey) lifts gently by (1 - 0.90) * 3 = 0.30 stops.
        let shadow_gain = local_exposure_gain(mid - 3.0, mid - 3.0, mid, 0.65, 0.90, 1.0);
        let expected_s = 0.30_f32.exp2();
        assert!((shadow_gain - expected_s).abs() < 1e-4, "expected {expected_s}, got {shadow_gain}");
    }

    #[test]
    fn bilateral_z_clamps_to_unit_interval() {
        assert_eq!(bilateral_z(LOG_LUM_MIN - 5.0), 0.0);
        assert_eq!(bilateral_z(LOG_LUM_MIN), 0.0);
        assert_eq!(bilateral_z(LOG_LUM_MAX), 1.0);
        assert_eq!(bilateral_z(LOG_LUM_MAX + 5.0), 1.0);
        assert!((bilateral_z(f32::midpoint(LOG_LUM_MIN, LOG_LUM_MAX)) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn standard_compensation_curve_is_monotone_and_respects_bias() {
        let base = standard_compensation_points(0.0);
        let plus_one = standard_compensation_points(1.0);
        for w in base.windows(2) {
            assert!(w[1].0 > w[0].0, "EV100 knots strictly increasing");
            assert!(w[1].1 >= w[0].1, "night compensation <= day compensation");
        }
        for (a, b) in base.iter().zip(plus_one.iter()) {
            assert!(((b.1 - a.1) - 1.0).abs() < 1e-5, "+1 stop shifts curve by +1");
        }
    }
}
