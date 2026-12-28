//! `density2` (CL-2a) against goldens from an independent Python port of cloudscape's GLSL
//! (`index.html` :247, :392-437, :1124-1129, `octW` :1745; scratchpad `golden2.py`, double
//! precision, so the tolerance is f32's).
#![allow(clippy::many_single_char_names, clippy::type_complexity, clippy::float_cmp, reason = "golden tables with the formulas' names")]

use crate::density::{combine_density_shaped, erode_density_shaped, WeatherSample};
use crate::density2::{footprint_lods, lod_base, lod_offsets, cloud_base, cloud_detail, cloud_profile, curl_scale, density_unit, erode_octave, octave_weights, sharpen, Shape2, Texels};
use crate::scroll::{snap_tile, CloudScroll, SCROLL_PERIOD};

const EPS: f32 = 2e-6;

fn close(a: f32, b: f64, what: &str) {
    #[allow(clippy::cast_possible_truncation)]
    let b = b as f32;
    assert!((a - b).abs() <= EPS, "{what}: {a} vs golden {b}");
}

/// The cloudscape defaults (SCHEMA :83-102, km x 1000), as the tunables declare them.
pub(crate) fn defaults() -> Shape2 {
    Shape2 {
        shape_tile_m: 2_048.0,
        mid_tile_m: 1_820.0,
        mid_amount: 0.11,
        fine_tile_m: 420.0,
        fine_amount: 0.78,
        erosion: 0.45,
        roughness: 1.0,
        lean_m: 600.0,
        top_narrow: 0.5,
        sharpness: 1.0,
        extinction_per_m: 0.008_55,
        field_tile_m: 45_000.0,
        curl_tile_m: 2_341.0,
        curl_m: 180.0,
        shadow_softness: 0.35,
        shadow_steps: 20,
        mip_bias: 0.0,
        genus: crate::GenusTable::default(),
    }
}

#[test]
fn profile_lerps_the_three_genera() {
    let golden: [(f32, [f64; 4]); 5] = [
        (0.0, [0.0, 0.07, 0.12, 0.25]),
        (0.25, [0.0, 0.095, 0.235, 0.4]),
        (0.5, [0.0, 0.12, 0.35, 0.55]),
        (0.8, [0.0, 0.108, 0.47, 0.82]),
        (1.0, [0.0, 0.1, 0.55, 1.0]),
    ];
    for (kind, g) in golden {
        let p = cloud_profile(kind);
        for i in 0..4 {
            close(p[i], g[i], &format!("profile({kind})[{i}]"));
        }
    }
}

#[test]
fn base_carves_full_dynamic_range_and_respects_bounds() {
    // Low Perlin + low Worley produces true zero holes at mid coverage (unlike the old collapsed `[0.68, 0.94]` range).
    let hole = [0.40, 0.30, 0.30, 0.30];
    assert_eq!(cloud_base(hole, 0.3, 1.0, 0.5, 0.5), 0.0, "3-D noise carves gaps at mid coverage");
    // Coverage 1 closes the deck cleanly even where noise dips low (no holes in Foggy/Blizzard).
    assert!(cloud_base(hole, 0.3, 1.0, 1.0, 1.0) > 0.35, "coverage 1 closes the deck");
    // Strong Perlin-Worley billow core produces dense cloud in the middle of the profile.
    let core = [0.85, 0.65, 0.55, 0.45];
    let mid = cloud_base(core, 0.3, 1.0, 0.6, 0.5);
    assert!(mid > 0.35 && mid < 0.6, "billow core density: {mid}");
    // Stratus profile ends at h = 0.25; zero above.
    assert_eq!(cloud_base(core, 0.5, 0.0, 0.7, 0.5), 0.0, "above stratus profile");
    assert_eq!(cloud_base(core, 0.2, 1.0, 0.000_5, 0.5), 0.0, "negligible coverage");
    assert!(cloud_base(core, -0.01, 1.0, 1.0, 0.5) == 0.0 && cloud_base(core, 1.01, 1.0, 1.0, 0.5) == 0.0, "outside the layer");
}

#[test]
fn coverage_narrows_to_the_top() {
    let n = [0.85, 0.65, 0.55, 0.45];
    let narrowed = cloud_base(n, 0.6, 1.0, 0.9, 0.5);
    let extruded = cloud_base(n, 0.6, 1.0, 0.9, 1.0);
    let clamped = cloud_base(n, 0.6, 1.0, 0.9, 2.0);
    assert!(narrowed > 0.0 && narrowed < extruded, "domes: less coverage near the top ({narrowed} vs {extruded})");
    assert_eq!(clamped.to_bits(), extruded.to_bits(), "top_narrow > 1 clamps to 1 (never widens)");
}

#[test]
fn octave_weights_from_roughness() {
    let golden: [(f32, [f64; 3]); 3] = [
        (0.0, [0.852_878_464_818_763_4, 0.127_931_769_722_814_5, 0.019_189_765_458_422_176]),
        (0.5, [0.524_762_217_120_367_4, 0.301_738_274_844_211_23, 0.173_499_508_035_421_44]),
        (1.0, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
    ];
    for (r, g) in golden {
        let w = octave_weights(r);
        for i in 0..3 {
            close(w[i], g[i], &format!("octW({r})[{i}]"));
        }
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6, "normalised");
    }
}

#[test]
fn erode_octave_matches_cloudscape() {
    let golden: [(f32, [f32; 3], f32, f32, f32, f32, f64); 3] = [
        (0.6, [0.3, 0.5, 0.7], 0.05, 0.45, 0.11, 1.0, 0.589_848_756_729_043_8),
        (0.4, [0.8, 0.2, 0.6], 0.5, 0.45, 0.78, 1.0, 0.282_468_309_016_981_6),
        (0.9, [0.1, 0.9, 0.4], 0.1, 1.0, 1.0, 0.3, 0.751_685_866_260_676_7),
    ];
    for (b, rgb, h, er, amt, r, g) in golden {
        close(erode_octave(b, rgb, octave_weights(r), h, er, amt), g, &format!("erode({b}, {rgb:?}, h {h})"));
    }
}

#[test]
fn detail_runs_two_stages_and_skips_the_fine_fetch() {
    let s = defaults();
    let golden: [(f32, [f32; 3], [f32; 3], f32, f64); 3] = [
        (0.5, [0.3, 0.5, 0.7], [0.6, 0.4, 0.2], 0.4, 0.350_533_247_924_125_66),
        (0.05, [0.9, 0.9, 0.9], [0.1, 0.1, 0.1], 0.9, 0.0),
        (0.7, [0.2, 0.6, 0.3], [0.5, 0.5, 0.9], 0.08, 0.632_048_754_081_394_4),
    ];
    for (b, mid, fine, h, g) in golden {
        close(cloud_detail(b, mid, || fine, h, &s), g, &format!("detail({b}, h {h})"));
    }
    let fetched = std::cell::Cell::new(false);
    // The mid stage's threshold is 0.1 · 0.45 · 0.11 ≈ 0.005 at the top (m = 1 − n): it eats 0.004.
    let d = cloud_detail(0.004, [0.9; 3], || {
        fetched.set(true);
        [0.1; 3]
    }, 0.9, &s);
    assert!(d == 0.0 && !fetched.get(), "the mid stage ate it: no fine fetch");
}

#[test]
fn sharpness_stays_soft_volumetric() {
    assert!(sharpen(0.37, 0.0).to_bits() == 0.37f32.to_bits(), "sharpness 0 is the identity");
    assert_eq!(sharpen(0.015, 1.0), 0.0, "faint 2% fringe trimmed at s=1");
    // Even at s=1.0, d=0.12 stays soft volumetric instead of snapping to 1.0 (old binary wall snapped at 0.08).
    let mid = sharpen(0.12, 1.0);
    assert!(mid > 0.4 && mid < 0.6, "soft gradient at d=0.12, s=1: {mid}");
    assert_eq!(sharpen(0.25, 1.0), 1.0, "dense core reaches 1");
    assert!(sharpen(0.2, 0.5) > 0.25 && sharpen(0.2, 0.5) < 0.4, "gentle contrast at default s=0.5");
}

#[test]
fn curl_fades_with_height() {
    close(curl_scale(180.0, 0.0), 180.0, "base");
    assert!((curl_scale(180.0, 1.0) - 54.0).abs() < 1e-4, "top: 30 %");
    assert!((curl_scale(180.0, 2.0) - 54.0).abs() < 1e-4, "clamped");
}

/// The v1 path (no v2, or a storm sample on v2) is today's twin, bit for bit.
#[test]
fn flag_off_is_todays_twin_bit_for_bit() {
    let t = Texels { shape: [0.7, 0.45, 0.3, 0.2], detail: [0.35, 0.0, 0.0, 0.0], mid: [0.5; 3], fine: [0.5; 3] };
    let today = |w: &WeatherSample, h: f32, detailed: bool| {
        if (w.coverage <= 0.0 && w.anvil <= 0.0) || !(0.0..=1.0).contains(&h) {
            return 0.0;
        }
        let mut d = combine_density_shaped(t.shape[0], t.shape[1], h, w.kind, w.coverage, w.storm, w.anvil);
        if d <= 0.0 {
            return 0.0;
        }
        if detailed {
            d = erode_density_shaped(d, t.detail[0], h, 0.4, w.storm);
        }
        d.clamp(0.0, 1.0)
    };
    let s = defaults();
    let calm = WeatherSample { coverage: 0.8, kind: 0.6, wetness: 0.0, storm: 0.0, anvil: 0.0 };
    let storm = WeatherSample { coverage: 0.9, kind: 0.9, wetness: 0.5, storm: 0.7, anvil: 0.4 };
    let mut nonzero = 0;
    for i in 0..=40u8 {
        let h = f32::from(i) / 40.0;
        for detailed in [false, true] {
            let a = today(&calm, h, detailed);
            nonzero += usize::from(a > 0.0);
            assert_eq!(density_unit(None, &t, h, &calm, 0.4, detailed).to_bits(), a.to_bits(), "v1 calm h {h}");
            let b = today(&storm, h, detailed);
            assert_eq!(density_unit(None, &t, h, &storm, 0.4, detailed).to_bits(), b.to_bits(), "v1 storm h {h}");
            assert_eq!(density_unit(Some(&s), &t, h, &storm, 0.4, detailed).to_bits(), b.to_bits(), "v2 storm keeps S3, h {h}");
        }
    }
    assert!(nonzero > 10, "the probe crosses cloud");
    let v2 = density_unit(Some(&s), &t, 0.3, &calm, 0.4, true);
    let base = cloud_base(t.shape, 0.3, calm.kind, calm.coverage, s.top_narrow);
    let want = cloud_detail(base, t.mid, || t.fine, 0.3, &s);
    assert!((v2 - want).abs() < 1e-5, "v2 calm = base + two-stage detail ({v2} vs {want})");
}

#[test]
fn tiles_snap_to_divisors_of_the_period() {
    for (t, n) in [(2_048.0, 8.0), (1_820.0, 9.0), (420.0, 39.0), (2_341.0, 7.0), (16_384.0, 1.0), (40_000.0, 1.0)] {
        #[allow(clippy::cast_possible_truncation)]
        let want = (SCROLL_PERIOD / n) as f32;
        assert_eq!(snap_tile(t).to_bits(), want.to_bits(), "{t} m -> 16384/{n}");
    }
    let s = defaults().snapped();
    assert!((s.mid_tile_m - 1_820.444).abs() < 0.01 && (s.fine_tile_m - 420.103).abs() < 0.01);
}

#[test]
fn v2_offsets_follow_the_wind_and_the_origin_phase() {
    let s = defaults().snapped();
    let mut scroll = CloudScroll::default();
    let a = scroll.offsets2([0.0, 0.0], &s);
    // A whole period of origin shift leaves every phase unchanged (16 384 / n tiles).
    let b = scroll.offsets2([SCROLL_PERIOD, -2.0 * SCROLL_PERIOD], &s);
    for (x, y) in [(a.shape, b.shape), (a.mid, b.mid), (a.fine, b.fine), (a.curl, b.curl)] {
        assert!((x - y).abs().max_element() < 1e-4 || (x - y).abs().max_element() > 0.9999, "{x} vs {y}");
    }
    // The mid octave's decorrelation offset is folded in: 17 300 m on x, -9 700 m on z, 5 100 m up.
    let t = f64::from(s.mid_tile_m);
    #[allow(clippy::cast_possible_truncation)]
    let want = ((17_300.0 / t).rem_euclid(1.0) as f32, (-9_700.0 / t).rem_euclid(1.0) as f32, (5_100.0 / t).rem_euclid(1.0) as f32);
    assert!((a.mid.x - want.0).abs() < 1e-5 && (a.mid.y - want.1).abs() < 1e-5 && (a.mid_y - want.2).abs() < 1e-5, "{a:?}");
    // The wind moves the field: sampling at the origin after 100 m of travel reads 100 m upwind.
    scroll.advance(glam::Vec2::new(10.0, 0.0), 0.35, 10.0, s.shape_tile_m);
    let c = scroll.offsets2([0.0, 0.0], &s);
    #[allow(clippy::cast_possible_truncation)]
    let moved = (-100.0 / f64::from(s.fine_tile_m)).rem_euclid(1.0) as f32;
    assert!((c.fine.x - moved).abs() < 1e-5 && c.fine.y.abs() < 1e-6, "{c:?}");
    // Floating-origin invariance for `field` and `field2` at any non-divisor `field_tile_m` (e.g. 24 km).
    let s24 = Shape2 { field_tile_m: 24_000.0, ..s };
    let world_p = glam::Vec2::new(1_234.5, -6_789.25);
    let shift = glam::Vec2::new(256.0, -512.0);
    let o0 = scroll.offsets2([0.0, 0.0], &s24);
    let o1 = scroll.offsets2([f64::from(shift.x), f64::from(shift.y)], &s24);
    let uv0 = (world_p / s24.field_tile_m + o0.field).rem_euclid(glam::Vec2::ONE);
    let uv1 = ((world_p - shift) / s24.field_tile_m + o1.field).rem_euclid(glam::Vec2::ONE);
    let uv2_0 = (glam::Vec2::new(world_p.y, world_p.x) / s24.field_tile_m + o0.field2).rem_euclid(glam::Vec2::ONE);
    let uv2_1 = (glam::Vec2::new(world_p.y - shift.y, world_p.x - shift.x) / s24.field_tile_m + o1.field2).rem_euclid(glam::Vec2::ONE);
    assert!((uv0 - uv1).abs().max_element() < 1e-5, "field origin-invariant: {uv0} vs {uv1}");
    assert!((uv2_0 - uv2_1).abs().max_element() < 1e-5, "field2 origin-invariant: {uv2_0} vs {uv2_1}");
}

#[test]
fn v2_extinction_keeps_the_looks_ratio() {
    let s = defaults();
    close(s.extinction(0.015, 0.015), 0.008_55, "default look");
    close(s.extinction(0.03, 0.015), 0.0171, "a look twice as thick");
}

/// CL-3: the footprint mips are cloudscape's `lodS = clamp(log2(t) + log2(pix · 128 / shape) − s,
/// 0, 5)` and `clamp(log2(t · pix) − s + log2(64 / tile), 0, 5)`, km or m alike.
#[test]
fn footprint_lods_match_cloudscape() {
    let s = defaults().snapped();
    let pix = 2.0 * (0.5f64).tan() / 720.0; // a 57° vertical FOV over 720 traced rows
    for t in [50.0f64, 900.0, 8_000.0, 40_000.0] {
        let want = [
            (t.log2() + (pix * 128.0 / f64::from(s.shape_tile_m)).log2() - 1.0).clamp(0.0, 5.0),
            ((t * pix).log2() - 1.0 + (64.0 / f64::from(s.mid_tile_m)).log2()).clamp(0.0, 5.0),
            ((t * pix).log2() - 1.0 + (64.0 / f64::from(s.fine_tile_m)).log2()).clamp(0.0, 5.0),
        ];
        #[allow(clippy::cast_possible_truncation)]
        let got = footprint_lods(t as f32, lod_base(pix as f32, &s), lod_offsets(&s));
        for i in 0..3 {
            assert!((f64::from(got[i]) - want[i]).abs() < 1e-4, "t {t} lod[{i}] {} vs {}", got[i], want[i]);
        }
    }
    let near = footprint_lods(10.0, lod_base(0.001, &s), lod_offsets(&s));
    assert!(near == [0.0; 3], "near: full detail");
    let biased = Shape2 { mip_bias: 1.0, ..s };
    let (a, b) = (footprint_lods(20_000.0, lod_base(0.001, &s), lod_offsets(&s)), footprint_lods(20_000.0, lod_base(0.001, &biased), lod_offsets(&s)));
    assert!((b[2] - a[2] - 1.0).abs() < 1e-5 || b[2] == 5.0, "the bias adds a level");
}

#[test]
fn weather_v2_covers_clear_through_overcast() {
    use crate::density2::{weather_v2, weather_v2_evolved};
    assert_eq!(weather_v2(0.0, 0.5, [0.95, 0.5]).0, 0.0, "zero coverage never leaks cloud even at high field");
    assert_eq!(weather_v2_evolved(0.0, 0.5, [0.95, 0.5], 0.95, 1.0).0, 0.0, "evolved zero coverage never leaks");
    let (clear_peak, _) = weather_v2(0.15, 0.5625, [0.72, 0.5]);
    assert!(clear_peak > 0.05 && clear_peak < 0.5, "Clear spawns scattered cumulus at field peaks: {clear_peak}");
    let (c, k) = weather_v2(0.51, 1.0, [0.6, 0.4]);
    assert!(c > 0.7 && c < 1.0 && (k - 0.93).abs() < 1e-5, "{c} {k}");
    assert!((weather_v2(1.0, 0.0, [0.25, 0.5]).0 - 1.0).abs() < 1e-6, "full coverage closes the low field");
}
