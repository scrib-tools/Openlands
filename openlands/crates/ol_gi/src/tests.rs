#![allow(clippy::float_cmp, clippy::cast_precision_loss)] // exact values by design (0, clamps, bit-exact round trips); small texel counts

use super::*;
use glam::{UVec2, Vec2};

#[test]
fn grid_index_round_trips() {
    let grid = GiSettings::default().grid();
    assert_eq!(grid.probe_count(), 16 * 8 * 16);
    for i in 0..grid.probe_count() {
        assert_eq!(grid.index(grid.coord(i)), i);
    }
    assert_eq!(grid.coord(17), UVec3::new(1, 1, 0));
    assert_eq!(grid.coord(16 * 8), UVec3::new(0, 0, 1));
}

#[test]
fn probes_sit_at_cell_centres() {
    let grid = GridDesc { dims: UVec3::new(4, 2, 2), spacing: 1.0 };
    assert_eq!(grid.extent(), Vec3::new(4.0, 2.0, 2.0));
    assert_eq!(grid.probe_offset(UVec3::ZERO), Vec3::new(-1.5, -0.5, -0.5));
    assert_eq!(grid.probe_offset(UVec3::new(3, 1, 1)), Vec3::new(1.5, 0.5, 0.5));
}

#[test]
fn fibonacci_directions_are_unit_and_balanced() {
    let dirs = fibonacci_sphere(64);
    assert_eq!(dirs.len(), 64);
    for d in &dirs {
        assert!((d.length() - 1.0).abs() < 1e-5, "{d}");
    }
    // Well distributed: the mean is near zero and every axis has samples facing it.
    let mean = dirs.iter().copied().sum::<Vec3>() / 64.0;
    assert!(mean.length() < 0.05, "{mean}");
    for axis in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
        assert!(dirs.iter().filter(|d| d.dot(axis) > 0.5).count() >= 10, "{axis}");
    }
}

#[test]
fn frame_rotations_are_orthonormal_and_differ() {
    let r0 = frame_rotation(0);
    let r1 = frame_rotation(1);
    for r in [r0, r1] {
        assert!((r.determinant() - 1.0).abs() < 1e-4);
        assert!((r * r.transpose()).abs_diff_eq(Mat3::IDENTITY, 1e-4));
    }
    assert!(!r0.abs_diff_eq(r1, 1e-3));
    assert_eq!(frame_rotation(7), frame_rotation(7));
}

#[test]
fn frame_window_covers_the_grid_round_robin() {
    assert_eq!(frame_window(0, 512, 2048), (0, 512));
    assert_eq!(frame_window(3, 512, 2048), (1536, 512));
    assert_eq!(frame_window(4, 512, 2048), (0, 512));
    assert_eq!(frame_window(1, 512, 100), (0, 100));
    assert_eq!(frame_window(2, 300, 1000), (600, 300));
    assert_eq!(frame_window(5, 1, 0), (0, 0));
}

#[test]
fn octahedral_encode_decode_round_trips() {
    for d in fibonacci_sphere(500).into_iter().chain([Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z]) {
        let p = oct_encode(d);
        assert!(p.abs().max_element() <= 1.0 + 1e-6, "{p}");
        let back = oct_decode(p);
        assert!((back - d).length() < 1e-5, "{d} -> {p} -> {back}");
    }
    // The poles and the fold: +z at the centre, -z at the corners.
    assert_eq!(oct_encode(Vec3::Z), Vec2::ZERO);
    assert_eq!(oct_encode(Vec3::NEG_Z), Vec2::ONE);
    assert!((oct_decode(Vec2::new(-1.0, 1.0)) - Vec3::NEG_Z).length() < 1e-6);
    // Texel centres decode to unit vectors that encode back into their own texel.
    for inner in [IRRADIANCE_TEXELS, VISIBILITY_TEXELS] {
        for y in 0..inner {
            for x in 0..inner {
                let d = oct_texel_dir(UVec2::new(x, y), inner);
                assert!((d.length() - 1.0).abs() < 1e-5);
                let t = ((oct_encode(d) * 0.5 + 0.5) * inner as f32).floor().as_uvec2();
                assert_eq!(t, UVec2::new(x, y));
            }
        }
    }
}

#[test]
fn atlas_tiles_round_trip_and_fit() {
    let dims = UVec3::new(16, 8, 16);
    let irr = AtlasLayout::irradiance(dims);
    let vis = AtlasLayout::visibility(dims);
    assert_eq!((irr.tile_size(), vis.tile_size()), (8, 16));
    assert_eq!(irr.tiles(), UVec2::new(128, 16));
    assert_eq!(irr.size(), UVec2::new(1024, 128));
    assert_eq!(vis.size(), UVec2::new(2048, 256));
    let grid = GridDesc { dims, spacing: 1.0 };
    let mut seen = std::collections::HashSet::new();
    for i in 0..grid.probe_count() {
        let c = grid.coord(i);
        let tile = irr.tile(c);
        assert!(tile.x < irr.tiles().x && tile.y < irr.tiles().y);
        assert_eq!(irr.probe(tile), c);
        assert!(seen.insert(tile));
    }
    assert_eq!(irr.tile(UVec3::new(3, 2, 5)), UVec2::new(35, 5));
    assert_eq!(irr.texel(UVec3::new(3, 2, 5), UVec2::new(1, 1)), UVec2::new(281, 41));
    // The interior of a tile maps to texels 1..=inner of it: oct (-1, -1) is the interior's
    // corner, (1, 1) the far corner.
    let c = UVec3::new(1, 0, 0);
    assert_eq!(irr.uv(c, Vec2::splat(-1.0)) * irr.size().as_vec2(), Vec2::new(9.0, 1.0));
    assert_eq!(irr.uv(c, Vec2::ONE) * irr.size().as_vec2(), Vec2::new(15.0, 7.0));
}

#[test]
fn border_texels_repeat_the_octahedral_wrap() {
    let n = IRRADIANCE_TEXELS; // tile 8x8, interior 1..=6
    assert_eq!(border_source(UVec2::new(3, 3), n), None);
    assert_eq!(border_source(UVec2::new(1, 6), n), None);
    // Edges: the row/column inside, mirrored.
    assert_eq!(border_source(UVec2::new(1, 0), n), Some(UVec2::new(6, 1)));
    assert_eq!(border_source(UVec2::new(2, 0), n), Some(UVec2::new(5, 1)));
    assert_eq!(border_source(UVec2::new(2, 7), n), Some(UVec2::new(5, 6)));
    assert_eq!(border_source(UVec2::new(0, 2), n), Some(UVec2::new(1, 5)));
    assert_eq!(border_source(UVec2::new(7, 6), n), Some(UVec2::new(6, 1)));
    // Corners: the opposite interior corner.
    assert_eq!(border_source(UVec2::new(0, 0), n), Some(UVec2::new(6, 6)));
    assert_eq!(border_source(UVec2::new(7, 0), n), Some(UVec2::new(1, 6)));
    assert_eq!(border_source(UVec2::new(0, 7), n), Some(UVec2::new(6, 1)));
    assert_eq!(border_source(UVec2::new(7, 7), n), Some(UVec2::new(1, 1)));
    // Every border texel has an interior source; the 28 border texels of an 8x8 tile.
    let mut border = 0;
    for y in 0..n + 2 {
        for x in 0..n + 2 {
            if let Some(s) = border_source(UVec2::new(x, y), n) {
                assert!((1..=n).contains(&s.x) && (1..=n).contains(&s.y));
                border += 1;
            }
        }
    }
    assert_eq!(border, 28);
    // Geometrically: an edge border texel's direction is next to its source's (the wrap).
    let v = VISIBILITY_TEXELS;
    for x in 1..=v {
        let src = border_source(UVec2::new(x, 0), v).unwrap_or(UVec2::ZERO);
        let outside = oct_decode(Vec2::new((x as f32 - 0.5) / v as f32 * 2.0 - 1.0, -1.0 - 1.0 / v as f32).clamp(Vec2::NEG_ONE, Vec2::ONE));
        let inside = oct_texel_dir(src - 1, v);
        assert!(outside.dot(inside) > 0.95, "{x}: {outside} vs {inside}");
    }
}

#[test]
fn chebyshev_weights_known_distances() {
    // Nearer than the mean: fully visible.
    assert_eq!(chebyshev(2.0, 4.0, 1.0), 1.0);
    assert_eq!(chebyshev(2.0, 4.0, 2.0), 1.0);
    // mean 2, mean square 4.5 -> variance 0.5; at d = 3: 0.5 / (0.5 + 1) = 1/3, cubed.
    assert!((chebyshev(2.0, 4.5, 3.0) - 1.0 / 27.0).abs() < 1e-6);
    // Zero variance behind the mean: occluded.
    assert_eq!(chebyshev(1.0, 1.0, 1.5), 0.0);
    // Falls off with distance.
    assert!(chebyshev(2.0, 4.5, 2.5) > chebyshev(2.0, 4.5, 4.0));
    assert!((max_ray_distance(1.0) - 1.5 * 3f32.sqrt()).abs() < 1e-6);
    assert!((self_shadow_bias(2.0) - 0.45).abs() < 1e-6);
}

#[test]
fn irradiance_texels_are_cosine_weighted_means() {
    let samples: Vec<(Vec3, Vec3)> = fibonacci_sphere(64).into_iter().map(|d| (d, Vec3::splat(2.0))).collect();
    for dir in [Vec3::X, Vec3::NEG_Y, oct_texel_dir(UVec2::new(2, 3), IRRADIANCE_TEXELS)] {
        assert!((irradiance_texel(dir, &samples) - Vec3::splat(2.0)).abs().max_element() < 1e-5);
    }
    // Light from above only: texels facing down see nothing.
    let one_sided = [(Vec3::Y, Vec3::ONE), (Vec3::NEG_Y, Vec3::ZERO)];
    assert_eq!(irradiance_texel(Vec3::Y, &one_sided), Vec3::ONE);
    assert_eq!(irradiance_texel(Vec3::NEG_Y, &one_sided), Vec3::ZERO);
    assert_eq!(irradiance_texel(Vec3::X, &one_sided), Vec3::ZERO);
    // Visibility texels use a much sharper lobe (cos^36 vs cos).
    let (cos, sharp) = texel_weights(Vec3::Y, Vec3::new(0.0, 0.9, 0.436).normalize());
    assert!(sharp < cos * 0.05);
}

#[test]
fn blend_is_the_hysteresis_mix() {
    let (new, old) = (Vec3::ONE, Vec3::ZERO);
    assert_eq!(hysteresis_blend(new, old, 0.0), new);
    assert_eq!(hysteresis_blend(new, old, 1.0), old);
    assert!((hysteresis_blend(new, old, 0.95) - Vec3::splat(0.05)).abs().max_element() < 1e-6);
}

#[test]
fn rays_are_clamped_to_the_workgroup() {
    let s = GiSettings { rays: 500, ..GiSettings::default() };
    assert_eq!(s.rays(), MAX_RAYS);
    assert_eq!(GiSettings { rays: 0, ..s }.rays(), 1);
}

/// Bevy's `getDistanceAttenuation` evaluated by hand in f64 (`pbr_lighting.wesl`).
fn bevy_attenuation(d: f64, range: f64) -> f64 {
    let d2 = d * d;
    let factor = d2 / (range * range);
    let smooth = (1.0 - factor * factor).clamp(0.0, 1.0);
    smooth * smooth / d2.max(0.0001)
}

#[test]
fn attenuation_matches_bevy() {
    // d = 2, range 4: factor 1/4, smooth 15/16, (15/16)^2 / 4.
    assert!((distance_attenuation(4.0, 1.0 / 16.0) - 0.219_726_56).abs() < 1e-5);
    for (d, range) in [(0.5f32, 4.0f32), (1.0, 4.0), (3.5, 4.0), (6.0, 10.0), (0.001, 2.0)] {
        let got = distance_attenuation(d * d, 1.0 / (range * range));
        let want = bevy_attenuation(f64::from(d), f64::from(range));
        #[allow(clippy::cast_possible_truncation)]
        let want = want as f32;
        assert!((got - want).abs() <= 1e-5 * want.max(1.0), "d {d} range {range}: {got} vs {want}");
    }
    assert_eq!(distance_attenuation(16.0, 1.0 / 16.0), 0.0);
    assert_eq!(distance_attenuation(25.0, 1.0 / 16.0), 0.0);
}

#[test]
fn spot_cone_matches_bevy() {
    let (scale, offset) = spot_scale_offset(0.0, 60f32.to_radians());
    assert!((scale - 2.0).abs() < 1e-5 && (offset + 1.0).abs() < 1e-5);
    assert!((spot_attenuation(1.0, scale, offset) - 1.0).abs() < 1e-6);
    assert!(spot_attenuation(0.5, scale, offset) < 1e-6);
    assert_eq!(spot_attenuation(0.3, scale, offset), 0.0);
    let a = 3f32.sqrt() - 1.0; // cos 30 deg x 2 - 1
    assert!((spot_attenuation(30f32.to_radians().cos(), scale, offset) - a * a).abs() < 1e-5);
}

#[test]
fn lights_use_bevy_units() {
    let pi = std::f32::consts::PI;
    let light = GiLight::point(Vec3::ZERO, Vec3::ONE, 4.0 * pi * 10.0, 4.0, 0.25);
    assert!((light.color_intensity - Vec3::splat(10.0)).abs().max_element() < 1e-4);
    // A floor 2 m below, facing up: 10 cd x 1 (NdotL) x Bevy's attenuation at 2 m.
    let e = light.irradiance(Vec3::new(0.0, -2.0, 0.0), Vec3::Y);
    assert!((e.x - 10.0 * 0.219_726_56).abs() < 1e-4);
    assert_eq!(light.irradiance(Vec3::new(0.0, -2.0, 0.0), Vec3::NEG_Y), Vec3::ZERO);
    assert_eq!(light.irradiance(Vec3::new(0.0, -5.0, 0.0), Vec3::Y), Vec3::ZERO);
    // A spot pointing down lights below, not beside.
    let spot = light.with_spot(Vec3::NEG_Y, 0.0, 30f32.to_radians());
    assert!(spot.irradiance(Vec3::new(0.0, -2.0, 0.0), Vec3::Y).x > 0.0);
    assert_eq!(spot.irradiance(Vec3::new(2.0, 0.0, 0.0), Vec3::NEG_X), Vec3::ZERO);
    let words = spot.to_gpu();
    assert_eq!(words[7], FLAG_SPOT);
    assert_eq!(f32::from_bits(words[3]), 1.0 / 16.0);
    assert_eq!(f32::from_bits(words[13]), 0.25);
}

#[test]
fn keeps_the_nearest_lights_that_reach_the_volume() {
    let light = |x: f32, range: f32| GiLight::point(Vec3::new(x, 0.0, 0.0), Vec3::ONE, 100.0, range, 0.0);
    let (min, max) = (Vec3::splat(-1.0), Vec3::splat(1.0));
    let mut lights = vec![light(5.0, 3.0), light(0.5, 1.0), light(3.0, 3.0), light(-0.2, 1.0), light(10.0, 3.0)];
    select_nearest(&mut lights, min, max, 2);
    let xs: Vec<f32> = lights.iter().map(|l| l.position.x).collect();
    assert_eq!(xs, vec![-0.2, 0.5]);
    let mut lights = vec![light(5.0, 3.0), light(0.5, 1.0), light(3.0, 3.0), light(10.0, 3.0)];
    select_nearest(&mut lights, min, max, 64);
    let xs: Vec<f32> = lights.iter().map(|l| l.position.x).collect();
    assert_eq!(xs, vec![0.5, 3.0], "x 5 is 4 m from the box (range 3), x 10 further");
    assert_eq!(box_distance(Vec3::new(3.0, 0.0, 0.0), min, max), 2.0);
    assert_eq!(box_distance(Vec3::ZERO, min, max), 0.0);
}

#[test]
fn tracker_flags_moves_power_changes_and_removals() {
    let mut t = LightTracker::default();
    t.begin_frame();
    assert!(t.observe(1u32, Vec3::ZERO, 100.0, 4.0), "new");
    assert!(t.observe(2u32, Vec3::X, 100.0, 4.0));
    assert!(t.end_frame().is_empty());
    t.begin_frame();
    assert!(!t.observe(1, Vec3::new(0.03, 0.0, 0.0), 105.0, 4.0), "3 cm, +5%: same");
    assert!(t.end_frame().len() == 1, "light 2 gone");
    t.begin_frame();
    assert!(t.observe(1, Vec3::new(0.1, 0.0, 0.0), 105.0, 4.0), "moved 7 cm");
    t.end_frame();
    t.begin_frame();
    assert!(t.observe(1, Vec3::new(0.1, 0.0, 0.0), 130.0, 4.0), "+24%");
    assert!(t.end_frame().is_empty());
    assert_eq!(t.len(), 1);
    t.begin_frame();
    let gone = t.end_frame();
    assert_eq!(gone.len(), 1);
    assert!(gone[0].changed && gone[0].color_intensity == Vec3::ZERO && gone[0].range == 4.0);
    assert!(t.is_empty());
}

#[test]
fn changed_lights_lower_hysteresis_in_their_range() {
    let mut light = GiLight::point(Vec3::ZERO, Vec3::ONE, 100.0, 4.0, 0.0);
    let near = Vec3::new(3.0, 0.0, 0.0);
    let far = Vec3::new(5.0, 0.0, 0.0);
    assert_eq!(probe_hysteresis(near, &[light], 0.95, 0.8), 0.95, "unchanged");
    light.changed = true;
    assert_eq!(probe_hysteresis(near, &[light], 0.95, 0.8), 0.8);
    assert_eq!(probe_hysteresis(far, &[light], 0.95, 0.8), 0.95);
    assert_eq!(probe_hysteresis(near, &[light], 0.5, 0.8), 0.5, "never raises it");
    assert_eq!(probe_hysteresis(near, &[], 0.95, 0.8), 0.95);
}

#[test]
fn sky_visibility_texel_and_history_encoding() {
    let dirs = fibonacci_sphere(64);
    let all_sky: Vec<(Vec3, bool)> = dirs.iter().map(|&d| (d, true)).collect();
    let closed_room: Vec<(Vec3, bool)> = dirs.iter().map(|&d| (d, false)).collect();
    let upper_sky: Vec<(Vec3, bool)> = dirs.iter().map(|&d| (d, d.y > 0.0)).collect();

    assert!((sky_visibility_texel(Vec3::Y, &all_sky) - 1.0).abs() < 1e-5);
    assert_eq!(sky_visibility_texel(Vec3::Y, &closed_room), 0.0);
    assert!((sky_visibility_texel(Vec3::Y, &upper_sky) - 1.0).abs() < 1e-5, "upward normal sees full upper hemisphere");
    assert_eq!(sky_visibility_texel(Vec3::NEG_Y, &upper_sky), 0.0, "downward normal sees none of upper sky");
    let wall = sky_visibility_texel(Vec3::X, &upper_sky);
    assert!((wall - 0.5).abs() < 0.06, "vertical wall sees ~half sky, got {wall}");

    // History encoding must distinguish closed room (sky_vis == 0.0) from untraced (0.0),
    // and round-trip sample count 1..=MAX_SAMPLE_COUNT cleanly alongside sky_vis.
    assert_eq!(decode_history_sky_vis(0.0), None);
    assert_eq!(decode_history_meta(0.0), None);
    assert_eq!(decode_history_meta(1.5), None);
    assert_eq!(decode_history_sky_vis(encode_history_sky_vis(0.0)), Some(0.0));
    let decoded = decode_history_sky_vis(encode_history_sky_vis(0.42)).expect("traced");
    assert!((decoded - 0.42).abs() < 1e-6, "round-trip 0.42, got {decoded}");
    assert_eq!(decode_history_sky_vis(encode_history_sky_vis(1.0)), Some(1.0));
    for n in [1u32, 2, 7, 20, MAX_SAMPLE_COUNT] {
        for sv in [0.0f32, 0.37, 1.0] {
            let enc = encode_history_meta(sv, n);
            let (dec_sv, dec_n) = decode_history_meta(enc).expect("valid meta");
            assert_eq!(dec_n, n, "sample count round-trip for n={n} sv={sv}");
            assert!((dec_sv - sv).abs() < 1e-5, "sky_vis round-trip for n={n} sv={sv}: got {dec_sv}");
        }
    }
    assert_eq!(adaptive_hysteresis(1, 0.95), 0.0);
    assert!((adaptive_hysteresis(2, 0.95) - 0.5).abs() < 1e-6);
    assert!((adaptive_hysteresis(4, 0.95) - 0.75).abs() < 1e-6);
    assert!((adaptive_hysteresis(20, 0.95) - 0.95).abs() < 1e-6);
    assert!((adaptive_hysteresis(64, 0.95) - 0.95).abs() < 1e-6);

    // Probe direction split: fixed prefix + rotated suffix, all unit vectors.
    assert_eq!(fixed_ray_count(128), 32);
    assert_eq!(fixed_ray_count(64), 32);
    assert_eq!(fixed_ray_count(32), 16);
    let dirs_128 = probe_directions(128);
    assert_eq!(dirs_128.len(), 128);
    assert!(dirs_128.iter().all(|d| (d.length() - 1.0).abs() < 1e-5));
}

#[test]
fn probe_classification_and_relocation() {
    assert_eq!(classify_probe(0, 64), STATE_ACTIVE);
    assert_eq!(classify_probe(15, 64), STATE_ACTIVE);
    assert_eq!(classify_probe(16, 64), STATE_INACTIVE, "exactly 25% backfaces marks inactive");
    assert_eq!(classify_probe(64, 64), STATE_INACTIVE);

    // Probe trapped inside a thin wall: closest backface is +X at 0.08 m -> pushes along +X by 0.08 + 0.10 = 0.18 m.
    let mut trapped_hits = Vec::new();
    for i in 0..8 {
        let dir = if i == 0 { Vec3::X } else { Vec3::NEG_X };
        let dist = if i == 0 { 0.08 } else { 0.4 };
        trapped_hits.push(ProbeRayHit { dir, dist, backface: true });
    }
    let (offset, state) = relocate_probe(Vec3::ZERO, 1.0, &trapped_hits);
    assert_eq!(state, STATE_INACTIVE);
    assert!((offset - Vec3::new(0.18, 0.0, 0.0)).length() < 1e-5, "escaped toward nearest backface: {offset}");

    // Deep inside geometry (> max_offset): stays clamped without jumping across thin walls.
    let deep_hits = vec![ProbeRayHit { dir: Vec3::Y, dist: 5.0, backface: true }; 8];
    let (clamped, state) = relocate_probe(Vec3::ZERO, 2.0, &deep_hits);
    assert_eq!(state, STATE_INACTIVE);
    assert!(clamped.abs().max_element() <= 0.40 + 1e-5, "clamped within 0.40 m, got {clamped}");

    // Probe grazing a frontface wall at +Z (0.05 m) with open space at -Z (4.0 m) nudges straight
    // along -Z without drifting sideways toward an arbitrary distant sky ray.
    let grazing_hits = vec![
        ProbeRayHit { dir: Vec3::Z, dist: 0.05, backface: false },
        ProbeRayHit { dir: Vec3::NEG_Z, dist: 4.0, backface: false },
        ProbeRayHit { dir: Vec3::new(0.8, 0.6, 0.0).normalize(), dist: 1e20, backface: false },
        ProbeRayHit { dir: Vec3::NEG_X, dist: 2.0, backface: false },
    ];
    let (nudged, state) = relocate_probe(Vec3::ZERO, 1.0, &grazing_hits);
    assert_eq!(state, STATE_ACTIVE);
    assert!(nudged.z < -0.15, "pushed away from close frontface: {nudged}");
    assert!(nudged.x.abs() < 1e-5 && nudged.y.abs() < 1e-5, "no sideways drift toward sky ray: {nudged}");

    // Floor-clamped probe (y offset already at +0.40 m, still 0.20 m < 0.25 m above floor):
    // must remain completely stationary with zero lateral random walk.
    let floor_hits = vec![
        ProbeRayHit { dir: Vec3::NEG_Y, dist: 0.20, backface: false },
        ProbeRayHit { dir: Vec3::Y, dist: 3.0, backface: false },
        ProbeRayHit { dir: Vec3::new(0.9, 0.436, 0.0).normalize(), dist: 1e20, backface: false },
    ];
    let (pinned, state) = relocate_probe(Vec3::new(0.0, 0.40, 0.0), 1.0, &floor_hits);
    assert_eq!(state, STATE_ACTIVE);
    assert!((pinned - Vec3::new(0.0, 0.40, 0.0)).length() < 1e-5, "floor-clamped probe stays put: {pinned}");

    // Clear probe keeps its settled offset (no relax branch -> zero sill/corner push<->relax oscillation).
    let clear_hits = vec![ProbeRayHit { dir: Vec3::Y, dist: 5.0, backface: false }; 8];
    let (settled, state) = relocate_probe(Vec3::new(0.2, 0.0, 0.0), 1.0, &clear_hits);
    assert_eq!(state, STATE_ACTIVE);
    assert!((settled - Vec3::new(0.2, 0.0, 0.0)).length() < 1e-5, "settled probe stays put: {settled}");
}

#[test]
fn toroidal_cascade_preserves_identity_and_floating_origin() {
    use glam::{DVec3, IVec3};

    let dims = UVec3::new(4, 2, 4);
    let mut cas = CascadeState::new(dims, 1.0);
    // Initial snap around negative world coordinates (tests Euclidean modulo!).
    let init = cas.update_camera(DVec3::new(-3.2, 0.4, -7.8));
    assert!(init.full_reset);
    assert_eq!(init.invalidated, 32);
    assert_eq!(cas.dirty_count(), 32);

    // Every logical coordinate round-trips through storage_slot <-> logical_coord.
    for z in 0..dims.z {
        for y in 0..dims.y {
            for x in 0..dims.x {
                let c = UVec3::new(x, y, z);
                assert_eq!(cas.logical_coord(cas.storage_slot(c)), c);
            }
        }
    }

    // Drain initial dirty queue.
    let mut dispatch = Vec::new();
    let mut taken = Vec::new();
    cas.take_dirty(0, 64, &mut dispatch, &mut taken);
    cas.clear_taken_dirty(&taken);
    assert_eq!(dispatch.len(), 32);
    assert_eq!(cas.dirty_count(), 0);

    // Record world-cell -> storage-slot mapping before moving +1 cell in X.
    let prev_origin = cas.origin_cell();
    let world_cell_1 = prev_origin + IVec3::new(1, 0, 2);
    let slot_before = cas.storage_slot(UVec3::new(1, 0, 2));

    // Move camera +1.1 m in X (past the 0.25-cell hysteresis deadband): origin_cell shifts by +1 in X; only 2*4 = 8 probes invalidated!
    let step = cas.update_camera(DVec3::new(-2.1, 0.4, -7.8));
    assert!(!step.full_reset);
    assert_eq!(step.invalidated, 8, "only the newly entered X slice is invalidated");
    assert_eq!(cas.origin_cell(), prev_origin + IVec3::X);

    // The overlapping probe (now at logical x=0) must occupy the EXACT SAME storage slot!
    let new_logical = (world_cell_1 - cas.origin_cell()).as_uvec3();
    assert_eq!(new_logical, UVec3::new(0, 0, 2));
    assert_eq!(cas.storage_slot(new_logical), slot_before, "toroidal scroll preserves probe slot");

    // Floating-origin rebase: shift render-space world_origin by +1024 m while camera_world is unchanged.
    let origin_before = cas.origin_render(DVec3::ZERO);
    let origin_after = cas.origin_render(DVec3::new(1024.0, 0.0, -512.0));
    assert!((origin_after - (origin_before - Vec3::new(1024.0, 0.0, -512.0))).length() < 1e-4);
    let no_scroll = cas.update_camera(DVec3::new(-2.1, 0.4, -7.8));
    assert_eq!(no_scroll, ScrollResult::default(), "origin rebase causes zero spurious scroll");

    // Teleport (> dims) triggers full reset.
    let tele = cas.update_camera(DVec3::new(100.0, 0.4, -7.8));
    assert!(tele.full_reset);
    assert_eq!(tele.invalidated, 32);
}

#[test]
fn cascade_rig_layout_and_dispatch_priority() {
    use glam::DVec3;

    let mut rig = CascadeRig::default_open_world();
    assert_eq!(rig.len(), 4);
    assert_eq!(rig.total_probes(), 4 * 20 * 8 * 20);
    assert_eq!(rig.row_offset(0), 0);
    assert_eq!(rig.row_offset(1), 20);
    assert_eq!(rig.row_offset(3), 60);
    assert_eq!(rig.state_base(2), 6400);
    assert_eq!(rig.atlas_sizes(), (UVec2::new(1280, 640), UVec2::new(2560, 1280)));

    // Pack / unpack round-trip.
    let word = pack_dispatch(3, 1234, true);
    assert_eq!(unpack_dispatch(word), (3, 1234, true));
    let word2 = pack_dispatch(1, 42, false);
    assert_eq!(unpack_dispatch(word2), (1, 42, false));

    // Initial camera snap marks all probes dirty; build_dispatch drains finest cascade first.
    let resets = rig.update_camera(DVec3::new(10.0, 2.0, 10.0));
    assert!(resets.iter().all(|&r| r));
    let batch = rig.build_dispatch(512);
    assert_eq!(batch.len(), 512);
    assert!(batch.iter().all(|&w| {
        let (c, _, reset) = unpack_dispatch(w);
        c == 0 && reset
    }));

    // After draining all dirty probes (12,800 / 512 = 25 batches total), steady-state budget splits
    // by CASCADE_WEIGHTS [4, 2, 1, 1].
    for _ in 0..24 {
        let _ = rig.build_dispatch(512);
    }
    let steady = rig.build_dispatch(512);
    assert_eq!(steady.len(), 512);
    let mut counts = [0u32; 4];
    for &w in &steady {
        let (c, _, reset) = unpack_dispatch(w);
        assert!(!reset);
        counts[usize::from(c)] += 1;
    }
    assert_eq!(counts, [256, 128, 64, 64]);
}

#[test]
fn dispatch_slots_are_unique_after_scroll_and_hysteresis_blocks_jitter() {
    use std::collections::HashSet;
    use glam::DVec3;

    let mut rig = CascadeRig::default_open_world();
    let _ = rig.update_camera(DVec3::new(10.5, 2.5, 10.5));
    // Drain initial dirty queue across all 4 cascades (12,800 probes).
    for _ in 0..25 {
        let _ = rig.build_dispatch(512);
    }

    // Small head-bob / jitter (±0.15 m across integer boundary 11.0) must not churn probes.
    assert_eq!(rig.update_camera(DVec3::new(11.10, 2.5, 10.5)), [false; 4]);
    assert_eq!(rig.cascades()[0].dirty_count(), 0);
    assert_eq!(rig.update_camera(DVec3::new(10.90, 2.5, 10.5)), [false; 4]);
    assert_eq!(rig.cascades()[0].dirty_count(), 0);

    // Step +1 cell in X (20*8 = 160 dirty slots in cascade 0) and build a 512-probe dispatch mixing
    // dirty resets and steady-state updates: every (cascade, slot) pair must be unique (B5).
    let _ = rig.update_camera(DVec3::new(11.8, 2.5, 10.5));
    assert_eq!(rig.cascades()[0].dirty_count(), 160);
    let batch = rig.build_dispatch(512);
    assert_eq!(batch.len(), 512);
    let mut seen = HashSet::with_capacity(batch.len());
    for &w in &batch {
        let (c, slot, _) = unpack_dispatch(w);
        assert!(seen.insert((c, slot)), "duplicate dispatch for cascade {c} slot {slot}");
    }

    // Moderate vertical jump (+9 m): resets cascade 0 (height 8 m) ONLY, not cascades 1..3.
    let jump = rig.update_camera(DVec3::new(11.8, 11.5, 10.5));
    assert_eq!(jump, [true, false, false, false]);
}

#[test]
fn lighting_refresh_drains_all_initialized_cascades_without_reset_bit_or_duplicates() {
    use std::collections::HashSet;
    use glam::DVec3;

    // Uninitialized cascades stay untouched by schedule_lighting_refresh.
    let mut rig = CascadeRig::default_open_world();
    rig.schedule_lighting_refresh();
    assert_eq!(rig.refresh_remaining(), 0);

    // Initialized cascades drain initial dirty queue first (12,800 / 2,560 = 5 batches).
    let _ = rig.update_camera(DVec3::new(4.0, 1.0, 4.0));
    assert_eq!(rig.dirty_count(), rig.total_probes());
    for _ in 0..5 {
        let _ = rig.build_dispatch(2560);
    }
    assert_eq!(rig.dirty_count(), 0);

    // Schedule lighting refresh: all 12,800 probes queued without setting DISPATCH_RESET_BIT.
    rig.schedule_lighting_refresh();
    assert_eq!(rig.refresh_remaining(), rig.total_probes());
    assert_eq!(rig.dirty_count(), 0);

    let mut seen_all = HashSet::with_capacity(rig.total_probes() as usize);
    for _ in 0..5 {
        let batch = rig.build_dispatch(2560);
        assert_eq!(batch.len(), 2560);
        for &w in &batch {
            let (c, slot, reset) = unpack_dispatch(w);
            assert!(!reset, "lighting refresh must NOT set DISPATCH_RESET_BIT");
            assert!(seen_all.insert((c, slot)), "duplicate slot ({c}, {slot}) across refresh");
        }
    }
    assert_eq!(seen_all.len(), rig.total_probes() as usize);
    assert_eq!(rig.refresh_remaining(), 0);

    // Fixed single-volume interior: schedule_lighting_refresh + budget > total_probes must not
    // duplicate slots when Pass 2 runs in the same dispatch.
    let mut fixed = CascadeRig::single_fixed(UVec3::new(4, 2, 4), 1.0, Vec3::ZERO);
    fixed.schedule_lighting_refresh();
    assert_eq!(fixed.refresh_remaining(), 32);
    let batch = fixed.build_dispatch(64);
    assert_eq!(batch.len(), 32);
    let mut fixed_seen = HashSet::new();
    for &w in &batch {
        let (c, slot, reset) = unpack_dispatch(w);
        assert!(!reset);
        assert!(fixed_seen.insert((c, slot)), "duplicate slot in fixed refresh");
    }
    assert_eq!(fixed.refresh_remaining(), 0);
}
