use glam::{DVec2, IVec2, Vec2, Vec3};
use ol_coords::WorldPos;

use crate::{
    GROUND_FOG_ENABLED, GROUND_FOG_LAYERS, HEIGHT_SIZE, RawGroundSample, SIM_SIZE, TUNABLES, ToroidalWindow,
    classify_ground_hit, filter_height_field, pack_blade_impulses, pack_body_impulse,
};

#[test]
fn toroidal_window_snaps_and_detects_exposed_border() {
    let w0 = ToroidalWindow::centred_on(DVec2::new(0.0, 0.0), 32.0, SIM_SIZE);
    assert_eq!(w0.min_cell, IVec2::new(-64, -64));
    assert_eq!(w0.wrap_origin(), IVec2::new(64, 64));
    // Shift by 2 sim cells east (+0.50 m).
    let w1 = ToroidalWindow::centred_on(DVec2::new(0.50, 0.0), 32.0, SIM_SIZE);
    assert_eq!(w1.min_cell, IVec2::new(-62, -64));
    // Old interior cell is NOT newly exposed; newly entered east column IS.
    assert!(!w1.is_newly_exposed(Some(w0), 0, 0));
    assert!(w1.is_newly_exposed(Some(w0), 64, 0));
    assert!(w1.is_newly_exposed(Some(w0), 65, 0));
    assert!(!w1.is_newly_exposed(Some(w0), 63, 0));
}

#[test]
fn coarse_aligned_sim_window_locks_vertices_and_centres_inside_height_window() {
    let origin = WorldPos::default();
    // Heightmap covers 2× sim range (64 m, 128 cells of 0.5 m); sim covers inner 32 m (128 cells of 0.25 m).
    let h0 = ToroidalWindow::centred_on(DVec2::new(0.05, 0.05), 64.0, HEIGHT_SIZE);
    let s0 = ToroidalWindow::aligned_to_coarse(h0, SIM_SIZE, 32.0);
    let h_same = ToroidalWindow::centred_on(DVec2::new(0.45, 0.45), 64.0, HEIGHT_SIZE);
    let s_same = ToroidalWindow::aligned_to_coarse(h_same, SIM_SIZE, 32.0);
    assert_eq!(h0, h_same);
    assert_eq!(s0, s_same);
    // Sim corner sits exactly +16 m (+32 coarse cells) inside the 64 m heightmap corner.
    assert!((s0.corner_render(origin) - (h0.corner_render(origin) + Vec2::splat(16.0))).length() < 1e-6);

    // Crossing the coarse cell boundary advances BOTH windows by EXACTLY one coarse vertex stride (0.5 m = 2 sim cells).
    let h1 = ToroidalWindow::centred_on(DVec2::new(0.55, 0.05), 64.0, HEIGHT_SIZE);
    let s1 = ToroidalWindow::aligned_to_coarse(h1, SIM_SIZE, 32.0);
    assert_eq!(h1.min_cell - h0.min_cell, IVec2::new(1, 0));
    assert_eq!(s1.min_cell - s0.min_cell, IVec2::new(2, 0));
    assert!((s1.corner_render(origin) - (h1.corner_render(origin) + Vec2::splat(16.0))).length() < 1e-6);
    assert!(((s1.corner_render(origin).x - s0.corner_render(origin).x) - 0.5).abs() < 1e-6);
}

#[test]
fn filter_height_field_blocks_pillar_pedestal_obelisk_spikes_while_hugging_ramp_and_stairs() {
    let n = 32usize;
    let mut raw = vec![RawGroundSample { y: 0.0, walkable: true }; n * n];
    let set = |raw: &mut [RawGroundSample], x: usize, z: usize, y: f32, walkable: bool| {
        raw[z * n + x] = RawGroundSample { y, walkable };
    };

    // Tall 3.6 m pillar (2x2 footprint at (6..8, 10..12)) -> out of walkable band.
    for z in 10..12 {
        for x in 6..8 {
            set(&mut raw, x, z, 3.6, false);
        }
    }
    // Low 0.55 m pedestal with flat walkable top (2x2 at (12..14, 10..12)) -> cliff > 0.42 m.
    for z in 10..12 {
        for x in 12..14 {
            set(&mut raw, x, z, 0.55, true);
        }
    }
    // Central 2.2 m obelisk with flat top (2x2 at (18..20, 10..12)).
    for z in 10..12 {
        for x in 18..20 {
            set(&mut raw, x, z, 2.2, true);
        }
    }
    // Narrow 1-cell flared lamppost base at (24, 12) at y = 0.34 m (within step limit, but isolated spike!).
    set(&mut raw, 24, 12, 0.34, true);

    // 15-degree ramp (4 cells wide, 9 cells long: z = 16..25, x = 6..10) climbing 0.0 -> 1.2 m.
    for step in 0u16..9 {
        let y = (f32::from(step) + 1.0) * (1.2 / 9.0);
        for x in 6..10 {
            set(&mut raw, x, 16 + usize::from(step), y, true);
        }
    }
    // Stairs (4 cells wide, 6 cells long: z = 19..25, x = 14..18) climbing 0.20 m/cell -> 1.2 m.
    for step in 0u16..6 {
        let y = (f32::from(step) + 1.0) * 0.20;
        for x in 14..18 {
            set(&mut raw, x, 19 + usize::from(step), y, true);
        }
    }
    // Raised terrace at y = 1.2 m connected to top of ramp & stairs (z = 25..30, x = 6..18).
    for z in 25..30 {
        for x in 6..18 {
            set(&mut raw, x, z, 1.2, true);
        }
    }
    // A tall pillar standing ON the 1.2 m terrace at (11..13, 27..29): must inpaint to ~1.2 m, not a 0.0 m pit!
    for z in 27..29 {
        for x in 11..13 {
            set(&mut raw, x, z, 4.8, false);
        }
    }

    let out = filter_height_field(&raw, n, 0.0);
    let get = |x: usize, z: usize| out[z * n + x];

    // Pillar, pedestal, obelisk, and flared lamppost base NEVER lift ground_y and are marked solid.
    for (label, x, z) in [("pillar", 6, 10), ("pedestal", 12, 10), ("obelisk", 18, 10), ("lamppost", 24, 12)] {
        let [gy, solid] = get(x, z);
        assert!(gy.abs() < 0.05, "{label} must stay at floor height 0.0, got {gy}");
        assert!(solid > 0.5, "{label} must be marked solid, got {solid}");
    }

    // Ramp rises smoothly and stays walkable.
    let ramp_mid = get(7, 20);
    assert!(ramp_mid[1] < 0.5, "ramp must stay walkable");
    assert!(ramp_mid[0] > 0.45 && ramp_mid[0] < 0.85, "ramp midpoint height: {}", ramp_mid[0]);

    // Stairs rise smoothly and stay walkable.
    let stair_mid = get(15, 21);
    assert!(stair_mid[1] < 0.5, "stairs must stay walkable");
    assert!(stair_mid[0] > 0.45 && stair_mid[0] < 0.75, "stairs midpoint height: {}", stair_mid[0]);

    // Terrace stays at 1.2 m and walkable.
    let terrace = get(8, 27);
    assert!(terrace[1] < 0.5, "terrace must stay walkable");
    assert!((terrace[0] - 1.2).abs() < 0.05, "terrace height: {}", terrace[0]);

    // Pillar standing ON the terrace is solid AND inpaints to terrace height (~1.2 m), no pit or spike!
    let terrace_pillar = get(11, 27);
    assert!(terrace_pillar[1] > 0.5, "terrace pillar must be solid");
    assert!((terrace_pillar[0] - 1.2).abs() < 0.05, "terrace pillar must inpaint to 1.2 m, got {}", terrace_pillar[0]);
}

#[test]
fn toroidal_corner_is_invariant_to_floating_origin_shift() {
    let world = DVec2::new(5000.4, -3200.8);
    let w = ToroidalWindow::centred_on(world, 32.0, HEIGHT_SIZE);
    let origin_a = WorldPos::from_f64(glam::DVec3::new(0.0, 0.0, 0.0));
    let origin_b = WorldPos::from_f64(glam::DVec3::new(5000.0, 0.0, -3200.0));
    let rel_a = w.corner_render(origin_a) - Vec2::new(5000.0, -3200.0);
    let rel_b = w.corner_render(origin_b);
    assert!((rel_a - rel_b).length() < 1e-3);
}

#[test]
fn classify_ground_separates_ramps_from_pillars() {
    // Flat floor -> walkable.
    assert_eq!(classify_ground_hit(Some((0.0, Vec3::Y)), 0.0, 0.85), (0.0, 0.0));
    // 20-deg ramp at y = 0.7 -> walkable.
    let ramp_n = Vec3::new(0.0, 0.94, 0.34).normalize();
    assert_eq!(classify_ground_hit(Some((0.7, ramp_n)), 0.0, 0.85), (0.7, 0.0));
    // Tall 3 m pillar -> solid obstacle, floor height kept at ref_y.
    assert_eq!(classify_ground_hit(Some((3.0, Vec3::Y)), 0.0, 0.85), (0.0, 1.0));
    // Steep wall side hit -> solid obstacle.
    assert_eq!(classify_ground_hit(Some((0.6, Vec3::X)), 0.0, 0.85), (0.0, 1.0));
    // Miss -> fallback floor.
    assert_eq!(classify_ground_hit(None, 0.0, 0.85), (0.0, 0.0));
}

#[test]
fn body_and_blade_impulses_scale_with_motion_and_height() {
    let walk = pack_body_impulse(Vec3::new(1.0, 0.0, 2.0), Vec2::new(3.0, 0.0), 0.3, 0.0, 0.85, 1.2)
        .expect("on floor");
    assert!(walk.vel_xz.x > 2.5);
    // Walking wake stays localized around the body and gently parts mist instead of clearing to 0.
    assert!(walk.radius_m < 0.50, "body radius should stay tight: {}", walk.radius_m);
    assert!(walk.clear > 0.20 && walk.clear < 0.50, "walk clear should stay partial: {}", walk.clear);
    assert!(walk.swirl > 0.2);

    // Deep fog (`height_m = 2.0 m`) gets disturbed even more gently by walking legs.
    let deep_walk = pack_body_impulse(Vec3::new(1.0, 0.0, 2.0), Vec2::new(3.0, 0.0), 0.3, 0.0, 2.0, 1.2)
        .expect("in deep fog");
    assert!(deep_walk.clear < walk.clear, "deep fog should clear less than shallow fog");

    // Standing still produces no impulse so fog settles back around the character's legs.
    assert!(pack_body_impulse(Vec3::new(1.0, 0.0, 2.0), Vec2::ZERO, 0.3, 0.0, 0.85, 1.2).is_none());

    // Jumping high above the fog produces no impulse.
    assert!(pack_body_impulse(Vec3::new(1.0, 2.5, 2.0), Vec2::new(3.0, 0.0), 0.3, 0.0, 0.85, 1.2).is_none());

    // Sword arc sweeping left-to-right at waist height (y = 1.0) pushes fog along +X.
    let origin = WorldPos::default();
    let rays = [
        (WorldPos::from_f64(glam::DVec3::new(0.0, 1.0, 0.0)), Vec3::new(-1.0, 0.0, -0.5)),
        (WorldPos::from_f64(glam::DVec3::new(0.0, 1.0, 0.0)), Vec3::new(0.0, 0.0, -1.1)),
        (WorldPos::from_f64(glam::DVec3::new(0.0, 1.0, 0.0)), Vec3::new(1.0, 0.0, -0.5)),
    ];
    let mut out = Vec::new();
    pack_blade_impulses(&rays, origin, 0.0, 0.85, 1.6, 4, &mut out);
    assert_eq!(out.len(), 3);
    assert!(out[1].vel_xz.x > 5.0, "slash velocity should point +X: {:?}", out[1]);
    assert!(out[1].swirl > 0.5);
}

#[test]
fn defaults_are_off_in_game_and_six_raymarch_steps() {
    assert!(!GROUND_FOG_ENABLED.default_value());
    assert_eq!(GROUND_FOG_LAYERS.default_value(), 6);
    assert!(TUNABLES.len() >= 10);
}
