//! Unit tests for the Bevy-free 2D shadow atlas allocator, policy, and tunables.

use std::collections::HashSet;
use std::f32::consts::FRAC_PI_2;

use ol_tunables::Tunables;

use super::*;

/// The pre-F4 tier rule (eye distance, 512 px ceiling).
fn old_rules() -> ShadowAtlasConfig {
    ShadowAtlasConfig { screen_tiers: false, ..ShadowAtlasConfig::default() }
}

/// A tier input from eye distance only (the pre-F4 rule's input).
fn dist(distance_m: f32) -> TierInput {
    TierInput { distance_m, screen_radius_px: 0.0 }
}

fn rects_overlap(a: AtlasRect, b: AtlasRect) -> bool {
    let ax1 = u32::from(a.x) + u32::from(a.size);
    let ay1 = u32::from(a.y) + u32::from(a.size);
    let bx1 = u32::from(b.x) + u32::from(b.size);
    let by1 = u32::from(b.y) + u32::from(b.size);
    u32::from(a.x) < bx1 && u32::from(b.x) < ax1 && u32::from(a.y) < by1 && u32::from(b.y) < ay1
}

#[test]
fn atlas_rect_uv_and_array() {
    let r = AtlasRect {
        x: 512,
        y: 1024,
        size: 256,
    };
    assert_eq!(r.to_array(), [512, 1024, 256]);
    let (origin, scale) = r.uv_rect(4096);
    assert!((origin[0] - 0.125).abs() < 1e-6);
    assert!((origin[1] - 0.25).abs() < 1e-6);
    assert!((scale - 0.0625).abs() < 1e-6);
}

#[test]
fn buddy_alloc_split_coalesce_and_zero_fragmentation_under_churn() {
    let mut atlas = BuddyAtlas::new(1024, 128, 512);
    assert_eq!(atlas.atlas_size(), 1024);
    assert_eq!(atlas.min_tile(), 128);
    assert_eq!(atlas.max_tile(), 512);
    assert_eq!(atlas.total_texels(), 1024 * 1024);
    assert_eq!(atlas.used_texels(), 0);
    assert_eq!(atlas.free_texels(), 1024 * 1024);
    assert_eq!(atlas.alloc_count(), 0);
    assert!(atlas.occupancy().abs() < 1e-6);

    // Invalid sizes return None without altering state.
    assert_eq!(atlas.alloc(64), None);
    assert_eq!(atlas.alloc(1024), None);
    assert_eq!(atlas.alloc(300), None);

    // Allocate a mix of 512, 256, and 128 tiles filling the entire 1024x1024 atlas:
    // 1x512 (262_144) + 5x256 (327_680) + 28x128 (458_752) = 1_048_576 texels.
    let mut live = Vec::new();
    live.push(atlas.alloc(512).unwrap());
    for _ in 0..5 {
        live.push(atlas.alloc(256).unwrap());
    }
    for _ in 0..28 {
        live.push(atlas.alloc(128).unwrap());
    }
    assert_eq!(atlas.used_texels(), atlas.total_texels());
    assert_eq!(atlas.free_texels(), 0);
    assert!((atlas.occupancy() - 1.0).abs() < 1e-6);
    assert_eq!(atlas.alloc(128), None);

    // Verify no allocated rectangles overlap and all are in bounds and aligned.
    for (i, &a) in live.iter().enumerate() {
        assert!(u32::from(a.x) + u32::from(a.size) <= 1024);
        assert!(u32::from(a.y) + u32::from(a.size) <= 1024);
        assert_eq!(a.x % a.size, 0);
        assert_eq!(a.y % a.size, 0);
        for &b in &live[i + 1..] {
            assert!(!rects_overlap(a, b), "overlap between {a:?} and {b:?}");
        }
    }

    // Heavy churn: repeatedly free half, reallocate mixed sizes, then free everything.
    for round in 0..8 {
        let mut freed = Vec::new();
        let mut kept = Vec::new();
        for (i, rect) in live.drain(..).enumerate() {
            if (i + round) % 2 == 0 {
                assert!(atlas.free(rect));
                // Double free returns false.
                assert!(!atlas.free(rect));
                freed.push(rect);
            } else {
                kept.push(rect);
            }
        }
        live = kept;
        // Re-fill freed space with 128px and 256px tiles.
        while let Some(r) = atlas.alloc(256) {
            live.push(r);
        }
        while let Some(r) = atlas.alloc(128) {
            live.push(r);
        }
        assert_eq!(atlas.free_texels(), 0);
    }

    // Free every tile -> coalesces back to root -> all four 512x512 tiles succeed again!
    for rect in live.drain(..) {
        assert!(atlas.free(rect));
    }
    assert_eq!(atlas.used_texels(), 0);
    assert_eq!(atlas.alloc_count(), 0);
    assert!(atlas.occupancy().abs() < 1e-6);

    let mut quads = HashSet::new();
    for _ in 0..4 {
        let r = atlas
            .alloc(512)
            .expect("full 512x512 tile must fit after full coalesce");
        assert!(quads.insert(r));
    }
    assert_eq!(atlas.alloc(128), None);

    atlas.clear();
    assert_eq!(atlas.used_texels(), 0);
    assert_eq!(atlas.alloc_count(), 0);
    assert!(atlas.alloc(512).is_some());
}

#[test]
fn buddy_prefers_already_split_exact_slot_over_splitting_larger_block() {
    let mut atlas = BuddyAtlas::new(1024, 128, 512);
    // Allocating one 128 splits (0,0,512) -> (0,0,256) -> four 128s inside (0,0)..(256,256).
    let a = atlas.alloc(128).unwrap();
    let b = atlas.alloc(128).unwrap();
    let c = atlas.alloc(128).unwrap();
    let d = atlas.alloc(128).unwrap();
    // All 4 must pack into the same 256x256 quadrant so three 512x512 blocks remain unsplit!
    for r in [a, b, c, d] {
        assert!(r.x < 256 && r.y < 256, "unexpected tile outside first 256 quadrant: {r:?}");
    }
    // The other three 512x512 quadrants must all still be intact.
    assert!(atlas.alloc(512).is_some());
    assert!(atlas.alloc(512).is_some());
    assert!(atlas.alloc(512).is_some());
    assert!(atlas.alloc(512).is_none());
}

#[test]
fn buddy_handover_reserve_is_respected_by_alloc_and_usable_by_handover() {
    // 1024x1024 = 16 tiles of 256x256. Reserve 4 tiles of 256x256.
    let reserve = 4 * 256 * 256;
    let mut atlas = BuddyAtlas::new(1024, 128, 512).with_reserve_texels(reserve);
    assert_eq!(atlas.reserved_texels(), reserve);

    // Regular alloc gets 12 tiles of 256x256, then stops at the reserve boundary.
    for _ in 0..12 {
        assert!(atlas.alloc(256).is_some());
    }
    assert_eq!(atlas.free_texels(), reserve);
    assert_eq!(atlas.alloc(256), None);
    assert_eq!(atlas.alloc(128), None);

    // Handover alloc can consume all 4 reserved 256x256 tiles.
    let mut handover_rects = Vec::new();
    for _ in 0..4 {
        handover_rects.push(atlas.alloc_handover(256).expect("handover uses reserve"));
    }
    assert_eq!(atlas.free_texels(), 0);
    assert_eq!(atlas.alloc_handover(128), None);

    // Lowering the reserve via set_reserve_texels allows regular alloc again after freeing.
    assert!(atlas.free(handover_rects.pop().unwrap()));
    assert_eq!(atlas.alloc(256), None);
    atlas.set_reserve_texels(0);
    assert!(atlas.alloc(256).is_some());
}

#[test]
fn tier_hysteresis_and_priority() {
    let cfg = old_rules();
    // Fresh admission (current = None): no hysteresis.
    assert_eq!(pick_tile_size(dist(9.9), 1.0, None, &cfg), 512);
    assert_eq!(pick_tile_size(dist(10.0), 1.0, None, &cfg), 512);
    assert_eq!(pick_tile_size(dist(10.1), 1.0, None, &cfg), 256);
    assert_eq!(pick_tile_size(dist(24.0), 1.0, None, &cfg), 256);
    assert_eq!(pick_tile_size(dist(24.1), 1.0, None, &cfg), 128);

    // Priority > 1.5 halves effective distance (carried torch at 18 m -> eff 9 m -> 512).
    assert_eq!(pick_tile_size(dist(18.0), 2.0, None, &cfg), 512);
    assert_eq!(pick_tile_size(dist(18.0), 1.5, None, &cfg), 256);

    // Hysteresis (1.5x) prevents oscillation across 10 m and 24 m.
    // 512 stays 512 up to 10.0 * 1.5 = 15.0 m, then downgrades to 256.
    assert_eq!(pick_tile_size(dist(12.0), 1.0, Some(512), &cfg), 512);
    assert_eq!(pick_tile_size(dist(15.0), 1.0, Some(512), &cfg), 512);
    assert_eq!(pick_tile_size(dist(15.1), 1.0, Some(512), &cfg), 256);

    // 256 stays 256 between 10.0 m and 24.0 * 1.5 = 36.0 m; upgrades at <= 10.0 m.
    assert_eq!(pick_tile_size(dist(10.1), 1.0, Some(256), &cfg), 256);
    assert_eq!(pick_tile_size(dist(36.0), 1.0, Some(256), &cfg), 256);
    assert_eq!(pick_tile_size(dist(36.1), 1.0, Some(256), &cfg), 128);
    assert_eq!(pick_tile_size(dist(10.0), 1.0, Some(256), &cfg), 512);

    // 128 upgrades to 256 at <= 24.0 m and directly to 512 at <= 10.0 m.
    assert_eq!(pick_tile_size(dist(24.1), 1.0, Some(128), &cfg), 128);
    assert_eq!(pick_tile_size(dist(24.0), 1.0, Some(128), &cfg), 256);
    assert_eq!(pick_tile_size(dist(9.0), 1.0, Some(128), &cfg), 512);
}

#[test]
fn guard_band_math_and_luminance_weight() {
    // Zero guard band -> exact 90 degree cube face.
    assert!((guard_band_tan_half(256, 0.0) - 1.0).abs() < 1e-6);
    assert!((guard_band_inv_tan(256, 0.0) - 1.0).abs() < 1e-6);
    assert!((guard_band_fov_y(256, 0.0) - FRAC_PI_2).abs() < 1e-6);

    // 2 texel guard band on 256 px tile -> inner = 252, tan_half = 256/252.
    let tan_h = guard_band_tan_half(256, 2.0);
    let inv_t = guard_band_inv_tan(256, 2.0);
    let fov = guard_band_fov_y(256, 2.0);
    assert!((tan_h - (256.0 / 252.0)).abs() < 1e-6);
    assert!((inv_t - (252.0 / 256.0)).abs() < 1e-6);
    assert!((tan_h * inv_t - 1.0).abs() < 1e-6);
    assert!(fov > FRAC_PI_2);
    // Smaller tile needs proportionally wider FOV for the same texel guard band.
    assert!(guard_band_fov_y(128, 2.0) > fov);
    assert!(guard_band_fov_y(512, 2.0) < fov);

    // Luminance weights: bright brazier > standard lamp > dim candle > 0.
    let brazier = luminance_weight(4000.0, 1.0);
    let lamp = luminance_weight(1000.0, 1.0);
    let candle = luminance_weight(120.0, 1.0);
    let zero = luminance_weight(0.0, 0.0);
    assert!((brazier - 2.0).abs() < 1e-6);
    assert!((lamp - 1.0).abs() < 1e-6);
    assert!((candle - 0.12_f32.sqrt()).abs() < 1e-6);
    assert!(brazier > lamp && lamp > candle && candle > zero && zero > 0.0);
}

#[test]
fn tunables_register_cleanly_and_config_clamping() {
    let mut reg = Tunables::default();
    reg.register_all(TUNABLES)
        .expect("shadow_atlas::TUNABLES register with no duplicates");

    let cfg = ShadowAtlasConfig::from_tunables(&reg).expect("read config from tunables");
    assert_eq!(cfg, ShadowAtlasConfig::default());
    assert_eq!(cfg.clamped_static_size(), 4096);
    assert_eq!(cfg.clamped_live_size(), 4096);

    // Power-of-two clamping checks.
    let mut weird = cfg;
    weird.static_size_px = 500;
    assert_eq!(weird.clamped_static_size(), 1024);
    weird.static_size_px = 3000;
    assert_eq!(weird.clamped_static_size(), 2048);
    weird.static_size_px = 3500;
    assert_eq!(weird.clamped_static_size(), 4096);
    weird.static_size_px = 16000;
    assert_eq!(weird.clamped_static_size(), 8192);

    weird.live_size_px = 256;
    assert_eq!(weird.clamped_live_size(), 512);
    weird.live_size_px = 1500;
    assert_eq!(weird.clamped_live_size(), 1024);
    weird.live_size_px = 1600;
    assert_eq!(weird.clamped_live_size(), 2048);
    weird.live_size_px = 8192;
    assert_eq!(weird.clamped_live_size(), 4096);
}

/// A tier input from a projected screen radius only (the F4 rule's input).
fn screen(screen_radius_px: f32) -> TierInput {
    TierInput { distance_m: 0.0, screen_radius_px }
}

/// Shadow fix F4 (BG-75, BG-4): the projected radius follows the perspective divide, and a
/// viewer at or inside the lamp counts as 1 m away.
#[test]
fn projected_radius_is_the_perspective_projection() {
    // 1440 px tall, 90 deg vertical fov (cot = 1): a 6 m reach at 12 m covers a quarter height.
    assert!((projected_radius_px(6.0, 12.0, 1440.0, 1.0) - 360.0).abs() < 1e-3);
    // Twice the distance, half the radius.
    assert!((projected_radius_px(6.0, 24.0, 1440.0, 1.0) - 180.0).abs() < 1e-3);
    // At or inside the lamp: the 1 m floor, never a division by zero.
    assert!((projected_radius_px(6.0, 0.0, 1440.0, 1.0) - 4320.0).abs() < 1e-2);
    assert!((projected_radius_px(6.0, 0.5, 1440.0, 1.0) - projected_radius_px(6.0, 1.0, 1440.0, 1.0)).abs() < 1e-6);
}

/// Shadow fix F4: screen tiers round the wanted size (radius x `texels_per_pixel`) to the nearest
/// power of two in log2, up to the 1024 tier, which the distance rule never gave.
#[test]
fn screen_tiers_round_to_the_nearest_tier_up_to_1024() {
    let cfg = ShadowAtlasConfig { texels_per_pixel: 1.0, ..ShadowAtlasConfig::default() };
    assert!(cfg.screen_tiers, "screen tiers are the default");
    assert_eq!(cfg.max_tile(), 1024);
    let pick = |px: f32| pick_tile_size(screen(px), 1.0, None, &cfg);
    assert_eq!(pick(0.0), 128);
    assert_eq!(pick(181.0), 128); // under 128 x sqrt(2) = 181.02
    assert_eq!(pick(181.1), 256);
    assert_eq!(pick(362.0), 256);
    assert_eq!(pick(362.1), 512);
    assert_eq!(pick(724.0), 512);
    assert_eq!(pick(724.1), 1024);
    assert_eq!(pick(100_000.0), 1024);
    // texels_per_pixel scales the wanted size: UE's 1.27324 lifts 300 px to 382 (512).
    let ue = ShadowAtlasConfig::default();
    assert_eq!(pick_tile_size(screen(300.0), 1.0, None, &ue), 512);
    // A carried or hero light counts double.
    assert_eq!(pick_tile_size(screen(200.0), 2.0, None, &cfg), 512);
    // max_tile_px caps it (snapped down to a power of two).
    let capped = ShadowAtlasConfig { max_tile_px: 700, ..cfg };
    assert_eq!(capped.max_tile(), 512);
    assert_eq!(pick_tile_size(screen(5000.0), 1.0, None, &capped), 512);
    // Off: the pre-F4 distance rule and its 512 ceiling, whatever the screen size.
    let old = ShadowAtlasConfig { screen_tiers: false, ..cfg };
    assert_eq!(old.max_tile(), 512);
    let near = TierInput { distance_m: 1.0, screen_radius_px: 5000.0 };
    assert_eq!(pick_tile_size(near, 1.0, None, &old), 512);
}

/// Shadow fix F4: upgrades are immediate; a tier drops only once the wanted
/// size times `tier_hysteresis` falls under it, so a lamp at a tier bound does not flip.
#[test]
fn screen_tier_hysteresis() {
    let cfg = ShadowAtlasConfig { texels_per_pixel: 1.0, tier_hysteresis: 1.5, ..ShadowAtlasConfig::default() };
    let pick = |px: f32, cur: u16| pick_tile_size(screen(px), 1.0, Some(cur), &cfg);
    // Upgrades at the base bounds.
    assert_eq!(pick(362.1, 256), 512);
    assert_eq!(pick(724.1, 256), 1024);
    // 1024 holds down to 724.08 / 1.5 = 482.7 px, then drops to the tier the boosted size meets.
    assert_eq!(pick(483.0, 1024), 1024);
    assert_eq!(pick(482.0, 1024), 512);
    // A far drop goes straight to where the boosted size lands, not one step.
    assert_eq!(pick(50.0, 1024), 128);
    // 512 holds down to 362.04 / 1.5 = 241.4 px.
    assert_eq!(pick(242.0, 512), 512);
    assert_eq!(pick(241.0, 512), 256);
    // A lowered max_tile_px brings a 1024 lamp down at once.
    let capped = ShadowAtlasConfig { max_tile_px: 512, ..cfg };
    assert_eq!(pick_tile_size(screen(5000.0), 1.0, Some(1024), &capped), 512);
}

/// Shadow fix F4: a world-size PCF kernel, `soft_pcf_radius` texels at `pcf_ref_tile_px`, scaled
/// by the tile, capped at what the GPU record holds; off, one texel radius on every tier.
#[test]
fn pcf_radius_keeps_its_world_size_across_tiers() {
    let cfg = ShadowAtlasConfig::default();
    assert_eq!(cfg.pcf_ref_tile_px, 512);
    assert!((cfg.pcf_radius_texels(512) - 1.0).abs() < 1e-6);
    assert!((cfg.pcf_radius_texels(1024) - 2.0).abs() < 1e-6);
    assert!((cfg.pcf_radius_texels(256) - 0.5).abs() < 1e-6);
    assert!((cfg.pcf_radius_texels(128) - 0.25).abs() < 1e-6);
    let wide = ShadowAtlasConfig { soft_pcf_radius: 1.75, pcf_ref_tile_px: 128, ..cfg };
    assert!((wide.pcf_radius_texels(1024) - MAX_PCF_RADIUS_TEXELS).abs() < 1e-6);
    let old = ShadowAtlasConfig { screen_tiers: false, ..cfg };
    for tile in [128, 256, 512] {
        assert!((old.pcf_radius_texels(tile) - 1.0).abs() < 1e-6);
    }
}

/// Shadow fix F4: the six cube faces a caster sphere meets, exactly for spheres well inside one
/// face and conservatively near the face edges.
#[test]
fn sphere_faces_picks_the_faces_a_caster_meets() {
    let t = guard_band_tan_half(512, 2.0);
    let v = glam::Vec3::new;
    // Faces in Bevy's order: +X, -X, +Y, -Y, -Z, +Z.
    assert_eq!(sphere_faces(v(3.0, 0.0, 0.0), 0.5, 10.0, t), 0b00_0001);
    assert_eq!(sphere_faces(v(-3.0, 0.0, 0.0), 0.5, 10.0, t), 0b00_0010);
    assert_eq!(sphere_faces(v(0.0, 3.0, 0.0), 0.5, 10.0, t), 0b00_0100);
    assert_eq!(sphere_faces(v(0.0, -3.0, 0.0), 0.5, 10.0, t), 0b00_1000);
    assert_eq!(sphere_faces(v(0.0, 0.0, -3.0), 0.5, 10.0, t), 0b01_0000);
    assert_eq!(sphere_faces(v(0.0, 0.0, 3.0), 0.5, 10.0, t), 0b10_0000);
    // Out of reach: none; holding the lamp: all.
    assert_eq!(sphere_faces(v(11.0, 0.0, 0.0), 0.5, 10.0, t), 0);
    assert_eq!(sphere_faces(v(0.2, 0.0, 0.0), 0.5, 10.0, t), 0b11_1111);
    // On the +X/+Y edge: both faces.
    assert_eq!(sphere_faces(v(3.0, 3.0, 0.0), 0.5, 10.0, t), 0b00_0101);
    // A wall of small casters 1 m behind a wall lamp (the -Z side), 4 m wide and 3 m below to
    // 3 m above it: the -Z face and its four neighbours, never the +Z face behind the lamp.
    let mut mask = 0;
    for x in -4_i8..=4 {
        for y in -3_i8..=3 {
            mask |= sphere_faces(v(f32::from(x) * 0.5, f32::from(y), -1.0), 0.3, 8.0, t);
        }
    }
    assert_eq!(mask, 0b01_1111);
}
