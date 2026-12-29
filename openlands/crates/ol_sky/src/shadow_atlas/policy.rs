//! Tier selection, guard-band math, and perceptual luminance weighting.

use super::tunables::{ShadowAtlasConfig, TILE_MIN};

/// Cube-map face count per point lamp.
const FACES: usize = 6; // tunables: const (layout: cube map faces)

/// Bitmask covering all 6 cube-map faces (`bits 0..6`).
const ALL_FACES_MASK: u8 = 0b0011_1111; // tunables: const (layout: 6 cube-map face bits)

/// Smallest supported tile resolution tier in pixels.
const TILE_TIER_128: u16 = 128; // tunables: const (layout: lowest atlas tile tier)

/// Medium tile resolution tier in pixels.
const TILE_TIER_256: u16 = 256; // tunables: const (layout: medium atlas tile tier)

/// 512 px tile tier (the largest of the distance tiers).
const TILE_TIER_512: u16 = 512; // tunables: const (layout: the distance tiers' largest tile)

/// Nearer than this the viewer is inside or at a lamp: its projection is taken at this distance
/// (any lamp that close is screen-dominant anyway).
const MIN_PROJECTION_DISTANCE_M: f32 = 1.0; // tunables: const (maths: divide-by-zero guard of the projection)

/// Tangent of half the expanded face FOV that adds `guard_texels` of border padding on each edge
/// of a `tile_px × tile_px` tile, so PCF kernels never bleed into neighbouring atlas tiles.
#[allow(clippy::cast_precision_loss)]
pub fn guard_band_tan_half(tile_px: u32, guard_texels: f32) -> f32 {
    let tile = tile_px as f32;
    let inner = (tile - 2.0 * guard_texels.max(0.0)).max(1.0);
    tile / inner
}

/// Inverse of [`guard_band_tan_half`]: scales projected face coordinates inward so `[-1, 1]` maps
/// to the guard-band-inset inner region of the tile.
pub fn guard_band_inv_tan(tile_px: u32, guard_texels: f32) -> f32 {
    1.0 / guard_band_tan_half(tile_px, guard_texels)
}

/// Expanded cube-face field of view in radians for a `tile_px × tile_px` tile with `guard_texels`
/// of guard-band padding on every edge.
pub fn guard_band_fov_y(tile_px: u32, guard_texels: f32) -> f32 {
    2.0 * guard_band_tan_half(tile_px, guard_texels).atan()
}

/// The major axis (`0` x, `1` y, `2` z) and its sign of each cube face, in Bevy's
/// `CUBE_MAP_FACES` order (`+X, -X, +Y, -Y, -Z, +Z`).
const FACE_AXES: [(usize, f32); FACES] = [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, -1.0), (2, 1.0)]; // tunables: const (layout: Bevy's cube face order)

/// The faces of a point lamp's cube (bit `i` = face `i`, Bevy's `CUBE_MAP_FACES` order) whose
/// frustum, widened to `tan_half` ([`guard_band_tan_half`]) and cut at `reach`, meets the sphere
/// of `radius` at `rel_center` (lamp-relative). The standard conservative sphere-frustum test
/// (four side planes, signed distance against the radius): it may keep a face the sphere only
/// grazes past a corner, never drops one it meets. A sphere holding the lamp meets every face.
///
/// Shadow fix F4: GPU instance batches have no CPU bounds of their own, so `local_shadows` tests
/// their instances' spheres here instead of counting every batch on all six faces.
pub fn sphere_faces(rel_center: glam::Vec3, radius: f32, reach: f32, tan_half: f32) -> u8 {
    let radius = radius.max(0.0);
    let dist_sq = rel_center.length_squared();
    if dist_sq > (reach + radius) * (reach + radius) {
        return 0;
    }
    if dist_sq <= radius * radius {
        return ALL_FACES_MASK;
    }
    let slope = tan_half.max(0.0);
    // The radius over the side planes' normal length: a signed distance test without normalising.
    let margin = radius * (1.0 + slope * slope).sqrt();
    let center = rel_center.to_array();
    let mut mask = 0u8;
    for (face, &(axis, sign)) in FACE_AXES.iter().enumerate() {
        let edge = center[axis] * sign * slope;
        let (side_a, side_b) = (center[(axis + 1) % 3], center[(axis + 2) % 3]);
        if edge - side_a.abs() >= -margin && edge - side_b.abs() >= -margin {
            mask |= 1 << face;
        }
    }
    mask
}

/// Perceptual importance weight of a lamp from its steady luminous flux (`steady_intensity_lm`)
/// and linear RGB colour luminance (`color_luminance`).
///
/// Normalized so ~1000 lm white scores `1.0`, a 4000 lm brazier scores `2.0`, and a dim candle
/// scores `~0.35`; floored at `sqrt(0.05)` so dim lights never score zero.
pub fn luminance_weight(steady_intensity_lm: f32, color_luminance: f32) -> f32 {
    ((steady_intensity_lm.max(0.0) * color_luminance.max(0.0)) / 1000.0)
        .max(0.05)
        .sqrt()
}

/// What a lamp's tile tier is picked from: its nearest viewer's distance and its range sphere's
/// projected radius on that viewer's screen ([`projected_radius_px`], the largest over viewers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierInput {
    /// Distance from the nearest viewer, metres (the tiers with `screen_tiers` off).
    pub distance_m: f32,
    /// Projected radius of the lamp's shadowed reach on screen, pixels.
    pub screen_radius_px: f32,
}

/// Projected radius in pixels of a sphere of `reach_m` at `distance_m` from a perspective viewer
/// `viewport_h_px` tall whose projection has `cot_half_fov_y` (its `clip_from_view[1][1]`).
/// Distances under 1 m count as 1 m (the viewer is at or inside the lamp).
pub fn projected_radius_px(reach_m: f32, distance_m: f32, viewport_h_px: f32, cot_half_fov_y: f32) -> f32 {
    0.5 * viewport_h_px.max(0.0) * cot_half_fov_y.max(0.0) * reach_m.max(0.0) / distance_m.max(MIN_PROJECTION_DISTANCE_M)
}

/// The power-of-two tier nearest `desired_px` in log2 (a tier `t` serves `[t/√2, t·√2)`),
/// within `[128, max_tile]`.
fn screen_tier(desired_px: f32, max_tile: u16) -> u16 {
    let mut tier = TILE_MIN;
    while tier < max_tile && desired_px >= f32::from(tier) * core::f32::consts::SQRT_2 {
        tier *= 2;
    }
    tier
}

/// Selects a lamp's tile resolution tier from `input`, priority, current tier and
/// [`ShadowAtlasConfig`].
///
/// - `screen_tiers` on (shadow fix F4, the UE / HDRP / Godot rule): the wanted tile is the
///   projected radius times `texels_per_pixel`, rounded to the nearest tier in `128..=max_tile`.
///   A tier drops only once the wanted size times `tier_hysteresis` falls under it.
/// - `screen_tiers` off (the pre-F4 rule): `512` within `tier_512_m`, `256` within `tier_256_m`,
///   else `128`; downgrades wait for the distance to pass the bound times `tier_hysteresis`.
///
/// Hero / carried lights (`priority > 1.5`) count double their screen size (half their distance).
pub fn pick_tile_size(
    input: TierInput,
    priority: f32,
    current: Option<u16>,
    cfg: &ShadowAtlasConfig,
) -> u16 {
    if cfg.screen_tiers {
        let boost = if priority > 1.5 { 2.0 } else { 1.0 };
        let desired = input.screen_radius_px.max(0.0) * cfg.texels_per_pixel.max(0.0) * boost;
        let max_tile = cfg.max_tile();
        let target = screen_tier(desired, max_tile);
        let Some(cur) = current else {
            return target;
        };
        if target == cur {
            return cur;
        }
        if target > cur {
            return target;
        }
        return screen_tier(desired * cfg.tier_hysteresis.max(1.0), max_tile).min(cur);
    }
    let distance_m = input.distance_m;
    let eff_d = if priority > 1.5 {
        distance_m * 0.5
    } else {
        distance_m
    };
    let target = if eff_d <= cfg.tier_512_m {
        TILE_TIER_512
    } else if eff_d <= cfg.tier_256_m {
        TILE_TIER_256
    } else {
        TILE_TIER_128
    };

    let Some(cur) = current else {
        return target;
    };

    let h = cfg.tier_hysteresis.max(1.0);
    match cur {
        TILE_TIER_512 => {
            if eff_d <= cfg.tier_512_m * h {
                TILE_TIER_512
            } else if eff_d <= cfg.tier_256_m * h {
                TILE_TIER_256
            } else {
                TILE_TIER_128
            }
        }
        TILE_TIER_256 => {
            if eff_d <= cfg.tier_512_m {
                TILE_TIER_512
            } else if eff_d <= cfg.tier_256_m * h {
                TILE_TIER_256
            } else {
                TILE_TIER_128
            }
        }
        // TILE_TIER_128 (or any non-standard tier): upgrades immediately on the base thresholds.
        _ => target,
    }
}
