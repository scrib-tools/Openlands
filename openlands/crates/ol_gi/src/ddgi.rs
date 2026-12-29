//! DDGI probe atlases (Majercik et al. 2019, "Dynamic Diffuse Global Illumination with
//! Ray-Traced Irradiance Fields", JCGT 8(2), <https://jcgt.org/published/0008/02/01/>), written
//! from the paper (not from RTXGI's SDK).
//!
//! Each probe owns one square tile per atlas: an octahedral irradiance tile
//! ([`IRRADIANCE_TEXELS`] interior texels per side) and an octahedral visibility tile
//! ([`VISIBILITY_TEXELS`]: mean hit distance and mean squared distance), each with a one-texel
//! border that repeats the octahedral map's wrap so bilinear filtering never bleeds between
//! probes. Tiles sit in a 2D grid: probe `(x, y, z)` at tile column `x + dims.x * y`, row `z`.
//!
//! The update shader (`ol_gi_bevy` `probe_update.wesl`) and the sampling shader (vendored
//! `bevy_pbr` `render/gi_probes.wesl`) mirror [`oct_encode`], [`oct_decode`], [`AtlasLayout`],
//! [`border_source`], [`chebyshev`] and the bias and distance constants here.

use glam::{UVec2, UVec3, Vec2, Vec3};

/// Interior texels per side of a probe's irradiance tile (6x6, 8x8 with its border).
pub const IRRADIANCE_TEXELS: u32 = 6;
/// Interior texels per side of a probe's visibility tile (14x14, 16x16 with its border).
pub const VISIBILITY_TEXELS: u32 = 14;
/// Exponent of the visibility texels' cosine lobe (the paper's "depth sharpness", matched to
/// 128 rays per update with adaptive 1/n warm-up and high static visibility hysteresis).
pub const DEPTH_SHARPNESS: f32 = 36.0;
/// The paper's self-shadow bias factor (scaled by 0.75 x the probe spacing).
pub const SELF_SHADOW_BIAS: f32 = 0.3;

/// `±1` with the sign of `v`, `+1` for zero (the paper's `signNotZero`).
fn sign_not_zero(v: f32) -> f32 {
    if v >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// Octahedral encoding of a unit direction to `[-1, 1]^2` (Cigolle et al. 2014, as DDGI):
/// the upper (`+z`) hemisphere fills the inner diamond, the lower folds into the corners.
pub fn oct_encode(n: Vec3) -> Vec2 {
    let p = Vec2::new(n.x, n.y) / (n.x.abs() + n.y.abs() + n.z.abs());
    if n.z < 0.0 {
        Vec2::new((1.0 - p.y.abs()) * sign_not_zero(p.x), (1.0 - p.x.abs()) * sign_not_zero(p.y))
    } else {
        p
    }
}

/// Inverse of [`oct_encode`]: a point of `[-1, 1]^2` to a unit direction.
pub fn oct_decode(p: Vec2) -> Vec3 {
    let mut n = Vec3::new(p.x, p.y, 1.0 - p.x.abs() - p.y.abs());
    if n.z < 0.0 {
        let (x, y) = (n.x, n.y);
        n.x = (1.0 - y.abs()) * sign_not_zero(x);
        n.y = (1.0 - x.abs()) * sign_not_zero(y);
    }
    n.normalize()
}

/// The direction at the centre of interior texel `texel` (0-based) of an `inner` x `inner` tile.
pub fn oct_texel_dir(texel: UVec2, inner: u32) -> Vec3 {
    #[allow(clippy::cast_precision_loss)]
    let p = (texel.as_vec2() + 0.5) / inner as f32 * 2.0 - 1.0;
    oct_decode(p)
}

/// For texel `texel` of a bordered tile (`inner + 2` per side, 0-based), the interior texel
/// (same coordinates) whose value it repeats, or `None` for an interior texel. Edges mirror
/// along the edge (the octahedral map folds each edge onto itself); each corner takes the
/// opposite interior corner (all four corners are the `-z` pole).
pub fn border_source(texel: UVec2, inner: u32) -> Option<UVec2> {
    let last = inner + 1;
    let (x, y) = (texel.x, texel.y);
    let (on_x, on_y) = (x == 0 || x == last, y == 0 || y == last);
    let mirror = |v: u32| last - v;
    match (on_x, on_y) {
        (false, false) => None,
        (true, true) => Some(UVec2::new(if x == 0 { inner } else { 1 }, if y == 0 { inner } else { 1 })),
        // Top or bottom edge: the row inside, mirrored column.
        (false, true) => Some(UVec2::new(mirror(x), if y == 0 { 1 } else { inner })),
        // Left or right edge: the column inside, mirrored row.
        (true, false) => Some(UVec2::new(if x == 0 { 1 } else { inner }, mirror(y))),
    }
}

/// A probe atlas: one bordered `inner + 2` square tile per probe of a `dims` grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasLayout {
    pub dims: UVec3,
    /// Interior texels per tile side.
    pub inner: u32,
}

impl AtlasLayout {
    pub fn irradiance(dims: UVec3) -> Self {
        Self { dims, inner: IRRADIANCE_TEXELS }
    }

    pub fn visibility(dims: UVec3) -> Self {
        Self { dims, inner: VISIBILITY_TEXELS }
    }

    /// Texels per tile side, border included.
    pub fn tile_size(&self) -> u32 {
        self.inner + 2
    }

    /// Tiles per row and column: `(dims.x * dims.y, dims.z)`.
    pub fn tiles(&self) -> UVec2 {
        UVec2::new(self.dims.x * self.dims.y, self.dims.z)
    }

    /// The atlas texture's size in texels.
    pub fn size(&self) -> UVec2 {
        self.tiles() * self.tile_size()
    }

    /// Tile of probe `coord`.
    pub fn tile(&self, coord: UVec3) -> UVec2 {
        UVec2::new(coord.x + self.dims.x * coord.y, coord.z)
    }

    /// Probe of tile `tile` (inverse of [`Self::tile`]).
    pub fn probe(&self, tile: UVec2) -> UVec3 {
        UVec3::new(tile.x % self.dims.x, tile.x / self.dims.x, tile.y)
    }

    /// Atlas texel of bordered-tile texel `local` (0..`tile_size`) of probe `coord`.
    pub fn texel(&self, coord: UVec3, local: UVec2) -> UVec2 {
        self.tile(coord) * self.tile_size() + local
    }

    /// Normalised atlas UV of octahedral point `oct` (`[-1, 1]^2`) in probe `coord`'s tile:
    /// the interior spans texels `1..=inner`, so bilinear taps at its edge read the border.
    pub fn uv(&self, coord: UVec3, oct: Vec2) -> Vec2 {
        #[allow(clippy::cast_precision_loss)]
        let inner = self.inner as f32;
        let texel = self.tile(coord).as_vec2() * (inner + 2.0) + 1.0 + (oct * 0.5 + 0.5) * inner;
        texel / self.size().as_vec2()
    }
}

/// Visibility rays and misses are clamped to this distance: 1.5 x the probe cell's diagonal.
pub fn max_ray_distance(spacing: f32) -> f32 {
    1.5 * 3f32.sqrt() * spacing
}

/// Length of the paper's self-shadow bias (`0.75 x spacing x` [`SELF_SHADOW_BIAS`]), applied
/// along `0.2 N + 0.8 V` (normal and view direction) before the probe lookup.
pub fn self_shadow_bias(spacing: f32) -> f32 {
    0.75 * spacing * SELF_SHADOW_BIAS
}

/// The paper's Chebyshev visibility weight of a point `distance` from the probe, given the
/// probe's mean distance and mean squared distance in that direction: 1 when nearer than the
/// mean, else `(variance / (variance + (d - mean)^2))^3`.
pub fn chebyshev(mean: f32, mean_sq: f32, distance: f32) -> f32 {
    if distance <= mean {
        return 1.0;
    }
    let variance = (mean * mean - mean_sq).abs();
    let d = distance - mean;
    let w = variance / (variance + d * d);
    (w * w * w).max(0.0)
}

/// Weight of a ray along `ray` in the irradiance texel along `texel` (cosine) and in the
/// visibility texel (cosine to the power [`DEPTH_SHARPNESS`]).
pub fn texel_weights(texel: Vec3, ray: Vec3) -> (f32, f32) {
    let c = texel.dot(ray).max(0.0);
    (c, c.powf(DEPTH_SHARPNESS))
}

/// Cosine-weighted mean radiance about `texel` from `(unit direction, radiance)` samples:
/// irradiance / pi, the value Bevy multiplies by the diffuse colour. 0 where no sample faces it.
pub fn irradiance_texel(texel: Vec3, samples: &[(Vec3, Vec3)]) -> Vec3 {
    let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
    for &(dir, radiance) in samples {
        let w = texel_weights(texel, dir).0;
        sum += radiance * w;
        weight += w;
    }
    if weight > 0.0 {
        sum / weight
    } else {
        Vec3::ZERO
    }
}

/// Cosine-weighted sky visibility about `texel` from `(unit direction, missed_to_sky)` samples:
/// `[0, 1]` share of the hemisphere around `texel` that sees the open sky (0 where no sample
/// faces it). Stored in the irradiance atlas alpha channel by `probe_update.wesl`.
pub fn sky_visibility_texel(texel: Vec3, samples: &[(Vec3, bool)]) -> f32 {
    let (mut sum, mut weight) = (0.0, 0.0);
    for &(dir, hit_sky) in samples {
        let w = texel_weights(texel, dir).0;
        if hit_sky {
            sum += w;
        }
        weight += w;
    }
    if weight > 0.0 {
        (sum / weight).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Maximum sample count tracked in `irradiance_history.w` for the 1/n convergence ramp.
// tunables: const (mirrors probe_update.wesl MAX_SAMPLE_COUNT)
pub const MAX_SAMPLE_COUNT: u32 = 64;

/// Packs a traced probe texel's sky visibility and convergence sample count `n` (`1..=MAX_SAMPLE_COUNT`)
/// into `irradiance_history.w` (`2 * n + sky_vis`), keeping `0.0` strictly reserved for "never
/// traced" so a dark closed room (`sky_vis == 0`) is never confused with missing history.
pub fn encode_history_meta(sky_vis: f32, sample_count: u32) -> f32 {
    let n = sample_count.clamp(1, MAX_SAMPLE_COUNT);
    #[allow(clippy::cast_precision_loss)]
    {
        (n as f32) * 2.0 + sky_vis.clamp(0.0, 1.0)
    }
}

/// Unpacks `irradiance_history.w` into `(sky_vis, sample_count)`: `None` if never traced (`< 2.0`).
pub fn decode_history_meta(history_w: f32) -> Option<(f32, u32)> {
    if history_w < 2.0 {
        return None;
    }
    let n_f = (history_w * 0.5).floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (n_f as u32).clamp(1, MAX_SAMPLE_COUNT);
    #[allow(clippy::cast_precision_loss)]
    let sky_vis = (history_w - (n as f32) * 2.0).clamp(0.0, 1.0);
    Some((sky_vis, n))
}

/// Packs a traced probe texel's sky visibility with sample count 1 into `irradiance_history.w`.
pub fn encode_history_sky_vis(sky_vis: f32) -> f32 {
    encode_history_meta(sky_vis, 1)
}

/// Unpacks `irradiance_history.w`'s sky visibility: `None` if never traced.
pub fn decode_history_sky_vis(history_w: f32) -> Option<f32> {
    decode_history_meta(history_w).map(|(sky_vis, _)| sky_vis)
}

/// Effective EMA hysteresis for a probe on update `sample_count` (1-based): exact running mean
/// `(n - 1) / n` during initial warm-up, seamlessly clamping at `target_hysteresis`.
#[must_use]
pub fn adaptive_hysteresis(sample_count: u32, target_hysteresis: f32) -> f32 {
    if sample_count <= 1 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let ramp = (sample_count - 1) as f32 / sample_count as f32;
    ramp.min(target_hysteresis.clamp(0.0, 1.0))
}

/// Exponential history: `hysteresis * previous + (1 - hysteresis) * new`.
pub fn hysteresis_blend(new: Vec3, previous: Vec3, hysteresis: f32) -> Vec3 {
    previous.lerp(new, 1.0 - hysteresis)
}

/// Probe state encoded in `probe_states[i].w`: active (`>= 0`) vs inactive/trapped (`< 0`).
pub const STATE_ACTIVE: f32 = 0.0;
pub const STATE_INACTIVE: f32 = -1.0;
/// Fraction of rays hitting backfaces at or above which a probe is classified inactive in the
/// stateless helper [`classify_probe`] (the GPU shader uses Schmitt-trigger hysteresis
/// [`BACKFACE_ENTER_THRESHOLD`] / [`BACKFACE_EXIT_THRESHOLD`] with [`BACKFACE_EMA_ALPHA`]).
// tunables: const (Majercik et al. 2019 / RTXGI backface classification threshold)
pub const BACKFACE_THRESHOLD: f32 = 0.25;
/// EMA-smoothed backface share at or above which `probe_update.wesl` marks an active probe inactive.
// tunables: const (mirrors probe_update.wesl BACKFACE_ENTER_THRESHOLD)
pub const BACKFACE_ENTER_THRESHOLD: f32 = 0.35;
/// EMA-smoothed backface share below which `probe_update.wesl` returns an inactive probe to active.
// tunables: const (mirrors probe_update.wesl BACKFACE_EXIT_THRESHOLD)
pub const BACKFACE_EXIT_THRESHOLD: f32 = 0.20;
/// EMA blend rate for backface share across steady updates in `probe_update.wesl`.
// tunables: const (mirrors probe_update.wesl BACKFACE_EMA_ALPHA)
pub const BACKFACE_EMA_ALPHA: f32 = 0.25;
/// Maximum per-axis probe relocation offset as a fraction of probe spacing (keeps cell topology valid).
// tunables: const (topology invariant < 0.5 prevents trilinear cell inversion)
pub const RELOCATION_MAX_FACTOR: f32 = 0.45;
/// Target minimum clearance from frontface geometry (fraction of probe spacing).
// tunables: const (Majercik et al. 2019 / RTXGI frontface clearance factor)
pub const RELOCATION_MIN_FRONTFACE_DIST: f32 = 0.25;
/// Extra push beyond the closest backface to escape a thin wall (fraction of probe spacing).
// tunables: const (Majercik et al. 2019 / RTXGI backface escape clearance)
pub const RELOCATION_MIN_BACKFACE_DIST: f32 = 0.1;

/// One ray's hit outcome for probe relocation and backface classification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeRayHit {
    pub dir: Vec3,
    pub dist: f32,
    pub backface: bool,
}

/// Classifies a probe as [`STATE_INACTIVE`] when at least [`BACKFACE_THRESHOLD`] of its rays
/// hit backfaces (inside geometry), else [`STATE_ACTIVE`].
#[must_use]
pub fn classify_probe(backface_hits: u32, ray_count: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    if ray_count > 0 && (backface_hits as f32) >= (ray_count as f32) * BACKFACE_THRESHOLD {
        STATE_INACTIVE
    } else {
        STATE_ACTIVE
    }
}

/// DDGI probe relocation + backface classification (Majercik et al. 2019 / RTXGI):
/// nudges probes caught inside thin walls out through the closest backface, pushes probes grazing
/// a frontface slightly into open space, and relaxes clear probes gently back toward their lattice
/// cell centre. Clamps each axis to `±RELOCATION_MAX_FACTOR * spacing` so trilinear cells never
/// invert. Returns `(new_offset, new_state)`.
///
/// Mirrors `probe_update.wesl` (`relocate_probe`).
#[must_use]
pub fn relocate_probe(current_offset: Vec3, spacing: f32, hits: &[ProbeRayHit]) -> (Vec3, f32) {
    if hits.is_empty() || spacing <= 0.0 {
        return (current_offset, STATE_ACTIVE);
    }
    let mut backface_count = 0u32;
    let mut min_back_dist = f32::MAX;
    let mut closest_back_dir = Vec3::ZERO;
    let mut min_front_dist = f32::MAX;
    let mut closest_front_dir = Vec3::ZERO;

    for h in hits {
        if h.backface {
            backface_count += 1;
            if h.dist < min_back_dist {
                min_back_dist = h.dist;
                closest_back_dir = h.dir;
            }
        } else if h.dist < min_front_dist {
            min_front_dist = h.dist;
            closest_front_dir = h.dir;
        }
    }

    let ray_count = u32::try_from(hits.len()).unwrap_or(u32::MAX);
    let state = classify_probe(backface_count, ray_count);
    let max_offset = (spacing * RELOCATION_MAX_FACTOR).min(0.40);
    let min_front_thresh = (spacing * RELOCATION_MIN_FRONTFACE_DIST).min(0.25);
    let min_back_clear = (spacing * RELOCATION_MIN_BACKFACE_DIST).min(0.10);

    let mut delta = Vec3::ZERO;
    #[allow(clippy::cast_precision_loss)]
    let trapped = backface_count > 0 && (backface_count as f32) >= (ray_count as f32) * BACKFACE_THRESHOLD;
    if trapped && min_back_dist <= max_offset {
        // Inside geometry: step through the nearest backface to escape the wall.
        delta = closest_back_dir * (min_back_dist + min_back_clear);
    } else if min_front_dist < min_front_thresh {
        // Grazing a frontface wall/floor: push straight away along `-closest_front_dir`, clamped
        // by clearance on the opposite side so crevices never push through the opposite wall and
        // probes never random-walk toward arbitrary sky rays.
        let away = -closest_front_dir;
        let mut opposite_clearance = f32::MAX;
        for h in hits {
            if !h.backface && h.dir.dot(away) > 0.5 {
                opposite_clearance = opposite_clearance.min(h.dist);
            }
        }
        let push = (min_front_thresh - min_front_dist).min(opposite_clearance * 0.5);
        delta = away * push;
    } else if min_front_dist > min_front_thresh + min_back_clear {
        // Well clear of walls: relax back toward lattice centre without dropping back below the
        // frontface clearance deadband.
        let offset_len = current_offset.length();
        if offset_len > 1e-4 {
            let relax = (min_front_dist - (min_front_thresh + min_back_clear * 0.5)).min(offset_len);
            delta = -(current_offset / offset_len) * relax;
        }
    }

    let candidate = (current_offset + delta).clamp(Vec3::splat(-max_offset), Vec3::splat(max_offset));
    (candidate, state)
}
