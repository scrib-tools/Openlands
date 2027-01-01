//! Toroidal fluid-window math, impulse packing and ground/obstacle classification
//! (`docs/specs/ground-fog.md`).

use glam::{DVec2, IVec2, Vec2, Vec3};
use ol_coords::WorldPos;

/// Fluid simulation grid edge (texels; 128² × `Rgba16Float` = 128 KB per buffer, L2-resident).
// tunables: const (GPU storage texture format and workgroup layout: 16 × 8)
pub const SIM_SIZE: i32 = 128;

/// Coarse ground height & obstacle map edge (texels; covers `2 × range_m` at `0.5 m` per cell).
// tunables: const (layout ratio: 2× sim span at 2 sim texels per height sample = 128)
pub const HEIGHT_SIZE: i32 = 128;

/// Maximum per-pixel IGN-jittered raymarch steps supported by `ground_fog.layers`.
// tunables: const (shader loop upper bound matching `ground_fog.layers` range)
pub const MAX_LAYERS: u32 = 12;

/// Quads along each side of the single deformed fog surface mesh (64×64 = 4,096 quads).
// tunables: const (mesh geometry capacity: 0.5 m vertex spacing at 32 m range, locked 1:1 with HEIGHT_SIZE)
pub const MESH_SUBDIVS: u32 = 64;

/// Maximum fluid impulses splatted in one frame.
// tunables: const (uniform buffer array capacity mirrored in `fluid.wgsl`)
pub const MAX_IMPULSES: usize = 32;

/// Minimum upward normal `y` for a downward probe hit to count as walkable ground rather than a wall.
// tunables: const (geometry classification: cos(~53 deg))
const WALKABLE_NORMAL_Y: f32 = 0.6;

/// Maximum vertical height step (m) between adjacent 0.5 m heightmap cells that still counts as a
/// continuous walkable slope/stair (~40 deg) rather than a vertical obstacle cliff (pillar, pedestal, wall).
// tunables: const (geometry classification: 0.5 m * tan(40 deg) ≈ 0.42 m)
const MAX_WALKABLE_STEP_M: f32 = 0.42;

/// Maximum vertical distance (m) from `ref_y` for an initial floor BFS seed cell.
// tunables: const (geometry classification: seed band around reference floor height)
const FLOOR_SEED_BAND_M: f32 = 0.45;

/// Minimum elevation above cardinal neighbors (m) for a 1-cell isolated peak to be flattened as a spike.
// tunables: const (morphological spike clamp threshold for narrow props/flared lamp bases)
const ISOLATED_SPIKE_M: f32 = 0.18;

/// Threshold above which a flattened isolated peak is also tagged as a solid obstacle for fluid deflection.
// tunables: const (morphological obstacle threshold)
const ISOLATED_SOLID_M: f32 = 0.28;

/// One 2D fluid impulse splatted into the simulation grid (matches `Impulse` in `fluid.wgsl`:
/// two `vec4<f32>` = 32 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Impulse {
    /// Render-space X, Z of the impulse centre (m).
    pub pos_xz: Vec2,
    /// Horizontal velocity injected into the fluid (m/s).
    pub vel_xz: Vec2,
    /// Influence radius (m).
    pub radius_m: f32,
    /// Density clearing factor in `0..=1` (1 removes all fog at the centre).
    pub clear: f32,
    /// Swirl / agitation energy injected in `0..=1` (lifts wispy crests & brightens fresh wakes).
    pub swirl: f32,
    /// Outward radial push speed (m/s; parts fog radially away from a body or slash).
    pub radial: f32,
}

impl Impulse {
    /// Packs into `[vec4(pos.x, pos.z, vel.x, vel.z), vec4(radius, clear, swirl, radial)]`.
    #[must_use]
    pub fn to_words(self) -> [[f32; 4]; 2] {
        [
            [self.pos_xz.x, self.pos_xz.y, self.vel_xz.x, self.vel_xz.y],
            [self.radius_m, self.clear, self.swirl, self.radial],
        ]
    }
}

/// World-anchored toroidal grid window of `cells × cells` covering `range_m × range_m` metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToroidalWindow {
    /// Integer cell index of the window's minimum `(x, z)` corner in world space.
    pub min_cell: IVec2,
    /// World span along each axis (m).
    pub range_m: f32,
    /// Cells along each axis (`SIM_SIZE` or `HEIGHT_SIZE`).
    pub cells: i32,
}

impl ToroidalWindow {
    /// Cell size in metres.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn cell_m(self) -> f64 {
        f64::from(self.range_m) / f64::from(self.cells)
    }

    /// Snaps a world `(x, z)` centre to the window's integer minimum corner cell.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn centred_on(world_xz: DVec2, range_m: f32, cells: i32) -> Self {
        let cell_m = f64::from(range_m) / f64::from(cells);
        let half = f64::from(cells / 2);
        let min_x = (world_xz.x / cell_m - half).floor() as i32;
        let min_z = (world_xz.y / cell_m - half).floor() as i32;
        Self { min_cell: IVec2::new(min_x, min_z), range_m, cells }
    }

    /// Derives a fine toroidal window (e.g. `SIM_SIZE = 128` over `range_m`) centred inside a
    /// coarse heightmap window (e.g. `HEIGHT_SIZE = 128` over `2 * range_m`) and locked to exact
    /// coarse cell boundaries.
    ///
    /// Locking both windows to the coarse mesh vertex stride ensures every mesh vertex stays
    /// bolted to fixed world `(X, Z)` coordinates as the camera moves — zero vertex swimming and
    /// zero relative drift between the fluid texture and heightmap.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn aligned_to_coarse(coarse: Self, fine_cells: i32, fine_range_m: f32) -> Self {
        let coarse_cell_m = coarse.cell_m();
        let fine_cell_m = f64::from(fine_range_m) / f64::from(fine_cells);
        let sub = (coarse_cell_m / fine_cell_m).round().max(1.0) as i32;
        debug_assert_eq!(fine_cells % sub, 0);
        let covered_coarse = fine_cells / sub;
        let margin_coarse = (coarse.cells - covered_coarse) / 2;
        Self {
            min_cell: (coarse.min_cell + IVec2::splat(margin_coarse)) * sub,
            range_m: fine_range_m,
            cells: fine_cells,
        }
    }

    /// Render-space `(x, z)` of `min_cell`'s minimum corner relative to floating `origin`.
    #[must_use]
    pub fn corner_render(self, origin: WorldPos) -> Vec2 {
        let o = origin.to_f64();
        let c = self.min_cell.as_dvec2() * self.cell_m() - DVec2::new(o.x, o.z);
        c.as_vec2()
    }

    /// Toroidal texture-space wrap origin (`min_cell mod cells`, always in `0..cells`).
    #[must_use]
    pub fn wrap_origin(self) -> IVec2 {
        IVec2::new(self.min_cell.x.rem_euclid(self.cells), self.min_cell.y.rem_euclid(self.cells))
    }

    /// World-space centre `(x, z)` of an integer cell `(cx, cz)`.
    #[must_use]
    pub fn cell_center_world(self, cx: i32, cz: i32) -> DVec2 {
        let cell_m = self.cell_m();
        DVec2::new((f64::from(cx) + 0.5) * cell_m, (f64::from(cz) + 0.5) * cell_m)
    }

    /// Returns whether integer cell `(cx, cz)` lies inside `self` AND was NOT inside `prev`
    /// (or `prev` is `None` / incompatible span, in which case every cell is newly exposed).
    #[must_use]
    pub fn is_newly_exposed(self, prev: Option<Self>, cx: i32, cz: i32) -> bool {
        let Some(p) = prev else { return true };
        if p.cells != self.cells || (p.range_m - self.range_m).abs() > 1e-3 {
            return true;
        }
        cx < p.min_cell.x || cx >= p.min_cell.x + p.cells || cz < p.min_cell.y || cz >= p.min_cell.y + p.cells
    }
}

/// Raw downward ground-probe sample stored per heightmap cell before spatial filtering.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawGroundSample {
    /// Render-space Y of the hit (or fallback `ref_y` on miss).
    pub y: f32,
    /// True if the hit has a walkable upward normal and lies inside the vertical search band.
    pub walkable: bool,
}

impl RawGroundSample {
    /// Converts a downward ray probe `(hit_y, normal)` into a raw sample.
    #[must_use]
    pub fn from_probe(hit: Option<(f32, Vec3)>, ref_y: f32) -> Self {
        let Some((hit_y, normal)) = hit else {
            return Self { y: ref_y, walkable: true };
        };
        let within_band = hit_y >= ref_y - 3.5 && hit_y <= ref_y + 3.5;
        let walkable = normal.y >= WALKABLE_NORMAL_Y && within_band;
        Self { y: hit_y, walkable }
    }
}

/// Classifies a single downward ground probe result (used for point queries and tests).
///
/// Returns `(ground_y, solid_mask)` where:
/// - `solid_mask = 0.0` for walkable floor / ramps / stairs (or miss -> fallback `ref_y`),
/// - `solid_mask = 1.0` for tall or steep obstacles (pillars, walls) that the fluid must flow around.
#[must_use]
pub fn classify_ground_hit(hit: Option<(f32, Vec3)>, ref_y: f32, fog_height_m: f32) -> (f32, f32) {
    let Some((hit_y, normal)) = hit else {
        return (ref_y, 0.0);
    };
    let above_fog = hit_y > ref_y + fog_height_m + 0.55;
    let steep = normal.y < WALKABLE_NORMAL_Y;
    let within_walkable_band = hit_y >= ref_y - 3.5 && hit_y <= ref_y + 3.5;
    if above_fog || (steep && hit_y > ref_y + 0.25) {
        (ref_y, 1.0)
    } else if within_walkable_band {
        (hit_y, 0.0)
    } else {
        (ref_y, 0.0)
    }
}

/// Spatially filters a `size × size` window of [`RawGroundSample`]s (row-major `z * size + x`)
/// into spike-free `[ground_y, solid_mask]` cells.
///
/// 1. **Walkable reachability (BFS):** floods from floor seeds near `ref_y` across 4-neighbors
///    whose height differs by at most `0.42 m` (~40° slope). Continuous ramps, stairs, and terraces
///    connected by ramps/stairs stay walkable; disconnected pedestals, pillars, obelisks, walls,
///    and lamppost ledges are automatically rejected as `solid = 1.0` — never lifting the fog mesh.
/// 2. **Isolated spike rejection:** flattens any 1-cell protrusion higher than ≥ 3 of its 4
///    cardinal walkable neighbors by > `0.18 m` (e.g. a narrow flared post base).
/// 3. **Obstacle height inpainting:** fills every `solid = 1.0` cell's `ground_y` by averaging its
///    surrounding walkable floor height (so a pillar on a raised terrace stays at terrace height
///    instead of dipping into a pit).
/// 4. **Bilateral walkable smoothing:** one gentle 3×3 pass across smooth walkable neighbors
///    removes stair quantization jaggies without bleeding across cliffs.
#[must_use]
pub fn filter_height_field(raw: &[RawGroundSample], size: usize, ref_y: f32) -> Vec<[f32; 2]> {
    let n = size * size;
    if n == 0 || raw.len() != n {
        return vec![[ref_y, 0.0]; n];
    }
    let reachable = bfs_walkable(raw, size, ref_y);
    let mut heights = vec![ref_y; n];
    let mut solid = vec![false; n];
    for i in 0..n {
        if reachable[i] {
            heights[i] = raw[i].y;
        } else {
            solid[i] = true;
        }
    }
    flatten_isolated_spikes(&mut heights, &mut solid, size);
    inpaint_solid_heights(&mut heights, &solid, size);
    smooth_walkable_heights(&heights, &solid, size, ref_y)
}

fn cardinal_neighbors(idx: usize, x: usize, z: usize, size: usize) -> [Option<usize>; 4] {
    [
        (x > 0).then(|| idx - 1),
        (x + 1 < size).then(|| idx + 1),
        (z > 0).then(|| idx - size),
        (z + 1 < size).then(|| idx + size),
    ]
}

fn bfs_walkable(raw: &[RawGroundSample], size: usize, ref_y: f32) -> Vec<bool> {
    let n = raw.len();
    let mut reachable = vec![false; n];
    let mut queue: Vec<usize> = Vec::with_capacity(n);
    for (i, s) in raw.iter().enumerate() {
        if s.walkable && (s.y - ref_y).abs() <= FLOOR_SEED_BAND_M {
            reachable[i] = true;
            queue.push(i);
        }
    }
    if queue.is_empty()
        && let Some((best_i, _)) = raw
            .iter()
            .enumerate()
            .filter(|(_, s)| s.walkable)
            .min_by(|(_, a), (_, b)| (a.y - ref_y).abs().total_cmp(&(b.y - ref_y).abs()))
    {
        reachable[best_i] = true;
        queue.push(best_i);
    }

    let mut head = 0usize;
    while head < queue.len() {
        let idx = queue[head];
        head += 1;
        let cur_y = raw[idx].y;
        for nb in cardinal_neighbors(idx, idx % size, idx / size, size).into_iter().flatten() {
            if !reachable[nb] && raw[nb].walkable && (raw[nb].y - cur_y).abs() <= MAX_WALKABLE_STEP_M {
                reachable[nb] = true;
                queue.push(nb);
            }
        }
    }
    reachable
}

fn flatten_isolated_spikes(heights: &mut [f32], solid: &mut [bool], size: usize) {
    let mut fixes: Vec<(usize, f32, bool)> = Vec::new();
    for z in 0..size {
        for x in 0..size {
            let idx = z * size + x;
            if solid[idx] {
                continue;
            }
            let h = heights[idx];
            let mut lower_vals = [0.0f32; 4];
            let mut lower_cnt = 0usize;
            for nb in cardinal_neighbors(idx, x, z, size).into_iter().flatten() {
                if !solid[nb] && h - heights[nb] > ISOLATED_SPIKE_M {
                    lower_vals[lower_cnt] = heights[nb];
                    lower_cnt += 1;
                }
            }
            if lower_cnt >= 3 {
                lower_vals[..lower_cnt].sort_by(f32::total_cmp);
                let med = lower_vals[lower_cnt / 2];
                fixes.push((idx, med, h - med > ISOLATED_SOLID_M));
            }
        }
    }
    for (idx, med, mark_solid) in fixes {
        heights[idx] = med;
        if mark_solid {
            solid[idx] = true;
        }
    }
}

fn inpaint_solid_heights(heights: &mut [f32], solid: &[bool], size: usize) {
    let mut filled: Vec<bool> = solid.iter().map(|&s| !s).collect();
    let size_i = size.cast_signed();
    for _ in 0..6 {
        let mut updates: Vec<(usize, f32)> = Vec::new();
        for z in 0..size {
            for x in 0..size {
                let idx = z * size + x;
                if filled[idx] {
                    continue;
                }
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for dz in -1isize..=1 {
                    let nz = z.cast_signed() + dz;
                    if nz < 0 || nz >= size_i {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dz == 0 {
                            continue;
                        }
                        let nx = x.cast_signed() + dx;
                        if nx < 0 || nx >= size_i {
                            continue;
                        }
                        let nidx = nz.cast_unsigned() * size + nx.cast_unsigned();
                        if filled[nidx] {
                            sum += heights[nidx];
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    updates.push((idx, sum / cnt));
                }
            }
        }
        if updates.is_empty() {
            break;
        }
        for (idx, y) in updates {
            heights[idx] = y;
            filled[idx] = true;
        }
    }
}

fn smooth_walkable_heights(heights: &[f32], solid: &[bool], size: usize, ref_y: f32) -> Vec<[f32; 2]> {
    let mut out = vec![[ref_y, 0.0]; heights.len()];
    for z in 0..size {
        for x in 0..size {
            let idx = z * size + x;
            let h = heights[idx];
            if solid[idx] {
                out[idx] = [h, 1.0];
                continue;
            }
            let mut sum = h * 0.5;
            let mut w = 0.5f32;
            for nb in cardinal_neighbors(idx, x, z, size).into_iter().flatten() {
                if !solid[nb] && (heights[nb] - h).abs() <= MAX_WALKABLE_STEP_M {
                    sum += heights[nb] * 0.125;
                    w += 0.125;
                }
            }
            out[idx] = [sum / w, 0.0];
        }
    }
    out
}

/// Builds a fluid impulse for a moving character body (feet in render space, horizontal velocity in m/s).
///
/// Returns `None` if the character is too high above the fog blanket or `push <= 0`.
#[must_use]
pub fn pack_body_impulse(
    feet_render: Vec3,
    vel_xz: Vec2,
    capsule_radius_m: f32,
    ground_y: f32,
    fog_height_m: f32,
    push: f32,
) -> Option<Impulse> {
    if push <= 0.0 {
        return None;
    }
    let height_above_floor = feet_render.y - ground_y;
    if height_above_floor > fog_height_m + 0.4 || height_above_floor < -1.5 {
        return None;
    }
    let immersion = (1.0 - (height_above_floor / (fog_height_m + 0.4)).clamp(0.0, 1.0)).max(0.15);
    let speed = vel_xz.length();
    // Standing still produces no push or clearing, so the mist settles gently back around the legs.
    if speed < 0.12 {
        return None;
    }
    let move_factor = ((speed - 0.12) / 3.4).clamp(0.0, 1.3);
    // Walking through deep fog only disturbs a fraction of the column height rather than flattening it.
    let height_fraction = (0.85 / fog_height_m.max(0.45)).clamp(0.40, 1.15);
    let vel = vel_xz * (1.35 * push * immersion);
    Some(Impulse {
        pos_xz: Vec2::new(feet_render.x, feet_render.z),
        vel_xz: vel.clamp_length_max(18.0),
        radius_m: (capsule_radius_m * 0.95 + 0.08 * move_factor).clamp(0.24, 0.54),
        clear: (0.36 * move_factor * height_fraction).min(0.46) * immersion,
        swirl: (0.45 * move_factor * push).min(0.88) * immersion,
        radial: (0.22 * move_factor) * push * immersion,
    })
}

/// Converts a sword swing's swept blade rays (`(origin_world, reach_vec)` in tick order) into up to
/// `max_out` fluid impulses along the blade arc.
pub fn pack_blade_impulses(
    rays: &[(WorldPos, Vec3)],
    origin: WorldPos,
    ground_y: f32,
    fog_height_m: f32,
    push: f32,
    max_out: usize,
    out: &mut Vec<Impulse>,
) {
    if push <= 0.0 || rays.is_empty() || max_out == 0 {
        return;
    }
    // Extract mid-blade and tip points in render space; sword swings happen ~0.5..1.6 m above the floor
    // so we allow generous vertical reach into ground fog (air downdraft from a slash parts mist below!).
    let max_reach_y = ground_y + fog_height_m + 1.35;
    let points: Vec<Vec3> = rays
        .iter()
        .map(|&(from, reach)| {
            let p = origin.delta_f32(from);
            // Weight toward outer 75% of the blade where tip speed is highest.
            p + reach * 0.78
        })
        .collect();
    let count = points.len();
    let step = (count / max_out).max(1);
    let mut added = 0;
    for i in (0..count).step_by(step) {
        if added >= max_out {
            break;
        }
        let p = points[i];
        if p.y > max_reach_y || p.y < ground_y - 1.0 {
            continue;
        }
        // Tangent direction of the slash from neighbouring swept samples.
        let prev = points[i.saturating_sub(1)];
        let next = points[(i + 1).min(count - 1)];
        let tangent = Vec2::new(next.x - prev.x, next.z - prev.z);
        let dir = tangent.try_normalize().unwrap_or_else(|| {
            let r = rays[i].1;
            Vec2::new(r.x, r.z).try_normalize().unwrap_or(Vec2::X)
        });
        let height_atten = (1.0 - ((p.y - (ground_y + fog_height_m)).max(0.0) / 1.35)).clamp(0.25, 1.0);
        let slash_speed = (10.5 * push * height_atten).min(24.0);
        out.push(Impulse {
            pos_xz: Vec2::new(p.x, p.z),
            vel_xz: dir * slash_speed,
            radius_m: 0.58,
            clear: (0.86 * height_atten * push.min(1.5)).min(0.95),
            swirl: (0.95 * height_atten * push.min(1.5)).min(1.0),
            radial: 2.5 * push * height_atten,
        });
        added += 1;
    }
}
