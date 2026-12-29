//! Closed convex cells (`cells.js`). Faces wind outwards and remember what lies across them. A common face carries load, a common point
//! or edge never does.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::matter::{Matter, Pattern, Recipe};
use crate::stream::Stream;

/// What lies across a face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
    Base,
    Top,
    Back,
    Front,
    /// Mortar: bricks lie across it, more than one (see [`Cell::links`]).
    Joint,
    /// The cell of that id.
    Cell(u32),
}

impl Side {
    /// A side of the whole thing.
    #[must_use]
    pub const fn is_outer(self) -> bool {
        !matches!(self, Self::Joint | Self::Cell(_))
    }

    /// The broad front or back.
    #[must_use]
    pub const fn is_broad(self) -> bool {
        matches!(self, Self::Front | Self::Back)
    }
}

/// A flat convex face, its points turning left seen from outside.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub side: Side,
    pub points: Vec<DVec3>,
}

impl Face {
    fn new(side: Side, points: &[DVec3]) -> Self {
        Self { side, points: points.to_vec() }
    }
}

/// One convex piece of the whole.
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub id: u32,
    pub faces: Vec<Face>,
    /// Its centre of mass.
    pub at: DVec3,
    pub lo: DVec3,
    pub hi: DVec3,
    pub volume: f64,
    /// The cells it leans on or carries.
    pub links: Vec<u32>,
    /// The outer sides it touches.
    pub sides: Vec<Side>,
}

/// The six faces of the box from `lo` to `hi`: left, right, base, top, back, front.
#[must_use]
pub fn block(lo: DVec3, hi: DVec3) -> Vec<Face> {
    let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
    let (a, b, c, e) = (p(lo.x, lo.y, lo.z), p(hi.x, lo.y, lo.z), p(hi.x, hi.y, lo.z), p(lo.x, hi.y, lo.z));
    let (f, g, h, i) = (p(lo.x, lo.y, hi.z), p(hi.x, lo.y, hi.z), p(hi.x, hi.y, hi.z), p(lo.x, hi.y, hi.z));
    vec![
        Face::new(Side::Left, &[a, f, i, e]),
        Face::new(Side::Right, &[b, c, h, g]),
        Face::new(Side::Base, &[a, b, g, f]),
        Face::new(Side::Top, &[e, i, h, c]),
        Face::new(Side::Back, &[e, c, b, a]),
        Face::new(Side::Front, &[f, g, h, i]),
    ]
}

/// Two cut points closer than this are one, m (the sum of the distances along the axes).
const SAME: f64 = 1e-9; // tunables: const (tolerance of the arithmetic)

/// What is left of a convex body on the side of the plane `n . p = k` that `n` points away from. The new face lies on `side`: a loop of
/// the cut edges, sorted in the plane without sines.
#[must_use]
pub fn clip(faces: &[Face], n: DVec3, k: f64, side: Side) -> Vec<Face> {
    let mut next = Vec::with_capacity(faces.len() + 1);
    let mut rim: Vec<DVec3> = Vec::new();
    for f in faces {
        let Some(&last) = f.points.last() else { continue };
        let mut out = Vec::with_capacity(f.points.len() + 1);
        let (mut a, mut da) = (last, last.dot(n) - k);
        for &b in &f.points {
            let db = b.dot(n) - k;
            if (da > 0.0) != (db > 0.0) {
                let t = da / (da - db);
                let v = DVec3::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z));
                let found = rim.iter().find(|r| (v.x - r.x).abs() + (v.y - r.y).abs() + (v.z - r.z).abs() < SAME).copied();
                out.push(found.unwrap_or(v));
                if found.is_none() {
                    rim.push(v);
                }
            }
            if db <= 0.0 {
                out.push(b);
            }
            (a, da) = (b, db);
        }
        if out.len() >= 3 {
            next.push(Face { side: f.side, points: out });
        }
    }
    if rim.len() >= 3 {
        next.push(Face { side, points: around(&rim, n) });
    }
    next
}

/// `rim` in its order around the direction `n`.
#[allow(clippy::cast_precision_loss)] // a handful of points
fn around(rim: &[DVec3], n: DVec3) -> Vec<DVec3> {
    let mut centre = DVec3::ZERO;
    for p in rim {
        centre += *p / rim.len() as f64;
    }
    let u = rim[0] - centre;
    let v = n.cross(u);
    // By half turn, then by the turn between two. Sorted by hand: points that nearly coincide are no total order.
    let mut order: Vec<(DVec3, f64, f64, bool)> = Vec::with_capacity(rim.len());
    for &p in rim {
        let r = p - centre;
        let (x, y) = (r.dot(u), r.dot(v));
        let late = y < 0.0 || y == 0.0 && x < 0.0;
        let after = |o: &(DVec3, f64, f64, bool)| if o.3 == late { o.2 * x - y * o.1 > 0.0 } else { o.3 };
        let place = order.iter().rposition(|o| !after(o)).map_or(0, |i| i + 1);
        order.insert(place, (p, x, y, late));
    }
    order.into_iter().map(|o| o.0).collect()
}

impl Cell {
    /// The cell of `faces`, measured: signed tetrahedra about a point of its own keep slivers accurate.
    #[must_use]
    pub fn new(id: u32, faces: Vec<Face>) -> Self {
        let origin = faces.first().and_then(|f| f.points.first()).copied().unwrap_or_default();
        let (mut sum, mut lo, mut hi, mut total) = (DVec3::ZERO, DVec3::INFINITY, DVec3::NEG_INFINITY, 0.0);
        let (mut links, mut sides) = (Vec::new(), Vec::new());
        for f in &faces {
            match f.side {
                Side::Cell(other) => links.push(other),
                Side::Joint => {}
                side => sides.push(side),
            }
            for p in &f.points {
                lo = lo.min(*p);
                hi = hi.max(*p);
            }
            let a = f.points[0] - origin;
            for pair in f.points[1..].windows(2) {
                let (b, c) = (pair[0] - origin, pair[1] - origin);
                let volume = a.dot(b.cross(c));
                total += volume;
                sum += volume * (a + b + c);
            }
        }
        Self { id, faces, at: origin + sum / (4.0 * total), lo, hi, volume: total / 6.0, links, sides }
    }

    /// Whether `p` lies in it, a hair of slack included.
    #[must_use]
    pub fn contains(&self, p: DVec3) -> bool {
        const SLACK: f64 = 1e-6; // tunables: const (tolerance of the arithmetic)
        if (0..3).any(|j| p[j] < self.lo[j] - SLACK || p[j] > self.hi[j] + SLACK) {
            return false;
        }
        self.faces.iter().all(|f| {
            let (a, b, d) = (f.points[0], f.points[1], f.points[2]);
            let n = (b - a).cross(d - a);
            (p - a).dot(n) <= SLACK * n.length()
        })
    }

    /// Every corner once.
    #[must_use]
    pub fn corners(&self) -> Vec<DVec3> {
        let mut out: Vec<DVec3> = Vec::new();
        for p in self.faces.iter().flat_map(|f| &f.points) {
            if !out.contains(p) {
                out.push(*p);
            }
        }
        out
    }
}

/// `v` as a count, at least 1.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // below the caps of a recipe, or cut to `u32` by the cast
fn count(v: f64) -> u32 {
    v.max(1.0) as u32
}

/// The original's rounding: a half goes up.
fn round(v: f64) -> f64 {
    (v + 0.5).floor()
}

/// The cells of `recipe`. `hit` starts the fan of a [`Pattern::Radial`] pane; without it the pane is one cell.
#[must_use]
pub fn cook(recipe: &Recipe, hit: Option<DVec3>) -> Vec<Cell> {
    match recipe.matter.pattern {
        Pattern::Radial => radial(recipe, hit),
        Pattern::Courses => courses(recipe),
        Pattern::Grain | Pattern::Aggregate => aggregate(recipe),
    }
}

/// Rows with half a brick at alternate ends. Only real overlaps between two rows join, so that the rows interlock.
fn courses(recipe: &Recipe) -> Vec<Cell> {
    let Recipe { matter: Matter { pitch, limit, .. }, size, .. } = recipe;
    let (w, h, d, limit) = (size.x, size.y, size.z, f64::from(*limit));
    let (mut nx, mut ny) = (round(w / pitch).max(1.0), round(h / (pitch * 0.38)).max(1.0));
    let scale = ((nx + 0.5) * ny / limit).sqrt().max(1.0);
    nx = (nx / scale).floor().max(1.0);
    ny = (ny / scale).floor().max(1.0);
    nx = nx.min(limit);
    ny = ny.min(((limit + 0.5) / (nx + 0.5)).floor());
    let (across, rows) = (count(nx), count(ny));
    let mut cells: Vec<Cell> = Vec::new();
    let mut below: Vec<u32> = Vec::new();
    for row in 0..rows {
        let (y, y_top) = (h * (f64::from(row) / ny - 0.5), h * (f64::from(row + 1) / ny - 0.5));
        let odd = row % 2;
        let mut here = Vec::new();
        for i in 0..across + odd {
            let shift = f64::from(odd) * 0.5;
            let x = w * ((f64::from(i) - shift).max(0.0) / nx - 0.5);
            let x_end = w * ((f64::from(i) + 1.0 - shift).min(nx) / nx - 0.5);
            let mut faces = block(DVec3::new(x, y, -d / 2.0), DVec3::new(x_end, y_top, d / 2.0));
            for (face, inside) in faces.iter_mut().zip([i > 0, i + 1 < across + odd, row > 0, row + 1 < rows]) {
                if inside {
                    face.side = Side::Joint;
                }
            }
            let id = index(cells.len());
            let mut c = Cell::new(id, faces);
            let under = (i.saturating_sub(1)..=i + 1).filter_map(|j| below.get(j as usize).copied()).filter(|&b| {
                let b = &cells[b as usize];
                b.hi.x > x && b.lo.x < x_end
            });
            let joined: Vec<u32> = here.last().copied().into_iter().chain(under).collect();
            for &other in &joined {
                cells[other as usize].links.push(id);
            }
            c.links = joined;
            cells.push(c);
            here.push(id);
        }
        below = here;
    }
    cells
}

/// A place in a list as an id.
fn index(i: usize) -> u32 {
    u32::try_from(i).unwrap_or(u32::MAX)
}

/// How much longer splinters are along the grain, and how much narrower across.
const GRAIN: DVec3 = DVec3::new(5.8, 0.63, 1.0); // tunables: const (the shape of the pattern, Overclock.js e2c84df cells.js)

/// Voronoi cells in all three directions. Space is stretched back along the grain for long splinters. In a thick block sites also lie
/// deep inside the material.
fn aggregate(recipe: &Recipe) -> Vec<Cell> {
    let Recipe { matter: Matter { pitch, limit, pattern, .. }, size, seed } = recipe;
    let grain = *pattern == Pattern::Grain;
    let stretch = if grain { GRAIN } else { DVec3::ONE };
    let dims = *size / stretch;
    let mut rng = Stream::new(*seed);
    let counts = |p: f64| dims.to_array().map(|s| round(s / p).max(1.0));
    let mut scale = *pitch;
    let mut grid = counts(scale);
    while grid[0] * grid[1] * grid[2] > f64::from(*limit) {
        scale *= 1.05;
        grid = counts(scale);
    }
    let n = grid.map(count);
    let total = n[0] * n[1] * n[2];
    let sites: Vec<DVec3> = (0..total)
        .map(|i| {
            let mut index = i;
            let mut at = DVec3::ZERO;
            for j in 0..3 {
                let t = index % n[j];
                index /= n[j];
                at[j] = ((f64::from(t) + 0.12 + 0.76 * rng.draw()) / grid[j] - 0.5) * dims[j];
            }
            at
        })
        .collect();
    // Every box of the grid holds a site, so every point has one within a diagonal of a box: two sites further apart than two
    // diagonals never share a face. Only that neighbourhood is visited.
    let step = dims / DVec3::from_array(grid);
    let diameter2 = 4.0 * step.dot(step);
    let reach = step.to_array().map(|s| count((diameter2.sqrt() / s).ceil()));
    (0..total)
        .map(|id| {
            let a = sites[id as usize];
            let own = [id % n[0], id / n[0] % n[1], id / (n[0] * n[1])];
            let span = |j: usize| own[j].saturating_sub(reach[j])..=(own[j] + reach[j]).min(n[j] - 1);
            let mut order: Vec<(u32, f64)> = Vec::new();
            for k in span(2) {
                for j in span(1) {
                    for l in span(0) {
                        let i = (k * n[1] + j) * n[0] + l;
                        let d2 = (sites[i as usize] - a).length_squared();
                        if i != id && d2 <= diameter2 {
                            order.push((i, d2));
                        }
                    }
                }
            }
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            // Near sites first. Once the furthest corner is nearer than the bisector, nothing further away can cut.
            let mut faces = block(-dims / 2.0, dims / 2.0);
            let mut radius2 = f64::INFINITY;
            for (i, d2) in order {
                if d2 > 4.0 * radius2 {
                    break;
                }
                let n = sites[i as usize] - a;
                let k = n.dot(a) + d2 / 2.0;
                if !faces.iter().any(|f| f.points.iter().any(|p| p.dot(n) > k)) {
                    continue;
                }
                faces = clip(&faces, n, k, Side::Cell(i));
                radius2 = faces.iter().flat_map(|f| &f.points).map(|p| (*p - a).length_squared()).fold(0.0, f64::max);
            }
            if grain {
                for p in faces.iter_mut().flat_map(|f| &mut f.points) {
                    *p *= stretch;
                }
            }
            Cell::new(id, faces)
        })
        .collect()
}

/// A hit starts a fan. Every spoke ends on the rim, one in each corner. Neighbours share the points of each uneven ring. The little
/// wedges in the middle go to grit first.
fn radial(recipe: &Recipe, hit: Option<DVec3>) -> Vec<Cell> {
    let Recipe { matter: Matter { pitch, limit, .. }, size, seed } = recipe;
    let (w, h, d) = (size.x, size.y, size.z);
    let Some(hit) = hit else { return vec![Cell::new(0, block(-*size / 2.0, *size / 2.0))] };
    let mut rng = Stream::new(*seed);
    let edge = [Side::Base, Side::Right, Side::Top, Side::Left];
    let centre = [(w, hit.x), (h, hit.y)].map(|(v, at)| at.max(-0.49 * v).min(0.49 * v));
    let corners = [[-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], [-w / 2.0, h / 2.0]];
    let spokes = f64::from(*limit).min(round((w + h) / pitch).clamp(4.0, 48.0));
    let half = (spokes / 2.0).floor();
    let nx = (half - 1.0).min(round(spokes * 0.5 * w / (w + h)).max(1.0));
    let (mut rim, mut sides) = (Vec::new(), Vec::new());
    for j in 0..4 {
        let (a, b) = (corners[j], corners[(j + 1) % 4]);
        let n = if j % 2 == 1 { half - nx } else { nx };
        for i in 0..count(n) {
            let aside = if i > 0 { 0.64 * (rng.draw() - 0.5) } else { 0.0 };
            let t = (f64::from(i) + aside) / n;
            rim.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            sides.push(edge[j]);
        }
    }
    let n = index(rim.len());
    let rings = count((f64::from(*limit) / f64::from(n)).floor().min((round((w + h) / 4.0 / pitch) + 1.0).max(1.0)).min(16.0));
    let mut cells = Vec::new();
    let mut inner: Vec<[f64; 2]> = Vec::new();
    for row in 0..rings {
        let outer: Vec<[f64; 2]> = rim
            .iter()
            .map(|p| {
                // A number is drawn for the last ring too, as the original does.
                let t = (f64::from(row) + 1.0 + 0.66 * (rng.draw() - 0.5)) / f64::from(rings);
                if row + 1 == rings { *p } else { [centre[0] + (p[0] - centre[0]) * t * t, centre[1] + (p[1] - centre[1]) * t * t] }
            })
            .collect();
        for i in 0..n {
            let (j, id) = ((i + 1) % n, index(cells.len()));
            let (at, to) = (i as usize, j as usize);
            let polygon = if row > 0 { vec![inner[at], outer[at], outer[to], inner[to]] } else { vec![centre, outer[at], outer[to]] };
            let front: Vec<DVec3> = polygon.iter().map(|p| DVec3::new(p[0], p[1], d / 2.0)).collect();
            let back: Vec<DVec3> = polygon.iter().map(|p| DVec3::new(p[0], p[1], -d / 2.0)).collect();
            let across = [
                Side::Cell(row * n + (i + n - 1) % n),
                if row + 1 == rings { sides[at] } else { Side::Cell(id + n) },
                Side::Cell(row * n + j),
                Side::Cell(id.wrapping_sub(n)),
            ];
            let mut faces: Vec<Face> = (0..front.len())
                .map(|k| {
                    let l = (k + 1) % front.len();
                    Face::new(across[k], &[front[k], back[k], back[l], front[l]])
                })
                .collect();
            faces.push(Face { side: Side::Front, points: front });
            faces.push(Face { side: Side::Back, points: back.into_iter().rev().collect() });
            cells.push(Cell::new(id, faces));
        }
        inner = outer;
    }
    cells
}
