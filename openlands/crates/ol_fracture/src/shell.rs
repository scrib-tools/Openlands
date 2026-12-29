//! Hollow things of any form (pots, crates, barrels): the object's own mesh as pieces (spec "The gap"). Ours, not the original's, which
//! breaks boxes only; the cutting is its [`clip`].
//!
//! - **Slabs**: corners at one place are one ([`WELD`]). Each is pushed inwards so that the wall is as thick across each of its
//!   faces (less where the inner side would turn over), so every triangle becomes a slab and neighbours share their sides. No closed
//!   mesh is needed.
//! - **Cells** ([`arrange`]): convex, and together they fill the bounds: the box's six sides each cooked as a board ([`Cut::Faces`]),
//!   staves about y with sawn ends ([`Cut::Staves`]), or the material's own pattern through the whole ([`Cut::Body`]).
//! - **Shards** ([`shards`]): every slab cut by every cell it touches. The outer face keeps the object's texture place, normal and
//!   colour, interpolated in its triangle. The inner face, the cuts and the rim of an opening are the inside: flat, with places in metres.
//!   The sides between two slabs are left out: a cell cuts both alike, so they never show.

use std::collections::{BTreeMap, HashMap};

use glam::{DMat3, DVec3, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::cells::{Cell, Face, Side, block, clip, cook};
use crate::matter::Recipe;
use crate::stream::Stream;

/// A corner of the object's mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Corner {
    pub at: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
    pub colour: Vec4,
    /// Along u, and the side v is on; nought: the mesh has none.
    pub tangent: Vec4,
}

/// The object's mesh: triangles by their corners, and which surface each has.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skin {
    pub corners: Vec<Corner>,
    pub triangles: Vec<[u32; 3]>,
    /// Beside `triangles`: a number of the caller's (its material).
    pub surfaces: Vec<u32>,
}

/// How a thing's cells lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cut {
    /// Six sides, each cut as its material breaks, the grain along the longer way.
    Faces,
    /// Boards around, `sides` of them, each snapped once, and two ends of `ends` boards. It stands on its end.
    Staves { sides: u8, ends: u8 },
    /// Through the whole, as its material breaks.
    Body,
}

/// Triangles with one surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub corners: Vec<Corner>,
    pub triangles: Vec<[u32; 3]>,
}

/// A piece: its corners lie about [`Cell::at`].
#[derive(Clone, Debug, PartialEq)]
pub struct Shard {
    /// Its cell, measured by the piece itself: place, bounds and volume are the shell's in it, its faces are the whole cell's.
    pub cell: Cell,
    /// The object's own skin, by surface.
    pub outer: BTreeMap<u32, Part>,
    /// What was inside. The uv are metres.
    pub inside: Part,
    /// Every corner, for a collision hull.
    pub points: Vec<Vec3>,
}

/// Corners closer than this are one, m.
const WELD: f64 = 1e-4; // tunables: const (tolerance of the data)
/// At a sharp edge the inner corner lies at most `1 / EDGE` walls away.
const EDGE: f64 = 0.35; // tunables: const (keeps a sharp edge's corner from running away)
/// How often a wall is halved where its inner side turns over.
const HALVINGS: u32 = 6; // tunables: const (a bound)
/// A slab's part smaller than this is no piece, m3.
const NOTHING: f64 = 1e-12; // tunables: const (tolerance of the arithmetic)

/// A half space: what lies where `n . p <= k`, and what is beyond.
type Plane = (DVec3, f64, Side);

/// `cell` cut down by `planes`.
fn carve(faces: Vec<Face>, planes: impl IntoIterator<Item = Plane>) -> Vec<Face> {
    planes.into_iter().fold(faces, |f, (n, k, side)| if f.is_empty() { f } else { clip(&f, n, k, side) })
}

/// The plane of a flat face, outwards.
fn plane_of(f: &Face) -> Option<Plane> {
    let last = f.points.last()?;
    let mut n = DVec3::ZERO;
    let mut from = *last;
    for &p in &f.points {
        n += (from - f.points[0]).cross(p - f.points[0]);
        from = p;
    }
    let n = n.try_normalize()?;
    Some((n, n.dot(f.points[0]), f.side))
}

/// Moves the ids of a board's cells past those before it.
fn shifted(side: Side, by: u32) -> Side {
    if let Side::Cell(i) = side { Side::Cell(i + by) } else { side }
}

/// The cells of a thing of `recipe.size` about its middle, laid out by `cut`. `wall`: how thick it is, m. They touch and fill the box;
/// some may hold nothing of the thing.
#[must_use]
pub fn arrange(recipe: &Recipe, cut: Cut, wall: f64) -> Vec<Cell> {
    match cut {
        Cut::Body => cook(recipe, None),
        Cut::Faces => boards(recipe, wall),
        Cut::Staves { sides, ends } => staves(recipe, u32::from(sides.max(3)), u32::from(ends.max(1))),
    }
}

fn number(cells: &[Cell]) -> u32 {
    u32::try_from(cells.len()).unwrap_or(u32::MAX)
}

fn boards(recipe: &Recipe, wall: f64) -> Vec<Cell> {
    let half = recipe.size / 2.0;
    let mut out = Vec::new();
    for (n, (axis, way)) in (0u32..).zip([(0, -1.0), (0, 1.0), (2, -1.0), (2, 1.0), (1, -1.0), (1, 1.0)]) {
        let out_way = DVec3::AXES[axis] * way;
        // The part of the box that is nearest to this side: mitred at the edges.
        let mut region = vec![(-out_way, 0.0, Side::Joint)];
        for other in (0..3).filter(|o| *o != axis) {
            for w in [-1.0, 1.0] {
                region.push((DVec3::AXES[other] * w - out_way, half[other] - half[axis], Side::Joint));
            }
        }
        let faces = carve(block(-half, half), region);
        if faces.len() < 4 {
            continue;
        }
        let (p, q) = ((axis + 1) % 3, (axis + 2) % 3);
        let (long, short) = if recipe.size[p] >= recipe.size[q] { (p, q) } else { (q, p) };
        let size = DVec3::new(recipe.size[long], recipe.size[short], wall.clamp(0.002, recipe.size[axis]));
        let board = Recipe { size, seed: recipe.seed.wrapping_add(n), ..recipe.clone() };
        // A board lies at the outside of its side; its own planes go on through the region.
        let to_box = |v: DVec3| DVec3::AXES[long] * v.x + DVec3::AXES[short] * v.y + out_way * v.z;
        let middle = out_way * (half[axis] - size.z / 2.0);
        let before = number(&out);
        for c in cook(&board, None) {
            let planes = c.faces.iter().filter(|f| !f.side.is_outer()).filter_map(plane_of);
            let planes = planes.map(|(n, k, side)| (to_box(n), k + to_box(n).dot(middle), shifted(side, before)));
            let id = before + c.id;
            // A cell outside of its region keeps its number: the others name it.
            out.push(cell_or_nothing(id, carve(faces.clone(), planes)));
        }
    }
    out
}

fn cell_or_nothing(id: u32, faces: Vec<Face>) -> Cell {
    if faces.len() < 4 {
        let nought = DVec3::ZERO;
        return Cell { id, faces: Vec::new(), at: nought, lo: nought, hi: nought, volume: 0.0, links: Vec::new(), sides: Vec::new() };
    }
    Cell::new(id, faces)
}

fn staves(recipe: &Recipe, sides: u32, ends: u32) -> Vec<Cell> {
    let half = recipe.size / 2.0;
    let mut rng = Stream::new(recipe.seed);
    let faces = block(-half, half);
    // The way each stave looks, a little uneven, and how far out it lies. A place belongs to the stave it is furthest out for, or to an
    // end where it is nearer to that: so the cells fill the box whatever the ways are.
    let turn = std::f64::consts::TAU / f64::from(sides);
    let ways: Vec<(DVec3, f64)> = (0..sides)
        .map(|i| {
            let angle = (f64::from(i) + 0.3 * (rng.draw() - 0.5)) * turn;
            let rim = DVec3::new(angle.cos() * half.x, 0.0, angle.sin() * half.z);
            (rim.normalize_or_zero(), rim.length())
        })
        .collect();
    let mut out: Vec<Cell> = Vec::new();
    for (i, &(way, reach)) in (0u32..).zip(&ways) {
        // Snapped at some height, askew.
        let tilt = DVec3::new(0.7 * (rng.draw() - 0.5), 1.0, 0.7 * (rng.draw() - 0.5)).normalize();
        let snap = tilt.dot(way * reach + DVec3::Y * half.y * 1.1 * (rng.draw() - 0.5));
        for up in [false, true] {
            let id = number(&out);
            let others = (0u32..).zip(&ways).filter(|(j, _)| *j != i);
            let mut planes: Vec<Plane> =
                others.map(|(j, &(w, r))| (w - way, r - reach, Side::Cell(j * 2 + u32::from(up)))).collect();
            planes.extend([DVec3::Y, DVec3::NEG_Y].map(|y| (y - way, half.y - reach, Side::Joint)));
            planes.push(if up { (-tilt, -snap, Side::Cell(id - 1)) } else { (tilt, snap, Side::Cell(id + 1)) });
            out.push(cell_or_nothing(id, carve(faces.clone(), planes)));
        }
    }
    for y in [DVec3::NEG_Y, DVec3::Y] {
        let rim = ways.iter().map(|&(way, reach)| (way - y, reach - half.y, Side::Joint));
        let end = carve(faces.clone(), rim.chain([(-y, 0.0, Side::Joint)]));
        let saw = |k: u32| recipe.size.x * (f64::from(k) / f64::from(ends) - 0.5);
        for k in 0..ends {
            let id = number(&out);
            let from = (k > 0).then(|| (DVec3::NEG_X, -saw(k), Side::Cell(id - 1)));
            let to = (k + 1 < ends).then(|| (DVec3::X, saw(k + 1), Side::Cell(id + 1)));
            out.push(cell_or_nothing(id, carve(end.clone(), from.into_iter().chain(to))));
        }
    }
    out
}

/// The way from a corner where faces of these normals meet to the outside, as long as the wall is thick there when it measures 1 across
/// each of the faces: the mitre of a crate's corner, the plain normal on a round pot. Least squares where they cannot all have it.
fn inwards(normals: &[DVec3]) -> DVec3 {
    const FLAT: f64 = 1e-6; // tunables: const (tolerance of the arithmetic)
    let mut own: Vec<DVec3> = Vec::new();
    for n in normals {
        if !own.iter().any(|o| o.abs_diff_eq(*n, 1e-3)) {
            own.push(*n);
        }
    }
    let outer = |n: DVec3| DMat3::from_cols(n * n.x, n * n.y, n * n.z);
    let sum = own.iter().fold(DMat3::from_diagonal(DVec3::splat(FLAT)), |m, n| m + outer(*n));
    let way = sum.inverse() * own.iter().sum::<DVec3>();
    way.clamp_length_max(1.0 / EDGE)
}

/// The mesh with one corner per place, and each corner's place on the inner side.
struct Walls {
    /// Triangles by welded corners, turning left seen from outside, and the one each came from.
    triangles: Vec<([usize; 3], usize)>,
    outer: Vec<DVec3>,
    inner: Vec<DVec3>,
    /// How many triangles meet at an edge.
    edges: HashMap<(usize, usize), u32>,
}

#[allow(clippy::cast_possible_truncation)] // a place in tenths of a millimetre
fn cube_of(p: DVec3) -> [i64; 3] {
    p.to_array().map(|v| (v / WELD).round() as i64)
}

fn edge(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

impl Walls {
    fn new(skin: &Skin, middle: DVec3, wall: f64) -> Self {
        let mut places: HashMap<[i64; 3], usize> = HashMap::new();
        let mut outer: Vec<DVec3> = Vec::new();
        let welded: Vec<usize> = skin
            .corners
            .iter()
            .map(|c| {
                let p = c.at.as_dvec3() - middle;
                *places.entry(cube_of(p)).or_insert_with(|| {
                    outer.push(p);
                    outer.len() - 1
                })
            })
            .collect();
        let mut triangles = Vec::new();
        let mut edges = HashMap::new();
        let mut around: Vec<Vec<DVec3>> = vec![Vec::new(); outer.len()];
        for (from, t) in skin.triangles.iter().enumerate() {
            let own = t.map(|i| i as usize);
            let mut w = own.map(|i| welded[i]);
            let normal_of = |w: [usize; 3]| (outer[w[1]] - outer[w[0]]).cross(outer[w[2]] - outer[w[0]]);
            let Some(mut n) = normal_of(w).try_normalize() else { continue };
            // The normals say which side is out.
            if own.iter().map(|&i| skin.corners[i].normal.as_dvec3()).sum::<DVec3>().dot(n) < 0.0 {
                w.swap(1, 2);
                n = -n;
            }
            for (i, &c) in w.iter().enumerate() {
                around[c].push(n);
                *edges.entry(edge(c, w[(i + 1) % 3])).or_insert(0) += 1;
            }
            triangles.push((w, from));
        }
        let way: Vec<DVec3> = around.iter().map(|normals| inwards(normals)).collect();
        let mut depth = vec![wall; outer.len()];
        for _ in 0..HALVINGS {
            let place = |c: usize| outer[c] - way[c] * depth[c];
            let turned = triangles.iter().filter(|(w, _)| {
                let [a, b, c] = w.map(place);
                let n = (outer[w[1]] - outer[w[0]]).cross(outer[w[2]] - outer[w[0]]);
                (b - a).cross(c - a).dot(n) <= 0.0
            });
            let mut thin: Vec<usize> = turned.flat_map(|(w, _)| *w).collect();
            if thin.is_empty() {
                break;
            }
            thin.sort_unstable();
            thin.dedup();
            for c in thin {
                depth[c] *= 0.5;
            }
        }
        let inner = (0..outer.len()).map(|c| outer[c] - way[c] * depth[c]).collect();
        Self { triangles, outer, inner, edges }
    }

    /// The slab of a triangle: outside, inside, then its sides in halves. [`Side::Front`] is the skin, [`Side::Back`] the inner face,
    /// [`Side::Joint`] a side with a neighbour, [`Side::Top`] the rim of an opening.
    fn slab(&self, w: [usize; 3]) -> Vec<Face> {
        let (o, i) = (w.map(|c| self.outer[c]), w.map(|c| self.inner[c]));
        let mut faces = vec![Face { side: Side::Front, points: o.to_vec() }, Face { side: Side::Back, points: vec![i[0], i[2], i[1]] }];
        for a in 0..3 {
            let b = (a + 1) % 3;
            let shared = self.edges.get(&edge(w[a], w[b])).is_some_and(|n| *n > 1);
            let side = if shared { Side::Joint } else { Side::Top };
            // Both neighbours halve the side by the same diagonal.
            let halves = if w[a] < w[b] { [[o[a], i[a], i[b]], [o[a], i[b], o[b]]] } else { [[o[a], i[a], o[b]], [i[a], i[b], o[b]]] };
            faces.extend(halves.map(|t| Face { side, points: t.to_vec() }));
        }
        faces
    }
}

/// A triangle's corners, to find what lies between them.
struct Source {
    at: [DVec3; 3],
    corners: [Corner; 3],
    inverse: (DVec3, DVec3),
}

impl Source {
    fn new(at: [DVec3; 3], corners: [Corner; 3]) -> Self {
        let (u, v) = (at[1] - at[0], at[2] - at[0]);
        let n = u.cross(v);
        let size = n.length_squared().max(f64::MIN_POSITIVE);
        Self { at, corners, inverse: (v.cross(n) / size, n.cross(u) / size) }
    }

    #[allow(clippy::cast_possible_truncation)] // shares, and places of a mesh
    fn corner(&self, p: DVec3) -> Corner {
        let d = p - self.at[0];
        let (b, c) = (d.dot(self.inverse.0).clamp(0.0, 1.0) as f32, d.dot(self.inverse.1).clamp(0.0, 1.0) as f32);
        let a = 1.0 - b - c;
        let [x, y, z] = &self.corners;
        Corner {
            at: p.as_vec3(),
            normal: (x.normal * a + y.normal * b + z.normal * c).normalize_or(x.normal),
            uv: x.uv * a + y.uv * b + z.uv * c,
            colour: x.colour * a + y.colour * b + z.colour * c,
            tangent: (x.tangent.truncate() * a + y.tangent.truncate() * b + z.tangent.truncate() * c)
                .normalize_or_zero()
                .extend(x.tangent.w),
        }
    }
}

impl Part {
    fn fan(&mut self, corners: impl IntoIterator<Item = Corner>) {
        let first = u32::try_from(self.corners.len()).unwrap_or(u32::MAX);
        self.corners.extend(corners);
        let n = u32::try_from(self.corners.len()).unwrap_or(u32::MAX) - first;
        self.triangles.extend((2..n).map(|i| [first, first + i - 1, first + i]));
    }

    /// A flat face of the inside. The place on its picture is its place in the thing, in metres, seen along its steepest axis.
    fn flat(&mut self, points: &[DVec3], shade: f32) {
        let mut n = DVec3::ZERO;
        for pair in points[1..].windows(2) {
            n += (pair[0] - points[0]).cross(pair[1] - points[0]);
        }
        let Some(n) = n.try_normalize() else { return };
        let steep = n.abs();
        let (u, v) = (if steep.x > steep.z && steep.x >= steep.y { 2 } else { 0 }, if steep.y > steep.z && steep.y > steep.x { 2 } else { 1 });
        let colour = Vec4::new(shade, shade, shade, 1.0);
        // The picture lies along the axes u and v: the face's own way along u, and on which side v is.
        let (along, up) = (DVec3::AXES[u], DVec3::AXES[v]);
        let way = (along - n * n.dot(along)).normalize_or(along);
        let tangent = way.as_vec3().extend(if n.cross(way).dot(up) < 0.0 { -1.0 } else { 1.0 });
        self.fan(points.iter().map(|p| {
            let q = p.as_vec3();
            Corner { at: q, normal: n.as_vec3(), uv: Vec2::new(q[u], q[v]), colour, tangent }
        }));
    }
}

/// A piece while its slabs are gathered.
struct Gathered {
    cell: u32,
    outer: BTreeMap<u32, Part>,
    inside: Part,
    points: Vec<DVec3>,
    lo: DVec3,
    hi: DVec3,
    moment: DVec3,
    volume: f64,
    shade: f64,
    rng: Stream,
}

/// The pieces of the shell of `skin`, `wall` m thick, whose bounds' middle is `middle`: cut by `cells` ([`arrange`]), numbered anew in
/// their order without those that hold nothing. Places are about `middle`.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // shades, and places of a mesh
pub fn shards(skin: &Skin, middle: DVec3, wall: f64, cells: &[Cell], seed: u32) -> Vec<Shard> {
    let walls = Walls::new(skin, middle, wall);
    // What cuts a slab: the planes between cells, not the bounds'.
    let knives: Vec<Vec<Plane>> =
        cells.iter().map(|c| c.faces.iter().filter(|f| !f.side.is_outer()).filter_map(plane_of).collect()).collect();
    let mut found: BTreeMap<u32, Gathered> = BTreeMap::new();
    for &(w, from) in &walls.triangles {
        let slab = walls.slab(w);
        let own = skin.triangles[from].map(|i| skin.corners[i as usize]);
        let source = Source::new(own.map(|c| c.at.as_dvec3() - middle), own);
        let surface = skin.surfaces.get(from).copied().unwrap_or(0);
        let (lo, hi) = bounds(slab.iter().flat_map(|f| &f.points));
        for (c, knives) in cells.iter().zip(&knives) {
            let apart = c.faces.is_empty() || (c.lo - WELD).cmpgt(hi).any() || (c.hi + WELD).cmplt(lo).any();
            if apart && !knives.is_empty() {
                continue;
            }
            let cut = carve(slab.clone(), knives.iter().map(|&(n, k, _)| (n, k, Side::Base)));
            if cut.len() < 4 {
                continue;
            }
            let measured = Cell::new(c.id, cut);
            if measured.volume <= NOTHING {
                continue;
            }
            let piece = found.entry(c.id).or_insert_with(|| {
                let mut rng = Stream::new(seed ^ c.id.wrapping_mul(0x9e37_79b9));
                let shade = 0.8 + 0.38 * rng.draw();
                Gathered {
                    cell: c.id,
                    outer: BTreeMap::new(),
                    inside: Part::default(),
                    points: Vec::new(),
                    lo: DVec3::INFINITY,
                    hi: DVec3::NEG_INFINITY,
                    moment: DVec3::ZERO,
                    volume: 0.0,
                    shade,
                    rng,
                }
            });
            piece.volume += measured.volume;
            piece.moment += measured.at * measured.volume;
            piece.lo = piece.lo.min(measured.lo);
            piece.hi = piece.hi.max(measured.hi);
            for f in &measured.faces {
                match f.side {
                    Side::Front => piece.outer.entry(surface).or_default().fan(f.points.iter().map(|p| source.corner(*p))),
                    Side::Joint => {}
                    // The inner face has one shade, every cut its own.
                    Side::Back => piece.inside.flat(&f.points, piece.shade as f32),
                    _ => piece.inside.flat(&f.points, (piece.shade * (0.68 + 0.55 * piece.rng.draw())) as f32),
                }
                if f.side != Side::Joint {
                    piece.points.extend(&f.points);
                }
            }
        }
    }
    let ids: HashMap<u32, u32> = (0..).zip(found.keys()).map(|(new, old)| (*old, new)).collect();
    let mut out: Vec<Shard> = found.into_values().map(|g| g.finish(cells, &ids)).collect();
    // Two pieces that broke off at different heights may touch from one side's view only.
    let links: Vec<Vec<u32>> = out.iter().map(|s| s.cell.links.clone()).collect();
    for s in &mut out {
        let own = s.cell.id;
        s.cell.links.retain(|other| links[*other as usize].contains(&own));
    }
    out
}

fn bounds<'a>(points: impl IntoIterator<Item = &'a DVec3>) -> (DVec3, DVec3) {
    points.into_iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)))
}

impl Gathered {
    fn finish(self, cells: &[Cell], ids: &HashMap<u32, u32>) -> Shard {
        let at = self.moment / self.volume;
        let whole = &cells[self.cell as usize];
        let side = |s: Side| if let Side::Cell(i) = s { ids.get(&i).map_or(Side::Joint, |i| Side::Cell(*i)) } else { s };
        let faces = whole.faces.iter().map(|f| Face { side: side(f.side), points: f.points.clone() }).collect();
        let cell = Cell {
            id: ids[&self.cell],
            faces,
            at,
            lo: self.lo,
            hi: self.hi,
            volume: self.volume,
            links: whole.links.iter().filter_map(|i| ids.get(i).copied()).collect(),
            sides: whole.sides.clone(),
        };
        let about = |mut part: Part| {
            for c in &mut part.corners {
                c.at -= at.as_vec3();
            }
            part
        };
        let mut points: Vec<DVec3> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for p in self.points {
            if seen.insert(cube_of(p)) {
                points.push(p - at);
            }
        }
        Shard {
            cell,
            outer: self.outer.into_iter().map(|(s, p)| (s, about(p))).collect(),
            inside: about(self.inside),
            points: points.into_iter().map(DVec3::as_vec3).collect(),
        }
    }
}
