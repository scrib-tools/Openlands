//! From freed cells to bodies (`bodies.js`, and the order of a blow in `destruction.js`): which crumble, which stay together, what shape
//! collides and how it is thrown. The physics engine is the caller's.

use glam::{DQuat, DVec3};

use crate::cells::{Cell, Side};
use crate::matter::{Matter, Pattern, Recipe};
use crate::stream::Stream;
use crate::structure::{Order, Outcome, Structure};

/// Where the thing stands: its middle, and its turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub at: DVec3,
    pub turn: DQuat,
}

impl Pose {
    /// `v` turned, in the sums of the original.
    fn turned(&self, v: DVec3) -> DVec3 {
        let q = DVec3::new(self.turn.x, self.turn.y, self.turn.z);
        let t = 2.0 * q.cross(v);
        v + self.turn.w * t + q.cross(t)
    }

    /// The place of the thing's own `p` in the world.
    #[must_use]
    pub fn place(&self, p: DVec3) -> DVec3 {
        self.turned(p) + self.at
    }
}

/// Grit where a cell crumbled: a heap on the ground at `x`, `z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pile {
    pub x: f64,
    pub z: f64,
    pub kg: f64,
    pub radius: f64,
}

/// A convex shape about the middle of a [`Clump`].
#[derive(Clone, Debug, PartialEq)]
pub enum Form {
    Box { size: DVec3, at: DVec3 },
    /// The hull of `points`, each drawn towards the points' own middle by `stretch`, of at most `most` corners.
    Hull { points: Vec<DVec3>, at: DVec3, most: u32, stretch: f64 },
}

/// Cells that move as one body.
#[derive(Clone, Debug, PartialEq)]
pub struct Clump {
    /// Their ids.
    pub cells: Vec<u32>,
    /// Its middle, in the thing's space.
    pub centre: DVec3,
    pub mass: f64,
    /// About its middle.
    pub radius: f64,
    pub shape: Vec<Form>,
    pub launch: Launch,
}

/// How a [`Clump`] starts, in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Launch {
    pub at: DVec3,
    /// m/s.
    pub speed: DVec3,
    /// rad/s.
    pub spin: DVec3,
}

/// Everything a break sets free.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Breakage {
    /// Cells that go to grit at once.
    pub crumbs: Vec<u32>,
    pub piles: Vec<Pile>,
    pub dust_kg: f64,
    pub clumps: Vec<Clump>,
    /// Cells for which there was no body.
    pub lost: Vec<u32>,
}

impl Breakage {
    /// `c` goes to grit.
    pub(crate) fn crumble(&mut self, m: &Matter, c: &Cell, pose: &Pose) {
        let mass = c.volume * m.density;
        let dust = mass * (0.015 * m.dust).min(0.25);
        self.dust_kg += dust;
        let at = pose.place(c.at);
        let wide = (c.hi - c.lo) * 0.5;
        self.piles.push(Pile { x: at.x, z: at.z, kg: mass - dust, radius: 0.04_f64.max(m.crumb).max(wide.x).max(wide.z).min(100.0) });
        self.crumbs.push(c.id);
    }
}

/// The most cells whose own hulls make up a shape.
const HULLS_MOST: usize = 256; // tunables: const (Overclock.js e2c84df bodies.js)
/// A still wall is one body per this many cells: a hit rebuilds only the bodies it touched.
pub const PACK: usize = 64; // tunables: const (Overclock.js e2c84df bodies.js)

fn hull(c: &Cell, centre: DVec3, stretch: f64) -> Form {
    Form::Hull { points: c.corners().iter().map(|p| *p - c.at).collect(), at: c.at - centre, most: 64, stretch }
}

fn span(lo: DVec3, hi: DVec3, centre: DVec3) -> Form {
    Form::Box { size: hi - lo, at: (lo + hi) * 0.5 - centre }
}

/// Bricks side by side give one box: the stepped edge of a falling piece and the exact opening of a hole stay.
#[allow(clippy::float_cmp)] // bricks of a row share these numbers, bit for bit
fn rows(cells: &[&Cell], centre: DVec3) -> Vec<Form> {
    let mut out = Vec::new();
    let mut run: Option<(&Cell, &Cell)> = None;
    for &c in cells {
        run = Some(match run {
            Some((first, last)) if last.lo.y == c.lo.y && last.hi.x == c.lo.x => (first, c),
            other => {
                out.extend(other.map(|(first, last)| span(first.lo, last.hi, centre)));
                (c, c)
            }
        });
    }
    out.extend(run.map(|(first, last)| span(first.lo, last.hi, centre)));
    out
}

fn forms(cells: &[&Cell], centre: DVec3, pattern: Pattern, scale: f64) -> Vec<Form> {
    if pattern != Pattern::Courses {
        return cells.iter().map(|c| hull(c, centre, scale)).collect();
    }
    let mut out = rows(cells, centre);
    if scale < 1.0 {
        for f in &mut out {
            if let Form::Box { size, .. } = f {
                *size = DVec3::from_array(size.to_array().map(|s| s - (s * (1.0 - scale)).min(0.012)));
            }
        }
    }
    out
}

/// The still bodies of what stands of `s`: the ids of each pack's cells and its shape about the thing's middle. An untouched thing is one
/// box and no list.
#[must_use]
pub fn standing(s: &Structure) -> Vec<(Vec<u32>, Vec<Form>)> {
    let half = s.recipe().size / 2.0;
    if s.standing().count() == s.cells().len() {
        return vec![(Vec::new(), vec![span(-half, half, DVec3::ZERO)])];
    }
    s.cells().chunks(PACK).filter_map(|pack| still_pack(s, pack)).collect()
}

/// One pack of [`standing`] again, after some of its cells went. `None`: none is left.
#[must_use]
pub fn still_pack(s: &Structure, pack: &[Cell]) -> Option<(Vec<u32>, Vec<Form>)> {
    let left: Vec<&Cell> = pack.iter().filter(|c| !s.is_free(c.id)).collect();
    (!left.is_empty()).then(|| (left.iter().map(|c| c.id).collect(), forms(&left, DVec3::ZERO, s.recipe().matter.pattern, 1.0)))
}

/// The bodies a break may ask for, though older pieces must go: a quarter of all, or one per two dozen cells of a falling wall.
#[must_use]
#[allow(clippy::cast_precision_loss)] // counts of cells
pub fn bodies_wanted(most: usize, moving: usize, fall: usize) -> usize {
    most.min(moving).min(most.div_ceil(4).max(fall.div_ceil(24)))
}

/// A small number as a place in a list.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // checked against the bounds of the grid by the caller
fn place(v: f64) -> i64 {
    v.floor() as i64
}

/// `cells` in at most `slots` clumps by where they are, seen from the front. `fall`: the seed of a falling wall, which tears unevenly.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)] // counts of cells and bodies
pub fn groups(cells: &[&Cell], slots: usize, size: DVec3, fall: Option<u32>) -> Vec<Vec<u32>> {
    if slots == 0 || cells.is_empty() {
        return Vec::new();
    }
    if cells.len() <= slots {
        return cells.iter().map(|c| vec![c.id]).collect();
    }
    let falling = fall.filter(|_| cells.len() > slots * 3);
    let brick = falling.is_some() && cells[0].faces.iter().any(|f| f.side == Side::Joint);
    let sections = if brick { slots - (slots as f64 * 0.22).floor() as usize } else { slots } as f64;
    let (w, h) = (size.x, size.y);
    let nx = sections.min(((sections * w / h).sqrt() + 0.5).floor().max(1.0));
    let ny = (sections / nx).floor();
    let (columns, lines) = (place(nx), place(ny));
    let mut sites = Vec::new();
    if let Some(seed) = falling {
        let mut rand = Stream::new(seed);
        for y in 0..lines {
            for x in 0..columns {
                sites.push([x as f64 + 0.08 + 0.84 * rand.draw(), y as f64 + 0.08 + 0.84 * rand.draw()]);
            }
        }
    }
    let mut packs: Vec<(i64, Vec<&Cell>)> = Vec::new();
    for &c in cells {
        let (u, v) = ((c.at.x / w + 0.5) * nx, (c.at.y / h + 0.5) * ny);
        let (x, y) = (place(u), place(v));
        let mut key = x + columns * y;
        if !sites.is_empty() {
            let mut best = f64::INFINITY;
            for j in (y - 1).max(0)..=(y + 1).min(lines - 1) {
                for i in (x - 1).max(0)..=(x + 1).min(columns - 1) {
                    let k = i + j * columns;
                    let Some(a) = usize::try_from(k).ok().and_then(|k| sites.get(k)) else { continue };
                    let d = (a[0] - u) * (a[0] - u) + (a[1] - v) * (a[1] - v);
                    if d < best {
                        (best, key) = (d, k);
                    }
                }
            }
        }
        match packs.iter_mut().find(|p| p.0 == key) {
            Some(p) => p.1.push(c),
            None => packs.push((key, vec![c])),
        }
    }
    let mut packs: Vec<Vec<&Cell>> = packs.into_iter().map(|p| p.1).collect();
    if brick {
        // Bricks at the fringes tumble alone, for the bodies that are left.
        let n = packs.len();
        let loose = slots.saturating_sub(n).min(n);
        for i in 0..loose {
            let pack = &mut packs[i * n / loose];
            if pack.len() < 4 {
                continue;
            }
            let count = pack.len() as f64;
            let x = pack.iter().fold(0.0, |s, c| s + c.at.x) / count;
            let y = pack.iter().fold(0.0, |s, c| s + c.at.y) / count;
            let (mut far, mut edge) = (-1.0, 0);
            for (j, c) in pack.iter().enumerate() {
                let r = (x - c.at.x) * (x - c.at.x) + (y - c.at.y) * (y - c.at.y);
                if r > far {
                    (far, edge) = (r, j);
                }
            }
            let single = pack.remove(edge);
            packs.push(vec![single]);
        }
    }
    packs.into_iter().map(|p| p.iter().map(|c| c.id).collect()).collect()
}

/// What one clump is given.
pub(crate) struct Push {
    pub direction: DVec3,
    /// J.
    pub energy: f64,
    /// It only lost its support.
    pub collapse: bool,
}

fn launch(recipe: &Recipe, pose: &Pose, cells: &[&Cell], rand: &mut Stream, push: &Push) -> Clump {
    let mut out = thrown(recipe, pose, cells, rand, push);
    let bounds = bounds_of(cells);
    out.shape = clump_shape(&recipe.matter, cells, bounds, cells.iter().fold(0.0, |v, c| v + c.volume), push);
    out
}

fn bounds_of(cells: &[&Cell]) -> (DVec3, DVec3) {
    cells.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), c| (l.min(c.lo), h.max(c.hi)))
}

/// A clump and how it starts, without its shape.
pub(crate) fn thrown(recipe: &Recipe, pose: &Pose, cells: &[&Cell], rand: &mut Stream, push: &Push) -> Clump {
    let m = &recipe.matter;
    let volume = cells.iter().fold(0.0, |v, c| v + c.volume);
    let (lo, hi) = bounds_of(cells);
    let centre = (lo + hi) * 0.5;
    let mass = volume * m.density;
    let &Push { direction, energy, collapse } = push;
    let blow = energy > 0.0;
    let kick = (2.0 * energy / mass).sqrt().min(16.0);
    let scatter = if blow { kick * 0.22 } else { 0.28 };
    let each = |f: &mut dyn FnMut(f64) -> f64| DVec3::new(f(direction.x), f(direction.y), f(direction.z));
    let mut speed = each(&mut |v| v * kick * 0.9 + (rand.draw() - 0.5) * scatter);
    let whirl = if blow { (kick * 0.74).min(24.0) } else { 1.1 };
    let mut spin = each(&mut |_| (rand.draw() - 0.5) * whirl);
    if collapse {
        // Masonry without support tips out of its plane, the top rows by the longer lever. A small flaw picks the side.
        let lever = centre.y / recipe.size.y + 0.5;
        let way = if rand.draw() < 0.5 { -1.0 } else { 1.0 };
        let single = if m.pattern == Pattern::Courses && cells.len() == 1 { 1.7 } else { 1.0 };
        let lean = way * (0.33 + 0.54 * rand.draw()) * single;
        speed += pose.turned(DVec3::new(0.0, 0.0, lean * (0.62 + lever)));
        spin += pose.turned(DVec3::new(lean * 1.9, 0.0, 0.0));
    }
    Clump {
        cells: cells.iter().map(|c| c.id).collect(),
        centre,
        mass,
        radius: 0.5 * (hi - lo).length(),
        shape: Vec::new(),
        launch: Launch { at: pose.place(centre), speed, spin },
    }
}

fn clump_shape(m: &Matter, cells: &[&Cell], (lo, hi): (DVec3, DVec3), volume: f64, push: &Push) -> Vec<Form> {
    let centre = (lo + hi) * 0.5;
    let brick = m.pattern == Pattern::Courses;
    let blow = push.energy > 0.0;
    let lumps = m.pattern == Pattern::Aggregate;
    if brick && cells.len() > 4 && push.collapse {
        // Only the core collides: the teeth of half bricks at the edge would lock two pieces together.
        let mut size = hi - lo;
        let core = (volume / (size.x * size.y * size.z)).sqrt().max(0.5);
        size.x *= core * 0.86;
        size.y *= core * 0.93;
        return vec![Form::Box { size, at: DVec3::ZERO }];
    }
    if cells.len() > HULLS_MOST {
        return vec![span(lo, hi, centre)];
    }
    if !brick && cells.len() > 1 && (!blow || !lumps || cells.len() > 8) {
        let points = cells.iter().flat_map(|c| c.corners()).map(|p| p - centre).collect();
        return vec![Form::Hull { points, at: DVec3::ZERO, most: 24, stretch: 0.94 }];
    }
    // The hollows of a small clump stay: a wrap around a jagged edge would catch on its neighbours. The gap is the skin that flew off.
    forms(cells, centre, m.pattern, if blow && lumps { 0.77 } else { 0.91 })
}

/// What `order` sets free once `outcome` is known: grit, clumps for at most `slots` bodies and how each is thrown. `direction`: the blow's,
/// in the world; without one the thing's own back. The original's `apply` in `destruction.js`.
#[must_use]
pub fn release(s: &Structure, outcome: &Outcome, order: Order, direction: Option<DVec3>, pose: &Pose, slots: usize) -> Breakage {
    let recipe = s.recipe();
    let m = &recipe.matter;
    let mut out = Breakage::default();
    let Some(&first) = outcome.broken.first().or(outcome.fall.first()) else { return out };
    let energy = if let Order::Hit { energy, .. } = order { energy } else { 0.0 };
    let least = m.crumb * m.crumb * m.crumb;
    // A cut digs its row away: left as bodies it would prop up what it is meant to drop.
    let dug = |c: &Cell| matches!(order, Order::Cut(side) if c.sides.contains(&side));
    let crush = m.crush > 0.0 && energy >= m.strength * m.crush;
    let mut moving: Vec<&Cell> = Vec::new();
    for &id in outcome.broken.iter().chain(&outcome.fall) {
        let c = s.cell(id);
        if c.volume < least || dug(c) || crush && outcome.broken.first() == Some(&id) {
            out.crumble(m, c, pose);
        } else {
            moving.push(c);
        }
    }
    let direction = direction.unwrap_or_else(|| pose.turned(DVec3::NEG_Z));
    let length = direction.length();
    let direction = direction / if length > 0.0 { length } else { 1.0 };
    let mut rand = Stream::new(recipe.seed ^ first);
    moving.sort_by_key(|c| c.id);
    if m.life <= 0.0 || slots == 0 {
        out.lost = moving.iter().map(|c| c.id).collect();
        return out;
    }
    let packs = groups(&moving, slots, recipe.size, (!outcome.fall.is_empty()).then_some(recipe.seed));
    for pack in packs {
        let cells: Vec<&Cell> = pack.iter().map(|&id| s.cell(id)).collect();
        let hit = pack.iter().filter(|id| outcome.broken.contains(id)).count();
        #[allow(clippy::cast_precision_loss)] // counts of cells
        let share = hit as f64 * energy / outcome.broken.len().max(1) as f64;
        let push = Push { direction, energy: share, collapse: !outcome.fall.is_empty() && hit == 0 };
        out.clumps.push(launch(recipe, pose, &cells, &mut rand, &push));
    }
    out
}
