//! The damage of one thing (`structure.js`): only its [`Recipe`] and ordered [`Order`]s go in, no clock, no physics, no drawing. The same
//! orders give the same thing on every peer, and [`State`] is what a save or a late joiner needs.

use std::fmt;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::cells::{Cell, Side, cook};
use crate::matter::{Pattern, Recipe};
use crate::stream::Stream;

/// Something done to the thing, in its own space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Order {
    /// A blow of `energy` J at `at`.
    Hit { at: DVec3, energy: f64 },
    /// Every cell along that side goes.
    Cut(Side),
    /// That side no longer carries it.
    Release(Side),
    /// What nothing carries falls.
    Settle,
    /// Nothing carries it any more: all of it falls.
    LetGo,
}

/// What an [`Order`] did: ids of cells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Knocked loose by the order itself, the one that was hit first.
    pub broken: Vec<u32>,
    /// Still in place at the edge of the break.
    pub cracked: Vec<u32>,
    /// Left without support.
    pub fall: Vec<u32>,
    /// The cells were made anew: a pane drew its fan. Ids from before mean nothing now.
    pub recut: bool,
}

impl Outcome {
    #[must_use]
    pub fn is_nothing(&self) -> bool {
        self.broken.is_empty() && self.fall.is_empty()
    }
}

/// What has become of a thing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// The [`Recipe::print`] it belongs to.
    pub recipe: u64,
    pub support: Vec<Side>,
    /// Where the fan of a pane starts.
    pub origin: Option<DVec3>,
    /// The cells that are gone, a bit each.
    pub missing: Vec<u16>,
    /// Cells that have taken a share of their strength.
    pub weak: Vec<(u32, f64)>,
}

/// Why a [`State`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateError {
    /// Made for another thing, or for this one with other numbers.
    OtherThing,
    /// Not a state a thing can be in.
    Broken,
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OtherThing => "the state belongs to another thing",
            Self::Broken => "no such state",
        })
    }
}

impl std::error::Error for StateError {}

impl Recipe {
    /// A print of everything its cells and their strength depend on (FNV-1a).
    #[must_use]
    pub fn print(&self) -> u64 {
        let m = &self.matter;
        let numbers = [
            self.size.x, self.size.y, self.size.z, m.pitch, m.strength, m.reach, m.density, m.crumb, m.crush,
        ];
        let words = numbers.iter().map(|n| n.to_bits()).chain([u64::from(self.seed), u64::from(m.limit), m.pattern as u64]);
        words.flat_map(u64::to_le_bytes).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    }
}

/// How a crack runs in wood: easily along the grain, hardly across it.
const GRAIN_COST: DVec3 = DVec3::new(0.32, 6.0, 1.0); // tunables: const (the shape of the pattern, Overclock.js e2c84df structure.js)
/// The furthest a blow reaches, in `reach`es.
const REACH_MOST: f64 = 2.5; // tunables: const (Overclock.js e2c84df structure.js)
/// A blow may land this far outside of the thing, m: contacts stand a little proud of the skin.
const PROUD: f64 = 0.005; // tunables: const (tolerance of the contacts)

/// A thing and its damage.
#[derive(Clone, Debug)]
pub struct Structure {
    recipe: Recipe,
    cells: Vec<Cell>,
    free: Vec<bool>,
    damage: Vec<f64>,
    support: Vec<Side>,
    origin: Option<DVec3>,
}

impl Structure {
    #[must_use]
    pub fn new(recipe: Recipe) -> Self {
        let cells = cook(&recipe, None);
        Self::of(recipe, cells, None)
    }

    /// A thing whose cells were cut in another way than its material's own ([`cook`]). Their ids are their places in the list.
    #[must_use]
    pub fn of_cells(recipe: Recipe, cells: Vec<Cell>) -> Self {
        Self::of(recipe, cells, None)
    }

    fn of(recipe: Recipe, cells: Vec<Cell>, origin: Option<DVec3>) -> Self {
        let n = cells.len();
        let support = recipe.matter.support.clone();
        Self { recipe, cells, free: vec![false; n], damage: vec![0.0; n], support, origin }
    }

    #[must_use]
    pub const fn recipe(&self) -> &Recipe {
        &self.recipe
    }

    #[must_use]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    #[must_use]
    pub fn cell(&self, id: u32) -> &Cell {
        &self.cells[id as usize]
    }

    /// Whether that cell has left its place.
    #[must_use]
    pub fn is_free(&self, id: u32) -> bool {
        self.free[id as usize]
    }

    /// The cells still in place.
    pub fn standing(&self) -> impl Iterator<Item = &Cell> {
        self.cells.iter().filter(|c| !self.is_free(c.id))
    }

    fn picked(&self, p: DVec3) -> Option<u32> {
        self.standing().find(|c| c.contains(p)).map(|c| c.id)
    }

    /// Carries out `order`.
    pub fn apply(&mut self, order: Order) -> Outcome {
        let mut out = Outcome::default();
        match order {
            Order::Hit { at, energy } => {
                if !self.hit(at, energy, &mut out) {
                    return out;
                }
            }
            Order::Cut(side) => {
                for (c, free) in self.cells.iter().zip(&mut self.free) {
                    if !*free && c.sides.contains(&side) {
                        *free = true;
                        out.broken.push(c.id);
                    }
                }
            }
            Order::Release(side) => self.support.retain(|s| *s != side),
            Order::Settle => {}
            Order::LetGo => self.support.clear(),
        }
        out.fall = self.unsupported();
        out
    }

    /// A blow. `false`: it did nothing, nothing can fall.
    fn hit(&mut self, at: DVec3, energy: f64, out: &mut Outcome) -> bool {
        let half = self.recipe.size / 2.0;
        // A blow without a number is none.
        if energy.is_nan() || energy <= 0.0 || at.is_nan() || at.abs().cmpgt(half + PROUD).any() {
            return false;
        }
        let p = at.max(-half).min(half);
        let Some(mut first) = self.picked(p) else { return false };
        let matter = &self.recipe.matter;
        let force = energy / matter.strength + self.damage[first as usize];
        if force < 1.0 {
            self.damage[first as usize] = force;
            return false;
        }
        let (grain, reach) = (matter.pattern == Pattern::Grain, matter.reach);
        if matter.pattern == Pattern::Radial && self.origin.is_none() {
            let support = std::mem::take(&mut self.support);
            *self = Self { support, ..Self::of(self.recipe.clone(), cook(&self.recipe, Some(p)), Some(p)) };
            out.recut = true;
            let Some(again) = self.picked(p) else { return false };
            first = again;
        }
        let mut rand = Stream::new(self.recipe.seed ^ first);
        let radius = reach * (force - 1.0).sqrt().min(REACH_MOST);
        // Through neighbours still in place only: a gap stops the crack.
        let mut seen = vec![false; self.cells.len()];
        let mut queue = vec![first];
        seen[first as usize] = true;
        let mut next = 0;
        while let Some(&id) = queue.get(next) {
            next += 1;
            let c = &self.cells[id as usize];
            let d = c.at - p;
            let cost = if grain {
                d.x * d.x * GRAIN_COST.x + d.y * d.y * GRAIN_COST.y + d.z * d.z * GRAIN_COST.z
            } else {
                d.length_squared()
            };
            if id != first && cost > radius * radius * (0.65 + 0.7 * rand.draw()) {
                out.cracked.push(id);
                continue;
            }
            self.free[id as usize] = true;
            out.broken.push(id);
            for &other in &c.links {
                if !seen[other as usize] && !self.free[other as usize] {
                    seen[other as usize] = true;
                    queue.push(other);
                }
            }
        }
        true
    }

    /// Frees and names what no support reaches any more, by one flood from the supports.
    fn unsupported(&mut self) -> Vec<u32> {
        let mut held = vec![false; self.cells.len()];
        let mut queue: Vec<u32> =
            self.standing().filter(|c| c.sides.iter().any(|s| self.support.contains(s))).map(|c| c.id).collect();
        for &id in &queue {
            held[id as usize] = true;
        }
        let mut next = 0;
        while let Some(&id) = queue.get(next) {
            next += 1;
            for &other in &self.cells[id as usize].links {
                if !held[other as usize] && !self.free[other as usize] {
                    held[other as usize] = true;
                    queue.push(other);
                }
            }
        }
        let fall: Vec<u32> = self.standing().map(|c| c.id).filter(|&id| !held[id as usize]).collect();
        for &id in &fall {
            self.free[id as usize] = true;
        }
        fall
    }

    #[must_use]
    pub fn state(&self) -> State {
        let mut missing = vec![0u16; self.cells.len().div_ceil(16)];
        let mut weak = Vec::new();
        for (id, (&free, &damage)) in (0u32..).zip(self.free.iter().zip(&self.damage)) {
            if free {
                missing[id as usize / 16] |= 1 << (id % 16);
            } else if damage > 0.0 {
                weak.push((id, damage));
            }
        }
        State { recipe: self.recipe.print(), support: self.support.clone(), origin: self.origin, missing, weak }
    }

    /// Puts it into `state`. `Ok(true)`: the cells were made anew.
    pub fn restore(&mut self, state: &State) -> Result<bool, StateError> {
        let matter = &self.recipe.matter;
        if state.recipe != self.recipe.print() || !state.support.iter().all(|s| matter.support.contains(s)) {
            return Err(StateError::OtherThing);
        }
        if state.origin.is_some_and(|o| matter.pattern != Pattern::Radial || !o.is_finite()) {
            return Err(StateError::Broken);
        }
        let recut = state.origin != self.origin;
        let cells = if recut { cook(&self.recipe, state.origin) } else { self.cells.clone() };
        let sound = state.weak.iter().all(|&(id, d)| (id as usize) < cells.len() && (0.0..=1.0).contains(&d));
        if !sound || state.missing.len() != cells.len().div_ceil(16) {
            return Err(StateError::Broken);
        }
        let mut new = Self::of(self.recipe.clone(), cells, state.origin);
        new.support.clone_from(&state.support);
        for (id, free) in new.free.iter_mut().enumerate() {
            *free = state.missing[id / 16] & (1 << (id % 16)) != 0;
        }
        for &(id, damage) in &state.weak {
            new.damage[id as usize] = damage;
        }
        *self = new;
        Ok(recut)
    }
}
