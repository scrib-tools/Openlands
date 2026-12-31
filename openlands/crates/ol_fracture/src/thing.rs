//! A thing that breaks as a whole (a crate, a pot): ours, from the original's parts. The game decides when; this says into what.
//!
//! - The blow lands on the nearest piece and frees those around it, as [`Structure::apply`] has it: each flies by itself.
//! - Everything else loses its hold and falls in clumps of neighbours. The original's [`crate::bodies::groups`] sorts by the view from the
//!   front, which would tie the front of a hollow thing to its back.

use glam::DVec3;

use crate::bodies::{Breakage, Pose, Push, thrown};
use crate::cells::Cell;
use crate::stream::Stream;
use crate::structure::{Order, Structure};

/// What breaks a thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    /// In the thing's space, m.
    pub at: DVec3,
    /// In the world.
    pub direction: DVec3,
    /// How many times what the material withstands: from 1.
    pub force: f64,
}

/// Of the bodies there are, how many the pieces near the blow may take at most.
const NEAR: f64 = 0.75; // tunables: const (a split of the caller's budget)

/// All of `whole` in at most `slots` bodies. Without a blow (it burnt through, it was told to) it only falls. The clumps have no shape
/// ([`crate::Clump::shape`] is empty): the caller has one per cell.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)] // counts of cells and bodies
pub fn shatter(whole: &Structure, blow: Option<&Blow>, pose: &Pose, slots: usize) -> Breakage {
    let mut s = whole.clone();
    let recipe = whole.recipe();
    let m = &recipe.matter;
    let mut out = Breakage::default();
    let mut near = Vec::new();
    let mut energy = 0.0;
    let mut away = Vec::new();
    if let Some(b) = blow {
        let first = s.cells().iter().min_by(|a, c| a.at.distance_squared(b.at).total_cmp(&c.at.distance_squared(b.at)));
        if let Some(at) = first.map(|c| c.at) {
            energy = m.strength * b.force.max(1.0);
            let hit = s.apply(Order::Hit { at, energy });
            (near, away) = (hit.broken, hit.fall);
        }
    }
    away.extend(s.apply(Order::LetGo).fall);
    let crush = m.crush > 0.0 && energy >= m.strength * m.crush;
    let least = m.crumb.powi(3);
    let ground = near.first().copied().filter(|_| crush);
    let struck = near.len().max(1) as f64;
    let mut kept = |ids: Vec<u32>| {
        let mut left: Vec<&Cell> = Vec::new();
        for c in ids.into_iter().map(|id| whole.cell(id)) {
            if c.volume < least || ground == Some(c.id) { out.crumble(m, c, pose) } else { left.push(c) }
        }
        left.sort_by_key(|c| c.id);
        left
    };
    let (near, away) = (kept(near), kept(away));
    if slots == 0 {
        out.lost = near.iter().chain(&away).map(|c| c.id).collect();
        return out;
    }
    // Each half keeps a body at least, and what one does not need the other has.
    let most = (((slots as f64) * NEAR) as usize).max(slots.saturating_sub(away.len())).max(1);
    let single = near.len().min(most).min(if away.is_empty() { slots } else { slots.saturating_sub(1).max(1) });
    let direction = blow.map_or(DVec3::ZERO, |b| b.direction.normalize_or_zero());
    let mut rand = Stream::new(recipe.seed ^ whole.cells().len() as u32);
    for (cells, slots, blown) in [(near, single, true), (away, slots.saturating_sub(single).max(1), false)] {
        for pack in neighbours(&cells, slots) {
            let share = if blown { energy * pack.len() as f64 / struck } else { 0.0 };
            out.clumps.push(thrown(recipe, pose, &pack, &mut rand, &Push { direction, energy: share, collapse: false }));
        }
    }
    out
}

/// `cells` in at most `slots` clumps that hold together: seeds far from each other, and each takes its neighbours in turn. What no seed
/// reaches goes to the nearest one's clump.
fn neighbours<'a>(cells: &[&'a Cell], slots: usize) -> Vec<Vec<&'a Cell>> {
    if cells.len() <= slots {
        return cells.iter().map(|c| vec![*c]).collect();
    }
    let mut far = vec![f64::INFINITY; cells.len()];
    let mut seeds: Vec<usize> = Vec::with_capacity(slots);
    for _ in 0..slots {
        // The first of the farthest: the same on every machine.
        let mut next = 0;
        for i in 1..cells.len() {
            if far[i] > far[next] {
                next = i;
            }
        }
        seeds.push(next);
        for (d, c) in far.iter_mut().zip(cells) {
            *d = d.min(c.at.distance_squared(cells[next].at));
        }
    }
    let mut own: Vec<Option<usize>> = vec![None; cells.len()];
    let mut packs: Vec<Vec<usize>> = seeds.iter().map(|&s| vec![s]).collect();
    for (k, &s) in seeds.iter().enumerate() {
        own[s] = Some(k);
    }
    let mut next = vec![0; slots];
    loop {
        let mut grew = false;
        for k in 0..slots {
            let Some(&i) = packs[k].get(next[k]) else { continue };
            next[k] += 1;
            grew = true;
            for link in &cells[i].links {
                let Ok(j) = cells.binary_search_by_key(link, |c| c.id) else { continue };
                if own[j].is_none() {
                    own[j] = Some(k);
                    packs[k].push(j);
                }
            }
        }
        if !grew {
            break;
        }
    }
    for i in (0..cells.len()).filter(|&i| own[i].is_none()) {
        let near = |k: &usize| cells[seeds[*k]].at.distance_squared(cells[i].at);
        if let Some(k) = (0..slots).min_by(|a, b| near(a).total_cmp(&near(b))) {
            packs[k].push(i);
        }
    }
    packs.into_iter().map(|p| p.into_iter().map(|i| cells[i]).collect()).collect()
}
