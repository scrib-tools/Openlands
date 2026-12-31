//! What a breakable material is (`materials.js`): every number is data of the game's records, none is chosen here.

use std::fmt;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::cells::Side;

/// How a material comes apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pattern {
    /// Bricks in rows, each row half a brick aside.
    Courses,
    /// Long splinters along x.
    Grain,
    /// One pane, until a blow draws a fan of shards from its point.
    Radial,
    /// Lumps, as broken stone.
    Aggregate,
}

/// A breakable material. Metres, seconds, joules, kilograms.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Matter {
    pub pattern: Pattern,
    /// The blow that breaks the first cell, J.
    pub strength: f64,
    /// About how wide a cell is, m.
    pub pitch: f64,
    /// How far a blow of twice the strength reaches, m.
    pub reach: f64,
    /// How much dust: 1 is a brick's.
    pub dust: f64,
    /// Chips of one broken cell.
    pub splinters: u32,
    /// Weight of the solid material, kg/m3.
    pub density: f64,
    pub friction: f64,
    pub bounce: f64,
    /// The sides that carry it.
    pub support: Vec<Side>,
    /// The most cells.
    pub limit: u32,
    /// How long loose pieces and chips stay, s.
    pub life: f64,
    /// A cell smaller than a cube of this side goes to grit at once, m.
    pub crumb: f64,
    /// A blow of this many times the strength crushes the cell it lands on; 0: never.
    pub crush: f64,
}

/// Why a [`Recipe`] was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecipeError(pub String);

impl fmt::Display for RecipeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RecipeError {}

/// The most of any number of a [`Matter`].
const MOST: f64 = 1e6; // tunables: const (a bound against nonsense in a file)
/// The most cells of one thing.
const CELLS_MOST: u32 = 4096; // tunables: const (capacity)
/// The least and the most a side of a thing measures, m.
const SIDE: (f64, f64) = (0.002, 1000.0); // tunables: const (a bound against nonsense)

impl Matter {
    /// What is wrong with it, if anything.
    pub fn check(&self) -> Result<(), RecipeError> {
        let above = [("pitch", self.pitch), ("density", self.density), ("strength", self.strength)];
        let from_nought = [
            ("life", self.life),
            ("reach", self.reach),
            ("dust", self.dust),
            ("crumb", self.crumb),
            ("crush", self.crush),
            ("friction", self.friction),
            ("bounce", self.bounce),
        ];
        let least = |list: &[(&str, f64)], least: f64| {
            list.iter().find(|(_, v)| !(least..=MOST).contains(v)).map(|(name, v)| format!("{name} is {v}, not from {least} to {MOST}"))
        };
        let cells = if self.pattern == Pattern::Radial { 4 } else { 1 };
        let wrong = least(&above, 0.001)
            .or_else(|| least(&from_nought, 0.0))
            .or_else(|| (self.splinters > 1024).then(|| format!("splinters is {}, more than 1024", self.splinters)))
            .or_else(|| (!(cells..=CELLS_MOST).contains(&self.limit)).then(|| format!("limit is {}, not from {cells} to {CELLS_MOST}", self.limit)))
            .or_else(|| self.support.iter().any(|s| !s.is_outer()).then(|| "support is a list of outer sides".to_owned()));
        wrong.map_or(Ok(()), |w| Err(RecipeError(w)))
    }
}

/// One thing to break: all that its cells depend on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub matter: Matter,
    /// Its whole width, height and depth, m.
    pub size: DVec3,
    pub seed: u32,
}

impl Recipe {
    pub fn new(matter: Matter, size: DVec3, seed: u32) -> Result<Self, RecipeError> {
        matter.check()?;
        if size.to_array().iter().any(|s| !(SIDE.0..=SIDE.1).contains(s)) {
            return Err(RecipeError(format!("a side of {size} m is not from {} to {}", SIDE.0, SIDE.1)));
        }
        Ok(Self { matter, size, seed })
    }
}
