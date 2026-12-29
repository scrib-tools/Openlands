//! Breaking things into pieces of their own material (spec `docs/specs/breakables.md`), ported from Overclock.js
//! (<https://github.com/Cookiebubba/Overclock.js>, commit e2c84df, MIT, `engine/src/destruction/`), tuning included.
//!
//! - [`matter`]: what a breakable material is, in numbers ([`Matter`]), and the [`Recipe`] of one thing (material, size, seed).
//! - [`cells`]: the thing as closed convex [`Cell`]s that know their neighbours: bricks in courses, boards along the grain, shards, a
//!   glass fan from the point of the hit.
//! - [`structure`]: what an [`Order`] (a blow, a cut, a support gone) frees, what is left without support and falls, and the state to save.
//! - [`shell`]: a hollow object of any form as pieces of its own mesh (ours).
//! - [`bodies`]: which cells crumble, which stay together in a clump, how each clump is thrown, and its collision shape.
//!
//! Everything is `f64` in the order of the original's own sums, so its answers can be checked against it (`oracle/make.mjs`,
//! `tests/it/oracle.rs`). Metres, seconds, joules, kilograms; y is up, z goes through the thing. No Bevy, no physics engine, no game names.

// The names of the original's sums, so that the two can be read side by side.
#![allow(clippy::many_single_char_names)]

pub mod bodies;
pub mod cells;
pub mod matter;
pub mod shell;
mod stream;
pub mod structure;

pub use bodies::{Breakage, Clump, Form, Launch, Pile, Pose};
pub use cells::{Cell, Face, Side, cook};
pub use matter::{Matter, Pattern, Recipe, RecipeError};
pub use shell::{Corner, Cut, Part, Shard, Skin, arrange, shards};
pub use stream::Stream;
pub use structure::{Order, Outcome, State, StateError, Structure};
