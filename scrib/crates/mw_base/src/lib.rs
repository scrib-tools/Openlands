//! The game's base content (`scrib/docs/specs/base-content.md`): `scrib/base/` in a checkout, `base/game`
//! beside a shipped exe. The builtin mod mounts it over [`ol_base::FRAMEWORK`] (`mw_mods`); game code reads it through
//! the VFS, tests and viewers through [`GAME`]`.text(path)`.

pub use ol_base::BaseFolder;

/// `scrib/base/`.
pub static GAME: BaseFolder = BaseFolder::new("game", concat!(env!("CARGO_MANIFEST_DIR"), "/../../base"));
