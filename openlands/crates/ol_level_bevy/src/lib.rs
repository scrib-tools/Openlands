//! The Bevy host of [`ol_level`] levels (`docs/specs/test-levels.md`): [`place`], a level's objects in the world,
//! [`scene_file`], a glTF scene in it, [`points`], an object's interaction hook, [`broken`], one that breaks, and [`view`], the view the player starts in.

pub mod broken;
pub mod place;
pub mod points;
pub mod scene_file;
pub mod view;
