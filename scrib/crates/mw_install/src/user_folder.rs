//! Where the player's own things live (saves, settings, mods, the bake), and what they were called before the game was named
//! Scrib (2026-12-27): the folder `bevyrrowind`, the table `[bevyrrowind]` of the settings files, two environment variables.
//! What was made under the old names is taken over once, at the first start, so nothing is lost or baked again.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::{fs, io};

const NAME: &str = "scrib";
const OLD_NAME: &str = "bevyrrowind";

/// `<local data dir>/scrib` (`%LOCALAPPDATA%` on Windows, `~/.local/share` on Linux), after taking over the old folder.
pub fn user_folder() -> Option<PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER.get_or_init(|| dirs::data_local_dir().map(|d| settle(&d))).clone()
}

/// The environment variable `name` (`SCRIB_...`), or the one of its old name.
pub fn env_var(name: &str) -> Option<OsString> {
    std::env::var_os(name).or_else(|| std::env::var_os(format!("BEVYRROWIND_{}", name.strip_prefix("SCRIB_")?)))
}

/// The folder in `local`: the old one is renamed when there is no new one. When it cannot be (a game of the old name still
/// runs), this start uses it where it is.
fn settle(local: &Path) -> PathBuf {
    let (new, old) = (local.join(NAME), local.join(OLD_NAME));
    // Another program may take it over at the same moment: then the rename fails and the new one is there.
    if new.exists() || !old.is_dir() || fs::rename(&old, &new).is_ok() || new.exists() { new } else { old }
}

/// The settings files of a user folder: the game's table under its new name. A file that holds both is left as it is.
pub fn take_over_settings(root: &Path) {
    let profiles = fs::read_dir(root.join("profiles")).into_iter().flatten().flatten().map(|e| e.path());
    for file in std::iter::once(root.join("machine.toml")).chain(profiles.filter(|p| p.extension().is_some_and(|e| e == "toml"))) {
        let Some(text) = fs::read_to_string(&file).ok().and_then(|text| renamed(&text)) else { continue };
        if let Err(e) = replace(&file, &text) {
            eprintln!("{}: the settings under the game's old name could not be taken over: {e}", file.display());
        }
    }
}

/// `text` with the tables of the old name under the new one; `None` when there is nothing to do.
fn renamed(text: &str) -> Option<String> {
    let table = |line: &str, name: &str| {
        let head = line.trim_start().strip_prefix('[')?;
        let head = head.strip_prefix("settings.").unwrap_or(head);
        head.strip_prefix(name).filter(|rest| rest.starts_with([']', '.'])).map(|_| ())
    };
    let has = |name| text.lines().any(|line| table(line, name).is_some());
    if !has(OLD_NAME) || has(NAME) {
        return None;
    }
    let line = |line: &str| if table(line, OLD_NAME).is_some() { line.replacen(OLD_NAME, NAME, 1) } else { line.to_owned() };
    Some(text.split_inclusive('\n').map(line).collect())
}

/// Beside the file, then over it: a crash leaves the old file or the new one, whole.
fn replace(file: &Path, text: &str) -> io::Result<()> {
    let new = file.with_extension("toml.new");
    fs::write(&new, text)?;
    fs::rename(&new, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_old_folder_is_taken_over_once_with_all_it_holds() {
        let local = tempfile::tempdir().unwrap();
        assert_eq!(settle(local.path()), local.path().join("scrib"), "a first start");
        assert!(!local.path().join("scrib").exists(), "nothing is made for it");

        fs::create_dir_all(local.path().join("bevyrrowind/saves/single")).unwrap();
        fs::write(local.path().join("bevyrrowind/saves/single/a.sfsave"), "one").unwrap();
        let root = settle(local.path());
        assert_eq!(root, local.path().join("scrib"));
        assert_eq!(fs::read_to_string(root.join("saves/single/a.sfsave")).unwrap(), "one");
        assert!(!local.path().join("bevyrrowind").exists());

        fs::create_dir_all(local.path().join("bevyrrowind")).unwrap();
        assert_eq!(settle(local.path()), root);
        assert!(root.join("saves/single/a.sfsave").exists() && local.path().join("bevyrrowind").exists(), "never over the new one");
    }

    #[test]
    fn old_settings_come_under_the_new_name_and_the_rest_stays_as_it_was() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("profiles")).unwrap();
        let (machine, profile) = (root.path().join("machine.toml"), root.path().join("profiles/default.toml"));
        fs::write(&machine, "[sf]\n\"a\" = 1\n\n[bevyrrowind]\n\"sf.graphics_preset\" = \"medium\"\n").unwrap();
        fs::write(&profile, "enabled = [\n    \"mw\",\n]\n\n[settings.bevyrrowind]\n\"ui.inventory.cell_px\" = 56 # [bevyrrowind]\n").unwrap();
        take_over_settings(root.path());
        let machine_now = "[sf]\n\"a\" = 1\n\n[scrib]\n\"sf.graphics_preset\" = \"medium\"\n";
        assert_eq!(fs::read_to_string(&machine).unwrap(), machine_now);
        assert_eq!(
            fs::read_to_string(&profile).unwrap(),
            "enabled = [\n    \"mw\",\n]\n\n[settings.scrib]\n\"ui.inventory.cell_px\" = 56 # [bevyrrowind]\n"
        );
        take_over_settings(root.path());
        assert_eq!(fs::read_to_string(&machine).unwrap(), machine_now, "a second start changes nothing");
        assert!(renamed("[bevyrrowind]\na = 1\n[scrib]\na = 2\n").is_none(), "both names: the new one counts, nothing is mixed");
        assert!(renamed("[bevyrrowind_more]\na = 1\n").is_none());
    }
}
