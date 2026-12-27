//! Role classes (ui.md "Role classes"): each stock screen's main panel is `ol-window`, its inner
//! framed areas `ol-box`, its framed buttons `ol-framed`; bare text buttons carry no role.

use super::*;
use crate::widgets::role;

/// The class lists of every part named `name`.
fn classes_of(ui: &mut Ui, name: &str) -> Vec<String> {
    let mut parts = ui
        .world_mut()
        .query::<(&ol_ui_bevy::UiPart, &ol_ui_css::UiClass)>();
    parts
        .iter(ui.world())
        .filter(|(part, _)| part.0 == name)
        .map(|(_, class)| class.0.clone())
        .collect()
}

/// Every part named `name` exists, keeps its name as first class and has `role`.
fn assert_role(ui: &mut Ui, name: &str, role: &str) {
    let all = classes_of(ui, name);
    assert!(!all.is_empty(), "no part {name}");
    for class in all {
        let mut list = class.split_whitespace();
        assert_eq!(list.next(), Some(name), "{name}: {class}");
        assert!(list.any(|c| c == role), "{name} lacks {role}: {class}");
    }
}

/// Every part named `name` exists and has no role class.
fn assert_bare(ui: &mut Ui, name: &str) {
    let all = classes_of(ui, name);
    assert!(!all.is_empty(), "no part {name}");
    for class in all {
        for role in [role::WINDOW, role::BOX, role::FRAMED] {
            assert!(!class.split_whitespace().any(|c| c == role), "{name} has {role}: {class}");
        }
    }
}

#[test]
fn roles_options() {
    let (mut ui, _) = open_options();
    assert_role(&mut ui, "ol-options", role::SCREEN);
    assert_role(&mut ui, "ol-options-tab", role::TAB);
    assert_role(&mut ui, "ol-options-row", role::ROW);
    for act in ["ol-options-reset", "ol-options-apply", "ol-options-revert"] {
        assert_role(&mut ui, act, role::FRAMED);
    }
    assert_bare(&mut ui, "ol-options-rows");
}

#[test]
fn roles_keybinds() {
    let mut ui = Ui::new();
    open_keybinds(&mut ui);
    assert_role(&mut ui, "ol-keybinds", role::SCREEN);
    assert_role(&mut ui, "ol-keybinds-overlay", role::WINDOW);
    assert_role(&mut ui, "ol-keybinds-overlay", role::QUESTION);
    assert_role(&mut ui, "ol-keybinds-reset-all", role::FRAMED);
    assert_role(&mut ui, "ol-keybinds-choice", role::FRAMED);
    assert_bare(&mut ui, "ol-keybinds-slot");
}

#[test]
fn roles_pause_menu_and_its_question() {
    let (mut ui, _) = open_pause(PauseMenuModel::default());
    assert_bare(&mut ui, "ol-pause"); // the whole view, no window
    assert_role(&mut ui, "ol-pause-confirm", role::WINDOW);
    assert_role(&mut ui, "ol-pause-confirm", role::QUESTION);
    assert_role(&mut ui, "ol-pause-yes", role::FRAMED);
    assert_role(&mut ui, "ol-pause-no", role::FRAMED);
    // The entries become the main menu's image buttons (look pass L2/L3), not framed.
    assert_bare(&mut ui, "ol-pause-entry");
}

#[test]
fn roles_saveload() {
    let mut ui = Ui::new();
    open_saveload(&mut ui, saves(SaveLoadMode::Load));
    assert_role(&mut ui, "ol-saveload", role::SCREEN);
    assert_role(&mut ui, "ol-saveload-primary", role::FRAMED);
    assert_role(&mut ui, "ol-saveload-delete", role::FRAMED);
    assert_role(&mut ui, "ol-saveload-confirm", role::WINDOW);
    assert_role(&mut ui, "ol-saveload-row", role::ROW);
}

#[test]
fn roles_loading() {
    let mut ui = Ui::new();
    // The app shows the loading screen outside the screen stack: spawn the root alone.
    ui.world_mut().spawn((
        UiScreenRoot("loading".into()),
        LoadingScreen::new(LoadingModel::default()),
    ));
    ui.frames(2);
    assert_role(&mut ui, "ol-loading-footer", role::WINDOW);
    assert_role(&mut ui, "ol-loading-bar", role::BOX);
    assert_bare(&mut ui, "ol-loading");
}

#[test]
fn roles_dialogue_survive_the_mode_class() {
    let mut ui = Ui::new();
    open_dialogue(&mut ui);
    ui.frames(3);
    // The sync rewrites the root's and Goodbye's classes (mode, disabled): the role stays.
    assert_role(&mut ui, "ol-dialogue", role::SCREEN);
    assert_role(&mut ui, "ol-dialogue-topic", role::ROW);
    assert_role(&mut ui, "ol-dialogue-goodbye", role::ROW);
    assert_bare(&mut ui, "ol-dialogue-log");
}

#[test]
fn roles_journal() {
    let mut ui = Ui::new();
    open_journal(&mut ui);
    // The book is drawn by its own art on a dark ground, not framed.
    assert_bare(&mut ui, "ol-journal");
    assert_bare(&mut ui, "ol-journal-leaf");
}

#[test]
fn roles_inventory() {
    let mut ui = Ui::new();
    open_inventory(&mut ui, 6);
    assert_role(&mut ui, "ol-inventory", role::WINDOW);
    assert_role(&mut ui, "ol-inventory-grid", role::BOX);
    assert_role(&mut ui, "ol-inventory-split", role::WINDOW);
    assert_role(&mut ui, "ol-inventory-split-ok", role::FRAMED);
    assert_role(&mut ui, "ol-inventory-split-cancel", role::FRAMED);
    assert_bare(&mut ui, "ol-inventory-split-less");
    assert_role(&mut ui, "ol-tooltip", role::TIP);
    assert_bare(&mut ui, "ol-inventory-tab");
}

#[test]
fn roles_container() {
    let (mut ui, _) = open_container();
    // The quiet style: no window, box or framed button, except the amount box.
    assert_bare(&mut ui, "ol-container");
    assert_role(&mut ui, "ol-inventory-split", role::WINDOW);
}
