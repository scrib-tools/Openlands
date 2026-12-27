//! AU-7 and AU-8 (scene `level-fight-music`): what can be checked without a Morrowind install: the scene, its switch, its panel, and
//! somebody in front of the player whom the game's AI drives. That the guard fights back is the game's, not tested here.

use ol_scenekit_bevy::ol_scenekit::Kit;

const LEVEL: &str = "fight-music";

#[test]
fn the_scene_turns_the_music_on_and_the_panel_binds() {
    let scenes = mw_base::GAME.text("scenes.ron");
    let scene = &scenes[scenes.find("name: \"level-fight-music\"").expect("the scene")..];
    let scene = &scene[..scene.find("\n        ),").expect("its end")];
    assert!(scene.contains("level: \"fight-music\"") && scene.contains("\"audio.music.battle=true\"") && scene.contains("\"AU-7\""));
    assert!(scene.contains("\"audio.script.enabled=true\"") && scene.contains("\"AU-8\""));
    let kit: Kit = super::kit::find(LEVEL).expect("the kit parses").expect("the level has a kit");
    let catalog = mw_devtools_bevy::perf::tunables::catalog_store().expect("the catalog");
    assert!(!ol_audio_bevy::ol_audio::MUSIC_BATTLE.default_value(), "off in the game");
    let mut app = bevy::prelude::App::new();
    app.add_message::<ol_console_bevy::ConsoleSubmit>();
    super::kit::console_rows(&mut app, &kit);
    let actions = app.world().resource::<ol_scenekit_bevy::KitActions>().clone();
    kit.check_bindings(|t| catalog.id(t).is_some(), |a| actions.has(a)).expect("every row is a tunable of the catalog or a console line");
    assert!(!ol_audio_bevy::ol_audio::SCRIPT_SOUND.default_value(), "off in the game");
    // What the buttons hand the console is what the script runner takes.
    app.insert_resource(ol_scenekit_bevy::ActiveKit { scene: "level-fight-music".into(), kit: kit.clone() });
    app.init_resource::<ol_scenekit_bevy::KitToast>();
    for id in ["track", "guard-says", "you-say"] {
        let line = ol_scenekit_bevy::press(app.world_mut(), id, None).expect("the button works");
        let parsed = mw_script::parse(&line, mw_script::SourceKind::DialogueResult, mw_script::FunctionTable::vanilla());
        assert!(parsed.diagnostics.iter().all(|d| d.severity() != mw_script::Severity::Error), "{line}");
    }
    assert_eq!(app.world().resource::<bevy::ecs::message::Messages<ol_console_bevy::ConsoleSubmit>>().len(), 3);
    let level = super::find(LEVEL).expect("the level loads").1;
    let at = |name: &str| level.spawn(name).expect(name).at;
    let guard = &level.actors[0];
    assert!(guard.ai && at("start").distance(at(&guard.spawn)) < 10.0);
    assert_eq!(at("start").with_y(0.0), level.cameras[0].eye.with_y(0.0));
}
