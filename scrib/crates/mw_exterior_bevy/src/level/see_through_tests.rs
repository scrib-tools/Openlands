//! GI-through-1 is reachable (scene `level-see-through`; see-through-light.md): what hangs there is half before a dark mouth and half
//! before the wall, in the shade; the switches are off in the game, on in the scene and on the panel; and the shipped rule makes
//! cloth of the baked folding screen. No window, no renderer; the last test needs an install and its bake.

use ol_cloth_bevy::ol_cloth::{BendSettings, ClothKind, ClothParts, ENABLED, Geometry, PartsLibrary, register_kinds, sheets};
use ol_level::{Material, Shape};
use ol_model::Cooked;
use ol_model::steps::MeshCookStep;
use ol_scenekit_bevy::ol_scenekit::Kit;
use ol_scenekit_bevy::{KitActions, ScenekitPlugin};
use ol_sky_bevy::ol_sky::{SkyClock, SkySettings, Weather};
use ol_surface_bevy::sky_visibility::SKY_VOLUME_ENABLED;

use super::*;

const LEVEL: &str = "see-through";
const SCREEN: &str = "meshes/f/furn_wallscreen_01.nif";
/// Half the width of the screen's cloth (m), as measured on the model.
const SCREEN_HALF: f32 = 0.78;

#[test]
fn everything_hangs_half_before_a_mouth_and_in_the_shade() {
    let level = find(LEVEL).expect("the level loads").1;
    let wall = |x: f32| {
        level.objects.iter().any(|o| {
            let Shape::Box { size } = o.shape else { return false };
            o.name.as_deref().is_some_and(|n| n.starts_with("front")) && (o.at.x - x).abs() < 0.5 * size.x
        })
    };
    let panel = level.objects.iter().find(|o| o.name.as_deref() == Some("panel")).expect("the panel");
    let Shape::Box { size } = panel.shape else { panic!("a box") };
    assert!(panel.material == Material::Gauze && Material::Gauze.opacity() < 1.0);
    let screen = level.placed.iter().find(|p| p.name.as_deref() == Some("screen")).expect("the screen");
    for (x, half) in [(panel.at.x, 0.5 * size.x), (screen.at.x, SCREEN_HALF)] {
        assert!(!wall(x) && wall(x - 0.9 * half) && wall(x + 0.9 * half), "a mouth behind its middle, the wall behind its sides");
    }
    let mut settings = SkySettings::default();
    mw_environment_bevy::night_sky::apply(&mut settings);
    let sun = settings.evaluate(&SkyClock::at(172.0, 11.0, &settings.calendar), &Weather::default()).sun.direction;
    println!("the sun stands toward {sun}");
    assert!(sun.dot(Vec3::NEG_Z) < 0.0, "the front is in the shade");
}

#[test]
fn the_switches_are_off_in_the_game_and_on_in_the_scene() {
    let scenes = mw_base::GAME.text("scenes.ron");
    let scene = &scenes[scenes.find("name: \"level-see-through\"").expect("the scene")..];
    let scene = &scene[..scene.find("\n        ),").expect("its end")];
    for part in ["level: \"see-through\"", "gi.sky.volume.enabled=true", "cloth.enabled=true", "\"GI-through-1\""] {
        assert!(scene.contains(part), "{part}");
    }
    assert!(!SKY_VOLUME_ENABLED.default_value() && !ENABLED.default_value());
    let kit: Kit = kit::find(LEVEL).expect("the kit parses").expect("the level has a kit");
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), ScenekitPlugin));
    kit::add(&mut app, Some(LEVEL));
    let catalog = mw_devtools_bevy::perf::tunables::catalog_store().expect("the catalog");
    let actions = app.world().resource::<KitActions>();
    kit.check_bindings(|t| catalog.id(t).is_some(), |a| actions.has(a)).expect("every row is bound");
    assert_eq!(kit.checks.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["GI-through-1"]);
}

/// The record places the model, the shipped rule names its cloth, and that is one flat sheet.
#[test]
fn the_folding_screen_becomes_cloth() {
    let (Some(game), Some(bake)) = (mw_testkit::vanilla(), mw_testkit::bake()) else { return };
    let level = find(LEVEL).expect("the level loads").1;
    let placed = actors::resolve_placed(&level, &game.db);
    assert_eq!(placed.len(), 2);
    assert!(placed.iter().all(|p| p.model.as_ref().is_some_and(|m| m.as_str() == SCREEN)), "{placed:?}");

    let mut db = ol_records::RecordDb::new();
    register_kinds(&mut db).unwrap();
    let source = db.add_source("shipped", &[]);
    for file in ["records/cloth/parts.ron", "records/cloth/panel.ron"] {
        let applied = ol_records::apply_record_file(&mut db, source, &mw_base::GAME.text(file), ol_records::RecordFormat::Ron).unwrap();
        assert!(applied.errors.is_empty(), "{:?}", applied.errors);
    }
    let mut rules = PartsLibrary::default();
    assert!(rules.refill(&db).is_empty());
    let rule: &ClothParts = rules.of(SCREEN).expect("a rule for the screen");
    let digest = bake.manifest.get(MeshCookStep::ID, SCREEN).expect("the screen is baked");
    let Cooked::Static(model) = Cooked::from_bytes(&bake.store.get(&digest).unwrap()).unwrap() else { panic!("a static") };
    let mut cloths = Vec::new();
    for sub in &model.lods[0].submeshes {
        let material = &model.materials[sub.material as usize];
        let Some(named) = rule.part(&material.name, material.base_color_texture.as_deref()) else { continue };
        let (vertices, indices) = sub.decode().unwrap();
        let part = Geometry { positions: vertices.iter().map(|v| v.position).collect(), indices, ..Geometry::default() };
        let kind = db.iter::<ClothKind>().find(|(id, _)| **id == named.cloth).expect("the kind").1;
        cloths.extend(sheets(&part, named, kind, None, 0.15, &BendSettings::default()).expect("a sheet"));
    }
    assert_eq!(cloths.len(), 1, "its two sides are one cloth; the wood stays");
    let (w, h) = cloths[0].fit.size;
    println!("{w:.2} by {h:.2} m");
    assert!((w - 2.0 * SCREEN_HALF).abs() < 0.05 && (h - 1.37).abs() < 0.05);
}
