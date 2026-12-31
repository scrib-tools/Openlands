//! `level-light-hall` (LH-HALL-1) and `level-street-day`, `-night` (LH-STREET-1, -2) open: their panels bind what exists, and with
//! the files fetched every camera, lamp and mesh is there, in the ray tracing scene, and the sky's sun, or at night its moon,
//! stands where the file's does.

use std::collections::HashSet;

use bevy::color::LinearRgba;
use bevy::ecs::system::RunSystemOnce;
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, PrimitiveTopology};
use mw_devtools_bevy::perf::tunables::CATALOG;
use ol_level_bevy::place::LevelHost;
use ol_level_bevy::scene_file::PlacedScene;
use ol_physics_bevy::Physics;
use ol_physics_bevy::ol_physics::Layer;
use ol_scenekit_bevy::KitActions;
use ol_sky_bevy::GiSkipEmissive;

use super::*;
use crate::level::{find, kit, worldspace};

const NAME: &str = "light-hall";

/// The level with its file, when it has been fetched.
fn fetched(name: &str) -> Option<(Level, Vec<LoadedScene>)> {
    let mut level = find(name).expect("parses").1;
    // As the game finds it: through the content the base folder is mounted into.
    let base = ol_vfs::DirSource::scan("game", mw_base::GAME.dir().expect("the base folder")).expect("scans");
    let vfs = ol_vfs::Vfs::builder().mount(base).build();
    match load(&mut level, &vfs) {
        Ok(scenes) => Some((level, scenes)),
        Err(line) => {
            assert!(!line.contains('\n') && line.contains("scrib/tools/fetch_scene_files.sh"), "one line that names the script: {line}");
            eprintln!("skipping: {line}");
            None
        }
    }
}

#[test]
fn the_levels_name_their_script_and_their_panels_bind() {
    for (name, panel) in [(NAME, NAME), ("street-day", "street"), ("street-night", "street")] {
        names_its_script_and_binds(name, panel);
    }
}

fn names_its_script_and_binds(name: &str, panel: &str) {
    let level = find(name).expect("parses").1;
    let get = level.scene_files[0].get.clone().expect("how to get it");
    let script = get.split(' ').next_back().expect("a script");
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../");
    let text = std::fs::read_to_string(format!("{root}{script}")).expect("the script is there");
    assert!(text.contains(&level.scene_files[0].file), "it fetches this file");
    let panel = kit::find(panel).expect("parses").expect("a kit file");
    let mut app = App::new();
    kit::camera_row(&mut app, &level);
    let known: HashSet<&str> = CATALOG.iter().flat_map(|(_, list)| list.iter().map(|d| d.name())).collect();
    let actions = app.world().resource::<KitActions>();
    panel.check_bindings(|n| known.contains(n), |a| actions.has(a)).expect("every row binds something that exists");
}

/// The scene in a world with everything drawing takes.
fn stood(scene: &LoadedScene, level: &str) -> (World, PlacedScene) {
    let ws = worldspace(level);
    let mut app = App::new();
    ol_level_bevy::place::add(&mut app);
    app.init_resource::<Physics>().init_resource::<Assets<Mesh>>().init_resource::<Assets<StandardMaterial>>().init_resource::<Assets<Image>>();
    let mut world = std::mem::take(app.world_mut());
    let (at, scene) = (ws.clone(), scene.clone());
    let placed: PlacedScene = world.run_system_once(move |mut host: LevelHost| host.place_scene(&scene, &at)).expect("stands");
    (world, placed)
}

/// In the ray tracing scene and casting, every one; the lamps' own glass gives the probes nothing. How many other things glow.
fn drawn(world: &mut World, placed: &PlacedScene) -> usize {
    let mut drawn = world.query::<(&Name, &Mesh3d, &MeshMaterial3d<StandardMaterial>, Has<NotShadowCaster>, Has<GiSkipEmissive>)>();
    let (meshes, materials) = (world.resource::<Assets<Mesh>>(), world.resource::<Assets<StandardMaterial>>());
    let layout = [Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_TANGENT.id];
    let (mut count, mut glow) = (0, 0);
    for (name, mesh, material, silent, skipped) in drawn.iter(world) {
        let mesh = meshes.get(&mesh.0).expect("made");
        let of: Vec<_> = mesh.attributes().map(|(a, _)| a.id).collect();
        assert!(of == layout && mesh.enable_raytracing && mesh.primitive_topology() == PrimitiveTopology::TriangleList && matches!(mesh.indices(), Some(Indices::U32(_))), "{name}");
        assert!(!silent, "{name} casts");
        let glows = materials.get(&material.0).expect("made").emissive != LinearRgba::BLACK;
        assert!(glows || !skipped, "{name}");
        glow += usize::from(glows && !skipped);
        count += 1;
    }
    assert_eq!(count, placed.meshes.len());
    glow
}

/// The player's start stands on the ground.
fn stands_on_the_ground(world: &mut World, level: &Level) {
    let ws = worldspace(&level.name);
    let start = level.spawns[0].at.as_dvec3() + bevy::math::DVec3::Y;
    let mut physics = world.resource_mut::<Physics>();
    let bodies = physics.world_mut(&ws).expect("bodies");
    bodies.refresh_queries();
    let down = bodies.probe(Layer::STATIC).cast(&ol_controller::ProbeQuery::ray(ol_coords::WorldPos::from_f64(start), Vec3::NEG_Y, 3.0));
    assert!(down.is_some_and(|(_, hit)| (hit.distance - 1.05).abs() < 0.02), "{down:?}");
}

#[test]
fn the_real_hall_brings_its_rooms_lamps_and_meshes() {
    let Some((level, scenes)) = fetched(NAME) else { return };
    let hall = &scenes[0];
    assert_eq!((hall.scene.cameras.len(), level.cameras.len()), (17, 18), "seventeen of the file, one of the level");
    for room in ["0-hall", "1.4-leaks", "2.6-cove", "3.4-reflector"] {
        assert!(level.cameras.iter().any(|c| c.name == room), "{room}");
    }
    let (mut world, placed) = stood(hall, NAME);
    println!("{} meshes, {} triangles, {} colliders, {} lamps", placed.meshes.len(), placed.triangles, placed.bodies, placed.lamps.len());
    assert_eq!(placed.lamps.len(), 12);
    assert!(placed.meshes.len() >= 152 && placed.triangles > 130_000, "{placed:?}");
    assert_eq!(world.query::<&SpotLight>().iter(&world).count(), 4, "the four flat lamps");

    let glow = drawn(&mut world, &placed);
    assert!(glow >= 5, "the hall's panels, 2.5's, the letters: {glow}");
    let pictures = world.resource::<Assets<Image>>();
    assert_eq!(pictures.iter().filter(|(_, i)| i.texture_descriptor.mip_level_count > 1).count(), 12, "every picture unpacks");
    stands_on_the_ground(&mut world, &level);
}

/// At the level's hour the sky's sun has the height of the file's, and turned it stands in its place.
#[test]
fn the_skys_sun_stands_over_the_files() {
    for name in [NAME, "street-day"] {
        sun_stands_over_the_files(name);
    }
}

fn sun_stands_over_the_files(name: &str) {
    let Some((level, scenes)) = fetched(name) else { return };
    let (day, hour) = (172.0, level.hour.expect("an hour"));
    let mut settings = SkySettings::default();
    settings.orbit.north_heading_deg = north_heading(&scenes, day, hour).expect("the file has a sun");
    let ours = settings.orbit.evaluate(&SkyClock::at(day, hour, &settings.calendar), &settings.calendar).sun.direction;
    let theirs = scenes[0].to_sun().expect("a sun");
    assert!(ours.angle_between(theirs).to_degrees() < 0.5, "{ours} and {theirs}");
}

#[test]
fn the_real_street_brings_its_houses_by_day_and_its_lanterns_at_night() {
    for (name, lamps, glowing) in [("street-day", 0, 0), ("street-night", 5, 7)] {
        let Some((level, scenes)) = fetched(name) else { return };
        for camera in ["lane", "bridge", "overview", "fly", "start"] {
            assert!(level.cameras.iter().any(|c| c.name == camera), "{name}: {camera}");
        }
        let surfaces = &scenes[0].scene.surfaces;
        assert!(surfaces.iter().all(|s| s.normal_map.is_none() && s.metallic_roughness_map.is_none() && s.emissive_map.is_none()), "{name}: base colour maps alone");
        let (mut world, placed) = stood(&scenes[0], name);
        println!("{name}: {} meshes, {} triangles, {} colliders, {} lamps", placed.meshes.len(), placed.triangles, placed.bodies, placed.lamps.len());
        assert_eq!((placed.meshes.len(), placed.bodies, placed.lamps.len()), (22, 22, lamps), "{name}");
        assert_eq!(drawn(&mut world, &placed), glowing, "{name}: the windows and the other lanterns light through the probes");
        assert_eq!(world.query::<&DirectionalLight>().iter(&world).count(), 0, "{name}: the sky is ours");
        let pictures = world.resource::<Assets<Image>>();
        assert_eq!(pictures.iter().filter(|(_, i)| i.texture_descriptor.mip_level_count > 1).count(), 9, "{name}: every picture unpacks");
        stands_on_the_ground(&mut world, &level);
    }
}

/// At night the file's far light is a moon: ours comes over it, full enough to be seen, and the sun stays under the horizon.
#[test]
fn the_streets_moon_turns_our_moon_and_never_the_sun() {
    let Some((level, scenes)) = fetched("street-night") else { return };
    let (day, hour) = (172.0, level.hour.expect("an hour"));
    assert!(scenes[0].to_sun().is_none());
    let theirs = scenes[0].to_moon().expect("a moon");
    let mut settings = SkySettings::default();
    mw_environment_bevy::night_sky::apply(&mut settings);
    settings.orbit.north_heading_deg = north_heading(&scenes, day, hour).expect("the street has a moon");
    let sky = settings.evaluate(&SkyClock::at(day, hour, &settings.calendar), &Weather::default());
    let ours = &sky.night.moons[0];
    let off = ours.position.direction.angle_between(theirs).to_degrees();
    println!("the moon {off:.2} degrees off, {:.2} lit; the sun {:.1} degrees high", ours.illuminated, sky.celestial.sun.elevation_deg());
    assert!(off < 1.0 && ours.illuminated > 0.5 && ours.alpha > 0.99, "{ours:?}");
    assert!(sky.celestial.sun.elevation_deg() < -6.0);
}
