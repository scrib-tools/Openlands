//! The eye inside is reachable (exposure-tonemap.md "Inside a place under the open sky"): the shipped `sky-light` level as solid
//! bodies, the game's own look for the sky. The deep hall counts as inside, open ground and the market stall do not. No
//! window, no renderer, no install.

use mw_game_core::exterior::ExteriorCamera;
use ol_sky_bevy::{CameraEnclosureConfig, CameraPlace, CameraSkyShare};
use ol_tunables_bevy::TunablesPlugin;
use ol_world_bevy::ActiveWorldspace;

use super::*;

const LEVEL: &str = "sky-light";

#[test]
fn the_deep_hall_is_inside_and_the_street_is_not() {
    let level = Arc::new(find(LEVEL).expect("the level loads").1);
    let ws = worldspace(LEVEL);
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TunablesPlugin))
        .insert_resource(Assets::<Image>::default())
        .insert_resource(Assets::<Mesh>::default())
        .insert_resource(Assets::<StandardMaterial>::default())
        .insert_resource(Physics::default())
        .init_resource::<WorldspaceRegistry>()
        .init_resource::<ol_terrain_bevy::TerrainOrigin>()
        .init_resource::<CameraEnclosureConfig>()
        .insert_resource(ActiveWorldspace(Some(ws.clone())));
    crate::enclosure::add(&mut app);
    app.insert_resource(ActiveLevel(LevelSetup {
        level: level.clone(),
        worldspace: ws.clone(),
        actors: Arc::from(Vec::new()),
        placed: Vec::new(),
        solids: Vec::new(),
        texture_lab: None,
        rock_lab: None,
        camera: String::new(),
    }));
    app.world_mut().run_system_cached(spawn).expect("the objects stand");
    let mut physics = app.world_mut().resource_mut::<Physics>();
    physics.worlds.set_active(Some(ws));
    physics.worlds.active_world_mut().expect("the level's bodies").refresh_queries();
    let eye = app.world_mut().spawn((Camera3d::default(), ExteriorCamera, Transform::default())).id();
    app.update();
    assert!(app.world().get::<CameraSkyShare>(eye).is_none(), "off: nothing is asked");

    app.world_mut().resource_mut::<CameraEnclosureConfig>().0.enabled = true;
    let mut inside = |camera: &str| {
        let at = level.cameras.iter().find(|c| c.name == camera).unwrap_or_else(|| panic!("no camera {camera}"));
        // A new place each time, so the look starts fresh.
        app.world_mut().entity_mut(eye).remove::<CameraSkyShare>().insert((CameraPlace::Indoors(ol_sky_bevy::ol_sky::ExposurePlace::default()), GlobalTransform::from_translation(at.eye)));
        app.update();
        assert!(app.world().get::<CameraSkyShare>(eye).is_none(), "a place with its own light asks nothing");
        app.world_mut().entity_mut(eye).insert(CameraPlace::Sky);
        app.update();
        let share = app.world().get::<CameraSkyShare>(eye).expect("a look at the sky").0;
        println!("{camera}: {share:.2} of the sky");
        app.world().resource::<CameraEnclosureConfig>().0.inside(share)
    };
    assert!(inside("hall") > 0.9, "the deep hall");
    assert!(inside("overview") < 0.01, "open ground");
    assert!(inside("alley") < 0.5, "before the alley");
}
