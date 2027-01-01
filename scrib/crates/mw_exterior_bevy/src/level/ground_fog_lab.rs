//! Interactive ground fog lab (`levels/ground-fog.ron`, `ground-fog.kit.ron`, scene `level-ground-fog`;
//! spec `openlands/docs/specs/ground-fog.md`).
//!
//! Spawns four coloured ground-level point lights around the courtyard (warm amber, arcane cyan,
//! emerald lantern, soft violet brazier) so light scattering through the swirling fluid mist can be
//! tested alongside the placed street lamps, and wires the kit's `lab-hour` time-of-day slider.

use bevy::prelude::*;
use ol_app_bevy::WorldAlive;
use ol_coords::WorldPos;
use ol_scenekit_bevy::KitAppExt;
use ol_scenekit_bevy::ol_scenekit::KitValue;
use ol_sky_bevy::GameClock;
use ol_world::WorldspaceId;
use ol_world_bevy::{WorldspaceRegistry, to_grid};

/// Level file stem (`levels/ground-fog.ron`).
pub const LEVEL: &str = "ground-fog";

const MS_PER_HOUR: u64 = 3_600_000;

/// Coloured low courtyard lights: `(label, xyz, sRGB colour, nominal radius m)`.
const COLOURED_LIGHTS: [(&str, [f32; 3], [f32; 3], f32); 4] = [
    ("amber brazier", [-4.5, 0.9, -2.5], [1.0, 0.62, 0.22], 4.5),
    ("cyan wisp", [4.5, 0.85, -2.5], [0.22, 0.78, 1.0], 4.5),
    ("emerald lantern", [-4.5, 0.9, 4.5], [0.28, 0.95, 0.48], 4.5),
    ("violet crystal", [4.5, 0.9, 4.5], [0.76, 0.34, 1.0], 4.5),
];

#[derive(Resource)]
struct FogLabWorld(WorldspaceId);

/// Wires the ground-fog courtyard lab's coloured lights and hour slider.
pub fn add(app: &mut App, worldspace: &WorldspaceId) {
    app.insert_resource(FogLabWorld(worldspace.clone()))
        .add_systems(OnEnter(WorldAlive), spawn_coloured_lights.after(crate::exterior::WorldSetup))
        .kit_action("lab-hour", |world, value| {
            let Some(KitValue::Float(h)) = value else { return String::new() };
            let Some(mut clock) = world.get_resource_mut::<GameClock>() else { return "no clock in this run".to_owned() };
            let day = 24 * MS_PER_HOUR;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
            let at = (h.clamp(0.0, 24.0) * MS_PER_HOUR as f64) as u64;
            clock.now.0 = clock.now.0 / day * day + at;
            format!("hour {h:.2}")
        })
        .kit_value("lab-hour", |world| Some(KitValue::Float(world.get_resource::<GameClock>()?.now.hours().rem_euclid(24.0))));
}

fn spawn_coloured_lights(
    mut commands: Commands,
    mut registry: ResMut<WorldspaceRegistry>,
    lab: Res<FogLabWorld>,
    calibration: Res<mw_assets::LightCalibration>,
) {
    let entry = registry.ensure(&mut commands, &lab.0);
    for (i, &(name, pos, color, radius)) in COLOURED_LIGHTS.iter().enumerate() {
        let info = mw_world::LightInfo { color, radius, animation: mw_world::LightAnimation::Steady, fire: false };
        let (cell, transform) = to_grid(WorldPos::from_f64(Vec3::from_array(pos).as_dvec3()));
        #[allow(clippy::cast_possible_truncation)]
        let light = mw_assets::lights::spawn_light(&mut commands, &calibration, &info, None, transform, 2000 + i as u32);
        commands.entity(light).try_insert((
            Name::new(format!("ground-fog {name}")),
            cell,
            transform,
            entry.layers().light(),
            ChildOf(entry.root),
        ));
    }
    info!("ground-fog lab: spawned {} coloured courtyard lights", COLOURED_LIGHTS.len());
}

#[cfg(test)]
mod tests {
    use bevy::prelude::*;
    use ol_scenekit_bevy::{KitActions, ScenekitPlugin};

    use super::{LEVEL, add};
    use crate::level::{find, kit, worldspace};

    #[test]
    fn ground_fog_level_and_kit_load_and_hold_sword_and_lights() {
        let (_, level) = find(LEVEL).expect("ground-fog.ron loads");
        assert_eq!(level.name, LEVEL);
        assert!(level.player_held.iter().any(|w| w == "iron longsword"), "player starts with a sword");
        assert!(!level.actors.is_empty(), "wandering NPC present for continuous trails");

        let kit = kit::find(LEVEL).expect("ground-fog.kit.ron parses").expect("kit present");
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, ScenekitPlugin));
        kit::add(&mut app, Some(LEVEL));
        add(&mut app, &worldspace(LEVEL));
        let catalog = mw_devtools_bevy::perf::tunables::catalog_store().expect("catalog");
        let actions = app.world().resource::<KitActions>();
        kit.check_bindings(|t| catalog.id(t).is_some(), |a| actions.has(a))
            .expect("every kit row binds to a catalog tunable or registered action");
        assert_eq!(kit.checks.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["GRF-1"]);

        let scenes = mw_base::GAME.text("scenes.ron");
        assert!(scenes.contains("level-ground-fog"), "scenes.ron registers level-ground-fog");
    }
}
