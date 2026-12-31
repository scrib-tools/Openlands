//! A level's `scene_files` in this game (`openlands/docs/specs/test-levels.md` "Scene files"): where their files are read,
//! the sky turned so that its sun, or at night its moon, stands over the file's, and the scenes in the world (`ol_level_bevy::scene_file`).

use bevy::prelude::*;
use ol_app_bevy::WorldAlive;
use ol_level::Level;
use ol_level_bevy::place::LevelHost;
use ol_level_bevy::scene_file::{self, LoadedScene, turn_of_sky};
use ol_sky_bevy::ol_sky::{SkyClock, SkySettings, Weather};
use ol_world::WorldspaceId;

/// How far off in height ours may stand from the file's sun or moon before the log says so, degrees.
const OFF_DEG: f32 = 2.0; // tunables: const (a line in the log)

/// The level's scene files, read through the game's content, so a mod can bring one; `level` gets their cameras.
pub fn load(level: &mut Level, vfs: &ol_vfs::Vfs) -> Result<Vec<LoadedScene>, String> {
    scene_file::load(level, &|path| vfs.read(&ol_vfs::VfsPath::new(path).ok()?).ok())
}

/// Which way the sky's north lies so that its sun, at the start's `day` and `hour`, stands over the first scene file's sun; for
/// files with a moon and no sun, so that the larger of the game's moons stands over it. None with neither. The height is
/// the hour's (a moon's: the day's too), so the scene names one that fits.
pub fn north_heading(scenes: &[LoadedScene], day: f64, hour: f64) -> Option<f32> {
    let mut settings = SkySettings::default();
    mw_environment_bevy::night_sky::apply(&mut settings);
    let clock = SkyClock::at(day, hour, &settings.calendar);
    let (body, ours, theirs) = if let Some(theirs) = scenes.iter().find_map(LoadedScene::to_sun) {
        ("sun", settings.orbit.evaluate(&clock, &settings.calendar).sun, theirs)
    } else {
        let theirs = scenes.iter().find_map(LoadedScene::to_moon)?;
        ("moon", settings.evaluate(&clock, &Weather::default()).night.moons[0].position, theirs)
    };
    let off = ours.elevation_deg() - theirs.y.clamp(-1.0, 1.0).asin().to_degrees();
    if off.abs() > OFF_DEG {
        warn!("scene file: the {body} stands {off:.1} degrees higher than the file's on day {day} at {hour:.2} h: give the scene another hour");
    }
    Some(settings.orbit.north_heading_deg + turn_of_sky(ours.direction, theirs))
}

#[derive(Resource)]
struct SceneFiles {
    scenes: Vec<LoadedScene>,
    worldspace: WorldspaceId,
}

/// The scenes stand in the level while the world does; nothing for a level without one. After `level::add`.
pub fn add(app: &mut App, scenes: Vec<LoadedScene>, worldspace: &WorldspaceId) {
    if scenes.is_empty() {
        return;
    }
    scene_file::add(app);
    app.insert_resource(SceneFiles { scenes, worldspace: worldspace.clone() })
        .add_systems(OnEnter(WorldAlive), stand.after(crate::exterior::WorldSetup));
}

fn stand(mut host: LevelHost, files: Res<SceneFiles>) {
    for scene in &files.scenes {
        let started = std::time::Instant::now();
        let placed = host.place_scene(scene, &files.worldspace);
        info!(
            "scene file {}: {} meshes ({} triangles), {} colliders, {} lamps, {} cameras, {}, stands after {:.0} ms",
            scene.def.file,
            placed.meshes.len(),
            placed.triangles,
            placed.bodies,
            placed.lamps.len(),
            scene.scene.cameras.len(),
            if scene.to_sun().is_some() { "a sun" } else if scene.to_moon().is_some() { "a moon" } else { "no sun" },
            started.elapsed().as_secs_f64() * 1e3
        );
        if let Some(credit) = &scene.scene.copyright {
            info!("scene file {}: {credit}", scene.def.file);
        }
    }
}

#[cfg(test)]
#[path = "scene_files_tests.rs"]
mod tests;
