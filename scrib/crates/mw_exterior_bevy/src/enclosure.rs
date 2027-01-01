//! How much of the sky the camera sees, for the eye inside houses on the street (openlands exposure-tonemap.md "Inside a place
//! under the open sky"): a few rays a frame against the still world, as the lens rain's look for a roof. With
//! `exposure.enclosed.enabled` off, or in a place with its own light, it asks nothing of the physics.

use bevy::prelude::*;
use mw_game_core::exterior::ExteriorCamera;
use ol_controller::ProbeQuery;
use ol_coords::WorldPos;
use ol_physics::Layer;
use ol_physics_bevy::Physics;
use ol_sky_bevy::ol_sky::enclosure::{REACH_M, SkyShare};
use ol_sky_bevy::{CameraEnclosureConfig, CameraPlace, CameraSkyShare, ExposureReadout, SkySystems};
use ol_terrain_bevy::TerrainOrigin;

pub fn add(app: &mut App) {
    app.add_systems(Update, look.before(SkySystems::Apply));
}

type Eye = (Entity, &'static GlobalTransform, Option<&'static CameraPlace>, Option<&'static ExposureReadout>, Option<&'static mut CameraSkyShare>);

#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)] // system parameters
fn look(
    config: Option<Res<CameraEnclosureConfig>>,
    gi_sky_vis: Option<Res<ol_gi_bevy::GiCameraSkyVis>>,
    origin: Option<Res<TerrainOrigin>>,
    physics: Option<Res<Physics>>,
    time: Res<Time<Real>>,
    mut cameras: Query<Eye, With<ExteriorCamera>>,
    mut seen: Local<(SkyShare, u32)>,
    mut commands: Commands,
) {
    // When exterior DDGI cascades already report sky visibility at the camera (`ol_gi_bevy`
    // `sync_camera_sky_share`), skip physics raycasts completely.
    if gi_sky_vis.as_ref().and_then(|v| v.get()).is_some() {
        seen.0.forget();
        return;
    }
    let world = physics.as_ref().and_then(|p| p.worlds.active_world());
    for (entity, at, place, readout, share) in &mut cameras {
        let under_the_sky = matches!(place, None | Some(CameraPlace::Sky));
        let (Some(s), Some(origin), Some(world), true) = (config.as_ref().filter(|c| c.0.enabled), origin.as_ref(), world, under_the_sky) else {
            seen.0.forget();
            if share.is_some() {
                commands.entity(entity).remove::<CameraSkyShare>();
            }
            continue;
        };
        // A cut (door, travel, load, hours skipped): look everywhere at once.
        let cuts = readout.map_or(0, |r| r.cuts);
        if cuts != seen.1 {
            *seen = (SkyShare::default(), cuts);
        }
        let eye = WorldPos::new(origin.0.cell, at.translation());
        let open = seen.0.look(time.delta_secs(), s.0.ease_s, |way| world.probe(Layer::STATIC).cast(&ProbeQuery::ray(eye, way, REACH_M)).is_some());
        match share {
            Some(mut share) => {
                share.set_if_neq(CameraSkyShare(open));
            }
            None => {
                commands.entity(entity).insert(CameraSkyShare(open));
            }
        }
    }
}
