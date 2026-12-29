//! The shared pieces of the lamp shadow chain in a running host: floating-origin shifts, streamed
//! batches (their boxes, their listed instances, grass) and the lamps a door fade waits for.

use bevy_app::App;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemState;
use bevy_camera::visibility::InheritedVisibility;
use bevy_math::{IVec3, Vec3, Vec4};
use bevy_pbr::gpu_instance_batch::GpuBatchedMesh3d;
use bevy_transform::components::{GlobalTransform, Transform};
use ol_world_bevy::big_space::plugin::BigSpaceMinimalPlugins;
use ol_world_bevy::big_space::prelude::{BigSpace, CellCoord, FloatingOrigin, Grid};
use ol_world_bevy::{BatchedStaticCasters, CasterCell, IndexedCasterBatch, NotLampShadowCaster, StaticCastersChanged, WorldspaceId, world_grid};

use crate::LampCapturesPending;
use crate::lamp_common::OriginShifts;
use crate::local_shadows_tests::{Room, room};

fn batch(room: &mut Room) -> Entity {
    let mesh = GpuBatchedMesh3d { mesh: bevy_asset::Handle::default(), max_capacity: 1, ranges: Vec::new() };
    room.app.world_mut().spawn((mesh, InheritedVisibility::VISIBLE)).id()
}

/// Faces drawn over `frames`.
fn drawn(room: &mut Room, frames: usize) -> u8 {
    room.run(frames).iter().fold(0, |m, (draw, _)| m | draw)
}

/// This frame's shift of each of `of`.
fn shifts_of(app: &mut App, shifts: &mut OriginShifts, of: [Entity; 2]) -> [Vec3; 2] {
    type Grids<'w, 's> = (Query<'w, 's, (Entity, &'static Grid)>, Query<'w, 's, &'static ChildOf>);
    let mut state: SystemState<Grids> = SystemState::new(app.world_mut());
    let (grids, parents) = state.get(app.world()).expect("valid");
    shifts.update(grids.iter());
    of.map(|e| shifts.of(e, &parents).into())
}

/// Only an entity's own grid shifts it (BG-70/71, F3): a rebase of one worldspace by three cells is
/// known as that shift for its lamps, for one frame, and is none for the other worldspace's.
#[test]
fn an_origin_shift_is_per_grid() {
    let mut app = App::new();
    app.add_plugins((bevy::MinimalPlugins, BigSpaceMinimalPlugins));
    let mut space = || {
        let grid = app.world_mut().spawn((BigSpace::default(), world_grid(), GlobalTransform::default())).id();
        let origin = app.world_mut().spawn((CellCoord::default(), Transform::IDENTITY, FloatingOrigin, ChildOf(grid))).id();
        let lamp = app.world_mut().spawn((CellCoord::default(), Transform::IDENTITY, ChildOf(grid))).id();
        (grid, origin, lamp)
    };
    let ((grid, origin, in_a), (.., in_b)) = (space(), space());
    let mut shifts = OriginShifts::default();
    app.update();
    assert_eq!(shifts_of(&mut app, &mut shifts, [in_a, in_b]), [Vec3::ZERO; 2], "first sight");
    app.world_mut().get_mut::<CellCoord>(origin).expect("proxy").x += 3;
    app.update();
    let edge = app.world().get::<Grid>(grid).expect("a grid").cell_edge_length();
    assert_eq!(shifts_of(&mut app, &mut shifts, [in_a, in_b]), [Vec3::new(-3.0 * edge, 0.0, 0.0), Vec3::ZERO]);
    app.update();
    assert_eq!(shifts_of(&mut app, &mut shifts, [in_a, in_b]), [Vec3::ZERO; 2], "over");
}

/// BG-72: a cell committed beside the lamp redraws the faces its box meets and no other; one out
/// of reach redraws nothing. Grass batches are in no list.
#[test]
fn a_cell_commit_redraws_only_the_faces_its_box_meets() {
    let mut room = room(true);
    let scenery = batch(&mut room);
    let grass = batch(&mut room);
    room.app.world_mut().entity_mut(grass).insert(NotLampShadowCaster);
    room.run(10);
    assert!(room.ready());
    assert!(room.list(0).contains(&scenery) && !room.list(0).contains(&grass));
    room.app.world_mut().write_message(StaticCastersChanged { min: Vec3::new(1.5, -0.5, -0.5), max: Vec3::new(2.5, 0.5, 0.5) });
    assert_eq!(drawn(&mut room, 10), 0b1, "+X alone");
    room.app.world_mut().write_message(StaticCastersChanged { min: Vec3::splat(40.0), max: Vec3::splat(41.0) });
    assert_eq!(drawn(&mut room, 10), 0, "out of reach");
}

/// BG-75: a batch whose instances are listed counts on the faces they meet; an unlisted one on all.
#[test]
fn a_listed_batch_takes_only_the_faces_its_instances_meet() {
    for (listed, faces) in [(true, 0b01_1001), (false, 0b11_1111)] {
        let mut room = room(true);
        let cell = CasterCell::new(IVec3::ZERO, vec![Vec4::new(0.0, 0.0, -3.0, 0.5)]);
        room.app.world_mut().resource_mut::<BatchedStaticCasters>().insert(WorldspaceId::from("test"), IVec3::ZERO, cell);
        let batch = batch(&mut room);
        if listed {
            room.app.world_mut().entity_mut(batch).insert(IndexedCasterBatch);
        }
        assert_eq!(drawn(&mut room, 10), faces, "listed: {listed}");
    }
}

/// BG-73: an arrival's lamp is pending until its faces are drawn and confirmed.
#[test]
fn a_lamp_is_pending_until_its_shadow_is_confirmed() {
    let mut room = room(true);
    let count = |room: &mut Room| {
        let mut state: SystemState<LampCapturesPending> = SystemState::new(room.app.world_mut());
        state.get(room.app.world()).expect("valid").count(Vec3::ZERO, 50.0)
    };
    room.run(1);
    assert_eq!(count(&mut room), 1);
    room.run(10);
    assert_eq!(count(&mut room), 0);
}
