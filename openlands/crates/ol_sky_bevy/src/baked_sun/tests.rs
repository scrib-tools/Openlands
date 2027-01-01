//! Headless tests for cached static sun shadows (`shadow.sun.baked`):
//! - Live toggle on/off (`Tunables` + `bind_tunables`): cascade 0 stays untouched, cascades `1..N`
//!   bake at most 1 per frame, static vs dynamic caster split, `FinishedBakes` promotion, and
//!   clean `forget_shadows` restoration when toggled off.
//! - `StaticCastersChanged` AABB invalidation (overlapping invalidates, disjoint does not).
//! - `cascade_hold` exclusivity (yields cascades `>= 1` while keeping `shadow.sun.anchor` on
//!   cascade 0).

use std::time::Duration;

use bevy_app::{App, PostUpdate, Update};
use bevy_asset::{AssetEvent, Handle};
use bevy_camera::primitives::Aabb;
use bevy_camera::visibility::{InheritedVisibility, NoCpuCulling};
use bevy_camera::{Camera, Camera3d, Projection};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_light::cascade::build_directional_light_cascades;
use bevy_light::{Cascades, DirectionalLight, DirectionalLightShadowMap};
use bevy_math::{Mat4, Quat, Vec3};
use bevy_mesh::Mesh3d;
use bevy_time::{Real, Time};
use bevy_transform::components::{GlobalTransform, Transform};
use ol_sky::baked_sun::{BAKED, OUTDATED_SECONDS};
use ol_sky::cascade_hold::CascadeHoldConfig;
use ol_tunables::Value;
use ol_tunables_bevy::{Tunables, TunablesPlugin};
use ol_world_bevy::StaticCastersChanged;

use crate::cascade_hold::{CascadeHoldStats, HeldSunCascades, MovesInPlace, SunCascadeHold, hold_far_cascades};
use crate::{CascadeSplits, LampShadowMobility};

use super::cells::{FinishedBakes, ShadowPlan};
use super::{BakedSunShadows, BakedSunStats, DynamicShadowCaster, bind_tunables, build};

fn headless_app() -> (App, Entity, Entity) {
    let mut app = App::new();
    app.add_plugins(TunablesPlugin)
        .init_resource::<Time<Real>>()
        .add_message::<StaticCastersChanged>()
        .add_message::<AssetEvent<Image>>()
        .insert_resource(DirectionalLightShadowMap { size: 2048 });
    build(&mut app);
    bind_tunables(&mut app);
    // Run Bevy's cascade build before `plan_shadows` in `PostUpdate`.
    app.add_systems(
        PostUpdate,
        build_directional_light_cascades
            .in_set(bevy_light::SimulationLightSystems::UpdateDirectionalLightCascades),
    );
    let camera = app
        .world_mut()
        .spawn((
            Camera::default(),
            Camera3d::default(),
            Projection::default(),
            GlobalTransform::from(Transform::from_xyz(0.0, 10.0, 0.0)),
        ))
        .id();
    let splits = CascadeSplits {
        num_cascades: 3,
        minimum_distance: 0.1,
        split_near: 1.0,
        maximum_distance: 205.0,
        lambda: 0.7,
        overlap_proportion: 0.2,
    };
    let light = app
        .world_mut()
        .spawn((
            DirectionalLight {
                shadow_maps_enabled: true,
                ..Default::default()
            },
            splits.build(),
            Cascades::default(),
            GlobalTransform::from(Transform::from_rotation(
                Quat::from_rotation_y(0.5) * Quat::from_rotation_x(-0.8),
            )),
        ))
        .id();
    (app, camera, light)
}

fn advance_real_time(app: &mut App, secs: f32) {
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_secs_f32(secs));
}

fn set_baked_tunable(app: &mut App, enabled: bool) {
    let mut tunables = app.world_mut().resource_mut::<Tunables>();
    let id = tunables.id_of(&BAKED).expect("shadow.sun.baked registered");
    tunables.set(id.untyped(), Value::Bool(enabled)).expect("set shadow.sun.baked");
}

fn matrices(app: &App, light: Entity, camera: Entity) -> Vec<Mat4> {
    app.world()
        .get::<Cascades>(light)
        .expect("cascades")
        .cascades[&camera]
        .iter()
        .map(|c| c.clip_from_world)
        .collect()
}

/// Live toggle on/off: off leaves stock Bevy cascades untouched; turning on plans cascades `1..N`
/// (never cascade 0), bakes at most 1 cascade per frame, splits static vs dynamic casters, promotes
/// completed bakes, and turning off calls `forget_shadows` restoring stock cascades cleanly.
#[test]
fn live_toggle_plans_bakes_splits_casters_and_restores_stock() {
    let (mut app, camera, light) = headless_app();

    // Spawn 2 static casters (one explicit `Static`, one `NoCpuCulling`) and 2 dynamic movers.
    let static_a = app
        .world_mut()
        .spawn((
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-2.0), Vec3::splat(2.0)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(0.0, 2.0, -35.0)),
            LampShadowMobility::Static,
        ))
        .id();
    let static_b = app
        .world_mut()
        .spawn((
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-2.0), Vec3::splat(2.0)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(5.0, 2.0, -40.0)),
            NoCpuCulling,
        ))
        .id();
    let mover_a = app
        .world_mut()
        .spawn((
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(0.0, 2.0, -30.0)),
            MovesInPlace,
        ))
        .id();
    let mover_b = app
        .world_mut()
        .spawn((
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(1.0, 2.0, -32.0)),
            DynamicShadowCaster,
        ))
        .id();

    // Off by default.
    advance_real_time(&mut app, 0.016);
    app.update();
    assert!(!app.world().resource::<BakedSunShadows>().enabled);
    assert_eq!(app.world().resource::<ShadowPlan>().slot_count(), 0);
    let stock_mats = matrices(&app, light, camera);

    // Enable live via tunable.
    set_baked_tunable(&mut app, true);
    advance_real_time(&mut app, 0.016);
    app.update();
    assert!(app.world().resource::<BakedSunShadows>().enabled);
    assert_eq!(app.world().resource::<ShadowPlan>().slot_count(), 2, "cascades 1 and 2 only");
    assert!(app.world().resource::<ShadowPlan>().slot_ids(0).is_none(), "cascade 0 stays untouched");

    // At most 1 bake starts per frame: cascade 1 starts, cascade 2 waits.
    let (c1_cur, c1_next) = app.world().resource::<ShadowPlan>().slot_ids(1).expect("slot 1");
    let (c2_cur, c2_next) = app.world().resource::<ShadowPlan>().slot_ids(2).expect("slot 2");
    assert!(c1_cur.is_none() && c1_next.is_some(), "cascade 1 baking first");
    assert!(c2_cur.is_none() && c2_next.is_none(), "cascade 2 waits while 1 bakes");

    // Static bake list contains only the two static casters, never the dynamic movers.
    let next_casters = app
        .world()
        .resource::<ShadowPlan>()
        .slot_next_casters(1)
        .expect("next casters");
    assert!(next_casters.contains(&static_a));
    assert!(next_casters.contains(&static_b));
    assert!(!next_casters.contains(&mover_a));
    assert!(!next_casters.contains(&mover_b));

    // Complete cascade 1's bake -> promotes to `current`, starts cascade 2, and populates `LIVE`
    // with dynamic movers only!
    let c1_id = c1_next.expect("c1 id");
    app.world().resource::<FinishedBakes>().0.lock().unwrap().push(c1_id);
    advance_real_time(&mut app, 0.016);
    app.update();

    let (c1_cur, c1_next) = app.world().resource::<ShadowPlan>().slot_ids(1).expect("slot 1");
    let (c2_cur, c2_next) = app.world().resource::<ShadowPlan>().slot_ids(2).expect("slot 2");
    assert_eq!(c1_cur, Some(c1_id));
    assert!(c1_next.is_none());
    assert!(c2_cur.is_none() && c2_next.is_some(), "cascade 2 starts next");

    let live_casters = app
        .world()
        .resource::<ShadowPlan>()
        .slot_live_casters(1)
        .expect("live casters");
    assert!(live_casters.contains(&mover_a));
    assert!(live_casters.contains(&mover_b));
    assert!(!live_casters.contains(&static_a));
    assert!(!live_casters.contains(&static_b));

    // Cascade 0 matrix stayed bit-identical to stock; cascade 1 now uses the baked box fit.
    let baked_mats = matrices(&app, light, camera);
    assert_eq!(baked_mats[0], stock_mats[0], "cascade 0 untouched");
    assert_ne!(baked_mats[1], stock_mats[1], "cascade 1 uses baked cell fit");

    // Toggle off live -> `forget_shadows` clears all slots and restores stock Bevy cascades.
    set_baked_tunable(&mut app, false);
    advance_real_time(&mut app, 0.016);
    app.update();
    assert!(!app.world().resource::<BakedSunShadows>().enabled);
    assert_eq!(app.world().resource::<ShadowPlan>().slot_count(), 0);
    assert_eq!(matrices(&app, light, camera), stock_mats, "stock Bevy cascades restored");
}

/// `StaticCastersChanged` AABB invalidation: disjoint AABB leaves baked cells valid, overlapping
/// AABB marks `outdated` and starts a rebake once `OUTDATED_SECONDS` has elapsed.
#[test]
fn static_casters_changed_invalidates_only_overlapping_cells() {
    let (mut app, _camera, _light) = headless_app();
    set_baked_tunable(&mut app, true);

    // Bake both cascades 1 and 2 to completion.
    advance_real_time(&mut app, 1.0);
    app.update();
    let c1_id = app.world().resource::<ShadowPlan>().slot_ids(1).unwrap().1.unwrap();
    app.world().resource::<FinishedBakes>().0.lock().unwrap().push(c1_id);
    advance_real_time(&mut app, 0.016);
    app.update();
    let c2_id = app.world().resource::<ShadowPlan>().slot_ids(2).unwrap().1.unwrap();
    app.world().resource::<FinishedBakes>().0.lock().unwrap().push(c2_id);
    advance_real_time(&mut app, 0.016);
    app.update();
    assert_eq!(app.world().resource::<BakedSunStats>().bakes_finished, 2);

    // Emit a faraway disjoint AABB -> zero invalidations.
    app.world_mut().write_message(StaticCastersChanged {
        min: Vec3::new(5000.0, 0.0, 5000.0),
        max: Vec3::new(5010.0, 10.0, 5010.0),
    });
    advance_real_time(&mut app, 0.016);
    app.update();
    assert!(!app.world().resource::<ShadowPlan>().slot_outdated(1));
    assert_eq!(app.world().resource::<BakedSunStats>().invalidations, 0);

    // Emit an AABB right at the origin (inside both cascades) -> marks outdated.
    app.world_mut().write_message(StaticCastersChanged {
        min: Vec3::new(-1.0, 0.0, -1.0),
        max: Vec3::new(1.0, 5.0, 1.0),
    });
    advance_real_time(&mut app, 0.016);
    app.update();
    assert!(app.world().resource::<ShadowPlan>().slot_outdated(1));
    assert!(app.world().resource::<BakedSunStats>().invalidations >= 1);

    // Advance past `OUTDATED_SECONDS` -> triggers a fresh rebake (at most 1 cascade at a time).
    advance_real_time(&mut app, OUTDATED_SECONDS + 0.1);
    app.update();
    let (_, next_1) = app.world().resource::<ShadowPlan>().slot_ids(1).unwrap();
    let (_, next_2) = app.world().resource::<ShadowPlan>().slot_ids(2).unwrap();
    assert!(next_1.is_some() ^ next_2.is_some(), "exactly one cascade starts rebaking");
}

/// When `shadow.sun.baked` is on, `hold_far_cascades` yields cascades `>= 1` (`HeldSunCascades`
/// stays empty) while keeping `shadow.sun.anchor` active on cascade 0.
#[test]
fn cascade_hold_yields_far_cascades_when_baked_is_enabled() {
    let mut app = App::new();
    app.insert_resource(DirectionalLightShadowMap { size: 2048 })
        .insert_resource(SunCascadeHold(CascadeHoldConfig {
            enabled: true,
            anchor: true,
            ..CascadeHoldConfig::default()
        }))
        .insert_resource(BakedSunShadows { enabled: true })
        .init_resource::<HeldSunCascades>()
        .init_resource::<CascadeHoldStats>()
        .add_systems(Update, (build_directional_light_cascades, hold_far_cascades).chain());
    let camera = app
        .world_mut()
        .spawn((
            Camera::default(),
            Projection::default(),
            GlobalTransform::from(Transform::from_xyz(100.0, 20.0, -300.0)),
        ))
        .id();
    let splits = CascadeSplits {
        num_cascades: 3,
        minimum_distance: 0.1,
        split_near: 1.0,
        maximum_distance: 205.0,
        lambda: 0.7,
        overlap_proportion: 0.2,
    };
    let light = app
        .world_mut()
        .spawn((
            DirectionalLight {
                shadow_maps_enabled: true,
                ..Default::default()
            },
            splits.build(),
            Cascades::default(),
            GlobalTransform::from(Transform::from_rotation(
                Quat::from_rotation_y(0.6) * Quat::from_rotation_x(-0.8),
            )),
        ))
        .id();

    app.update();
    // Slight sun turn: cascade 0 should be anchored (differs from stock), cascades 1..2 not held.
    let mut light_tf = app.world_mut().get_mut::<GlobalTransform>(light).expect("light");
    *light_tf = GlobalTransform::from(Transform::from_rotation(
        Quat::from_rotation_x(0.01) * light_tf.rotation(),
    ));
    app.update();

    assert!(
        app.world().resource::<HeldSunCascades>().0.is_empty(),
        "cascade_hold must not hold cascades >= 1 while baked sun shadows are on"
    );
    let stats = *app.world().resource::<CascadeHoldStats>();
    assert_eq!(stats.held, 0);
    assert_eq!(stats.redrawn.iter().sum::<u64>(), 0, "no far-cascade hold redraws");

    // Verify cascade 0 was anchored (differs from stock Bevy cascade 0 after the same sun turn).
    let mut stock = App::new();
    stock
        .insert_resource(DirectionalLightShadowMap { size: 2048 })
        .add_systems(Update, build_directional_light_cascades);
    let stock_cam = stock
        .world_mut()
        .spawn((
            Camera::default(),
            Projection::default(),
            GlobalTransform::from(Transform::from_xyz(100.0, 20.0, -300.0)),
        ))
        .id();
    let turned_tf = *app.world().get::<GlobalTransform>(light).expect("light");
    let stock_light = stock
        .world_mut()
        .spawn((
            DirectionalLight {
                shadow_maps_enabled: true,
                ..Default::default()
            },
            splits.build(),
            Cascades::default(),
            turned_tf,
        ))
        .id();
    stock.update();

    let got = matrices(&app, light, camera);
    let stock_got = matrices(&stock, stock_light, stock_cam);
    assert_ne!(got[0], stock_got[0], "cascade 0 still gets shadow.sun.anchor");
    assert_eq!(got[1..], stock_got[1..], "cascades 1..N untouched by cascade_hold");
}

/// Every eligible `Mesh3d` lands in exactly one of `BAKE` (static) or `LIVE` (dynamic):
/// - plain unmarked `Mesh3d` without `NoCpuCulling` -> `BAKE` (never dropped),
/// - child `Mesh3d` under a parent marked `LampShadowMobility::Movable` -> `LIVE`,
/// - child `Mesh3d` under a parent marked `LampShadowMobility::Static` -> `BAKE`,
/// - child `Mesh3d` explicitly marked `Static` under a `Movable` parent -> `BAKE` (nearest wins).
#[test]
fn unmarked_and_inherited_mobility_casters_partition_without_drops() {
    let (mut app, _camera, _light) = headless_app();

    let unmarked_plain = app
        .world_mut()
        .spawn((
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(0.0, 2.0, -35.0)),
        ))
        .id();
    let unmarked_auto = app
        .world_mut()
        .spawn((
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(2.0, 2.0, -35.0)),
            LampShadowMobility::Auto,
        ))
        .id();

    let movable_parent = app
        .world_mut()
        .spawn((
            GlobalTransform::from(Transform::from_xyz(0.0, 2.0, -32.0)),
            LampShadowMobility::Movable,
        ))
        .id();
    let movable_child = app
        .world_mut()
        .spawn((
            ChildOf(movable_parent),
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(0.0, 2.0, -32.0)),
        ))
        .id();
    let static_override_child = app
        .world_mut()
        .spawn((
            ChildOf(movable_parent),
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(1.0, 2.0, -32.0)),
            LampShadowMobility::Static,
        ))
        .id();

    let static_parent = app
        .world_mut()
        .spawn((
            GlobalTransform::from(Transform::from_xyz(-2.0, 2.0, -35.0)),
            LampShadowMobility::Static,
        ))
        .id();
    let static_child = app
        .world_mut()
        .spawn((
            ChildOf(static_parent),
            Mesh3d(Handle::default()),
            Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0)),
            InheritedVisibility::VISIBLE,
            GlobalTransform::from(Transform::from_xyz(-2.0, 2.0, -35.0)),
        ))
        .id();

    set_baked_tunable(&mut app, true);
    advance_real_time(&mut app, 0.016);
    app.update();

    let bake_casters: Vec<Entity> = app
        .world()
        .resource::<ShadowPlan>()
        .slot_next_casters(1)
        .expect("cascade 1 next casters")
        .clone();

    // Promote cascade 1 to `current` so `LIVE` dynamic casters are populated on it.
    let c1_id = app.world().resource::<ShadowPlan>().slot_ids(1).unwrap().1.unwrap();
    app.world().resource::<FinishedBakes>().0.lock().unwrap().push(c1_id);
    advance_real_time(&mut app, 0.016);
    app.update();

    let live_casters: Vec<Entity> = app
        .world()
        .resource::<ShadowPlan>()
        .slot_live_casters(1)
        .expect("cascade 1 live casters")
        .to_vec();

    let expected_static = [unmarked_plain, unmarked_auto, static_child, static_override_child];
    let expected_dynamic = [movable_child];

    for e in expected_static {
        assert!(bake_casters.contains(&e), "static caster {e:?} must be in BAKE");
        assert!(!live_casters.contains(&e), "static caster {e:?} must not be in LIVE");
    }
    for e in expected_dynamic {
        assert!(live_casters.contains(&e), "dynamic caster {e:?} must be in LIVE");
        assert!(!bake_casters.contains(&e), "dynamic caster {e:?} must not be in BAKE");
    }
}
