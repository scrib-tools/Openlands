//! First-person arms ([`crate::ViewArms`]) on the synthetic biped.

use bevy::camera::visibility::RenderLayers;
use ol_anim_bevy::{AnimEvent, Animator, SkeletonBinding};

use super::*;
use crate::{ArmsBody, ArmsTrail, ViewArms};

fn player(worn: &[&str], carried: Vec<HeldItem>) -> Character {
    let state = CharacterState { worn: Some(worn.iter().map(|w| RecordId::new(w)).collect()), held: Some(carried), person: None };
    Character::Record { kind: "player".into(), id: RecordId::new("player"), state }
}

/// A dressed player and their arms beside them, both built.
fn stage(worn: &[&str], carried: Vec<HeldItem>) -> (App, Entity, Entity) {
    let mut app = app();
    let root = app.world_mut().spawn((Transform::from_xyz(3.0, 0.0, 1.0), Visibility::default())).id();
    let count = carried.len();
    let of = app.world_mut().spawn((player(worn, carried), ChildOf(root))).id();
    let arms = app.world_mut().spawn((ViewArms { of, layers: RenderLayers::layer(62) }, ChildOf(root))).id();
    run_until(&mut app, |w| w.get::<CharacterBody>(of).is_some() && w.get::<ArmsBody>(arms).is_some_and(|b| b.props.len() == count));
    app.update();
    (app, of, arms)
}

fn at(app: &App, e: Entity) -> Vec3 {
    app.world().get::<GlobalTransform>(e).unwrap().translation()
}

fn materials(app: &App, arms: Entity) -> Vec<String> {
    let mut v: Vec<_> = app.world().get::<ArmsBody>(arms).unwrap().outfit.meshes.iter().map(|m| m.material_name.clone()).collect();
    v.sort();
    v
}

/// The arms take every drawn joint of the body, also through a bone moved by hand, and a trail
/// turns the arm it names without moving its shoulder or anything else.
#[test]
fn the_arms_take_the_bodys_drawn_joints_and_trail_about_the_shoulder() {
    let (mut app, of, arms) = stage(&["shirt"], vec![]);
    let (thigh, shin) = (biped().find("thigh_l").unwrap(), biped().find("shin_l").unwrap_or_else(|| biped().find("foot_l").unwrap()));
    let body = app.world().get::<CharacterBody>(of).unwrap().body;
    app.world_mut().get_mut::<Transform>(of).unwrap().translation.y = 0.5;
    app.world_mut().get_mut::<Transform>(body).unwrap().scale = Vec3::new(1.1, 1.2, 1.1);
    app.update();
    let joints = |app: &App| {
        let theirs = app.world().get::<SkeletonBinding>(body).unwrap().joints.clone();
        let mine = app.world().get::<ArmsBody>(arms).unwrap().binding.joints.clone();
        theirs.into_iter().zip(mine).map(|(a, b)| (at(app, a), at(app, b))).collect::<Vec<_>>()
    };
    for (j, (a, b)) in joints(&app).into_iter().enumerate() {
        assert!(a.distance(b) < 1e-4, "joint {j}: {a} {b}");
    }
    app.world_mut().get_mut::<ArmsTrail>(arms).unwrap().set_if_neq(ArmsTrail { turn: Quat::from_rotation_x(0.3), offset: Vec3::ZERO, roots: vec![thigh] });
    app.update();
    let now = joints(&app);
    assert!(now[thigh].0.distance(now[thigh].1) < 1e-4, "its root stays on the body");
    assert!(now[shin].0.distance(now[shin].1) > 0.05, "what hangs on it turns");
    let other = biped().find("thigh_r").unwrap();
    assert!(now[other].0.distance(now[other].1) < 1e-4);
}

/// Gear changes dress the arms again on the rig they have; the old ones stay until then.
#[test]
fn a_gear_change_rebuilds_the_arms_without_a_gap() {
    let (mut app, of, arms) = stage(&["shirt"], vec![]);
    assert_eq!(materials(&app, arms), ["skin"], "the arm alone: no chest, legs or head");
    let rig = app.world().get::<ArmsBody>(arms).unwrap().binding.joints.clone();
    *app.world_mut().get_mut::<Character>(of).unwrap() = player(&["shirt", "gloves"], vec![]);
    let shown = std::cell::Cell::new(true);
    run_until(&mut app, |w| {
        let b = w.get::<ArmsBody>(arms).unwrap();
        shown.set(shown.get() && !b.meshes.is_empty() && b.meshes.iter().all(|&m| w.get_entity(m).is_ok()));
        b.outfit.meshes[0].material_name == "cloth"
    });
    assert!(shown.get(), "never without arms");
    assert_eq!(materials(&app, arms), ["cloth"]);
    assert_eq!(app.world().get::<ArmsBody>(arms).unwrap().binding.joints, rig);
    let found = app.world_mut().query::<(&Mesh3d, &RenderLayers)>().iter(app.world()).filter(|(_, l)| **l == RenderLayers::layer(62)).count();
    assert_eq!(found, 1, "the old arm is gone");
}

/// A held item is copied onto the arms' joint of the same name, without its light; it goes with
/// the item.
#[test]
fn held_items_are_in_the_arms_hands_without_a_second_light() {
    let (mut app, of, arms) = stage(&[], vec![held("torch", "hand_l", true)]);
    let prop = app.world().get::<HeldProps>(of).unwrap().props[0].entity;
    let copy = app.world().get::<ArmsBody>(arms).unwrap().props[0].clone();
    assert!(at(&app, prop).distance(at(&app, copy.entity)) < 1e-4);
    let hand = app.world().get::<ArmsBody>(arms).unwrap().binding.joints[biped().find("hand_l").unwrap()];
    assert_eq!(app.world().get::<ChildOf>(copy.entity).unwrap().parent(), hand);
    let meshes: Vec<_> = app.world().get::<Children>(copy.entity).unwrap().to_vec();
    assert!(!meshes.is_empty() && meshes.iter().all(|&m| app.world().get::<RenderLayers>(m) == Some(&RenderLayers::layer(62)) && app.world().get::<Mesh3d>(m).is_some()));
    assert_eq!(app.world_mut().query::<&crate::HeldLightSlot>().iter(app.world()).count(), 1, "one torch light");

    // The host's own material on the prop (a lit torch) reaches the copy.
    let lit = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial::default());
    let source = app.world().get::<Children>(prop).unwrap().iter().find(|&c| app.world().get::<Mesh3d>(c).is_some()).unwrap();
    app.world_mut().entity_mut(source).insert(MeshMaterial3d(lit.clone()));
    app.update();
    assert_eq!(app.world().get::<MeshMaterial3d<StandardMaterial>>(meshes[0]).map(|m| &m.0), Some(&lit));

    // What is hidden in the character's hand is in the arms' too, and back with it.
    for shown in [Visibility::Hidden, Visibility::Inherited] {
        app.world_mut().entity_mut(prop).insert(shown);
        app.update();
        assert_eq!(app.world().get::<Visibility>(copy.entity), Some(&shown));
    }

    *app.world_mut().get_mut::<Character>(of).unwrap() = player(&[], vec![held("sword", "hand_l", false)]);
    run_until(&mut app, |w| w.get::<HeldProps>(of).unwrap().props[0].entity != prop && w.get::<ArmsBody>(arms).unwrap().props.first().is_some_and(|p| p.source != prop));
    assert!(app.world().get_entity(copy.entity).is_err());
    assert_eq!(app.world().get::<ArmsBody>(arms).unwrap().props.len(), 1);
}

/// The arms carry nothing that other systems take for a character, and play no events of their own.
#[test]
fn the_arms_are_no_character() {
    let (mut app, of, arms) = stage(&["shirt"], vec![held("sword", "hand_l", false)]);
    let mut under = vec![arms];
    let mut i = 0;
    while let Some(&e) = under.get(i) {
        under.extend(app.world().get::<Children>(e).into_iter().flatten().copied());
        i += 1;
    }
    for &e in &under {
        let w = app.world();
        assert!(w.get::<Character>(e).is_none() && w.get::<CharacterBody>(e).is_none() && w.get::<HeldProps>(e).is_none());
        assert!(w.get::<Animator>(e).is_none() && w.get::<crate::PartRole>(e).is_none());
    }
    let body = app.world().get::<CharacterBody>(of).unwrap().body;
    for _ in 0..60 {
        app.update();
        let events: Vec<_> = app.world_mut().resource_mut::<Messages<AnimEvent>>().drain().collect();
        assert!(events.iter().all(|e| e.entity == body));
    }
}

/// The own body: torso and legs on the arms' rig, moved behind the eye with them while the character stays, in the materials it
/// has now, and gone with the switch.
#[test]
fn torso_and_legs_come_with_the_arms_behind_the_eye_and_go_with_the_switch() {
    let (mut app, of, arms) = stage(&["shirt"], vec![]);
    let split = |app: &mut App| {
        app.world_mut().entity_mut(of).insert(crate::RoleLayers::world());
        let mut spec = app.world_mut().get_mut::<Character>(of).unwrap();
        spec.set_changed();
    };
    split(&mut app);
    let torso_of = |app: &App| app.world().get::<ArmsBody>(arms).unwrap().torso.meshes.clone();
    let eye = (Vec3::Y * 1.7, Quat::from_rotation_y(std::f32::consts::PI));
    app.world_mut().get_mut::<crate::ArmsClips>(arms).unwrap().eye = Some(eye);
    app.world_mut().entity_mut(arms).insert(crate::OwnBody { on: true, neck: "head".into(), behind: 0.25, share: 1.0, ..Default::default() });
    run_until(&mut app, |w| !w.get::<ArmsBody>(arms).unwrap().torso.is_empty());
    app.update();
    let torso = torso_of(&app);
    let binding = app.world().get::<ArmsBody>(arms).unwrap().binding.joints.clone();
    for &(source, copy) in &torso {
        let w = app.world();
        assert_eq!(w.get::<crate::PartRole>(source).map(|r| r.0), Some(ol_character::ViewRole::Body));
        assert_eq!(w.get::<Mesh3d>(source), w.get::<Mesh3d>(copy));
        assert_eq!(w.get::<RenderLayers>(copy), Some(&RenderLayers::layer(62)));
        assert!(w.get::<crate::PartRole>(copy).is_none(), "no part of the character");
        assert!(w.get::<bevy::mesh::skinning::SkinnedMesh>(copy).unwrap().joints.iter().all(|j| binding.contains(j)));
    }
    let body = app.world().get::<CharacterBody>(of).unwrap().body;
    let theirs = app.world().get::<SkeletonBinding>(body).unwrap().joints.clone();
    let moved: Vec<Vec3> = theirs.iter().zip(&binding).map(|(&a, &b)| at(&app, b) - at(&app, a)).collect();
    let root = at(&app, of);
    let head = at(&app, binding[biped().find("head").unwrap()]) - root;
    assert!((head.z + 0.25).abs() < 1e-4, "behind the eye: {head}");
    assert!(moved.iter().all(|m| m.distance(moved[0]) < 1e-4 && m.y.abs() < 1e-5), "in one piece, level: {moved:?}");

    // A material the host swaps reaches the copy.
    let (source, copy) = torso[0];
    let wet = app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial::default());
    app.world_mut().entity_mut(source).insert(MeshMaterial3d(wet.clone()));
    app.update();
    assert_eq!(app.world().get::<MeshMaterial3d<StandardMaterial>>(copy).map(|m| &m.0), Some(&wet));

    app.world_mut().get_mut::<crate::OwnBody>(arms).unwrap().on = false;
    app.update();
    app.update();
    assert!(torso_of(&app).is_empty() && torso.iter().all(|m| app.world().get_entity(m.1).is_err()));
    let there = binding.iter().zip(&theirs).all(|(&a, &b)| at(&app, a).distance(at(&app, b)) < 1e-4);
    assert!(there, "the arms are back on the character");
}
