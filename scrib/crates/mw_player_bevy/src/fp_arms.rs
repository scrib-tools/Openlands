//! The player's first-person arms (openlands `docs/specs/first-person-eye.md` FR2): a
//! [`ViewArms`] beside the avatar of the body the camera follows, while `camera.fp.arms` is on.
//! They are shown in first person to that camera alone, and the avatar's own head, arms and held
//! items to every other camera ([`camera_layers`], `RoleLayers::first_person_arms`). Until they
//! are dressed, and with the switch off, first person shows the body's own arms.
//!
//! What they play ([`drive`]): their own clips from the eye in the moves `first-person.ron` names,
//! the body's pose in every other ([`ArmsClips`]). While the body plays a clip in a slot (a draw, an attack, a block) they play
//! the one the file pairs with it and the weapon held ([`move_clip`]), at the same moment of the move: its clock stays the
//! simulation's.
//!
//! **The own body** (openlands `docs/specs/first-person-steady-eye.md` "Slice 3", `camera.fp.own_body`): torso and legs beside them, set
//! behind an eye of its own ([`OwnBody`], [`own_body`]). Empty hands then move as the body's (`own_body_while`), and a hand that
//! is on something in the world stays on it.

use bevy_app::prelude::*;
use bevy_camera::Camera;
use bevy_camera::visibility::{RenderLayers, Visibility};
use bevy_ecs::prelude::*;
use bevy_math::Vec3;
use bevy_transform::prelude::Transform;
use mw_combat::ol_tunables::Def;
use mw_game_core::player::{PlayerAvatar, PlayerBody};
use bevy_time::Time;
use mw_graphs::first_person::{ArmsMotion, ArmsMoves, BodyWhile, OwnStride, StrideGait, stance_value};
use mw_graphs::names::{params as gp, slots};
use ol_people_bevy::held_host::HeldHost;
use ol_action_bevy::{ActionBody, ActionCharacter, ActionRules};
use ol_anim_bevy::{AnimAsset, Animator};
use ol_anim_graph::{MontageClip, MontageStatus, SlotId};
use ol_camera::ViewChoice;
use ol_camera::eye::{ARMS, ARMS_AHEAD_M, ARMS_BLEND_S, ARMS_CATCH_UP, ARMS_CLOSE_FROM_DEG, ARMS_CLOSE_FULL_DEG, ARMS_RUN_SWING, ARMS_SPRINT_RAISE, ARMS_SPRINT_SWING, ARMS_UP_M, OWN_BODY, OWN_BODY_BEHIND_M, OWN_BODY_LEAST_M, OWN_EYE};
use ol_camera_bevy::{CameraSystems, PlayerCamera};
use ol_character::Hand;
use ol_character_bevy::{ArmChain, ArmsBody, ArmsClips, ArmsPlay, ArmsReady, CharacterLayerSystems, CharacterSystems, HandPin, HeldProps, OnStage, OwnBody, StrideLift, StridePose, ViewArms, ViewReach, ViewArmsSystems, camera_layers};
use ol_console_bevy::ol_tunables_bevy::Tunables;
use ol_controller::Gait;
use ol_interaction_bevy::ActiveUse;
use ol_records::RecordDb;
use ol_view_bevy::{OTHER_VIEWS_LAYER, OWN_VIEW_LAYER};

use crate::Activation;
use crate::avatar::PlayerFeed;
use crate::fp_eye::BodyJoints;
use crate::fp_feel::solved_arm;
use crate::grip::{HAND_IK_L, HAND_IK_R, HAND_L, HAND_R};

pub(crate) fn add(app: &mut App) {
    app.add_systems(Update, keep.before(CharacterSystems));
    app.add_systems(PostUpdate, show.after(CameraSystems::Rig).before(CharacterLayerSystems));
    app.configure_sets(PostUpdate, ViewArmsSystems.after(CameraSystems::Rig));
    app.add_systems(PostUpdate, drive.after(CameraSystems::Rig).before(ViewArmsSystems));
}

/// What every camera but the eyes' own draws.
pub(crate) fn others() -> RenderLayers {
    RenderLayers::layer(OTHER_VIEWS_LAYER)
}

/// How far the arms are drawn as the world is, 0 to 1, at a look `pitch` (radians, down is
/// negative): their own projection would open the shoulder in view. An eye of its own without the own body has none for them to meet.
pub(crate) fn closed(tunables: Option<&Tunables>, pitch: f32) -> f32 {
    if switch(tunables, &OWN_EYE) && !own_body_on(tunables) {
        return 0.0;
    }
    let read = |d: &Def<f32>| tunables.and_then(|t| t.id_of(d).ok().map(|id| t.read(id))).unwrap_or(d.default_value());
    let (from, full) = (read(&ARMS_CLOSE_FROM_DEG), read(&ARMS_CLOSE_FULL_DEG));
    let t = ((-pitch.to_degrees() - from) / (full - from).max(1e-3)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn switch(tunables: Option<&Tunables>, def: &'static Def<bool>) -> bool {
    tunables.and_then(|t| t.id_of(def).ok().map(|id| t.read(id))).unwrap_or(def.default_value())
}

/// Torso and legs with the arms: only an eye of its own stands apart from the body it is in.
pub(crate) fn own_body_on(tunables: Option<&Tunables>) -> bool {
    switch(tunables, &OWN_EYE) && switch(tunables, &OWN_BODY)
}

/// The hands that are on something in the world, by the body's own hand targets; both of a body that carries or uses a thing, which is
/// drawn where the body has it.
fn pins(body: &Animator, busy: bool) -> Vec<HandPin> {
    [(HAND_L, HAND_IK_L), (HAND_R, HAND_IK_R)]
        .into_iter()
        .filter_map(|(slot, weight)| {
            let &[a, b, c] = solved_arm(body, slot)? else { return None };
            let weight = if busy { 1.0 } else { param(body, weight) };
            (weight > 0.0).then_some(HandPin { arm: [a, b, c].map(usize::from), weight })
        })
        .collect()
}

/// Where the eyes see their own torso and legs. `on_head`: how far a move has the eye on the drawn head.
pub(crate) fn own_body(joints: &BodyJoints, body: &Animator, on_head: f32, busy: bool, read: impl Fn(&Def<f32>) -> f32) -> OwnBody {
    OwnBody { on: true, hidden: false, neck: joints.0.neck.clone(), behind: read(&OWN_BODY_BEHIND_M), least: read(&OWN_BODY_LEAST_M), share: 1.0 - on_head, pins: pins(body, busy), stride: None }
}

/// The body's swing brought before its eyes this frame: `now` comes in over `blend_s`, and what was there `before` goes the same way.
pub(crate) fn own_stride(now: Option<&OwnStride>, before: Option<&StrideLift>, body: &Animator, blend_s: f32, dt: f32) -> Option<StrideLift> {
    let step = if blend_s > 0.0 { dt / blend_s } else { 1.0 };
    let was = before.map_or(0.0, |b| b.weight);
    let Some(now) = now else { return before.filter(|_| was > step).map(|b| StrideLift { weight: was - step, ..b.clone() }) };
    let arms = [(HAND_L, -1.0), (HAND_R, 1.0)].into_iter().filter_map(|(slot, side)| {
        let &[a, b, c] = solved_arm(body, slot)? else { return None };
        Some(([a, b, c].map(usize::from), side))
    });
    Some(StrideLift { arms: arms.collect(), behind: now.behind, by: now.front.into(), from: now.over.0, full: now.over.1, weight: (was + step).min(1.0) })
}

/// The file's entry for the body's own swing, while the arms take the body's pose and it moves.
pub(crate) fn stride_of<'a>(motion: &'a ArmsMotion, body: &Animator, character: &ActionCharacter) -> Option<&'a OwnStride> {
    motion.own_stride(gait(character), param(body, gp::STANCE)).filter(|_| param(body, gp::MOVING) > 0.0 && in_slot(body).is_none())
}

/// One pair of arms for the avatar the camera follows, none with the switch off. They stay
/// dressed in third person, so a view switch shows them at once.
fn keep(
    mut commands: Commands,
    tunables: Option<Res<Tunables>>,
    cameras: Query<&PlayerCamera>,
    avatars: Query<(Entity, &ChildOf), With<PlayerAvatar>>,
    arms: Query<(Entity, &ViewArms)>,
) {
    let on = tunables.as_ref().and_then(|t| t.id_of(&ARMS).ok().map(|id| t.read(id))).unwrap_or(ARMS.default_value());
    let wanted = avatars.iter().find(|(_, on_body)| on && cameras.iter().any(|c| c.follow == on_body.parent()));
    for (entity, _) in arms.iter().filter(|(_, a)| wanted.is_none_or(|(w, _)| a.of != w)) {
        commands.entity(entity).try_despawn();
    }
    if let Some((of, body)) = wanted.filter(|(w, _)| !arms.iter().any(|(_, a)| a.of == *w)) {
        let arms = ViewArms { of, layers: RenderLayers::layer(OWN_VIEW_LAYER) };
        commands.spawn((Name::new("first-person arms"), arms, Visibility::Hidden, ChildOf(body.parent())));
    }
}

/// The followed body, as far as it decides what the arms play.
type Deciding<'a> = (&'a Transform, &'a PlayerFeed, &'a ActionBody, &'a ActionCharacter, Option<&'a HeldHost>, Has<ActiveUse>);

/// What the arms play this frame, from the file, the body's move and the camera's final eye.
#[allow(clippy::too_many_arguments, clippy::type_complexity)] // a system's parameters
fn drive(
    time: Res<Time>,
    file: Option<Res<BodyJoints>>,
    rules: Option<Res<ActionRules>>,
    tunables: Option<Res<Tunables>>,
    cameras: Query<&PlayerCamera>,
    bodies: Query<Deciding<'_>, With<PlayerBody>>,
    staged: Query<(), With<OnStage>>,
    animators: Query<&Animator>,
    (held, records, mut began_with): (Query<&HeldProps>, Option<Res<Activation>>, Local<HeldAtStart>),
    mut arms: Query<(&ViewArms, &ChildOf, Option<&ArmsBody>, &mut ArmsClips, &mut OwnBody)>,
) {
    let Some(file) = file else { return };
    let motion = &file.0.motion;
    let read = reader(tunables.as_deref());
    let whole = own_body_on(tunables.as_deref());
    for (view, on_body, dressed, mut clips, mut torso) in &mut arms {
        let camera = cameras.iter().find(|c| c.follow == on_body.parent());
        let pose = camera.and_then(PlayerCamera::pose).filter(|p| p.view == ViewChoice::FirstPerson && !staged.contains(view.of));
        let Ok((root, feed, body, character, host, using)) = bodies.get(on_body.parent()) else { continue };
        let carrying = host.is_some_and(HeldHost::busy);
        let animator = feed.animator.and_then(|e| animators.get(e).ok());
        let on_head = camera.map_or(1.0, PlayerCamera::eye_on_head);
        // Against a wall the eye stays out of a body it rides; its own stands apart from it.
        let hidden = on_head >= 0.5 && pose.is_some_and(|p| p.in_body);
        let next = animator.filter(|_| whole).map_or_else(OwnBody::default, |a| {
            let now = stride_of(motion, a, character).filter(|_| !carrying && !using);
            let stride = own_stride(now, torso.stride.as_ref(), a, read(&ARMS_BLEND_S), time.delta_secs());
            OwnBody { hidden, stride, ..own_body(&file, a, on_head, carrying || using, &read) }
        });
        torso.set_if_neq(next);
        let mut next = clips.clone();
        next.arms_only = whole;
        next.eye = pose.map(|p| {
            let turn = root.rotation.inverse();
            (turn * (body.frame_origin.delta_f32(p.eye) - root.translation), turn * p.rotation)
        });
        next.close = pose.map_or(0.0, |p| closed(tunables.as_deref(), p.look.pitch));
        let rule = rules.as_ref().and_then(|r| r.rules.get(character.state.mov)).map(ol_action::CompiledRule::id);
        next.play = animator.zip(dressed).and_then(|(a, d)| {
            let hands = InHands::of(held.get(view.of).ok(), records.as_ref().and_then(|r| r.db.as_deref()));
            move_clip(&motion.moves, a, &d.animation, began_with.of(a, hands))
        });
        next.own_params.clone_from(&motion.moves.own_params);
        next.reach = reach(motion);
        next.on = animator.is_some_and(|a| plays_clips(motion, rule, next.play.is_some(), a, whole, &Now { gait: gait(character), carrying, using }));
        next.blend_s = read(&ARMS_BLEND_S);
        next.catch_up = read(&ARMS_CATCH_UP);
        next.place = Vec3::new(0.0, read(&ARMS_UP_M), read(&ARMS_AHEAD_M));
        next.camera = eye_joints(motion);
        next.step.clone_from(&motion.step);
        next.chains = motion.arms.iter().map(|(root, foot)| ArmChain { root: root.clone(), ahead_on: foot.clone() }).collect();
        (next.params, next.stride) = animator.filter(|_| next.play.is_none()).map_or_else(Default::default, |a| strides(motion, a, gait(character), &read));
        clips.set_if_neq(next);
    }
}

/// Whether the arms play their own clips in the move `rule`: one for the body's one-off clip (`over`) or the gait's, unless
/// the file has a reason for the body's pose.
fn plays_clips(motion: &ArmsMotion, rule: Option<&str>, over: bool, body: &Animator, whole: bool, now: &Now) -> bool {
    let reason = |w: &BodyWhile| !(over && matches!(w, BodyWhile::Slot(_) | BodyWhile::Stance { .. })) && holds(w, body, now);
    let besides = whole.then_some(&motion.own_body_while).into_iter().flatten();
    (over || rule.is_some_and(|rule| motion.has_clips(rule))) && !motion.body_while.iter().chain(besides).any(reason)
}

/// What the body does that its graph does not say.
struct Now {
    gait: StrideGait,
    carrying: bool,
    using: bool,
}

/// What the hands hold, as the arms' clips ask for it.
#[derive(Clone, Debug, Default, PartialEq)]
struct InHands {
    /// The type of the main hand's weapon, by its name in the records.
    weapon: Option<String>,
    /// Something but a light in the other hand.
    off_hand: bool,
}

impl InHands {
    fn of(held: Option<&HeldProps>, db: Option<&RecordDb>) -> Self {
        let items = || held.into_iter().flat_map(|h| h.props.iter().map(|p| &p.item)).filter(|i| i.drawn.is_some());
        let weapon = items().filter(|i| i.hand == Hand::Main).find_map(|i| db?.get::<tes3::esp::Weapon>(&i.item)).map(|w| format!("{:?}", w.data.weapon_type));
        Self { weapon, off_hand: items().any(|i| i.hand == Hand::Off && i.light.is_none()) }
    }
}

/// What the hands held when the body's slots were last free: a weapon changed during a move changes the arms' clips once the
/// slots are free again, so a swing ends as it began.
#[derive(Debug, Default)]
struct HeldAtStart(Option<InHands>);

impl HeldAtStart {
    fn of(&mut self, body: &Animator, now: InHands) -> &InHands {
        let kept = self.0.take().filter(|_| in_slot(body).is_some());
        self.0.insert(kept.unwrap_or(now))
    }
}

/// What plays in the body's slots, the outermost.
fn in_slot(body: &Animator) -> Option<(SlotId, MontageStatus)> {
    [slots::FULL, slots::UPPER].into_iter().find_map(|name| body.asset.graph.slot(name).and_then(|s| Some((s, body.instance.montage(s)?))))
}

/// The arms' clip for the one the body plays in a slot, where the file pairs one that the arms have: at the
/// moment of it that goes with the body's.
fn move_clip(moves: &ArmsMoves, body: &Animator, arms: &AnimAsset, hands: &InHands) -> Option<ArmsPlay> {
    let graph = &body.asset.graph;
    let (slot, now) = in_slot(body)?;
    let Some(MontageClip::Bound(playing)) = body.instance.montage_clip(slot) else { return None };
    let clip = body.asset.clips.get(usize::from(*playing))?;
    let names = graph.slot_clips.iter().filter(|(_, c)| c == playing).map(|(name, _)| name.as_str());
    let pairs = names.flat_map(|name| moves.clips_for(name, hands.weapon.as_deref(), hands.off_hand));
    pairs.into_iter().find_map(|(entry, name)| {
        let own = arms.clips.get(usize::from(arms.graph.slot_clip(&name)?))?;
        let at = moves.stretch(entry, clip, own)?.at(now.time);
        // Over the gait and under a torch's arm.
        Some(ArmsPlay { slot: slots::UPPER.to_owned(), clip: name, id: now.id.0, at, blend_in: moves.blend_in, blend_out: moves.blend_out, in_view: entry.in_view_at(now.time / clip.duration.max(1e-3)) })
    })
}

/// Where the file has a clip's hands brought to.
fn reach(motion: &ArmsMotion) -> ViewReach {
    let r = &motion.moves.reach;
    ViewReach { hands: r.hands.clone(), low: r.low.into(), high: r.high.into(), soft: r.soft }
}

/// The joints the clips may have the eye at.
fn eye_joints(motion: &ArmsMotion) -> Vec<(String, Vec3)> {
    motion.camera.iter().map(|(joint, at)| (joint.clone(), Vec3::from(*at))).collect()
}

/// A tunable's present value.
fn reader(tunables: Option<&Tunables>) -> impl Fn(&Def<f32>) -> f32 {
    move |d| tunables.and_then(|t| t.id_of(d).ok().map(|id| t.read(id))).unwrap_or(d.default_value())
}

fn holds(reason: &BodyWhile, body: &Animator, now: &Now) -> bool {
    match reason {
        BodyWhile::Param(name) => param(body, name) > 0.0,
        BodyWhile::Slot(name) => body.asset.graph.slot(name).is_some_and(|slot| body.instance.montage(slot).is_some()),
        BodyWhile::Carrying => now.carrying,
        BodyWhile::Using => now.using,
        BodyWhile::Stance { stances, gaits } => {
            let stance = param(body, gp::STANCE);
            stances.iter().any(|s| stance_value(s).is_some_and(|v| (v - stance).abs() < 0.5)) && (gaits.is_empty() || param(body, gp::MOVING) > 0.0 && gaits.contains(&now.gait))
        }
    }
}

fn param(a: &Animator, name: &str) -> f32 {
    a.param(name).map_or(0.0, |id| a.instance.params.get(id)[0])
}

fn gait(character: &ActionCharacter) -> StrideGait {
    match character.output.intent.gait {
        Gait::Walk => StrideGait::Walk,
        Gait::Run => StrideGait::Run,
        Gait::Sprint => StrideGait::Sprint,
        Gait::Sneak => StrideGait::Sneak,
    }
}

/// The file's pose over the clips at this gait, by its strength, and the stance whose clips it wants. None standing.
fn strides(motion: &ArmsMotion, body: &Animator, gait: StrideGait, read: impl Fn(&Def<f32>) -> f32) -> (Vec<(String, f32)>, StridePose) {
    let over = motion.stride(gait, param(body, gp::STANCE)).filter(|_| param(body, gp::MOVING) > 0.0);
    let Some(over) = over else { return Default::default() };
    let (raise, swing) = match gait {
        StrideGait::Sprint => (read(&ARMS_SPRINT_RAISE), read(&ARMS_SPRINT_SWING)),
        _ => (1.0, read(&ARMS_RUN_SWING)),
    };
    let plays = over.plays.as_deref().and_then(stance_value).map(|v| (gp::STANCE.to_owned(), v));
    (plays.into_iter().collect(), StridePose { raise: over.raise.to_radians() * raise, swing: over.swing.to_radians() * swing, apart: over.apart.to_radians(), together: over.together })
}

/// Shows ready arms in first person, and gives every camera its layers in the same frame as the
/// avatar's roles change (`avatar::first_person`). Every frame: a camera that travels gets new ones.
#[allow(clippy::type_complexity)] // a system's parameters
fn show(
    mut commands: Commands,
    players: Query<(Entity, &PlayerCamera)>,
    avatars: Query<(Option<&RenderLayers>, Has<OnStage>), (With<PlayerAvatar>, Without<Camera>)>,
    mut arms: Query<(&ViewArms, &mut Visibility), With<ArmsReady>>,
    mut cameras: Query<(Entity, Option<&mut RenderLayers>), With<Camera>>,
) {
    let eyes = players.iter().find(|(_, c)| c.pose().is_some()).filter(|(_, c)| c.pose().is_some_and(|p| p.view == ViewChoice::FirstPerson));
    let mut seen = None;
    for (view, mut shown) in &mut arms {
        let Ok((world, on_stage)) = avatars.get(view.of) else { continue };
        let now = eyes.filter(|_| !on_stage);
        shown.set_if_neq(if now.is_some() { Visibility::Inherited } else { Visibility::Hidden });
        if let Some((camera, _)) = now {
            seen = Some((camera, world.cloned().unwrap_or_default()));
        }
    }
    for (camera, layers) in &mut cameras {
        let now = layers.as_deref().cloned().unwrap_or_default();
        let want = match &seen {
            Some((eyes, world)) => camera_layers(&now, world, Some(*eyes == camera)),
            None => camera_layers(&now, &now, None),
        };
        match layers {
            Some(mut layers) => {
                layers.set_if_neq(want);
            }
            None if want != now => {
                commands.entity(camera).try_insert(want);
            }
            None => {}
        }
    }
}

#[cfg(test)]
#[path = "tests_fp_arms.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_fp_clips.rs"]
mod tests_clips;
