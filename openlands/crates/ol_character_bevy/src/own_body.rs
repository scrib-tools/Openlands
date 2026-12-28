//! The own body of a pair of eyes (`docs/specs/first-person-steady-eye.md` "Slice 3"): beside the arms of
//! [`ViewArms`](crate::ViewArms), torso and legs of the character on the same rig, so a sleeve always meets a shoulder.
//!
//! - **What is drawn:** the character's own meshes of [`ViewRole::Body`] once more (mesh, material and inverse bind poses are
//!   shared), on the layers of the arms, skinned to the arms' joints of the same names. A joint the arms lack (a tail, cloth)
//!   gets a copy of its own.
//! - **Where** ([`OwnBody::set_back`]): level and along the look, so that the neck is always as far behind the eye, whatever the
//!   clip leans. The eye never moves for it, and the character itself, its shadow and what others see stay where they are.
//! - **Pinned hands** ([`HandPin`]): a hand that is on something in the world (a wall, a ledge, a carried thing) stays on it.
//!   The arm bends; what it lacks in length is taken off the way back, up to the least room the neck keeps to the eye.

use bevy_camera::visibility::{NoAutoAabb, RenderLayers, Visibility};
use bevy_ecs::prelude::*;
use bevy_math::{Affine3A, Quat, Vec3};
use bevy_mesh::Mesh3d;
use bevy_mesh::morph::MeshMorphWeights;
use bevy_mesh::skinning::SkinnedMesh;
use bevy_pbr::StandardMaterial;
use bevy_transform::components::Transform;
use ol_anim::Skeleton;
use ol_anim_bevy::SkeletonBinding;
use ol_character::ViewRole;

use crate::roles::{Own, own};
use crate::view_arms::{ArmsBody, ViewArms, insert_material, match_joints, only_seen};
use crate::view_model::{ViewCopyMaterial, ViewModelMaterials};
use crate::{CharacterBody, PartRole};

/// How much of its length an arm is stretched to at most.
const STRETCH: f32 = 0.99; // tunables: const (a straight arm has no bend plane)

/// How straight a pinned arm gets before the neck comes nearer instead: a flat forearm would break the wrist of a hand on a wall.
const BENT: f32 = 0.88; // tunables: const (anatomy: the wrist bends under 80 degrees)

/// On [`ViewArms`]: whether the eyes see torso and legs too, and where. The host writes it.
#[derive(Component, Clone, Debug, Default, PartialEq)]
pub struct OwnBody {
    pub on: bool,
    /// Kept, but not drawn: a wall holds the eye inside it.
    pub hidden: bool,
    /// The character's joint that is kept behind the eye.
    pub neck: String,
    /// How far behind the eye it is, metres, and how close a pinned hand may bring it.
    pub behind: f32,
    pub least: f32,
    /// How much of the way there is gone, 0 to 1 (0: the eye is on the drawn head).
    pub share: f32,
    /// Hands that stay where the character has them.
    pub pins: Vec<HandPin>,
    /// The arms' swing brought before the eye.
    pub stride: Option<StrideLift>,
}

/// The character's own arm swing, seen by its eyes: at the front of its swing a hand comes up before them, behind it stays as it is.
/// The arm bends for it, the hand goes with the forearm. A pinned hand is left alone.
#[derive(Clone, Debug, PartialEq)]
pub struct StrideLift {
    /// Upper arm, forearm and hand, and the side it is on (-1 left, 1 right).
    pub arms: Vec<([usize; 3], f32)>,
    /// How far behind the eye the neck is meanwhile, metres.
    pub behind: f32,
    /// Where a hand at the front goes from its place: out to its side, up, ahead, metres.
    pub by: Vec3,
    /// How far ahead of its shoulder a hand is where that starts and where it is whole, metres.
    pub from: f32,
    pub full: f32,
    /// How far it is on, 0 to 1.
    pub weight: f32,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A hand that stays in its place in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandPin {
    /// Upper arm, forearm and hand in the character's skeleton.
    pub arm: [usize; 3],
    pub weight: f32,
}

impl OwnBody {
    /// Moves `drawn` (the character's joints in model space) behind the `eye` (position and look in the space the model stands in at
    /// `place`; it looks along -Z) and puts the pinned hands back. Returns the move, in model space.
    pub fn set_back(&self, drawn: &mut [Affine3A], skeleton: &Skeleton, (eye, look): (Vec3, Quat), place: &Transform) -> Vec3 {
        let Some(neck) = skeleton.find(&self.neck).and_then(|j| drawn.get(j)) else { return Vec3::ZERO };
        let to_world = place.compute_affine();
        let at = |m: &Affine3A| to_world.transform_point3(m.translation.into());
        let ahead = level(look);
        let lead = (at(neck) - eye).dot(ahead);
        let behind = self.stride.as_ref().map_or(self.behind, |s| self.behind + (s.behind - self.behind) * smooth(s.weight));
        let mut by = -behind - lead;
        for pin in self.pins.iter().filter(|p| p.weight > 0.0) {
            let Some([a, b, c]) = joints(drawn, pin.arm) else { continue };
            let [a, b, c] = [a, b, c].map(|p| to_world.transform_point3(p));
            by += (within((a, c), ahead, (a.distance(b) + b.distance(c)) * BENT, by) - by) * pin.weight.min(1.0);
        }
        let moved = ahead * by.min((-self.least - lead).max(-behind - lead)) * self.share;
        let moved = to_world.inverse().transform_vector3(moved);
        let held: Vec<Option<Vec3>> = self.pins.iter().map(|p| Some(drawn.get(p.arm[2])?.translation.into())).collect();
        for m in drawn.iter_mut() {
            m.translation += bevy_math::Vec3A::from(moved);
        }
        for (pin, held) in self.pins.iter().zip(held) {
            if let (Some(held), Some([_, b, c])) = (held.filter(|_| pin.weight > 0.0), joints(drawn, pin.arm)) {
                bend_to(drawn, skeleton, pin.arm, c.lerp(held, pin.weight.min(1.0)), b, (STRETCH, false));
            }
        }
        if let Some(stride) = &self.stride {
            self.lift(stride, drawn, skeleton, ahead, &to_world);
        }
        moved
    }
}

impl OwnBody {
    fn lift(&self, stride: &StrideLift, drawn: &mut [Affine3A], skeleton: &Skeleton, ahead: Vec3, to_world: &Affine3A) {
        for &(arm, side) in &stride.arms {
            let Some([a, b, c]) = joints(drawn, arm) else { continue };
            let pinned = self.pins.iter().filter(|p| p.arm == arm).map(|p| p.weight).fold(0.0, f32::max);
            let front = to_world.transform_vector3(c - a).dot(ahead);
            let share = smooth((front - stride.from) / (stride.full - stride.from).max(1e-3)) * smooth(stride.weight) * (1.0 - pinned.min(1.0));
            if share > 0.0 {
                let by = ahead.cross(Vec3::Y) * stride.by.x * side + Vec3::Y * stride.by.y + ahead * stride.by.z;
                bend_to(drawn, skeleton, arm, c + to_world.inverse().transform_vector3(by * share), b, (STRETCH, true));
            }
        }
    }
}

/// The level direction of a look, also straight up and down.
fn level(look: Quat) -> Vec3 {
    let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
    let ahead = look * Vec3::NEG_Z;
    // Steep, the view's own up points along it: ahead looking down, back looking up.
    flat(ahead - look * Vec3::Y * ahead.y).normalize_or(Vec3::Z)
}

/// The move nearest to `by` along `dir` that leaves the hand of an arm from `a` no further than `length` from its place `c`.
fn within((a, c): (Vec3, Vec3), dir: Vec3, length: f32, by: f32) -> f32 {
    let r = c - a;
    let along = r.dot(dir);
    let most = (along * along - r.length_squared() + length * length).max(0.0).sqrt();
    by.clamp(along - most, along + most)
}

fn joints(model: &[Affine3A], arm: [usize; 3]) -> Option<[Vec3; 3]> {
    let [a, b, c] = arm.map(|j| model.get(j).map(|m| Vec3::from(m.translation)));
    Some([a?, b?, c?])
}

/// Bends the arm (upper arm, forearm, hand) of a pose in model space so that its hand is at `target`, turned as it was, the
/// elbow toward `pole`. What hangs on it follows. `(stretch, along)`: how straight it gets, and whether the hand turns with the forearm.
pub(crate) fn bend_to(model: &mut [Affine3A], skeleton: &Skeleton, [shoulder, elbow, hand]: [usize; 3], target: Vec3, pole: Vec3, (stretch, along): (f32, bool)) {
    let Some([a, b, c]) = joints(model, [shoulder, elbow, hand]) else { return };
    let (root, mid) = ol_anim::ik::two_bone(a, b, c, target, pole, stretch);
    let about = |p: Vec3, q: Quat| Affine3A::from_translation(p) * Affine3A::from_quat(q) * Affine3A::from_translation(-p);
    let upper = about(a, root);
    let lower = about(upper.transform_point3(b), mid) * upper;
    let rest = Affine3A::from_translation(lower.transform_point3(c) - c);
    for (j, m) in model.iter_mut().enumerate() {
        match std::iter::successors(Some(j), |j| skeleton.parent(*j)).find(|j| [hand, elbow, shoulder].contains(j)) {
            Some(j) if j == hand && !along => *m = rest * *m,
            Some(j) if j == hand => *m = lower * *m,
            Some(j) if j == elbow => *m = lower * *m,
            Some(_) => *m = upper * *m,
            None => {}
        }
    }
}

/// Torso and legs on the arms' rig ([`ArmsBody::torso`]).
#[derive(Clone, Debug, Default)]
pub struct Torso {
    /// The character's body it was made with.
    of: Option<Entity>,
    /// (the character's mesh, its copy).
    pub(crate) meshes: Vec<(Entity, Entity)>,
    /// Joints the arms' rig has not.
    pub(crate) strays: Vec<Stray>,
}

/// The copy of a joint, a child of the arms.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stray {
    pub source: Entity,
    /// Its place in the character's skeleton; `None`: a child of the body itself (a cloth's lattice).
    pub joint: Option<usize>,
    pub copy: Entity,
}

impl Torso {
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }
}

/// What a copy is made from.
type Piece<'a> = (&'a PartRole, &'a Mesh3d, Own<'a>, &'a SkinnedMesh, Option<&'a MeshMorphWeights>);

/// Copies of the character's present torso and legs while [`OwnBody::on`], in their present materials; none else.
#[allow(clippy::type_complexity)] // a system's parameters
pub(crate) fn sync_own_body(
    mut commands: Commands,
    mut arms: Query<(Entity, &ViewArms, &OwnBody, &mut ArmsBody)>,
    characters: Query<&CharacterBody>,
    skeletons: Query<(&SkeletonBinding, &ol_anim_bevy::Animator)>,
    pieces: Query<Piece<'_>>,
    copies: Query<(Option<&ViewCopyMaterial>, Option<&bevy_pbr::MeshMaterial3d<StandardMaterial>>)>,
    view_model: Option<Res<ViewModelMaterials>>,
) {
    let view_model = view_model.is_some();
    for (entity, view, wanted, mut arms) in &mut arms {
        let arms = arms.bypass_change_detection();
        let character = characters.get(view.of).ok().filter(|_| wanted.on);
        let sources: Vec<Entity> = character.map_or_else(Vec::new, |c| c.meshes.iter().copied().filter(|&m| pieces.get(m).is_ok_and(|p| p.0.0 == ViewRole::Body)).collect());
        let of = character.map(|c| c.body);
        if arms.torso.of == of && arms.torso.meshes.iter().map(|m| m.0).eq(sources.iter().copied()) {
            for &(source, copy) in &arms.torso.meshes {
                let Ok((_, _, (drawn, undressed, _), ..)) = pieces.get(source) else { continue };
                let now = copies.get(copy).ok().and_then(|(v, m)| if view_model { v.map(|v| &v.0) } else { m.map(|m| &m.0) });
                if let Some(material) = own(drawn, undressed).filter(|m| now.is_some_and(|now| now != *m)) {
                    insert_material(&mut commands.entity(copy), material, view_model);
                }
            }
            continue;
        }
        let old = std::mem::take(&mut arms.torso);
        for gone in old.meshes.iter().map(|m| m.1).chain(old.strays.iter().map(|s| s.copy)) {
            commands.entity(gone).try_despawn();
        }
        let Some((binding, animator)) = of.and_then(|b| skeletons.get(b).ok()) else { continue };
        let mut torso = Torso { of, ..Torso::default() };
        // The arms' joint of each of the character's.
        let mut twins = vec![None; binding.joints.len()];
        for (mine, theirs) in match_joints(&animator.asset.skeleton, &arms.animation.skeleton).into_iter().enumerate() {
            if let Some(slot) = theirs.and_then(|t| twins.get_mut(t)) {
                *slot = arms.binding.joints.get(mine).copied();
            }
        }
        for source in sources {
            let Ok((_, mesh, (drawn, undressed, _), skin, morph)) = pieces.get(source) else { continue };
            let joints = skin.joints.iter().map(|&source| {
                let joint = binding.joints.iter().position(|&j| j == source);
                joint.and_then(|j| twins[j]).unwrap_or_else(|| {
                    if let Some(known) = torso.strays.iter().find(|s| s.source == source) {
                        return known.copy;
                    }
                    let copy = commands.spawn((Transform::IDENTITY, Visibility::Inherited, ChildOf(entity))).id();
                    torso.strays.push(Stray { source, joint, copy });
                    copy
                })
            });
            let joints = joints.collect();
            let skin = SkinnedMesh { inverse_bindposes: skin.inverse_bindposes.clone(), joints };
            let layers: &RenderLayers = &view.layers;
            let mut e = commands.spawn((mesh.clone(), skin, NoAutoAabb, Transform::IDENTITY, Visibility::Inherited, only_seen(layers), ChildOf(entity)));
            if let Some(material) = own(drawn, undressed) {
                insert_material(&mut e, material, view_model);
            }
            if let Some(morph) = morph {
                e.insert(morph.clone());
            }
            torso.meshes.push((source, e.id()));
        }
        arms.torso = torso;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(name: &str, parent: Option<usize>, at: Vec3) -> ol_anim::SourceJoint {
        ol_anim::SourceJoint { name: name.into(), parent, rest: ol_anim::Trs { translation: at, ..ol_anim::Trs::IDENTITY } }
    }

    /// A neck 0.3 m ahead of the feet, an arm of 0.6 m hanging on it.
    fn figure() -> (Skeleton, Vec<Affine3A>) {
        let joints = [
            joint("root", None, Vec3::ZERO),
            joint("neck", Some(0), Vec3::new(0.0, 1.5, 0.3)),
            joint("upper", Some(1), Vec3::new(0.2, -0.1, 0.0)),
            joint("lower", Some(2), Vec3::new(0.0, -0.3, 0.01)),
            joint("hand", Some(3), Vec3::new(0.0, -0.1, 0.28)),
        ];
        let skeleton = Skeleton::new(&joints).expect("a figure").0;
        let model = skeleton.rest_model().clone();
        (skeleton, model)
    }

    fn at(model: &[Affine3A], skeleton: &Skeleton, name: &str) -> Vec3 {
        model[skeleton.find(name).expect("a joint")].translation.into()
    }

    /// Looks along +Z, as the model does.
    fn ahead(pitch: f32) -> Quat {
        Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(pitch)
    }

    fn own() -> OwnBody {
        OwnBody { on: true, hidden: false, neck: "neck".into(), behind: 0.25, least: 0.1, share: 1.0, pins: Vec::new(), stride: None }
    }

    #[test]
    fn the_neck_is_as_far_behind_the_eye_at_every_look() {
        let eye = Vec3::Y * 1.7;
        for pitch in [0.0f32, -0.8, -1.55, 1.5] {
            let (skeleton, rest) = figure();
            let mut model = rest.clone();
            own().set_back(&mut model, &skeleton, (eye, ahead(pitch)), &Transform::from_scale(Vec3::splat(1.1)));
            let neck = at(&model, &skeleton, "neck") * 1.1;
            assert!((neck.z + 0.25).abs() < 1e-4 && (neck.y - 1.65).abs() < 1e-4, "{pitch}: {neck}");
        }
        // The eye on the drawn head: nothing moves.
        let (skeleton, rest) = figure();
        let mut model = rest.clone();
        OwnBody { share: 0.0, ..own() }.set_back(&mut model, &skeleton, (eye, ahead(0.0)), &Transform::IDENTITY);
        assert_eq!(model, rest);
    }

    /// Only at the front of its swing, never a pinned one, and the arm keeps its length.
    #[test]
    fn a_hand_at_the_front_of_its_swing_comes_up_before_the_eye() {
        let (skeleton, rest) = figure();
        let arm = ["upper", "lower", "hand"].map(|n| skeleton.find(n).expect("a joint"));
        let eye = Vec3::Y * 1.7;
        let by = Vec3::new(0.05, 0.1, 0.1);
        let lift = |from: f32, weight: f32, pins: Vec<HandPin>| {
            let mut model = rest.clone();
            let stride = StrideLift { arms: vec![(arm, -1.0)], behind: 0.25, by, from, full: from + 0.1, weight };
            OwnBody { stride: Some(stride), pins, ..own() }.set_back(&mut model, &skeleton, (eye, ahead(0.0)), &Transform::IDENTITY);
            model
        };
        let mut plain = rest.clone();
        own().set_back(&mut plain, &skeleton, (eye, ahead(0.0)), &Transform::IDENTITY);
        // The hand is 0.29 m ahead of its shoulder. The model looks along +Z: its left is +X.
        let up = lift(0.1, 1.0, Vec::new());
        let moved = at(&up, &skeleton, "hand") - at(&plain, &skeleton, "hand");
        assert!((moved - by).length() < 1e-3, "{moved}");
        let fore = |m: &[Affine3A]| at(m, &skeleton, "lower").distance(at(m, &skeleton, "hand"));
        assert!((fore(&up) - fore(&plain)).abs() < 1e-4);
        for model in [lift(0.4, 1.0, Vec::new()), lift(0.1, 0.0, Vec::new())] {
            assert!(at(&model, &skeleton, "hand").distance(at(&plain, &skeleton, "hand")) < 1e-5);
        }
        let pinned = lift(0.1, 1.0, vec![HandPin { arm, weight: 1.0 }]);
        assert!(at(&pinned, &skeleton, "hand").distance(at(&rest, &skeleton, "hand")) < 0.4);
    }

    #[test]
    fn a_pinned_hand_stays_and_the_neck_never_comes_closer_than_it_may() {
        let (skeleton, rest) = figure();
        let arm = ["upper", "lower", "hand"].map(|n| skeleton.find(n).expect("a joint"));
        let eye = Vec3::Y * 1.7;
        for least in [-0.2, 0.0, 0.25] {
            let mut model = rest.clone();
            let body = OwnBody { least, pins: vec![HandPin { arm, weight: 1.0 }], ..own() };
            body.set_back(&mut model, &skeleton, (eye, ahead(0.0)), &Transform::IDENTITY);
            let off = at(&model, &skeleton, "hand").distance(at(&rest, &skeleton, "hand"));
            let neck = at(&model, &skeleton, "neck").z;
            assert!(neck <= 1e-5 - least && neck >= -0.25 - 1e-5, "{least}: {neck}");
            // The arm reaches it with the neck up to 16 cm ahead of the eye: only the first lets it.
            assert_eq!(least < -0.16, off < 1e-3, "{least}: the hand is {off} m off");
        }
    }
}
