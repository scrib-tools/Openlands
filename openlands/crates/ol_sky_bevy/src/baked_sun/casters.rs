//! Static caster collection (on-demand during a bake), static invalidation boxes, and sparse
//! per-frame dynamic mover queries for cached static sun shadows.
//!
//! Unlike Renzora's flat O(N) caster table walked every frame, Openlands splits casters into:
//! 1. **Static casters** (`GpuBatchedMesh3d` and every eligible `Mesh3d` not classified as dynamic):
//!    collected ONLY when `ask_for_bake` builds a new cell (zero work on steady frames).
//! 2. **Static invalidation**: watches `StaticCastersChanged` AABBs (from GPU-batched streaming)
//!    and changed/removed static `Mesh3d`/`GpuBatchedMesh3d` entities (zero work when nothing
//!    streams or edits statics).
//! 3. **Dynamic movers**: sparse archetype query (`SkinnedMesh`, `MeshMorphWeights`,
//!    `MovesInPlace`, `DynamicShadowCaster`, `LampShadowMobility::Movable` on self or an ancestor
//!    within `MARK_DEPTH`) walked for the `LIVE` mover views only.

use bevy_asset::AssetEvent;
use bevy_camera::primitives::Aabb;
use bevy_camera::visibility::{InheritedVisibility, RenderLayers};
use bevy_ecs::entity::EntityHashSet;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_image::Image;
use bevy_light::{DirectionalLight, NotShadowCaster};
use bevy_math::{Affine3A, Vec3};
use bevy_mesh::Mesh3d;
use bevy_mesh::morph::MeshMorphWeights;
use bevy_mesh::skinning::SkinnedMesh;
use bevy_pbr::gpu_instance_batch::GpuBatchedMesh3d;
use bevy_transform::components::GlobalTransform;
use ol_sky::baked_sun::ShadowBox;
use ol_world_bevy::StaticCastersChanged;

use crate::cascade_hold::MovesInPlace;
use crate::lamp_common::LampShadowMobility;

use super::DynamicShadowCaster;

/// Ancestors searched for an inherited [`LampShadowMobility`] or dynamic mark (matches `local_shadows.rs`).
const MARK_DEPTH: usize = 16; // tunables: const (capacity: hierarchy depth searched)

/// A dynamic mover collected for the current frame's `LIVE` cascade views.
#[derive(Clone)]
pub(super) struct DynamicCaster {
    pub entity: Entity,
    pub center: Vec3,
    pub radius: f32,
    pub layers: RenderLayers,
}

/// Static caster changes observed this frame (world-space AABBs in render space).
#[derive(Default)]
pub(super) struct StaticInvalidations {
    pub boxes: Vec<(Vec3, Vec3)>,
    pub invalidate_all: bool,
    pub new_texture: bool,
}

type EligibleMeshFilter = (
    With<Mesh3d>,
    Without<NotShadowCaster>,
    Without<GpuBatchedMesh3d>,
    Without<DirectionalLight>,
);

type DirectDynamicFilter = (
    EligibleMeshFilter,
    Or<(
        With<SkinnedMesh>,
        With<MeshMorphWeights>,
        With<MovesInPlace>,
        With<DynamicShadowCaster>,
        With<LampShadowMobility>,
    )>,
);

type DynamicRootFilter = (
    With<Children>,
    Or<(
        With<LampShadowMobility>,
        With<MovesInPlace>,
        With<DynamicShadowCaster>,
    )>,
);

type StaticMeshChanged = Or<(
    Changed<GlobalTransform>,
    Changed<Aabb>,
    Changed<InheritedVisibility>,
    Changed<Mesh3d>,
    Changed<RenderLayers>,
    Changed<LampShadowMobility>,
)>;

type BatchFilter = (With<GpuBatchedMesh3d>, Without<NotShadowCaster>);
type BatchChanged = Or<(Changed<InheritedVisibility>, Changed<RenderLayers>, Added<GpuBatchedMesh3d>)>;

type MeshItem = (
    Entity,
    &'static GlobalTransform,
    Option<&'static Aabb>,
    &'static InheritedVisibility,
    Option<&'static RenderLayers>,
    Has<SkinnedMesh>,
    Has<MeshMorphWeights>,
);

type ChangedMeshItem = (
    Entity,
    &'static GlobalTransform,
    Option<&'static Aabb>,
    Has<SkinnedMesh>,
    Has<MeshMorphWeights>,
);

type MarkItem = (
    Option<&'static LampShadowMobility>,
    Has<MovesInPlace>,
    Has<DynamicShadowCaster>,
);

/// System parameters for on-demand static collection, change invalidation, and sparse dynamic
/// caster queries.
#[derive(SystemParam)]
pub(super) struct SunCasters<'w, 's> {
    meshes: Query<'w, 's, MeshItem, EligibleMeshFilter>,
    direct_dynamics: Query<'w, 's, Entity, DirectDynamicFilter>,
    dynamic_roots: Query<'w, 's, (Entity, MarkItem), DynamicRootFilter>,
    changed_meshes: Query<'w, 's, ChangedMeshItem, (EligibleMeshFilter, StaticMeshChanged)>,
    changed_ancestor_marks: Query<'w, 's, Entity, (With<Children>, Changed<LampShadowMobility>)>,
    parents: Query<'w, 's, &'static ChildOf>,
    children: Query<'w, 's, &'static Children>,
    marks: Query<'w, 's, MarkItem>,
    static_batches: Query<
        'w,
        's,
        (Entity, &'static InheritedVisibility, Option<&'static RenderLayers>),
        BatchFilter,
    >,
    changed_batches: Query<'w, 's, (), (BatchFilter, BatchChanged)>,
    removed_meshes: RemovedComponents<'w, 's, Mesh3d>,
    removed_batches: RemovedComponents<'w, 's, GpuBatchedMesh3d>,
    added_not_caster: Query<'w, 's, (&'static GlobalTransform, Option<&'static Aabb>), Added<NotShadowCaster>>,
    removed_not_caster: RemovedComponents<'w, 's, NotShadowCaster>,
    changed_boxes: MessageReader<'w, 's, StaticCastersChanged>,
    images: MessageReader<'w, 's, AssetEvent<Image>>,
}

impl SunCasters<'_, '_> {
    fn ancestry(&self, entity: Entity) -> impl Iterator<Item = Entity> + '_ {
        std::iter::successors(Some(entity), |e| self.parents.get(*e).ok().map(ChildOf::parent)).take(MARK_DEPTH)
    }

    /// Single partition predicate for every eligible `Mesh3d` (`Without<NotShadowCaster>`):
    /// walks `ChildOf` ancestors up to [`MARK_DEPTH`] (nearest explicit mark wins). Every
    /// eligible `Mesh3d` lands in either `collect_dynamics` (`true`) or `collect_statics` (`false`),
    /// never both and never dropped.
    fn is_dynamic_mesh(&self, entity: Entity, skinned: bool, morphed: bool) -> bool {
        for (depth, ancestor) in self.ancestry(entity).enumerate() {
            if let Ok((mobility, moves_in_place, explicit_dynamic)) = self.marks.get(ancestor) {
                match mobility {
                    Some(LampShadowMobility::Static | LampShadowMobility::AnimatedStatic) => return false,
                    Some(LampShadowMobility::Movable) => return true,
                    Some(LampShadowMobility::Auto) | None => {}
                }
                if moves_in_place || explicit_dynamic {
                    return true;
                }
            }
            if depth == 0 && (skinned || morphed) {
                return true;
            }
        }
        false
    }

    /// Collects all visible dynamic movers from the sparse mover archetypes and marked parent
    /// subtrees.
    pub(super) fn collect_dynamics(&self, out: &mut Vec<DynamicCaster>) {
        out.clear();
        let mut seen = EntityHashSet::default();
        let mut visit = |entity: Entity| {
            if !seen.insert(entity) {
                return;
            }
            let Ok((_, transform, aabb, visible, layers, skinned, morphed)) = self.meshes.get(entity) else {
                return;
            };
            if !visible.get() || !self.is_dynamic_mesh(entity, skinned, morphed) {
                return;
            }
            let (center, radius) = world_sphere(transform, aabb);
            out.push(DynamicCaster {
                entity,
                center,
                radius,
                layers: layers.cloned().unwrap_or_default(),
            });
        };

        for entity in &self.direct_dynamics {
            visit(entity);
        }

        let mut stack = Vec::new();
        for (root, (mobility, moves_in_place, explicit_dynamic)) in &self.dynamic_roots {
            if !matches!(mobility, Some(LampShadowMobility::Movable)) && !moves_in_place && !explicit_dynamic {
                continue;
            }
            if let Ok(kids) = self.children.get(root) {
                for child in kids.iter() {
                    stack.push((child, 1usize));
                }
            }
            while let Some((node, depth)) = stack.pop() {
                visit(node);
                if depth + 1 < MARK_DEPTH
                    && let Ok(kids) = self.children.get(node)
                {
                    for child in kids.iter() {
                        stack.push((child, depth + 1));
                    }
                }
            }
        }
    }

    /// Collects static casters (`GpuBatchedMesh3d` + static `Mesh3d`) touching `shadow_box` on
    /// `light_layers`. Called ONLY when a new cascade bake starts (zero work on steady frames).
    pub(super) fn collect_statics(&self, shadow_box: &ShadowBox, light_layers: &RenderLayers) -> Vec<Entity> {
        let mut out = Vec::new();
        for (entity, visible, layers) in &self.static_batches {
            if !visible.get() {
                continue;
            }
            let layers = layers.unwrap_or_default();
            if layers.intersects(light_layers) {
                out.push(entity);
            }
        }
        for (entity, transform, aabb, visible, layers, skinned, morphed) in &self.meshes {
            if !visible.get() || self.is_dynamic_mesh(entity, skinned, morphed) {
                continue;
            }
            let layers = layers.unwrap_or_default();
            if !layers.intersects(light_layers) {
                continue;
            }
            let (center, radius) = world_sphere(transform, aabb);
            if shadow_box.touches_sphere(center, radius) {
                out.push(entity);
            }
        }
        out.sort_unstable();
        out
    }

    /// Drains static invalidation signals produced this frame (zero work when nothing changed).
    pub(super) fn drain_invalidations(&mut self, origin_shifted: bool) -> StaticInvalidations {
        let mut out = StaticInvalidations {
            new_texture: self.images.read().any(|e| matches!(e, AssetEvent::Added { .. })),
            ..Default::default()
        };
        for changed in self.changed_boxes.read() {
            out.boxes.push((changed.min, changed.max));
        }
        // On a floating-origin rebase frame every `GlobalTransform` in the rebased grid is marked
        // `Changed` by `big_space`, even though static geometry did not move relative to the world.
        if !origin_shifted {
            for (entity, transform, aabb, skinned, morphed) in &self.changed_meshes {
                if !self.is_dynamic_mesh(entity, skinned, morphed) {
                    out.boxes.push(world_aabb(transform, aabb));
                }
            }
        }
        let mut stack = Vec::new();
        for root in &self.changed_ancestor_marks {
            if let Ok(kids) = self.children.get(root) {
                for child in kids.iter() {
                    stack.push((child, 1usize));
                }
            }
            while let Some((node, depth)) = stack.pop() {
                if let Ok((_, transform, aabb, _, _, _, _)) = self.meshes.get(node) {
                    out.boxes.push(world_aabb(transform, aabb));
                }
                if depth + 1 < MARK_DEPTH
                    && let Ok(kids) = self.children.get(node)
                {
                    for child in kids.iter() {
                        stack.push((child, depth + 1));
                    }
                }
            }
        }
        for (transform, aabb) in &self.added_not_caster {
            out.boxes.push(world_aabb(transform, aabb));
        }
        if self.changed_batches.iter().next().is_some()
            || self.removed_batches.read().next().is_some()
            || self.removed_meshes.read().next().is_some()
            || self.removed_not_caster.read().next().is_some()
        {
            out.invalidate_all = true;
        }
        out
    }
}

fn world_sphere(transform: &GlobalTransform, aabb: Option<&Aabb>) -> (Vec3, f32) {
    let affine = transform.affine();
    match aabb {
        Some(aabb) => (
            affine.transform_point3a(aabb.center).into(),
            aabb.half_extents.length() * max_scale(&affine),
        ),
        None => (affine.translation.into(), f32::INFINITY),
    }
}

fn world_aabb(transform: &GlobalTransform, aabb: Option<&Aabb>) -> (Vec3, Vec3) {
    let (center, radius) = world_sphere(transform, aabb);
    if radius.is_finite() {
        (center - Vec3::splat(radius), center + Vec3::splat(radius))
    } else {
        (Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY))
    }
}

fn max_scale(transform: &Affine3A) -> f32 {
    let m = &transform.matrix3;
    (m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared()).sqrt()
}
