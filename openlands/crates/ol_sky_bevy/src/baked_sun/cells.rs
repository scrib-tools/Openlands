//! Per-cascade baked cell planner: manages `current` / `next` cells for cascades `1..N`,
//! applies bit-exact `big_space` floating-origin shifts without rebaking, and limits bakes to at
//! most one cascade per frame.
//!
//! Ported from Renzora (`crates/renzora_lighting/src/baked/cells.rs`, commit `0568699`,
//! MIT OR Apache-2.0) and adapted to Openlands' sparse dynamic mover query, `StaticCastersChanged`
//! invalidation, and `OriginShifts` floating-origin rebase.

use std::sync::{Arc, Mutex};

use bevy_camera::visibility::{RenderLayers, SetViewVisibility, ViewVisibility};
use bevy_camera::{Camera3d, Projection};
use bevy_ecs::prelude::*;
use bevy_light::cascade::Cascade;
use bevy_light::{CascadeShadowConfig, Cascades, DirectionalLight, DirectionalLightShadowMap};
use bevy_math::{Quat, Vec3};
use bevy_time::{Real, Time};
use bevy_transform::components::GlobalTransform;
use ol_sky::baked_sun::{BakedCascadeFit, CellBounds, RebakeCheck, should_rebake};
use ol_world_bevy::big_space::prelude::Grid;

use crate::lamp_common::OriginShifts;

use super::casters::{DynamicCaster, SunCasters};

/// Live switch for cached static sun shadows (`shadow.sun.baked`, default `false`).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BakedSunShadows {
    pub enabled: bool,
}

/// Counters for diagnostics and headless tests.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BakedSunStats {
    pub bakes_started: u64,
    pub bakes_finished: u64,
    pub origin_shifts: u64,
    pub invalidations: u64,
}

/// Monotonic id identifying one bake across main and render worlds.
pub(super) type CellId = u64;

/// One baked static cascade box.
#[derive(Clone)]
pub(super) struct Cell {
    pub id: CellId,
    pub bounds: CellBounds,
    pub cascade: Cascade,
    pub asked_at: f32,
    /// Set if static geometry overlapped this cell while its GPU bake was in flight.
    pub invalidated_while_baking: bool,
    pub casters: Arc<[Entity]>,
}

impl Cell {
    fn from_bounds(id: CellId, bounds: CellBounds, asked_at: f32, casters: Vec<Entity>) -> Self {
        Self {
            id,
            cascade: to_bevy_cascade(bounds.fit),
            bounds,
            asked_at,
            invalidated_while_baking: false,
            casters: casters.into(),
        }
    }

    fn shift_origin(&mut self, delta: Vec3) {
        self.bounds.shift_origin(delta);
        self.cascade = to_bevy_cascade(self.bounds.fit);
    }
}

fn to_bevy_cascade(fit: BakedCascadeFit) -> Cascade {
    Cascade {
        world_from_cascade: fit.world_from_cascade,
        clip_from_cascade: fit.clip_from_cascade,
        clip_from_world: fit.clip_from_world,
        texel_size: fit.texel_size,
    }
}

/// Identifies a `(light, camera, cascade)` slot (always `cascade >= 1`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Key {
    pub light: Entity,
    pub camera: Entity,
    pub cascade: u32,
}

struct Slot {
    key: Key,
    current: Option<Cell>,
    next: Option<Cell>,
    rotation: Quat,
    sun_moved_at: f32,
    outdated: bool,
    live: bool,
    /// Dynamic movers drawn live on top of `current` this frame.
    casters: Vec<Entity>,
}

/// Render-world view of one planned cascade (`cascade >= 1`).
pub(super) struct PlannedCascade<'a> {
    pub key: Key,
    pub current: Option<CellId>,
    pub next: Option<&'a Cell>,
    pub casters: &'a [Entity],
}

#[derive(Resource, Default)]
pub(super) struct ShadowPlan {
    slots: Vec<Slot>,
    last_id: CellId,
    texture_at: f32,
}

impl ShadowPlan {
    pub(super) fn cascades(&self) -> impl Iterator<Item = PlannedCascade<'_>> {
        self.slots.iter().filter(|s| s.live).map(|s| PlannedCascade {
            key: s.key,
            current: s.current.as_ref().map(|c| c.id),
            next: s.next.as_ref(),
            casters: &s.casters,
        })
    }

    /// Every bake id currently in use or baking (whose GPU texture must stay alive).
    pub(super) fn bakes(&self) -> impl Iterator<Item = CellId> + '_ {
        self.slots
            .iter()
            .flat_map(|s| s.current.iter().chain(&s.next))
            .map(|c| c.id)
    }

    pub(super) fn finish(&mut self, finished: Vec<CellId>, stats: &mut BakedSunStats) {
        for id in finished {
            let Some(slot) = self
                .slots
                .iter_mut()
                .find(|s| s.next.as_ref().is_some_and(|n| n.id == id))
            else {
                continue;
            };
            let Some(cell) = slot.next.take() else {
                continue;
            };
            slot.outdated = cell.invalidated_while_baking;
            slot.current = Some(cell);
            stats.bakes_finished += 1;
        }
    }

    #[cfg(test)]
    pub(super) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    pub(super) fn slot_ids(&self, cascade: u32) -> Option<(Option<CellId>, Option<CellId>)> {
        self.slots
            .iter()
            .find(|s| s.key.cascade == cascade)
            .map(|s| (s.current.as_ref().map(|c| c.id), s.next.as_ref().map(|c| c.id)))
    }

    #[cfg(test)]
    pub(super) fn slot_outdated(&self, cascade: u32) -> bool {
        self.slots
            .iter()
            .find(|s| s.key.cascade == cascade)
            .is_some_and(|s| s.outdated)
    }

    #[cfg(test)]
    pub(super) fn slot_next_casters(&self, cascade: u32) -> Option<Vec<Entity>> {
        self.slots
            .iter()
            .find(|s| s.key.cascade == cascade)
            .and_then(|s| s.next.as_ref().map(|c| c.casters.to_vec()))
    }

    #[cfg(test)]
    pub(super) fn slot_live_casters(&self, cascade: u32) -> Option<&[Entity]> {
        self.slots
            .iter()
            .find(|s| s.key.cascade == cascade)
            .map(|s| s.casters.as_slice())
    }
}

/// Completed bake ids reported back from the render world.
#[derive(Resource, Clone, Default)]
pub(super) struct FinishedBakes(pub Arc<Mutex<Vec<CellId>>>);

/// Plans baked static sun cascades `1..N` each frame (cascade 0 stays untouched).
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_pass_by_value,
    reason = "Bevy system parameters"
)]
pub(super) fn plan_shadows(
    time: Res<Time<Real>>,
    shadow_map: Option<Res<DirectionalLightShadowMap>>,
    finished: Res<FinishedBakes>,
    mut plan: ResMut<ShadowPlan>,
    mut stats: ResMut<BakedSunStats>,
    mut sun_casters: SunCasters,
    grids: Query<(Entity, &Grid)>,
    parents: Query<&ChildOf>,
    mut suns: Query<(
        Entity,
        &DirectionalLight,
        &GlobalTransform,
        &CascadeShadowConfig,
        Option<&RenderLayers>,
        &mut Cascades,
    )>,
    // cameras: all (indexed by directional light `Cascades::cascades` view entities)
    cameras: Query<(&GlobalTransform, &Projection), With<Camera3d>>,
    mut origin_shifts: Local<OriginShifts>,
    mut dynamics: Local<Vec<DynamicCaster>>,
) {
    let Some(shadow_map) = shadow_map else {
        return;
    };
    let now = time.elapsed_secs();
    let texels = u32::try_from(shadow_map.size).unwrap_or(2048);

    // 1. Track floating-origin shifts and rebase every active/in-flight cell in place BEFORE
    //    testing invalidations or coverage (bit-exact, zero rebakes).
    origin_shifts.update(grids.iter());
    let any_origin_shifted = plan.apply_origin_shifts(&origin_shifts, &parents, &mut stats);

    // 2. Promote completed GPU bakes.
    let done = finished
        .0
        .lock()
        .map(|mut f| std::mem::take(&mut *f))
        .unwrap_or_default();
    plan.finish(done, &mut stats);

    // 3. Apply static invalidation boxes (zero work when nothing changed).
    let invalidations = sun_casters.drain_invalidations(any_origin_shifted);
    plan.apply_invalidations(&invalidations, now, &mut stats);

    // 4. Collect sparse dynamic movers once for the whole frame (only if any baked cascade is live).
    let has_any_baked = plan.slots.iter().any(|s| s.current.is_some());
    if has_any_baked {
        sun_casters.collect_dynamics(&mut dynamics);
    } else {
        dynamics.clear();
    }

    for slot in &mut plan.slots {
        slot.live = false;
    }

    // 5. Plan cascades 1..N (cascade 0 stays untouched!).
    for (light, directional, transform, config, light_layers, mut cascades) in &mut suns {
        if !directional.shadow_maps_enabled {
            continue;
        }
        let rotation = transform.rotation();
        let light_layers = light_layers.cloned().unwrap_or_default();
        let mut views: Vec<Entity> = cascades.cascades.keys().copied().collect();
        views.sort_unstable();
        for camera in views {
            let Ok((eye_tf, projection)) = cameras.get(camera) else {
                continue;
            };
            let Some(view_cascades) = cascades.cascades.get_mut(&camera) else {
                continue;
            };
            let eye = eye_tf.translation();
            for (i, cascade) in view_cascades.iter_mut().enumerate().skip(1) {
                let Some(&far) = config.bounds.get(i) else {
                    continue;
                };
                let near = config.bounds[i - 1] * (1.0 - config.overlap_proportion);
                let reach = projection
                    .get_frustum_corners(-near, -far)
                    .iter()
                    .map(|c| c.length())
                    .fold(0.0, f32::max);
                let key = Key {
                    light,
                    camera,
                    cascade: u32::try_from(i).unwrap_or(u32::MAX),
                };
                plan.step_slot(
                    SlotInput {
                        key,
                        eye,
                        reach,
                        rotation,
                        texels,
                        now,
                        light_layers: &light_layers,
                    },
                    cascade,
                    &dynamics,
                    &sun_casters,
                    &mut stats,
                );
            }
        }
    }

    plan.slots.retain(|slot| {
        slot.live
            || (cameras.contains(slot.key.camera)
                && suns
                    .get(slot.key.light)
                    .is_ok_and(|(_, light, _, config, _, _)| {
                        light.shadow_maps_enabled
                            && (slot.key.cascade as usize) < config.bounds.len()
                    }))
    });
}

struct SlotInput<'a> {
    key: Key,
    eye: Vec3,
    reach: f32,
    rotation: Quat,
    texels: u32,
    now: f32,
    light_layers: &'a RenderLayers,
}

impl ShadowPlan {
    fn apply_origin_shifts(
        &mut self,
        origin_shifts: &OriginShifts,
        parents: &Query<&ChildOf>,
        stats: &mut BakedSunStats,
    ) -> bool {
        let mut any_shifted = false;
        for slot in &mut self.slots {
            let delta: Vec3 = origin_shifts.of(slot.key.camera, parents).into();
            if delta == Vec3::ZERO {
                continue;
            }
            any_shifted = true;
            let mut shifted_any = false;
            if let Some(cell) = &mut slot.current {
                cell.shift_origin(delta);
                shifted_any = true;
            }
            if let Some(cell) = &mut slot.next {
                cell.shift_origin(delta);
                shifted_any = true;
            }
            if shifted_any {
                stats.origin_shifts += 1;
            }
        }
        any_shifted
    }

    fn apply_invalidations(
        &mut self,
        invalidations: &super::casters::StaticInvalidations,
        now: f32,
        stats: &mut BakedSunStats,
    ) {
        if invalidations.new_texture {
            self.texture_at = now;
        }
        if !invalidations.invalidate_all && invalidations.boxes.is_empty() {
            return;
        }
        for slot in &mut self.slots {
            if let Some(cell) = &slot.current {
                let sbox = cell.bounds.shadow_box();
                let hit = invalidations.invalidate_all
                    || invalidations
                        .boxes
                        .iter()
                        .any(|&(min, max)| sbox.touches_aabb(min, max));
                if hit && !slot.outdated {
                    slot.outdated = true;
                    stats.invalidations += 1;
                }
            }
            if let Some(next) = &mut slot.next {
                let sbox = next.bounds.shadow_box();
                if invalidations.invalidate_all
                    || invalidations
                        .boxes
                        .iter()
                        .any(|&(min, max)| sbox.touches_aabb(min, max))
                {
                    next.invalidated_while_baking = true;
                }
            }
        }
    }

    fn step_slot(
        &mut self,
        input: SlotInput<'_>,
        cascade: &mut Cascade,
        dynamics: &[DynamicCaster],
        sun_casters: &SunCasters,
        stats: &mut BakedSunStats,
    ) {
        let index = self
            .slots
            .iter()
            .position(|s| s.key == input.key)
            .unwrap_or_else(|| {
                self.slots.push(Slot {
                    key: input.key,
                    current: None,
                    next: None,
                    rotation: input.rotation,
                    sun_moved_at: f32::NEG_INFINITY,
                    outdated: false,
                    live: true,
                    casters: Vec::new(),
                });
                self.slots.len() - 1
            });

        let slot = &mut self.slots[index];
        slot.live = true;
        if slot.rotation != input.rotation {
            slot.rotation = input.rotation;
            slot.sun_moved_at = input.now;
        }

        // Drop bakes that no longer fit the sun rotation, resolution, or camera reach.
        let invalid = |c: &mut Cell| {
            !c.bounds.fits(input.rotation, input.texels)
                || !c.bounds.covers(input.eye, input.reach)
        };
        if slot.current.take_if(invalid).is_some() {
            slot.outdated = false;
        }
        let _ = slot.next.take_if(invalid);

        slot.casters.clear();
        if let Some(cell) = &slot.current {
            *cascade = cell.cascade.clone();
            let sbox = cell.bounds.shadow_box();
            for mover in dynamics {
                if mover.layers.intersects(input.light_layers)
                    && sbox.touches_sphere(mover.center, mover.radius)
                {
                    slot.casters.push(mover.entity);
                }
            }
            slot.casters.sort_unstable();
        }

        let check = RebakeCheck {
            now: input.now,
            sun_moved_at: slot.sun_moved_at,
            eye: input.eye,
            reach: input.reach,
            asked_at: slot.current.as_ref().map_or(0.0, |c| c.asked_at),
            outdated: slot.outdated,
            texture_at: self.texture_at,
        };
        let wanted = should_rebake(slot.current.as_ref().map(|c| &c.bounds), check);
        // At most one cascade bake in flight across all slots to avoid frame hitches.
        if wanted && self.slots.iter().all(|s| s.next.is_none()) {
            let bounds = CellBounds::new(input.rotation, input.eye, input.reach, input.texels);
            let sbox = bounds.shadow_box();
            let drawn = sun_casters.collect_statics(&sbox, input.light_layers);
            self.last_id += 1;
            self.slots[index].next = Some(Cell::from_bounds(self.last_id, bounds, input.now, drawn));
            stats.bakes_started += 1;
        }
    }
}

/// Ensures every caster scheduled in an in-flight static bake is marked visible so Bevy extracts
/// it to the render world (including `GpuBatchedMesh3d` and meshes in the walk-padded rim).
#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
pub(super) fn show_what_is_being_baked(
    plan: Res<ShadowPlan>,
    mut visibility: Query<&mut ViewVisibility>,
) {
    for cell in plan
        .slots
        .iter()
        .filter(|s| s.live)
        .filter_map(|s| s.next.as_ref())
    {
        for &entity in cell.casters.iter() {
            if let Ok(mut vis) = visibility.get_mut(entity) {
                vis.set_visible();
            }
        }
    }
}

/// Releases all cached slots when `shadow.sun.baked` turns off, keeping `last_id` monotonic so
/// late render-world completions are ignored.
pub(super) fn forget_shadows(mut plan: ResMut<ShadowPlan>) {
    if !plan.slots.is_empty() {
        let last_id = plan.last_id;
        *plan = ShadowPlan {
            last_id,
            ..Default::default()
        };
    }
}
