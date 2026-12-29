//! What every part of the lamp shadow chain shares, whatever draws the maps: the marks a host puts
//! on lights and casters ([`LampShadowMobility`], [`CarriedLight`], [`LampFixture`],
//! [`LampEnclosure`]), the door fade's view of the chain ([`LampCaptureWarmup`],
//! [`LampCapturesPending`]), each light's bias and near plane, and the geometry helpers of the 2D
//! atlas's driver (`local_shadows.rs`): viewers, tiers, face frusta, floating-origin shifts.

use bevy_app::{App, PostUpdate};
use bevy_camera::primitives::{CUBE_MAP_FACES, CubeMapFace, CubemapFrusta, Frustum};
use bevy_camera::visibility::{InheritedVisibility, VisibilitySystems};
use bevy_camera::Camera;
use bevy_ecs::entity::EntityHashMap;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_light::PointLight;
use bevy_math::{IVec3, Vec3, Vec3A, proj};
use bevy_shape::ViewFrustum;
use bevy_transform::components::{GlobalTransform, Transform};
use ol_sky::shadow_atlas::{TierInput, projected_radius_px};
use ol_world_bevy::big_space::prelude::Grid;
use ol_world_bevy::{BatchedStaticCasters, StaticCastersChanged};

use crate::lamp_shadow_switch::{LampShadowTurn, awake};
use crate::shadow_atlas::LampShadowAtlas;
use crate::shadow_budget::{BudgetedShadow, ShadowMapCached, ShadowReach, ShadowSlot, budget_shadows};

/// A camera's height when it has no render target yet (headless, first frame).
const FALLBACK_VIEWPORT_H_PX: f32 = 1080.0; // tunables: const (fixture: viewport of a camera without a target)

/// Where each lamp's bias and near plane are written, before the atlas's driver reads them.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LampAdmission;

pub(crate) fn add(app: &mut App) {
    app.add_message::<StaticCastersChanged>().init_resource::<BatchedStaticCasters>();
    app.add_systems(
        PostUpdate,
        apply_lamp_bias
            .run_if(awake)
            .in_set(LampAdmission)
            .after(LampShadowTurn)
            .after(budget_shadows)
            .before(VisibilitySystems::VisibilityPropagate),
    );
}

/// An active viewer as the atlas tiers see it (shadow fix F4).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Viewer {
    eye: Vec3A,
    /// Viewport height, pixels.
    height_px: f32,
    /// `cot(fov_y / 2)`, its projection's `clip_from_view[1][1]`.
    cot_half_fov_y: f32,
}

impl Viewer {
    pub(crate) fn new(camera: &Camera, at: &GlobalTransform) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let h = camera.physical_viewport_size().map_or(FALLBACK_VIEWPORT_H_PX, |s| s.y.max(1) as f32);
        let cot = camera.clip_from_view().y_axis.y;
        let cot = if cot.is_finite() && cot > 0.0 { cot } else { 1.0 };
        Self { eye: at.translation_vec3a(), height_px: h, cot_half_fov_y: cot }
    }
}

/// A lamp of `reach` at `pos` as its tier sees it: the nearest viewer's distance and the largest
/// projected radius over viewers (F4: tiles sized by screen size, UE / HDRP / Godot).
pub(crate) fn tier_input(viewers: &[Viewer], pos: Vec3A, reach: f32) -> TierInput {
    viewers.iter().fold(TierInput { distance_m: f32::INFINITY, screen_radius_px: 0.0 }, |acc, v| {
        let d = (v.eye - pos).length();
        TierInput {
            distance_m: acc.distance_m.min(d),
            screen_radius_px: acc.screen_radius_px.max(projected_radius_px(reach, d, v.height_px, v.cot_half_fov_y)),
        }
    })
}

/// How a shadow caster moves for the lamp shadows, on the mesh or any ancestor (the nearest mark
/// wins). Without one: world geometry (`NoCpuCulling`, GPU instance batches) is static, every
/// other mesh dynamic.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LampShadowMobility {
    /// Decided by the mesh (no override).
    #[default]
    Auto,
    /// Always drawn over the static layer (characters and what they carry).
    Movable,
    /// Never moves: in the static layer at once.
    Static,
    /// Placed still, animated in the vertex shader (wind): frozen in the static layer.
    AnimatedStatic,
}

/// On a [`BudgetedShadow`] point light that something carries: its shadow is redrawn every frame
/// into the Live Atlas, with no static layer, however slowly it moves (a hand's idle sway). Remove
/// the mark when the light is put down: it takes a static layer like any lamp.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CarriedLight;

/// On a [`BudgetedShadow`] point light: the root of the model it hangs in (a lantern's cage, a
/// candle, a torch's head). Under `shadow.lamp.bias.texel` (shadow fix F8, BG-79) that model's
/// meshes cast nothing into this light's own shadow views, so its near plane can drop to
/// `shadow.lamp.near_m` without the fixture striping the room; other lights still see it.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LampFixture(pub Entity);

/// On a [`BudgetedShadow`] point light with a [`LampFixture`]: the parts of that fixture that
/// enclose the light (its flame, glass, shade), each with its subtree. With the fixture out of its
/// shadow (`shadow.lamp.fixture_out`, `shadow.lamp.bias.texel`) only these are left out and the
/// rest of the fixture (holder, bracket, chain) casts (BG-119; UE "Ray End Bias ... a lamp's
/// enclosure mesh", Godot `Light3D.shadow_caster_mask`: a per-light exclusion). How the parts were
/// found is the game's business.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct LampEnclosure(pub Vec<Entity>);

/// The light's own depth bias (meters) and near plane as spawned: the `shadow.lamp.bias.texel`
/// off arm, restored when the switch goes off (F8). Ray-traced lighting that sees the lamp's own
/// model (`ol_gi_bevy`'s probe rays) keeps this near plane.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct SpawnShadowBias {
    pub depth_m: f32,
    pub near_m: f32,
}

/// While true (a host's door fade at full black, F3 BG-73), static layers are drawn without the
/// per-frame limits (`shadow.lamp.draws_per_frame`, `shadow.lamp.static_faces_per_frame`), so an
/// arrival's lamps fill in a frame or two instead of in view (Bethesda and `OpenMW` load behind the fade; UE warms its
/// shadow cache on a level load).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LampCaptureWarmup(pub bool);

/// Slot holders whose shadow is not captured and confirmed yet: a host holds a door fade black
/// while [`Self::count`] is not 0 near the arrival (capped by its own reveal gate). A holder
/// without a tile (Static Atlas full) counts as pending, so it waits for the cap.
#[derive(SystemParam)]
pub struct LampCapturesPending<'w, 's> {
    lights: Query<
        'w,
        's,
        (&'static GlobalTransform, &'static ShadowSlot, &'static InheritedVisibility, Option<&'static ShadowMapCached>),
        With<BudgetedShadow>,
    >,
}

impl LampCapturesPending<'_, '_> {
    /// Shown slot holders within `radius_m` of `eye` without a confirmed capture.
    pub fn count(&self, eye: Vec3, radius_m: f32) -> usize {
        self.lights
            .iter()
            .filter(|(at, slot, shown, cached)| {
                slot.held && shown.get() && at.translation().distance(eye) < radius_m && !cached.is_some_and(|c| c.ready)
            })
            .count()
    }
}

/// Floating-origin shifts per `big_space` [`Grid`]: `big_space` rebases every `GlobalTransform`
/// in a grid on that grid's local floating-origin cell, so when the cell changes everything in
/// the grid jumps by whole cells. Tracked per grid, not for the active worldspace only: a parked
/// or left worldspace's grid can rebase too (a door switch), and its lamps did not move (F2/F3).
#[derive(Default)]
pub(crate) struct OriginShifts {
    /// Every grid's local floating-origin cell last frame.
    cells: EntityHashMap<IVec3>,
    /// This frame's shift of the grids whose cell changed, metres.
    shifts: EntityHashMap<Vec3A>,
}

impl OriginShifts {
    /// Reads this frame's cells (after transform propagation).
    pub(crate) fn update<'a>(&mut self, grids: impl Iterator<Item = (Entity, &'a Grid)>) {
        let mut cells = EntityHashMap::default();
        self.shifts.clear();
        for (entity, grid) in grids {
            let c = grid.local_floating_origin().cell();
            let cell = IVec3::new(c.x, c.y, c.z);
            if let Some(prev) = self.cells.get(&entity)
                && *prev != cell
            {
                #[allow(clippy::cast_precision_loss)] // whole cells, exact in f32 up to 2^24 m
                self.shifts.insert(entity, Vec3A::from((*prev - cell).as_vec3() * grid.cell_edge_length()));
            }
            cells.insert(entity, cell);
        }
        self.cells = cells;
    }

    /// What `entity`'s render-space position moved by this frame without moving: its nearest
    /// grid's shift (none outside a grid).
    pub(crate) fn of(&self, entity: Entity, parents: &Query<&ChildOf>) -> Vec3A {
        parents
            .iter_ancestors(entity)
            .find(|a| self.cells.contains_key(a))
            .and_then(|grid| self.shifts.get(&grid).copied())
            .unwrap_or(Vec3A::ZERO)
    }
}

/// A lamp's six face frusta at vertical/horizontal `fov_y` (widened by the guard band of its
/// atlas tile).
pub(crate) fn cube_frusta_fov(transform: &GlobalTransform, near_z: f32, range: f32, fov_y: f32) -> CubemapFrusta {
    let clip_from_view = proj::perspective_infinite_reverse(fov_y, 1.0, near_z);
    let view_translation = Transform::from_translation(transform.translation());
    let mut frusta = CubemapFrusta::default();
    for (CubeMapFace { target, up }, frustum) in CUBE_MAP_FACES.iter().zip(frusta.frusta.iter_mut()) {
        let world_from_view = view_translation * Transform::IDENTITY.looking_at(*target, *up);
        let clip_from_world = clip_from_view * world_from_view.compute_affine().inverse();
        let face_backward = world_from_view.back();
        *frustum = Frustum(ViewFrustum::from_clip_from_world_custom_far(
            &clip_from_world,
            &transform.translation(),
            &face_backward,
            range,
        ));
    }
    frusta
}

/// The reach a lamp's caster lists cover: the shadowed one (the budget blends the range).
pub(crate) fn shadowed_reach(light: &PointLight, reach: Option<&ShadowReach>) -> f32 {
    reach.map_or(light.range, |r| r.shadowed)
}

/// Writes every budgeted light's depth bias and near plane (shadow fix F8, BG-79): with the atlas
/// on and `shadow.lamp.bias.texel`, no bias in meters (the tile's texel terms take over in the
/// shader) and `shadow.lamp.near_m`; otherwise the values it spawned with ([`SpawnShadowBias`],
/// kept on first sight). Runs in [`LampAdmission`], so a changed near plane redraws the lamps the
/// same frame with the new one.
#[allow(clippy::needless_pass_by_value, clippy::float_cmp)] // exact: a value it wrote itself
fn apply_lamp_bias(
    mut commands: Commands,
    atlas: Option<Res<LampShadowAtlas>>,
    mut lights: Query<(Entity, &mut PointLight, Option<&SpawnShadowBias>), With<BudgetedShadow>>,
) {
    let cfg = atlas.as_deref().filter(|a| a.enabled).map(|a| a.config);
    let texel = cfg.is_some_and(|c| c.texel_bias);
    let near = cfg.filter(ol_sky::shadow_atlas::ShadowAtlasConfig::fixture_out).map(|c| c.near_m);
    for (entity, mut light, spawn) in &mut lights {
        let spawn = spawn.copied().unwrap_or_else(|| {
            let s = SpawnShadowBias { depth_m: light.shadow_depth_bias, near_m: light.shadow_map_near_z };
            commands.entity(entity).try_insert(s);
            s
        });
        let depth_m = if texel { 0.0 } else { spawn.depth_m };
        let near_m = near.unwrap_or(spawn.near_m);
        if light.shadow_depth_bias != depth_m || light.shadow_map_near_z != near_m {
            light.shadow_depth_bias = depth_m;
            light.shadow_map_near_z = near_m;
        }
    }
}
