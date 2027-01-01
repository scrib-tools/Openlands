//! Interactive fluid-simulated ground fog (`docs/specs/ground-fog.md`).
//!
//! Runs a toroidal 2D Stable Fluids compute solver (`sim.rs`, `shaders/fluid.wgsl`) anchored around
//! the active [`GroundFogCamera`] (or moving player) and draws 1-6 stacked, vertically deformed
//! shell layers (`material.rs`, `shaders/ground_fog.wesl`) lit by Bevy's own PBR lighting and soft
//! depth-faded against `prepass_depth`.
//!
//! Moving characters (`Mover` / `CharacterCapsule`) and swinging blades (`BladeSwept`) automatically
//! push, part, and swirl the fog; any system can also emit [`GroundFogImpulse`] messages. When
//! `ground_fog.enabled` is false (default in the game), no probes, compute dispatches, or draws run.

mod material;
mod sim;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use bevy_app::{App, FixedUpdate, Plugin, PostUpdate, Startup};
use bevy_asset::{Assets, Handle, embedded_asset};
use bevy_camera::visibility::{NoFrustumCulling, RenderLayers, Visibility};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_light::NotShadowCaster;
use bevy_math::{DVec2, DVec3, Vec2, Vec3, Vec4};
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::{MaterialPlugin, MeshMaterial3d};
use bevy_time::Time;
use bevy_transform::TransformSystems;
use bevy_transform::components::GlobalTransform;
use ol_combat_bevy::CombatSystems;
use ol_combat_bevy::swing_path::{BladeSwept, SwingPathSystems};
use ol_controller::{GroundProbe, ProbeQuery};
use ol_controller_bevy::{Dormant, Mover};
use ol_coords::WorldPos;
use ol_ground_fog::{
    GROUND_FOG, GROUND_FOG_BLADE_PUSH, GROUND_FOG_BODY_PUSH, GROUND_FOG_DENSITY, GROUND_FOG_ENABLED, GROUND_FOG_FLOW_SPEED,
    GROUND_FOG_HEIGHT_M, GROUND_FOG_LAYERS, GROUND_FOG_LIGHT_SCATTER, GROUND_FOG_PATCH_SCALE, GROUND_FOG_PATCHINESS,
    GROUND_FOG_PRESSURE_ITERS, GROUND_FOG_RANGE_M, GROUND_FOG_REFILL_S, GROUND_FOG_RELIEF, GROUND_FOG_RELIEF_SCALE,
    GROUND_FOG_SOFT_DEPTH_M, GROUND_FOG_VISCOSITY, GROUND_FOG_VORTICITY, HEIGHT_SIZE, Impulse, MAX_IMPULSES,
    RawGroundSample, SIM_SIZE, ToroidalWindow, filter_height_field, pack_blade_impulses, pack_body_impulse,
};
use ol_physics_bevy::{CharacterCapsule, Physics};
use ol_render_order_bevy::{RenderOrderPlugin, TranslucentFog, TranslucentMedium};
use ol_tunables_bevy::TunablesAppExt;
use ol_weather_bevy::CurrentWeather;

pub use material::{GroundFogMaterial, GroundFogParams, ground_fog_mesh};
pub use ol_ground_fog;
pub use sim::GroundFogSimSystems;

/// Marks the camera(s) around which ground fog simulates and renders.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct GroundFogCamera;

/// Marks the single stacked-shell mesh entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct GroundFogDraw;

/// World position of render-space origin (kept synced with `big_space` floating origin by the host).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct GroundFogOrigin(pub WorldPos);

/// Custom impulse message any gameplay/VFX system can write to push or clear the ground fog.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct GroundFogImpulse {
    pub at: WorldPos,
    pub vel_xz: Vec2,
    pub radius_m: f32,
    pub clear: f32,
    pub swirl: f32,
    pub radial: f32,
}

/// Live settings bound from `ground_fog.*` tunables.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct GroundFogSettings {
    pub enabled: bool,
    pub layers: u32,
    pub height_m: f32,
    pub density: f32,
    pub relief: f32,
    pub relief_scale: f32,
    pub patchiness: f32,
    pub patch_scale: f32,
    pub vorticity: f32,
    pub refill_s: f32,
    pub viscosity: f32,
    pub flow_speed: f32,
    pub blade_push: f32,
    pub body_push: f32,
    pub light_scatter: f32,
    pub pressure_iters: u32,
    pub range_m: f32,
    pub soft_depth_m: f32,
    /// Linear base mist albedo.
    pub tint: Vec3,
}

impl Default for GroundFogSettings {
    fn default() -> Self {
        Self {
            enabled: GROUND_FOG_ENABLED.default_value(),
            layers: to_u32(GROUND_FOG_LAYERS.default_value(), 6),
            height_m: GROUND_FOG_HEIGHT_M.default_value(),
            density: GROUND_FOG_DENSITY.default_value(),
            relief: GROUND_FOG_RELIEF.default_value(),
            relief_scale: GROUND_FOG_RELIEF_SCALE.default_value(),
            patchiness: GROUND_FOG_PATCHINESS.default_value(),
            patch_scale: GROUND_FOG_PATCH_SCALE.default_value(),
            vorticity: GROUND_FOG_VORTICITY.default_value(),
            refill_s: GROUND_FOG_REFILL_S.default_value(),
            viscosity: GROUND_FOG_VISCOSITY.default_value(),
            flow_speed: GROUND_FOG_FLOW_SPEED.default_value(),
            blade_push: GROUND_FOG_BLADE_PUSH.default_value(),
            body_push: GROUND_FOG_BODY_PUSH.default_value(),
            light_scatter: GROUND_FOG_LIGHT_SCATTER.default_value(),
            pressure_iters: to_u32(GROUND_FOG_PRESSURE_ITERS.default_value(), 8),
            range_m: GROUND_FOG_RANGE_M.default_value(),
            soft_depth_m: GROUND_FOG_SOFT_DEPTH_M.default_value(),
            // tunables: const (neutral cool-white scattering albedo; lighting colours the mist)
            tint: Vec3::new(0.76, 0.84, 0.94),
        }
    }
}

/// Runtime counters for inspection and tests.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroundFogStats {
    pub impulses: u32,
    pub blade_impulses: u32,
    pub height_probes: u64,
}

#[derive(Resource, Default)]
struct PendingBlades(Vec<(Vec<(WorldPos, Vec3)>, f32)>);

#[derive(Resource)]
struct FogAssets {
    field: Handle<Image>,
    height: Handle<Image>,
    fallback_atmo_vol: Handle<Image>,
    fallback_atmo_med: Handle<Image>,
}

/// Cached toroidal `128²` height + solid map on the CPU (uploaded only when cells change).
#[derive(Resource)]
struct HeightCache {
    window: Option<ToroidalWindow>,
    /// Raw downward probe samples indexed toroidally `tz * 128 + tx`.
    raw_cells: Vec<RawGroundSample>,
    /// Filtered `[ground_y, solid]` per toroidal texel `tz * 128 + tx`.
    cells: Vec<[f32; 2]>,
    generation: u64,
    last_ref_y: f32,
    last_origin_y: f64,
    /// Previous render-space feet per actor entity for velocity estimation when no `Mover` velocity is exposed.
    prev_body_pos: HashMap<Entity, Vec3>,
    elapsed: f32,
}

impl Default for HeightCache {
    fn default() -> Self {
        let n = (HEIGHT_SIZE * HEIGHT_SIZE).unsigned_abs() as usize;
        Self {
            window: None,
            raw_cells: vec![RawGroundSample { y: 0.0, walkable: true }; n],
            cells: vec![[0.0, 0.0]; n],
            generation: 0,
            last_ref_y: 0.0,
            last_origin_y: 0.0,
            prev_body_pos: HashMap::new(),
            elapsed: 0.0,
        }
    }
}

impl HeightCache {
    /// Looks up the cached local filtered `ground_y` (render space) at world `(x, z)`, falling back to `fallback`.
    #[allow(clippy::cast_possible_truncation)]
    fn sample_ground_y(&self, world_xz: DVec2, fallback: f32) -> f32 {
        let Some(win) = self.window else { return fallback };
        let cell_m = win.cell_m();
        let cx = (world_xz.x / cell_m).floor() as i32;
        let cz = (world_xz.y / cell_m).floor() as i32;
        if cx < win.min_cell.x
            || cx >= win.min_cell.x + win.cells
            || cz < win.min_cell.y
            || cz >= win.min_cell.y + win.cells
        {
            return fallback;
        }
        let tx = cx.rem_euclid(win.cells).unsigned_abs() as usize;
        let tz = cz.rem_euclid(win.cells).unsigned_abs() as usize;
        let size = win.cells.unsigned_abs() as usize;
        self.cells[tz * size + tx][0]
    }
}

fn to_u32(v: i64, fallback: u32) -> u32 {
    u32::try_from(v).unwrap_or(fallback)
}

fn bind_tunables(app: &mut App) {
    use GroundFogSettings as S;
    app.init_resource::<S>();
    let _ = app.add_tunable(&GROUND_FOG_ENABLED).bind_resource(|s: &mut S, v| s.enabled = v);
    let _ = app.add_tunable(&GROUND_FOG_LAYERS).bind_resource(|s: &mut S, v| s.layers = to_u32(v, 6).clamp(1, 12));
    let _ = app.add_tunable(&GROUND_FOG_HEIGHT_M).bind_resource(|s: &mut S, v| s.height_m = v);
    let _ = app.add_tunable(&GROUND_FOG_DENSITY).bind_resource(|s: &mut S, v| s.density = v);
    let _ = app.add_tunable(&GROUND_FOG_RELIEF).bind_resource(|s: &mut S, v| s.relief = v);
    let _ = app.add_tunable(&GROUND_FOG_RELIEF_SCALE).bind_resource(|s: &mut S, v| s.relief_scale = v);
    let _ = app.add_tunable(&GROUND_FOG_PATCHINESS).bind_resource(|s: &mut S, v| s.patchiness = v);
    let _ = app.add_tunable(&GROUND_FOG_PATCH_SCALE).bind_resource(|s: &mut S, v| s.patch_scale = v);
    let _ = app.add_tunable(&GROUND_FOG_VORTICITY).bind_resource(|s: &mut S, v| s.vorticity = v);
    let _ = app.add_tunable(&GROUND_FOG_REFILL_S).bind_resource(|s: &mut S, v| s.refill_s = v);
    let _ = app.add_tunable(&GROUND_FOG_VISCOSITY).bind_resource(|s: &mut S, v| s.viscosity = v);
    let _ = app.add_tunable(&GROUND_FOG_FLOW_SPEED).bind_resource(|s: &mut S, v| s.flow_speed = v);
    let _ = app.add_tunable(&GROUND_FOG_BLADE_PUSH).bind_resource(|s: &mut S, v| s.blade_push = v);
    let _ = app.add_tunable(&GROUND_FOG_BODY_PUSH).bind_resource(|s: &mut S, v| s.body_push = v);
    let _ = app.add_tunable(&GROUND_FOG_LIGHT_SCATTER).bind_resource(|s: &mut S, v| s.light_scatter = v);
    let _ = app.add_tunable(&GROUND_FOG_PRESSURE_ITERS).bind_resource(|s: &mut S, v| s.pressure_iters = to_u32(v, 8).clamp(2, 32));
    let _ = app.add_tunable(&GROUND_FOG_RANGE_M).bind_resource(|s: &mut S, v| s.range_m = v);
    let _ = app.add_tunable(&GROUND_FOG_SOFT_DEPTH_M).bind_resource(|s: &mut S, v| s.soft_depth_m = v);
    app.add_feature_switch(&GROUND_FOG);
}

/// Interactive fluid-simulated ground fog plugin. Add after `TunablesPlugin` and the render plugins.
pub struct GroundFogPlugin;

impl Plugin for GroundFogPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/ground_fog.wesl");
        bind_tunables(app);
        if !app.is_plugin_added::<RenderOrderPlugin>() {
            app.add_plugins(RenderOrderPlugin);
        }
        app.add_plugins(MaterialPlugin::<GroundFogMaterial>::default())
            .add_message::<BladeSwept>()
            .add_message::<GroundFogImpulse>()
            .init_resource::<GroundFogOrigin>()
            .init_resource::<GroundFogStats>()
            .init_resource::<PendingBlades>()
            .init_resource::<HeightCache>()
            .init_resource::<sim::FluidFrame>()
            .add_systems(Startup, setup_draw)
            .add_systems(
                FixedUpdate,
                collect_blades
                    .after(SwingPathSystems)
                    .after(CombatSystems::Apply)
                    .run_if(|s: Res<GroundFogSettings>| s.enabled),
            )
            .add_systems(
                PostUpdate,
                (
                    update_ground_fog.run_if(|s: Res<GroundFogSettings>| s.enabled),
                    disable_ground_fog.run_if(|s: Res<GroundFogSettings>| s.is_changed() && !s.enabled),
                )
                    .after(TransformSystems::Propagate),
            );
        sim::build(app);
    }
}

fn setup_draw(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<GroundFogMaterial>>,
) {
    let field = images.add(material::field_image());
    let height = images.add(material::height_image());
    let fallback_atmo_vol = material::clear_atmo_volume(&mut images);
    let fallback_atmo_med = material::clear_atmo_medium(&mut images);

    let mat = materials.add(GroundFogMaterial {
        params: GroundFogParams::default(),
        field: field.clone(),
        height: height.clone(),
        atmo_params: Vec4::ZERO,
        atmo_volume: fallback_atmo_vol.clone(),
        atmo_medium: fallback_atmo_med.clone(),
    });
    commands.insert_resource(FogAssets { field, height, fallback_atmo_vol, fallback_atmo_med });
    commands.spawn((
        Mesh3d(meshes.add(ground_fog_mesh())),
        MeshMaterial3d(mat),
        GroundFogDraw,
        Visibility::Hidden,
        NoFrustumCulling,
        NotShadowCaster,
        // Draws after opaque/water/sky and before kickup (-3) and precipitation (-2..0).
        material::GROUND_FOG_BAND,
        Name::new("ground_fog/mesh"),
    ));
}

fn collect_blades(mut swept: MessageReader<BladeSwept>, mut pending: ResMut<PendingBlades>) {
    for s in swept.read() {
        if !s.rays.is_empty() {
            pending.0.push((s.rays.clone(), s.strength.clamp(0.5, 2.0)));
        }
    }
}

fn disable_ground_fog(
    mut frame: ResMut<sim::FluidFrame>,
    mut pending: ResMut<PendingBlades>,
    mut cache: ResMut<HeightCache>,
    mut stats: ResMut<GroundFogStats>,
    mut draws: Query<&mut Visibility, With<GroundFogDraw>>,
) {
    frame.on = false;
    frame.impulses.clear();
    pending.0.clear();
    cache.window = None;
    cache.prev_body_pos.clear();
    *stats = GroundFogStats::default();
    for mut vis in &mut draws {
        *vis = Visibility::Hidden;
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::if_not_else
)]
fn update_ground_fog(
    mut commands: Commands,
    (settings, origin, time, weather, physics): (
        Res<GroundFogSettings>,
        Res<GroundFogOrigin>,
        Option<Res<Time>>,
        Option<Res<CurrentWeather>>,
        Option<Res<Physics>>,
    ),
    (assets, atmo_fog, atmo_med): (Option<Res<FogAssets>>, Option<Res<TranslucentFog>>, Option<Res<TranslucentMedium>>),
    cameras: Query<(&GlobalTransform, Option<&RenderLayers>), With<GroundFogCamera>>,
    bodies: Query<(Entity, &GlobalTransform, Option<&CharacterCapsule>, Option<&Mover>, Has<Dormant>)>,
    mut custom_impulses: MessageReader<GroundFogImpulse>,
    (mut pending_blades, mut cache, mut frame, mut stats): (
        ResMut<PendingBlades>,
        ResMut<HeightCache>,
        ResMut<sim::FluidFrame>,
        ResMut<GroundFogStats>,
    ),
    mut draws: Query<(Entity, &MeshMaterial3d<GroundFogMaterial>, &mut Visibility, Option<&RenderLayers>), With<GroundFogDraw>>,
    mut materials: Option<ResMut<Assets<GroundFogMaterial>>>,
) {
    let Some(assets) = assets else { return };
    let Some((cam_tf, cam_layers)) = cameras.iter().next() else {
        frame.on = false;
        for (_, _, mut vis, _) in &mut draws {
            *vis = Visibility::Hidden;
        }
        return;
    };

    let dt = time.as_deref().map_or(1.0 / 60.0, Time::delta_secs).clamp(1.0 / 240.0, 0.05);
    cache.elapsed += dt;

    // Anchor BOTH windows to coarse 0.5 m height/mesh cell boundaries. `height_win` spans 2× the
    // interactive sim range (`64 m` at `128²` = `0.5 m`/cell) so stairs, ramps, and terraces across
    // the courtyard always have exact ground elevation, while `sim_win` (`32 m` at `128²`) sits
    // dead-centre inside `height_win` with zero vertex swimming.
    let cam_render = cam_tf.translation();
    let cam_world = origin.0.offset(cam_render).to_f64();
    let range_m = settings.range_m;
    let height_win = ToroidalWindow::centred_on(DVec2::new(cam_world.x, cam_world.z), range_m * 2.0, HEIGHT_SIZE);
    let sim_win = ToroidalWindow::aligned_to_coarse(height_win, SIM_SIZE, range_m);
    let sim_corner = sim_win.corner_render(origin.0);

    // Determine a reference ground Y from the lowest active character or downward probe under the camera.
    let mut ref_y = cache.last_ref_y;
    if let Some(feet_y) = bodies
        .iter()
        .filter(|(_, _, cap, mov, dormant)| !*dormant && (cap.is_some() || mov.is_some()))
        .map(|(_, tf, _, _, _)| tf.translation().y)
        .min_by(f32::total_cmp)
    {
        ref_y = feet_y;
    } else if let Some(phys) = physics.as_deref() {
        let probe_origin = origin.0.offset(Vec3::new(cam_render.x, cam_render.y + 4.0, cam_render.z));
        if let Some(hit) = phys.probe_one(ProbeQuery::ray(probe_origin, Vec3::NEG_Y, 40.0)) {
            ref_y = origin.0.delta_f32(hit.point).y;
        }
    }

    // Incrementally probe only newly exposed cells of the 64² height + solid obstacle map, then run
    // the spatial reachability & spike filter over the window so pillars/pedestals/posts never spike.
    let origin_y = origin.0.to_f64().y;
    let needs_full_refresh = cache.window.is_none()
        || (ref_y - cache.last_ref_y).abs() > 1.5
        || (origin_y - cache.last_origin_y).abs() > 1e-3;
    let prev_height_win = if needs_full_refresh { None } else { cache.window };

    if prev_height_win != Some(height_win) {
        let h_size = HEIGHT_SIZE.unsigned_abs() as usize;
        let mut probe_coords: Vec<(usize, DVec2)> = Vec::new();
        for dz in 0..HEIGHT_SIZE {
            let cz = height_win.min_cell.y + dz;
            let tz = cz.rem_euclid(HEIGHT_SIZE) as usize;
            for dx in 0..HEIGHT_SIZE {
                let cx = height_win.min_cell.x + dx;
                if height_win.is_newly_exposed(prev_height_win, cx, cz) {
                    let tx = cx.rem_euclid(HEIGHT_SIZE) as usize;
                    let idx = tz * h_size + tx;
                    probe_coords.push((idx, height_win.cell_center_world(cx, cz)));
                }
            }
        }
        if !probe_coords.is_empty() {
            let ref_world_y = origin_y + f64::from(ref_y);
            if let Some(phys) = physics.as_deref() {
                let queries: Vec<ProbeQuery> = probe_coords
                    .iter()
                    .map(|&(_, xz)| {
                        let start = WorldPos::from_f64(DVec3::new(xz.x, ref_world_y + 4.0, xz.y));
                        ProbeQuery::ray(start, Vec3::NEG_Y, 10.0)
                    })
                    .collect();
                let mut hits = vec![None; queries.len()];
                phys.probe(&queries, &mut hits);
                stats.height_probes += queries.len() as u64;
                for (&(idx, _), hit) in probe_coords.iter().zip(hits.iter()) {
                    let sample = hit.as_ref().map(|h| (origin.0.delta_f32(h.point).y, h.normal));
                    cache.raw_cells[idx] = RawGroundSample::from_probe(sample, ref_y);
                }
            } else {
                for &(idx, _) in &probe_coords {
                    cache.raw_cells[idx] = RawGroundSample { y: ref_y, walkable: true };
                }
            }

            // Linearize the current toroidal window, filter spikes/obstacles, and scatter back toroidally.
            let mut linear_raw = vec![RawGroundSample { y: ref_y, walkable: true }; h_size * h_size];
            for dz in 0..HEIGHT_SIZE {
                let tz = (height_win.min_cell.y + dz).rem_euclid(HEIGHT_SIZE).unsigned_abs() as usize;
                let row_dst = dz.unsigned_abs() as usize * h_size;
                let row_src = tz * h_size;
                for dx in 0..HEIGHT_SIZE {
                    let tx = (height_win.min_cell.x + dx).rem_euclid(HEIGHT_SIZE).unsigned_abs() as usize;
                    linear_raw[row_dst + dx.unsigned_abs() as usize] = cache.raw_cells[row_src + tx];
                }
            }
            let filtered = filter_height_field(&linear_raw, h_size, ref_y);
            for dz in 0..HEIGHT_SIZE {
                let tz = (height_win.min_cell.y + dz).rem_euclid(HEIGHT_SIZE).unsigned_abs() as usize;
                let row_src = dz.unsigned_abs() as usize * h_size;
                let row_dst = tz * h_size;
                for dx in 0..HEIGHT_SIZE {
                    let tx = (height_win.min_cell.x + dx).rem_euclid(HEIGHT_SIZE).unsigned_abs() as usize;
                    cache.cells[row_dst + tx] = filtered[row_src + dx.unsigned_abs() as usize];
                }
            }

            cache.window = Some(height_win);
            cache.last_ref_y = ref_y;
            cache.last_origin_y = origin_y;
            cache.generation += 1;
            frame.height_upload = Some(pack_height_rgba16f(&cache.cells));
        }
    } else {
        frame.height_upload = None;
    }

    // Gather fluid impulses: moving characters, swept sword blades, and custom messages.
    let mut impulses: Vec<Impulse> = Vec::with_capacity(MAX_IMPULSES);
    let mut blade_count = 0u32;

    // 1. Sword swings first (highest visual priority!).
    for (rays, strength) in pending_blades.0.drain(..) {
        let before = impulses.len();
        let budget = MAX_IMPULSES.saturating_sub(before).min(6);
        let blade_ground_y = rays.get(rays.len() / 2).map_or(ref_y, |&(from, reach)| {
            let base = from.to_f64();
            let tip = from.offset(reach * 0.78).to_f64();
            cache
                .sample_ground_y(DVec2::new(base.x, base.z), ref_y)
                .max(cache.sample_ground_y(DVec2::new(tip.x, tip.z), ref_y))
        });
        pack_blade_impulses(&rays, origin.0, blade_ground_y, settings.height_m, settings.blade_push * strength, budget, &mut impulses);
        blade_count += (impulses.len() - before) as u32;
    }

    // 2. Custom impulses.
    for msg in custom_impulses.read() {
        if impulses.len() >= MAX_IMPULSES {
            break;
        }
        let p = origin.0.delta_f32(msg.at);
        impulses.push(Impulse {
            pos_xz: Vec2::new(p.x, p.z),
            vel_xz: msg.vel_xz,
            radius_m: msg.radius_m,
            clear: msg.clear,
            swirl: msg.swirl,
            radial: msg.radial,
        });
    }

    // 3. Moving characters (player + NPCs / creatures within the fog window).
    let inv_dt = 1.0 / dt;
    let half = range_m * 0.52;
    let cam_xz = Vec2::new(cam_render.x, cam_render.z);
    let mut seen_bodies: Vec<(Entity, Vec3)> = Vec::new();
    for (entity, tf, capsule, mover, dormant) in &bodies {
        if dormant || (capsule.is_none() && mover.is_none()) {
            continue;
        }
        let feet = tf.translation();
        seen_bodies.push((entity, feet));
        if impulses.len() >= MAX_IMPULSES {
            continue;
        }
        if (Vec2::new(feet.x, feet.z) - cam_xz).abs().max_element() > half {
            continue;
        }
        let vel_xz = cache.prev_body_pos.get(&entity).map_or(Vec2::ZERO, |&prev| {
            let delta = feet - prev;
            if delta.length_squared() > 16.0 {
                Vec2::ZERO
            } else {
                Vec2::new(delta.x, delta.z) * inv_dt
            }
        });
        let radius = capsule.map_or_else(|| mover.map_or(0.32, |m| m.params.radius), |c| c.shape.radius);
        let feet_world = origin.0.offset(feet).to_f64();
        let local_ground_y = cache.sample_ground_y(DVec2::new(feet_world.x, feet_world.z), ref_y);
        if let Some(imp) = pack_body_impulse(feet, vel_xz, radius, local_ground_y, settings.height_m, settings.body_push) {
            impulses.push(imp);
        }
    }
    cache.prev_body_pos.clear();
    for (e, p) in seen_bodies {
        cache.prev_body_pos.insert(e, p);
    }

    let wind = weather
        .as_deref()
        .filter(|w| w.valid)
        .map_or(Vec2::new(0.45, 0.2), |w| w.frame.wind().velocity);

    stats.impulses = impulses.len() as u32;
    stats.blade_impulses = blade_count;

    // Populate extracted fluid frame.
    frame.on = true;
    frame.window = Some(sim_win);
    frame.height_min = height_win.min_cell;
    frame.corner = sim_corner;
    frame.dt = dt;
    frame.vorticity = settings.vorticity;
    frame.viscosity = settings.viscosity;
    frame.flow_speed = settings.flow_speed;
    frame.refill_s = settings.refill_s;
    frame.pressure_iters = settings.pressure_iters;
    frame.wind = wind;
    frame.impulses = impulses;
    frame.field_image = assets.field.id();
    frame.height_image = assets.height.id();
    frame.height_generation = cache.generation;

    // Update material uniform, visibility, and render layers.
    let sim_wrap = sim_win.wrap_origin().as_vec2() / SIM_SIZE as f32;
    let height_wrap = height_win.wrap_origin().as_vec2() / HEIGHT_SIZE as f32;
    let world_corner = sim_win.min_cell.as_dvec2() * sim_win.cell_m();
    let world_phase = Vec2::new(world_corner.x.rem_euclid(256.0) as f32, world_corner.y.rem_euclid(256.0) as f32);

    let params = GroundFogParams {
        window: Vec4::new(sim_corner.x, sim_corner.y, range_m, 1.0 / range_m),
        torus_uv: Vec4::new(sim_wrap.x, sim_wrap.y, height_wrap.x, height_wrap.y),
        shape: Vec4::new(settings.layers as f32, settings.height_m, settings.density, settings.soft_depth_m),
        look: Vec4::new(cache.elapsed, wind.x, wind.y, settings.light_scatter),
        tint: settings.tint.extend(0.0),
        world_phase: Vec4::new(world_phase.x, world_phase.y, settings.relief, settings.patchiness),
        scale: Vec4::new(settings.relief_scale, settings.patch_scale, 0.0, 0.0),
    };

    let (atmo_p, atmo_v) = match atmo_fog.as_deref() {
        Some(f) if f.params.w > 0.0 => (f.params, f.volume.clone()),
        _ => (Vec4::ZERO, assets.fallback_atmo_vol.clone()),
    };
    let atmo_m = atmo_med.as_deref().map_or_else(|| assets.fallback_atmo_med.clone(), |m| m.texels.clone());

    for (entity, mat_handle, mut vis, cur_layers) in &mut draws {
        *vis = Visibility::Visible;
        if cur_layers != cam_layers {
            match cam_layers {
                Some(layers) => {
                    commands.entity(entity).insert(layers.clone());
                }
                None => {
                    commands.entity(entity).remove::<RenderLayers>();
                }
            }
        }
        if let Some(mats) = materials.as_deref_mut()
            && let Some(mut mat) = mats.get_mut(&mat_handle.0)
        {
            mat.params = params;
            mat.atmo_params = atmo_p;
            mat.atmo_volume = atmo_v.clone();
            mat.atmo_medium = atmo_m.clone();
        }
    }
}

/// Encodes `128²` `[ground_y, solid]` pairs as IEEE-754 half-float `Rgba16Float` bytes (no extra crate).
fn pack_height_rgba16f(cells: &[[f32; 2]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(cells.len() * 8);
    for &[gy, solid] in cells {
        out.extend_from_slice(&f32_to_f16(gy).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(solid).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

/// Minimal round-to-nearest-even IEEE-754 binary32 -> binary16 conversion (exact for terrain heights & 0/1 masks).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | u16::from(frac != 0);
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | (rounded as u16)
    }
}
