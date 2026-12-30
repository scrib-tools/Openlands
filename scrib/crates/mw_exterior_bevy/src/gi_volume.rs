//! Where the dynamic probe GI volume / cascade rig goes (`openlands/docs/specs/gi.md` "Probe
//! volumes", `lighting-v2.md` Stage 3):
//! - Separate interiors (`Partition::Single`): one static grid fitted to the worldspace's content
//!   bounds (`ol_gi::fit_volume`), padded by a probe and within the probe budget.
//! - Streamed open-world exteriors (`Partition::Grid`, including seamless buildings like
//!   `level-hlaalu-house` and `level-gi-rooms`): 4 camera-following toroidal DDGI cascades
//!   (`ol_gi_bevy::GiCascades`) spawned/despawned live when `gi.cascades.enabled` toggles.
//! - Keeps `ol_gi_bevy::GiWorldOrigin` synced with the active `big_space::Grid` floating-origin
//!   cell so toroidal cascades never spuriously reset across origin rebases.
//! - Exterior RT scene coverage (Stage 3b):
//!   - Coarse terrain RT proxy (`ol_terrain_bevy::build_terrain_rt_proxy_mesh`) as a TLAS-only
//!     `RaytracingMesh3d` (no `Mesh3d`, never rasterized), snapped every 32 m around the camera.
//!   - Nearby static-scene (`ol_scene_bevy::SceneSpaces`) cell instances mirrored as TLAS-only
//!     `RaytracingMesh3d` entities (no `Mesh3d`) within cascade reach (`<= 140 m`, despawned
//!     beyond `160 m` or on cell unload).
//! - Bridges `ol_gi_bevy::GiReadiness` into `RevealHolds` (`GI_HOLD`).

use std::collections::HashMap;

use bevy::prelude::*;
use glam::{DVec2, DVec3};
use ol_coords::WorldPos;
use ol_gi_bevy::ol_gi::{fit_volume, GiSettings, VolumeBudget};
use ol_gi_bevy::{GiCascades, GiReadiness, GiRuntimeConfig, GiVolume, GiWorldOrigin, RaytracingMesh3d};
use ol_scene_bevy::{SceneSpaces, SceneTableAsset};
use ol_sky_bevy::RenderPathCamera;
use ol_terrain_bevy::{
    build_terrain_rt_proxy_mesh, terrain_rt_proxy_snap, TerrainHeightsMap, TERRAIN_RT_GRID_CELLS, TERRAIN_RT_SNAP_M,
    TERRAIN_RT_STEP_M,
};
use ol_world::{Partition, WorldspaceId};
use ol_world_bevy::big_space::prelude::Grid;
use ol_world_bevy::{to_grid, ActiveWorldspace, RevealHolds, Streaming, StreamingSystems, WorldspaceRegistry};

/// The reveal hold's name (the cap warning's `holds: gi`).
pub(crate) const GI_HOLD: &str = "gi";

/// Horizontal reach (m) within which resident static-scene cells are mirrored into the TLAS.
// tunables: const (covers cascade 3 ±128 m plus 12 m margin)
const STATIC_RT_ENTER_M: f64 = 140.0;
/// Hysteresis release distance (m) before despawning a cell's TLAS proxies.
// tunables: const (20 m hysteresis over STATIC_RT_ENTER_M)
const STATIC_RT_LEAVE_M: f64 = 160.0;

/// Adds the placement, floating-origin sync, exterior RT proxies, and reveal hold (call only
/// when `GiPlugin` is in the app).
pub(crate) fn build(app: &mut App) {
    app.init_resource::<GiPlacement>()
        .init_resource::<TerrainRtProxy>()
        .init_resource::<StaticSceneRtProxies>()
        .add_systems(
            Update,
            (
                place_gi_volume.after(StreamingSystems::Drive).before(StreamingSystems::Transition),
                sync_terrain_rt_proxy,
                sync_static_scene_rt_proxies,
                hold_reveal_for_gi,
            ),
        )
        // Must run in PostUpdate after big_space recentres and propagates transforms so
        // `GiWorldOrigin` and the extracted camera `GlobalTransform` always share the same cell
        // (prevents a 256 m phantom jump / double cascade wipe on every floating-origin rebase).
        .add_systems(PostUpdate, sync_gi_world_origin.after(TransformSystems::Propagate));
}

/// Keeps `GiWorldOrigin` in sync with the active worldspace's `big_space::Grid` floating-origin
/// cell corner in world metres so toroidal cascades stay locked to the world across origin rebases.
fn sync_gi_world_origin(
    active: Res<ActiveWorldspace>,
    registry: Res<WorldspaceRegistry>,
    grids: Query<&Grid>,
    mut origin: ResMut<GiWorldOrigin>,
) {
    let next = active
        .0
        .as_ref()
        .and_then(|ws| registry.get(ws))
        .and_then(|entry| grids.get(entry.root).ok())
        .map_or(DVec3::ZERO, |grid| {
            let c = grid.local_floating_origin().cell();
            DVec3::new(f64::from(c.x), f64::from(c.y), f64::from(c.z)) * f64::from(grid.cell_edge_length())
        });
    if origin.0 != next {
        origin.0 = next;
    }
}

/// Bridges the GI's readiness into the reveal gate (`ol_gi_bevy` does not depend on the
/// streaming crate).
fn hold_reveal_for_gi(readiness: Res<GiReadiness>, holds: Option<ResMut<RevealHolds>>) {
    let Some(mut holds) = holds else { return };
    if holds.is_pending(GI_HOLD) != readiness.pending {
        holds.set(GI_HOLD, readiness.pending);
    }
}

/// The cell's flat ambient (AMBI) kept inside a separate interior's fixed volume
/// (`GiVolume::ambient_scale`): owner 2026-11-05 kept 10 % so dark separate-interior corners
/// remain faintly legible rather than crushing to flat zero.
const INTERIOR_AMBIENT_SCALE: f32 = 0.1;

/// The worldspace the current decision is for, and its volume or cascade rig entity.
#[derive(Resource, Default)]
struct GiPlacement {
    worldspace: Option<WorldspaceId>,
    decided: bool,
    is_exterior: bool,
    volume: Option<Entity>,
}

/// The content bounds of a worldspace's index cells, in world meters: `None` while nothing
/// has bounds.
fn content_bounds(streaming: &Streaming, worldspace: &WorldspaceId) -> Option<(DVec3, DVec3)> {
    let directory = streaming.scheduler().directory(worldspace)?;
    let mut bounds: Option<(DVec3, DVec3)> = None;
    for cell in directory.cells.iter().filter(|c| !c.bounds.is_empty()) {
        let origin = directory.partition.cell_origin(cell.cell).to_f64();
        let (lo, hi) = (origin + cell.bounds.min.as_dvec3(), origin + cell.bounds.max.as_dvec3());
        bounds = Some(bounds.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
    }
    bounds
}

/// Follows the active worldspace: despawns a volume left in another one, fits and spawns the
/// interior's static volume, or spawns/despawns exterior toroidal cascades live with `gi.cascades.enabled`.
fn place_gi_volume(
    mut commands: Commands,
    mut state: ResMut<GiPlacement>,
    active: Res<ActiveWorldspace>,
    streaming: Res<Streaming>,
    registry: Res<WorldspaceRegistry>,
    config: Res<GiRuntimeConfig>,
) {
    if state.worldspace != active.0 {
        if let Some(old) = state.volume.take() {
            commands.entity(old).try_despawn();
        }
        state.worldspace.clone_from(&active.0);
        state.decided = false;
        state.is_exterior = false;
    }

    if state.decided && state.is_exterior {
        if config.cascades_enabled && state.volume.is_none() {
            let cascades = GiCascades {
                probes_per_frame: config.cascades_probes_per_frame,
                rays: config.cascades_rays,
                intensity: config.cascades_intensity,
                ambient_scale: config.cascades_ambient_scale,
                ..GiCascades::default()
            };
            let entity = commands.spawn((Name::new("gi cascades"), cascades)).id();
            state.volume = Some(entity);
            info!("gi: exterior toroidal cascades enabled");
        } else if !config.cascades_enabled
            && let Some(old) = state.volume.take()
        {
            commands.entity(old).try_despawn();
            info!("gi: exterior toroidal cascades disabled");
        }
        return;
    }

    if state.decided {
        return;
    }
    let Some(worldspace) = state.worldspace.clone() else { return };
    let Some(directory) = streaming.scheduler().directory(&worldspace) else { return };
    if directory.partition != Partition::Single {
        state.decided = true;
        state.is_exterior = true;
        if config.cascades_enabled {
            let cascades = GiCascades {
                probes_per_frame: config.cascades_probes_per_frame,
                rays: config.cascades_rays,
                intensity: config.cascades_intensity,
                ambient_scale: config.cascades_ambient_scale,
                ..GiCascades::default()
            };
            let entity = commands.spawn((Name::new("gi cascades"), cascades)).id();
            state.volume = Some(entity);
            info!("gi: exterior toroidal cascades spawned (worldspace {worldspace})");
        } else {
            info!("gi: exterior cascades off (gi.cascades.enabled=false)");
        }
        return;
    }
    let Some(root) = registry.get(&worldspace).map(|e| e.root) else { return };
    state.decided = true;
    let Some((lo, hi)) = content_bounds(&streaming, &worldspace) else {
        info!("gi: no volume (worldspace {worldspace} has no content bounds)");
        return;
    };
    #[allow(clippy::cast_possible_truncation)]
    let Some(fit) = fit_volume(Vec3::ZERO, (hi - lo).as_vec3(), VolumeBudget::default()) else { return };
    let (cell, transform) = to_grid(WorldPos::from_f64(lo + fit.centre.as_dvec3()));
    let settings = fit.settings(GiSettings::default());
    let extent = hi - lo;
    info!(
        "gi: volume {}x{}x{} probes at {} m (worldspace {worldspace}; bounds {:.1} x {:.1} x {:.1} m)",
        fit.dims.x, fit.dims.y, fit.dims.z, fit.spacing, extent.x, extent.y, extent.z
    );
    let volume = commands
        .spawn((
            Name::new("gi volume"),
            GiVolume { settings, ambient_scale: INTERIOR_AMBIENT_SCALE, ..GiVolume::default() },
            cell,
            transform,
            ChildOf(root),
        ))
        .id();
    state.volume = Some(volume);
}

/// Active coarse terrain RT proxy entity and its last snapped world XZ centre.
#[derive(Resource, Default)]
struct TerrainRtProxy {
    worldspace: Option<WorldspaceId>,
    snapped_xz: Option<DVec2>,
    entity: Option<Entity>,
    material: Option<Handle<StandardMaterial>>,
}

/// Maintains one TLAS-only coarse terrain proxy mesh (`RaytracingMesh3d`, no `Mesh3d`) around the
/// camera while exterior cascades are active, snapped every [`TERRAIN_RT_SNAP_M`] m.
#[allow(clippy::too_many_arguments)]
fn sync_terrain_rt_proxy(
    mut commands: Commands,
    mut proxy: ResMut<TerrainRtProxy>,
    active: Res<ActiveWorldspace>,
    origin: Res<GiWorldOrigin>,
    cascades: Query<(), With<GiCascades>>,
    cameras: Query<&GlobalTransform, With<RenderPathCamera>>,
    heights_map: Option<Res<TerrainHeightsMap>>,
    registry: Res<WorldspaceRegistry>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    mut materials: Option<ResMut<Assets<StandardMaterial>>>,
) {
    let want_ws = (!cascades.is_empty()).then(|| active.0.clone()).flatten();
    if want_ws != proxy.worldspace {
        if let Some(old) = proxy.entity.take() {
            commands.entity(old).try_despawn();
        }
        proxy.snapped_xz = None;
        proxy.worldspace = want_ws;
    }
    let Some(ws) = proxy.worldspace.clone() else { return };
    let (Some(heights_map), Some(meshes), Some(materials)) = (heights_map, meshes.as_deref_mut(), materials.as_deref_mut()) else {
        return;
    };
    let Some(heights) = heights_map.0.get(&ws) else { return };
    let Some(root) = registry.get(&ws).map(|e| e.root) else { return };
    let Some(cam_tf) = cameras.iter().next() else { return };

    let cam_world = origin.0 + cam_tf.translation().as_dvec3();
    let snapped = terrain_rt_proxy_snap(DVec2::new(cam_world.x, cam_world.z), TERRAIN_RT_SNAP_M);
    if proxy.snapped_xz == Some(snapped) && proxy.entity.is_some() {
        return;
    }
    let Some(mesh) = build_terrain_rt_proxy_mesh(heights, snapped, TERRAIN_RT_GRID_CELLS, TERRAIN_RT_STEP_M) else {
        return;
    };
    let mesh_handle = meshes.add(mesh);
    let mat_handle = proxy
        .material
        .get_or_insert_with(|| {
            materials.add(StandardMaterial {
                // Matte earth albedo (~0.18 linear) for realistic sunlit ground bounce into eaves & rooms.
                base_color: Color::linear_rgb(0.18, 0.16, 0.13),
                perceptual_roughness: 0.95,
                metallic: 0.0,
                ..StandardMaterial::default()
            })
        })
        .clone();

    if let Some(old) = proxy.entity.take() {
        commands.entity(old).try_despawn();
    }
    let (cell, transform) = to_grid(WorldPos::from_f64(DVec3::new(snapped.x, 0.0, snapped.y)));
    let entity = commands
        .spawn((
            Name::new("gi terrain rt proxy"),
            RaytracingMesh3d(mesh_handle),
            MeshMaterial3d(mat_handle),
            cell,
            transform,
            ChildOf(root),
        ))
        .id();
    proxy.entity = Some(entity);
    proxy.snapped_xz = Some(snapped);
}

/// TLAS-only proxy entities mirrored per resident static-scene cell while exterior cascades run.
#[derive(Resource, Default)]
struct StaticSceneRtProxies {
    worldspace: Option<WorldspaceId>,
    cells: HashMap<IVec3, Vec<Entity>>,
}

/// Mirrors nearby resident static-scene (`ol_scene_bevy::SceneSpaces`) placements into Solari's
/// TLAS as lightweight `RaytracingMesh3d + MeshMaterial3d` entities (no `Mesh3d`, never rasterized)
/// when exterior cascades are active. Despawns them when cells stream out, leave cascade reach, or
/// cascades turn off.
#[allow(clippy::too_many_arguments)]
fn sync_static_scene_rt_proxies(
    mut commands: Commands,
    mut proxies: ResMut<StaticSceneRtProxies>,
    active: Res<ActiveWorldspace>,
    origin: Res<GiWorldOrigin>,
    cascades: Query<(), With<GiCascades>>,
    cameras: Query<&GlobalTransform, With<RenderPathCamera>>,
    spaces: Option<Res<SceneSpaces>>,
    tables: Option<Res<Assets<SceneTableAsset>>>,
    streaming: Res<Streaming>,
    registry: Res<WorldspaceRegistry>,
) {
    let want_ws = (!cascades.is_empty()).then(|| active.0.clone()).flatten();
    if want_ws != proxies.worldspace {
        for entities in proxies.cells.drain().map(|(_, e)| e) {
            for entity in entities {
                commands.entity(entity).try_despawn();
            }
        }
        proxies.worldspace = want_ws;
    }
    let Some(ws) = proxies.worldspace.clone() else { return };
    let (Some(spaces), Some(tables)) = (spaces, tables) else { return };
    let Some(space) = spaces.0.get(&ws) else { return };
    let Some(directory) = streaming.scheduler().directory(&ws) else { return };
    let Some(root) = registry.get(&ws).map(|e| e.root) else { return };
    let Some(cam_tf) = cameras.iter().next() else { return };

    let cam_world = origin.0 + cam_tf.translation().as_dvec3();
    let cam_xz = DVec2::new(cam_world.x, cam_world.z);
    let cell_size = match directory.partition {
        Partition::Grid { .. } => directory.partition.cell_origin(IVec3::X).to_f64().x,
        Partition::Single => return,
    };
    let cell_half = cell_size * 0.5;

    // Despawn cells that streamed out or moved beyond hysteresis leave distance.
    let stale: Vec<IVec3> = proxies
        .cells
        .keys()
        .copied()
        .filter(|&cell| {
            if space.space.resident(cell).is_none() || !space.tables.contains_key(&cell) {
                return true;
            }
            let c = directory.partition.cell_origin(cell).to_f64();
            let centre = DVec2::new(c.x + cell_half, c.z + cell_half);
            centre.distance(cam_xz) > STATIC_RT_LEAVE_M + cell_half
        })
        .collect();
    for cell in stale {
        if let Some(entities) = proxies.cells.remove(&cell) {
            for entity in entities {
                commands.entity(entity).try_despawn();
            }
        }
    }

    // Spawn TLAS-only proxies for resident nearby cells not yet mirrored.
    for (cell, residency) in space.space.cells() {
        if proxies.cells.contains_key(&cell) {
            continue;
        }
        let cell_origin = directory.partition.cell_origin(cell).to_f64();
        let centre = DVec2::new(cell_origin.x + cell_half, cell_origin.z + cell_half);
        if centre.distance(cam_xz) > STATIC_RT_ENTER_M + cell_half {
            continue;
        }
        let Some(table_handle) = space.tables.get(&cell) else { continue };
        let Some(table_asset) = tables.get(table_handle) else { continue };
        let Ok(view) = table_asset.view() else { continue };

        let mut spawned = Vec::new();
        for inst in view.instances() {
            let Some(&slot) = residency.chain_slots.get(inst.chain as usize) else { continue };
            let Some(chain) = space.chain(slot) else { continue };
            let (Some(rt_mesh), Some(mat)) = (chain.ray_tracing.as_ref(), chain.material.as_ref()) else {
                continue;
            };
            let affine = inst.affine();
            let (inst_scale, rotation, local_t) = affine.to_scale_rotation_translation();
            let world_pos = WorldPos::from_f64(cell_origin + local_t.as_dvec3());
            let (grid_cell, mut transform) = to_grid(world_pos);
            transform.rotation = rotation;
            transform.scale = inst_scale;
            let entity = commands
                .spawn((
                    RaytracingMesh3d(rt_mesh.clone()),
                    MeshMaterial3d(mat.clone()),
                    grid_cell,
                    transform,
                    ChildOf(root),
                ))
                .id();
            spawned.push(entity);
        }
        if !spawned.is_empty() {
            proxies.cells.insert(cell, spawned);
        }
    }
}
