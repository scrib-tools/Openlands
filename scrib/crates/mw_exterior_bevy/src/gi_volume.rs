//! Where the dynamic probe GI volume / cascade rig goes (`openlands/docs/specs/gi.md` "Probe
//! volumes", `lighting-v2.md` Stage 3):
//! - Separate interiors (`Partition::Single`): one static grid fitted to the worldspace's content
//!   bounds (`ol_gi::fit_volume`), padded by a probe and within the probe budget.
//! - Streamed open-world exteriors (`Partition::Grid`, including seamless buildings like
//!   `level-hlaalu-house` and `level-gi-rooms`): 4 camera-following toroidal DDGI cascades
//!   (`ol_gi_bevy::GiCascades`) spawned/despawned live when `gi.cascades.enabled` toggles.
//! - Keeps `ol_gi_bevy::GiWorldOrigin` synced with the active `big_space::Grid` floating-origin
//!   cell so toroidal cascades never spuriously reset across origin rebases.
//! - Bridges `ol_gi_bevy::GiReadiness` into `RevealHolds` (`GI_HOLD`).

use bevy::prelude::*;
use glam::DVec3;
use ol_coords::WorldPos;
use ol_gi_bevy::ol_gi::{fit_volume, GiSettings, VolumeBudget};
use ol_gi_bevy::{GiCascades, GiReadiness, GiRuntimeConfig, GiVolume, GiWorldOrigin};
use ol_world::{Partition, WorldspaceId};
use ol_world_bevy::big_space::prelude::Grid;
use ol_world_bevy::{to_grid, ActiveWorldspace, RevealHolds, Streaming, StreamingSystems, WorldspaceRegistry};

/// The reveal hold's name (the cap warning's `holds: gi`).
pub(crate) const GI_HOLD: &str = "gi";

/// Adds the placement, floating-origin sync, and reveal hold (call only when `GiPlugin` is in the app).
pub(crate) fn build(app: &mut App) {
    app.init_resource::<GiPlacement>().add_systems(
        Update,
        (
            sync_gi_world_origin,
            place_gi_volume.after(StreamingSystems::Drive).before(StreamingSystems::Transition),
            hold_reveal_for_gi,
        ),
    );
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

/// The cell's flat ambient (AMBI) kept inside an interior's volume (`GiVolume::ambient_scale`).
const INTERIOR_AMBIENT_SCALE: f32 = 0.1;

/// The worldspace the current decision is for, and its volume or cascade rig entity.
#[derive(Resource, Default)]
struct GiPlacement {
    worldspace: Option<WorldspaceId>,
    /// The worldspace was decided (a volume spawned, or exterior cascade state synced).
    decided: bool,
    /// True when the active worldspace is a streamed exterior (`Partition::Grid`).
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

    // Live toggle for exterior toroidal cascades once the worldspace partition is known.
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
    // Fitted relative to the bounds' corner: exact in f32 whatever the worldspace's origin.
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
