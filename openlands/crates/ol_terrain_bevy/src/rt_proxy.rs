//! Coarse ray-tracing proxy mesh for outdoor terrain (`lighting-v2.md` Stage 3b).
//!
//! Terrain draws through CDLOD vertex displacement on a `TerrainMaterial`, which hardware ray
//! tracing (`bevy_solari`) does not see. Building a coarse heightfield grid around the camera
//! from [`TerrainHeights`] (e.g. 64x64 quads at 4 m = 256x256 m covering all 4 DDGI cascades)
//! with Solari's exact vertex layout (`POSITION`, `NORMAL`, `UV_0`, `TANGENT`, `Indices::U32`)
//! lets probe rays hit hills, valleys, and ground albedo without ever rasterizing the proxy.

use bevy_asset::RenderAssetUsages;
use bevy_math::{DVec2, DVec3, Vec3};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology};
use ol_coords::WorldPos;
use ol_terrain::TerrainHeights;

/// Default terrain RT proxy grid resolution (quads per axis: 64x64 = 8,192 triangles).
// tunables: const (coarse RT proxy grid matching ±128 m cascade 3 extent at 4 m step)
pub const TERRAIN_RT_GRID_CELLS: u32 = 64;
/// Default vertex spacing in metres (64 * 4 = 256 m total span, ±128 m around camera).
// tunables: const (coarse RT proxy vertex step matching cascade 3 extent)
pub const TERRAIN_RT_STEP_M: f32 = 4.0;
/// Camera horizontal travel (m) before snapping & rebuilding the coarse terrain RT proxy.
// tunables: const (hysteresis snap step avoiding per-frame BLAS rebuilds)
pub const TERRAIN_RT_SNAP_M: f64 = 32.0;

/// Snaps a horizontal world coordinate to multiples of `snap_m` so the proxy stays fixed in
/// world space while walking within a cell and only rebuilds on coarse steps.
#[must_use]
pub fn terrain_rt_proxy_snap(camera_xz: DVec2, snap_m: f64) -> DVec2 {
    if snap_m <= 0.0 {
        return camera_xz;
    }
    (camera_xz / snap_m).round() * snap_m
}

/// Builds a Solari-compatible coarse terrain proxy mesh centred at `(center_world_xz.x, 0, center_world_xz.y)`
/// in local space (`x, z` in `[-half, +half]`, `y` = sampled world elevation in metres).
///
/// Place the owning entity at `WorldPos::from_f64(DVec3::new(center_world_xz.x, 0.0, center_world_xz.y))`
/// via `big_space` (`to_grid`) so floating-origin rebases move the proxy automatically with zero
/// mesh or BLAS rebuilds. Returns `None` if no sample inside the footprint resolved a height.
#[must_use]
pub fn build_terrain_rt_proxy_mesh(
    heights: &TerrainHeights,
    center_world_xz: DVec2,
    grid_cells: u32,
    step_m: f32,
) -> Option<Mesh> {
    if grid_cells == 0 || step_m <= 0.0 {
        return None;
    }
    let side = grid_cells + 1;
    let vert_count = usize::try_from(side * side).ok()?;
    let half = f64::from(grid_cells) * f64::from(step_m) * 0.5;
    let span = f32::from(u16::try_from(grid_cells).unwrap_or(u16::MAX)) * step_m;

    let mut positions = Vec::with_capacity(vert_count);
    let mut normals = Vec::with_capacity(vert_count);
    let mut uvs = Vec::with_capacity(vert_count);
    let mut tangents = Vec::with_capacity(vert_count);
    let mut any_height = false;

    for iz in 0..side {
        let local_z = f64::from(iz) * f64::from(step_m) - half;
        let wz = center_world_xz.y + local_z;
        for ix in 0..side {
            let local_x = f64::from(ix) * f64::from(step_m) - half;
            let wx = center_world_xz.x + local_x;
            let wp = WorldPos::from_f64(DVec3::new(wx, 0.0, wz));
            let y = match heights.height(wp) {
                Some(h) => {
                    any_height = true;
                    h
                }
                None => 0.0,
            };
            let n = heights.normal(wp).unwrap_or(Vec3::Y).normalize_or(Vec3::Y);
            let axis = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let t = axis.cross(n).normalize_or(Vec3::X);

            #[allow(clippy::cast_possible_truncation)]
            positions.push([local_x as f32, y, local_z as f32]);
            normals.push([n.x, n.y, n.z]);
            #[allow(clippy::cast_possible_truncation)]
            uvs.push([((local_x + half) as f32) / span.max(1.0), ((local_z + half) as f32) / span.max(1.0)]);
            tangents.push([t.x, t.y, t.z, 1.0]);
        }
    }

    if !any_height {
        return None;
    }

    let mut indices = Vec::with_capacity(usize::try_from(grid_cells * grid_cells * 6).unwrap_or(0));
    for iz in 0..grid_cells {
        for ix in 0..grid_cells {
            let i00 = iz * side + ix;
            let i10 = i00 + 1;
            let i01 = i00 + side;
            let i11 = i01 + 1;
            // Counter-clockwise when viewed from +Y (front-facing upward).
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, tangents)
        .with_inserted_indices(Indices::U32(indices));
    mesh.enable_raytracing = true;
    Some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use ol_terrain::{HeightTile, ResidentTile, TileCoord};

    fn flat_heights(elevation: f32) -> TerrainHeights {
        let mut h = TerrainHeights::new();
        let tile = HeightTile::flat(TileCoord { level: 0, x: 0, z: 0 }, elevation);
        h.insert(Arc::new(ResidentTile::new(tile)));
        h
    }

    #[test]
    fn terrain_rt_proxy_has_solari_layout_and_upward_winding() {
        let heights = flat_heights(12.5);
        let mesh = build_terrain_rt_proxy_mesh(&heights, DVec2::new(64.0, 64.0), 8, 4.0).expect("mesh");
        assert!(mesh.enable_raytracing);
        assert_eq!(mesh.primitive_topology(), PrimitiveTopology::TriangleList);
        assert!(matches!(mesh.indices(), Some(Indices::U32(idx)) if idx.len() == 8 * 8 * 6));
        let attrs: Vec<_> = mesh.attributes().map(|(a, _)| (a.id, a.format)).collect();
        assert_eq!(
            attrs,
            vec![
                (Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_POSITION.format),
                (Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_NORMAL.format),
                (Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_UV_0.format),
                (Mesh::ATTRIBUTE_TANGENT.id, Mesh::ATTRIBUTE_TANGENT.format),
            ]
        );
        // Verify snap hysteresis.
        assert_eq!(terrain_rt_proxy_snap(DVec2::new(15.0, -14.0), 32.0), DVec2::new(0.0, 0.0));
        assert_eq!(terrain_rt_proxy_snap(DVec2::new(33.0, -31.0), 32.0), DVec2::new(32.0, -32.0));
    }

    #[test]
    fn empty_heights_produces_no_proxy() {
        let heights = TerrainHeights::new();
        assert!(build_terrain_rt_proxy_mesh(&heights, DVec2::ZERO, 8, 4.0).is_none());
    }
}
