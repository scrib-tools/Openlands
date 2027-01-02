// Conservative 2D tile depth pre-pass for froxel injection (`FLAG_DEPTH_CLAMP`,
// weather/fog.md): computes the 3×3-dilated tile furthest solid distance
// `tile_max_d` once per (x, y) froxel column instead of scanning the 11×11
// `scene_depth` footprint inside every one of the 64 Z-slices in `froxel_inject`.

import super::froxel_common::{Froxels, FLAG_DEPTH_CLAMP, froxel_ray};

@group(0) @binding(0) var<uniform> fx: Froxels;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var tile_max_depth: texture_storage_2d<r32float, write>;

const TILE: u32 = 8u; // tunables: const (layout: output tiles per workgroup axis)
const RING: u32 = 10u; // tunables: const (layout: 8x8 tile block + 1-tile dilation apron)
const LANES: u32 = 4u; // tunables: const (layout: cooperative coalesced x-lanes per tile)
var<workgroup> partial_z: array<f32, 400>;
var<workgroup> tile_z: array<f32, 100>;

fn tile_furthest_z_lane(tile: vec2<u32>, size: vec2<u32>, lane: u32) -> f32 {
    if (fx.flags & FLAG_DEPTH_CLAMP) == 0u || fx.depth_size_packed == 0u {
        return 0.0;
    }
    let vp = vec2<f32>(f32(fx.depth_size_packed & 0xFFFFu), f32(fx.depth_size_packed >> 16u));
    let dims = vec2<i32>(textureDimensions(scene_depth));
    let last = min(vec2<i32>(vp), dims) - 1;
    let px = vp / vec2<f32>(size);
    let t = vec2<f32>(tile);
    let lo = clamp(vec2<i32>(floor(t * px)), vec2(0), last);
    let hi = clamp(vec2<i32>(ceil((t + 1.0) * px)) - 1, lo, last);
    var z = 1.0;
    let x0 = lo.x + i32(lane);
    if x0 <= hi.x {
        for (var y = lo.y; y <= hi.y && z > 0.0; y += 1) {
            for (var x = x0; x <= hi.x; x += i32(LANES)) {
                z = min(z, textureLoad(scene_depth, vec2(x, y), 0));
            }
        }
    }
    return z;
}

@compute @workgroup_size(256, 1, 1)
fn depth(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    let size = vec2<u32>(fx.size.xy);
    let lim = vec2<i32>(size) - 1;
    let origin = vec2<i32>(group.xy * TILE) - 1;
    let lane = index & (LANES - 1u);
    for (var t = index >> 2u; t < RING * RING; t += 64u) {
        let offset = vec2<i32>(i32(t % RING), i32(t / RING));
        let tile = vec2<u32>(clamp(origin + offset, vec2(0), lim));
        partial_z[t * LANES + lane] = tile_furthest_z_lane(tile, size, lane);
    }
    workgroupBarrier();

    if index < RING * RING {
        let base = index * LANES;
        tile_z[index] = min(
            min(partial_z[base], partial_z[base + 1u]),
            min(partial_z[base + 2u], partial_z[base + 3u]),
        );
    }
    workgroupBarrier();

    if index >= TILE * TILE {
        return;
    }
    let lx = index & (TILE - 1u);
    let ly = index >> 3u;
    let id = group.xy * TILE + vec2(lx, ly);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    var z_min = 1.0;
    for (var dy = 0u; dy < 3u; dy += 1u) {
        for (var dx = 0u; dx < 3u; dx += 1u) {
            z_min = min(z_min, tile_z[(ly + dy) * RING + lx + dx]);
        }
    }
    var max_d = fx.far;
    if (fx.flags & FLAG_DEPTH_CLAMP) != 0u && z_min > 0.0 {
        let rd_c = froxel_ray(fx, (vec2<f32>(id) + 0.5) / fx.size.xy);
        max_d = min((fx.depth_near / z_min) / max(dot(rd_c, fx.forward), 0.1), fx.far);
    }
    textureStore(tile_max_depth, vec2<i32>(id), vec4(max_d, 0.0, 0.0, 0.0));
}
