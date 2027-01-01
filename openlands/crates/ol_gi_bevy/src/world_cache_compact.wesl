// Spatial-hash world-space radiance cache decay & prefix-sum compaction (docs/specs/gi-final-gather.md).
// Adapted from vendored Bevy Solari `world_cache_compact.wesl` (MIT/Apache-2.0) with:
// - 256-block prefix-sum bounds (`WORLD_CACHE_BLOCKS`), fixing hardcoded 1023u,
// - floating-origin render-space position shift in `decay_world_cache` for surviving cells.

import super::world_cache_types::{
    WorldCache, WorldCacheUniforms,
    WORLD_CACHE_BLOCKS, WORLD_CACHE_EMPTY_CELL,
};

@group(0) @binding(0) var<storage, read_write> world_cache: WorldCache;
@group(0) @binding(1) var<uniform> wc: WorldCacheUniforms;
@group(0) @binding(2) var<storage, read_write> world_cache_active_cells_dispatch: vec3<u32>;

var<workgroup> w1: array<u32, 1024u>;
var<workgroup> w2: array<u32, 1024u>;

@compute @workgroup_size(1024, 1, 1)
fn decay_world_cache(@builtin(global_invocation_id) global_id: vec3<u32>) {
    var life = atomicLoad(&world_cache.life[global_id.x]);
    if life > 0u {
        life -= 1u;
        atomicStore(&world_cache.life[global_id.x], life);

        if life == 0u {
            atomicStore(&world_cache.checksums[global_id.x], WORLD_CACHE_EMPTY_CELL);
            world_cache.radiance[global_id.x] = vec4(0.0);
            world_cache.luminance_deltas[global_id.x] = 0.0;
        } else {
            if wc.state.y != 0u {
                // Lighting jump: keep cell geometry alive and drop stale radiance immediately.
                world_cache.radiance[global_id.x] = vec4(0.0);
                world_cache.luminance_deltas[global_id.x] = 0.0;
            }
            if any(wc.origin_shift_cell.xyz != vec3(0.0)) {
                world_cache.geometry_data[global_id.x].world_position += wc.origin_shift_cell.xyz;
            }
        }
    }
}

@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_single_block(
    @builtin(global_invocation_id) cell_id: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    if t == 0u {
        w1[0u] = 0u;
    } else {
        w1[t] = u32(atomicLoad(&world_cache.life[cell_id.x - 1u]) != 0u);
    }
    workgroupBarrier();
    if t < 1u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 1u]; } workgroupBarrier();
    if t < 2u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 2u]; } workgroupBarrier();
    if t < 4u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 4u]; } workgroupBarrier();
    if t < 8u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 8u]; } workgroupBarrier();
    if t < 16u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 16u]; } workgroupBarrier();
    if t < 32u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 32u]; } workgroupBarrier();
    if t < 64u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 64u]; } workgroupBarrier();
    if t < 128u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 128u]; } workgroupBarrier();
    if t < 256u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 256u]; } workgroupBarrier();
    if t < 512u { world_cache.a[cell_id.x] = w2[t]; } else { world_cache.a[cell_id.x] = w2[t] + w2[t - 512u]; }
}

@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_blocks(@builtin(local_invocation_index) t: u32) {
    if t == 0u || t >= WORLD_CACHE_BLOCKS {
        w1[t] = 0u;
    } else {
        w1[t] = world_cache.a[t * 1024u - 1u] + u32(atomicLoad(&world_cache.life[t * 1024u - 1u]) != 0u);
    }
    workgroupBarrier();
    if t < 1u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 1u]; } workgroupBarrier();
    if t < 2u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 2u]; } workgroupBarrier();
    if t < 4u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 4u]; } workgroupBarrier();
    if t < 8u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 8u]; } workgroupBarrier();
    if t < 16u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 16u]; } workgroupBarrier();
    if t < 32u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 32u]; } workgroupBarrier();
    if t < 64u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 64u]; } workgroupBarrier();
    if t < 128u { w1[t] = w2[t]; } else { w1[t] = w2[t] + w2[t - 128u]; } workgroupBarrier();
    if t < 256u { w2[t] = w1[t]; } else { w2[t] = w1[t] + w1[t - 256u]; } workgroupBarrier();
    if t < WORLD_CACHE_BLOCKS {
        if t < 512u { world_cache.b[t] = w2[t]; } else { world_cache.b[t] = w2[t] + w2[t - 512u]; }
    }
}

@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_write_active_cells(
    @builtin(global_invocation_id) cell_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    let compacted_index = world_cache.a[cell_id.x] + world_cache.b[workgroup_id.x];
    let cell_active = atomicLoad(&world_cache.life[cell_id.x]) != 0u;

    if cell_active {
        world_cache.active_cell_indices[compacted_index] = cell_id.x;
    }

    if thread_index == 1023u && workgroup_id.x == (WORLD_CACHE_BLOCKS - 1u) {
        let active_cell_count = compacted_index + u32(cell_active);
        world_cache.active_cells_count = active_cell_count;
        world_cache_active_cells_dispatch = vec3((active_cell_count + 63u) / 64u, 1u, 1u);
    }
}
