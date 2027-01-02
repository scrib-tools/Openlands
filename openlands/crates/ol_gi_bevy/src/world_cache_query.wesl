// Spatial-hash world-space radiance cache query/allocation (docs/specs/gi-final-gather.md).
// Shared by `gather_trace.wesl` and `world_cache_update.wesl` on `@group(2)`.
// Adapted from vendored Bevy Solari `world_cache_query.wesl` (MIT/Apache-2.0) with:
// - big_space 256 m floating-origin hash invariance (`local_q + origin_cell * (1 << (10 - lod_u))`),
// - `lod_u` mixed into both key and checksum to prevent cross-LOD collisions,
// - unjittered surface position stored in `geometry_data` so thin-wall hits never push rays outside.

import super::world_cache_types::{
    WorldCache, WorldCacheUniforms,
    WORLD_CACHE_SIZE, WORLD_CACHE_EMPTY_CELL, WORLD_CACHE_MAX_SEARCH_STEPS, WORLD_CACHE_MAX_LOD,
    wc_pcg_hash, wc_rand_f, wc_rand_vec2f,
};

@group(2) @binding(0) var<storage, read_write> world_cache: WorldCache;
@group(2) @binding(1) var<uniform> wc: WorldCacheUniforms;

fn wc_iqint_hash(input: u32) -> u32 {
    let n = (input << 13u) ^ input;
    return n * (n * n * 15731u + 789221u) + 1376312589u;
}

fn wc_wrap_key(key: u32) -> u32 {
    return key & (WORLD_CACHE_SIZE - 1u);
}

fn wc_lod(world_position: vec3<f32>, view_position: vec3<f32>, rng: ptr<function, u32>) -> u32 {
    // Snap LOD anchor to a 4 m world-invariant lattice (`256 m / 4 m = 64`) so walking smoothly
    // within 4 m does not continuously churn secondary hits across LOD buckets.
    let snapped_local = floor(view_position * 0.25 + 0.5) * 4.0;
    let camera_distance = distance(snapped_local, world_position) / max(wc.camera_lod.w, 1e-3);
    let lod_f = log2(1.0 + camera_distance);
    let lod_fract = fract(lod_f);
    let lod = u32(floor(lod_f)) + select(0u, 1u, wc_rand_f(rng) < lod_fract * lod_fract * lod_fract);
    return min(lod, WORLD_CACHE_MAX_LOD);
}

fn wc_compute_key(world_q: vec3<u32>, normal_q: vec3<u32>, lod_u: u32) -> u32 {
    var key = wc_pcg_hash(world_q.x);
    key = wc_pcg_hash(key + world_q.y);
    key = wc_pcg_hash(key + world_q.z);
    key = wc_pcg_hash(key + normal_q.x);
    key = wc_pcg_hash(key + normal_q.y);
    key = wc_pcg_hash(key + normal_q.z);
    key = wc_pcg_hash(key + lod_u);
    return wc_wrap_key(key);
}

fn wc_compute_checksum(world_q: vec3<u32>, normal_q: vec3<u32>, lod_u: u32) -> u32 {
    var key = wc_iqint_hash(world_q.x);
    key = wc_iqint_hash(key + world_q.y);
    key = wc_iqint_hash(key + world_q.z);
    key = wc_iqint_hash(key + normal_q.x);
    key = wc_iqint_hash(key + normal_q.y);
    key = wc_iqint_hash(key + normal_q.z);
    key = wc_iqint_hash(key + lod_u);
    return max(key, 1u);
}

// Returns cached unexposed `irradiance / pi` in `.rgb` and accumulated sample count in `.a`
// (`0.0` on miss/allocation), allocating a cell on miss.
fn query_world_cache_full(
    world_position_in: vec3<f32>,
    world_normal_in: vec3<f32>,
    view_position: vec3<f32>,
    cell_lifetime: u32,
    atomic_max_life: bool,
    rng: ptr<function, u32>,
) -> vec4<f32> {
    if dot(world_normal_in, world_normal_in) < 1e-8 {
        return vec4(0.0);
    }
    let world_normal = normalize(world_normal_in);
    let base_cell_size = wc.origin_shift_cell.w;
    let lod0 = wc_lod(world_position_in, view_position, rng);
    let cell_size0 = base_cell_size * f32(1u << lod0);

    // Tangent-plane lookup jitter smooths grid transitions; `geometry_data` still records the
    // unjittered hit point so shadow/GI rays never spawn across thin walls.
    let up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(world_normal.y) > 0.9);
    let t_ax = normalize(cross(up, world_normal));
    let b_ax = cross(world_normal, t_ax);
    let jitter = (wc_rand_vec2f(rng) * 2.0 - 1.0) * cell_size0 * 0.5;
    let lookup_pos = world_position_in + jitter.x * t_ax + jitter.y * b_ax;

    let lod_u = wc_lod(lookup_pos, view_position, rng);
    let cell_size = base_cell_size * f32(1u << lod_u);
    let cells_per_grid = 1i << (WORLD_CACHE_MAX_LOD - lod_u);
    let local_q = vec3<i32>(floor(lookup_pos / cell_size + 0.0001));
    let world_q = bitcast<vec3<u32>>(local_q + wc.origin_cell.xyz * cells_per_grid);
    let normal_q = bitcast<vec3<u32>>(vec3<i32>(round(world_normal * 2.0)));

    var key = wc_compute_key(world_q, normal_q, lod_u);
    let checksum = wc_compute_checksum(world_q, normal_q, lod_u);

    for (var i = 0u; i < WORLD_CACHE_MAX_SEARCH_STEPS; i++) {
        let cas = atomicCompareExchangeWeak(&world_cache.checksums[key], WORLD_CACHE_EMPTY_CELL, checksum);
        let existing_checksum = cas.old_value;

        if existing_checksum == checksum || existing_checksum == WORLD_CACHE_EMPTY_CELL {
            if atomic_max_life {
                atomicMax(&world_cache.life[key], cell_lifetime);
            } else {
                atomicStore(&world_cache.life[key], cell_lifetime);
            }
        }

        if existing_checksum == checksum {
            return world_cache.radiance[key];
        } else if existing_checksum == WORLD_CACHE_EMPTY_CELL && cas.exchanged {
            world_cache.geometry_data[key].world_position = world_position_in;
            world_cache.geometry_data[key].world_normal = world_normal;
            return vec4(0.0);
        } else {
            key = wc_wrap_key(key + 1u);
        }
    }

    return vec4(0.0);
}

fn query_world_cache(
    world_position_in: vec3<f32>,
    world_normal_in: vec3<f32>,
    view_position: vec3<f32>,
    cell_lifetime: u32,
    atomic_max_life: bool,
    rng: ptr<function, u32>,
) -> vec3<f32> {
    return query_world_cache_full(
        world_position_in,
        world_normal_in,
        view_position,
        cell_lifetime,
        atomic_max_life,
        rng,
    ).rgb;
}
