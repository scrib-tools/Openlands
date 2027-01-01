// Spatial-hash world-space radiance cache types and constants (docs/specs/gi-final-gather.md).
// Adapted from vendored Bevy Solari `world_cache_{query,update,compact}.wesl` (MIT/Apache-2.0)
// with 2^18 entries (256 blocks), big_space 256 m floating-origin invariance, and unexposed
// irradiance / pi storage clamped safely against NaN/Inf.

// tunables: const (hash table capacity: 2^18 entries, ~21 MiB)
const WORLD_CACHE_SIZE: u32 = 262144u;
// tunables: const (compaction workgroup count: WORLD_CACHE_SIZE / 1024)
const WORLD_CACHE_BLOCKS: u32 = 256u;
// tunables: const (sentinel checksum for an empty hash slot)
const WORLD_CACHE_EMPTY_CELL: u32 = 0u;
// tunables: const (frames an unqueried cell survives before eviction; 30 fits 1/3-res gather cadence)
const WORLD_CACHE_CELL_LIFETIME: u32 = 30u;
// tunables: const (linear-probe search steps on hash collision; Solari default)
const WORLD_CACHE_MAX_SEARCH_STEPS: u32 = 3u;
// tunables: const (maximum LOD level: base 0.25 m x 2^10 = 256 m == ol_coords::GRID_CELL)
const WORLD_CACHE_MAX_LOD: u32 = 10u;
// tunables: const (finite irradiance / pi ceiling inside the cache)
const WORLD_CACHE_MAX_RADIANCE: f32 = 60000.0;

struct WorldCacheGeometryData {
    world_position: vec3<f32>,
    padding_a: u32,
    world_normal: vec3<f32>,
    padding_b: u32,
}

// Keep field order and sizes in sync with `world_cache.rs::WORLD_CACHE_BUFFER_SIZE`.
struct WorldCache {
    checksums: array<atomic<u32>, 262144u>,
    life: array<atomic<u32>, 262144u>,
    radiance: array<vec4<f32>, 262144u>,
    geometry_data: array<WorldCacheGeometryData, 262144u>,
    luminance_deltas: array<f32, 262144u>,
    active_cells_new_radiance: array<vec4<f32>, 262144u>,
    a: array<u32, 262144u>,
    b: array<u32, 256u>,
    active_cell_indices: array<u32, 262144u>,
    active_cells_count: u32,
}

// Keep in sync with `world_cache.rs::WC_UNIFORM_BYTES` (80 bytes).
struct WorldCacheUniforms {
    // xyz: camera position in render space; w: LOD distance scale (metres).
    camera_lod: vec4<f32>,
    // xyz: render-space vertex delta on floating-origin rebase (last_origin - cur_origin); w: base cell size (0.25 m).
    origin_shift_cell: vec4<f32>,
    // xyz: big_space 256 m grid cell index of current origin; w: unused.
    origin_cell: vec4<i32>,
    // x: max_temporal_samples, y: max_gi_ray_distance (m), z: cell_updates_soft_target, w: unused.
    tuning: vec4<f32>,
    // x: frame_rng, y: reset (0 or 1), z: unused, w: unused.
    state: vec4<u32>,
}

fn wc_pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn wc_rand_f(rng: ptr<function, u32>) -> f32 {
    *rng = wc_pcg_hash(*rng);
    return f32(*rng & 0xFFFFFFu) / 16777216.0;
}

fn wc_rand_vec2f(rng: ptr<function, u32>) -> vec2<f32> {
    return vec2(wc_rand_f(rng), wc_rand_f(rng));
}

fn wc_is_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u;
}

// Zero only non-finite components (NaN/Inf), drop negatives, and hue-preservingly clamp to WORLD_CACHE_MAX_RADIANCE.
fn wc_sanitize_radiance(c: vec3<f32>) -> vec3<f32> {
    let finite = vec3(
        select(0.0, c.r, wc_is_finite(c.r)),
        select(0.0, c.g, wc_is_finite(c.g)),
        select(0.0, c.b, wc_is_finite(c.b)),
    );
    let clamped = max(finite, vec3(0.0));
    let peak = max(clamped.r, max(clamped.g, clamped.b));
    return select(clamped, clamped * (WORLD_CACHE_MAX_RADIANCE / peak), peak > WORLD_CACHE_MAX_RADIANCE);
}
