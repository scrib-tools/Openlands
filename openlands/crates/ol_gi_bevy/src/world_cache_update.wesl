// Spatial-hash world-space radiance cache shading & temporal blend (docs/specs/gi-final-gather.md).
// Adapted from vendored Bevy Solari `world_cache_update.wesl` (MIT/Apache-2.0) to store unexposed
// indirect `irradiance / pi` (`incoming_direct` at each bounce hit + `albedo * query_world_cache`)
// so `gather_trace.wesl` adds `incoming_direct(h1) + h1.albedo * world_cache(h1)` with exact
// energy conservation (each bounce counted once, sharp 1st-bounce shadows, no `sample_di` pass).
// Group 0: Solari's scene; group 1: GI probe/light group; group 2: world cache.

import super::hit_shading::{incoming_direct_mis, sample_emissive_nee, SURFACE_BIAS};
import super::world_cache_types::{wc_rand_f, wc_rand_vec2f, wc_sanitize_radiance};
import super::world_cache_query::{world_cache, wc, query_world_cache};

enable wgpu_ray_query;

const TAU: f32 = 6.283185307179586;

fn wc_luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

fn wc_sample_cosine_hemisphere(n: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let xi = wc_rand_vec2f(rng);
    let phi = TAU * xi.y;
    let r = sqrt(xi.x);
    let up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(1.0 - xi.x, 0.0)));
}

@compute @workgroup_size(64, 1, 1)
fn sample_gi(@builtin(global_invocation_id) active_cell_id: vec3<u32>) {
    let active_count = world_cache.active_cells_count;
    if active_cell_id.x >= active_count {
        return;
    }

    let cell_index = world_cache.active_cell_indices[active_cell_id.x];
    var rng = cell_index + wc.state.x;
    if wc.state.y == 0u && wc_rand_f(&rng) >= wc.tuning.z / f32(active_count) {
        return;
    }

    let geom = world_cache.geometry_data[cell_index];
    let raw_n = geom.world_normal;
    if dot(raw_n, raw_n) < 1e-8 {
        world_cache.active_cells_new_radiance[active_cell_id.x] = vec4(0.0);
        return;
    }
    let n = normalize(raw_n);
    let p = geom.world_position + n * SURFACE_BIAS;
    let dir = wc_sample_cosine_hemisphere(n, &rng);
    let nee_xi = vec4(wc_rand_f(&rng), wc_rand_f(&rng), wc_rand_f(&rng), wc_rand_f(&rng));
    let h = incoming_direct_mis(p, n, dir);
    var gi_rad = h.radiance + sample_emissive_nee(p, n, nee_xi);
    if !h.is_sky && !h.is_backface {
        let cell_life = atomicLoad(&world_cache.life[cell_index]);
        let cached = query_world_cache(h.world_position, h.geo_normal, wc.camera_lod.xyz, cell_life, true, &rng);
        gi_rad += h.albedo * cached;
    }
    let prev_samples = world_cache.radiance[cell_index].a;
    // Gently ramp brand-new cells (< 3 samples) against 1-ray bounce spikes while allowing full
    // unobstructed response once active (so dynamically opening doors never lock to dark history).
    let gi_damp = select(1.0, (prev_samples + 1.0) * 0.25, wc.state.y == 0u && prev_samples < 3.0);
    world_cache.active_cells_new_radiance[active_cell_id.x] = vec4(wc_sanitize_radiance(gi_rad * gi_damp), 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn blend_new_samples(@builtin(global_invocation_id) active_cell_id: vec3<u32>) {
    let active_count = world_cache.active_cells_count;
    if active_cell_id.x >= active_count {
        return;
    }

    let cell_index = world_cache.active_cell_indices[active_cell_id.x];
    var rng = cell_index + wc.state.x;
    if wc.state.y == 0u && wc_rand_f(&rng) >= wc.tuning.z / f32(active_count) {
        return;
    }

    let old_radiance = world_cache.radiance[cell_index];
    let new_radiance = world_cache.active_cells_new_radiance[active_cell_id.x].rgb;
    let luminance_delta = world_cache.luminance_deltas[cell_index];
    let max_samples = wc.tuning.x;
    let is_reset = wc.state.y != 0u;

    let sample_count = min(old_radiance.a + 1.0, max_samples);
    let alpha = abs(luminance_delta) / max(wc_luminance(old_radiance.rgb), 0.001);
    let react = saturate((alpha - 0.35) * 1.5);
    let max_sample_count = mix(max_samples, 16.0, react * react);
    var blend_amount = 1.0 / min(sample_count, max_sample_count);
    if is_reset {
        blend_amount = 1.0;
    }

    let blended_radiance = wc_sanitize_radiance(mix(old_radiance.rgb, new_radiance, blend_amount));
    let blended_delta = select(
        mix(luminance_delta, wc_luminance(blended_radiance) - wc_luminance(old_radiance.rgb), 1.0 / 8.0),
        0.0,
        is_reset,
    );

    world_cache.radiance[cell_index] = vec4(blended_radiance, sample_count);
    world_cache.luminance_deltas[cell_index] = blended_delta;
}
