// GI final gather, trace (docs/specs/gi-final-gather.md): one cosine ray per cell through Solari's TLAS, its hit lit by
// `hit_shading.wesl` + spatial-hash `world_cache` (or DDGI probes when `GATHER_WORLD_CACHE` is off).
// Group 0: Solari's scene; group 1: the probe/light update group; group 2: world_cache; group 3: gather trace.

import bevy_render::view::View;
import super::gather_types::{
    GatherUniforms, cell_pixel, view_position, sanitize_radiance,
    GATHER_CACHE_BOUNCE, GATHER_WORLD_CACHE, GATHER_SKY_DISTANCE,
};
import super::hit_shading::{
    incoming_direct_mis, sample_emissive_nee, previous_irradiance, SURFACE_BIAS,
};
import super::world_cache_types::WORLD_CACHE_CELL_LIFETIME;
import super::world_cache_query::query_world_cache;

enable wgpu_ray_query;

@group(3) @binding(0) var<uniform> view: View;
@group(3) @binding(1) var<uniform> gather: GatherUniforms;
@group(3) @binding(2) var depth_prepass: texture_depth_2d;
@group(3) @binding(3) var normal_prepass: texture_2d<f32>;
// rgb: pre-exposed radiance (x view.exposure; its mean over frames is irradiance / pi * exposure), a: distance to the hit.
@group(3) @binding(4) var trace_out: texture_storage_2d<rgba16float, write>;
// NVIDIA STBN 128x128x32 spatiotemporal blue noise (Wolfe et al. 2022).
@group(3) @binding(5) var blue_noise: texture_2d_array<f32>;
// rgb: raw unit ray direction mapped to [0, 1] (`dir * 0.5 + 0.5`) so fireflies never poison L1 direction before clamp_firefly.
@group(3) @binding(6) var trace_dir_out: texture_storage_2d<rgba8unorm, write>;

const TAU: f32 = 6.283185307179586;
// Depth reconstruction error grows with distance: lift the ray's start by this share of it.
// tunables: const (numerical ray offset)
const DEPTH_BIAS: f32 = 0.0005;
// Minimum exposure floor when pre-exposing traced radiance into rgba16float.
// tunables: const (numerical floor)
const MIN_EXPOSURE: f32 = 1e-6;
// Plastic constant R2 quasi-random offsets (Roberts 2018) for STBN cycle shifts and fallback.
// tunables: const (quasi-random math constant)
const R2_ALPHA: vec2<f32> = vec2(0.7548776662, 0.5698402910);

// Deterministic golden-ratio fallback used only if the STBN texture is unavailable.
fn fallback_r2(cell: vec2<u32>, frame: u32) -> vec2<f32> {
    let p = vec2<f32>(cell);
    let base = vec2(
        fract(dot(p, vec2(0.06711056, 0.00583715)) * 52.9829189),
        fract(dot(p, vec2(0.09831451, 0.03197123)) * 52.9829189),
    );
    return fract(base + f32(frame & 1023u) * R2_ALPHA);
}

fn sample_xi(cell: vec2<u32>, frame: u32) -> vec2<f32> {
    let noise_size = textureDimensions(blue_noise);
    let noise_layers = textureNumLayers(blue_noise);
    if noise_size.x > 1u && noise_layers > 0u {
        let bn = textureLoad(blue_noise, cell % noise_size, frame % noise_layers, 0).xy;
        let centered = (bn * 255.0 + 0.5) / 256.0;
        let cycle = frame / noise_layers;
        return fract(centered + f32(cycle & 1023u) * R2_ALPHA);
    }
    return fallback_r2(cell, frame);
}

fn sample_nee_xi(cell: vec2<u32>, frame: u32) -> vec4<f32> {
    let a = sample_xi(cell + vec2(37u, 19u), frame + 11u);
    let b = sample_xi(cell + vec2(73u, 53u), frame + 23u);
    return vec4(a, b);
}

// Anti-aliases normal maps across the `side x side` cell footprint while rejecting off-plane
// silhouette pixels so distant bumpy surfaces stay temporally stable under TAA/DLSS subpixel jitter.
fn cell_macro_normal(
    cell: vec2<u32>,
    center_pos: vec3<f32>,
    center_normal: vec3<f32>,
    view_distance: f32,
    size: vec2<f32>,
    vp_origin: vec2<u32>,
) -> vec3<f32> {
    let side = gather.grid.z;
    if side <= 1u {
        return center_normal;
    }
    let size_u = vec2<u32>(size);
    let plane_tol = max(0.01 * view_distance, 0.015);
    var sum = center_normal;
    for (var dy = 0u; dy < side; dy += 1u) {
        for (var dx = 0u; dx < side; dx += 1u) {
            let p = min(cell * side + vec2(dx, dy), size_u - 1u);
            let t = p + vp_origin;
            let d = textureLoad(depth_prepass, t, 0);
            if d == 0.0 {
                continue;
            }
            let pos = view_position(p, size, d, view.world_from_clip);
            if abs(dot(center_normal, pos - center_pos)) > plane_tol {
                continue;
            }
            let rn = textureLoad(normal_prepass, t, 0).xyz * 2.0 - 1.0;
            let l2 = dot(rn, rn);
            if l2 < 1e-8 {
                continue;
            }
            let n = rn * inverseSqrt(l2);
            if dot(n, center_normal) >= 0.5 {
                sum += n;
            }
        }
    }
    return normalize(sum);
}

@compute @workgroup_size(8, 8, 1)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.xy;
    if any(cell >= gather.grid.xy) {
        return;
    }
    let size = view.main_pass_viewport.zw;
    let vp_origin = vec2<u32>(view.main_pass_viewport.xy);
    let pixel = cell_pixel(cell, gather.grid.z, gather.jitter.xy, vec2<u32>(size));
    let texel = pixel + vp_origin;
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(trace_out, cell, vec4(0.0));
        textureStore(trace_dir_out, cell, vec4(0.5, 0.5, 0.5, 0.0));
        return;
    }
    let position = view_position(pixel, size, depth, view.world_from_clip);
    let raw_normal = textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0;
    if dot(raw_normal, raw_normal) < 1e-8 {
        textureStore(trace_out, cell, vec4(0.0));
        textureStore(trace_dir_out, cell, vec4(0.5, 0.5, 0.5, 0.0));
        return;
    }
    let to_camera = gather.camera.xyz - position;
    let view_distance = max(length(to_camera), 0.0001);
    let normal = cell_macro_normal(cell, position, normalize(raw_normal), view_distance, size, vp_origin);

    let xi = sample_xi(cell, gather.grid.w);
    let phi = TAU * xi.y;
    let r = sqrt(xi.x);
    let up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(normal.y) > 0.9);
    let t = normalize(cross(up, normal));
    let b = cross(normal, t);
    let dir = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + normal * sqrt(max(1.0 - xi.x, 0.0)));
    let origin = position + normal * SURFACE_BIAS + to_camera * DEPTH_BIAS;

    let hit = incoming_direct_mis(origin, normal, dir);
    let nee_rad = sample_emissive_nee(origin, normal, sample_nee_xi(cell, gather.grid.w));
    var raw_radiance = hit.radiance + nee_rad;
    if (gather.history.w & GATHER_CACHE_BOUNCE) != 0u && !hit.is_sky && !hit.is_backface {
        if (gather.history.w & GATHER_WORLD_CACHE) != 0u {
            var wc_rng = (cell.x * 1664525u) ^ (cell.y * 1013904223u) ^ (gather.grid.w * 747796405u);
            raw_radiance += hit.albedo * query_world_cache(
                hit.world_position,
                hit.geo_normal,
                gather.camera.xyz,
                WORLD_CACHE_CELL_LIFETIME,
                false,
                &wc_rng,
            );
        } else {
            let p = hit.world_position + hit.geo_normal * SURFACE_BIAS;
            raw_radiance += hit.albedo * previous_irradiance(p, hit.shading_normal);
        }
    }

    let exposure = max(view.exposure, MIN_EXPOSURE);
    // Check finiteness before and after multiplying by exposure so valid sunlit hits > 65k nits
    // never zero out, and clamp finite exposed radiance safely within rgba16float range.
    let safe_raw = vec3(
        select(0.0, raw_radiance.r, (bitcast<u32>(raw_radiance.r) & 0x7fffffffu) < 0x7f800000u),
        select(0.0, raw_radiance.g, (bitcast<u32>(raw_radiance.g) & 0x7fffffffu) < 0x7f800000u),
        select(0.0, raw_radiance.b, (bitcast<u32>(raw_radiance.b) & 0x7fffffffu) < 0x7f800000u),
    );
    let radiance = sanitize_radiance(safe_raw * exposure);
    textureStore(trace_out, cell, vec4(radiance, select(min(hit.distance, GATHER_SKY_DISTANCE * 0.5), GATHER_SKY_DISTANCE, hit.is_sky)));
    textureStore(trace_dir_out, cell, vec4(dir * 0.5 + 0.5, 0.0));
}
