// GI final gather debug overlays and progressive path-traced ground-truth reference
// (docs/specs/gi-final-gather.md, ported from Renzora `debug.wesl` concepts for Openlands' forward PBR path).
// Group 0: Solari's scene; group 1: GI probe/light update group; group 2: debug pass bindings.

import bevy_render::view::View;
import bevy_solari::scene::bindings::{trace_ray, RAY_T_MIN, RAY_T_MAX};
import super::gather_types::{GatherUniforms, view_position, is_finite_f32, sanitize_radiance};
import super::hit_shading::{incoming_direct, SURFACE_BIAS};

enable wgpu_ray_query;

@group(2) @binding(0) var<uniform> view: View;
@group(2) @binding(1) var<uniform> gather: GatherUniforms;
// x: progressive reference sample index (1-based; 1 resets accumulation), y: max bounces, z: frame seed, w: unused.
@group(2) @binding(2) var<uniform> debug_params: vec4<u32>;
@group(2) @binding(3) var depth_prepass: texture_depth_2d;
@group(2) @binding(4) var normal_prepass: texture_2d<f32>;
@group(2) @binding(5) var full_out: texture_storage_2d<rgba16float, write>;
// Progressive unbiased ground-truth accumulator (unexposed irradiance / pi in rgb, sample count in a).
@group(2) @binding(6) var ref_prev: texture_2d<f32>;
@group(2) @binding(7) var ref_out: texture_storage_2d<rgba32float, write>;

const TAU: f32 = 6.283185307179586;
// tunables: const (numerical ray offset)
const REF_DEPTH_BIAS: f32 = 0.0005;
// tunables: const (numerical floor)
const MIN_EXPOSURE: f32 = 1e-6;
// tunables: const (relative depth mismatch tolerance for traced_mismatch overlay)
const MISMATCH_REL_TOL: f32 = 0.02;
// tunables: const (minimum absolute depth mismatch tolerance in metres for traced_mismatch overlay)
const MISMATCH_ABS_TOL: f32 = 0.05;
// tunables: const (minimum path throughput before terminating reference bounce loop)
const MIN_THROUGHPUT: f32 = 1e-4;

fn ref_pcg(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn ref_rand_f(rng: ptr<function, u32>) -> f32 {
    *rng = ref_pcg(*rng);
    return f32(*rng & 0xFFFFFFu) / 16777216.0;
}

fn ref_sample_cosine_hemisphere(n: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let xi_x = ref_rand_f(rng);
    let xi_y = ref_rand_f(rng);
    let phi = TAU * xi_y;
    let r = sqrt(xi_x);
    let up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(1.0 - xi_x, 0.0)));
}

// Primary ray from the camera against Solari's TLAS compared with depth_prepass: magenta highlights
// missing/shifted RT proxies or geometry mismatches; dimmed normal-shaded backdrop elsewhere.
@compute @workgroup_size(8, 8, 1)
fn debug_mismatch(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = view.main_pass_viewport.zw;
    let pixel = id.xy;
    if any(pixel >= vec2<u32>(size)) {
        return;
    }
    let texel = pixel + vec2<u32>(view.main_pass_viewport.xy);
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(full_out, pixel, vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    let position = view_position(pixel, size, depth, view.world_from_clip);
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let origin = view.world_position;
    let to_pos = position - origin;
    let dist = length(to_pos);
    let dir = to_pos / max(dist, 1e-6);

    let hit = trace_ray(origin, dir, RAY_T_MIN, RAY_T_MAX, RAY_FLAG_NONE);
    let tol = max(MISMATCH_REL_TOL * dist, MISMATCH_ABS_TOL);
    let mismatch = hit.kind == RAY_QUERY_INTERSECTION_NONE || abs(hit.t - dist) > tol;
    let backdrop = 0.08 + 0.14 * saturate(dot(normal, normalize(vec3(0.4, 0.8, 0.3))));
    let color = select(vec3(backdrop), vec3(1.0, 0.0, 1.0), mismatch);
    textureStore(full_out, pixel, vec4(color, 1.0));
}

// Unbiased progressive 1-spp multi-bounce Lambertian path-traced indirect ground truth in the exact
// same unexposed `irradiance / pi` units as `gi.debug = irradiance`.
@compute @workgroup_size(8, 8, 1)
fn reference_trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = view.main_pass_viewport.zw;
    let pixel = id.xy;
    if any(pixel >= vec2<u32>(size)) {
        return;
    }
    let texel = pixel + vec2<u32>(view.main_pass_viewport.xy);
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(ref_out, pixel, vec4(0.0));
        textureStore(full_out, pixel, vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    let position = view_position(pixel, size, depth, view.world_from_clip);
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let to_camera = gather.camera.xyz - position;

    let sample_n = max(debug_params.x, 1u);
    let max_bounces = max(debug_params.y, 1u);
    var rng = ref_pcg((pixel.x * 1664525u) ^ (pixel.y * 1013904223u) ^ (debug_params.z * 2654435761u) ^ (sample_n * 374761393u));

    var throughput = vec3(1.0);
    var acc = vec3(0.0);
    var cur_origin = position + normal * SURFACE_BIAS + to_camera * REF_DEPTH_BIAS;
    var cur_normal = normal;

    for (var bounce = 0u; bounce < max_bounces; bounce += 1u) {
        let dir = ref_sample_cosine_hemisphere(cur_normal, &rng);
        let hit = incoming_direct(cur_origin, dir);
        acc += throughput * hit.radiance;
        if hit.is_sky || hit.is_backface {
            break;
        }
        throughput *= hit.albedo;
        if max(throughput.r, max(throughput.g, throughput.b)) < MIN_THROUGHPUT {
            break;
        }
        cur_origin = hit.world_position + hit.geo_normal * SURFACE_BIAS;
        cur_normal = hit.shading_normal;
    }

    let safe_acc = max(
        vec3(
            select(0.0, acc.r, is_finite_f32(acc.r)),
            select(0.0, acc.g, is_finite_f32(acc.g)),
            select(0.0, acc.b, is_finite_f32(acc.b)),
        ),
        vec3(0.0),
    );
    let prev = select(textureLoad(ref_prev, pixel, 0).rgb, vec3(0.0), sample_n <= 1u);
    let mean_irr = mix(prev, safe_acc, 1.0 / f32(sample_n));
    textureStore(ref_out, pixel, vec4(mean_irr, f32(sample_n)));

    let exposure = max(view.exposure, MIN_EXPOSURE);
    textureStore(full_out, pixel, vec4(sanitize_radiance(mean_irr * exposure), 1.0));
}
