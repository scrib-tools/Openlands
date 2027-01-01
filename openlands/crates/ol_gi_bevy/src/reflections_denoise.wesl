// Forward+ glossy reflections, resolve & separable bilateral denoise (`docs/specs/gi-final-gather.md`).
// Ported from Oxide `patina/shaders/reflections.wesl` @ 0f3f098 (MIT/Apache-2.0) and adapted to
// Openlands's forward+ prepass (`depth_prepass`, `normal_prepass` Rgba16Float with perceptual_roughness
// in `.a`, `motion_vectors`) and pre-exposure rescaling.

import bevy_render::view::View;
import super::gather_types::{view_position, sanitize_radiance};

struct ReflectionParams {
    // x: frame index; y: flags (bit 0: has_prev_hdr, bit 1: reset); z: max history frames; w: unused.
    counts: vec4<u32>,
    // x: max perceptual roughness (0.55); y: max ray distance (80.0 m); z: exposure ratio (cur / prev); w: denoise strength.
    values: vec4<f32>,
    // xyz: camera render-space position; w: current exposure.
    camera: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> params: ReflectionParams;
@group(0) @binding(2) var depth_prepass: texture_depth_2d;
@group(0) @binding(3) var normal_prepass: texture_2d<f32>;

// ---- resolve bindings
@group(0) @binding(4) var motion_vectors: texture_2d<f32>;
@group(0) @binding(5) var rays_in: texture_2d<f32>;
@group(0) @binding(6) var history_in: texture_2d<f32>;
@group(0) @binding(7) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var frames_in: texture_2d<f32>;
@group(0) @binding(9) var frames_out: texture_storage_2d<rgba16float, write>;

// ---- denoise bindings (disjoint entry points from `resolve`)
@group(0) @binding(4) var denoise_in: texture_2d<f32>;
// r: accumulated frames, g: mean hit distance (m), b: hit coverage [0, 1].
@group(0) @binding(5) var frames_now: texture_2d<f32>;
@group(0) @binding(6) var denoise_out: texture_storage_2d<rgba16float, write>;

// tunables: const (flag bit)
const FLAG_RESET: u32 = 2u;
// tunables: const (depth rejection tolerance)
const HISTORY_DEPTH_TOLERANCE: f32 = 0.1;
// tunables: const (plane distance bilateral sharpness)
const PLANE_WEIGHT: f32 = 2000.0;
// tunables: const (separable filter tap count per side)
const DENOISE_TAPS: i32 = 4;
// tunables: const (separable filter max radius in pixels)
const DENOISE_MAX_RADIUS: f32 = 16.0;
// tunables: const (rgba16float depth storage cap)
const MAX_STORED_DEPTH: f32 = 60000.0;

fn traced_offset(frame: u32) -> vec2<u32> {
    let i = frame % 4u;
    return vec2(select(0u, 1u, i == 1u || i == 2u), select(0u, 1u, i >= 2u));
}

fn linear_depth_of(depth: f32) -> f32 {
    return min(view.clip_from_view[3][2] / max(depth, 1e-6), MAX_STORED_DEPTH);
}

fn ray_weight(
    pixel: vec2<i32>,
    traced: vec2<i32>,
    p: vec3<f32>,
    n: vec3<f32>,
    linear_depth: f32,
    size_f: vec2<f32>,
    vp_origin: vec2<i32>,
) -> f32 {
    let texel = vp_origin + traced;
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth <= 0.0 {
        return 0.0;
    }
    let q = view_position(vec2<u32>(traced), size_f, depth, view.world_from_clip);
    let nq = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let d = vec2<f32>(traced - pixel);
    let spatial = exp2(-dot(d, d) / 4.5);
    let plane = dot(n, q - p) / max(linear_depth, 0.01);
    let facing = pow(saturate(dot(n, nq)), 8.0);
    return spatial * facing * exp2(-PLANE_WEIGHT * plane * plane);
}

@compute @workgroup_size(8, 8, 1)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let size_f = view.main_pass_viewport.zw;
    let size = vec2<u32>(size_f);
    if any(id.xy >= size) {
        return;
    }
    let pixel = vec2<i32>(id.xy);
    let vp_origin = vec2<i32>(view.main_pass_viewport.xy);
    let texel = vp_origin + pixel;
    let depth = textureLoad(depth_prepass, texel, 0);
    let n_pack = textureLoad(normal_prepass, texel, 0);
    let roughness = n_pack.a;
    if depth <= 0.0 || roughness >= params.values.x {
        textureStore(history_out, pixel, vec4(0.0, 0.0, 0.0, -1.0));
        textureStore(frames_out, pixel, vec4(0.0));
        return;
    }
    let linear_depth = linear_depth_of(depth);
    let p = view_position(id.xy, size_f, depth, view.world_from_clip);
    let n = normalize(n_pack.xyz * 2.0 - 1.0);

    // Full-res reconstruction over the 3x3 nearby 2x2 traced blocks on the same plane & normal.
    let half = vec2<i32>(textureDimensions(rays_in));
    let center = pixel / 2;
    let offset = vec2<i32>(traced_offset(params.counts.x));
    let max_px = vec2<i32>(size) - 1;
    var sum = vec3(0.0);
    var sum_sq = vec3(0.0);
    var hit_sum = 0.0;
    var covered_sum = 0.0;
    var weight = 0.0;
    for (var y = -1; y <= 1; y += 1) {
        for (var x = -1; x <= 1; x += 1) {
            let t = clamp(center + vec2(x, y), vec2(0), half - 1);
            let ray = textureLoad(rays_in, t, 0);
            if ray.a < 0.0 {
                continue;
            }
            let traced = min(t * 2 + offset, max_px);
            let w = ray_weight(pixel, traced, p, n, linear_depth, size_f, vp_origin) + 1e-5;
            let rgb = sanitize_radiance(ray.rgb);
            sum += rgb * w;
            sum_sq += rgb * rgb * w;
            hit_sum += ray.a * w;
            covered_sum += select(0.0, w, ray.a < 0.9995 * params.values.y);
            weight += w;
        }
    }
    let current = select(vec3(0.0), sum / weight, weight > 0.0);
    let hit = select(params.values.y, hit_sum / weight, weight > 0.0);
    let covered = select(0.0, covered_sum / weight, weight > 0.0);
    let spread = sqrt(max(select(vec3(0.0), sum_sq / weight, weight > 0.0) - current * current, vec3(0.0)));

    // Temporal accumulation with motion-vector bilinear reprojection and variance clamp.
    var result = current;
    var frames = 1.0;
    var result_hit = hit;
    var result_covered = covered;
    if (params.counts.y & FLAG_RESET) == 0u && weight > 0.0 {
        let uv = (vec2<f32>(id.xy) + 0.5) / size_f;
        let motion = textureLoad(motion_vectors, texel, 0).xy;
        let previous_uv = uv - motion;
        var history = vec3(0.0);
        var history_frames = 0.0;
        var history_hit = 0.0;
        var history_covered = 0.0;
        var total = 0.0;
        if all(previous_uv >= vec2(0.0)) && all(previous_uv < vec2(1.0)) {
            let f = previous_uv * size_f - 0.5;
            let base = vec2<i32>(floor(f));
            let frac = f - floor(f);
            let hist_dims = vec2<i32>(textureDimensions(history_in));
            for (var k = 0u; k < 4u; k += 1u) {
                let o = vec2<i32>(i32(k & 1u), i32(k >> 1u));
                let t = base + o;
                if any(t < vec2(0)) || any(t >= hist_dims) {
                    continue;
                }
                let h_tex = textureLoad(history_in, t, 0);
                if h_tex.a <= 0.0 || abs(h_tex.a - linear_depth) >= HISTORY_DEPTH_TOLERANCE * linear_depth {
                    continue;
                }
                let w = select(1.0 - frac.x, frac.x, o.x == 1) * select(1.0 - frac.y, frac.y, o.y == 1);
                history += sanitize_radiance(h_tex.rgb * params.values.z) * w;
                let acc = textureLoad(frames_in, t, 0);
                history_frames += acc.r * w;
                history_hit += acc.g * w;
                history_covered += acc.b * w;
                total += w;
            }
        }
        if total > 0.05 {
            history /= total;
            history_hit /= total;
            history_covered /= total;
            let moved = length(motion * size_f);
            let k = 2.0 + 2.0 * (1.0 - saturate(moved * 2.0));
            history = clamp(history, max(current - k * spread, vec3(0.0)), current + k * spread);
            let covered_spread = k * sqrt(max(covered * (1.0 - covered), 0.0));
            history_covered = saturate(clamp(history_covered, covered - covered_spread, covered + covered_spread));
            frames = min(history_frames / total + 1.0, f32(max(params.counts.z, 1u)));
            let alpha = 1.0 / frames;
            result = mix(history, current, alpha);
            result_hit = mix(history_hit, hit, alpha);
            result_covered = mix(history_covered, covered, alpha);
        }
    }
    textureStore(history_out, pixel, vec4(sanitize_radiance(result), linear_depth));
    textureStore(frames_out, pixel, vec4(frames, result_hit, saturate(result_covered), 0.0));
}

fn denoise_input(pixel: vec2<i32>, horizontal: bool) -> vec4<f32> {
    let texel = textureLoad(denoise_in, pixel, 0);
    if horizontal {
        return vec4(sanitize_radiance(texel.rgb), saturate(textureLoad(frames_now, pixel, 0).b));
    }
    return vec4(sanitize_radiance(texel.rgb), texel.a);
}

fn run_denoise(id: vec2<u32>, axis: vec2<i32>, horizontal: bool) {
    let size_f = view.main_pass_viewport.zw;
    let size = vec2<u32>(size_f);
    if any(id >= size) {
        return;
    }
    let pixel = vec2<i32>(id);
    let vp_origin = vec2<i32>(view.main_pass_viewport.xy);
    let texel = vp_origin + pixel;
    let depth = textureLoad(depth_prepass, texel, 0);
    let n_pack = textureLoad(normal_prepass, texel, 0);
    let roughness = n_pack.a;
    if depth <= 0.0 || roughness >= params.values.x {
        textureStore(denoise_out, pixel, vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    let center = denoise_input(pixel, horizontal);
    if params.values.w <= 0.0 {
        textureStore(denoise_out, pixel, center);
        return;
    }
    let linear_depth = linear_depth_of(depth);
    let acc = textureLoad(frames_now, pixel, 0);
    let n = normalize(n_pack.xyz * 2.0 - 1.0);
    let alpha = roughness * roughness;
    let focal = abs(view.clip_from_view[1][1]) * size_f.y * 0.5;
    let hit = max(acc.g, 0.01);
    let max_px = vec2<i32>(size) - 1;
    let before = clamp(pixel - axis, vec2(0), max_px);
    let after = clamp(pixel + axis, vec2(0), max_px);
    let n_before = normalize(textureLoad(normal_prepass, vp_origin + before, 0).xyz * 2.0 - 1.0);
    let n_after = normalize(textureLoad(normal_prepass, vp_origin + after, 0).xyz * 2.0 - 1.0);
    let curvature = length(n_after - n_before) * 0.5;
    let turn_per_pixel = max(2.0 * curvature + (linear_depth + hit) / max(hit * focal, 1e-4), 1e-5);
    let radius = min(
        params.values.w * alpha / turn_per_pixel * (1.0 + 1.0 / max(acc.r, 1.0)),
        DENOISE_MAX_RADIUS,
    );
    if radius < 0.5 {
        textureStore(denoise_out, pixel, center);
        return;
    }
    let p = view_position(id, size_f, depth, view.world_from_clip);
    let step = radius / f32(DENOISE_TAPS);
    var sum = center;
    var total = 1.0;
    for (var i = -DENOISE_TAPS; i <= DENOISE_TAPS; i += 1) {
        if i == 0 {
            continue;
        }
        let t = pixel + axis * i32(round(f32(i) * step));
        if any(t < vec2(0)) || any(t > max_px) || all(t == pixel) {
            continue;
        }
        let t_texel = vp_origin + t;
        let t_depth = textureLoad(depth_prepass, t_texel, 0);
        let t_n_pack = textureLoad(normal_prepass, t_texel, 0);
        let t_roughness = t_n_pack.a;
        if t_depth <= 0.0 || t_roughness >= params.values.x {
            continue;
        }
        let q = view_position(vec2<u32>(t), size_f, t_depth, view.world_from_clip);
        let t_n = normalize(t_n_pack.xyz * 2.0 - 1.0);
        let plane = dot(n, q - p) / max(linear_depth, 0.01);
        let facing = pow(saturate(dot(n, t_n)), 8.0);
        let similar = exp2(-16.0 * abs(t_roughness - roughness));
        let w = exp2(-f32(i * i) / 8.0) * facing * similar * exp2(-PLANE_WEIGHT * plane * plane);
        sum += denoise_input(t, horizontal) * w;
        total += w;
    }
    let out_val = sum / total;
    textureStore(denoise_out, pixel, vec4(sanitize_radiance(out_val.rgb), saturate(out_val.a)));
}

@compute @workgroup_size(8, 8, 1)
fn denoise_horizontal(@builtin(global_invocation_id) id: vec3<u32>) {
    run_denoise(id.xy, vec2(1, 0), true);
}

@compute @workgroup_size(8, 8, 1)
fn denoise_vertical(@builtin(global_invocation_id) id: vec3<u32>) {
    run_denoise(id.xy, vec2(0, 1), false);
}
