// Forward+ glossy reflections, trace pass (`docs/specs/gi-final-gather.md`).
// Ported from Oxide `patina/shaders/reflections.wesl` @ 0f3f098 (MIT/Apache-2.0) and adapted to
// Openlands's forward+ prepass (`depth_prepass`, `normal_prepass` Rgba16Float with perceptual_roughness
// in `.a`, `motion_vectors`) + Solari HWRT (`hit_shading::incoming`).
//
// Group 0: Solari's ray-tracing scene; Group 1: GI probes & light list; Group 2: reflection trace.

import bevy_render::view::View;
import super::gather_types::{view_position, sanitize_radiance};
import super::hit_shading::incoming;

enable wgpu_ray_query;

struct ReflectionParams {
    // x: frame index; y: flags (bit 0: has_prev_hdr, bit 1: reset); z: max history frames; w: unused.
    counts: vec4<u32>,
    // x: max perceptual roughness (0.55); y: max ray distance (80.0 m); z: exposure ratio (cur / prev); w: denoise strength.
    values: vec4<f32>,
    // xyz: camera render-space position; w: current exposure.
    camera: vec4<f32>,
}

@group(2) @binding(0) var<uniform> view: View;
@group(2) @binding(1) var<uniform> params: ReflectionParams;
@group(2) @binding(2) var depth_prepass: texture_depth_2d;
@group(2) @binding(3) var normal_prepass: texture_2d<f32>;
@group(2) @binding(4) var motion_vectors: texture_2d<f32>;
// Previous frame's pre-tonemap HDR color cropped to the main viewport (size = main_pass_viewport.zw).
@group(2) @binding(5) var prev_hdr: texture_2d<f32>;
// NVIDIA STBN 128x128x32 spatiotemporal blue noise (Wolfe et al. 2022).
@group(2) @binding(6) var blue_noise: texture_2d_array<f32>;
// Half-res output: rgb = pre-exposed radiance, a = hit distance (< max_distance on hit, max_distance on sky miss, -1 skipped).
@group(2) @binding(7) var rays_out: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.141592653589793;
// tunables: const (flag bit)
const FLAG_HAS_PREV_HDR: u32 = 1u;
// tunables: const (screen-space ray march budget)
const SCREEN_TRACE_DISTANCE: f32 = 40.0;
// tunables: const (screen-space ray march steps)
const SCREEN_TRACE_STEPS: u32 = 32u;
// tunables: const (screen-space self-hit guard, metres)
const SCREEN_TRACE_MIN_DISTANCE: f32 = 0.08;
// tunables: const (numerical ray start offsets)
const ORIGIN_NORMAL_BIAS: f32 = 0.02;
const ORIGIN_DEPTH_BIAS: f32 = 0.0005;
// tunables: const (numerical exposure floor)
const MIN_EXPOSURE: f32 = 1e-6;
// tunables: const (quasi-random R2 offset)
const R2_ALPHA: vec2<f32> = vec2(0.7548776662, 0.5698402910);

fn traced_offset(frame: u32) -> vec2<u32> {
    let i = frame % 4u;
    return vec2(select(0u, 1u, i == 1u || i == 2u), select(0u, 1u, i >= 2u));
}

fn sample_stbn(cell: vec2<u32>, index: u32) -> vec3<f32> {
    let noise_size = textureDimensions(blue_noise);
    let noise_layers = textureNumLayers(blue_noise);
    if noise_size.x > 1u && noise_layers > 0u {
        let bn = textureLoad(blue_noise, cell % noise_size, index % noise_layers, 0).xyz;
        let centered = (bn * 255.0 + 0.5) / 256.0;
        let cycle = index / noise_layers;
        return fract(centered + vec3(f32(cycle & 1023u) * R2_ALPHA, f32(cycle & 1023u) * 0.61803399));
    }
    let p = vec2<f32>(cell);
    let b = vec2(
        fract(dot(p, vec2(0.06711056, 0.00583715)) * 52.9829189),
        fract(dot(p, vec2(0.09831451, 0.03197123)) * 52.9829189),
    );
    let j = fract(dot(p, vec2(0.1139, 0.0713)) * 43.17 + f32(index & 1023u) * 0.61803399);
    return vec3(fract(b + f32(index & 1023u) * R2_ALPHA), j);
}

fn sample_ggx(n: vec3<f32>, perceptual_roughness: f32, u: vec2<f32>) -> vec3<f32> {
    let a = perceptual_roughness * perceptual_roughness;
    let phi = 2.0 * PI * u.x;
    let cos_theta = sqrt((1.0 - u.y) / max(1.0 + (a * a - 1.0) * u.y, 1e-6));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let t = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), abs(n.x) > 0.5);
    let b1 = normalize(cross(n, t));
    let b2 = cross(n, b1);
    return normalize(b1 * (sin_theta * cos(phi)) + b2 * (sin_theta * sin(phi)) + n * cos_theta);
}

struct ScreenHit {
    hit: bool,
    pixel: vec2<i32>,
}

fn screen_trace(origin: vec3<f32>, dir: vec3<f32>, jitter: f32, size: vec2<f32>, vp_origin: vec2<i32>) -> ScreenHit {
    var result = ScreenHit(false, vec2(0));
    // Perspective infinite reverse-Z only; orthographic falls back to HWRT.
    if view.clip_from_view[3][3] == 1.0 {
        return result;
    }
    let near = view.clip_from_view[3][2];
    let start_clip = view.clip_from_world * vec4(origin, 1.0);
    if start_clip.w <= 2.0 * near {
        return result;
    }
    var reach = SCREEN_TRACE_DISTANCE;
    let far_clip = view.clip_from_world * vec4(origin + dir * reach, 1.0);
    if far_clip.w < 2.0 * near {
        reach *= (start_clip.w - 2.0 * near) / max(start_clip.w - far_clip.w, 1e-6);
    }
    let end_clip = view.clip_from_world * vec4(origin + dir * reach, 1.0);
    let start = vec3(start_clip.xy / start_clip.w * vec2(0.5, -0.5) + 0.5, start_clip.z / start_clip.w);
    let end = vec3(end_clip.xy / end_clip.w * vec2(0.5, -0.5) + 0.5, end_clip.z / end_clip.w);
    let start_px = start.xy * size;
    let end_px = end.xy * size;
    let span = length(end_px - start_px);
    if span < 2.0 {
        return result;
    }
    let steps = min(SCREEN_TRACE_STEPS, u32(span / 2.0) + 1u);
    let first = 2.0 / span;
    var previous = 0.0;
    let max_px = vec2<i32>(size) - 1;
    for (var k = 0u; k < steps; k += 1u) {
        let f = mix(first, 1.0, (f32(k) + jitter) / f32(steps));
        let px = mix(start_px, end_px, f);
        if any(px < vec2(0.0)) || any(px >= size) {
            return result;
        }
        let ray_depth = mix(start.z, end.z, f);
        let sample_px = clamp(vec2<i32>(px), vec2(0), max_px);
        let scene_depth = textureLoad(depth_prepass, vp_origin + sample_px, 0);
        if scene_depth > 0.0 && ray_depth < scene_depth {
            let ray_distance = near / max(ray_depth, 1e-12);
            let scene_distance = near / scene_depth;
            if ray_distance - scene_distance < max(0.2, 0.04 * scene_distance) {
                var lo = previous;
                var hi = f;
                for (var i = 0u; i < 5u; i += 1u) {
                    let mid = 0.5 * (lo + hi);
                    let mid_px = clamp(vec2<i32>(mix(start_px, end_px, mid)), vec2(0), max_px);
                    let d = textureLoad(depth_prepass, vp_origin + mid_px, 0);
                    if mix(start.z, end.z, mid) < d {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                result.hit = true;
                result.pixel = clamp(vec2<i32>(mix(start_px, end_px, hi)), vec2(0), max_px);
                return result;
            }
        }
        previous = f;
    }
    return result;
}

@compute @workgroup_size(8, 8, 1)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let size_f = view.main_pass_viewport.zw;
    let size = vec2<u32>(size_f);
    let half = (size + 1u) / 2u;
    if any(id.xy >= half) {
        return;
    }
    let vp_origin = vec2<i32>(view.main_pass_viewport.xy);
    let pixel = min(id.xy * 2u + traced_offset(params.counts.x), size - 1u);
    let texel = vp_origin + vec2<i32>(pixel);
    let depth = textureLoad(depth_prepass, texel, 0);
    let n_pack = textureLoad(normal_prepass, texel, 0);
    let roughness = n_pack.a;
    if depth <= 0.0 || roughness >= params.values.x {
        textureStore(rays_out, vec2<i32>(id.xy), vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    let p = view_position(pixel, size_f, depth, view.world_from_clip);
    let raw_n = n_pack.xyz * 2.0 - 1.0;
    if dot(raw_n, raw_n) < 1e-8 {
        textureStore(rays_out, vec2<i32>(id.xy), vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    let n = normalize(raw_n);
    let to_cam = params.camera.xyz - p;
    let cam_dist = length(to_cam);
    let v = to_cam / max(cam_dist, 1e-6);

    let xi = sample_stbn(id.xy, params.counts.x / 4u);
    var h = n;
    if roughness > 0.001 {
        h = sample_ggx(n, roughness, xi.xy * vec2(1.0, 0.7));
    }
    var dir = reflect(-v, h);
    if dot(dir, n) <= 0.0 {
        dir = reflect(-v, n);
    }
    if dot(dir, dir) < 1e-8 {
        textureStore(rays_out, vec2<i32>(id.xy), vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    dir = normalize(dir);
    let origin = p + n * ORIGIN_NORMAL_BIAS + v * (cam_dist * ORIGIN_DEPTH_BIAS);

    var radiance = vec3(0.0);
    var hit_distance = params.values.y;
    var hit_something = false;
    var on_screen = false;

    if (params.counts.y & FLAG_HAS_PREV_HDR) != 0u {
        let screen = screen_trace(origin, dir, xi.z, size_f, vp_origin);
        if screen.hit {
            let hit_texel = vp_origin + screen.pixel;
            let hit_depth = textureLoad(depth_prepass, hit_texel, 0);
            if hit_depth > 0.0 {
                let hit_point = view_position(vec2<u32>(screen.pixel), size_f, hit_depth, view.world_from_clip);
                let raw_hit_n = textureLoad(normal_prepass, hit_texel, 0).xyz * 2.0 - 1.0;
                let hit_n_valid = dot(raw_hit_n, raw_hit_n) >= 1e-8;
                let hit_normal = select(vec3(0.0), normalize(raw_hit_n), hit_n_valid);
                let uv = (vec2<f32>(screen.pixel) + 0.5) / size_f;
                let previous_uv = uv - textureLoad(motion_vectors, hit_texel, 0).xy;
                let along = dot(hit_point - origin, dir);
                let off_ray = length(hit_point - (origin + dir * along));
                let on_ray = along > SCREEN_TRACE_MIN_DISTANCE && off_ray < max(0.05, 0.02 * along);
                if hit_n_valid && on_ray && dot(hit_normal, dir) < 0.0 && all(previous_uv > vec2(0.0)) && all(previous_uv < vec2(1.0)) {
                    let prev_dims = vec2<i32>(textureDimensions(prev_hdr));
                    let prev_px = clamp(vec2<i32>(previous_uv * vec2<f32>(prev_dims)), vec2(0), prev_dims - 1);
                    let lit = textureLoad(prev_hdr, prev_px, 0).rgb * params.values.z;
                    radiance = sanitize_radiance(lit);
                    hit_distance = length(hit_point - origin);
                    hit_something = true;
                    on_screen = true;
                }
            }
        }
    }

    if !on_screen {
        let rs = incoming(origin, dir, true);
        if !rs.is_sky && !rs.is_backface {
            let exposure = max(params.camera.w, MIN_EXPOSURE);
            radiance = sanitize_radiance(rs.radiance * exposure);
            hit_distance = rs.distance;
            hit_something = true;
        }
    }

    // Distance < max_distance signals a hit (`covered = 1` in resolve); max_distance signals sky miss (`covered = 0`).
    let out_dist = select(params.values.y, min(hit_distance, 0.999 * params.values.y), hit_something);
    textureStore(rays_out, vec2<i32>(id.xy), vec4(radiance, out_dist));
}
