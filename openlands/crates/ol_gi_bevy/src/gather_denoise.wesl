// GI final gather, denoise and upsample (docs/specs/gi-final-gather.md). Ported, diffuse only, from Renzora `renzora/engine`
// 056869987bfe21d16f6b8591d52fc2cb39157f2b `bevy/crates/bevy_solari/src/realtime/denoise.wesl` (MIT or Apache-2.0): the temporal half of
// SVGF (Schied et al. 2017), an edge-avoiding a-trous blur (Dammertz et al. 2010) and a plane- and normal-matched upsample. Ours: the
// prepass instead of a G-buffer, the last guide kept instead of the last G-buffer, sky share and hit distance carried along,
// pre-exposed radiance rescaled across exposure changes, hit-distance-guided contact sharpening, and chroma-preserving L1 ZH direction.

import bevy_render::view::View;
import super::gather_types::{
    GatherUniforms, Surface, cell_pixel, pixel_to_cell, view_position, pack_guide, unpack_guide,
    GATHER_RESET, GATHER_SPECK_GUARD, GATHER_SKY_DISTANCE, MAX_EXPOSED_RADIANCE,
};

// tunables: const (surface matching: same plane within this share of the view distance, relaxed for TAA/DLSS jitter)
const PLANE_TOLERANCE: f32 = 0.025;
// tunables: const (surface matching: minimum world-space plane tolerance in metres under TAA/DLSS jitter)
const PLANE_TOLERANCE_MIN: f32 = 0.02;
// tunables: const (surface matching: normals within ~37 degrees so normal-mapped stone keeps history)
const NORMAL_COS: f32 = 0.8;
// tunables: const (surface matching: softened plane falloff for grazing-angle TAA/DLSS stability)
const PLANE_SHARPNESS: f32 = 50.0;
// tunables: const (a-trous normal stop: relaxed to 12 since full-res L1 ZH restores normal-map relief)
const BLUR_NORMAL_POWER: f32 = 12.0;
// tunables: const (surface matching of the port)
const UPSAMPLE_NORMAL_POWER: f32 = 8.0;
// tunables: const (frames before temporal moments take over from spatial variance)
const SHORT_HISTORY: f32 = 4.0;
// tunables: const (frames across which disocclusion history_fix and luminance-stop smoothly ramp)
const FIX_HISTORY: f32 = 12.0;
// tunables: const (edge stop in multiples of the noise; the port's)
const LUMINANCE_SIGMA: f32 = 4.0;
// tunables: const (noise estimate's floor, share of the luminance; the port's)
const NOISE_FLOOR: f32 = 0.05;
// tunables: const (brightest same-surface neighbours' multiple a young cell may show)
const SPECK_LIMIT: f32 = 2.5;
// tunables: const (frames above which suppress_speck turns off so converged 1-cell distant features never strobe)
const SPECK_MAX_FRAMES: f32 = 6.0;
// tunables: const (dark-corner additive floor in exposed luminance so sparse valid hits are not crushed)
const SPECK_FLOOR: f32 = 0.01;
// tunables: const (numerical blow-up guard once history is established; Renzora denoise.wesl:147-153)
const FIREFLY_LIMIT: f32 = 1024.0;
// tunables: const (firefly additive floor in exposed luminance; Renzora denoise.wesl)
const FIREFLY_FLOOR: f32 = 0.01;
// tunables: const (maximum local occlusion hit distance in metres mixed into moments.w, NRD ReBLUR style)
const MAX_HIT_DIST_M: f32 = 8.0;
// tunables: const (minimum screen-cell blur radius so grazing hallway/street walls always denoise)
const MIN_CELL_BLUR_RADIUS: f32 = 3.5;
// tunables: const (maximum screen-cell blur radius when hit distance is open)
const MAX_CELL_BLUR_RADIUS: f32 = 24.0;
// tunables: const (golden angle in radians for per-cell rotated Vogel Poisson history_fix taps)
const GOLDEN_ANGLE: f32 = 2.39996323;
// tunables: const (soft upsample fallback plane sharpness when all cells fail strict surface match)
const SOFT_PLANE_SHARPNESS: f32 = 10.0;
// tunables: const (soft upsample fallback normal sharpness when all cells fail strict surface match)
const SOFT_NORMAL_SHARPNESS: f32 = 4.0;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

fn clamp_l1(l1: vec3<f32>, l0_rgb: vec3<f32>) -> vec3<f32> {
    let y0 = max(luminance(l0_rgb), 0.0);
    let len = length(l1);
    return select(l1, l1 * (y0 / max(len, 1e-6)), len > y0 && len > 1e-6);
}

fn surface_match(a: Surface, b: Surface, view_distance: f32, power: f32) -> f32 {
    let plane = abs(dot(a.normal, b.position - a.position)) / view_distance;
    return exp(-plane * PLANE_SHARPNESS) * pow(max(dot(a.normal, b.normal), 0.0), power);
}

fn same_surface(a: Surface, b: Surface, view_distance: f32) -> bool {
    return abs(dot(a.normal, b.position - a.position)) <= max(PLANE_TOLERANCE * view_distance, PLANE_TOLERANCE_MIN)
        && dot(a.normal, b.normal) >= NORMAL_COS;
}

fn catmull_rom_weights(t: f32) -> vec4<f32> {
    return vec4(
        t * (-0.5 + t * (1.0 - 0.5 * t)),
        1.0 + t * t * (-2.5 + 1.5 * t),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        t * t * (-0.5 + 0.5 * t),
    );
}

fn clamp_firefly(sample: vec3<f32>, history: vec3<f32>) -> vec3<f32> {
    let sample_lum = luminance(sample);
    let limit = luminance(history) * FIREFLY_LIMIT + FIREFLY_FLOOR;
    return select(sample, sample * (limit / max(sample_lum, 1e-9)), sample_lum > limit);
}

// ---- temporal

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> gather: GatherUniforms;
@group(0) @binding(2) var depth_prepass: texture_depth_2d;
@group(0) @binding(3) var normal_prepass: texture_2d<f32>;
@group(0) @binding(4) var motion_vectors: texture_2d<f32>;
@group(0) @binding(5) var traced: texture_2d<f32>;
@group(0) @binding(6) var last_guide: texture_2d<u32>;
@group(0) @binding(7) var last_light: texture_2d<f32>;
@group(0) @binding(8) var last_moments: texture_2d<f32>;
@group(0) @binding(9) var guide_out: texture_storage_2d<rgba32uint, write>;
// rgb: mean pre-exposed light, a: mean sky share.
@group(0) @binding(10) var light_out: texture_storage_2d<rgba16float, write>;
// x, y: mean luminance and its square (pre-exposed), z: frames averaged, w: mean distance to the hit (sky counts as GATHER_SKY_DISTANCE).
@group(0) @binding(11) var moments_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(12) var noise_out: texture_storage_2d<r32float, write>;
// rgb: raw unit ray direction in [0, 1].
@group(0) @binding(13) var traced_dir: texture_2d<f32>;
// xyz: previous frame's pre-exposed L1 luminance vector.
@group(0) @binding(14) var last_l1: texture_2d<f32>;
// xyz: accumulated pre-exposed L1 luminance vector.
@group(0) @binding(15) var l1_out: texture_storage_2d<rgba16float, write>;

struct CatmullRomResult {
    l0: vec3<f32>,
    l1: vec3<f32>,
    valid: bool,
}

// 4x4 Catmull-Rom resample of `last_light.rgb` and `last_l1.xyz` at `base + f`. Tolerates up to
// 4 outer taps off-surface by renormalizing matching taps when the central footprint is solid.
fn catmull_rom_history(here: Surface, view_distance: f32, base: vec2<i32>, f: vec2<f32>) -> CatmullRomResult {
    let wx = catmull_rom_weights(f.x);
    let wy = catmull_rom_weights(f.y);
    let dims = vec2<i32>(gather.history.xy);
    var sum_l0 = vec3(0.0);
    var sum_l1 = vec3(0.0);
    var w_sum = 0.0;
    var matched = 0u;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let tap = base + vec2(x - 1, y - 1);
            let is_inner = x >= 1 && x <= 2 && y >= 1 && y <= 2;
            if any(tap < vec2(0)) || any(tap >= dims) {
                if is_inner {
                    return CatmullRomResult(vec3(0.0), vec3(0.0), false);
                }
                continue;
            }
            let g = textureLoad(last_guide, tap, 0);
            if g.w == 0u {
                if is_inner {
                    return CatmullRomResult(vec3(0.0), vec3(0.0), false);
                }
                continue;
            }
            var there = unpack_guide(g);
            there.position += gather.origin_shift.xyz;
            if !same_surface(here, there, view_distance) {
                if is_inner {
                    return CatmullRomResult(vec3(0.0), vec3(0.0), false);
                }
                continue;
            }
            let k = wx[x] * wy[y];
            sum_l0 += textureLoad(last_light, tap, 0).rgb * k;
            sum_l1 += textureLoad(last_l1, tap, 0).xyz * k;
            w_sum += k;
            matched += 1u;
        }
    }
    if matched < 12u || abs(w_sum) < 0.7 {
        return CatmullRomResult(vec3(0.0), vec3(0.0), false);
    }
    let inv_w = 1.0 / w_sum;
    return CatmullRomResult(sum_l0 * inv_w, sum_l1 * inv_w, true);
}

fn cell_macro_normal_denoise(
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

// Luminance moments of the new samples over same-surface neighbours in a 3x3 window, skipping sky
// and mismatched surfaces so silhouettes never blow up indoor variance.
fn spatial_variance_moments(cell: vec2<u32>, here: Surface, view_distance: f32, size: vec2<f32>, vp_origin: vec2<u32>) -> vec2<f32> {
    var sum = vec2(0.0);
    var count = 0.0;
    let dims = vec2<i32>(gather.grid.xy);
    let size_u = vec2<u32>(size);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let tap = vec2<i32>(cell) + vec2(x, y);
            if any(tap < vec2(0)) || any(tap >= dims) {
                continue;
            }
            let tap_u = vec2<u32>(tap);
            if x != 0 || y != 0 {
                let tap_pixel = cell_pixel(tap_u, gather.grid.z, gather.jitter.xy, size_u);
                let tap_texel = tap_pixel + vp_origin;
                let tap_depth = textureLoad(depth_prepass, tap_texel, 0);
                if tap_depth == 0.0 {
                    continue;
                }
                let tap_normal = normalize(textureLoad(normal_prepass, tap_texel, 0).xyz * 2.0 - 1.0);
                let there = Surface(view_position(tap_pixel, size, tap_depth, view.world_from_clip), tap_normal);
                if !same_surface(here, there, view_distance) {
                    continue;
                }
            }
            let l = luminance(textureLoad(traced, tap_u, 0).rgb);
            sum += vec2(l, l * l);
            count += 1.0;
        }
    }
    return sum / max(count, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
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
        textureStore(guide_out, cell, vec4(0u));
        textureStore(light_out, cell, vec4(0.0));
        textureStore(moments_out, cell, vec4(0.0));
        textureStore(noise_out, cell, vec4(0.0));
        textureStore(l1_out, cell, vec4(0.0));
        return;
    }
    let center_pos = view_position(pixel, size, depth, view.world_from_clip);
    let view_distance = max(distance(gather.camera.xyz, center_pos), 0.0001);
    let raw_center_n = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let normal = cell_macro_normal_denoise(cell, center_pos, raw_center_n, view_distance, size, vp_origin);
    let here = Surface(center_pos, normal);
    textureStore(guide_out, cell, pack_guide(here));

    let sample = textureLoad(traced, cell, 0);
    let sky = select(0.0, 1.0, sample.a >= GATHER_SKY_DISTANCE * 0.9);
    let hit_dist = min(sample.a, MAX_HIT_DIST_M);

    // 2x2 bilinear reprojection against last frame's jittered grid; if all 4 taps fail (silhouette
    // under jitter), search the 3x3 neighborhood with plane/normal weighting and bounded confidence.
    var light = vec4(0.0);
    var l1 = vec3(0.0);
    var moments = vec4(0.0);
    var weight = 0.0;
    var bilinear_weight = 0.0;
    var light_min = vec3(1e30);
    var light_max = vec3(0.0);
    var l1_min = vec3(1e30);
    var l1_max = vec3(-1e30);
    var history_confidence = 0.0;
    if (gather.history.w & GATHER_RESET) == 0u {
        let motion_px = textureLoad(motion_vectors, texel, 0).xy * size;
        let jitter_delta = gather.cam_jitter.zw - gather.cam_jitter.xy;
        let move_blend = smoothstep(0.02, 0.25, length(motion_px));
        let prev_pixel = vec2<f32>(pixel) - motion_px + jitter_delta * move_blend;
        let was = pixel_to_cell(prev_pixel, gather.grid.z, gather.jitter.zw);
        let base = vec2<i32>(floor(was));
        let f = fract(was);
        let hist_dims = vec2<i32>(gather.history.xy);
        for (var i = 0; i < 4; i++) {
            let tap = base + vec2(i & 1, i >> 1u);
            let bw = select(1.0 - f.x, f.x, (i & 1) == 1) * select(1.0 - f.y, f.y, (i >> 1u) == 1);
            if any(tap < vec2(0)) || any(tap >= hist_dims) || bw <= 0.0 {
                continue;
            }
            let g = textureLoad(last_guide, tap, 0);
            if g.w == 0u {
                continue;
            }
            var there = unpack_guide(g);
            there.position += gather.origin_shift.xyz;
            if !same_surface(here, there, view_distance) {
                continue;
            }
            let tap_light = textureLoad(last_light, tap, 0);
            let tap_l1 = textureLoad(last_l1, tap, 0).xyz;
            let tap_moments = textureLoad(last_moments, tap, 0);
            let w = bw * max(surface_match(here, there, view_distance, UPSAMPLE_NORMAL_POWER), 1e-4);
            light += tap_light * w;
            l1 += tap_l1 * w;
            moments += tap_moments * w;
            weight += w;
            bilinear_weight += bw;
            light_min = min(light_min, tap_light.rgb);
            light_max = max(light_max, tap_light.rgb);
            l1_min = min(l1_min, tap_l1);
            l1_max = max(l1_max, tap_l1);
        }

        if weight > 1e-4 {
            light /= weight;
            l1 /= weight;
            moments /= weight;
            if bilinear_weight > 0.999 {
                let cr = catmull_rom_history(here, view_distance, base, f);
                if cr.valid {
                    light = vec4(clamp(cr.l0, light_min, light_max), light.a);
                    l1 = clamp(cr.l1, l1_min, l1_max);
                }
                history_confidence = 1.0;
            } else {
                // Partial 2x2 match on the same surface retains strong history without collapsing frames.
                history_confidence = 0.75 + 0.25 * saturate(bilinear_weight);
            }
        } else {
            // Silhouette fallback (Renzora denoise.wesl:303-325): subpixel camera jitter hops thin
            // distant edges across adjacent cells; keep full history length (`1.0`) on a match so
            // distant bright silhouettes never collapse to 1-2 frames and fizz.
            light = vec4(0.0);
            l1 = vec3(0.0);
            moments = vec4(0.0);
            weight = 0.0;
            let center = base + vec2<i32>(round(f));
            for (var i = 0; i < 9; i++) {
                let tap = center + vec2(i % 3 - 1, i / 3 - 1);
                if any(tap < vec2(0)) || any(tap >= hist_dims) {
                    continue;
                }
                let g = textureLoad(last_guide, tap, 0);
                if g.w == 0u {
                    continue;
                }
                var there = unpack_guide(g);
                there.position += gather.origin_shift.xyz;
                if !same_surface(here, there, view_distance) {
                    continue;
                }
                let d = vec2<f32>(tap) - was;
                let w = max(surface_match(here, there, view_distance, UPSAMPLE_NORMAL_POWER), 1e-4) / (1.0 + dot(d, d));
                light += textureLoad(last_light, tap, 0) * w;
                l1 += textureLoad(last_l1, tap, 0).xyz * w;
                moments += textureLoad(last_moments, tap, 0) * w;
                weight += w;
            }
            if weight > 1e-4 {
                light /= weight;
                l1 /= weight;
                moments /= weight;
                history_confidence = 1.0;
            }
        }
    }

    if history_confidence > 0.0 {
        let ratio = gather.origin_shift.w;
        light = vec4(min(light.rgb * ratio, vec3(MAX_EXPOSED_RADIANCE)), light.a);
        l1 = clamp_l1(l1 * ratio, light.rgb);
        moments = vec4(moments.x * ratio, moments.y * ratio * ratio, moments.z * history_confidence, moments.w);
    } else {
        light = vec4(0.0);
        l1 = vec3(0.0);
        moments = vec4(0.0);
    }

    // Firefly guard once history has non-trivial luminance (Renzora denoise.wesl), applied BEFORE
    // forming L1_y.
    var sample_rgb = sample.rgb;
    if moments.z >= SHORT_HISTORY && luminance(light.rgb) > FIREFLY_FLOOR {
        sample_rgb = clamp_firefly(sample_rgb, light.rgb);
    }
    let lum = luminance(sample_rgb);
    let raw_dir = textureLoad(traced_dir, cell, 0).xyz * 2.0 - 1.0;
    let raw_dir_len = length(raw_dir);
    let ray_dir = select(here.normal, raw_dir / max(raw_dir_len, 1e-6), raw_dir_len > 1e-3);
    let sample_l1 = lum * ray_dir;

    let frames = min(moments.z + 1.0, f32(max(gather.history.z, 1u)));
    let a = 1.0 / frames;
    light = mix(light, vec4(sample_rgb, sky), a);
    l1 = clamp_l1(mix(l1, sample_l1, a), light.rgb);
    let mean = mix(moments.xyw, vec3(lum, lum * lum, hit_dist), a);
    textureStore(light_out, cell, light);
    textureStore(l1_out, cell, vec4(l1, 0.0));
    textureStore(moments_out, cell, vec4(mean.xy, frames, mean.z));

    // Blend spatial 3x3 variance smoothly with temporal moments while history is below FIX_HISTORY
    // so cells that drew several zero-hit rays never collapse `deviation = 0` into dark blotches.
    let temporal_var = max(mean.y - mean.x * mean.x, 0.0);
    var raw_var = temporal_var;
    if frames < FIX_HISTORY {
        let sp = spatial_variance_moments(cell, here, view_distance, size, vp_origin);
        let spatial_var = max(sp.y - sp.x * sp.x, 0.0);
        let t_w = saturate((frames - 1.0) / (FIX_HISTORY - 1.0));
        raw_var = max(mix(spatial_var, temporal_var, t_w), spatial_var * (1.0 - t_w));
    }
    var variance = raw_var / frames;
    if frames < FIX_HISTORY && (gather.history.w & GATHER_SPECK_GUARD) != 0u {
        variance *= mix(3.0, 1.0, saturate((frames - 1.0) / (FIX_HISTORY - 1.0)));
    }
    textureStore(noise_out, cell, vec4(sqrt(variance), 0.0, 0.0, 0.0));
}

// ---- history_fix & a-trous

@group(0) @binding(0) var<uniform> gather_b: GatherUniforms;
// x: tap spacing in cells.
@group(0) @binding(1) var<uniform> blur: vec4<u32>;
@group(0) @binding(2) var guide: texture_2d<u32>;
@group(0) @binding(3) var noise: texture_2d<f32>;
@group(0) @binding(4) var source: texture_2d<f32>;
@group(0) @binding(5) var destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var noise_left: texture_storage_2d<r32float, write>;
// Current frame's temporal moments: z = frames averaged, w = mean hit distance (metres).
@group(0) @binding(7) var moments_b: texture_2d<f32>;
@group(0) @binding(8) var source_l1: texture_2d<f32>;
@group(0) @binding(9) var destination_l1: texture_storage_2d<rgba16float, write>;

// Disocclusion spatial history-fix pre-pass (AC Shadows slide 122 + Oxide Patina `1/sqrt(frames)`):
// combines immediate 3x3 neighbours (eliminating regular-stride subgrid aliasing) with a per-cell
// rotated 12-tap Vogel Poisson disk, fading out smoothly up to `FIX_HISTORY` (12 frames) instead of
// shutting off at a hard 4-frame cliff.
@compute @workgroup_size(8, 8, 1)
fn history_fix(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.xy;
    if any(cell >= gather_b.grid.xy) {
        return;
    }
    let g = textureLoad(guide, cell, 0);
    if g.w == 0u {
        textureStore(destination, cell, vec4(0.0));
        textureStore(destination_l1, cell, vec4(0.0));
        textureStore(noise_left, cell, vec4(0.0));
        return;
    }
    let center = textureLoad(source, cell, 0);
    let center_l1 = textureLoad(source_l1, cell, 0).xyz;
    let deviation = textureLoad(noise, cell, 0).r;
    let cell_moments = textureLoad(moments_b, cell, 0);
    let guarded = (gather_b.history.w & GATHER_SPECK_GUARD) != 0u;
    if !guarded || cell_moments.z >= FIX_HISTORY {
        textureStore(destination, cell, center);
        textureStore(destination_l1, cell, vec4(center_l1, 0.0));
        textureStore(noise_left, cell, vec4(deviation, 0.0, 0.0, 0.0));
        return;
    }
    let here = unpack_guide(g);
    let view_distance = max(distance(gather_b.camera.xyz, here.position), 0.0001);
    let lack = saturate((FIX_HISTORY - cell_moments.z) / (FIX_HISTORY - 1.0));
    let blend = lack * lack;
    let dims = vec2<i32>(gather_b.grid.xy);
    let center_maturity = 1.0 + min(cell_moments.z, 12.0);
    var sum = center * center_maturity;
    var sum_l1 = center_l1 * center_maturity;
    var weight = center_maturity;
    let c_lum = luminance(center.rgb);
    var mom1 = c_lum * center_maturity;
    var mom2 = c_lum * c_lum * center_maturity;

    // 1) Immediate 3x3 ring (couples adjacent pixels so no subgrid modulation can form).
    for (var ny = -1; ny <= 1; ny++) {
        for (var nx = -1; nx <= 1; nx++) {
            if nx == 0 && ny == 0 {
                continue;
            }
            let tap = vec2<i32>(cell) + vec2(nx, ny);
            if any(tap < vec2(0)) || any(tap >= dims) {
                continue;
            }
            let tg = textureLoad(guide, tap, 0);
            if tg.w == 0u {
                continue;
            }
            let there = unpack_guide(tg);
            let sm = surface_match(here, there, view_distance, BLUR_NORMAL_POWER);
            if sm <= 1e-4 {
                continue;
            }
            let tap_moments = textureLoad(moments_b, tap, 0);
            let w = sm * (1.0 + min(tap_moments.z, 12.0));
            let tl = textureLoad(source, tap, 0);
            let l = luminance(tl.rgb);
            sum += tl * w;
            sum_l1 += textureLoad(source_l1, tap, 0).xyz * w;
            weight += w;
            mom1 += l * w;
            mom2 += l * l * w;
        }
    }

    // 2) Per-cell-rotated 12-tap Vogel Poisson disk reaching matured neighbours across wide reveals.
    let max_radius = mix(2.5, 16.0, lack);
    let hash_ang = fract(dot(vec2<f32>(cell), vec2(0.06711056, 0.00583715)) * 52.9829189 + f32(gather_b.grid.w & 31u) * 0.61803399) * 6.2831853;
    for (var k = 0u; k < 12u; k += 1u) {
        let r = sqrt((f32(k) + 0.5) / 12.0) * max_radius;
        let ang = f32(k) * GOLDEN_ANGLE + hash_ang;
        let offset = vec2<i32>(round(vec2(cos(ang), sin(ang)) * r));
        if all(abs(offset) <= vec2(1)) {
            continue;
        }
        let tap = vec2<i32>(cell) + offset;
        if any(tap < vec2(0)) || any(tap >= dims) {
            continue;
        }
        let tg = textureLoad(guide, tap, 0);
        if tg.w == 0u {
            continue;
        }
        let there = unpack_guide(tg);
        let sm = surface_match(here, there, view_distance, BLUR_NORMAL_POWER);
        if sm <= 1e-4 {
            continue;
        }
        let tap_moments = textureLoad(moments_b, tap, 0);
        let spatial = exp(-0.5 * (r / max(max_radius * 0.75, 1.0)) * (r / max(max_radius * 0.75, 1.0)));
        let w = sm * spatial * (1.0 + min(tap_moments.z, 12.0));
        let tl = textureLoad(source, tap, 0);
        let l = luminance(tl.rgb);
        sum += tl * w;
        sum_l1 += textureLoad(source_l1, tap, 0).xyz * w;
        weight += w;
        mom1 += l * w;
        mom2 += l * l * w;
    }

    let filled_l0 = sum / weight;
    let filled_l1 = sum_l1 / weight;
    let out_l0 = mix(center, filled_l0, blend);
    let out_l1 = clamp_l1(mix(center_l1, filled_l1, blend), out_l0.rgb);
    let mean_l = mom1 / weight;
    let fix_dev = sqrt(max(mom2 / weight - mean_l * mean_l, 0.0)) * lack;
    textureStore(destination, cell, out_l0);
    textureStore(destination_l1, cell, vec4(out_l1, 0.0));
    textureStore(noise_left, cell, vec4(max(deviation, fix_dev), 0.0, 0.0, 0.0));
}

// Young-history lone-speck clamp (`frames < SPECK_MAX_FRAMES` only): compares ONLY `same_surface`
// neighbours (leaving narrow <3-neighbour distant pillars/trim untouched so 1-cell distant bright
// features never strobe under TAA/DLSS subpixel jitter, and turning off completely once converged).
fn suppress_speck(cell: vec2<u32>, here: Surface, view_distance: f32, center: vec3<f32>, frames: f32) -> vec3<f32> {
    if frames >= SPECK_MAX_FRAMES {
        return center;
    }
    var peak = 0.0;
    var same_count = 0u;
    let dims = vec2<i32>(gather_b.grid.xy);
    for (var i = 0; i < 9; i++) {
        let tap = vec2<i32>(cell) + vec2(i % 3 - 1, i / 3 - 1);
        if i == 4 || any(tap < vec2(0)) || any(tap >= dims) {
            continue;
        }
        let tg = textureLoad(guide, tap, 0);
        if tg.w == 0u {
            continue;
        }
        let there = unpack_guide(tg);
        if !same_surface(here, there, view_distance) {
            continue;
        }
        same_count += 1u;
        peak = max(peak, luminance(textureLoad(source, tap, 0).rgb));
    }
    if same_count < 3u {
        return center;
    }
    let lum = luminance(center);
    let age_mult = mix(SPECK_LIMIT, 6.0, saturate((frames - 1.0) / (SPECK_MAX_FRAMES - 1.0)));
    let limit = peak * age_mult + SPECK_FLOOR;
    return select(center, center * (limit / max(lum, 1e-9)), lum > limit);
}

@compute @workgroup_size(8, 8, 1)
fn atrous(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.xy;
    if any(cell >= gather_b.grid.xy) {
        return;
    }
    let g = textureLoad(guide, cell, 0);
    if g.w == 0u {
        textureStore(destination, cell, vec4(0.0));
        textureStore(destination_l1, cell, vec4(0.0));
        textureStore(noise_left, cell, vec4(0.0));
        return;
    }
    let here = unpack_guide(g);
    let view_distance = max(distance(gather_b.camera.xyz, here.position), 0.0001);
    let guarded = (gather_b.history.w & GATHER_SPECK_GUARD) != 0u;
    let cell_moments = textureLoad(moments_b, cell, 0);
    var center = textureLoad(source, cell, 0);
    var center_l1 = textureLoad(source_l1, cell, 0).xyz;
    if guarded && blur.x == 1u && cell_moments.z < SPECK_MAX_FRAMES {
        let raw_lum = luminance(center.rgb);
        center = vec4(suppress_speck(cell, here, view_distance, center.rgb, cell_moments.z), center.a);
        let speck_scale = select(1.0, luminance(center.rgb) / max(raw_lum, 1e-9), raw_lum > 1e-9);
        center_l1 *= speck_scale;
    }
    let lum = luminance(center.rgb);
    let deviation = textureLoad(noise, cell, 0).r;
    // View-distance-normalized screen-cell contact radius (NRD ReBLUR style): tightens blur in close
    // contact crevices without shutting off spatial denoising on foreshortened hallway/street walls.
    let norm_hit = saturate(cell_moments.w / max(0.08 * view_distance, 0.25));
    let max_cell_radius = mix(MIN_CELL_BLUR_RADIUS, MAX_CELL_BLUR_RADIUS, norm_hit);
    let age = saturate((cell_moments.z - 1.0) / (FIX_HISTORY - 1.0));
    let pass_div = select(f32(blur.x), 1.0, guarded);
    let kernel = array<f32, 3>(3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0);
    let step = i32(blur.x);
    let c_w = kernel[0] * kernel[0];
    var sum = center * c_w;
    var sum_l1 = center_l1 * c_w;
    var weight = c_w;
    var variance = deviation * deviation * weight * weight;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let offset_cells = vec2(x, y) * step;
            let tap = vec2<i32>(cell) + offset_cells;
            if (x == 0 && y == 0) || any(tap < vec2(0)) || any(tap >= vec2<i32>(gather_b.grid.xy)) {
                continue;
            }
            let tg = textureLoad(guide, tap, 0);
            if tg.w == 0u {
                continue;
            }
            let there = unpack_guide(tg);
            let light = textureLoad(source, tap, 0);
            let tap_lum = luminance(light.rgb);
            let tap_deviation = textureLoad(noise, tap, 0).r;
            let pair_lum = max(lum, tap_lum);
            let pair_dev = max(deviation, tap_deviation);
            let sigma = max(LUMINANCE_SIGMA * max(pair_dev, NOISE_FLOOR * pair_lum) / pass_div + 1e-3, 1e-4);
            let lum_w = mix(1.0, exp(-abs(lum - tap_lum) / sigma), age);
            let cell_ratio = length(vec2<f32>(offset_cells)) / max_cell_radius;
            let hit_w = mix(1.0, exp(-0.5 * cell_ratio * cell_ratio), age);
            let w = kernel[abs(x)] * kernel[abs(y)]
                * surface_match(here, there, view_distance, BLUR_NORMAL_POWER)
                * hit_w
                * lum_w;
            sum += light * w;
            sum_l1 += textureLoad(source_l1, tap, 0).xyz * w;
            weight += w;
            variance += tap_deviation * tap_deviation * w * w;
        }
    }
    let out_l0 = sum / weight;
    let out_l1 = clamp_l1(sum_l1 / weight, out_l0.rgb);
    textureStore(destination, cell, out_l0);
    textureStore(destination_l1, cell, vec4(out_l1, 0.0));
    textureStore(noise_left, cell, vec4(select(deviation, sqrt(variance) / weight, guarded), 0.0, 0.0, 0.0));
}

// ---- upsample

@group(0) @binding(4) var guide_u: texture_2d<u32>;
@group(0) @binding(5) var light_u: texture_2d<f32>;
// rgb: pre-exposed irradiance / pi, a: sky share; a < 0: no surface in the prepass here.
@group(0) @binding(6) var full_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var l1_u: texture_2d<f32>;
@group(0) @binding(8) var moments_u: texture_2d<f32>;
// xyz: pre-exposed L1 luminance vector, a: mean hit distance (metres).
@group(0) @binding(9) var full_l1_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn upsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = view.main_pass_viewport.zw;
    let pixel = id.xy;
    if any(pixel >= vec2<u32>(size)) {
        return;
    }
    let texel = pixel + vec2<u32>(view.main_pass_viewport.xy);
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(full_out, pixel, vec4(0.0, 0.0, 0.0, -1.0));
        textureStore(full_l1_out, pixel, vec4(0.0));
        return;
    }
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let here = Surface(view_position(pixel, size, depth, view.world_from_clip), normal);
    let view_distance = max(distance(gather.camera.xyz, here.position), 0.0001);
    let place = pixel_to_cell(vec2<f32>(pixel), gather.grid.z, gather.jitter.xy);
    let base = vec2<i32>(floor(place));
    let f = fract(place);
    let last = vec2<i32>(gather.grid.xy) - 1;
    var sum = vec4(0.0);
    var sum_l1 = vec4(0.0);
    var weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let tap = clamp(base + vec2(i & 1, i >> 1u), vec2(0), last);
        let g = textureLoad(guide_u, tap, 0);
        if g.w == 0u {
            continue;
        }
        let w = select(1.0 - f.x, f.x, (i & 1) == 1) * select(1.0 - f.y, f.y, (i >> 1u) == 1)
            * surface_match(here, unpack_guide(g), view_distance, UPSAMPLE_NORMAL_POWER);
        sum += textureLoad(light_u, tap, 0) * w;
        let tap_l1 = textureLoad(l1_u, tap, 0).xyz;
        let tap_dist = textureLoad(moments_u, tap, 0).w;
        sum_l1 += vec4(tap_l1, tap_dist) * w;
        weight += w;
    }
    if weight <= 1e-4 {
        // No 2x2 cell matched strictly: blend matching cells in 3x3 smoothly, and if all 9 still
        // fail strict match, fall back to smooth soft-exponential plane + normal + proximity weights.
        var strict_sum = vec4(0.0);
        var strict_l1 = vec4(0.0);
        var strict_weight = 0.0;
        var soft_sum = vec4(0.0);
        var soft_l1 = vec4(0.0);
        var soft_weight = 0.0;
        let center = clamp(vec2<i32>(round(place)), vec2(0), last);
        for (var i = 0; i < 9; i++) {
            let tap = clamp(center + vec2(i % 3 - 1, i / 3 - 1), vec2(0), last);
            let g = textureLoad(guide_u, tap, 0);
            if g.w == 0u {
                continue;
            }
            let there = unpack_guide(g);
            let tap_light = textureLoad(light_u, tap, 0);
            let tap_l1_d = vec4(textureLoad(l1_u, tap, 0).xyz, textureLoad(moments_u, tap, 0).w);
            let d = vec2<f32>(tap) - place;
            let dist_sq = dot(d, d);
            let m = surface_match(here, there, view_distance, UPSAMPLE_NORMAL_POWER) / (1.0 + dist_sq);
            strict_sum += tap_light * m;
            strict_l1 += tap_l1_d * m;
            strict_weight += m;

            let plane = abs(dot(here.normal, there.position - here.position)) / view_distance;
            let n_diff = 1.0 - clamp(dot(here.normal, there.normal), -1.0, 1.0);
            let sw = exp(-plane * SOFT_PLANE_SHARPNESS - n_diff * SOFT_NORMAL_SHARPNESS - dist_sq * 0.5) + 1e-6;
            soft_sum += tap_light * sw;
            soft_l1 += tap_l1_d * sw;
            soft_weight += sw;
        }
        if strict_weight > 1e-4 {
            sum = strict_sum;
            sum_l1 = strict_l1;
            weight = strict_weight;
        } else {
            sum = soft_sum;
            sum_l1 = soft_l1;
            weight = soft_weight;
        }
    }
    let inv_w = 1.0 / max(weight, 1e-6);
    let out_l0 = sum * inv_w;
    let out_l1_d = sum_l1 * inv_w;
    textureStore(full_out, pixel, out_l0);
    textureStore(full_l1_out, pixel, vec4(clamp_l1(out_l1_d.xyz, out_l0.rgb), out_l1_d.w));
}

// ---- debug_history (`gi.debug = history`): heat map of accumulated gather history length.

@group(0) @binding(3) var moments_h: texture_2d<f32>;
@group(0) @binding(4) var full_h_out: texture_storage_2d<rgba16float, write>;

fn history_heat(t_in: f32) -> vec3<f32> {
    let t = saturate(t_in);
    let c0 = vec3(0.05, 0.10, 0.80);
    let c1 = vec3(0.00, 0.80, 0.90);
    let c2 = vec3(0.10, 0.85, 0.20);
    let c3 = vec3(0.95, 0.85, 0.10);
    let c4 = vec3(0.95, 0.20, 0.05);
    if t < 0.25 {
        return mix(c0, c1, t * 4.0);
    }
    if t < 0.50 {
        return mix(c1, c2, (t - 0.25) * 4.0);
    }
    if t < 0.75 {
        return mix(c2, c3, (t - 0.50) * 4.0);
    }
    return mix(c3, c4, (t - 0.75) * 4.0);
}

@compute @workgroup_size(8, 8, 1)
fn debug_history(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = view.main_pass_viewport.zw;
    let pixel = id.xy;
    if any(pixel >= vec2<u32>(size)) {
        return;
    }
    let texel = pixel + vec2<u32>(view.main_pass_viewport.xy);
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(full_h_out, pixel, vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    let place = pixel_to_cell(vec2<f32>(pixel), gather.grid.z, gather.jitter.xy);
    let cell = clamp(vec2<i32>(round(place)), vec2(0), vec2<i32>(gather.grid.xy) - 1);
    let frames = textureLoad(moments_h, cell, 0).z;
    let ratio = frames / f32(max(gather.history.z, 1u));
    textureStore(full_h_out, pixel, vec4(history_heat(ratio), 1.0));
}
