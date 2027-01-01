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
// tunables: const (frames before the moments say anything; the port's)
const SHORT_HISTORY: f32 = 4.0;
// tunables: const (edge stop in multiples of the noise; the port's)
const LUMINANCE_SIGMA: f32 = 4.0;
// tunables: const (noise estimate's floor, share of the luminance; the port's)
const NOISE_FLOOR: f32 = 0.05;
// tunables: const (brightest neighbours' multiple a cell may show; the port's)
const SPECK_LIMIT: f32 = 1.5;
// tunables: const (dark-corner additive floor in exposed luminance so sparse valid hits are not crushed)
const SPECK_FLOOR: f32 = 0.005;
// tunables: const (numerical blow-up guard once history is established; Renzora denoise.wesl)
const FIREFLY_LIMIT: f32 = 1024.0;
// tunables: const (firefly additive floor in exposed luminance; Renzora denoise.wesl)
const FIREFLY_FLOOR: f32 = 0.01;
// tunables: const (hit-distance world-space blur radius multiplier for contact shadow preservation)
const HIT_DIST_RADIUS_SCALE: f32 = 1.5;
// tunables: const (minimum world-space blur radius in metres so tight crevices still denoise)
const HIT_DIST_MIN_RADIUS: f32 = 0.15;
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

// 4x4 Catmull-Rom resample of `last_light.rgb` and `last_l1.xyz` at `base + f` when every tap in
// the 4x4 footprint lies on `here`'s plane & normal.
fn catmull_rom_history(here: Surface, view_distance: f32, base: vec2<i32>, f: vec2<f32>) -> CatmullRomResult {
    let wx = catmull_rom_weights(f.x);
    let wy = catmull_rom_weights(f.y);
    let dims = vec2<i32>(gather.history.xy);
    var sum_l0 = vec3(0.0);
    var sum_l1 = vec3(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let tap = base + vec2(x - 1, y - 1);
            if any(tap < vec2(0)) || any(tap >= dims) {
                return CatmullRomResult(vec3(0.0), vec3(0.0), false);
            }
            let g = textureLoad(last_guide, tap, 0);
            if g.w == 0u {
                return CatmullRomResult(vec3(0.0), vec3(0.0), false);
            }
            var there = unpack_guide(g);
            there.position += gather.origin_shift.xyz;
            if !same_surface(here, there, view_distance) {
                return CatmullRomResult(vec3(0.0), vec3(0.0), false);
            }
            let k = wx[x] * wy[y];
            sum_l0 += textureLoad(last_light, tap, 0).rgb * k;
            sum_l1 += textureLoad(last_l1, tap, 0).xyz * k;
        }
    }
    return CatmullRomResult(sum_l0, sum_l1, true);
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
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let here = Surface(view_position(pixel, size, depth, view.world_from_clip), normal);
    let view_distance = max(distance(gather.camera.xyz, here.position), 0.0001);
    textureStore(guide_out, cell, pack_guide(here));

    let sample = textureLoad(traced, cell, 0);
    let sky = select(0.0, 1.0, sample.a >= GATHER_SKY_DISTANCE * 0.9);

    // 2x2 bilinear reprojection against last frame's jittered grid; if all 4 taps fail (silhouette
    // under jitter), search the 3x3 neighborhood with plane/normal weighting and bounded confidence.
    var light = vec4(0.0);
    var l1 = vec3(0.0);
    var moments = vec4(0.0);
    var weight = 0.0;
    var bilinear_weight = 0.0;
    var valid_taps = 0u;
    var light_min = vec3(1e30);
    var light_max = vec3(0.0);
    var l1_min = vec3(1e30);
    var l1_max = vec3(-1e30);
    var history_confidence = 0.0;
    if (gather.history.w & GATHER_RESET) == 0u {
        let motion = textureLoad(motion_vectors, texel, 0).xy;
        let was = pixel_to_cell(vec2<f32>(pixel) - motion * size, gather.grid.z, gather.jitter.zw);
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
            valid_taps += 1u;
            light_min = min(light_min, tap_light.rgb);
            light_max = max(light_max, tap_light.rgb);
            l1_min = min(l1_min, tap_l1);
            l1_max = max(l1_max, tap_l1);
        }

        if weight > 1e-4 {
            light /= weight;
            l1 /= weight;
            moments /= weight;
            if valid_taps == 4u && bilinear_weight > 0.999 {
                let cr = catmull_rom_history(here, view_distance, base, f);
                if cr.valid {
                    light = vec4(clamp(cr.l0, light_min, light_max), light.a);
                    l1 = clamp(cr.l1, l1_min, l1_max);
                }
                history_confidence = 1.0;
            } else {
                // Partial 2x2 match on the same surface keeps at least half its history.
                history_confidence = 0.5 + 0.5 * saturate(bilinear_weight);
            }
        } else {
            // Silhouette fallback: search 3x3 around the nearest cell, weighted by surface match
            // and screen proximity, with history confidence strictly below a direct 2x2 match.
            light = vec4(0.0);
            l1 = vec3(0.0);
            moments = vec4(0.0);
            weight = 0.0;
            var matched = 0.0;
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
                matched += 1.0;
            }
            if weight > 1e-4 {
                light /= weight;
                l1 /= weight;
                moments /= weight;
                history_confidence = 0.25 + 0.25 * saturate(matched / 4.0);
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
    // forming L1_y. Skip while history is still near zero so 1:1 reprojected cells whose first 4
    // rays hit shadow are never strangled on their first valid sunlit hit.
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
    let mean = mix(moments.xyw, vec3(lum, lum * lum, sample.a), a);
    textureStore(light_out, cell, light);
    textureStore(l1_out, cell, vec4(l1, 0.0));
    textureStore(moments_out, cell, vec4(mean.xy, frames, mean.z));

    // Noise of the mean: from temporal moments, or same-surface 3x3 neighbours while history is short.
    var spread = vec2(mean.x, mean.y);
    if frames < SHORT_HISTORY {
        spread = spatial_variance_moments(cell, here, view_distance, size, vp_origin);
    }
    var variance = max(spread.y - spread.x * spread.x, 0.0) / frames;
    if frames < SHORT_HISTORY && (gather.history.w & GATHER_SPECK_GUARD) != 0u {
        variance *= SHORT_HISTORY / frames;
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

// SVGF disocclusion spatial history-fix pre-pass: converged cells (frames >= SHORT_HISTORY) pass
// through untouched; newly revealed cells gather a wide strided 7x7 plane-matched kernel boosted
// by tap history maturity so converged wall neighbours flood-fill disoccluded strips before a-trous.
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
    if !guarded || cell_moments.z >= SHORT_HISTORY {
        textureStore(destination, cell, center);
        textureStore(destination_l1, cell, vec4(center_l1, 0.0));
        textureStore(noise_left, cell, vec4(deviation, 0.0, 0.0, 0.0));
        return;
    }
    let here = unpack_guide(g);
    let view_distance = max(distance(gather_b.camera.xyz, here.position), 0.0001);
    let stride = max(i32(ceil((SHORT_HISTORY - cell_moments.z) * 3.0)), 1);
    let dims = vec2<i32>(gather_b.grid.xy);
    let center_maturity = 1.0 + min(cell_moments.z, 8.0);
    var sum = center * center_maturity;
    var sum_l1 = center_l1 * center_maturity;
    var weight = center_maturity;
    for (var y = -3; y <= 3; y++) {
        for (var x = -3; x <= 3; x++) {
            if x == 0 && y == 0 {
                continue;
            }
            let tap = vec2<i32>(cell) + vec2(x, y) * stride;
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
            let spatial = exp(-0.1 * f32(x * x + y * y));
            let w = sm * spatial * (1.0 + min(tap_moments.z, 8.0));
            sum += textureLoad(source, tap, 0) * w;
            sum_l1 += textureLoad(source_l1, tap, 0).xyz * w;
            weight += w;
        }
    }
    let out_l0 = sum / weight;
    let out_l1 = clamp_l1(sum_l1 / weight, out_l0.rgb);
    textureStore(destination, cell, out_l0);
    textureStore(destination_l1, cell, vec4(out_l1, 0.0));
    textureStore(noise_left, cell, vec4(deviation, 0.0, 0.0, 0.0));
}

// `center` held to SPECK_LIMIT times its neighbourhood reference plus SPECK_FLOOR in the
// accumulated light, before any a-trous pass: the edge stop would guard a lone bright cell as an
// edge. Uses the 2nd-brightest neighbour on frame 1 (frames < 2) and the brightest (Renzora's
// rule) once history_fix + temporal accumulation have filled neighbours, so sparse valid hits are
// never crushed into dark patches. Only what is shown is clamped; history stays unbiased.
fn suppress_speck(cell: vec2<u32>, center: vec3<f32>, frames: f32) -> vec3<f32> {
    var t0 = 0.0;
    var t1 = 0.0;
    for (var i = 0; i < 9; i++) {
        let tap = vec2<i32>(cell) + vec2(i % 3 - 1, i / 3 - 1);
        if i == 4 || any(tap < vec2(0)) || any(tap >= vec2<i32>(gather_b.grid.xy)) || textureLoad(guide, tap, 0).w == 0u {
            continue;
        }
        let l = luminance(textureLoad(source, tap, 0).rgb);
        if l > t0 {
            t1 = t0;
            t0 = l;
        } else if l > t1 {
            t1 = l;
        }
    }
    let ref_lum = select(t0, t1, frames < 2.0);
    let lum = luminance(center);
    let limit = ref_lum * SPECK_LIMIT + SPECK_FLOOR;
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
    if guarded && blur.x == 1u {
        let raw_lum = luminance(center.rgb);
        center = vec4(suppress_speck(cell, center.rgb, cell_moments.z), center.a);
        let speck_scale = select(1.0, luminance(center.rgb) / max(raw_lum, 1e-9), raw_lum > 1e-9);
        center_l1 *= speck_scale;
    }
    let lum = luminance(center.rgb);
    let deviation = textureLoad(noise, cell, 0).r;
    // Mean hit distance tightens the spatial radius near short-hit crevices once history is reliable;
    // luminance edge-stopping ramps in with `age` (0 at frame 1 -> 1 at SHORT_HISTORY) so young
    // 1-spp shadow clusters never lock into dark islands across a-trous passes.
    let hit_radius = max(cell_moments.w * HIT_DIST_RADIUS_SCALE, HIT_DIST_MIN_RADIUS);
    let age = saturate((cell_moments.z - 1.0) / (SHORT_HISTORY - 1.0));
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
            let tap = vec2<i32>(cell) + vec2(x, y) * step;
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
            let world_dist = length(there.position - here.position);
            let hit_ratio = world_dist / hit_radius;
            let hit_w = mix(1.0, exp(-0.5 * hit_ratio * hit_ratio), age);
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
