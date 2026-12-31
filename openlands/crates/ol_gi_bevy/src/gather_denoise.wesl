// GI final gather, denoise and upsample (docs/specs/gi-final-gather.md). Ported, diffuse only, from Renzora `renzora/engine`
// 056869987bfe21d16f6b8591d52fc2cb39157f2b `bevy/crates/bevy_solari/src/realtime/denoise.wesl` (MIT or Apache-2.0): the temporal half of
// SVGF (Schied et al. 2017), an edge-avoiding a-trous blur (Dammertz et al. 2010) and a plane- and normal-matched upsample. Ours: the
// prepass instead of a G-buffer, the last guide kept instead of the last G-buffer, sky share and hit distance carried along.

import bevy_render::view::View;
import super::gather_types::{GatherUniforms, Surface, cell_pixel, pixel_to_cell, view_position, pack_guide, unpack_guide, GATHER_RESET, GATHER_SPECK_GUARD, GATHER_SKY_DISTANCE};

// tunables: const (surface matching of the port: same plane within this share of the view distance)
const PLANE_TOLERANCE: f32 = 0.01;
// tunables: const (surface matching of the port: normals within about 25 degrees)
const NORMAL_COS: f32 = 0.9;
// tunables: const (surface matching of the port)
const PLANE_SHARPNESS: f32 = 100.0;
// tunables: const (surface matching of the port)
const BLUR_NORMAL_POWER: f32 = 64.0;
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

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

fn surface_match(a: Surface, b: Surface, view_distance: f32, power: f32) -> f32 {
    let plane = abs(dot(a.normal, b.position - a.position)) / view_distance;
    return exp(-plane * PLANE_SHARPNESS) * pow(max(dot(a.normal, b.normal), 0.0), power);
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
// rgb: mean light, a: mean sky share.
@group(0) @binding(10) var light_out: texture_storage_2d<rgba16float, write>;
// x, y: mean luminance and its square, z: frames averaged, w: mean distance to the hit (sky counts as GATHER_SKY_DISTANCE).
@group(0) @binding(11) var moments_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(12) var noise_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.xy;
    if any(cell >= gather.grid.xy) {
        return;
    }
    let size = view.main_pass_viewport.zw;
    let pixel = cell_pixel(cell, gather.grid.z, vec2<u32>(size));
    let texel = pixel + vec2<u32>(view.main_pass_viewport.xy);
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(guide_out, cell, vec4(0u));
        textureStore(light_out, cell, vec4(0.0));
        textureStore(moments_out, cell, vec4(0.0));
        textureStore(noise_out, cell, vec4(0.0));
        return;
    }
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let here = Surface(view_position(pixel, size, depth, view.world_from_clip), normal);
    let view_distance = max(distance(gather.camera.xyz, here.position), 0.0001);
    textureStore(guide_out, cell, pack_guide(here));

    let sample = textureLoad(traced, cell, 0);
    let sky = select(0.0, 1.0, sample.a >= GATHER_SKY_DISTANCE * 0.9);
    let lum = luminance(sample.rgb);

    // Four taps where the surface was, each only if it is still this surface; else the nine round it, for silhouettes under jitter.
    var light = vec4(0.0);
    var moments = vec4(0.0);
    var weight = 0.0;
    if (gather.history.w & GATHER_RESET) == 0u {
        let motion = textureLoad(motion_vectors, texel, 0).xy;
        let was = pixel_to_cell(vec2<f32>(pixel) - motion * size, gather.grid.z);
        let base = vec2<i32>(floor(was));
        let f = fract(was);
        for (var pass_no = 0; pass_no < 2 && weight <= 0.01; pass_no++) {
            let wide = pass_no == 1;
            let count = select(4, 9, wide);
            for (var i = 0; i < count; i++) {
                var tap = base + vec2(i & 1, i >> 1u);
                var w = select(1.0 - f.x, f.x, (i & 1) == 1) * select(1.0 - f.y, f.y, (i >> 1u) == 1);
                if wide {
                    tap = base + vec2<i32>(round(f)) + vec2(i % 3 - 1, i / 3 - 1);
                    w = 1.0;
                }
                if any(tap < vec2(0)) || any(tap >= vec2<i32>(gather.history.xy)) || w <= 0.0 {
                    continue;
                }
                let g = textureLoad(last_guide, tap, 0);
                if g.w == 0u {
                    continue;
                }
                var there = unpack_guide(g);
                there.position += gather.origin_shift.xyz;
                if abs(dot(here.normal, there.position - here.position)) > PLANE_TOLERANCE * view_distance
                    || dot(here.normal, there.normal) < NORMAL_COS {
                    continue;
                }
                light += textureLoad(last_light, tap, 0) * w;
                moments += textureLoad(last_moments, tap, 0) * w;
                weight += w;
            }
        }
    }
    if weight > 0.01 {
        light /= weight;
        moments /= weight;
        moments.z *= saturate(weight);
    } else {
        light = vec4(0.0);
        moments = vec4(0.0);
    }

    let frames = min(moments.z + 1.0, f32(max(gather.history.z, 1u)));
    let a = 1.0 / frames;
    light = mix(light, vec4(sample.rgb, sky), a);
    let mean = mix(moments.xyw, vec3(lum, lum * lum, sample.a), a);
    textureStore(light_out, cell, light);
    textureStore(moments_out, cell, vec4(mean.xy, frames, mean.z));

    // Noise of the mean: from the frames, or from the neighbours while there are few.
    var spread = vec2(mean.x, mean.y);
    if frames < SHORT_HISTORY {
        var sum = vec2(0.0);
        for (var i = 0; i < 9; i++) {
            let tap = clamp(vec2<i32>(cell) + vec2(i % 3 - 1, i / 3 - 1), vec2(0), vec2<i32>(gather.grid.xy) - 1);
            let l = luminance(textureLoad(traced, tap, 0).rgb);
            sum += vec2(l, l * l);
        }
        spread = sum / 9.0;
    }
    var variance = max(spread.y - spread.x * spread.x, 0.0) / frames;
    // Nine samples say little of the noise of a cell just seen: the blur is told to expect more, so it is widest there.
    if frames < SHORT_HISTORY && (gather.history.w & GATHER_SPECK_GUARD) != 0u {
        variance *= SHORT_HISTORY / frames;
    }
    textureStore(noise_out, cell, vec4(sqrt(variance), 0.0, 0.0, 0.0));
}

// ---- a-trous

@group(0) @binding(0) var<uniform> gather_b: GatherUniforms;
// x: tap spacing in cells.
@group(0) @binding(1) var<uniform> blur: vec4<u32>;
@group(0) @binding(2) var guide: texture_2d<u32>;
@group(0) @binding(3) var noise: texture_2d<f32>;
@group(0) @binding(4) var source: texture_2d<f32>;
@group(0) @binding(5) var destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var noise_left: texture_storage_2d<r32float, write>;

// `center` held to SPECK_LIMIT times the brightest of its eight neighbours in the accumulated light, before any blur: the edge stop
// would guard a lone bright cell as an edge. Only what is shown; the history keeps its value.
fn suppress_speck(cell: vec2<u32>, center: vec3<f32>) -> vec3<f32> {
    var peak = 0.0;
    for (var i = 0; i < 9; i++) {
        let tap = vec2<i32>(cell) + vec2(i % 3 - 1, i / 3 - 1);
        if i == 4 || any(tap < vec2(0)) || any(tap >= vec2<i32>(gather_b.grid.xy)) || textureLoad(guide, tap, 0).w == 0u {
            continue;
        }
        peak = max(peak, luminance(textureLoad(source, tap, 0).rgb));
    }
    let lum = luminance(center);
    let limit = peak * SPECK_LIMIT;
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
        textureStore(noise_left, cell, vec4(0.0));
        return;
    }
    let here = unpack_guide(g);
    let view_distance = max(distance(gather_b.camera.xyz, here.position), 0.0001);
    let guarded = (gather_b.history.w & GATHER_SPECK_GUARD) != 0u;
    var center = textureLoad(source, cell, 0);
    if guarded && blur.x == 1u {
        center = vec4(suppress_speck(cell, center.rgb), center.a);
    }
    let lum = luminance(center.rgb);
    let deviation = textureLoad(noise, cell, 0).r;
    // Each pass has less noise left to excuse a difference: what the last pass left, or without the guard half per pass (Dammertz).
    let sigma = max(LUMINANCE_SIGMA * max(deviation, NOISE_FLOOR * lum) / select(f32(blur.x), 1.0, guarded), 1e-6);
    let kernel = array<f32, 3>(3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0);
    let step = i32(blur.x);
    var sum = center * kernel[0] * kernel[0];
    var weight = kernel[0] * kernel[0];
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
            let light = textureLoad(source, tap, 0);
            let w = kernel[abs(x)] * kernel[abs(y)]
                * surface_match(here, unpack_guide(tg), view_distance, BLUR_NORMAL_POWER)
                * exp(-abs(lum - luminance(light.rgb)) / sigma);
            sum += light * w;
            weight += w;
            let tap_deviation = textureLoad(noise, tap, 0).r;
            variance += tap_deviation * tap_deviation * w * w;
        }
    }
    textureStore(destination, cell, sum / weight);
    textureStore(noise_left, cell, vec4(select(deviation, sqrt(variance) / weight, guarded), 0.0, 0.0, 0.0));
}

// ---- upsample

@group(0) @binding(4) var guide_u: texture_2d<u32>;
@group(0) @binding(5) var light_u: texture_2d<f32>;
// rgb: irradiance / pi, a: sky share; a < 0: no surface in the prepass here.
@group(0) @binding(6) var full_out: texture_storage_2d<rgba16float, write>;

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
        return;
    }
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let here = Surface(view_position(pixel, size, depth, view.world_from_clip), normal);
    let view_distance = max(distance(gather.camera.xyz, here.position), 0.0001);
    let place = pixel_to_cell(vec2<f32>(pixel), gather.grid.z);
    let base = vec2<i32>(floor(place));
    let f = fract(place);
    let last = vec2<i32>(gather.grid.xy) - 1;
    var sum = vec4(0.0);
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
        weight += w;
    }
    if weight <= 1e-4 {
        // No cell of this surface next to it: the likest of the nine, however unlike.
        var best = -1.0;
        let center = vec2<i32>(round(place));
        for (var i = 0; i < 9; i++) {
            let tap = clamp(center + vec2(i % 3 - 1, i / 3 - 1), vec2(0), last);
            let g = textureLoad(guide_u, tap, 0);
            if g.w == 0u {
                continue;
            }
            let m = surface_match(here, unpack_guide(g), view_distance, UPSAMPLE_NORMAL_POWER);
            if m > best {
                best = m;
                sum = textureLoad(light_u, tap, 0);
                weight = 1.0;
            }
        }
    }
    textureStore(full_out, pixel, sum / max(weight, 1e-6));
}
