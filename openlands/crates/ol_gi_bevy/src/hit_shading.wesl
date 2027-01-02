// What a GI ray finds: a hit lit by the sun, the light list, its own emission and last frame's probes, or the sky. Shared by the
// probe update (probe_update.wesl) and the final gather (gather_trace.wesl), with the parts of the bind group it reads (group 1).

import bevy_solari::scene::bindings::{
    trace_ray, resolve_ray_hit_full_lod, resolve_triangle_data_full,
    light_sources, LIGHT_SOURCE_KIND_DIRECTIONAL, RAY_T_MIN, RAY_T_MAX,
};
import bevy_solari::scene::sampling::sample_environment_map_light;

enable wgpu_ray_query;

struct GiCascade {
    // xyz: grid min corner in render space (probe (0,0,0) sits half a spacing inside); w: spacing.
    origin_spacing: vec4<f32>,
    // xyz: probes per axis; w: atlas tile row offset (tiles along Y).
    dims_row_offset: vec4<u32>,
    // xyz: toroidal scroll offset (0..dims); w: base linear probe index in history & state buffers.
    scroll_base: vec4<u32>,
}

struct GiUniforms {
    // x: active cascade count (1..=4), y: rays per probe, z: light count, w: flags.
    counts: vec4<u32>,
    // xyz: direction to the sun; w: hysteresis.
    sun_dir_hysteresis: vec4<f32>,
    // rgb: sun irradiance at normal incidence (colour x illuminance); w: hysteresis of probes
    // within a changed light's range.
    sun_irradiance: vec4<f32>,
    // This frame's direction rotation, columns.
    rotation_x: vec4<f32>,
    rotation_y: vec4<f32>,
    rotation_z: vec4<f32>,
    // x: self-shadow bias factor (0.75 * SELF_SHADOW_BIAS), y: max ray distance factor (1.5 * sqrt(3)),
    // z: unrotated fixed ray count at the start of `directions` for deterministic relocation/classification.
    ddgi: vec4<f32>,
    // Cascades ordered finest (0) to coarsest (counts.x - 1).
    cascades: array<GiCascade, 4u>,
}

// ol_gi::GiLight::to_gpu: Bevy's GPU light units (colour x lumens / 4pi = candela).
struct GiLight {
    position: vec3<f32>,
    inverse_range_sq: f32,
    color_intensity: vec3<f32>,
    flags: u32,
    spot_direction: vec3<f32>,
    spot_scale: f32,
    spot_offset: f32,
    // Occluders nearer the light than this don't shadow it (shadow_map_near_z).
    near: f32,
    pad: vec2<f32>,
}

@group(1) @binding(0) var<uniform> gi: GiUniforms;
// Interior texels only, per probe across all cascades: IRR_COUNT (w > 0: has history) and VIS_COUNT.
@group(1) @binding(2) var<storage, read_write> irradiance_history: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> visibility_history: array<vec2<f32>>;
@group(1) @binding(6) var<storage, read> lights: array<GiLight>;
// Per-probe relocation offset (xyz, metres) and classification state (w >= 0 active, < 0 inactive).
@group(1) @binding(7) var<storage, read_write> probe_states: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;
const FLAG_SUN: u32 = 1u;
const FLAG_BOUNCE: u32 = 2u;
const FLAG_RELOCATION: u32 = 4u;
// A hit asks one probe, by a ray to it, instead of trusting the eight's distance moments (gi-final-gather.md "Second bounce").
const FLAG_PROBE_RAYS: u32 = 8u;
const LIGHT_SPOT: u32 = 1u;
const LIGHT_CHANGED: u32 = 2u;
// Hit points are pushed off the surface by this much before secondary rays (metres).
// tunables: const (numerical ray offset)
const SURFACE_BIAS: f32 = 0.01;
// ol_gi::IRRADIANCE_TEXELS, VISIBILITY_TEXELS (interior, per side).
// tunables: const (atlas layout, mirrors ol_gi)
const IRR_TEXELS: u32 = 6u;
// tunables: const (atlas layout, mirrors ol_gi)
const VIS_TEXELS: u32 = 14u;
// tunables: const (atlas layout, IRR_TEXELS squared)
const IRR_COUNT: u32 = 36u;
// tunables: const (atlas layout, VIS_TEXELS squared)
const VIS_COUNT: u32 = 196u;

fn sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return select(vec2(-1.0), vec2(1.0), v >= vec2(0.0));
}

// ol_gi::oct_encode / oct_decode.
fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        return (1.0 - abs(p.yx)) * sign_not_zero(p);
    }
    return p;
}

fn oct_decode(p: vec2<f32>) -> vec3<f32> {
    var n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    if n.z < 0.0 {
        n = vec3((1.0 - abs(n.yx)) * sign_not_zero(n.xy), n.z);
    }
    return normalize(n);
}

// The interior texel (linear, 0-based) holding direction d.
fn dir_texel(d: vec3<f32>, inner: u32) -> u32 {
    let t = min(vec2<u32>((oct_encode(d) * 0.5 + 0.5) * f32(inner)), vec2(inner - 1u));
    return t.x + t.y * inner;
}

// ol_gi::chebyshev with minimum variance floor.
fn chebyshev(mean: f32, mean_sq: f32, distance: f32, min_var: f32) -> f32 {
    if distance <= mean {
        return 1.0;
    }
    let variance = max(abs(mean * mean - mean_sq), min_var);
    let d = distance - mean;
    let w = variance / (variance + d * d);
    return max(w * w * w, 0.0);
}

// A number in [0, 1) for a hit point and a frame (the frame's ray rotation changes each time).
fn hit_random(p: vec3<f32>) -> f32 {
    let a = bitcast<vec3<u32>>(p);
    let b = bitcast<vec3<u32>>(gi.rotation_x.xyz);
    var v = a.x ^ (a.y * 1664525u) ^ (a.z * 1013904223u) ^ b.x ^ (b.y * 747796405u);
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return f32(((v >> 22u) ^ v) & 0xFFFFFFu) / 16777216.0;
}

// Last frame's probes at a world point along unit normal n (the second bounce): selects the
// finest cascade containing `p` and samples its eight surrounding active probes with toroidal
// wrapping, relocation offsets, smooth back-face and Chebyshev visibility. When `ask` is true,
// traces a single visibility ray to one reservoir-sampled probe so 0.16 m walls never leak.
fn previous_irradiance_mode(p: vec3<f32>, n: vec3<f32>, ask: bool) -> vec3<f32> {
    let cascade_count = min(gi.counts.x, 4u);
    let reloc_on = (gi.counts.w & FLAG_RELOCATION) != 0u;
    var u = hit_random(p);
    for (var k = 0u; k < cascade_count; k += 1u) {
        let cas = gi.cascades[k];
        let spacing = cas.origin_spacing.w;
        if spacing <= 0.0 {
            continue;
        }
        let d = cas.dims_row_offset.xyz;
        let scroll = cas.scroll_base.xyz;
        let state_base = cas.scroll_base.w;
        let biased = p + n * min(gi.ddgi.x * spacing, 0.08);
        let local = (biased - cas.origin_spacing.xyz) / spacing - 0.5;
        if any(local < vec3(-0.5)) || any(local > vec3<f32>(d) - 0.5) {
            continue;
        }
        let clamped = clamp(local, vec3(0.0), vec3<f32>(d - 1u));
        let base = min(vec3<u32>(clamped), d - 1u);
        let alpha = clamped - vec3<f32>(base);
        var sum = vec3(0.0);
        var weight_sum = 0.0;
        var picked = vec3(0.0);
        var picked_position = vec3(0.0);
        for (var i = 0u; i < 8u; i++) {
            let offset = vec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
            let c = min(base + offset, d - 1u);
            let s = (c + scroll) % d;
            let probe = state_base + s.x + d.x * (s.y + d.y * s.z);
            if irradiance_history[probe * IRR_COUNT].w < 2.0 {
                continue;
            }
            let st = probe_states[probe];
            if st.w < 0.0 {
                continue;
            }
            let reloc = select(vec3(0.0), st.xyz, reloc_on);
            let probe_pos = cas.origin_spacing.xyz + (vec3<f32>(c) + 0.5) * spacing + reloc;
            let to_point = biased - probe_pos;
            let distance = max(length(to_point), 0.0001);
            let dir = to_point / distance;
            let n_dot = dot(-dir, n);
            if n_dot <= 0.0 {
                continue;
            }
            let front_w = smoothstep(0.0, 0.2, n_dot);
            let moments = visibility_history[probe * VIS_COUNT + dir_texel(dir, VIS_TEXELS)];
            let min_std = min(0.03 * spacing, 0.035);
            let min_var = min_std * min_std;
            var vis_w = chebyshev(moments.x, moments.y, distance, min_var);
            let crush = 0.2;
            if vis_w < crush {
                vis_w *= vis_w * vis_w / (crush * crush);
            }
            let tri = mix(1.0 - alpha, alpha, vec3<f32>(offset));
            let w = front_w * vis_w * tri.x * tri.y * tri.z;
            if w <= 0.0 {
                continue;
            }
            let irradiance = irradiance_history[probe * IRR_COUNT + dir_texel(n, IRR_TEXELS)].rgb;
            sum += sqrt(max(irradiance, vec3(0.0))) * w;
            weight_sum += w;
            // One of the eight, each as likely as its weight (a reservoir of one; `u` is stretched back to [0, 1) after each draw).
            let share = w / weight_sum;
            if u < share {
                u = u / share;
                picked = max(irradiance, vec3(0.0));
                picked_position = probe_pos;
            } else {
                u = (u - share) / max(1.0 - share, 1e-6);
            }
        }
        if ask && weight_sum > 1e-8 {
            // Blocked: nothing, and its share goes to no other probe. A mean over many hits is the weighted light of the probes seen.
            let to_probe = picked_position - p;
            let far = length(to_probe);
            let blocked = far > RAY_T_MIN
                && trace_ray(p, to_probe / far, RAY_T_MIN, far, RAY_FLAG_TERMINATE_ON_FIRST_HIT).kind != RAY_QUERY_INTERSECTION_NONE;
            return select(picked, vec3(0.0), blocked);
        }
        if weight_sum > 1e-8 {
            let s_rgb = sum / weight_sum;
            return s_rgb * s_rgb;
        }
    }
    return vec3(0.0);
}

fn previous_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return previous_irradiance_mode(p, n, (gi.counts.w & FLAG_PROBE_RAYS) != 0u);
}

// Bevy's punctual attenuation, copied from bevy_pbr 0.20 render/pbr_lighting.wesl
// getDistanceAttenuation / getRangeFalloff (ol_gi::distance_attenuation, tested there).
fn distance_attenuation(distance_sq: f32, inverse_range_sq: f32) -> f32 {
    let factor = distance_sq * inverse_range_sq;
    let smooth_factor = saturate(1.0 - factor * factor);
    return smooth_factor * smooth_factor / max(distance_sq, 0.0001);
}

// Irradiance at hit point p (normal n) from the light list: NdotL x attenuation x spot cone
// (pbr_lighting.wesl spot_light: saturate(cd * scale + offset)^2) x a visibility ray that stops
// `near` short of the light (ol_gi::GiLight::irradiance plus visibility).
fn list_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    var sum = vec3(0.0);
    for (var i = 0u; i < gi.counts.z; i++) {
        let light = lights[i];
        let to_light = light.position - p;
        let d2 = dot(to_light, to_light);
        if d2 * light.inverse_range_sq >= 1.0 || d2 <= 0.0 || all(light.color_intensity == vec3(0.0)) {
            continue;
        }
        let d = sqrt(d2);
        let l = to_light / d;
        let n_dot_l = dot(n, l);
        if n_dot_l <= 0.0 {
            continue;
        }
        var attenuation = distance_attenuation(d2, light.inverse_range_sq);
        if (light.flags & LIGHT_SPOT) != 0u {
            let a = saturate(dot(light.spot_direction, -l) * light.spot_scale + light.spot_offset);
            attenuation *= a * a;
        }
        if attenuation <= 0.0 {
            continue;
        }
        let t_max = d - light.near;
        if t_max > RAY_T_MIN {
            let shadow = trace_ray(p, l, RAY_T_MIN, t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
            if shadow.kind != RAY_QUERY_INTERSECTION_NONE {
                continue;
            }
        }
        sum += light.color_intensity * (n_dot_l * attenuation);
    }
    return sum;
}

struct RaySample {
    radiance: vec3<f32>,
    distance: f32,
    is_sky: bool,
    is_backface: bool,
}

struct DirectHit {
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    world_position: vec3<f32>,
    shading_normal: vec3<f32>,
    geo_normal: vec3<f32>,
    distance: f32,
    is_sky: bool,
    is_backface: bool,
}

// Diffuse bounce ray-cone spread factor (radians of cone width per metre of travel).
// tunables: const (ray-cone diffuse mip spread)
const DIFFUSE_RAY_CONE_SPREAD: f32 = 0.35;

// Primary hit shading without the multi-bounce cache term: direct sun + light list + emissive, or
// sky environment map on miss. When `mis_emissive` is true, weights the hit's emissive radiance by
// its balance-heuristic MIS weight against `sample_emissive_nee` for cosine-hemisphere rays around
// `origin_normal` (eliminating small-emitter 1-spp dark blotches & fireflies with exact energy conservation).
fn incoming_direct_core(origin: vec3<f32>, origin_normal: vec3<f32>, dir: vec3<f32>, mis_emissive: bool) -> DirectHit {
    let hit = trace_ray(origin, dir, RAY_T_MIN, RAY_T_MAX, RAY_FLAG_NONE);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE {
        return DirectHit(sample_environment_map_light(dir), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), RAY_T_MAX, true, false);
    }
    let h = resolve_ray_hit_full_lod(hit, -dir, hit.t * DIFFUSE_RAY_CONE_SPREAD);
    if !hit.front_face && !h.material.double_sided {
        return DirectHit(vec3(0.0), vec3(0.0), h.world_position, vec3(0.0), vec3(0.0), hit.t, false, true);
    }
    var n = h.world_normal;
    if dot(n, dir) > 0.0 {
        n = h.geometric_world_normal;
    }
    if dot(n, dir) > 0.0 {
        n = -n;
    }
    let albedo = h.material.base_color * (1.0 - h.material.metallic);
    let geo_n = select(h.geometric_world_normal, -h.geometric_world_normal, dot(h.geometric_world_normal, dir) > 0.0);
    let p = h.world_position + geo_n * SURFACE_BIAS;
    var emissive_w = 1.0;
    if mis_emissive && any(h.material.emissive > vec3(0.0)) && hit.t > 2.0 * RAY_T_MIN {
        let light_count = arrayLength(&light_sources);
        let raw_cos_l = dot(-dir, h.geometric_world_normal);
        let cos_l = select(max(raw_cos_l, 0.0), abs(raw_cos_l), h.material.double_sided);
        let cos_o = max(dot(origin_normal, dir), 0.0);
        if light_count > 0u && h.triangle_count > 0u && h.triangle_count <= 65535u && h.triangle_area > 1e-10 && cos_l > 1e-6 && cos_o > 1e-6 {
            let p_l = (hit.t * hit.t) / (f32(light_count) * f32(h.triangle_count) * h.triangle_area * cos_l);
            let p_b = cos_o / PI;
            emissive_w = p_b / (p_b + p_l);
        }
    }
    var radiance = h.material.emissive * emissive_w;
    if (gi.counts.w & FLAG_SUN) != 0u {
        let l = gi.sun_dir_hysteresis.xyz;
        let n_dot_l = dot(n, l);
        if n_dot_l > 0.0 {
            let shadow = trace_ray(p, l, RAY_T_MIN, RAY_T_MAX, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
            if shadow.kind == RAY_QUERY_INTERSECTION_NONE {
                radiance += albedo / PI * gi.sun_irradiance.rgb * n_dot_l;
            }
        }
    }
    // Lambert: albedo / pi x irradiance.
    radiance += albedo / PI * list_irradiance(p, n);
    return DirectHit(radiance, albedo, h.world_position, n, geo_n, hit.t, false, false);
}

fn incoming_direct(origin: vec3<f32>, dir: vec3<f32>) -> DirectHit {
    return incoming_direct_core(origin, vec3(0.0), dir, false);
}

fn incoming_direct_mis(origin: vec3<f32>, origin_normal: vec3<f32>, dir: vec3<f32>) -> DirectHit {
    return incoming_direct_core(origin, origin_normal, dir, true);
}

// Next-Event Estimation over Solari's emissive mesh `light_sources` with exact balance-heuristic
// MIS against cosine hemisphere BRDF sampling (`p_b = cos_o / pi`). Note that `w_l * (L_e * p_b / p_l)`
// simplifies algebraically to `L_e * (p_b / (p_l + p_b)) <= L_e`, cancelling the `1 / dist^2`
// singularity analytically while remaining 100% unbiased.
fn sample_emissive_nee(origin: vec3<f32>, origin_normal: vec3<f32>, xi: vec4<f32>) -> vec3<f32> {
    let light_count = arrayLength(&light_sources);
    if light_count == 0u {
        return vec3(0.0);
    }
    let light_id = min(u32(clamp(xi.x, 0.0, 0.999999) * f32(light_count)), light_count - 1u);
    let ls = light_sources[light_id];
    if ls.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        return vec3(0.0);
    }
    let tri_count = ls.kind >> 1u;
    if tri_count == 0u {
        return vec3(0.0);
    }
    let tri_id = min(u32(clamp(xi.y, 0.0, 0.999999) * f32(tri_count)), tri_count - 1u);
    let su = sqrt(clamp(xi.z, 0.0, 1.0));
    let b0 = 1.0 - su;
    let b1 = clamp(xi.w, 0.0, 1.0) * su;
    let bary = vec3(b0, b1, max(1.0 - b0 - b1, 0.0));
    let tri = resolve_triangle_data_full(ls.id, tri_id, bary);
    if tri.triangle_area <= 1e-10 || all(tri.material.emissive <= vec3(0.0)) {
        return vec3(0.0);
    }
    let to_em = tri.world_position - origin;
    let dist_sq = dot(to_em, to_em);
    let dist = sqrt(max(dist_sq, 0.0));
    if dist <= 2.0 * RAY_T_MIN {
        return vec3(0.0);
    }
    let wi = to_em / dist;
    let cos_o = dot(origin_normal, wi);
    if cos_o <= 1e-6 {
        return vec3(0.0);
    }
    let raw_cos_l = dot(-wi, tri.geometric_world_normal);
    let cos_l = select(max(raw_cos_l, 0.0), abs(raw_cos_l), tri.material.double_sided);
    if cos_l <= 1e-6 {
        return vec3(0.0);
    }
    let p_l = dist_sq / (f32(light_count) * f32(tri_count) * tri.triangle_area * cos_l);
    let p_b = cos_o / PI;
    let contrib = tri.material.emissive * (p_b / (p_l + p_b));
    if all(contrib <= vec3(1e-6)) {
        return vec3(0.0);
    }
    let t_max = dist * 0.999 - RAY_T_MIN;
    if t_max <= RAY_T_MIN {
        return vec3(0.0);
    }
    let shadow = trace_ray(origin, wi, RAY_T_MIN, t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
    if shadow.kind != RAY_QUERY_INTERSECTION_NONE {
        return vec3(0.0);
    }
    return contrib;
}

// Radiance arriving at `origin` from direction `dir`, with true hardware triangle backface
// detection via `hit.front_face` (honouring `double_sided` materials; single-sided backfaces
// return 0 radiance and `is_backface = true`). `bounce`: add the probes' light at the hit.
fn incoming(origin: vec3<f32>, dir: vec3<f32>, bounce: bool) -> RaySample {
    let h = incoming_direct(origin, dir);
    var radiance = h.radiance;
    if bounce && !h.is_sky && !h.is_backface {
        // Probes hold irradiance / pi: Lambertian exitance is albedo x probe value.
        let p = h.world_position + h.geo_normal * SURFACE_BIAS;
        radiance += h.albedo * previous_irradiance(p, h.shading_normal);
    }
    return RaySample(radiance, h.distance, h.is_sky, h.is_backface);
}
