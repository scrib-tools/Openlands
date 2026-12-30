// GI probe update (docs/specs/gi.md "Update pass", lighting-v2.md Stage 3a):
// One workgroup per entry in `dispatch_list` (packed cascade_idx, reset_bit, local storage slot),
// one ray per lane, through Solari's TLAS (group 0, bevy_solari scene/bindings.wesl).
// Hits: hardware triangle backface detection via `hit.front_face` (honouring `double_sided`
// materials; true single-sided backface hits feed probe relocation and backface classification,
// contribute 0 radiance, and keep true hit distance in visibility moments);
// frontface hits shade sun (shadow ray) + light list (point/spot visibility rays) + emissive +
// last frame's probes (second bounce across cascades); misses read the sky environment map.
// Results blend into DDGI's octahedral irradiance (rgb + sky_vis a) and visibility (mean, mean^2)
// atlases (stacked vertically across 1..=4 toroidal cascades), and update `probe_states`
// (xyz relocation offset, w active/inactive state).

import bevy_solari::scene::bindings::{trace_ray, resolve_ray_hit_full, RAY_T_MIN, RAY_T_MAX};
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
@group(1) @binding(1) var<storage, read> directions: array<vec4<f32>>;
// Interior texels only, per probe across all cascades: IRR_COUNT (w > 0: has history) and VIS_COUNT.
@group(1) @binding(2) var<storage, read_write> irradiance_history: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> visibility_history: array<vec2<f32>>;
@group(1) @binding(4) var irradiance_atlas: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5) var visibility_atlas: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var<storage, read> lights: array<GiLight>;
// Per-probe relocation offset (xyz, metres) and classification state (w >= 0 active, < 0 inactive).
@group(1) @binding(7) var<storage, read_write> probe_states: array<vec4<f32>>;
// Packed dispatch words (`ol_gi::pack_dispatch`): bits 0..23 local slot, bit 23 reset, bits 24..32 cascade.
@group(1) @binding(8) var<storage, read> dispatch_list: array<u32>;

const PI: f32 = 3.141592653589793;
const FLAG_SUN: u32 = 1u;
const FLAG_BOUNCE: u32 = 2u;
const FLAG_RELOCATION: u32 = 4u;
const LIGHT_SPOT: u32 = 1u;
const LIGHT_CHANGED: u32 = 2u;
const MAX_RAYS: u32 = 128u;
// Hit points are pushed off the surface by this much before secondary rays (metres).
const SURFACE_BIAS: f32 = 0.01;
// ol_gi::IRRADIANCE_TEXELS, VISIBILITY_TEXELS (interior, per side), DEPTH_SHARPNESS.
const IRR_TEXELS: u32 = 6u;
const VIS_TEXELS: u32 = 14u;
const IRR_COUNT: u32 = 36u;
const VIS_COUNT: u32 = 196u;
const DEPTH_SHARPNESS: f32 = 36.0;
// ol_gi::ddgi::MAX_SAMPLE_COUNT: cap for the 1/n warm-up sample counter packed in `irradiance_history.w`.
// tunables: const (mirrors ol_gi::ddgi::MAX_SAMPLE_COUNT)
const MAX_SAMPLE_COUNT: u32 = 64u;
// Steady-state visibility hysteresis cap (geometry is largely static; high hysteresis removes
// residual Chebyshev shadow shimmer once a probe finishes its 1/n warm-up).
// tunables: const (static-geometry Chebyshev moment EMA ceiling)
const VIS_HYSTERESIS_MAX: f32 = 0.985;
// ol_gi::ddgi relocation / classification constants (with Schmitt-trigger hysteresis so rotated
// rays near thin furniture/rugs never flicker a probe between active and inactive).
// tunables: const (enter inactive when EMA-smoothed hardware backface share >= 0.35)
const BACKFACE_ENTER_THRESHOLD: f32 = 0.35;
// tunables: const (exit inactive when EMA-smoothed hardware backface share < 0.20)
const BACKFACE_EXIT_THRESHOLD: f32 = 0.20;
// tunables: const (EMA blend rate for backface share across steady updates)
const BACKFACE_EMA_ALPHA: f32 = 0.25;
// tunables: const (mirrors ol_gi::ddgi::RELOCATION_MAX_FACTOR)
const RELOCATION_MAX_FACTOR: f32 = 0.45;
// tunables: const (mirrors ol_gi::ddgi::RELOCATION_MIN_FRONTFACE_DIST)
const RELOCATION_MIN_FRONTFACE_DIST: f32 = 0.25;
// tunables: const (mirrors ol_gi::ddgi::RELOCATION_MIN_BACKFACE_DIST)
const RELOCATION_MIN_BACKFACE_DIST: f32 = 0.1;

var<workgroup> sample_dirs: array<vec3<f32>, MAX_RAYS>;
var<workgroup> sample_radiance: array<vec3<f32>, MAX_RAYS>;
var<workgroup> sample_distance: array<f32, MAX_RAYS>;
var<workgroup> sample_raw_dist: array<f32, MAX_RAYS>;
var<workgroup> sample_sky: array<f32, MAX_RAYS>;
var<workgroup> sample_backface: array<u32, MAX_RAYS>;
var<workgroup> tile_irradiance: array<vec3<f32>, IRR_COUNT>;
var<workgroup> tile_sky_vis: array<f32, IRR_COUNT>;
var<workgroup> tile_visibility: array<vec2<f32>, VIS_COUNT>;
var<workgroup> wg_probe_offset: vec3<f32>;
var<workgroup> wg_probe_prev_w: f32;
var<workgroup> wg_probe_hysteresis: f32;
var<workgroup> wg_probe_prev_n: u32;
var<workgroup> wg_probe_has_irr_history: u32;
var<workgroup> wg_probe_has_vis_history: u32;
var<workgroup> wg_probe_has_state_history: u32;
var<workgroup> wg_retrace: u32;

fn slot_coord(index: u32, d: vec3<u32>) -> vec3<u32> {
    return vec3(index % d.x, (index / d.x) % d.y, index / (d.x * d.y));
}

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

// ol_gi::oct_texel_dir: the direction at interior texel t's centre.
fn texel_dir(t: vec2<u32>, inner: u32) -> vec3<f32> {
    return oct_decode((vec2<f32>(t) + 0.5) / f32(inner) * 2.0 - 1.0);
}

// The interior texel (linear, 0-based) holding direction d.
fn dir_texel(d: vec3<f32>, inner: u32) -> u32 {
    let t = min(vec2<u32>((oct_encode(d) * 0.5 + 0.5) * f32(inner)), vec2(inner - 1u));
    return t.x + t.y * inner;
}

// ol_gi::border_source: for bordered-tile texel t (0..inner+2), the bordered-tile texel it
// repeats (itself for an interior texel).
fn border_source(t: vec2<u32>, inner: u32) -> vec2<u32> {
    let last = inner + 1u;
    let on_x = t.x == 0u || t.x == last;
    let on_y = t.y == 0u || t.y == last;
    if on_x && on_y {
        return vec2(select(1u, inner, t.x == 0u), select(1u, inner, t.y == 0u));
    }
    if on_y {
        return vec2(last - t.x, select(inner, 1u, t.y == 0u));
    }
    if on_x {
        return vec2(select(inner, 1u, t.x == 0u), last - t.y);
    }
    return t;
}

// ol_gi::AtlasLayout::tile x tile size with vertical cascade row offset.
fn tile_origin(s: vec3<u32>, dims_x: u32, row_offset: u32, tile_size: u32) -> vec2<u32> {
    return vec2(s.x + dims_x * s.y, row_offset + s.z) * tile_size;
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

// Last frame's probes at a world point along unit normal n (the second bounce): selects the
// finest cascade containing `p` and samples its eight surrounding active probes with toroidal
// wrapping, relocation offsets, smooth back-face and Chebyshev visibility.
fn previous_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let cascade_count = min(gi.counts.x, 4u);
    let reloc_on = (gi.counts.w & FLAG_RELOCATION) != 0u;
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
        }
        if weight_sum > 1e-8 {
            let s_rgb = sum / weight_sum;
            return s_rgb * s_rgb;
        }
    }
    return vec3(0.0);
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

// Whether a changed light's range covers probe position p (ol_gi::probe_hysteresis).
fn near_changed_light(p: vec3<f32>) -> bool {
    for (var i = 0u; i < gi.counts.z; i++) {
        let light = lights[i];
        let to_light = light.position - p;
        if (light.flags & LIGHT_CHANGED) != 0u && dot(to_light, to_light) * light.inverse_range_sq < 1.0 {
            return true;
        }
    }
    return false;
}

struct RaySample {
    radiance: vec3<f32>,
    distance: f32,
    is_sky: bool,
    is_backface: bool,
}

// Radiance arriving at `origin` from direction `dir`, with true hardware triangle backface
// detection via `hit.front_face` (honouring `double_sided` materials; single-sided backfaces
// return 0 radiance and `is_backface = true`).
fn incoming(origin: vec3<f32>, dir: vec3<f32>) -> RaySample {
    let hit = trace_ray(origin, dir, RAY_T_MIN, RAY_T_MAX, RAY_FLAG_NONE);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE {
        return RaySample(sample_environment_map_light(dir), RAY_T_MAX, true, false);
    }
    let h = resolve_ray_hit_full(hit);
    if !hit.front_face && !h.material.double_sided {
        return RaySample(vec3(0.0), hit.t, false, true);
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
    var radiance = h.material.emissive;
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
    if (gi.counts.w & FLAG_BOUNCE) != 0u {
        // Probes hold irradiance / pi: Lambertian exitance is albedo x probe value.
        radiance += albedo * previous_irradiance(p, n);
    }
    return RaySample(radiance, hit.t, false, false);
}

@compute @workgroup_size(64, 1, 1)
fn update(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let entry = dispatch_list[group.x];
    let cascade_idx = min((entry >> 24u) & 0xFFu, 3u);
    let reset = (entry & 0x00800000u) != 0u;
    let local_slot = entry & 0x007FFFFFu;

    let cas = gi.cascades[cascade_idx];
    let dims = cas.dims_row_offset.xyz;
    let row_offset = cas.dims_row_offset.w;
    let scroll = cas.scroll_base.xyz;
    let state_base = cas.scroll_base.w;
    let spacing = cas.origin_spacing.w;
    let global_probe = state_base + local_slot;

    let s = slot_coord(local_slot, dims);
    let c = (s + dims - scroll) % dims;
    let base_pos = cas.origin_spacing.xyz + (vec3<f32>(c) + 0.5) * spacing;
    let rays = min(gi.counts.y, MAX_RAYS);
    let fixed_rays = min(u32(max(gi.ddgi.z, 0.0) + 0.5), rays);
    let reloc_rays = select(rays, fixed_rays, fixed_rays > 0u);
    let max_distance = gi.ddgi.y * spacing;
    let reloc_on = (gi.counts.w & FLAG_RELOCATION) != 0u;
    let rotation = mat3x3(gi.rotation_x.xyz, gi.rotation_y.xyz, gi.rotation_z.xyz);

    if lane == 0u {
        let prev_state = select(probe_states[global_probe], vec4(0.0), reset);
        let cur_offset = select(vec3(0.0), prev_state.xyz, reloc_on);
        wg_probe_offset = cur_offset;
        wg_probe_prev_w = prev_state.w;
        var h = gi.sun_dir_hysteresis.w;
        if near_changed_light(base_pos + cur_offset) {
            h = min(h, gi.sun_irradiance.w);
        }
        wg_probe_hysteresis = h;
        // Separate irradiance history from geometry/visibility history so clearing
        // `irradiance_history` on a lighting jump resets irradiance immediately without losing
        // visibility moments, relocation offsets, or backface EMA state.
        let prev_irr_w = irradiance_history[global_probe * IRR_COUNT].w;
        let has_irr_history = !reset && prev_state.w >= 0.0 && prev_irr_w >= 2.0;
        let prev_n = select(0u, clamp(u32(floor(prev_irr_w * 0.5)), 1u, MAX_SAMPLE_COUNT), has_irr_history);
        let has_geom_history = !reset && visibility_history[global_probe * VIS_COUNT].y > 0.0;
        wg_probe_prev_n = prev_n;
        wg_probe_has_irr_history = select(0u, 1u, has_irr_history);
        wg_probe_has_vis_history = select(0u, 1u, has_geom_history && prev_state.w >= 0.0);
        wg_probe_has_state_history = select(0u, 1u, has_geom_history);
        wg_retrace = 0u;
    }
    workgroupBarrier();

    let cur_offset = wg_probe_offset;
    let probe_pos = base_pos + cur_offset;
    let hysteresis = wg_probe_hysteresis;

    // Pass 1: trace up to MAX_RAYS (2 per lane); rays 0..fixed_rays are unrotated (NVIDIA RTXGI
    // fixed-ray prefix) so relocation & backface classification are 100% deterministic on static
    // geometry, while rays fixed_rays..rays are rotated each frame.
    for (var r = lane; r < rays; r += 64u) {
        let raw_dir = directions[r].xyz;
        let dir = select(normalize(rotation * raw_dir), raw_dir, r < fixed_rays);
        sample_dirs[r] = dir;
        let res = incoming(probe_pos, dir);
        var radiance = res.radiance;
        if !all(radiance == radiance) || any(abs(radiance) > vec3(65000.0)) {
            radiance = vec3(0.0);
        }
        sample_radiance[r] = radiance;
        // Keep true clamped hit distance even on backface hits so single-sided hangings/furniture
        // never poison active room probes with fake 0 m walls.
        sample_distance[r] = clamp(res.distance, 0.0, max_distance);
        sample_raw_dist[r] = res.distance;
        sample_sky[r] = select(0.0, 1.0, res.is_sky);
        sample_backface[r] = select(0u, 1u, res.is_backface);
    }
    workgroupBarrier();

    // Probe relocation & backface classification over the deterministic fixed-ray prefix
    // (ol_gi::relocate_probe / classify_probe).
    let enclose_dist = clamp(spacing * 0.75, 0.75, 1.5);
    if lane == 0u {
        let max_offset = min(spacing * RELOCATION_MAX_FACTOR, 0.40);
        let min_front_thresh = min(spacing * RELOCATION_MIN_FRONTFACE_DIST, 0.25);
        let min_back_clear = min(spacing * RELOCATION_MIN_BACKFACE_DIST, 0.10);

        var backface_count = 0u;
        var min_back_dist = 1e30;
        var closest_back_dir = vec3(0.0);
        var min_front_dist = 1e30;
        var closest_front_dir = vec3(0.0);

        for (var i = 0u; i < reloc_rays; i++) {
            let d = sample_raw_dist[i];
            let dir = sample_dirs[i];
            if sample_backface[i] != 0u {
                // Only count enclosing backfaces within `enclose_dist`: a single-sided
                // furniture/kit backface across the room never means this probe is buried
                // inside a solid wall.
                if d <= enclose_dist {
                    backface_count += 1u;
                    if d < min_back_dist {
                        min_back_dist = d;
                        closest_back_dir = dir;
                    }
                }
            } else if d < min_front_dist {
                min_front_dist = d;
                closest_front_dir = dir;
            }
        }

        let bf_frac = f32(backface_count) / max(f32(reloc_rays), 1.0);
        let prev_n_state = wg_probe_prev_n;
        // RTXGI relocation rule: relocate while settling (`reset` or first 3 updates) or whenever
        // dynamic geometry actually traps the probe (`bf_frac >= BACKFACE_ENTER_THRESHOLD`), and
        // NEVER relax back toward lattice centre (a relax branch creates a 2-cycle push<->relax
        // limit oscillator around window sills, doorframes, and wall corners that wipes probe
        // history every 6 frames).
        var new_offset = cur_offset;
        if reloc_on && spacing > 0.0 {
            let allow_reloc = reset || prev_n_state < 4u || bf_frac >= BACKFACE_ENTER_THRESHOLD;
            var delta = vec3(0.0);
            if allow_reloc {
                if bf_frac >= BACKFACE_EXIT_THRESHOLD && min_back_dist <= max_offset {
                    delta = closest_back_dir * (min_back_dist + min_back_clear);
                } else if min_front_dist < min_front_thresh {
                    // Push straight away from the closest frontface (`-closest_front_dir`), clamped
                    // by clearance on the opposite side. Never uses `farthest_front_dir` (which
                    // picks an arbitrary sky ray and random-walks floor-clamped probes forever).
                    let away = -closest_front_dir;
                    var opposite_clearance = 1e30;
                    for (var i = 0u; i < reloc_rays; i++) {
                        if sample_backface[i] == 0u && dot(sample_dirs[i], away) > 0.5 {
                            opposite_clearance = min(opposite_clearance, sample_raw_dist[i]);
                        }
                    }
                    let push = min(min_front_thresh - min_front_dist, opposite_clearance * 0.5);
                    delta = away * push;
                }
            }
            new_offset = clamp(cur_offset + delta, vec3(-max_offset), vec3(max_offset));
        } else {
            new_offset = vec3(0.0);
        }

        let prev_w = wg_probe_prev_w;
        let was_inactive = prev_w < 0.0;
        let prev_ema = select(clamp(prev_w, 0.0, 1.0), clamp(-(prev_w + 1.0), 0.0, 1.0), was_inactive);
        let moved = length(new_offset - cur_offset) > 0.02;
        if reloc_on && moved {
            // Re-trace from `new_offset` immediately in this dispatch so `probe_states`,
            // `irradiance_atlas`, and `visibility_atlas` stay 100% consistent on Frame 1
            // (zero stale-position Chebyshev dark patches and zero 8-frame inactive holes).
            wg_probe_offset = new_offset;
            wg_retrace = 1u;
        } else {
            let has_state_history = wg_probe_has_state_history != 0u;
            let blend_ema = has_state_history && !(was_inactive && bf_frac < BACKFACE_EXIT_THRESHOLD);
            let ema = select(bf_frac, mix(prev_ema, bf_frac, BACKFACE_EMA_ALPHA), blend_ema);
            let trapped = reloc_on && select(
                ema >= BACKFACE_ENTER_THRESHOLD,
                ema >= BACKFACE_EXIT_THRESHOLD,
                was_inactive,
            );
            let new_state = select(ema, -1.0 - ema, trapped);
            probe_states[global_probe] = vec4(new_offset, new_state);
        }
    }
    workgroupBarrier();

    // Pass 2 (uniform across the workgroup): if relocation moved this probe noticeably, trace from
    // its new position immediately and drop stale history from the old position.
    if wg_retrace != 0u {
        let moved_pos = base_pos + wg_probe_offset;
        for (var r = lane; r < rays; r += 64u) {
            let raw_dir = directions[r].xyz;
            let dir = select(normalize(rotation * raw_dir), raw_dir, r < fixed_rays);
            sample_dirs[r] = dir;
            let res = incoming(moved_pos, dir);
            var radiance = res.radiance;
            if !all(radiance == radiance) || any(abs(radiance) > vec3(65000.0)) {
                radiance = vec3(0.0);
            }
            sample_radiance[r] = radiance;
            sample_distance[r] = clamp(res.distance, 0.0, max_distance);
            sample_raw_dist[r] = res.distance;
            sample_sky[r] = select(0.0, 1.0, res.is_sky);
            sample_backface[r] = select(0u, 1u, res.is_backface);
        }
        workgroupBarrier();
        if lane == 0u {
            var bf_count = 0u;
            for (var i = 0u; i < reloc_rays; i++) {
                if sample_backface[i] != 0u && sample_raw_dist[i] <= enclose_dist {
                    bf_count += 1u;
                }
            }
            let bf_frac = f32(bf_count) / max(f32(reloc_rays), 1.0);
            let trapped = bf_frac >= BACKFACE_ENTER_THRESHOLD;
            probe_states[global_probe] = vec4(wg_probe_offset, select(bf_frac, -1.0 - bf_frac, trapped));
            wg_probe_prev_n = 0u;
            wg_probe_has_irr_history = 0u;
            wg_probe_has_vis_history = 0u;
        }
        workgroupBarrier();
    }

    let has_irr_history = wg_probe_has_irr_history != 0u;
    let has_vis_history = wg_probe_has_vis_history != 0u;
    let prev_n = wg_probe_prev_n;
    let next_n = min(select(0u, prev_n, has_irr_history) + 1u, MAX_SAMPLE_COUNT);
    let ramp = f32(next_n - 1u) / f32(next_n);
    let h_irr = min(hysteresis, ramp);
    // Preserve high visibility hysteresis across lighting-jump irradiance clears (`has_vis_history && !has_irr_history`).
    let h_vis = select(
        min(VIS_HYSTERESIS_MAX, ramp),
        VIS_HYSTERESIS_MAX,
        has_vis_history && !has_irr_history,
    );

    // Irradiance texels: cosine-weighted mean radiance (ol_gi::irradiance_texel) and sky
    // visibility (ol_gi::sky_visibility_texel), skipping backface hits and blending with 1/n-ramped hysteresis.
    if lane < IRR_COUNT {
        let texel = texel_dir(vec2(lane % IRR_TEXELS, lane / IRR_TEXELS), IRR_TEXELS);
        var sum = vec3(0.0);
        var sky_sum = 0.0;
        var weight = 0.0;
        for (var i = 0u; i < rays; i++) {
            if sample_backface[i] != 0u {
                continue;
            }
            let w = max(dot(texel, sample_dirs[i]), 0.0);
            sum += sample_radiance[i] * w;
            sky_sum += sample_sky[i] * w;
            weight += w;
        }
        var value = vec3(0.0);
        var sky_vis = 0.0;
        if weight > 0.0 {
            value = sum / weight;
            sky_vis = clamp(sky_sum / weight, 0.0, 1.0);
        }
        let slot = global_probe * IRR_COUNT + lane;
        if has_irr_history {
            let prev = irradiance_history[slot];
            value = mix(value, prev.rgb, h_irr);
            // `irradiance_history.w` packs `2.0 * n + sky_vis` (0.0 = never traced, ol_gi::encode_history_meta).
            let prev_n_slot = clamp(floor(prev.w * 0.5), 1.0, f32(MAX_SAMPLE_COUNT));
            let prev_sky = clamp(prev.w - prev_n_slot * 2.0, 0.0, 1.0);
            sky_vis = mix(sky_vis, prev_sky, h_irr);
        }
        sky_vis = clamp(sky_vis, 0.0, 1.0);
        irradiance_history[slot] = vec4(value, f32(next_n) * 2.0 + sky_vis);
        tile_irradiance[lane] = value;
        tile_sky_vis[lane] = sky_vis;
    }

    // Visibility texels: mean and mean squared hit distance under a sharp cosine lobe, with
    // weight-scaled EMA blending so off-axis rays never poison a texel's moments.
    for (var v = lane; v < VIS_COUNT; v += 64u) {
        let texel = texel_dir(vec2(v % VIS_TEXELS, v / VIS_TEXELS), VIS_TEXELS);
        var sum = vec2(0.0);
        var weight = 0.0;
        for (var i = 0u; i < rays; i++) {
            let w = pow(max(dot(texel, sample_dirs[i]), 0.0), DEPTH_SHARPNESS);
            let d = sample_distance[i];
            sum += vec2(d, d * d) * w;
            weight += w;
        }
        let slot = global_probe * VIS_COUNT + v;
        var value = vec2(max_distance, max_distance * max_distance);
        if has_vis_history {
            value = visibility_history[slot];
            if weight > 1e-4 {
                let new_value = sum / weight;
                let alpha = (1.0 - h_vis) * saturate(weight);
                value = mix(value, new_value, alpha);
            }
        } else if weight > 1e-5 {
            value = sum / weight;
        }
        visibility_history[slot] = value;
        tile_visibility[v] = value;
    }
    workgroupBarrier();

    // Both bordered tiles into the stacked atlases using toroidal storage slot `s` and `row_offset`.
    let irr_size = IRR_TEXELS + 2u;
    let irr_origin = tile_origin(s, dims.x, row_offset, irr_size);
    for (var i = lane; i < irr_size * irr_size; i += 64u) {
        let t = vec2(i % irr_size, i / irr_size);
        let src = border_source(t, IRR_TEXELS) - 1u;
        let idx = src.x + src.y * IRR_TEXELS;
        textureStore(irradiance_atlas, irr_origin + t, vec4(tile_irradiance[idx], tile_sky_vis[idx]));
    }
    let vis_size = VIS_TEXELS + 2u;
    let vis_origin = tile_origin(s, dims.x, row_offset, vis_size);
    for (var i = lane; i < vis_size * vis_size; i += 64u) {
        let t = vec2(i % vis_size, i / vis_size);
        let src = border_source(t, VIS_TEXELS) - 1u;
        textureStore(visibility_atlas, vis_origin + t, vec4(tile_visibility[src.x + src.y * VIS_TEXELS], 0.0, 1.0));
    }
}
