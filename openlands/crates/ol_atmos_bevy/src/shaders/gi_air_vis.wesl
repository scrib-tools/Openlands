// How much open sky the air at a point sees, from the DDGI probe cascades (lighting-v2 Stage 2b/3a): the one
// rule that keeps outdoor fog and haze out of enclosed rooms. Every fog pass imports it
// (`froxel_inject`, `valley_march`, `cloud_composite`, `translucent_media`); the vendored
// `render_sky.wesl` (bevy_pbr can't import this crate) carries the same function: change both together.
//
// The module owns its bindings, at the same place in every pass: WGSL takes no storage buffer as a
// function argument. Rust side: `gi_air.rs` (`BINDINGS`), which binds a stand-in with no cascades
// (`counts.x` 0: everything here returns 1) while a view has no probes.

import bevy_pbr::render::mesh_view_types::GiProbeVolume;

@group(1) @binding(16) var<uniform> gi_volume: GiProbeVolume;
// Octahedral tiles: irradiance (rgb), open sky seen (a).
@group(1) @binding(17) var gi_irradiance: texture_2d<f32>;
// Octahedral tiles: mean distance (r), mean squared distance (g).
@group(1) @binding(18) var gi_visibility: texture_2d<f32>;
// Per probe: relocation offset (xyz, m), state (w; below 0: inactive, inside something solid).
@group(1) @binding(19) var<storage, read> gi_states: array<vec4<f32>>;
@group(1) @binding(20) var gi_sampler: sampler;

fn gi_oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        return (1.0 - abs(p.yx)) * select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    }
    return p;
}

// Whether this view has probes that hide the outdoor sky (the exterior cascades; not an interior's own volume).
fn gi_air_on() -> bool {
    return gi_volume.counts.x > 0u && gi_volume.counts.y > 0u && (gi_volume.counts.z & 2u) != 0u;
}

// Samples a single cascade `k` at air point `p`: returns `vec2(vis, valid)`.
// When active probes exist in cascade `k`'s cell (`tri_sum > 0.0`) and all are occluded by walls
// from `p`, returns `vec2(0.0, 1.0)` (occluded) so indoor corners never fall through to coarser
// outdoor cascades. Returns `vec2(0.0, 0.0)` only when cascade `k` does not cover `p` or has no
// active probes in the cell.
fn gi_air_cascade(
    k: u32,
    p: vec3<f32>,
    irr_inner: f32,
    vis_inner: f32,
    reloc_on: bool,
    irr_size: vec2<f32>,
    vis_size: vec2<f32>,
    oct_up: vec2<f32>,
) -> vec2<f32> {
    let cas = gi_volume.cascades[k];
    let spacing = cas.origin_spacing.w;
    if spacing <= 0.0 {
        return vec2(0.0, 0.0);
    }
    let dims = cas.dims_row_offset.xyz;
    let local_box = (p - cas.origin_spacing.xyz) / spacing;
    if any(local_box < vec3(0.0)) || any(local_box > vec3<f32>(dims)) {
        return vec2(0.0, 0.0);
    }
    let row_offset = cas.dims_row_offset.w;
    let scroll = cas.scroll_base.xyz;
    let state_base = cas.scroll_base.w;
    // At most ~3.5 cm, so a coarse cascade never opens a 15 cm wall.
    let min_var_s = min(0.03 * spacing, 0.035);
    let local = clamp(local_box - 0.5, vec3(0.0), vec3<f32>(dims - 1u));
    let base = min(vec3<u32>(local), dims - 1u);
    let alpha = local - vec3<f32>(base);
    var sky_sum = 0.0;
    var w_sum = 0.0;
    var tri_sum = 0.0;
    var raw_sum = 0.0;
    for (var i = 0u; i < 8u; i += 1u) {
        let offset = vec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        // Before the fetches: a point on a grid plane has corners that count for nothing.
        let tri = mix(1.0 - alpha, alpha, vec3<f32>(offset));
        let tri_w = tri.x * tri.y * tri.z;
        if tri_w <= 0.0 {
            continue;
        }
        let c = min(base + offset, dims - 1u);
        let s = (c + scroll) % dims;
        let slot_idx = s.x + dims.x * (s.y + dims.y * s.z);
        let state = gi_states[state_base + slot_idx];
        if state.w < 0.0 {
            continue;
        }
        let reloc = select(vec3(0.0), state.xyz, reloc_on);
        let probe_pos = cas.origin_spacing.xyz + (vec3<f32>(c) + 0.5) * spacing + reloc;
        let to_p = p - probe_pos;
        let dist = max(length(to_p), 0.0001);
        let tile = vec2<f32>(vec2(s.x + dims.x * s.y, row_offset + s.z));
        let vis_uv = (tile * (vis_inner + 2.0) + 1.0 + (gi_oct_encode(to_p / dist) * 0.5 + 0.5) * vis_inner) / vis_size;
        let moments = textureSampleLevel(gi_visibility, gi_sampler, vis_uv, 0.0).rg;
        var raw_w = 1.0;
        if dist > moments.x {
            let variance = max(abs(moments.x * moments.x - moments.y), min_var_s * min_var_s);
            let d = dist - moments.x;
            let cheb = variance / (variance + d * d);
            raw_w = max(cheb * cheb * cheb, 0.0);
        }
        tri_sum += tri_w;
        raw_sum += raw_w * tri_w;
        // Choosing between the probes only: one behind a wall loses to one that sees the point.
        var w = raw_w;
        let crush = 0.2;
        if w < crush {
            w *= w * w / (crush * crush);
        }
        w *= tri_w;
        if w <= 0.0 {
            continue;
        }
        let uv_u = (tile * (irr_inner + 2.0) + 1.0 + (oct_up * 0.5 + 0.5) * irr_inner) / irr_size;
        let sky_v = saturate(textureSampleLevel(gi_irradiance, gi_sampler, uv_u, 0.0).a);
        sky_sum += sky_v * w;
        w_sum += w;
    }
    if w_sum > 1e-6 && raw_sum > 0.004 * tri_sum {
        return vec2(saturate(sky_sum / w_sum), 1.0);
    }
    if tri_sum > 0.0 {
        return vec2(0.0, 1.0);
    }
    return vec2(0.0, 0.0);
}

// Upper-hemisphere sky visibility in [0, 1] at air point `p`, from the finest cascade around it with
// active probes: relocated probes, inactive ones skipped, Chebyshev visibility with the surfaces'
// variance floor, crush and confidence (`gi_probes.wesl`), so a thin wall parts indoor air (0) from
// outdoor air (1), with a smooth 2-cell border crossfade between cascades and to open air at the
// outermost edge. 1 outside every cascade. CPU twin: `gi_air.rs` tests (change both together).
fn gi_air_sky_visibility(p: vec3<f32>) -> f32 {
    if !gi_air_on() {
        return 1.0;
    }
    let count = min(gi_volume.counts.x, 4u);
    let irr_inner = f32(gi_volume.counts.y);
    let vis_inner = gi_volume.params.z;
    let reloc_on = (gi_volume.counts.z & 1u) != 0u;
    let irr_size = vec2<f32>(textureDimensions(gi_irradiance));
    let vis_size = vec2<f32>(textureDimensions(gi_visibility));
    let oct_up = gi_oct_encode(vec3(0.0, 1.0, 0.0));
    var covered = false;
    for (var k = 0u; k < count; k += 1u) {
        let cas = gi_volume.cascades[k];
        let spacing = cas.origin_spacing.w;
        if spacing <= 0.0 {
            continue;
        }
        let dims = cas.dims_row_offset.xyz;
        let local_box = (p - cas.origin_spacing.xyz) / spacing;
        if any(local_box < vec3(0.0)) || any(local_box > vec3<f32>(dims)) {
            continue;
        }
        covered = true;
        let res = gi_air_cascade(k, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up);
        if res.y > 0.5 {
            var vis = res.x;
            let d_edge = min(local_box, vec3<f32>(dims) - local_box);
            let edge_dist = min(d_edge.x, min(d_edge.y, d_edge.z));
            if edge_dist < 2.5 {
                let fade = smoothstep(0.5, 2.5, edge_dist);
                if k + 1u < count {
                    let coarse = gi_air_cascade(k + 1u, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up);
                    if coarse.y > 0.5 {
                        vis = mix(coarse.x, vis, fade);
                    }
                } else {
                    vis = mix(1.0, vis, fade);
                }
            }
            return vis;
        }
    }
    return select(1.0, 0.0, covered);
}

// Result of sampling the DDGI probe volume at an air point for 3D GI-lit volumetric fog
// (`froxel_inject.wesl`): upper-hemisphere sky visibility, isotropic vertical-average irradiance
// (`irradiance / pi` in cd/m², matching `fog_light`'s `sky_fill` 1:1), and cascade blend weight.
struct GiAirSample {
    sky_vis: f32,
    irradiance: vec3<f32>,
    gi_weight: f32,
}

// Samples a single cascade `k` at air point `p` for both sky visibility and vertical-average
// diffuse GI irradiance (`0.5 * (irr_up + irr_down)` in sqrt-space, matching `gi_probes.wesl`).
// `gi_weight` is `1.0` when active probes exist in the cell (even if occluded -> 0 light),
// `0.0` when the cascade does not cover `p` or has no active probes in the cell.
fn gi_air_cascade_sample(
    k: u32,
    p: vec3<f32>,
    irr_inner: f32,
    vis_inner: f32,
    reloc_on: bool,
    irr_size: vec2<f32>,
    vis_size: vec2<f32>,
    oct_up: vec2<f32>,
    oct_down: vec2<f32>,
) -> GiAirSample {
    let cas = gi_volume.cascades[k];
    let spacing = cas.origin_spacing.w;
    if spacing <= 0.0 {
        return GiAirSample(0.0, vec3(0.0), 0.0);
    }
    let dims = cas.dims_row_offset.xyz;
    let local_box = (p - cas.origin_spacing.xyz) / spacing;
    if any(local_box < vec3(0.0)) || any(local_box > vec3<f32>(dims)) {
        return GiAirSample(0.0, vec3(0.0), 0.0);
    }
    let row_offset = cas.dims_row_offset.w;
    let scroll = cas.scroll_base.xyz;
    let state_base = cas.scroll_base.w;
    let min_var_s = min(0.03 * spacing, 0.035);
    let local = clamp(local_box - 0.5, vec3(0.0), vec3<f32>(dims - 1u));
    let base = min(vec3<u32>(local), dims - 1u);
    let alpha = local - vec3<f32>(base);
    var sky_sum = 0.0;
    var irr_sum = vec3(0.0);
    var w_sum = 0.0;
    var tri_sum = 0.0;
    var raw_sum = 0.0;
    for (var i = 0u; i < 8u; i += 1u) {
        let offset = vec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        let tri = mix(1.0 - alpha, alpha, vec3<f32>(offset));
        let tri_w = tri.x * tri.y * tri.z;
        if tri_w <= 0.0 {
            continue;
        }
        let c = min(base + offset, dims - 1u);
        let s = (c + scroll) % dims;
        let slot_idx = s.x + dims.x * (s.y + dims.y * s.z);
        let state = gi_states[state_base + slot_idx];
        if state.w < 0.0 {
            continue;
        }
        let reloc = select(vec3(0.0), state.xyz, reloc_on);
        let probe_pos = cas.origin_spacing.xyz + (vec3<f32>(c) + 0.5) * spacing + reloc;
        let to_p = p - probe_pos;
        let dist = max(length(to_p), 0.0001);
        let tile = vec2<f32>(vec2(s.x + dims.x * s.y, row_offset + s.z));
        let vis_uv = (tile * (vis_inner + 2.0) + 1.0 + (gi_oct_encode(to_p / dist) * 0.5 + 0.5) * vis_inner) / vis_size;
        let moments = textureSampleLevel(gi_visibility, gi_sampler, vis_uv, 0.0).rg;
        var raw_w = 1.0;
        if dist > moments.x {
            let variance = max(abs(moments.x * moments.x - moments.y), min_var_s * min_var_s);
            let d = dist - moments.x;
            let cheb = variance / (variance + d * d);
            raw_w = max(cheb * cheb * cheb, 0.0);
        }
        tri_sum += tri_w;
        raw_sum += raw_w * tri_w;
        var w = raw_w;
        let crush = 0.2;
        if w < crush {
            w *= w * w / (crush * crush);
        }
        w *= tri_w;
        if w <= 0.0 {
            continue;
        }
        let tile_origin = tile * (irr_inner + 2.0) + 1.0;
        let uv_u = (tile_origin + (oct_up * 0.5 + 0.5) * irr_inner) / irr_size;
        let uv_d = (tile_origin + (oct_down * 0.5 + 0.5) * irr_inner) / irr_size;
        let tex_up = textureSampleLevel(gi_irradiance, gi_sampler, uv_u, 0.0);
        let tex_dn = textureSampleLevel(gi_irradiance, gi_sampler, uv_d, 0.0);
        let irr_up = sqrt(max(tex_up.rgb, vec3(0.0)));
        let irr_dn = sqrt(max(tex_dn.rgb, vec3(0.0)));
        sky_sum += saturate(tex_up.a) * w;
        irr_sum += 0.5 * (irr_up + irr_dn) * w;
        w_sum += w;
    }
    if w_sum > 1e-6 && raw_sum > 0.004 * tri_sum {
        let s_rgb = irr_sum / w_sum;
        return GiAirSample(saturate(sky_sum / w_sum), s_rgb * s_rgb * gi_volume.params.y, 1.0);
    }
    if tri_sum > 0.0 {
        return GiAirSample(0.0, vec3(0.0), 1.0);
    }
    return GiAirSample(0.0, vec3(0.0), 0.0);
}

// Samples DDGI sky visibility and 3D bounced air irradiance (`irradiance / pi`, cd/m²) at air
// point `p`, crossfading smoothly across cascades and fading `gi_weight` to 0 at the outermost
// cascade boundary (0.5..2.5 cells) so distant fog blends cleanly back to `sky_fill`.
fn gi_air_sample(p: vec3<f32>) -> GiAirSample {
    if !gi_air_on() {
        return GiAirSample(1.0, vec3(0.0), 0.0);
    }
    let count = min(gi_volume.counts.x, 4u);
    let irr_inner = f32(gi_volume.counts.y);
    let vis_inner = gi_volume.params.z;
    let reloc_on = (gi_volume.counts.z & 1u) != 0u;
    let irr_size = vec2<f32>(textureDimensions(gi_irradiance));
    let vis_size = vec2<f32>(textureDimensions(gi_visibility));
    let oct_up = gi_oct_encode(vec3(0.0, 1.0, 0.0));
    let oct_down = gi_oct_encode(vec3(0.0, -1.0, 0.0));
    var covered = false;
    for (var k = 0u; k < count; k += 1u) {
        let cas = gi_volume.cascades[k];
        let spacing = cas.origin_spacing.w;
        if spacing <= 0.0 {
            continue;
        }
        let dims = cas.dims_row_offset.xyz;
        let local_box = (p - cas.origin_spacing.xyz) / spacing;
        if any(local_box < vec3(0.0)) || any(local_box > vec3<f32>(dims)) {
            continue;
        }
        covered = true;
        let res = gi_air_cascade_sample(k, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up, oct_down);
        if res.gi_weight > 0.5 {
            var vis = res.sky_vis;
            var irr = res.irradiance;
            var gi_w = 1.0;
            let d_edge = min(local_box, vec3<f32>(dims) - local_box);
            let edge_dist = min(d_edge.x, min(d_edge.y, d_edge.z));
            if edge_dist < 2.5 {
                let fade = smoothstep(0.5, 2.5, edge_dist);
                if k + 1u < count {
                    let coarse = gi_air_cascade_sample(k + 1u, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up, oct_down);
                    if coarse.gi_weight > 0.5 {
                        vis = mix(coarse.sky_vis, vis, fade);
                        irr = mix(coarse.irradiance, irr, fade);
                    }
                } else {
                    vis = mix(1.0, vis, fade);
                    gi_w = fade;
                }
            }
            return GiAirSample(vis, irr, gi_w);
        }
    }
    if covered {
        return GiAirSample(0.0, vec3(0.0), 1.0);
    }
    return GiAirSample(1.0, vec3(0.0), 0.0);
}

// The share of the outdoor fog that stands in air seeing `sky_vis` of the sky. A roofed room still sees a
// sliver through its door and windows (~0.02-0.08): no fog; a street between tall walls (0.35 and up): all of it.
fn gi_fog_visibility(sky_vis: f32) -> f32 {
    return smoothstep(0.06, 0.28, saturate(sky_vis));
}

// `gi_fog_visibility` over the segment of `d` meters from `origin` along `rd`: its middle and just short of
// its end. Both in a room: 0; the end outside every cascade (a landscape through a window): at least half.
fn gi_segment_fog_visibility(origin: vec3<f32>, rd: vec3<f32>, d: f32) -> f32 {
    let mid = gi_fog_visibility(gi_air_sky_visibility(origin + rd * (0.5 * d)));
    let hit = gi_fog_visibility(gi_air_sky_visibility(origin + rd * (d - min(d * 0.1, 0.15))));
    return 0.5 * (mid + hit);
}
