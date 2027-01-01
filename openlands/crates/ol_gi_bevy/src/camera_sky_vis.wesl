// Single-thread DDGI sky visibility query at the active camera position for zero-raycast indoor
// exposure adaptation (`exposure-tonemap.md`, `lighting-v2.md`). Matches `ol_atmos_bevy`
// `gi_air_vis.wesl` `gi_air_sky_visibility` (Chebyshev visibility + 2-cell inter-cascade crossfade).

import bevy_pbr::render::mesh_view_types::GiProbeVolume;

@group(0) @binding(0) var<uniform> gi_volume: GiProbeVolume;
@group(0) @binding(1) var gi_irradiance: texture_2d<f32>;
@group(0) @binding(2) var gi_visibility: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> gi_states: array<vec4<f32>>;
@group(0) @binding(4) var gi_sampler: sampler;
@group(0) @binding(5) var<uniform> cam_pos: vec4<f32>;
@group(0) @binding(6) var<storage, read_write> out_vis: array<f32>;

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        return (1.0 - abs(p.yx)) * select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    }
    return p;
}

fn air_cascade(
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
        let vis_uv = (tile * (vis_inner + 2.0) + 1.0 + (oct_encode(to_p / dist) * 0.5 + 0.5) * vis_inner) / vis_size;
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

@compute @workgroup_size(1, 1, 1)
fn sample_camera_sky_vis() {
    let count = min(gi_volume.counts.x, 4u);
    if count == 0u || gi_volume.counts.y == 0u || (gi_volume.counts.z & 2u) == 0u {
        out_vis[0] = 1.0;
        return;
    }
    let p = cam_pos.xyz;
    let irr_inner = f32(gi_volume.counts.y);
    let vis_inner = gi_volume.params.z;
    let reloc_on = (gi_volume.counts.z & 1u) != 0u;
    let irr_size = vec2<f32>(textureDimensions(gi_irradiance));
    let vis_size = vec2<f32>(textureDimensions(gi_visibility));
    let oct_up = oct_encode(vec3(0.0, 1.0, 0.0));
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
        let res = air_cascade(k, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up);
        if res.y > 0.5 {
            var vis = res.x;
            let d_edge = min(local_box, vec3<f32>(dims) - local_box);
            let edge_dist = min(d_edge.x, min(d_edge.y, d_edge.z));
            if edge_dist < 2.5 {
                let fade = smoothstep(0.5, 2.5, edge_dist);
                if k + 1u < count {
                    let coarse = air_cascade(k + 1u, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up);
                    if coarse.y > 0.5 {
                        vis = mix(coarse.x, vis, fade);
                    }
                } else {
                    vis = mix(1.0, vis, fade);
                }
            }
            out_vis[0] = vis;
            return;
        }
    }
    out_vis[0] = select(1.0, 0.0, covered);
}
