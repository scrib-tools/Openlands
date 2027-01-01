// openlands patch (own, GI): DDGI probe-volume sampling (Majercik et al. 2019, "Dynamic
// Diffuse Global Illumination with Ray-Traced Irradiance Fields", JCGT 8(2)), written from the
// paper. Supports 1..=4 camera-following toroidal cascades stacked vertically in one irradiance
// atlas and one visibility atlas, per-probe relocation offsets and backface inactive-probe
// skipping (`gi_probe_states`, lighting-v2 Stage 3a). The atlases come from openlands ol_gi_bevy
// (probe_update.wesl); the octahedral mapping, tile layout and Chebyshev weight mirror openlands
// ol_gi::{ddgi, cascades} (tested there).

import package::render::mesh_view_bindings::{
    view,
    gi_probe_irradiance_atlas,
    gi_probe_visibility_atlas,
    gi_probe_sampler,
    gi_probe_volume,
    gi_probe_states,
    gi_gather,
    gi_gather_l1,
};

fn gi_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return select(vec2(-1.0), vec2(1.0), v >= vec2(0.0));
}

// Octahedral encoding of a unit direction to [-1, 1]^2 (ol_gi::oct_encode).
fn gi_oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) {
        return (1.0 - abs(p.yx)) * gi_sign_not_zero(p);
    }
    return p;
}

// Atlas UV of octahedral point `oct` in storage slot `s`'s tile inside a cascade with width
// `dims_x` and vertical tile row offset `row_offset` (ol_gi::AtlasLayout::uv + CascadeRig).
fn gi_cascade_atlas_uv(
    s: vec3<u32>,
    dims_x: u32,
    row_offset: u32,
    oct: vec2<f32>,
    inner: f32,
    atlas_size: vec2<f32>,
) -> vec2<f32> {
    let tile = vec2<f32>(vec2(s.x + dims_x * s.y, row_offset + s.z));
    let texel = tile * (inner + 2.0) + 1.0 + (oct * 0.5 + 0.5) * inner;
    return texel / atlas_size;
}

// Whether `world_position` lies inside cascade `k`'s box.
fn gi_inside_cascade(k: u32, world_position: vec3<f32>) -> bool {
    let cas = gi_probe_volume.cascades[k];
    if (cas.origin_spacing.w <= 0.0) {
        return false;
    }
    let local = (world_position - cas.origin_spacing.xyz) / cas.origin_spacing.w;
    return all(local >= vec3(0.0)) && all(local <= vec3<f32>(cas.dims_row_offset.xyz));
}

// Whether a world point lies inside any active probe cascade.
fn gi_probe_inside(world_position: vec3<f32>) -> bool {
    let count = min(gi_probe_volume.counts.x, 4u);
    for (var k = 0u; k < count; k += 1u) {
        if (gi_inside_cascade(k, world_position)) {
            return true;
        }
    }
    return false;
}

// Multiplier on the flat ambient light inside the volume (0: the probes replace it).
fn gi_probe_ambient_scale() -> f32 {
    return gi_probe_volume.params.w;
}

// Whether this probe rig's sky-hit visibility should occlude outdoor sky IBL specular & fog
// (true for exterior `GiCascades`, false for separate-interior `GiVolume`).
fn gi_probe_sky_occlusion_enabled() -> bool {
    return (gi_probe_volume.counts.z & 2u) != 0u;
}

// Live GI-only debug view (`ol_gi_bevy::GiDebugView` in `counts.w`):
// 0 = off, 1 = irradiance (neutral grey 0.5), 2 = diffuse (GI x albedo), 3 = sky_vis (0..1).
fn gi_probe_debug_mode() -> u32 {
    return gi_probe_volume.counts.w;
}

// Result of sampling the DDGI probe volume at a world-space point (lighting-v2 Stage 2a/3a).
struct GiProbeSample {
    // Diffuse irradiance / pi in Bevy env-map diffuse units.
    irradiance: vec3<f32>,
    // Share of the hemisphere around N seeing open sky, [0, 1] (stored in irradiance_atlas.a).
    sky_visibility: f32,
    // True when `world_position` lies inside a cascade and had non-zero active probe weights.
    valid: bool,
}

// Samples a single cascade `k` at `world_position` with toroidal wrapping, per-probe relocation,
// inactive-probe skipping, front-hemisphere backface rejection (using geometric normal `N_geo`)
// and Chebyshev visibility.
fn gi_sample_cascade(
    k: u32,
    world_position: vec3<f32>,
    N_geo: vec3<f32>,
    V: vec3<f32>,
    irr_oct: vec2<f32>,
    irr_size: vec2<f32>,
    vis_size: vec2<f32>,
) -> GiProbeSample {
    let cas = gi_probe_volume.cascades[k];
    let spacing = cas.origin_spacing.w;
    if (spacing <= 0.0) {
        return GiProbeSample(vec3(0.0), 1.0, false);
    }
    let dims = cas.dims_row_offset.xyz;
    let row_offset = cas.dims_row_offset.w;
    let scroll = cas.scroll_base.xyz;
    let state_base = cas.scroll_base.w;
    let irr_inner = f32(gi_probe_volume.counts.y);
    let vis_inner = gi_probe_volume.params.z;
    let reloc_on = (gi_probe_volume.counts.z & 1u) != 0u;

    // Cap bias to 0.08 m along a normal-heavy direction so coarser cascades (2.5 m, 6 m, 16 m)
    // never push the sample point across 0.15 m walls or slabs.
    let bias = min(gi_probe_volume.params.x * spacing, 0.08);
    let biased = world_position + normalize(N_geo * 0.75 + V * 0.25) * bias;
    // Probe space: logical probe (0,0,0) at 0.
    let local = clamp((biased - cas.origin_spacing.xyz) / spacing - 0.5, vec3(0.0), vec3<f32>(dims - 1u));
    let base = min(vec3<u32>(local), dims - 1u);
    let alpha = local - vec3<f32>(base);

    var sum = vec3(0.0);
    var sky_sum = 0.0;
    var weight_sum = 0.0;
    var raw_vis_sum = 0.0;
    var front_weight_sum = 0.0;
    var front_any = false;
    for (var i = 0u; i < 8u; i++) {
        let offset = vec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        let c = min(base + offset, dims - 1u);
        // Toroidal storage slot matching `ol_gi::CascadeState::storage_slot`.
        let s = (c + scroll) % dims;
        let slot_idx = s.x + dims.x * (s.y + dims.y * s.z);
        let state = gi_probe_states[state_base + slot_idx];
        // Skip probes classified inactive (trapped inside solid geometry).
        if (state.w < 0.0) {
            continue;
        }
        let reloc = select(vec3(0.0), state.xyz, reloc_on);
        let probe_position = cas.origin_spacing.xyz + (vec3<f32>(c) + 0.5) * spacing + reloc;

        // Strict front-hemisphere backface rejection (Majercik et al. 2021 / RTXGI 1.2): probes
        // behind the geometric surface plane cannot illuminate a thin-walled interior from outside
        // (no +0.2 floor, which leaks roof-edge exterior probes into wall/ceiling junctions).
        let true_dir = normalize(probe_position - world_position);
        let n_dot = dot(true_dir, N_geo);
        if (n_dot <= 0.0) {
            continue;
        }
        let tri = mix(1.0 - alpha, alpha, vec3<f32>(offset));
        let tri_w = tri.x * tri.y * tri.z;
        if (tri_w > 0.0) {
            front_any = true;
        }
        let front_w = smoothstep(0.0, 0.2, n_dot);

        // Chebyshev visibility from the probe's distance moments towards the biased point, with a
        // world-space-capped minimum variance floor (~3-3.5 cm) so coarse cascades never blow open
        // 0.15 m walls while thin rugs/furniture stay free of variance collapse.
        let to_point = biased - probe_position;
        let distance = max(length(to_point), 0.0001);
        let moments = textureSampleLevel(
            gi_probe_visibility_atlas,
            gi_probe_sampler,
            gi_cascade_atlas_uv(s, dims.x, row_offset, gi_oct_encode(to_point / distance), vis_inner, vis_size),
            0.0,
        ).rg;
        var raw_vis_w = 1.0;
        if (distance > moments.x) {
            let min_std = min(0.03 * spacing, 0.035);
            let min_var = min_std * min_std;
            let variance = max(abs(moments.x * moments.x - moments.y), min_var);
            let d = distance - moments.x;
            let chebyshev = variance / (variance + d * d);
            raw_vis_w = max(chebyshev * chebyshev * chebyshev, 0.0);
        }
        // Crush tiny visibility weights for relative probe selection only (so occluded outdoor
        // probes lose to visible indoor probes without turning slight grazing self-shadowing
        // into dark patches via `conf`).
        var vis_w = raw_vis_w;
        let crush = 0.2;
        if (vis_w < crush) {
            vis_w *= vis_w * vis_w / (crush * crush);
        }
        let fw = front_w * tri_w;
        let w = fw * vis_w;
        front_weight_sum += fw;
        raw_vis_sum += fw * raw_vis_w;

        if (w > 0.0) {
            let irr_tex = textureSampleLevel(
                gi_probe_irradiance_atlas,
                gi_probe_sampler,
                gi_cascade_atlas_uv(s, dims.x, row_offset, irr_oct, irr_inner, irr_size),
                0.0,
            );
            let sqrt_irr = sqrt(max(irr_tex.rgb, vec3(0.0)));
            let sky_a = saturate(irr_tex.a);
            sum += sqrt_irr * w;
            sky_sum += sky_a * w;
            weight_sum += w;
        }
    }
    if (weight_sum > 1e-6 && front_weight_sum > 1e-6) {
        let s_rgb = sum / weight_sum;
        let sky = saturate(sky_sum / weight_sum);
        // Confidence from uncrushed Chebyshev^3 visibility ratio: seals 0.15 m walls (~5e-5)
        // while avoiding false dark patches on grazing floors, rugs, and furniture (~0.008+).
        let raw_vis_ratio = saturate(raw_vis_sum / front_weight_sum);
        let conf = smoothstep(0.0, 0.004, raw_vis_ratio);
        return GiProbeSample(s_rgb * s_rgb * gi_probe_volume.params.y * conf, sky * conf, true);
    }
    if (front_any) {
        return GiProbeSample(vec3(0.0), 0.0, true);
    }
    return GiProbeSample(vec3(0.0), 0.0, false);
}

// Diffuse irradiance / pi and directional sky visibility at a surface point (shading normal N,
// geometric normal N_geo, unit direction to the eye V), in the units of Bevy's environment map
// diffuse: selects the finest cascade containing `world_position`, smoothly blends over its outer
// 1-probe shell into the next coarser cascade, and walks all coarser cascades before returning a
// dark occluded sample (never falling back to unoccluded sky inside a covered cascade).
fn gi_probe_sample_geo(world_position: vec3<f32>, N: vec3<f32>, N_geo: vec3<f32>, V: vec3<f32>) -> GiProbeSample {
    let count = min(gi_probe_volume.counts.x, 4u);
    if (count == 0u || gi_probe_volume.counts.y == 0u) {
        return GiProbeSample(vec3(0.0), 1.0, false);
    }
    let irr_oct = gi_oct_encode(N);
    let irr_size = vec2<f32>(textureDimensions(gi_probe_irradiance_atlas));
    let vis_size = vec2<f32>(textureDimensions(gi_probe_visibility_atlas));
    var covered = false;

    for (var k = 0u; k < count; k += 1u) {
        let cas = gi_probe_volume.cascades[k];
        let spacing = cas.origin_spacing.w;
        if (spacing <= 0.0) {
            continue;
        }
        let dims_f = vec3<f32>(cas.dims_row_offset.xyz);
        let local_box = (world_position - cas.origin_spacing.xyz) / spacing;
        if (any(local_box < vec3(0.0)) || any(local_box > dims_f)) {
            continue;
        }
        covered = true;
        let fine = gi_sample_cascade(k, world_position, N_geo, V, irr_oct, irr_size, vis_size);
        if (!fine.valid) {
            continue;
        }
        if (k + 1u < count) {
            // Distance in probe cells from the cascade boundary; outermost probe centres sit at 0.5.
            // Blend smoothly across a 2.5-cell shell (2.5 m in C0, 5 m in C1) so cascade handoffs
            // never pop abruptly as the player walks toward a doorway or wall.
            let edge_lo = min(local_box.x, min(local_box.y, local_box.z));
            let edge_hi = min(dims_f.x - local_box.x, min(dims_f.y - local_box.y, dims_f.z - local_box.z));
            let edge_dist = min(edge_lo, edge_hi);
            if (edge_dist < 3.0) {
                let coarse = gi_sample_cascade(k + 1u, world_position, N_geo, V, irr_oct, irr_size, vis_size);
                if (coarse.valid) {
                    let t = smoothstep(0.5, 3.0, edge_dist);
                    return GiProbeSample(
                        mix(coarse.irradiance, fine.irradiance, t),
                        mix(coarse.sky_visibility, fine.sky_visibility, t),
                        true,
                    );
                }
            }
        }
        return fine;
    }
    if (covered) {
        return GiProbeSample(vec3(0.0), 0.0, true);
    }
    return GiProbeSample(vec3(0.0), 1.0, false);
}

// Whether the per-pixel final gather is active this frame (`counts.z` bit 2).
fn gi_gather_active() -> bool {
    return (gi_probe_volume.counts.z & 4u) != 0u;
}

// Geomerics non-negative Zonal Harmonics irradiance evaluation (ringing-free for any |l1| <= y0).
fn gi_zh_irradiance(y0: f32, l1: vec3<f32>, n: vec3<f32>) -> f32 {
    let len = length(l1);
    if (y0 <= 1e-6 || len <= 1e-6) {
        return max(y0, 0.0);
    }
    let r = saturate(len / y0);
    let q = 0.5 * (1.0 + dot(l1 / len, n));
    let p = 1.0 + 2.0 * r;
    let a = (1.0 - r) / (1.0 + r);
    return y0 * (a + (1.0 - a) * (p + 1.0) * pow(q, p));
}

// The final gather at an opaque surface's pixel (`viewport_pixel`: inside the viewport), in the probes' units; not valid while
// the gather is off or where the prepass drew nothing. The gather target stores pre-exposed radiance (x view.exposure) to stay
// inside Rgba16Float precision across day/night; divide it back out here so callers receive unexposed physical irradiance / pi.
// When `counts.z` bit 3 is set, modulates the chroma-preserving L0 irradiance by the ratio of Geomerics ZH at shading normal `N`
// over geometric normal `N_geo` (exact 1.0 when `N == N_geo`, crisp directional normal-map relief with zero negative ringing).
fn gi_gather_sample(viewport_pixel: vec2<f32>, N: vec3<f32>, N_geo: vec3<f32>) -> GiProbeSample {
    if (!gi_gather_active()) {
        return GiProbeSample(vec3(0.0), 1.0, false);
    }
    let px = vec2<i32>(viewport_pixel);
    let g = textureLoad(gi_gather, px, 0);
    var irr = max(g.rgb, vec3(0.0));
    if (g.a >= 0.0 && (gi_probe_volume.counts.z & 8u) != 0u) {
        let y0 = dot(irr, vec3(0.2126, 0.7152, 0.0722));
        let l1 = textureLoad(gi_gather_l1, px, 0).xyz;
        if (y0 > 1e-6) {
            let zh_n = gi_zh_irradiance(y0, l1, N);
            let zh_geo = gi_zh_irradiance(y0, l1, N_geo);
            let dir_scale = clamp(zh_n / max(zh_geo, 0.25 * y0), 0.0, 2.0);
            irr *= dir_scale;
        }
    }
    let inv_exposure = 1.0 / max(view.exposure, 1e-6);
    return GiProbeSample(irr * inv_exposure * gi_probe_volume.params.y, saturate(g.a), g.a >= 0.0);
}

// Raw RGB from the gather output texture for non-irradiance debug views (`history`, `traced_mismatch`).
fn gi_gather_debug_color(viewport_pixel: vec2<f32>) -> vec3<f32> {
    if (!gi_gather_active()) {
        return vec3(0.0);
    }
    return textureLoad(gi_gather, vec2<i32>(viewport_pixel), 0).rgb;
}

fn gi_probe_sample(world_position: vec3<f32>, N: vec3<f32>, V: vec3<f32>) -> GiProbeSample {
    return gi_probe_sample_geo(world_position, N, N, V);
}

fn gi_probe_irradiance(world_position: vec3<f32>, N: vec3<f32>, V: vec3<f32>) -> vec3<f32> {
    return gi_probe_sample(world_position, N, V).irradiance;
}

// Upper-hemisphere sky visibility in air/volumes (1.0 in open outdoor air over ground, 0.0 under
// a roof/ceiling): x = sky_visibility, y = valid (0 or 1).
fn gi_probe_sky_visibility(world_position: vec3<f32>) -> vec2<f32> {
    if (!gi_probe_sky_occlusion_enabled() || !gi_probe_inside(world_position)) {
        return vec2(1.0, 0.0);
    }
    let up = gi_probe_sample(world_position, vec3(0.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0));
    if (!up.valid) {
        return vec2(0.0, 1.0);
    }
    return vec2(up.sky_visibility, 1.0);
}
