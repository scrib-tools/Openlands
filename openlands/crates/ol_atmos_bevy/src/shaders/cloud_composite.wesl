// Depth-aware upsample of the half-resolution cloud history onto the main
// target, then the fog in front of it (weather.md "Fog", F2), as one
// `color × T + L` blend (One, SrcAlpha). A tap whose cloud lies behind this
// pixel's geometry is dropped, so mountains and far-field proxies keep sharp
// silhouettes against the clouds.
//
// Fog: the height and bank layers' closed-form optical depth to this
// pixel's own depth (full resolution, so depth edges are exact), the bank
// layer scaled by the traced bank modulation; lit by the key light (HG
// lobe) and the sky fill, both read from the per-frame `fog_light` texture. Sky pixels are fogged
// to `sky_distance`, which also dims the stars and moons behind.
//
// The cloud sits inside that fog column (WE12-FIX; UE5 Volumetric Cloud,
// Hillaire 2016/2020): the fog is evaluated a second time to the cloud's
// transmittance-weighted depth `tc`, which dims and lights the cloud; the
// rest of the column only reaches the scene behind it (`ol_atmos::fog::
// compose_fog_split`, the CPU twin). `clouds.cloud_fog == 0` (`--off cloudfog`)
// is the old order: the whole column in front of the cloud, which hid the
// deck from above behind the low fog under it.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::atmosphere::bindings::{view, settings, atmosphere_lut_sampler};
import bevy_pbr::atmosphere::functions::{uv_to_ndc, ndc_to_camera_dist, uv_to_ray_direction, sample_aerial_view_lut};
import bevy_pbr::render::mesh_view_types::GiProbeVolume;
import super::cloud_common::Clouds;
import super::fog::fog_phase;
import super::froxel_common::{Froxels, cloud_in_fog};
import super::far_weather::medium_to;
import super::bank_edges::{bank_decode, bank_same_depth, bank_tap, cut_near_share};
import super::sun_vis_common::{SunVisUse, sun_vis_read};

@if(MULTISAMPLED)
@group(0) @binding(13) var depth_texture: texture_depth_multisampled_2d;
@else
@group(0) @binding(13) var depth_texture: texture_depth_2d;

@group(1) @binding(0) var<uniform> clouds: Clouds;
@group(1) @binding(1) var cloud_color: texture_2d<f32>;
@group(1) @binding(2) var cloud_dist: texture_2d<f32>;
// `fog_light.wesl`: sky fill (texel 0), key light seen (1), its direction (2).
@group(1) @binding(3) var fog_light: texture_2d<f32>;
// The froxels (F3): their uniform and integrated volume; past `froxels.far` (or
// with froxels off) the analytic layers carry on from where they end.
@group(1) @binding(4) var<uniform> froxels: Froxels;
@group(1) @binding(5) var froxel_volume: texture_3d<f32>;
@group(1) @binding(6) var froxel_sampler: sampler;
// The sun-visibility pass (aerial-shadow.md "Architecture review", A2, `sun_visibility.rs`): its
// switch and its result (G = V_fog, the share of the fog's sun scattering that is lit); a stand-in
// with `enabled` 0 while it is off.
@group(1) @binding(7) var<uniform> sun_vis: SunVisUse;
@group(1) @binding(8) var sun_vis_texture: texture_2d<f32>;
// Sky shafts on cloud pixels (aerial-shadow.md "Sky shafts", round 2): the aerial view LUT's key
// twin (the key light's single scattering only; vendored `aerial_view_lut.wesl`), or a 1×1×1
// stand-in holding no light while it doesn't exist.
@group(1) @binding(9) var aerial_key_lut: texture_3d<f32>;

// The vendored `render_sky.wesl` `sample_aerial_view_key_lut` on this pass's binding: same uvw,
// first-slice fade and `exp` as `sample_aerial_view_lut`.
fn sample_aerial_key(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let t_max = settings.aerial_view_lut_max_distance;
    let num_slices = f32(settings.aerial_view_lut_size.z);
    let uvw = vec3(uv, saturate(t / t_max - 0.5 / num_slices));
    let sample = textureSampleLevel(aerial_key_lut, atmosphere_lut_sampler, uvw, 0.0);
    let fade = saturate(t / (t_max / num_slices));
    return exp(sample.rgb) * fade;
}

// The far weather's volume (`far_weather_march.wesl`), while `clouds.far_weather` is 2.
@group(1) @binding(10) var far_volume: texture_3d<f32>;
// With `near_edges`: the clouds up to each texel's nearest surface (`cloud_trace.wesl`).
@group(1) @binding(11) var cloud_near: texture_2d<f32>;
// The valley fog's optical depth (`valley_march.wesl`), or a stand-in (`fog.valley.w` 0).
@group(1) @binding(12) var valley_volume: texture_3d<f32>;
// Unified GI probe volume sky visibility for the analytic height-fog fallback (lighting-v2).
@group(1) @binding(13) var<uniform> gi_volume: GiProbeVolume;
@group(1) @binding(14) var gi_irradiance: texture_2d<f32>;
@group(1) @binding(15) var gi_visibility: texture_2d<f32>;
@group(1) @binding(16) var<storage, read> gi_states: array<vec4<f32>>;

fn composite_oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        return (1.0 - abs(p.yx)) * select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    }
    return p;
}

fn composite_gi_air_vis(p: vec3<f32>) -> f32 {
    let count = min(gi_volume.counts.x, 4u);
    if count == 0u || gi_volume.counts.y == 0u {
        return 1.0;
    }
    let irr_inner = f32(gi_volume.counts.y);
    let vis_inner = gi_volume.params.z;
    let reloc_on = (gi_volume.counts.z & 1u) != 0u;
    let irr_size = vec2<f32>(textureDimensions(gi_irradiance));
    let vis_size = vec2<f32>(textureDimensions(gi_visibility));
    let oct_up = composite_oct_encode(vec3(0.0, 1.0, 0.0));
    let oct_dn = composite_oct_encode(vec3(0.0, -1.0, 0.0));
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
        let row_offset = cas.dims_row_offset.w;
        let scroll = cas.scroll_base.xyz;
        let state_base = cas.scroll_base.w;
        let local = clamp(local_box - 0.5, vec3(0.0), vec3<f32>(dims - 1u));
        let base = min(vec3<u32>(local), dims - 1u);
        let alpha = local - vec3<f32>(base);
        var sky_sum = 0.0;
        var w_sum = 0.0;
        for (var i = 0u; i < 8u; i += 1u) {
            let offset = vec3(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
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
            let vis_uv = (tile * (vis_inner + 2.0) + 1.0 + (composite_oct_encode(to_p / dist) * 0.5 + 0.5) * vis_inner) / vis_size;
            let moments = textureSampleLevel(gi_visibility, froxel_sampler, vis_uv, 0.0).rg;
            var w = 1.0;
            if dist > moments.x {
                let variance = abs(moments.x * moments.x - moments.y);
                let d = dist - moments.x;
                let cheb = variance / (variance + d * d);
                w *= max(cheb * cheb * cheb, 0.0);
            }
            let crush = 0.2;
            if w < crush {
                w *= w * w / (crush * crush);
            }
            let tri = mix(1.0 - alpha, alpha, vec3<f32>(offset));
            w *= tri.x * tri.y * tri.z;
            if w <= 0.0 {
                continue;
            }
            let uv_u = (tile * (irr_inner + 2.0) + 1.0 + (oct_up * 0.5 + 0.5) * irr_inner) / irr_size;
            let uv_d = (tile * (irr_inner + 2.0) + 1.0 + (oct_dn * 0.5 + 0.5) * irr_inner) / irr_size;
            let sky_v = 0.5 * (
                saturate(textureSampleLevel(gi_irradiance, froxel_sampler, uv_u, 0.0).a)
                + saturate(textureSampleLevel(gi_irradiance, froxel_sampler, uv_d, 0.0).a)
            );
            sky_sum += sky_v * w;
            w_sum += w;
        }
        if w_sum > 1e-8 {
            return saturate(sky_sum / w_sum);
        }
    }
    return 1.0;
}

@fragment
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), 0);
    var scene_t = 1e30;
    if depth > 0.0 {
        scene_t = ndc_to_camera_dist(vec3(uv_to_ndc(in.uv), depth));
    }
    let hp = in.uv * clouds.half_size - 0.5;
    let base = floor(hp);
    let f = hp - base;
    let hmax = vec2<i32>(clouds.half_size) - 1;
    // Taps by population (research/clouds-upsampling.md): a sky pixel takes
    // open texels only (they traced the whole sky layer), a geometry pixel
    // prefers texels cut at its own depth, else open ones behind the occlusion
    // test, else plain bilinear. Color and bank share the weights.
    //
    // With `near_edges` (BG-291, `ol_atmos::cloud_edges`) a texel that holds a ridge and the sky has the
    // clouds up to each: the ridge's pixels take the ones that stop at the ridge, so a low cloud in front
    // of it reaches its outline. Without: such a texel is the sky's alone, its clouds lie behind the
    // ridge, and the ridge's pixels there had none, in steps of a texel block.
    //
    // The bank with `fog.bank_edges` (FOG-BANK, `ol_atmos::bank_edges`): each tap
    // holds it at its trace window's nearest and furthest depth; the pixel blends
    // them by its own log-depth, and the taps weigh bilaterally by how far that
    // depth lies outside each tap's range (UE's and Nubis' min/max-depth upsample),
    // so a land pixel at a silhouette takes the land's bank whichever population
    // its taps fell in.
    let sky = depth <= 0.0;
    let edges = clouds.fog.bank_edges != 0u;
    let bank_t = min(scene_t, clouds.fog.far);
    var edge_bank = 0.0;
    var edge_w = 0.0;
    var acc_sets = array<vec4<f32>, 3>(vec4(0.0), vec4(0.0), vec4(0.0));
    var bank_sets = vec3(0.0);
    var w_sets = vec3(0.0);
    // The cloud's depth per set: tap distances weighted by weight × opacity
    // (a dropped tap, transmittance 1, adds nothing).
    var dist_sets = vec3(0.0);
    var op_sets = vec3(0.0);
    for (var i = 0; i < 4; i += 1) {
        let o = vec2(i & 1, i >> 1u);
        let q = clamp(vec2<i32>(base) + o, vec2(0), hmax);
        var c = textureLoad(cloud_color, q, 0);
        let d = textureLoad(cloud_dist, q, 0);
        // With S1 (`stable_edges`) `d.x` is the resolve's accumulated distance and
        // `d.z` the block's phase-stable class, so at the horizon (grazing deck at
        // about the far terrain's distance) a tap no longer flips in and out of
        // this test or between sets with each jittered march.
        if d.x > scene_t * 1.02 + 10.0 {
            c = vec4(0.0, 0.0, 0.0, 1.0);
        }
        let w = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y));
        if edges {
            // The near distance is the surface's own; the bank stops at the fog's far.
            let near = bank_decode(d.w);
            let tap = bank_tap(bank_t, vec2(min(near.x, max(clouds.fog.far, 1.0)), near.y), bank_decode(d.y));
            edge_bank += tap.x * tap.y * w;
            edge_w += tap.y * w;
        }
        let open = d.z >= clouds.far;
        let own_cut = !open && abs(d.z - scene_t) <= 0.1 * scene_t + 5.0;
        var tap_t = d.x;
        var own_near = false;
        if clouds.near_edges != 0u && !sky && !own_cut {
            let near_t = bank_decode(d.w).x;
            own_near = bank_same_depth(near_t, scene_t);
            if own_near {
                c = textureLoad(cloud_near, q, 0);
                tap_t = min(cut_near_share(d.z) * near_t, scene_t);
            }
        }
        // Set 0: preferred (sky: open; geometry: cut at this depth, or its clouds up to it). 1: open. 2: all.
        let ws = vec3(w * f32(select(own_cut || own_near, open, sky)), w * f32(open), w);
        for (var s = 0; s < 3; s += 1) {
            acc_sets[s] += c * ws[s];
        }
        bank_sets += d.y * ws;
        w_sets += ws;
        let op = ws * (1.0 - c.a);
        dist_sets += tap_t * op;
        op_sets += op;
    }
    var pick = 2;
    if w_sets.x > 1e-4 {
        pick = 0;
    } else if w_sets.y > 1e-4 {
        pick = 1;
    }
    var acc = acc_sets[pick] / w_sets[pick];
    var bank = bank_sets[pick];
    var bank_w = w_sets[pick];
    if edges {
        bank = edge_bank;
        bank_w = max(edge_w, 1e-12);
    }

    // Sky shafts on cloud pixels: the cloud's colour carries the haze in front of it unmasked
    // (`cloud_trace.wesl`: `aerial(dist).inscatter × opacity`), while `render_sky` masks the open
    // sky's; mask that haze's key-light single scattering with the pixel's sky-ray `V_atmo`, to the
    // cloud's depth (`ol_atmos::sun_visibility::mask_cloud_front`, the twin). Before the fog, which
    // lies in front of the masked colour.
    let opacity = 1.0 - acc.a;
    // The sun visibility of this pixel's own kind of ray (sky or geometry at its depth): the
    // result is half resolution and a silhouette texel holds the geometry's ray (BG-291).
    var sun_seen = vec2(1.0);
    if sun_vis.enabled != 0u {
        sun_seen = saturate(sun_vis_read(sun_vis_texture, in.uv, select(0.0, scene_t, depth > 0.0)));
    }
    if sun_vis.enabled != 0u && sun_vis.sky != 0u && opacity > 1e-4 && op_sets[pick] > 1e-4 {
        let v_atmo = sun_seen.x;
        let t = min(dist_sets[pick] / op_sets[pick], settings.aerial_view_lut_max_distance);
        let key = min(sample_aerial_key(in.uv, t), sample_aerial_view_lut(in.uv, t));
        acc = vec4(max(acc.rgb - opacity * (1.0 - v_atmo) * key * view.exposure, vec3(0.0)), acc.a);
    }

    let fog = clouds.fog;
    // The far weather's reach: 0 while it has no volume (none, or in the cloud colour).
    let far_reach = select(0.0, 0.5 * clouds.map_size / max(clouds.map_inv_texel, 1e-9), clouds.far_weather == 2u);
    if fog.enabled != 0u || far_reach > 0.0 {
        let ro_c = view.world_position - clouds.planet_center;
        let r = length(ro_c);
        let up = ro_c / r;
        let rd = uv_to_ray_direction(in.uv);
        let mu = dot(up, rd);
        let d = select(max(fog.sky_distance, far_reach), scene_t, depth > 0.0);
        let key_seen = textureLoad(fog_light, vec2(1, 0), 0).rgb;
        let key_dir = textureLoad(fog_light, vec2(2, 0), 0).xyz;
        // The sun's share is shadowed where terrain or clouds hide the sun (FG-12), when the key
        // light is that sun; the ambient fill and the froxels (shadowed per froxel) are not. With
        // the sun-visibility pass: V_fog, the lit share of this ray's fog from the froxels' far on
        // (`sun_seen`, no lobe).
        var sun = key_seen * fog_phase(fog.phase_g, dot(rd, key_dir));
        if sun_vis.enabled != 0u && dot(key_dir, sun_vis.light_dir) > 0.99 {
            sun *= sun_seen.y;
        }
        // The isotropic sky fill (the froxels' too: no seam at their range).
        let ambient = textureLoad(fog_light, vec2(0, 0), 0).rgb * fog.ambient;
        var src = fog.albedo * (sun + ambient) * view.exposure;
        // When froxels are off (analytic near-field height fog), occlude outdoor sunlit fog
        // inside enclosed buildings covered by DDGI probes so dark rooms never fill with mist.
        if !sky && froxels.enabled == 0u && gi_volume.counts.x > 0u {
            let p_cam = view.world_position;
            let p_hit = p_cam + rd * d;
            let vis_mid = composite_gi_air_vis(mix(p_cam, p_hit, 0.5));
            let vis_hit = composite_gi_air_vis(p_hit - rd * min(d * 0.1, 0.15));
            src *= 0.5 * (vis_mid + vis_hit);
        }
        let h_cam = r - clouds.inner_radius;
        let ratio = bank / bank_w;
        let split = clouds.cloud_fog != 0u;
        let v_atmo = select(1.0, sun_seen.x, sun_vis.sky != 0u);
        // The fog and the far weather in it, as the translucent media pass takes them (`medium_to`).
        // The whole column: what the scene behind the clouds sees through.
        let full = medium_to(froxels, froxel_volume, froxel_sampler, far_volume, valley_volume, in.uv, fog, h_cam, mu, ratio, src, far_reach, v_atmo, split, d);
        var tc = d;
        if op_sets[pick] > 1e-4 {
            tc = min(dist_sets[pick] / op_sets[pick], d);
        }
        // The cloud inside the column: the fog to `tc` in front of it, the rest behind it. No cloud in
        // front of this depth (or `--off cloudfog`): the whole column in front.
        var front = full;
        if split && tc < d {
            front = medium_to(froxels, froxel_volume, froxel_sampler, far_volume, valley_volume, in.uv, fog, h_cam, mu, ratio, src, far_reach, v_atmo, split, tc);
        }
        acc = cloud_in_fog(full, front, acc);
    }

    if acc.a > 0.9995 && max(acc.r, max(acc.g, acc.b)) < 1e-6 {
        discard;
    }
    return acc;
}
