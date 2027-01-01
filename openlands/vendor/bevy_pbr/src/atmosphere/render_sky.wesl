import package::atmosphere::{
    bindings::{view, settings, atmosphere_lut_sampler},
    bruneton_functions::sample_transmittance_lut_segment,
    functions::{
        sample_transmittance_lut,
        sample_sky_view_lut, direction_world_to_atmosphere,
        uv_to_ray_direction, uv_to_ndc, sample_aerial_view_lut,
        sample_sun_radiance, ndc_to_camera_dist, raymarch_atmosphere, 
        get_view_position, max_atmosphere_distance, airglow
    },
};

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_render::view::apply_hdr_ceiling;
import package::render::mesh_view_types::GiProbeVolume;

@if(DUAL_SOURCE_BLENDING)
enable dual_source_blending;

@if(MULTISAMPLED)
@group(0) @binding(13) var depth_texture: texture_depth_multisampled_2d;
@else
@group(0) @binding(13) var depth_texture: texture_depth_2d;

// openlands patch (own, LSO: light shaft occlusion), `openlands/docs/specs/aerial-shadow.md`
// "S3": a screen-space light shaft occlusion (`bevy_pbr::AtmosphereLightShafts`; field order is the
// layout of `GpuAtmosphereLightShafts`). `light_shafts_occlusion.r` = how much of the way from the
// pixel to the light is open sky (Mitchell 2007, UE "Light Shaft Occlusion").
@if(ATMOSPHERE_LIGHT_SHAFTS)
struct AtmosphereLightShafts {
    // Toward the light (world space).
    light_dir: vec3<f32>,
    darkness: f32,
    lobe_g: f32,
    // Sky shafts: sky pixels mask the key light's single scattering of their first `sky_distance`
    // meters too; 0 = the sky is stock.
    sky_distance: f32,
}

@if(ATMOSPHERE_LIGHT_SHAFTS)
@group(0) @binding(14) var<uniform> light_shafts: AtmosphereLightShafts;
@if(ATMOSPHERE_LIGHT_SHAFTS)
@group(0) @binding(15) var light_shafts_occlusion: texture_2d<f32>;
// A3 key split: the aerial view LUT's twin holding only the single scattering of the light toward
// `light_shafts.light_dir` (`aerial_view_lut.wesl` `ATMOSPHERE_KEY_SINGLE`, same log encoding).
@if(ATMOSPHERE_LIGHT_SHAFTS)
@group(0) @binding(16) var aerial_view_key_lut: texture_3d<f32>;

// openlands patch (own, lighting-v2): DDGI probe volume bindings (17..20) for occluding outdoor
// aerial perspective inside enclosed buildings (`counts.x == 0u` when absent).
@group(0) @binding(17) var<uniform> gi_probe_volume: GiProbeVolume;
@group(0) @binding(18) var gi_probe_irradiance_atlas: texture_2d<f32>;
@group(0) @binding(19) var gi_probe_visibility_atlas: texture_2d<f32>;
@group(0) @binding(20) var<storage, read> gi_probe_states: array<vec4<f32>>;

fn render_sky_oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        return (1.0 - abs(p.yx)) * select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    }
    return p;
}

// Single-cascade sampler matching openlands ol_atmos_bevy `gi_air_vis.wesl` `gi_air_cascade`.
fn render_sky_gi_air_cascade(
    k: u32,
    p: vec3<f32>,
    irr_inner: f32,
    vis_inner: f32,
    reloc_on: bool,
    irr_size: vec2<f32>,
    vis_size: vec2<f32>,
    oct_up: vec2<f32>,
) -> vec2<f32> {
    let cas = gi_probe_volume.cascades[k];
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
    // World-capped variance floor (`gi_probes.wesl`): a coarse cascade never opens a thin wall.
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
        let state = gi_probe_states[state_base + slot_idx];
        if state.w < 0.0 {
            continue;
        }
        let reloc = select(vec3(0.0), state.xyz, reloc_on);
        let probe_pos = cas.origin_spacing.xyz + (vec3<f32>(c) + 0.5) * spacing + reloc;
        let to_p = p - probe_pos;
        let dist = max(length(to_p), 0.0001);
        let tile = vec2<f32>(vec2(s.x + dims.x * s.y, row_offset + s.z));
        let vis_uv = (tile * (vis_inner + 2.0) + 1.0 + (render_sky_oct_encode(to_p / dist) * 0.5 + 0.5) * vis_inner) / vis_size;
        let moments = textureSampleLevel(gi_probe_visibility_atlas, atmosphere_lut_sampler, vis_uv, 0.0).rg;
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
        let sky_v = saturate(textureSampleLevel(gi_probe_irradiance_atlas, atmosphere_lut_sampler, uv_u, 0.0).a);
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

// Upper-hemisphere sky visibility at air point `p` in [0, 1] from the finest containing exterior
// DDGI cascade using relocation, inactive-probe skipping, and Chebyshev visibility so thin walls
// separate indoor air (0.0) from open outdoor air over ground (1.0), with a smooth 2-cell border
// crossfade between cascades. The same function as openlands ol_atmos_bevy `gi_air_vis.wesl`
// `gi_air_sky_visibility`: change both together.
fn render_sky_gi_air_vis(p: vec3<f32>) -> f32 {
    let count = min(gi_probe_volume.counts.x, 4u);
    if count == 0u || gi_probe_volume.counts.y == 0u || (gi_probe_volume.counts.z & 2u) == 0u {
        return 1.0;
    }
    let irr_inner = f32(gi_probe_volume.counts.y);
    let vis_inner = gi_probe_volume.params.z;
    let reloc_on = (gi_probe_volume.counts.z & 1u) != 0u;
    let irr_size = vec2<f32>(textureDimensions(gi_probe_irradiance_atlas));
    let vis_size = vec2<f32>(textureDimensions(gi_probe_visibility_atlas));
    let oct_up = render_sky_oct_encode(vec3(0.0, 1.0, 0.0));
    var covered = false;
    for (var k = 0u; k < count; k += 1u) {
        let cas = gi_probe_volume.cascades[k];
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
        let res = render_sky_gi_air_cascade(k, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up);
        if res.y > 0.5 {
            var vis = res.x;
            let d_edge = min(local_box, vec3<f32>(dims) - local_box);
            let edge_dist = min(d_edge.x, min(d_edge.y, d_edge.z));
            if edge_dist < 2.5 {
                let fade = smoothstep(0.5, 2.5, edge_dist);
                if k + 1u < count {
                    let coarse = render_sky_gi_air_cascade(k + 1u, p, irr_inner, vis_inner, reloc_on, irr_size, vis_size, oct_up);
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

// The share of the outdoor haze in air seeing `sky_vis` of the sky (`gi_air_vis.wesl`
// `gi_fog_visibility`): a roofed room's sliver through its door is none, a street is all of it.
fn render_sky_gi_haze_share(sky_vis: f32) -> f32 {
    return smoothstep(0.06, 0.28, saturate(sky_vis));
}

// `functions.wesl` `sample_aerial_view_lut` on the key LUT: same uvw, first-slice fade and `exp`.
@if(ATMOSPHERE_LIGHT_SHAFTS)
fn sample_aerial_view_key_lut(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let t_max = settings.aerial_view_lut_max_distance;
    let num_slices = f32(settings.aerial_view_lut_size.z);
    let uvw = vec3(uv, saturate(t / t_max - 0.5 / num_slices));
    let sample = textureSampleLevel(aerial_view_key_lut, atmosphere_lut_sampler, uvw, 0.0);
    let t_slice = t_max / num_slices;
    let fade = saturate(t / t_slice);
    return exp(sample.rgb) * fade;
}

// A3: the aerial in-scattering with the key light's single scattering masked by `occlusion`
// (1 = open): `total - (1 - occlusion) * min(key_single, total)`. Never below the unmasked rest
// `max(total - key_single, 0)` and never above `total` (Rayleigh fill, multiple scattering, the
// moon and every other light are untouched, so no dark disc where the light hides).
@if(ATMOSPHERE_LIGHT_SHAFTS)
fn mask_key_single(total: vec3<f32>, key_single: vec3<f32>, occlusion: f32) -> vec3<f32> {
    return total - (1.0 - clamp(occlusion, 0.0, 1.0)) * min(key_single, total);
}

// openlands patch (own, LSO, BG-291): a texel's weight for a pixel, both as scene distances
// (0: sky). A sky pixel takes sky texels only, a geometry pixel geometry texels by a Gaussian in
// octaves of the distance ratio (sigma 0.25, floor 1e-4). CPU twin:
// `ol_atmos::sun_visibility::tap_weight`.
@if(ATMOSPHERE_LIGHT_SHAFTS)
fn light_shaft_tap_weight(pixel: f32, tap: f32) -> f32 {
    let sky_pixel = pixel <= 0.0;
    let sky_tap = tap <= 0.0;
    if sky_pixel || sky_tap {
        return select(0.0, 1.0, sky_pixel == sky_tap);
    }
    let e = (log2(max(tap, 1.0)) - log2(max(pixel, 1.0))) / 0.25;
    return exp(-0.5 * e * e) + 1e-4;
}

// openlands patch (own, LSO, BG-291): the occlusion texture's red at `uv` from its four
// bilinear taps weighted by `light_shaft_tap_weight`; plain bilinear when none is of the pixel's
// kind, which is also what a texture without distances (blue 0) gives a geometry pixel. CPU twin:
// `ol_atmos::sun_visibility::read`.
@if(ATMOSPHERE_LIGHT_SHAFTS)
fn light_shaft_open(uv: vec2<f32>, pixel: f32) -> f32 {
    let size = vec2<f32>(textureDimensions(light_shafts_occlusion));
    let hp = uv * size - 0.5;
    let base = floor(hp);
    let f = hp - base;
    let last = vec2<i32>(size) - 1;
    var sum = 0.0;
    var plain = 0.0;
    var total = 0.0;
    for (var i = 0; i < 4; i += 1) {
        let o = vec2<i32>(i & 1, i >> 1u);
        let s = textureLoad(light_shafts_occlusion, clamp(vec2<i32>(base) + o, vec2(0), last), 0);
        let b = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y));
        let w = b * light_shaft_tap_weight(pixel, s.b);
        plain += b * s.r;
        sum += w * s.r;
        total += w;
    }
    if total < 1e-6 {
        return plain;
    }
    return sum / total;
}

// The key light's visibility on the pixel: `1 - darkness * (1 - o) * lobe`, `lobe` a forward lobe
// toward the light (Henyey-Greenstein normalised to 1 at the light; exactly 1 everywhere at
// `lobe_g` 0, so a per-pixel visibility texture passes through as `1 - darkness * (1 - o)`).
// CPU twin: `ol_atmos::shafts::{lobe, occlusion}`.
//
// BG-291: `pixel` is the pixel's scene distance (0: sky). The texture may be half resolution with
// one ray's visibility per texel, the nearest geometry of its 2×2 block, and that texel's scene
// distance in blue (0: sky): `light_shaft_open` takes the texels of the pixel's own kind.
@if(ATMOSPHERE_LIGHT_SHAFTS)
fn light_shaft_occlusion(uv: vec2<f32>, ray_dir_ws: vec3<f32>, pixel: f32) -> f32 {
    if light_shafts.darkness <= 0.0 {
        return 1.0;
    }
    let open = light_shaft_open(uv, pixel);
    let g = clamp(light_shafts.lobe_g, -0.999, 0.999);
    let cos_t = clamp(dot(ray_dir_ws, light_shafts.light_dir), -1.0, 1.0);
    let lobe = min(pow((1.0 - g) * (1.0 - g) / max((1.0 - g) * (1.0 - g) + 2.0 * g * (1.0 - cos_t), 1e-6), 1.5), 1.0);
    return clamp(1.0 - clamp(light_shafts.darkness, 0.0, 1.0) * (1.0 - clamp(open, 0.0, 1.0)) * lobe, 0.0, 1.0);
}

struct RenderSkyOutput {
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(0) inscattering: vec4<f32>,
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(1) transmittance: vec4<f32>,
    @else
    @location(0) inscattering: vec4<f32>,
}

@fragment
fn main(in: FullscreenVertexOutput) -> RenderSkyOutput {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), 0);

    let ray_dir_ws = uv_to_ray_direction(in.uv);
    let world_pos = get_view_position();
    let r = length(world_pos);
    let up = normalize(world_pos);
    let mu = dot(ray_dir_ws, up);
    let max_samples = settings.sky_max_samples;
    let should_raymarch = settings.rendering_method == 1u;

    var transmittance: vec3<f32>;
    var inscattering: vec3<f32>;

    let sun_radiance = sample_sun_radiance(ray_dir_ws);

    if depth == 0.0 {
        let ray_dir_as = direction_world_to_atmosphere(ray_dir_ws);
        transmittance = sample_transmittance_lut(r, mu);
        inscattering = sample_sky_view_lut(r, ray_dir_as);
        if should_raymarch {
            let t_max = max_atmosphere_distance(r, mu);
            let result = raymarch_atmosphere(world_pos, ray_dir_ws, t_max, max_samples, in.uv, true);
            // openlands patch (own, N2: sky glow): as the sky-view LUT carries it.
            inscattering = result.inscattering + airglow(r, mu);
            transmittance = result.transmittance;
        }
        // openlands patch (own, LSO, sky shafts): a sky ray's key-light single scattering of
        // its first `sky_distance` meters (the haze under the clouds) is masked as the geometry's
        // is, so cloud shadows draw crepuscular rays in the sky. Before the sun disc.
        @if(ATMOSPHERE_LIGHT_SHAFTS)
        {
            if !should_raymarch && light_shafts.sky_distance > 0.0 {
                let key_single = sample_aerial_view_key_lut(in.uv, light_shafts.sky_distance);
                inscattering = mask_key_single(inscattering, key_single, light_shaft_occlusion(in.uv, ray_dir_ws, 0.0));
            }
        }
        inscattering += sun_radiance * transmittance;
    } else {
        let t = ndc_to_camera_dist(vec3(uv_to_ndc(in.uv), depth));
        inscattering = sample_aerial_view_lut(in.uv, t);
        transmittance = sample_transmittance_lut_segment(r, mu, t);
        if should_raymarch {
            let result = raymarch_atmosphere(world_pos, ray_dir_ws, t, max_samples, in.uv, false);
            inscattering = result.inscattering;
            transmittance = result.transmittance;
        }
        // openlands patch (own, LSO: light shaft occlusion, A3 key split): only the key
        // light's single scattering is masked where the scene hides that light (sky pixels: above,
        // with `sky_distance`). The raymarched path (`rendering_method` 1, unused here)
        // has no key split and stays unmasked.
        @if(ATMOSPHERE_LIGHT_SHAFTS)
        {
            if !should_raymarch {
                let key_single = sample_aerial_view_key_lut(in.uv, t);
                inscattering = mask_key_single(inscattering, key_single, light_shaft_occlusion(in.uv, ray_dir_ws, t));
            }
        }
        // openlands patch (own, lighting-v2): outdoor aerial perspective only scatters where the
        // air along the camera-to-surface segment sees open sky; inside enclosed rooms covered by
        // the DDGI probe volume, modulate near-field aerial inscattering by DDGI sky visibility
        // so sunlit outdoor Rayleigh/Mie haze never fills dark interiors while distant landscapes
        // viewed through windows keep full aerial perspective.
        if gi_probe_volume.counts.x > 0u && (gi_probe_volume.counts.z & 2u) != 0u {
            let p_cam = view.world_position;
            let p_hit = p_cam + ray_dir_ws * t;
            let vis_mid = render_sky_gi_haze_share(render_sky_gi_air_vis(mix(p_cam, p_hit, 0.5)));
            let vis_hit = render_sky_gi_haze_share(render_sky_gi_air_vis(p_hit - ray_dir_ws * min(t * 0.1, 0.15)));
            inscattering *= 0.5 * (vis_mid + vis_hit);
        }
    }

    // exposure compensation
    // openlands patch (bevyengine/bevy#26211): HDR ceiling.
    inscattering = apply_hdr_ceiling(inscattering * view.exposure);

    @if(DUAL_SOURCE_BLENDING)
    return RenderSkyOutput(vec4(inscattering, 0.0), vec4(transmittance, 1.0));
    @if(!DUAL_SOURCE_BLENDING)
    let mean_transmittance = (transmittance.r + transmittance.g + transmittance.b) / 3.0;
    @if(!DUAL_SOURCE_BLENDING)
    return RenderSkyOutput(vec4(inscattering, mean_transmittance));
    
}
