// Cloud raymarch at reduced resolution (weather.md "Clouds", Rendering 1-4).
//
// One fragment per traced pixel: in checkerboard mode the target is a
// quarter of the half-resolution history (one pixel of each 2×2 block per
// frame, rotating over 4 frames); otherwise it is the half-resolution
// history itself. Lighting uses Bevy's atmosphere LUTs: sun/moon radiance
// through the transmittance LUT at the sample (sunset reddening), sky fill
// from the sky-view LUT, ground bounce, and aerial perspective between the
// camera and the cloud (aerial-view LUT, transmittance LUT beyond its range).
// The march stops at the main depth buffer (no prepass needed).

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::atmosphere::{
    bindings::view,
    functions::{
        sample_transmittance_lut, sample_sky_view_lut,
        direction_world_to_atmosphere, uv_to_ray_direction, uv_to_ndc, ndc_to_camera_dist,
    },
};
import super::cloud_common::{WeatherSample, ramp, multi_scatter, powder, shell_segment, sub_pixel, ign, henyey_greenstein, ray_sphere, sharpen, in_scatter, powder_v2, beer3};
import super::fog::fog_phase;
import super::cloud_density::{clouds, genus_at, weather_sample_a, map_a, map_layer, ray_a, ray_b, ray_local_a, ray_local_b, height_fraction, cloud_density, cloud_density_at, cloud_density_unit, cloud_light_v2, footprint_lods, calm_v2, cirrus_hit, bank_mask, form_sunlight};
import super::key_light::{key_light, planet_lit_at};
import super::storm_march::{STORM_SEGMENTS, STORM_T0, FAR_SHEAR, storm_point, aerial, ground_bounce};
import super::bank_edges::{bank_encode, bank_near_share, bank_same_depth, cut_encode};

@if(MULTISAMPLED)
@group(0) @binding(13) var depth_texture: texture_depth_multisampled_2d;
@else
@group(0) @binding(13) var depth_texture: texture_depth_2d;
// Spatio-temporal blue noise, 2D array (`ol_atmos_bevy` `STBN_KTX2`; 1×1 when unavailable).
@group(1) @binding(6) var blue_noise: texture_2d_array<f32>;
// The v2 ambient (CL-4, `cloud_irradiance.wesl`): sky irradiance / π at 200 m (x 0) and 3 km (x 1).
@group(1) @binding(8) var cloud_irradiance: texture_2d<f32>;

struct TraceOutput {
    // Premultiplied cloud radiance (aerial perspective applied, exposed), and
    // the cloud's transmittance.
    @location(0) color: vec4<f32>,
    // R: transmittance-weighted distance to the cloud (reprojection,
    // upsampling). G: the ground-fog bank modulation (`bank_modulation`).
    // B: the cut depth (the scene distance that stopped the march), or
    // `clouds.far` for an open texel that saw sky. A: spare.
    // With `fog.bank_edges` (FOG-BANK), G and A are `bank_encode` pairs: G the
    // bank to the window's furthest depth, A to its nearest.
    // With `near_edges` B also packs the near clouds' distance (`cut_encode`).
    @location(1) dist: vec4<f32>,
    // With `near_edges`: the low clouds up to the window's NEAREST surface, as `color` holds them up to
    // the furthest (the same where the window holds one surface).
    @location(2) near: vec4<f32>,
};

// Optical depth (density × m) from `p` toward the light. Steps grow, so a few
// samples reach the far side of the layer.
// `a`: the primary sample's layer-A weather (per-ray map lookup or uniform);
// the per-sample map refetches it along the light. `b`: the primary sample's
// layer B (base, thickness, density, erosion), kept along the light (heights
// change over the border band, wider than the light march's reach).
fn light_optical_depth(p: vec3<f32>, l: vec3<f32>, steps: u32, w0: WeatherSample, a: vec4<f32>, b: vec4<f32>) -> f32 {
    var tau = 0.0;
    // Fewer steps cover the same reach (steps grow by 1.5: the reach of n
    // steps is a geometric sum), only more coarsely.
    let full = f32(max(clouds.light_steps, 1u));
    let reach_ratio = (pow(1.5, full) - 1.0) / (pow(1.5, f32(max(steps, 1u))) - 1.0);
    var step = max(b.y, 1.0) / full * reach_ratio;
    var t = step * 0.5;
    for (var i = 0u; i < steps; i += 1u) {
        let s = p + l * t;
        let h = height_fraction(s, b);
        if h < 0.0 || h > 1.0 {
            break;
        }
        // The first sample is a tenth of the layer away: the weather field
        // (kilometer-sized) is the one at `p` there; skip its two fetches.
        var w = w0;
        if i > 0u {
            var ai = a;
            if clouds.map_on == 1u {
                ai = map_a(s);
            }
            w = weather_sample_a(s, ai);
        }
        // v2 light samples: shape mip 1 (CL-3, cloudscape `lightOD`).
        tau += cloud_density_at(s, h, w, b, false, vec3(1.0, 0.0, 0.0)) * step;
        step *= 1.5;
        t += step;
    }
    return tau;
}

// The v2 light march (CL-4, `ol_atmos::light2`): `clouds.light_step0` growing x1.8, scaled by
// `reach_ratio` when `steps` is reduced by light LOD so distant/deep samples cover the same cloud
// thickness; samples sit at each interval's midpoint (jittered on step 0) and refetch weather by distance.
fn light_optical_depth_v2(p: vec3<f32>, l: vec3<f32>, steps: u32, w0: WeatherSample, a: vec4<f32>, b: vec4<f32>, jitter: f32) -> f32 {
    var tau = 0.0;
    let full = f32(max(clouds.light2_steps, 1u));
    let cur = f32(max(steps, 1u));
    let reach_ratio = (pow(1.8, full) - 1.0) / (pow(1.8, cur) - 1.0);
    var ds = clouds.light_step0 * reach_ratio;
    var prev_ds = ds;
    var t_l = ds * (0.35 + 0.3 * jitter);
    for (var i = 0u; i < steps; i += 1u) {
        if i > 0u {
            t_l += 0.5 * (prev_ds + ds);
        }
        let s = p + l * t_l;
        let h = height_fraction(s, b);
        if h < 0.0 || h > 1.0 {
            break;
        }
        var w = w0;
        if t_l > 400.0 {
            var ai = a;
            if clouds.map_on == 1u {
                ai = map_a(s);
            }
            w = weather_sample_a(s, ai);
        }
        if calm_v2(w) {
            tau += cloud_light_v2(s, h, w, i < clouds.light2_eroded) * b.z * ds;
        } else {
            tau += cloud_density_at(s, h, w, b, false, vec3(1.0, 0.0, 0.0)) * ds;
        }
        prev_ds = ds;
        ds *= 1.8;
    }
    return tau;
}

// The planet's shadow (`key_light.wesl`).
fn planet_lit(r: f32, mu: f32) -> f32 {
    return planet_lit_at(clouds.inner_radius, r, mu);
}

// The ground-fog banks along the ray (weather.md "Fog", the far fog): how
// much of the bank layer's analytic optical depth the bank noise lets
// through, weighted by what the eye still sees (0 between banks, 1 inside).
// The composite multiplies the layer's closed form by it at full resolution,
// so depth edges stay exact. Steps are quadratic in distance (fine near the
// eye, where shapes are read); the march stops where the fog turns opaque.
// Returns (x) the ratio up to `d_near` and (y) up to `d_max`, from one march:
// each sample's interval counts toward the near ratio by its share before
// `d_near` (FOG-BANK, `ol_atmos::bank_edges`; y alone is the old value).
fn bank_modulation(ro: vec3<f32>, rd: vec3<f32>, h0: f32, mu: f32, d_near: f32, d_max: f32, jitter: f32) -> vec2<f32> {
    let f = clouds.fog;
    let top = f.bank_base + 6.0 * f.bank_falloff;
    var t0 = 0.0;
    var t1 = d_max;
    if h0 > top {
        if mu > -1e-4 {
            return vec2(1.0);
        }
        t0 = (top - h0) / mu;
    } else if mu > 1e-4 {
        t1 = min(t1, (top - h0) / mu);
    }
    if t1 <= t0 {
        return vec2(1.0);
    }
    let n = f32(max(f.steps, 1u));
    let span = t1 - t0;
    var plain = vec2(0.0);
    var noisy = vec2(0.0);
    var tau = 0.0;
    for (var i = 0u; i < f.steps; i += 1u) {
        let u = (f32(i) + jitter) / n;
        let t = t0 + span * u * u;
        let ds = span * (2.0 * f32(i) + 1.0) / (n * n);
        let h = h0 + mu * t;
        let sigma = f.bank_density * exp(-max(h - f.bank_base, 0.0) / f.bank_falloff);
        let mask = bank_mask(ro + rd * t);
        let w = sigma * ds * exp(-tau);
        let a = f32(i) / n;
        let b = (f32(i) + 1.0) / n;
        let share = bank_near_share(t0 + span * a * a, t0 + span * b * b, d_near);
        plain += w * vec2(share, 1.0);
        noisy += w * mask * vec2(share, 1.0);
        tau += sigma * mask * ds;
        if tau > 8.0 {
            break;
        }
    }
    return select(vec2(1.0), noisy / max(plain, vec2(1e-30)), plain > vec2(1e-7));
}

// Distant weather (weather.md WE4d): precipitation shafts under wet map
// cells and far fog by location, marched below the cloud deck out to the
// map window's half width (High/Ultra: per-sample map only). Both add only
// what the camera's own weather lacks: shaft extinction is the map's
// precipitation extinction (`PrecipKind.extinction` × intensity, layer D, the
// number `visibility_m` uses) minus the camera's, and the fog term the map's
// height-fog density minus the camera's, on the camera layer's height
// profile. At the camera both are zero, so the near rain (particles) and the
// analytic fog are unchanged and crossing a border band fades the curtain out
// exactly as the camera's weather fades in (no pop, no double rain).
struct FarWeather {
    color: vec3<f32>,
    transmittance: f32,
    dist_sum: f32,
    weight: f32,
};

const FAR_STEPS: u32 = 8u;

// The WE4d march (`--off stormshape`, the A/B): 8 jittered steps over the region column.
fn far_weather(ro: vec3<f32>, rd: vec3<f32>, scene_t: f32, jitter: f32, light_color: vec3<f32>, l: vec3<f32>, cos_t: f32, fill0: vec3<f32>) -> FarWeather {
    var out: FarWeather;
    out.color = vec3(0.0);
    out.transmittance = 1.0;
    out.dist_sum = 0.0;
    out.weight = 0.0;
    let t0 = 32.0;
    let t1 = min(scene_t, 0.5 * clouds.map_size / max(clouds.map_inv_texel, 1e-9));
    if t1 <= t0 {
        return out;
    }
    let cam_c = map_layer(ro, 2);
    let cam_d = map_layer(ro, 3);
    let f = clouds.fog;
    let fog_on = f.enabled != 0u && f.height_falloff > 0.0;
    let wl = length(clouds.wind_step.xz);
    let shear = select(vec2(0.0), clouds.wind_step.xz / max(wl, 1e-9) * FAR_SHEAR, wl > 1e-6);
    let sun_phase = fog_phase(0.6, cos_t);
    let n = f32(FAR_STEPS);
    let span = t1 - t0;
    var tr = 1.0;
    for (var i = 0u; i < FAR_STEPS; i += 1u) {
        // Quadratic in distance like the bank march: fine near the hand-off.
        let u = (f32(i) + jitter) / n;
        let t = t0 + span * u * u;
        let ds = span * (2.0 * f32(i) + 1.0) / (n * n);
        let p = ro + rd * t;
        let pc = p - clouds.planet_center;
        let r = length(pc);
        let alt = r - clouds.inner_radius;
        let b = map_layer(p, 1);
        let d = map_layer(p, 3);
        var sigma_p = 0.0;
        var sigma_f = 0.0;
        var shadow = 1.0;
        var dim = 1.0;
        var grey = 0.0;
        let dp = max(d.x - cam_d.x, 0.0) * 1e-3;
        if dp > 0.0 && alt < b.x {
            // The rain at `p` left the base upwind; it falls where the deck's
            // cells are (the clouds' own weather noise), so curtains hang under
            // the storm's cells, not under the whole region.
            let q = p + vec3(shear.x, 0.0, shear.y) * (b.x - alt);
            let w = weather_sample_a(q, map_a(q));
            sigma_p = dp * ramp(0.05, 0.5, w.coverage) * (1.0 - ramp(b.x - 150.0, b.x, alt)) * ramp(32.0, 128.0, t);
            // Key light through the deck above (a column estimate from the
            // map: dark under the cell, bright at its sunlit edge), sky fill
            // dimmed by the wet deck like the clouds' own.
            shadow = exp(-w.coverage * b.z * b.y * clouds.extinction * 0.3);
            dim = 1.0 - 0.6 * w.wetness;
            // Under the deck the sky fill is cloud light: grey, not the blue zenith.
            grey = w.coverage;
        }
        if fog_on {
            let c = map_layer(p, 2);
            sigma_f = max(c.z - cam_c.z, 0.0) * exp(min(-(alt - f.height_base) / f.height_falloff, 2.0));
        }
        let sigma = sigma_p + sigma_f;
        if sigma <= 1e-9 {
            continue;
        }
        let mu_l = dot(pc / r, l);
        let sun = light_color * sample_transmittance_lut(r, mu_l) * planet_lit(r, mu_l) * sun_phase;
        let tint = d.yzw / max(d.x, 1e-6);
        let fill = mix(fill0, vec3(dot(fill0, vec3(0.2126, 0.7152, 0.0722))), grey);
        var scattered = sigma_p * tint * (sun * shadow + fill * dim);
        if sigma_f > 0.0 {
            // The view's ambient as in `fog_light.wesl` (the near fog's fill: no seam).
            scattered += sigma_f * f.albedo * (sun + (fill0 + f.view_ambient) * f.ambient);
        }
        let step_t = exp(-sigma * ds);
        out.color += tr * (scattered - scattered * step_t) / sigma;
        let absorbed = tr * (1.0 - step_t);
        out.dist_sum += t * absorbed;
        out.weight += absorbed;
        tr *= step_t;
        if tr < 0.01 {
            break;
        }
    }
    out.transmittance = tr;
    return out;
}

fn far_weather_shaped(ro: vec3<f32>, rd: vec3<f32>, scene_t: f32, light_color: vec3<f32>, l: vec3<f32>, cos_t: f32, fill0: vec3<f32>) -> FarWeather {
    var out: FarWeather;
    out.color = vec3(0.0);
    out.transmittance = 1.0;
    out.dist_sum = 0.0;
    out.weight = 0.0;
    let t0 = STORM_T0;
    let t1 = min(scene_t, 0.5 * clouds.map_size / max(clouds.map_inv_texel, 1e-9));
    if t1 <= t0 {
        return out;
    }
    let cam_c = map_layer(ro, 2);
    let cam_d = map_layer(ro, 3);
    let fog_on = clouds.fog.enabled != 0u && clouds.fog.height_falloff > 0.0;
    let wl = length(clouds.wind_step.xz);
    let shear = select(vec2(0.0), clouds.wind_step.xz / max(wl, 1e-9) * FAR_SHEAR, wl > 1e-6);
    let sun_phase = fog_phase(0.6, cos_t);
    let n = f32(STORM_SEGMENTS);
    let span = t1 - t0;
    var tr = 1.0;
    var prev = storm_point(ro, rd, t0, span, cam_c, cam_d, fog_on, shear, sun_phase, light_color, l, fill0);
    var prev_t = t0;
    for (var i = 1u; i <= STORM_SEGMENTS; i += 1u) {
        let u = f32(i) / n;
        let t = t0 + span * u * u;
        let cur = storm_point(ro, rd, t, span, cam_c, cam_d, fog_on, shear, sun_phase, light_color, l, fill0);
        let sum = prev.w + cur.w;
        let tau = 0.5 * sum * (t - prev_t);
        if tau > 1e-9 {
            let step_t = exp(-tau);
            let absorbed = tr * (1.0 - step_t);
            // Source per unit extinction, extinction-weighted over the segment.
            out.color += absorbed * (prev.xyz + cur.xyz) / sum;
            out.dist_sum += 0.5 * (t + prev_t) * absorbed;
            out.weight += absorbed;
            tr *= step_t;
            if tr < 0.01 {
                break;
            }
        }
        prev = cur;
        prev_t = t;
    }
    out.transmittance = tr;
    return out;
}

// The march jitter (WE-10 fix 1): spatio-temporal blue noise (STBN, Wolfe et al. 2022) at the
// traced pixel, one layer per visit of this half-resolution pixel (consecutive layers under the
// checkerboard, where a pixel is traced one frame in four), shifted by the golden ratio each
// cycle of layers (R1) so the sequence doesn't repeat. The four pixels of a checkerboard block
// share a traced pixel and a visit, so each reads the tile at its own toroidal offset (else a
// block would take one jitter four times over). Gradient noise when off or missing.
fn march_jitter(block: vec2<u32>, half_px: vec2<f32>) -> f32 {
    let size = textureDimensions(blue_noise);
    if clouds.blue_noise == 0u || size.x < 2u {
        return ign(half_px, clouds.frame);
    }
    let checker = clouds.checkerboard != 0u;
    let visit = select(clouds.frame, clouds.frame / 4u, checker);
    let slot = select(0u, clouds.frame % 4u, checker);
    let layers = textureNumLayers(blue_noise);
    let n = textureLoad(blue_noise, (block + slot * vec2(37u, 83u)) % size, visit % layers, 0).x;
    return fract(n + 0.618034 * f32(visit / layers));
}

// What the low clouds' march reads besides its ray: the key light (with sky scatter share, un-deck_sun-dimmed),
// its base-to-top deck_sun shares (`deck_sun` at base, `deck_top` at top), angle to the ray, and fill terms.
struct MarchLight {
    l: vec3<f32>,
    color: vec3<f32>,
    deck_sun: f32,
    deck_top: f32,
    cos_t: f32,
    sky_up: vec3<f32>,
    bounce: vec3<f32>,
    irr_bottom: vec3<f32>,
    irr_top: vec3<f32>,
};

// The low clouds between `start` and `end` on a ray: radiance (premultiplied), transmittance, and the
// distance sum with its weight.
struct LowClouds {
    luminance: vec3<f32>,
    transmittance: f32,
    dist_sum: f32,
    weight_sum: f32,
};

fn march_low(ro: vec3<f32>, rd: vec3<f32>, start: f32, end: f32, jitter: f32, light: MarchLight) -> LowClouds {
    let l = light.l;
    let light_color = light.color;
    let cos_t = light.cos_t;
    let sky_up = light.sky_up;
    let bounce = light.bounce;
    let irr_bottom = light.irr_bottom;
    let irr_top = light.irr_top;
    // Step length grows with distance (`ds = 0.05 * b.y + g * t`, constant angular footprint as in
    // Nubis and UE5 volumetric clouds) for both v1 and v2, so near thin decks get fine steps while
    // grazing horizon rays still reach `end` within the step budget.
    let span = max(end - start, 0.0);
    let v2_march = clouds.noise_v2 == 1u;
    let n_budget = select(f32(clouds.max_steps), f32(clouds.march_steps), v2_march);
    let ds0 = max(clouds.thickness / 20.0, 20.0);
    let t_ref = max(start, 8.0 * ds0);
    let g = 0.5 * max(pow(max(end, t_ref) / t_ref, 1.0 / max(n_budget, 1.0)) - 1.0, 0.0);
    let ds_max = max(span / f32(max(clouds.min_steps, 1u)), 1.0);
    var ds = min(max(ds0 + g * start, 15.0), ds_max);
    // Preserve sub-step STBN jitter on step 0 (clamping step-back to `start` wiped jitter out and
    // locked permanent horizontal contour bands into overcast/low decks).
    let t_first = start + ds * jitter;
    var t = t_first;
    // The world weather map: per sample (High/Ultra) or 3 lookups per ray (Medium/Low).
    let ray = ray_a(ro, rd, start, end);
    let ray_heights = ray_b(ro, rd, start, end);
    let inv_span = 1.0 / max(span, 1e-3);

    var transmittance = 1.0;
    var luminance = vec3(0.0);
    var dist_sum = 0.0;
    var weight_sum = 0.0;
    // Empty-space skipping (Schneider 2015): outside cloud, march at twice
    // the step with the cheap (unlit, uneroded) density; on a hit, step back
    // and march at full rate until a run of empty samples.
    var coarse = true;
    var empty_run = 0u;
    var guard = 0u;
    let guard_max = select(clouds.max_steps * 2u, max(clouds.max_steps, clouds.march_steps) * 2u + 8u, v2_march);
    while t < end && transmittance >= 0.01 && guard < guard_max {
        guard += 1u;
        let p = ro + rd * t;
        let pc = p - clouds.planet_center;
        let r = length(pc);
        let f = (t - start) * inv_span;
        // The local layer (base, thickness, density, erosion): map layer B.
        let b = ray_local_b(ray_heights, f, p);
        // The step: a twentieth of the local layer plus the distance term (same `ds` for coarse and
        // fine so coarse step-back `t - ds` never lands out of reach of 4 fine steps and ping-pongs).
        ds = min(max(0.05 * max(b.y, 1.0) + g * t, 15.0), ds_max);
        let h = (r - clouds.inner_radius - b.x) / max(b.y, 1.0);
        // Outside the local deck inside the multi-climate envelope: skip all weather & 3-D fetches.
        if h < 0.0 || h > 1.0 || b.z <= 0.0 {
            t += select(ds, 2.0 * ds, coarse);
            continue;
        }
        let a = ray_local_a(ray, f, p);
        let w = weather_sample_a(p, a);
        // The v2 noise's footprint mips at this distance (CL-3).
        let lod = footprint_lods(t);
        if coarse {
            if cloud_density_at(p, h, w, b, false, lod) > 0.0 {
                coarse = false;
                empty_run = 0u;
                t = max(t - ds, t_first);
            } else {
                t += 2.0 * ds;
            }
            continue;
        }
        // Fade the deck over the last quarter of the reach, in the density
        // itself so it stops absorbing as well as glowing.
        let reach = 1.0 - ramp(clouds.far * 0.75, clouds.far, t);
        // Edge sharpness on the primary sample (v2, `sharpen`); `d0` stays unsharpened (0..1, before `b.z`).
        let d0 = cloud_density_unit(p, h, w, b, true, lod);
        let density = select(d0, sharpen(d0, saturate(clouds.sharpness * genus_at(w.kind).mult.x)), calm_v2(w)) * b.z * reach;
        if density <= 0.0 {
            empty_run += 1u;
            coarse = empty_run >= 4u;
        } else {
            empty_run = 0u;
            let sigma = density * clouds.extinction;
            let mu_l = dot(pc / r, l);
            let sun_t = sample_transmittance_lut(r, mu_l) * planet_lit(r, mu_l);
            // Wetness darkens the storm's rain-heavy base, not its sunlit top or anvil rim.
            let wet_base = w.wetness * (1.0 - 0.75 * saturate(h));
            let dark = 1.0 + 1.2 * wet_base;
            // Lighting LOD: deep in the cloud (little of it still reaches the
            // eye) and far away (a few pixels per cloud) two light samples do.
            let full_light = transmittance > 0.3 && t < clouds.far * 0.15;
            // v2 (CL-4/5, calm samples): light march, phase, powder and Nubis in-scatter;
            // else (and with `noise_v2` 0) the v1 terms, bit for bit.
            let v2s = calm_v2(w);
            var od: f32;
            var ms: f32;
            var pw: f32;
            var ins = 1.0;
            if v2s {
                let light_n = select(min(clouds.light2_steps, 2u), clouds.light2_steps, full_light || clouds.light_lod == 0u);
                od = light_optical_depth_v2(p, l, light_n, w, a, b, jitter) * clouds.extinction * dark;
                if clouds.silver_strong == 1u {
                    ms = beer3(od, cos_t, clouds.g_fwd, clouds.g_back, clouds.fwd_weight);
                } else {
                    ms = multi_scatter(od, cos_t, clouds.phase_g, clouds.ms_falloff, clouds.ms_octaves);
                }
                pw = powder_v2(sigma, clouds.powder_depth, cos_t);
                ins = in_scatter(d0, h, clouds.crease);
            } else {
                let light_n = select(min(clouds.light_steps, 2u), clouds.light_steps, full_light);
                od = light_optical_depth(p, l, light_n, w, a, b) * clouds.extinction * dark;
                ms = multi_scatter(od, cos_t, clouds.phase_g, clouds.ms_falloff, clouds.ms_octaves);
                pw = powder(density, cos_t, clouds.powder);
            }
            let sun_ins = select(1.0, mix(1.0, ins, 0.5), v2s);
            // `deck_sun` keeps storm undersides dark while ramping toward `deck_top` (`sun_scatter`, or
            // higher if boosted by the lab slider) on sunlit towers & anvil rims without losing `sun_scatter`.
            let deck_h = mix(light.deck_sun, light.deck_top, smoothstep(0.15, 0.75, saturate(h)));
            let deck_eff = select(light.deck_sun, min(deck_h * form_sunlight(w), light.deck_top), v2s);
            let sun = light_color * deck_eff * sun_t * ms * pw * sun_ins * select(1.0, clouds.sun_scale, v2s);
            var fill = mix(bounce, sky_up, saturate(h)) * clouds.ambient;
            if v2s {
                // Hemisphere irradiance / π lerped by height x ambient in-scatter; ground bounce stays additive from below.
                fill = mix(irr_bottom, irr_top, saturate(h)) * clouds.ambient_scale * mix(1.0, ins, 0.5) + bounce * (1.0 - saturate(h)) * clouds.ambient;
            }
            fill = fill * (1.0 - 0.55 * wet_base);
            // Lightning inside the cloud (WE4e): each strike lights the cloud around it.
            var glow = vec3<f32>(0.0);
            for (var gi = 0u; gi < 4u; gi += 1u) {
                let g = clouds.glows[gi];
                if g.w > 0.0 {
                    let gd = p - g.xyz;
                    glow += (g.w / (1.0 + dot(gd, gd) / (clouds.glow_reach[gi] * clouds.glow_reach[gi]))) * vec3<f32>(0.78, 0.86, 1.0);
                }
            }
            // × sigma: the step integral divides by sigma (bounded, scale-free).
            let scattered = (sun + fill + glow) * sigma;
            let step_t = exp(-sigma * ds);
            luminance += transmittance * (scattered - scattered * step_t) / sigma;
            let absorbed = transmittance * (1.0 - step_t);
            dist_sum += t * absorbed;
            weight_sum += absorbed;
            transmittance *= step_t;
        }
        t += ds;
    }
    return LowClouds(luminance, transmittance, dist_sum, weight_sum);
}

@fragment
fn trace(in: FullscreenVertexOutput) -> TraceOutput {
    let block = vec2<u32>(in.position.xy);
    var half_px = vec2<f32>(block) + 0.5;
    if clouds.checkerboard != 0u {
        half_px = vec2<f32>(block * 2u + sub_pixel(clouds.frame)) + 0.5;
    }
    let uv = half_px / clouds.half_size;
    let jitter = march_jitter(block, half_px);
    // The march stops at the FURTHEST scene depth of the 6x6 full-resolution
    // pixels this texel can reach (its 2x2 footprint, the composite's bilinear
    // reach and the jitter), the low-res depth rule of UE's and Nubis' cloud
    // passes: a texel that touches any sky traces the whole sky layer (open),
    // so sky pixels beside a silhouette never upsample a cloud-free texel.
    // Reverse-Z: the smallest depth is the furthest, 0 is the sky.
    //
    // S1 (`clouds.stable_edges`, `ol_atmos::temporal::depth_window`): under the
    // checkerboard the window sits on the whole block (its 4x4 full-resolution
    // pixels plus the composite's one-pixel bilinear reach), not on this frame's
    // traced sub-pixel, so a block's open/cut class no longer flips with the
    // checkerboard phase (each flip threw its history away). 0: the old window,
    // centred on the traced pixel.
    let checker = clouds.checkerboard != 0u;
    let stable = clouds.stable_edges != 0u && checker;
    let window_uv = select(uv, (vec2<f32>(block * 2u) + 1.0) / clouds.half_size, stable);
    let full_px = clamp(vec2<i32>(window_uv * clouds.full_size), vec2(0), vec2<i32>(clouds.full_size) - 1);
    let full_max = vec2<i32>(clouds.full_size) - 1;
    // The window's NEAREST depth too (the largest), for the bank's near value
    // (FOG-BANK: the min/max depth pair of UE's and Nubis' depth-aware upsample).
    var depth = 1.0;
    var depth_near = 0.0;
    for (var dy = -3; dy <= 2; dy += 1) {
        for (var dx = -3; dx <= 2; dx += 1) {
            let z = textureLoad(depth_texture, clamp(full_px + vec2(dx, dy), vec2(0), full_max), 0);
            depth = min(depth, z);
            depth_near = max(depth_near, z);
        }
    }
    var scene_t = 1e30;
    if depth > 0.0 {
        scene_t = ndc_to_camera_dist(vec3(uv_to_ndc(uv), depth));
    }
    var near_t = 1e30;
    if depth_near > 0.0 {
        near_t = ndc_to_camera_dist(vec3(uv_to_ndc(uv), depth_near));
    }

    let rd = uv_to_ray_direction(uv);
    let ro = view.world_position;
    let ro_c = ro - clouds.planet_center;
    // The envelope shell: lowest base to highest top over the map's climates,
    // so a taller neighbour's deck is marched too (WE4b).
    let seg = shell_segment(ro_c, rd, clouds.inner_radius, clouds.shell_base, clouds.shell_thickness);
    let start = seg.x;
    let end = min(seg.y, min(scene_t, clouds.far));

    // The ground-fog banks (F2): marched for the fog even where no cloud is.
    // With `bank_edges`, also to the window's nearest depth (one march, split).
    var banks = vec2(1.0);
    let fog = clouds.fog;
    let bank_far_t = min(scene_t, fog.far);
    let bank_near_t = min(near_t, bank_far_t);
    if fog.enabled != 0u && fog.bank_density > 0.0 {
        let r0 = length(ro_c);
        banks = bank_modulation(ro, rd, r0 - clouds.inner_radius, dot(ro_c / r0, rd), bank_near_t, bank_far_t, jitter);
    }
    var bank = banks.y;
    var bank_near = 0.0;
    if fog.bank_edges != 0u {
        bank = bank_encode(bank_far_t, banks.y);
        // The nearest surface's own distance, past the fog's far too: the near clouds are matched by it.
        // The bank's readers stop at `fog.far` themselves.
        bank_near = bank_encode(min(near_t, clouds.far), banks.x);
    }

    var out: TraceOutput;
    out.color = vec4(0.0, 0.0, 0.0, 1.0);
    // Open (no geometry before the shell exit or the far limit) or cut at scene_t.
    // With S1, classed along the block's centre ray, so the class is the block's
    // whatever sub-pixel this frame traces (at the horizon the shell exit moves
    // fast with the ray's elevation).
    var class_t = scene_t;
    var class_exit = seg.y;
    if stable {
        if depth > 0.0 {
            class_t = ndc_to_camera_dist(vec3(uv_to_ndc(window_uv), depth));
        }
        class_exit = shell_segment(ro_c, uv_to_ray_direction(window_uv), clouds.inner_radius, clouds.shell_base, clouds.shell_thickness).y;
    }
    let cut = select(class_t, clouds.far, class_t >= min(max(class_exit, 0.0), clouds.far));
    out.dist = vec4(min(scene_t, clouds.far), bank, cut_encode(cut, 1.0), bank_near);
    out.near = out.color;
    let clouds_on = clouds.clouds_on != 0u;
    let has_low = end > start && clouds_on;
    // 2: the far weather has its own volume (`far_weather_march.wesl`), never in the cloud colour (BG-291).
    let far_on = clouds.far_weather == 1u && clouds_on;
    if !has_low && (clouds.cirrus_max <= 0.0 || !clouds_on) && !far_on {
        return out;
    }

    let key = key_light(ro_c, clouds.inner_radius);
    let l = key.dir;
    // `clouds.deck_sun` and `clouds.sun_scatter` belong to the sun; do not dim moonlight with them at night.
    let is_sun = dot(l, clouds.light_dir) > 0.99;
    let deck_sun = select(1.0, clouds.deck_sun, is_sun);
    let sun_scatter = select(1.0, clouds.sun_scatter, is_sun);
    let deck_top = max(sun_scatter, deck_sun);
    let light_color = key.color * deck_sun;
    let cos_t = dot(rd, l);

    // Fill terms, once per pixel: sky radiance from above, and the ground's
    // Lambertian bounce of the light from below.
    let r_cam = length(ro_c);
    let up = ro_c / r_cam;
    let sky_up = sample_sky_view_lut(r_cam, direction_world_to_atmosphere(up));
    // Sky-scattered sun (not the unattenuated full beam): `ground_bounce` dims by `clouds.shadow_mean`.
    let bounce = ground_bounce(up, l, key.color * sun_scatter);
    // The v2 ambient's two irradiance texels (CL-4), the bottom one already x `ambient_bottom`.
    let irr_bottom = textureLoad(cloud_irradiance, vec2(0, 0), 0).rgb * clouds.ambient_bottom;
    let irr_top = textureLoad(cloud_irradiance, vec2(1, 0), 0).rgb;

    let light = MarchLight(l, key.color, deck_sun, deck_top, cos_t, sky_up, bounce, irr_bottom, irr_top);
    var low = LowClouds(vec3(0.0), 1.0, 0.0, 0.0);
    if has_low {
        low = march_low(ro, rd, start, end, jitter, light);
    }
    let luminance = low.luminance;
    let weight_sum = low.weight_sum;
    let dist_sum = low.dist_sum;
    // The march stops at T < 0.01. Snap that remainder to zero (Nubis): the
    // HDR sun disk is ~10^5 times the sky, so 1 % of it behind "opaque"
    // cloud would still burn through and bloom.
    var transmittance = saturate((low.transmittance - 0.01) / 0.99);
    let opacity = 1.0 - transmittance;
    var dist = select(min(scene_t, clouds.far), end, has_low);
    if weight_sum > 1e-4 {
        dist = dist_sum / weight_sum;
    }

    let mu_v = dot(up, rd);
    let low_air = aerial(uv, r_cam, mu_v, rd, dist);
    var color = luminance * low_air.transmittance + low_air.inscatter * opacity;

    // High layer (cirrus), behind the low one: seen through what it lets
    // pass. A thin ice sheet: single scattering with a strong forward lobe
    // plus sky fill, alpha from the slant optical depth. Fades past the
    // reach (no mips: far texels would shimmer) and never under the horizon.
    let ci = cirrus_hit(ro, rd);
    let below_horizon = ray_sphere(ro_c, rd, clouds.inner_radius).x > 0.0;
    if ci.y > 0.0 && ci.x < scene_t && !below_horizon && transmittance > 0.0 {
        let pc = ro + rd * ci.x - clouds.planet_center;
        let r = length(pc);
        let n_up = pc / r;
        let slant = ci.y * clouds.cirrus_depth / max(abs(dot(n_up, rd)), 0.15);
        let fade = 1.0 - ramp(clouds.far * 0.6, clouds.far * 1.6, ci.x);
        let alpha = (1.0 - exp(-slant)) * fade;
        let sun_t = sample_transmittance_lut(r, dot(n_up, l)) * planet_lit(r, dot(n_up, l));
        let ice_phase = mix(henyey_greenstein(0.2, cos_t), henyey_greenstein(0.8, cos_t), 0.5);
        let cirrus_fill = select(sky_up * clouds.ambient, irr_top * clouds.ambient_scale, clouds.noise_v2 == 1u);
        let lum = light_color * sun_t * ice_phase + cirrus_fill;
        let air = aerial(uv, r_cam, mu_v, rd, ci.x);
        color += transmittance * alpha * (lum * air.transmittance + air.inscatter);
        if opacity < 0.05 {
            // Where cirrus is all there is, reproject by its distance.
            dist = ci.x;
        }
        transmittance *= 1.0 - alpha;
    }
    // Distant shafts and far fog (WE4d): below the deck, so in front of it seen
    // from under it, behind it seen from above or inside (WE12-FIX): ordered by
    // their transmittance-weighted distances. `--off cloudfog`: always in front.
    // With no cloud both orders are the same (color 0, transmittance 1).
    if far_on {
        // CW-1: the storm shape (analytic, unjittered); `--off stormshape`: the WE4d march.
        let fill = mix(bounce, sky_up, 0.6);
        var fw: FarWeather;
        if clouds.storm_shape != 0u {
            fw = far_weather_shaped(ro, rd, scene_t, light_color, l, cos_t, fill);
        } else {
            fw = far_weather(ro, rd, scene_t, fract(jitter + 0.5), light_color, l, cos_t, fill);
        }
        if fw.weight > 1e-4 {
            let fw_dist = fw.dist_sum / fw.weight;
            let air = aerial(uv, r_cam, mu_v, rd, fw_dist);
            let fw_rgb = fw.color * air.transmittance + air.inscatter * (1.0 - fw.transmittance);
            if clouds.cloud_fog != 0u && fw_dist > dist {
                color += transmittance * fw_rgb;
                if (1.0 - fw.transmittance) * transmittance > 1.0 - transmittance {
                    dist = fw_dist;
                }
            } else {
                color = fw_rgb + fw.transmittance * color;
                if 1.0 - fw.transmittance > (1.0 - transmittance) * fw.transmittance {
                    dist = fw_dist;
                }
            }
            transmittance *= fw.transmittance;
        }
    }
    // Cap exposed cloud radiance inside Rgba16Float finite range so silver linings never write +Inf
    // and corrupt temporal variance clipping with NaN tiles.
    out.color = vec4(min(color * view.exposure, vec3(60000.0)), transmittance);
    // The clouds up to the window's nearest surface (BG-291, `ol_atmos::cloud_edges`): a window over a
    // ridge and the sky has two answers, and the ridge's pixels need the one that stops at the ridge.
    // Marched on its own, with the steps of the ridge's other texels.
    out.near = out.color;
    var near_dist = dist;
    if clouds.near_edges != 0u && near_t < scene_t && !bank_same_depth(near_t, scene_t) {
        out.near = vec4(0.0, 0.0, 0.0, 1.0);
        near_dist = near_t;
        let near_end = min(end, near_t);
        if clouds_on && near_end > start {
            let near_low = march_low(ro, rd, start, near_end, jitter, light);
            let near_tr = saturate((near_low.transmittance - 0.01) / 0.99);
            if near_low.weight_sum > 1e-4 {
                near_dist = near_low.dist_sum / near_low.weight_sum;
            }
            let near_air = aerial(uv, r_cam, mu_v, rd, near_dist);
            let near_rgb = near_low.luminance * near_air.transmittance + near_air.inscatter * (1.0 - near_tr);
            out.near = vec4(min(near_rgb * view.exposure, vec3(60000.0)), near_tr);
        }
    }
    out.dist = vec4(dist, bank, cut_encode(cut, near_dist / max(near_t, 1.0)), bank_near);
    return out;
}
