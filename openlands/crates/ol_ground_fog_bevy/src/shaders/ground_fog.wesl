// Interactive fluid-deformed ground fog shader (ground-fog.md).
//
// Single world-locked deformed top-surface mesh (`64 × 64` quads, zero stacked-card seams, 1× overdraw)
// with per-pixel IGN-jittered raymarching from the deformed surface down to `min(scene_depth, ground_y)`
// (`ground_fog.layers` = 1..12 steps, default 6), three scrolling periodic noise frequencies,
// bottom-thick / top-thin density shaping, crisp white-on-top / dark-at-bottom vertical self-shadowing,
// a single `apply_pbr_lighting` call per pixel (sun/moon + cascades, clustered point lights / lanterns,
// ambient floor, env map, GI probes), and `ol_render_order_bevy::translucent_fog` (render-order.md rule 1).

import ol_render_order_bevy::translucent_fog::{view_fog, view_fog_apply, FOG_BLEND};
import bevy_pbr::render::{
    mesh_view_bindings::view,
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
    pbr_types::{PbrInput, pbr_input_new, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND},
    pbr_functions::{apply_pbr_lighting, calculate_view},
    view_transformations::{position_world_to_clip, depth_ndc_to_view_z},
};

struct GroundFogParams {
    // xy = render-space window min corner XZ (m), z = range_m, w = inv_range_m
    window: vec4<f32>,
    // xy = sim toroidal wrap UV (0..1), zw = height toroidal wrap UV (0..1)
    torus_uv: vec4<f32>,
    // x = raymarch steps (1..12), y = height_m, z = density, w = soft_depth_m
    shape: vec4<f32>,
    // x = elapsed time (s), y = wind_x, z = wind_z, w = light_scatter
    look: vec4<f32>,
    // rgb = base mist albedo (linear), a = reserved
    tint: vec4<f32>,
    // xy = world-space window corner XZ (mod 256 m, for periodic world-anchored noise),
    // z = relief (0..1 surface billows), w = patchiness (0..1 spatial gaps & clusters)
    world_phase: vec4<f32>,
    // x = relief_scale (0.25..3.0), y = patch_scale (0.25..3.0), zw = reserved
    scale: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> fog: GroundFogParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var field_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var field_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var height_tex: texture_2d<f32>;
// `TranslucentFog` + `TranslucentMedium` (render-order.md rule 1).
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var<uniform> atmo_params: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var atmo_volume: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(6) var atmo_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(7) var atmo_medium: texture_2d<f32>;

struct Vertex {
    // x = grid u (0..1), y = grid v (0..1), z = unused (0)
    @location(0) grid_layer: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) grid_uv: vec2<f32>,
    @location(2) torus_sim_uv: vec2<f32>,
    @location(3) world_xz_phase: vec2<f32>,
    @location(4) ground_y: f32,
    @location(5) top_thickness: f32,
}

// Interleaved Gradient Noise (Jimenez 2014) for band-free raymarch start jitter.
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

// Exact periodic 2D value noise modulo `period` (64.0) so `world_phase` wrapping mod 256 m
// (`256 * 0.25 = 64`) is 100% seamless across origin and 256 m boundaries everywhere in the world.
fn value_noise_p(p: vec2<f32>, period: f32) -> f32 {
    let i0 = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let inv_p = 1.0 / period;
    let c00 = i0 - floor(i0 * inv_p) * period;
    let i1 = i0 + vec2<f32>(1.0, 1.0);
    let c11 = i1 - floor(i1 * inv_p) * period;
    let a = hash21(vec2<f32>(c00.x, c00.y));
    let b = hash21(vec2<f32>(c11.x, c00.y));
    let c = hash21(vec2<f32>(c00.x, c11.y));
    let d = hash21(vec2<f32>(c11.x, c11.y));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Three scrolling periodic noise frequencies (broad billowing mass, medium drifting eddies, fine
// lacy curls) moving at distinct velocities so mist rises, merges, and splits organically.
// Quantizing lattice count `k = round(64 / scale)` ensures exact 256 m periodicity at any scale.
fn mist_noise3(world_xz: vec2<f32>, t: f32, wind: vec2<f32>, flow: vec2<f32>, h_offset: f32, relief_scale: f32) -> f32 {
    let k = max(round(64.0 / max(relief_scale, 0.2)), 8.0);
    let freq = k / 256.0;
    let p_base = world_xz * freq;
    let speed_s = 1.0 / max(relief_scale, 0.35);
    let d0 = (wind * (t * 0.040) + vec2<f32>(t * 0.022, -t * 0.015) + flow * 0.028) * speed_s;
    let d1 = (wind * (t * 0.072) + vec2<f32>(-t * 0.031, t * 0.044) + flow * 0.048) * speed_s;
    let d2 = (wind * (t * 0.115) + vec2<f32>(t * 0.056, t * 0.039) + flow * 0.072) * speed_s;

    let p0 = p_base - d0 + vec2<f32>(h_offset * 0.45, -h_offset * 0.35);
    let p1 = mat2x2<f32>(2.0, 1.0, -1.0, 2.0) * p_base - d1 + vec2<f32>(17.0 + h_offset * 0.9, 9.0 - h_offset * 0.7);
    let p2 = mat2x2<f32>(1.0, -2.0, 2.0, 1.0) * (p_base * 2.0) - d2 + vec2<f32>(31.0 - h_offset * 1.1, 23.0 + h_offset * 0.8);

    let n0 = value_noise_p(p0, k);
    let n1 = value_noise_p(p1, k);
    let n2 = value_noise_p(p2, k);
    return n0 * 0.48 + n1 * 0.34 + n2 * 0.18;
}

// Broad rolling cloud-bank noise (exact 256 m world periodicity via integer lattice count `kp`)
// that slowly drifts, merges, and splits into magical marshmallow patches and billowing mounds.
fn mist_patch_raw(world_xz: vec2<f32>, t: f32, wind: vec2<f32>, flow: vec2<f32>, scale: f32) -> f32 {
    let kp = max(round(32.0 / max(scale, 0.2)), 4.0);
    let freq = kp / 256.0;
    let p_big = world_xz * freq;
    let speed_s = 1.0 / max(scale, 0.35);
    let d_a = (wind * (t * 0.022) + vec2<f32>(t * 0.014, -t * 0.011) + flow * 0.020) * speed_s;
    let d_b = (wind * (t * 0.036) + vec2<f32>(-t * 0.019, t * 0.017) + flow * 0.032) * speed_s;
    let pa = p_big - d_a + vec2<f32>(5.3, 11.7);
    let pb = mat2x2<f32>(1.0, 1.0, -1.0, 1.0) * p_big - d_b + vec2<f32>(19.1, 7.4);
    return value_noise_p(pa, kp) * 0.62 + value_noise_p(pb, kp) * 0.38;
}

fn eval_patch_mask(world_xz: vec2<f32>, t: f32, wind: vec2<f32>, flow: vec2<f32>, patchiness: f32, patch_scale: f32) -> f32 {
    if patchiness <= 0.001 {
        return 1.0;
    }
    let p_raw = mist_patch_raw(world_xz, t, wind, flow, patch_scale);
    let cut_lo = mix(0.05, 0.46, patchiness);
    let cut_hi = mix(0.55, 0.74, patchiness);
    let curve = smoothstep(cut_lo, cut_hi, p_raw);
    let floor_val = (1.0 - patchiness) * (1.0 - patchiness);
    return mix(floor_val, 1.0 + 0.28 * patchiness, curve);
}

fn eval_relief_bump(world_xz: vec2<f32>, t: f32, wind: vec2<f32>, flow: vec2<f32>, relief_scale: f32) -> f32 {
    let billow_c = smoothstep(0.24, 0.78, mist_noise3(world_xz, t, wind, flow, 0.0, relief_scale));
    let mound_c = smoothstep(0.22, 0.78, mist_patch_raw(world_xz, t, wind, flow, relief_scale));
    return mix(billow_c, mound_c, 0.44);
}

// Normalized distance from the inner fluid window centre:
// 0 = centre, 1 = edge of the interactive fluid box (`range_m / 2`), 5 = outer skirt rim (`2.5 * range_m`).
fn sim_box_dist(grid_uv: vec2<f32>) -> f32 {
    return max(abs(grid_uv.x - 0.5), abs(grid_uv.y - 0.5)) * 2.0;
}

// Smoothly blends the live 128² fluid field into endless ambient noise fog near the box edge
// so there is never a seam or toroidal wake repetition outside the interactive zone.
fn sample_blended_field(grid_uv: vec2<f32>, wind: vec2<f32>) -> vec4<f32> {
    let d = sim_box_dist(grid_uv);
    let ambient = vec4<f32>(1.0, wind.x * 0.28, wind.y * 0.28, 0.0);
    if d >= 1.0 {
        return ambient;
    }
    let blend = 1.0 - smoothstep(0.76, 1.0, d);
    let torus_uv = fog.torus_uv.xy + grid_uv;
    let sim = textureSampleLevel(field_tex, field_sampler, torus_uv, 0.0);
    return mix(ambient, sim, blend);
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    out.grid_uv = v.grid_layer.xy;
    out.torus_sim_uv = fog.torus_uv.xy + v.grid_layer.xy;
    out.world_xz_phase = fog.world_phase.xy + v.grid_layer.xy * fog.window.z;

    let xz = fog.window.xy + v.grid_layer.xy * fog.window.z;
    // Heightmap covers 2× the sim span (`[-0.5, 1.5]` in sim grid_uv -> `[0, 1]` in heightmap),
    // so distant stairs, ramps, and terraces up to `range_m` away (32 m) have exact elevation.
    // Vertices sit on heightmap cell corners, so sample the 4 surrounding texel centres: smooth
    // slopes/ramps/stairs use the bilinear average, while sharp walkable cliff lips (like a raised
    // platform edge) snap to `h_max` so fog covers the platform right to the lip without dipping
    // underneath the stone edge.
    let h_local_uv = clamp(v.grid_layer.xy * 0.5 + vec2<f32>(0.25, 0.25), vec2<f32>(0.004, 0.004), vec2<f32>(0.996, 0.996));
    let height_uv = fog.torus_uv.zw + h_local_uv;
    let half_h = 0.5 / 128.0;
    let h00 = textureSampleLevel(height_tex, field_sampler, height_uv + vec2<f32>(-half_h, -half_h), 0.0).r;
    let h10 = textureSampleLevel(height_tex, field_sampler, height_uv + vec2<f32>( half_h, -half_h), 0.0).r;
    let h01 = textureSampleLevel(height_tex, field_sampler, height_uv + vec2<f32>(-half_h,  half_h), 0.0).r;
    let h11 = textureSampleLevel(height_tex, field_sampler, height_uv + vec2<f32>( half_h,  half_h), 0.0).r;
    let h_avg = 0.25 * (h00 + h10 + h01 + h11);
    let h_max = max(max(h00, h10), max(h01, h11));
    let h_min = min(min(h00, h10), min(h01, h11));
    let ground_y = mix(h_avg, h_max, smoothstep(0.35, 0.70, h_max - h_min));

    let field = sample_blended_field(v.grid_layer.xy, fog.look.yz);

    let dens = clamp(field.r, 0.0, 1.5);
    let swirl = clamp(field.a, 0.0, 1.0);
    let relief = clamp(fog.world_phase.z, 0.0, 1.0);
    let patchiness = clamp(fog.world_phase.w, 0.0, 1.0);
    let relief_scale = max(fog.scale.x, 0.25);
    let patch_scale = max(fog.scale.y, 0.25);

    let bump = eval_relief_bump(out.world_xz_phase, fog.look.x, fog.look.yz, field.gb, relief_scale);
    let patch_mask = eval_patch_mask(out.world_xz_phase, fog.look.x, fog.look.yz, field.gb, patchiness, patch_scale);

    // Sculptural 3D top surface: `relief` grows rolling marshmallow pillows & valleys (`0` = flat
    // continuous sheet, `1` = dramatic OoT domes); `patchiness` tapers open clearings toward ground;
    // walking ripples/dips gently instead of flattening tall mist to 0 elevation.
    let elev = mix(0.45, 1.0, clamp(dens, 0.0, 1.0)) + max(dens - 1.0, 0.0) * 0.40;
    let relief_lo = mix(0.88, 0.18, relief);
    let relief_hi = mix(1.06, 1.62, relief);
    let relief_shape = mix(relief_lo, relief_hi, pow(bump, mix(1.0, 1.25, relief)));
    let patch_height = mix(0.22, 1.0, clamp(patch_mask, 0.0, 1.0));
    let raw_thick = fog.shape.y * elev * (relief_shape * patch_height + 0.24 * swirl);
    let thickness = max(raw_thick, 0.03);
    let y = ground_y + thickness;

    let world_pos = vec3<f32>(xz.x, y, xz.y);
    out.world_pos = world_pos;
    out.ground_y = ground_y;
    out.top_thickness = thickness;
    out.position = position_world_to_clip(world_pos);
    return out;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Distant outer skirt fades out gently far away (between ~54 m and 80 m at 32 m sim range),
    // merging cleanly into the scene's atmospheric/valley fog instead of disappearing nearby.
    let box_d = sim_box_dist(in.grid_uv);
    let far_fade = 1.0 - smoothstep(3.4, 5.0, box_d);
    if far_fade < 0.002 {
        discard;
    }

    let ray_vec = in.world_pos - view.world_position;
    let t_entry = length(ray_vec);
    let ray_dir = ray_vec / max(t_entry, 1e-4);
    let nominal_h = max(fog.shape.y, 0.15);
    let max_ray = max(in.top_thickness, 0.15) * 4.5;

    // Exact ray distance to opaque scene geometry behind the fog surface + soft contact fade.
    var t_scene = max_ray;
    var soft_contact = 1.0;
    @if(DEPTH_PREPASS) {
        let raw_depth = bevy_pbr::prepass::utils::prepass_depth(in.position, 0u);
        if raw_depth > 1e-6 {
            let scene_z = depth_ndc_to_view_z(raw_depth);
            let own_z = depth_ndc_to_view_z(in.position.z);
            let depth_diff = max(own_z - scene_z, 0.0);
            let cos_angle = clamp(abs(own_z) / max(t_entry, 1e-4), 0.18, 1.0);
            t_scene = depth_diff / cos_angle;
            soft_contact = smoothstep(0.0, max(fog.shape.w, 0.04), depth_diff);
        }
    }

    // Ray segment inside the fog volume:
    // - `is_front`: viewing the top surface from outside (including looking across the room at
    //   sloped mist on raised stairs/terraces) -> enter at `in.world_pos` and march forward.
    // - `!is_front`: viewing the underside (either camera inside fog, or across the room looking
    //   slightly upward at a raised terrace's mist ceiling) -> march backward from exit `in.world_pos`.
    var march_start = in.world_pos;
    var ray_len = 0.0;
    if is_front {
        if ray_dir.y < -0.015 {
            let t_floor = clamp((in.world_pos.y - in.ground_y) / (-ray_dir.y), 0.0, max_ray);
            ray_len = min(t_floor, t_scene);
        } else {
            ray_len = min(t_scene, max_ray);
        }
    } else {
        // Backfaces are only valid when looking upward (camera crouched inside the fog, or looking
        // upward from below at a raised terrace's mist ceiling). When looking downward over a cliff
        // or steep mound, backfaces are folded-away slopes already covered by front faces — discard
        // them so they never double-blend sawtooth triangles over ledges.
        if ray_dir.y <= 0.015 {
            discard;
        }
        let t_floor_back = clamp((in.world_pos.y - in.ground_y) / ray_dir.y, 0.0, max_ray);
        ray_len = min(t_entry, min(t_floor_back, max_ray));
        march_start = in.world_pos - ray_dir * ray_len;
        if t_entry <= max_ray {
            soft_contact = 1.0;
        }
    }

    if ray_len < 0.003 || soft_contact < 0.002 {
        discard;
    }

    // Per-pixel IGN-jittered raymarch from mesh surface down to `min(scene_depth, ground_y)`.
    // Zero stacked horizontal cards; 100% smooth volumetric depth even at low grazing camera angles.
    // Outside the interactive box, cap raymarch steps to 3 so the far ambient skirt stays super cheap.
    let base_steps = clamp(u32(fog.shape.x + 0.5), 1u, 12u);
    let steps = select(base_steps, min(base_steps, 3u), box_d > 1.15);
    let steps_f = f32(steps);
    let step_len = ray_len / steps_f;
    let jitter = select(0.5, ign(in.position.xy), steps > 1u);

    let t = fog.look.x;
    let wind = fog.look.yz;
    let relief = clamp(fog.world_phase.z, 0.0, 1.0);
    let patchiness = clamp(fog.world_phase.w, 0.0, 1.0);
    let relief_scale = max(fog.scale.x, 0.25);
    let patch_scale = max(fog.scale.y, 0.25);
    let sigma = fog.shape.z * 2.55 / nominal_h;

    var transmittance = 1.0;
    var accum_top = 0.0;
    var accum_swirl = 0.0;
    var accum_wisp = 0.0;
    var accum_t = 0.0;

    for (var s = 0u; s < steps; s = s + 1u) {
        let frac = (f32(s) + jitter) / steps_f;
        let dist = ray_len * frac;
        let p_s = march_start + ray_dir * dist;
        let delta_xz = p_s.xz - in.world_pos.xz;
        let xz_phase_s = in.world_xz_phase + delta_xz;

        let grid_uv_s = in.grid_uv + delta_xz * fog.window.w;
        let field_s = sample_blended_field(grid_uv_s, wind);
        let dens_s = clamp(field_s.r, 0.0, 1.5);
        let vel_s = field_s.gb;
        let swirl_s = clamp(field_s.a, 0.0, 1.0);

        // Height normalized against both nominal fog height and local column height:
        // thick near floor (`h -> 0`), wispy & bright white on top crests (`h -> 1`).
        let h_global = clamp((p_s.y - in.ground_y) / nominal_h, 0.0, 1.45);
        let h_local = clamp((p_s.y - in.ground_y) / max(in.top_thickness, 0.05), 0.0, 1.0);

        let wisp_raw = mist_noise3(xz_phase_s, t, wind, vel_s, h_local, relief_scale);
        let wisp_s = mix(wisp_raw, smoothstep(0.24, 0.78, wisp_raw), 0.45 + 0.45 * relief);
        let patch_s = eval_patch_mask(xz_phase_s, t, wind, vel_s, patchiness, patch_scale);

        // Bottom-thick / top-thin density profile shaped by heterogeneity (`patch_s`) and relief wisps.
        let base_presence = smoothstep(0.05, 0.24, dens_s);
        let bottom_thick = mix(1.30, 0.62, h_local);
        let wisp_mod = mix(0.55 + 0.70 * wisp_s, 0.28 + 1.15 * wisp_s, relief);
        let top_erode = mix(1.0, smoothstep(0.18, 0.78, wisp_s + swirl_s * 0.40), smoothstep(0.45, 1.0, h_local));
        let rho_s = dens_s * patch_s * base_presence * bottom_thick * (wisp_mod + 0.40 * swirl_s) * top_erode;

        let step_alpha = 1.0 - exp(-sigma * rho_s * step_len);
        let weight = transmittance * step_alpha;

        // Vertical top-white / bottom-dark self-shadowing (Beer-Lambert overhead extinction).
        let overhead = max(in.world_pos.y - p_s.y, 0.0) / nominal_h;
        let sky_trans = exp(-overhead * 1.65);
        let h_shade = mix(h_local, min(h_global, 1.0), 0.55);
        let slice_top = smoothstep(0.0, 0.90, h_shade) * (0.38 + 0.62 * sky_trans);

        accum_top += weight * slice_top;
        accum_swirl += weight * swirl_s;
        accum_wisp += weight * wisp_s;
        accum_t += weight * dist;
        transmittance *= (1.0 - step_alpha);

        if transmittance < 0.02 {
            break;
        }
    }

    let opacity = 1.0 - transmittance;
    let alpha = clamp(opacity * far_fade * soft_contact, 0.0, 0.96);
    if alpha < 0.003 {
        discard;
    }

    let inv_op = 1.0 / max(opacity, 1e-4);
    let march_top = clamp(accum_top * inv_op, 0.0, 1.0);
    let mean_swirl = accum_swirl * inv_op;
    let mean_wisp = accum_wisp * inv_op;
    let mean_t = accum_t * inv_op;

    // Combine ray-integrated vertical height with local crest elevation so valleys stay dark
    // shadowed blue-grey and tall marshmallow domes read crisp white.
    let crest_h = smoothstep(0.14, mix(1.02, 1.32, relief), in.top_thickness / nominal_h);
    let top_factor = mix(march_top, crest_h, select(mix(0.22, 0.42, relief), 0.55, steps == 1u));

    // Sculptural 3D billow normal computed ONCE per pixel from both the fluid density gradient
    // and the 3D surface relief mounds so marshmallow bumps catch lights in true 3D.
    var grad_xz = vec2<f32>(0.0, 0.0);
    if box_d < 1.05 {
        let texel = 1.0 / 128.0;
        let d_r = sample_blended_field(in.grid_uv + vec2<f32>(texel, 0.0), wind).r;
        let d_l = sample_blended_field(in.grid_uv - vec2<f32>(texel, 0.0), wind).r;
        let d_u = sample_blended_field(in.grid_uv + vec2<f32>(0.0, texel), wind).r;
        let d_d = sample_blended_field(in.grid_uv - vec2<f32>(0.0, texel), wind).r;
        grad_xz += vec2<f32>(d_l - d_r, d_d - d_u) * 2.2;
    }
    if relief > 0.01 && box_d < 2.2 {
        let eps = clamp(0.50 * relief_scale, 0.18, 1.2);
        let b_c = eval_relief_bump(in.world_xz_phase, t, wind, vec2<f32>(0.0), relief_scale);
        let b_x = eval_relief_bump(in.world_xz_phase + vec2<f32>(eps, 0.0), t, wind, vec2<f32>(0.0), relief_scale);
        let b_z = eval_relief_bump(in.world_xz_phase + vec2<f32>(0.0, eps), t, wind, vec2<f32>(0.0), relief_scale);
        grad_xz += vec2<f32>(b_c - b_x, b_c - b_z) * (relief * 2.6);
    }
    let fluid_normal = normalize(vec3<f32>(grad_xz.x, 0.80, grad_xz.y));
    let to_cam = -ray_dir;
    let n = normalize(mix(fluid_normal, normalize(vec3<f32>(to_cam.x, 0.60, to_cam.z)), 0.24));

    // Signature OoT-style vertical contrast: crisp bright white/silver on top crests, deep moody
    // shadowed blue-grey at the bottom and inside carved wakes (~5× top-to-bottom luminance ratio).
    let bottom_tint = fog.tint.rgb * vec3<f32>(0.22, 0.27, 0.38);
    let top_tint = mix(fog.tint.rgb, vec3<f32>(1.0, 1.0, 1.0), 0.65) * 1.38;
    let vertical_curve = pow(clamp(top_factor, 0.0, 1.0), 1.25);
    let crest_lift = 1.0 + 0.42 * mean_swirl + 0.22 * smoothstep(0.42, 0.88, mean_wisp);
    let mist_albedo = mix(bottom_tint, top_tint, vertical_curve) * fog.look.w * crest_lift;

    let lit_pos = march_start + ray_dir * mean_t;
    let at = vec4<f32>(lit_pos, 1.0);
    var pbr: PbrInput = pbr_input_new();
    pbr.material.base_color = vec4<f32>(mist_albedo, 1.0);
    pbr.material.perceptual_roughness = 0.96;
    pbr.material.metallic = 0.0;
    pbr.material.reflectance = vec3<f32>(0.08);
    pbr.material.flags = STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND;
    pbr.frag_coord = in.position;
    pbr.world_position = at;
    pbr.world_normal = n;
    pbr.N = n;
    pbr.is_orthographic = view.clip_from_view[3].w == 1.0;
    pbr.V = calculate_view(at, pbr.is_orthographic);
    pbr.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;

    let rgb = apply_pbr_lighting(pbr).rgb;

    // Fogged by the scene's translucent atmospheric volume (render-order.md rule 1).
    let uv = (in.position.xy - view.main_pass_viewport.xy) / view.main_pass_viewport.zw;
    let atmo = view_fog(atmo_volume, atmo_sampler, atmo_params, atmo_medium, view.world_from_clip, uv, view.world_position, lit_pos, view.exposure);
    return view_fog_apply(vec4<f32>(rgb, alpha), atmo, FOG_BLEND);
}
