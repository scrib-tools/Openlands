// Froxel volumetric fog (weather.md "Fog", F3): the uniform, the slice
// distribution and the volume lookup, shared by the inject and integrate
// compute passes and the composite. CPU twin: `ol_atmos::froxel` (change
// both together). Froxels are screen tiles × exponential slices of distance
// along the view ray (not view z), so a pixel's slice is a function of its
// own distance.

import super::fog::{Fog, fog_depths};
import super::valley_fog::valley_read;

// A point light lit into the fog (the nearest ones, chosen on the CPU).
struct FogLight {
    // Render-space position, range (m).
    position_range: vec4<f32>,
    // Linear colour × luminous intensity (cd: lm / 4π), as Bevy lights it.
    color: vec4<f32>,
};

// Keep in step with `ol_atmos::MAX_FOG_LIGHTS`.
const MAX_FOG_LIGHTS: u32 = 32u;

// `Froxels::flags` bits (render.rs `FroxelUniform`).
// Per-froxel sample rotation, history read at the froxel centre (`FroxelJitter::PerFroxel`).
const FLAG_PER_FROXEL: u32 = 1u;
// Clip the history to this frame's 3×3 neighbourhood (FOG-CLAMP, `FroxelSettings::clamp`).
const FLAG_CLAMP: u32 = 2u;
// Clamp froxel injection against conservative 3×3-dilated tile furthest solid depth.
const FLAG_DEPTH_CLAMP: u32 = 4u;

// Field order is the layout: it matches `FroxelUniform` (render.rs).
struct Froxels {
    world_from_clip: mat4x4<f32>,
    prev_clip_from_world: mat4x4<f32>,
    camera: vec3<f32>,
    exposure: f32,
    prev_camera: vec3<f32>,
    near: f32,
    forward: vec3<f32>,
    far: f32,
    origin_shift: vec3<f32>,
    history: f32,
    // Tiles across, down, slices (as floats).
    size: vec3<f32>,
    frame: u32,
    planet_center: vec3<f32>,
    inner_radius: f32,
    // The cloud shadow map's basis (cloud_shadow.wesl); `cloud_shadow` 0: none.
    shadow_center: vec3<f32>,
    cloud_shadow: u32,
    shadow_x: vec3<f32>,
    history_valid: u32,
    shadow_y: vec3<f32>,
    n_lights: u32,
    // The terrain's shadow-height map: (min x, min z, 1 / extent, base y); z 0: none.
    far_map: vec4<f32>,
    // This frame's sample offset inside each froxel, 0..1 (`ol_atmos::froxel::frame_jitter`).
    jitter: vec3<f32>,
    // 1: the froxels run; 0: the analytic layers fog everything.
    enabled: u32,
    // The shadowed directional light the cloud and far maps were made for.
    shadow_light: vec3<f32>,
    // Bit 0: per-froxel sample rotation, history read at the froxel centre
    // (`ol_atmos::FroxelJitter::PerFroxel`; clear: `jitter` as is). Bit 1: the
    // history is clipped to the neighbourhood (`FroxelSettings::clamp`).
    // Bit 2: clamp froxel injection against single-sample scene depth.
    flags: u32,
    // The terrain far shadow's rule (`ol_atmos_bevy::FarShadowShape`, the `sky.far_shadow.*`
    // tunables): penumbra per meter of occluder distance, its floor (m), bias (m), bias per meter
    // of view distance.
    far_vis: vec4<f32>,
    // Where the far shadow starts fading to lit (fraction of the map's half extent).
    far_fade: f32,
    // This frame's exposure over the one the history volume was stored at (`ol_atmos::StoredExposure`).
    history_exposure: f32,
    // Perspective near plane (`view.clip_from_view[3][2]`) for reverse-Z depth reconstruction.
    depth_near: f32,
    // Active viewport size packed as `(width & 0xFFFF) | ((height & 0xFFFF) << 16)`.
    depth_size_packed: u32,
    fog: Fog,
    lights: array<FogLight, MAX_FOG_LIGHTS>,
};

// Distance of slice coordinate `z` (0..1) along the view ray.
fn slice_distance(fx: Froxels, z: f32) -> f32 {
    return fx.near * pow(fx.far / fx.near, z);
}

// Inverse of `slice_distance`, clamped to 0..1.
fn slice_coord(fx: Froxels, d: f32) -> f32 {
    if d <= fx.near {
        return 0.0;
    }
    return clamp(log(d / fx.near) / log(fx.far / fx.near), 0.0, 1.0);
}

// The view ray through screen `uv` (0,0 top left).
fn froxel_ray(fx: Froxels, uv: vec2<f32>) -> vec3<f32> {
    let p = fx.world_from_clip * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    return normalize(p.xyz / p.w - fx.camera);
}

// The integrated fog (rgb: in-scattered light, pre-exposed; a:
// transmittance) between the camera and distance `d` (≤ `far`) through
// screen `uv`. Texel s of the integrated volume holds the integral to the
// far boundary of slice s. Distance-linear trilinear Z remapping eliminates
// concentric Mach-band rings at exponential slice boundaries. Transparent materials call this too.
fn froxel_fog(fx: Froxels, volume: texture_3d<f32>, samp: sampler, uv: vec2<f32>, d: f32) -> vec4<f32> {
    if d <= 0.0 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    let n = fx.size.z;
    let d0_end = slice_distance(fx, 1.0 / n);
    if d <= d0_end {
        let v0 = textureSampleLevel(volume, samp, vec3(uv, 0.5 / n), 0.0);
        let t_d = saturate(d / max(d0_end, 1e-6));
        let tr = pow(max(v0.a, 1e-6), t_d);
        let scale = select(t_d, (1.0 - tr) / max(1.0 - v0.a, 1e-6), v0.a < 0.9999);
        return vec4(v0.rgb * scale, tr);
    }
    let c = slice_coord(fx, d) * n;
    let s = min(floor(c), n - 1.0);
    let d_prev = slice_distance(fx, s / n);
    let d_next = slice_distance(fx, (s + 1.0) / n);
    let t_d = saturate((d - d_prev) / max(d_next - d_prev, 1e-6));
    let z = min(s - 0.5 + t_d, n - 0.5) / n;
    return textureSampleLevel(volume, samp, vec3(uv, z), 0.0);
}

// A cloud (premultiplied radiance; a transmittance) inside the fog column: `full` is the fog to the
// surface behind it, `front` the fog to the cloud (`full` itself: the whole column in front of it).
// The composite draws it over opaque pixels, the translucent media pass writes it for blended ones.
// CPU twin: `ol_atmos::fog::compose_fog_split`.
fn cloud_in_fog(full: vec4<f32>, front: vec4<f32>, cloud: vec4<f32>) -> vec4<f32> {
    let behind = max(full.rgb - front.rgb, vec3(0.0));
    return vec4(front.rgb + front.a * cloud.rgb + cloud.a * behind, cloud.a * full.a);
}

// The fog from the camera to `dist` along screen `uv`'s ray (rgb in-scatter, pre-exposed; a
// transmittance). Near: the froxels while they run; the analytic layers of `fog` from their end
// on, so the near fog isn't counted twice. `h_cam` is the camera's altitude over the planet, `mu`
// the ray's vertical cosine, `ratio` the bank modulation, `src` the analytic layers' source
// radiance (albedo × lights × exposure). The composite fogs opaque pixels with it, the translucent
// media pass (`translucent_media.wesl`) fills its volume with it. `valley`: the valley fog's optical
// depth volume (`valley_march.wesl`), read under the same light. CPU twin:
// `ol_atmos::translucent::fog_column`.
fn fog_column(fx: Froxels, volume: texture_3d<f32>, samp: sampler, valley: texture_3d<f32>, uv: vec2<f32>, fog: Fog, h_cam: f32, mu: f32, ratio: f32, src: vec3<f32>, dist: f32) -> vec4<f32> {
    var front = vec4(0.0, 0.0, 0.0, 1.0);
    var start = 0.0;
    if fx.enabled != 0u {
        start = min(dist, fx.far);
        front = froxel_fog(fx, volume, samp, uv, start);
    }
    let tau = fog_depths(fog, h_cam, mu, start, dist - start);
    let low = max(valley_read(valley, samp, uv, fog.valley.w, dist) - valley_read(valley, samp, uv, fog.valley.w, start), 0.0);
    let t = exp(-(tau.x + tau.y * ratio + low));
    let far_light = select(vec3(0.0), src * (1.0 - t), t < 0.9999);
    return vec4(front.rgb + front.a * far_light, front.a * t);
}
