// GI final gather, trace (docs/specs/gi-final-gather.md): one cosine ray per cell through Solari's TLAS, its hit lit as the probes'
// rays are (hit_shading.wesl), further bounces from the probes. Group 0: Solari's scene; group 1: the probe update's.

import bevy_render::view::View;
import super::gather_types::{GatherUniforms, Surface, cell_pixel, view_position, GATHER_CACHE_BOUNCE, GATHER_SKY_DISTANCE};
import super::hit_shading::{incoming, SURFACE_BIAS};

enable wgpu_ray_query;

@group(2) @binding(0) var<uniform> view: View;
@group(2) @binding(1) var<uniform> gather: GatherUniforms;
@group(2) @binding(2) var depth_prepass: texture_depth_2d;
@group(2) @binding(3) var normal_prepass: texture_2d<f32>;
// rgb: radiance (its mean over frames is irradiance / pi), a: distance to the hit.
@group(2) @binding(4) var trace_out: texture_storage_2d<rgba16float, write>;

const TAU: f32 = 6.283185307179586;
// Depth reconstruction error grows with distance: lift the ray's start by this share of it.
// tunables: const (numerical ray offset)
const DEPTH_BIAS: f32 = 0.0005;

fn hash(p: vec2<u32>) -> vec2<f32> {
    var v = p * 1664525u + 1013904223u;
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= v >> vec2(16u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= v >> vec2(16u);
    return vec2<f32>(v & vec2(0xFFFFFFu)) / 16777216.0;
}

@compute @workgroup_size(8, 8, 1)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.xy;
    if any(cell >= gather.grid.xy) {
        return;
    }
    let size = view.main_pass_viewport.zw;
    let pixel = cell_pixel(cell, gather.grid.z, vec2<u32>(size));
    let texel = pixel + vec2<u32>(view.main_pass_viewport.xy);
    let depth = textureLoad(depth_prepass, texel, 0);
    if depth == 0.0 {
        textureStore(trace_out, cell, vec4(0.0));
        return;
    }
    let position = view_position(pixel, size, depth, view.world_from_clip);
    let normal = normalize(textureLoad(normal_prepass, texel, 0).xyz * 2.0 - 1.0);
    let to_camera = gather.camera.xyz - position;

    // A fixed offset per cell plus the R2 sequence over frames: the samples of one cell spread evenly.
    let xi = fract(hash(cell) + f32(gather.grid.w & 1023u) * vec2(0.7548776662, 0.5698402910));
    let phi = TAU * xi.y;
    let r = sqrt(xi.x);
    let up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(normal.y) > 0.9);
    let t = normalize(cross(up, normal));
    let b = cross(normal, t);
    let dir = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + normal * sqrt(max(1.0 - xi.x, 0.0)));
    let origin = position + normal * SURFACE_BIAS + to_camera * DEPTH_BIAS;

    let hit = incoming(origin, dir, (gather.history.w & GATHER_CACHE_BOUNCE) != 0u);
    var radiance = hit.radiance;
    if !all(radiance == radiance) || any(abs(radiance) > vec3(65000.0)) {
        radiance = vec3(0.0);
    }
    textureStore(trace_out, cell, vec4(radiance, select(min(hit.distance, GATHER_SKY_DISTANCE * 0.5), GATHER_SKY_DISTANCE, hit.is_sky)));
}
