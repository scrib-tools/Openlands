// Terrain RVT scratch page render pass: draws up to N instanced 136x136 bordered pages into
// the 1088x1088 scratch targets (Rgba8UnormSrgb albedo+height, Rg8Unorm normal XZ, Rg8Unorm
// roughness+ao) using `surface::terrain_surface_ground` (identical non-cliff splatting to
// `terrain.wesl`). Compiled with shader def `RVT_PAGE_RENDER` so `common.wesl` places terrain
// clipmap bindings 100..=110, 113 in group 0.

import ol_terrain_bevy::shaders::common::{
    camera_position, height_at, origin_y, shade_levels, shade_normal, world_xz,
};
import ol_terrain_bevy::shaders::surface::terrain_surface_ground;

struct PageDrawGpu {
    scratch_corner: vec2<f32>,
    texel_m: f32,
    level: f32,
    origin_render_xz: vec2<f32>,
    _pad: vec2<f32>,
}

@group(1) @binding(0) var<storage, read> pages: array<PageDrawGpu>;

const SCRATCH_SIDE: f32 = 1088.0;
const SLOT: f32 = 136.0;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) local_texel: vec2<f32>,
    @location(1) @interpolate(flat) page_index: u32,
}

@vertex
fn vertex(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VertexOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = quad[vid];
    let page = pages[iid];
    let px = page.scratch_corner + corner * SLOT;
    let ndc = vec2<f32>(
        px.x / SCRATCH_SIDE * 2.0 - 1.0,
        1.0 - px.y / SCRATCH_SIDE * 2.0,
    );
    var out: VertexOut;
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.local_texel = corner * SLOT;
    out.page_index = iid;
    return out;
}

struct PageOut {
    // Rgba8UnormSrgb: rgb = linear albedo (hardware sRGB encode), a = height (linear).
    @location(0) albedo_height: vec4<f32>,
    // Rg8Unorm: rg = Y-up shading normal XZ * 0.5 + 0.5.
    @location(1) normal_xz: vec4<f32>,
    // Rg8Unorm: r = roughness, g = ao.
    @location(2) roughness_ao: vec4<f32>,
}

@fragment
fn fragment(in: VertexOut) -> PageOut {
    let page = pages[in.page_index];
    let xz = page.origin_render_xz + in.local_texel * page.texel_m;
    let wxz = world_xz(xz);
    let h_abs = height_at(xz, 0u);
    let wpos = vec3<f32>(wxz.x, h_abs, wxz.y);
    let render_pos = vec3<f32>(xz.x, h_abs - origin_y(), xz.y);

    // Explicit page-texel footprint derivatives (no screen-space dpdx needed).
    let dpx = vec3<f32>(page.texel_m, 0.0, 0.0);
    let dpy = vec3<f32>(0.0, 0.0, page.texel_m);

    // Nominal viewing distance corresponding to this mip level so splat_range fade matches.
    let nominal_dist = page.texel_m * select(2400.0, 1200.0, page.level < 0.5);
    let lod = max(log2(max(page.texel_m / 0.5, 1.0)), 0.0);
    let shade = shade_levels(xz, lod);
    let n_geo = shade_normal(xz, shade);
    let dist = min(nominal_dist, distance(camera_position(), render_pos));
    let s = terrain_surface_ground(xz, wpos, dpx, dpy, n_geo, dist, lod, shade);

    var out: PageOut;
    out.albedo_height = vec4<f32>(saturate(s.albedo), saturate(s.height));
    out.normal_xz = vec4<f32>(saturate(s.n.xz * 0.5 + 0.5), 0.0, 1.0);
    out.roughness_ao = vec4<f32>(saturate(s.roughness), saturate(s.ao), 0.0, 1.0);
    return out;
}
