// Terrain Runtime Virtual Texture (RVT) sampler (`ol_terrain::rvt`, `ol_terrain_bevy::rvt`).
//
// Ported from OxideEngine (`ground_pages.wesl`, commit `0f3f098`, MIT OR Apache-2.0) and adapted
// to Openlands' Y-up XZ coordinates, `big_space` floating-origin rebase (`origin_render_xz` per
// level), and height packing in Atlas 0's alpha channel (`SURFACE_WEATHER` puddles + live cliff
// height-blending).

import super::surface::TerrainSurface;

struct RvtGpuParams {
    enabled: u32,
    levels: u32,
    window: u32,
    atlas_slots: u32,
    texel_m: f32,
    bias: f32,
    atlas_side: f32,
    _pad: u32,
    // 2 levels per vec4: (l0.x, l0.z, l1.x, l1.z) for levels 0..12.
    page_origins: array<vec4<i32>, 6>,
    // Render-space XZ of each level's window origin: (l0.x, l0.z, l1.x, l1.z).
    origin_render_xz: array<vec4<f32>, 6>,
    page_table: array<u32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(126) var<storage, read> rvt: RvtGpuParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(127) var rvt_albedo_height: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(128) var rvt_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(129) var rvt_normal: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(130) var rvt_surface: texture_2d_array<f32>;

// tunables: const (RVT page inner size matching ol_terrain::rvt::PAGE)
const RVT_PAGE: f32 = 128.0;
const RVT_BORDER: f32 = 4.0;
const RVT_SLOT: f32 = 136.0;
const RVT_ANISOTROPY: f32 = 4.0;
// Clamp filter footprint in texels so anisotropy never reads past the 4-texel border.
// tunables: const (max anisotropic reach inside 4-texel page border)
const RVT_REACH_IN_PAGE: f32 = 7.0;

struct RvtSample {
    surface: TerrainSurface,
    valid: bool,
}

fn rvt_is_enabled() -> bool {
    return rvt.enabled != 0u && rvt.levels > 0u;
}

fn rvt_page_origin(level: i32) -> vec2<i32> {
    let two = rvt.page_origins[level >> 1u];
    return select(two.xy, two.zw, (level & 1) == 1);
}

fn rvt_origin_render(level: i32) -> vec2<f32> {
    let two = rvt.origin_render_xz[level >> 1u];
    return select(two.xy, two.zw, (level & 1) == 1);
}

fn rvt_level(dx: vec2<f32>, dy: vec2<f32>) -> f32 {
    let across = length(dx);
    let down = length(dy);
    let size = max(min(across, down), max(across, down) / RVT_ANISOTROPY);
    return log2(max(size, 1e-7) / rvt.texel_m);
}

struct RvtLookup {
    entry: u32,
    in_page: vec2<f32>,
}

fn rvt_lookup_level(level: i32, xz: vec2<f32>) -> RvtLookup {
    let side = i32(rvt.window);
    let page_side = rvt.texel_m * RVT_PAGE * exp2(f32(level));
    let rel = (xz - rvt_origin_render(level)) / page_side;
    let inside = vec2<i32>(floor(rel));
    if any(inside < vec2<i32>(0)) || any(inside >= vec2<i32>(side)) {
        return RvtLookup(0u, vec2<f32>(0.0));
    }
    let abs_page = rvt_page_origin(level) + inside;
    let cell = abs_page & vec2<i32>(side - 1);
    let word = rvt.page_table[(level * side + cell.y) * side + cell.x];
    return RvtLookup(word, fract(rel));
}

struct RvtTexels {
    color: vec4<f32>,
    normal: vec2<f32>,
    surface: vec2<f32>,
}

fn rvt_fetch(entry: u32, in_page: vec2<f32>, level: i32, dx: vec2<f32>, dy: vec2<f32>) -> RvtTexels {
    let slot = entry & 0xffffu;
    let per_layer = rvt.atlas_slots * rvt.atlas_slots;
    let at = slot % per_layer;
    let corner = vec2<f32>(vec2<u32>(at % rvt.atlas_slots, at / rvt.atlas_slots)) * RVT_SLOT;
    let place = corner + RVT_BORDER + in_page * RVT_PAGE;
    let layer = i32(slot / per_layer);
    let uv = place / rvt.atlas_side;

    let texel = rvt.texel_m * exp2(f32(level));
    let longest = max(max(length(dx), length(dy)) / texel, 1e-6);
    let to_uv = min(1.0, RVT_REACH_IN_PAGE / longest) / (texel * rvt.atlas_side);
    let ddx = dx * to_uv;
    let ddy = dy * to_uv;
    return RvtTexels(
        textureSampleGrad(rvt_albedo_height, rvt_sampler, uv, layer, ddx, ddy),
        textureSampleGrad(rvt_normal, rvt_sampler, uv, layer, ddx, ddy).xy,
        textureSampleGrad(rvt_surface, rvt_sampler, uv, layer, ddx, ddy).xy,
    );
}

/// Samples the terrain RVT at render-space XZ `xz` with screen derivatives `dx`, `dy`.
/// Walks up the mip pyramid on misses, smoothly fades newly installed pages over the coarser
/// level, and returns `valid = false` only if even the coarsest mip is missing (frame 0).
fn rvt_sample(xz: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> RvtSample {
    var out: RvtSample;
    out.valid = false;
    if !rvt_is_enabled() {
        return out;
    }
    let last = i32(rvt.levels) - 1;
    let wanted = clamp(rvt_level(dx, dy) + rvt.bias, 0.0, f32(last));
    var level = i32(floor(wanted));
    var hit = RvtLookup(0u, vec2<f32>(0.0));
    loop {
        hit = rvt_lookup_level(level, xz);
        if (hit.entry & 0x80000000u) != 0u || level >= last {
            break;
        }
        level += 1;
    }
    if (hit.entry & 0x80000000u) == 0u {
        return out;
    }
    let appeared = f32((hit.entry >> 16u) & 31u) / 31.0;
    let at = max(wanted, f32(level) + select(1.0 - appeared, 0.0, level == last));
    let near = min(i32(floor(at)), last);
    if near > level {
        let up = rvt_lookup_level(near, xz);
        if (up.entry & 0x80000000u) != 0u {
            hit = up;
        }
    }
    var texels = rvt_fetch(hit.entry, hit.in_page, near, dx, dy);
    let part = at - f32(near);
    if part > 0.01 && near < last {
        let coarse = near + 1;
        let behind = rvt_lookup_level(coarse, xz);
        if (behind.entry & 0x80000000u) != 0u {
            let more = rvt_fetch(behind.entry, behind.in_page, coarse, dx, dy);
            texels.color = mix(texels.color, more.color, part);
            texels.normal = mix(texels.normal, more.normal, part);
            texels.surface = mix(texels.surface, more.surface, part);
        }
    }

    // Y-up shading normal unpack from BC5 RG = (n.x, n.z) * 0.5 + 0.5.
    let across = texels.normal * 2.0 - 1.0;
    let n = vec3<f32>(across.x, sqrt(max(1.0 - dot(across, across), 0.0)), across.y);

    var surf: TerrainSurface;
    surf.albedo = texels.color.rgb;
    surf.height = texels.color.a;
    surf.relief = texels.color.a;
    surf.n = n;
    surf.roughness = texels.surface.x;
    surf.ao = texels.surface.y;
    surf.sand = 0.0;
    surf.probe = vec4<f32>(0.0);

    out.surface = surf;
    out.valid = true;
    return out;
}
