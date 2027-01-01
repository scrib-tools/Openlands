// Terrain RVT GPU feedback compute pass: inspects 1 out of 8x8 depth-prepass pixels per frame
// (rotated over 64 frames via a 16-byte uniform buffer — no `var<immediate>` required), tests
// Y-up proximity to the terrain height clipmap, and emits deduplicated absolute RVT page IDs.
//
// Ported from OxideEngine (`crates/oxide_render/src/ground_feedback.wesl`, commit `0f3f098`,
// MIT OR Apache-2.0) and adapted to Y-up XZ coordinates and `big_space` floating-origin rebase.

import bevy_render::view::View;

struct RvtGpuParams {
    enabled: u32,
    levels: u32,
    window: u32,
    atlas_slots: u32,
    texel_m: f32,
    bias: f32,
    atlas_side: f32,
    _pad: u32,
    page_origins: array<vec4<i32>, 6>,
    origin_render_xz: array<vec4<f32>, 6>,
    page_table: array<u32>,
}

struct FeedbackUniform {
    pixel: vec2<u32>,
    _pad: vec2<u32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read> rvt: RvtGpuParams;
@group(0) @binding(3) var<storage, read> params: array<vec4<u32>>;
@group(0) @binding(4) var height_clipmap: texture_2d_array<f32>;
@group(0) @binding(5) var<uniform> feedback: FeedbackUniform;
@group(0) @binding(6) var<storage, read_write> requests: array<atomic<u32>>;

// tunables: const (feedback pixel stride matching mod.rs FEEDBACK_STEP)
const STEP: u32 = 8u;
// tunables: const (RVT page inner size matching ol_terrain::rvt::PAGE)
const PAGE: f32 = 128.0;
const ANISOTROPY: f32 = 4.0;
const REQUEST_CAPACITY: u32 = 8191u;
// tunables: const (proximity band around terrain heightfield for feedback culling)
const NEAR_GROUND: f32 = 2.5;

const P_CAMERA: u32 = 0u;
const P_ORIGIN: u32 = 1u;
const P_VALID: u32 = 3u;
// tunables: const (layout: params.rs P_HEIGHT slot index)
const P_HEIGHT: u32 = 19u;
// tunables: const (layout: params.rs HEIGHT_LEVELS)
const HEIGHT_LEVELS: u32 = 10u;
// tunables: const (layout: clipmap::CLIPMAP_SIZE)
const CLIPMAP_SIZE: i32 = 512;

fn pf(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(params[i]);
}

fn pi(i: u32) -> vec4<i32> {
    return bitcast<vec4<i32>>(params[i]);
}

fn world_at(pixel: vec2<i32>, z: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / view.main_pass_viewport.zw;
    let world = view.world_from_clip * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    return world.xyz / world.w;
}

fn sample_terrain_y_render(xz: vec2<f32>) -> vec2<f32> {
    let valid = params[P_VALID].x;
    let o = pi(P_ORIGIN);
    let ofrac = pf(P_ORIGIN).xy;
    let oy = pf(P_CAMERA).w;
    for (var l = 0u; l < HEIGHT_LEVELS; l += 1u) {
        if ((valid >> l) & 1u) == 0u {
            continue;
        }
        let mask = (1 << l) - 1;
        let low = vec2<f32>(f32(o.z & mask), f32(o.w & mask));
        let c = (low + ofrac + 2.0 * xz) / f32(1u << l);
        let i0 = vec2<i32>(floor(c));
        let level = pi(P_HEIGHT + l);
        let d = i0 - level.zw;
        if all(d >= vec2<i32>(0)) && all(d < vec2<i32>(CLIPMAP_SIZE - 1)) {
            let t = (level.xy + i0) & vec2<i32>(CLIPMAP_SIZE - 1);
            let h = textureLoad(height_clipmap, t, i32(l), 0).r;
            return vec2<f32>(h - oy, 1.0);
        }
    }
    return vec2<f32>(0.0, 0.0);
}

fn along_xz(pixel: vec2<i32>, axis: vec2<i32>, here: vec3<f32>, z: f32, up: vec3<f32>) -> vec2<f32> {
    let next = world_at(pixel + axis, z);
    let ray = normalize(next - world_at(pixel + axis, 1.0));
    let facing = dot(up, ray);
    let toward = select(-1.0, 1.0, facing >= 0.0) * max(abs(facing), 0.02);
    return (next + ray * (dot(up, here - next) / toward)).xz - here.xz;
}

fn looks_up(pixel: vec2<i32>, here: vec3<f32>, side: i32) -> vec3<f32> {
    let vp_origin = vec2<i32>(view.main_pass_viewport.xy);
    let max_px = max(vec2<i32>(view.main_pass_viewport.zw) - vec2<i32>(1), vec2<i32>(0));
    let a = clamp(pixel + vec2<i32>(side, 0), vec2<i32>(0), max_px);
    let b = clamp(pixel + vec2<i32>(0, side), vec2<i32>(0), max_px);
    let depths = vec2<f32>(textureLoad(depth, vp_origin + a, 0), textureLoad(depth, vp_origin + b, 0));
    if any(depths <= vec2<f32>(0.0)) {
        return vec3<f32>(0.0);
    }
    let out = cross(world_at(a, depths.x) - here, world_at(b, depths.y) - here);
    let up = out / max(length(out), 1e-20);
    return select(up, -up, up.y < 0.0);
}

fn seen_up(pixel: vec2<i32>, here: vec3<f32>, eye: vec3<f32>) -> vec4<f32> {
    const STEEPEST: f32 = 0.4;
    let up = looks_up(pixel, here, 1);
    let other = looks_up(pixel, here, -1);
    if up.y < STEEPEST || dot(up, other) < 0.95 {
        let away = here.xz - eye.xz;
        let dir = -away / max(length(away), 1e-6) * 0.7071;
        return vec4<f32>(dir.x, 0.7071, dir.y, 1.0);
    }
    return vec4<f32>(up, 0.0);
}

fn rvt_page_origin(level: i32) -> vec2<i32> {
    let two = rvt.page_origins[level >> 1u];
    return select(two.xy, two.zw, (level & 1) == 1);
}

fn rvt_origin_render(level: i32) -> vec2<f32> {
    let two = rvt.origin_render_xz[level >> 1u];
    return select(two.xy, two.zw, (level & 1) == 1);
}

fn ask(wanted: i32, xz: vec2<f32>) {
    let side = i32(rvt.window);
    let last = i32(rvt.levels) - 1;
    var level = wanted;
    var abs_page: vec2<i32>;
    loop {
        let page_side = rvt.texel_m * PAGE * exp2(f32(level));
        let inside = vec2<i32>(floor((xz - rvt_origin_render(level)) / page_side));
        if all(inside >= vec2<i32>(0)) && all(inside < vec2<i32>(side)) {
            abs_page = rvt_page_origin(level) + inside;
            break;
        }
        level += 1;
        if level > last {
            return;
        }
    }
    let cell = abs_page & vec2<i32>(side - 1);
    let index = u32((level * side + cell.y) * side + cell.x);
    let word = REQUEST_CAPACITY + 1u + (index >> 5u);
    let bit = 1u << (index & 31u);
    if (atomicOr(&requests[word], bit) & bit) != 0u {
        return;
    }
    let at = atomicAdd(&requests[0], 1u);
    if at < REQUEST_CAPACITY {
        atomicStore(
            &requests[at + 1u],
            (u32(level) << 28u) | ((u32(abs_page.y) & 0x3fffu) << 14u) | (u32(abs_page.x) & 0x3fffu),
        );
    }
}

@compute @workgroup_size(8, 8)
fn rvt_feedback(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = vec2<i32>(id.xy * STEP + feedback.pixel);
    if any(vec2<f32>(pixel) >= view.main_pass_viewport.zw) || rvt.enabled == 0u || rvt.levels == 0u {
        return;
    }
    let z = textureLoad(depth, vec2<i32>(view.main_pass_viewport.xy) + pixel, 0);
    if z <= 0.0 {
        return;
    }
    let here = world_at(pixel, z);
    let eye = pf(P_CAMERA).xyz;
    let seen = seen_up(pixel, here, eye);
    let up = seen.xyz;
    var above = seen.w;

    let ground = sample_terrain_y_render(here.xz);
    let dist = distance(here, eye);
    if ground.y > 0.5 {
        if abs(here.y - ground.x) > NEAR_GROUND + dist * 0.02 {
            return;
        }
        above = select(0.0, 1.0, abs(here.y - ground.x) > 0.2 + dist * 0.005);
    }

    let bias = exp2(view.mip_bias);
    let least = distance(world_at(pixel + vec2<i32>(0, 1), z), here) * up.y;
    let across = max(length(along_xz(pixel, vec2<i32>(1, 0), here, z, up)), least) * bias;
    let down = max(length(along_xz(pixel, vec2<i32>(0, 1), here, z, up)), least) * bias;
    let size = max(min(across, down), max(across, down) / ANISOTROPY);
    let last = f32(rvt.levels) - 1.0;
    let level = i32(clamp(log2(max(size, 1e-7) / rvt.texel_m) + rvt.bias + above, 0.0, last));
    ask(level, here.xz);
}
