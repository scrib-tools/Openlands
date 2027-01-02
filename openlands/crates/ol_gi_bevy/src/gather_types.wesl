// Shared by the gather's passes (docs/specs/gi-final-gather.md): the uniform block, the cell grid, the guide.

struct GatherUniforms {
    // xy: cells this frame, z: view pixels per cell side, w: frame number.
    grid: vec4<u32>,
    // xy: cells last frame, z: most frames averaged, w: flags (bit 0: drop the history, bit 1: hits read bounce cache,
    // bit 2: specks held down, bit 3: hits query world_cache instead of DDGI probes).
    history: vec4<u32>,
    // xyz: add to last frame's render-space positions (floating origin's move); w: exposure ratio (cur / prev).
    origin_shift: vec4<f32>,
    // xyz: camera, render space; w: unused.
    camera: vec4<f32>,
    // xy: deterministic cell-center pixel offset this frame, zw: last frame's offset.
    jitter: vec4<u32>,
    // xy: this frame's TemporalJitter subpixel offset in view pixels [-0.5, 0.5], zw: last frame's offset.
    cam_jitter: vec4<f32>,
}

const GATHER_RESET: u32 = 1u;
const GATHER_CACHE_BOUNCE: u32 = 2u;
const GATHER_SPECK_GUARD: u32 = 4u;
const GATHER_WORLD_CACHE: u32 = 8u;
// A ray's distance to the sky, inside rgba16float's range.
// tunables: const (format range)
const GATHER_SKY_DISTANCE: f32 = 60000.0;
// Largest pre-exposed radiance stored in rgba16float (max 65504); valid bright hits clamp here instead of zeroing.
// tunables: const (format range)
const MAX_EXPOSED_RADIANCE: f32 = 60000.0;

// IEEE-754 finiteness check by bit pattern (avoids fast-math eliminating `x != x`).
fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u;
}

// Zero only non-finite components (NaN/Inf), drop negatives, and clamp finite radiance hue-preservingly to MAX_EXPOSED_RADIANCE.
fn sanitize_radiance(c: vec3<f32>) -> vec3<f32> {
    let finite = vec3(
        select(0.0, c.r, is_finite_f32(c.r)),
        select(0.0, c.g, is_finite_f32(c.g)),
        select(0.0, c.b, is_finite_f32(c.b)),
    );
    let clamped = max(finite, vec3(0.0));
    let peak = max(clamped.r, max(clamped.g, clamped.b));
    return select(clamped, clamped * (MAX_EXPOSED_RADIANCE / peak), peak > MAX_EXPOSED_RADIANCE);
}

// The view pixel (inside the viewport) a cell is traced at, offset by `jitter` (cell center).
fn cell_pixel(cell: vec2<u32>, side: u32, jitter: vec2<u32>, size: vec2<u32>) -> vec2<u32> {
    return min(cell * side + jitter, size - 1u);
}

// A view pixel's continuous place on the cell grid; whole numbers sit on each cell's traced pixel.
fn pixel_to_cell(pixel: vec2<f32>, side: u32, jitter: vec2<u32>) -> vec2<f32> {
    return (pixel - vec2<f32>(jitter)) / f32(side);
}

fn sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return select(vec2(-1.0), vec2(1.0), v >= vec2(0.0));
}

struct Surface {
    position: vec3<f32>,
    normal: vec3<f32>,
}

// Position as float bits, octahedral normal in w; w = 0 is no surface (the low half is never 0).
fn pack_guide(s: Surface) -> vec4<u32> {
    let n = s.normal;
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 {
        p = (1.0 - abs(p.yx)) * sign_not_zero(p);
    }
    return vec4(bitcast<vec3<u32>>(s.position), max(pack2x16unorm(p * 0.5 + 0.5), 1u));
}

fn unpack_guide(g: vec4<u32>) -> Surface {
    let p = unpack2x16unorm(g.w) * 2.0 - 1.0;
    var n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    if n.z < 0.0 {
        n = vec3((1.0 - abs(n.yx)) * sign_not_zero(n.xy), n.z);
    }
    return Surface(bitcast<vec3<f32>>(g.xyz), normalize(n));
}

fn view_position(pixel: vec2<u32>, size: vec2<f32>, depth: f32, world_from_clip: mat4x4<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / size;
    let p = world_from_clip * vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), depth, 1.0);
    return p.xyz / p.w;
}
