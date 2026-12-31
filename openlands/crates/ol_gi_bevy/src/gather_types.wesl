// Shared by the gather's passes (docs/specs/gi-final-gather.md): the uniform block, the cell grid, the guide.

struct GatherUniforms {
    // xy: cells this frame, z: view pixels per cell side, w: frame number.
    grid: vec4<u32>,
    // xy: cells last frame, z: most frames averaged, w: flags (bit 0: drop the history, bit 1: hits read the probes,
    // bit 2: specks held down).
    history: vec4<u32>,
    // xyz: add to last frame's render-space positions (floating origin's move).
    origin_shift: vec4<f32>,
    // xyz: camera, render space.
    camera: vec4<f32>,
}

const GATHER_RESET: u32 = 1u;
const GATHER_CACHE_BOUNCE: u32 = 2u;
const GATHER_SPECK_GUARD: u32 = 4u;
// A ray's distance to the sky, inside rgba16float's range.
// tunables: const (format range)
const GATHER_SKY_DISTANCE: f32 = 60000.0;

// The view pixel (inside the viewport) a cell is traced at: its middle.
fn cell_pixel(cell: vec2<u32>, side: u32, size: vec2<u32>) -> vec2<u32> {
    return min(cell * side + side / 2u, size - 1u);
}

// A view pixel's place on the cell grid; whole numbers are cell middles.
fn pixel_to_cell(pixel: vec2<f32>, side: u32) -> vec2<f32> {
    return (pixel - f32(side / 2u)) / f32(side);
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
