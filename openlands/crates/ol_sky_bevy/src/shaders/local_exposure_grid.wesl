// Patry bilateral-grid Local Exposure — grid clear, splat and blur passes
// (Patry, SIGGRAPH 2021, "Ghost of Tsushima"; exposure-tonemap.md Slice 3; lighting-v2.md Stage 4b).
// CPU twin: `ol_sky::local_exposure`.

import bevy_render::view::View;

struct LocalExposureUniform {
    // x: highlight_contrast, y: shadow_contrast, z: detail, w: log2(middle_grey).
    params0: vec4<f32>,
    // x: blend (0 bilateral .. 1 gaussian), y: log_min, z: inv_log_range, w: log_range.
    params1: vec4<f32>,
}

@group(0) @binding(0) var<uniform> le: LocalExposureUniform;
@group(0) @binding(1) var hdr_src: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> grid_3d: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> grid_2d: array<atomic<u32>>;
@group(0) @binding(4) var bilateral_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var gaussian_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> view: View;

// tunables: const (mirrors ol_sky::local_exposure::GRID_X/Y/Z)
const GRID_X: u32 = 32u;
// tunables: const (mirrors ol_sky::local_exposure::GRID_Y)
const GRID_Y: u32 = 18u;
// tunables: const (mirrors ol_sky::local_exposure::GRID_Z)
const GRID_Z: u32 = 32u;
// tunables: const (32 * 18 * 32)
const GRID_3D_CELLS: u32 = 18432u;
// tunables: const (32 * 18)
const GRID_2D_CELLS: u32 = 576u;
// tunables: const (fixed-point scale for unsigned atomic normalized log2 luminance)
const FIXED_SCALE: f32 = 1024.0;
// tunables: const (quarter-res splat stride: 4x4 pixel tiles)
const SPLAT_STRIDE: u32 = 4u;
// tunables: const (Rec. 709 luminance weights)
const REC709: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

fn cell_3d(x: u32, y: u32, z: u32) -> u32 {
    return (z * GRID_Y + y) * GRID_X + x;
}

fn cell_2d(x: u32, y: u32) -> u32 {
    return y * GRID_X + x;
}

@compute @workgroup_size(64, 1, 1)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx < GRID_3D_CELLS {
        atomicStore(&grid_3d[idx * 2u], 0u);
        atomicStore(&grid_3d[idx * 2u + 1u], 0u);
    }
    if idx < GRID_2D_CELLS {
        atomicStore(&grid_2d[idx * 2u], 0u);
        atomicStore(&grid_2d[idx * 2u + 1u], 0u);
    }
}

@compute @workgroup_size(8, 8, 1)
fn splat_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_src);
    let px = gid.xy * SPLAT_STRIDE + vec2(SPLAT_STRIDE / 2u);
    if px.x >= dims.x || px.y >= dims.y {
        return;
    }
    let col = textureLoad(hdr_src, vec2<i32>(px), 0).rgb;
    let lum = dot(max(col, vec3(0.0)), REC709);
    if !(lum > 1e-6) {
        return;
    }
    // Include auto_exposure's GPU-written color_grading.exposure delta so both raster
    // (pre_exposure=true) and --rt (pre_exposure=false) center log_lum on middle_grey.
    let log_lum = log2(lum) + view.color_grading.exposure;
    let norm = saturate((log_lum - le.params1.y) * le.params1.z);
    let fixed_val = u32(norm * FIXED_SCALE + 0.5);

    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(dims);
    let gx = min(u32(uv.x * f32(GRID_X)), GRID_X - 1u);
    let gy = min(u32(uv.y * f32(GRID_Y)), GRID_Y - 1u);
    let gz = min(u32(norm * f32(GRID_Z)), GRID_Z - 1u);

    let i3 = cell_3d(gx, gy, gz) * 2u;
    atomicAdd(&grid_3d[i3], fixed_val);
    atomicAdd(&grid_3d[i3 + 1u], 1u);

    let i2 = cell_2d(gx, gy) * 2u;
    atomicAdd(&grid_2d[i2], fixed_val);
    atomicAdd(&grid_2d[i2 + 1u], 1u);
}

@compute @workgroup_size(8, 4, 2)
fn blur_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= GRID_X || gid.y >= GRID_Y || gid.z >= GRID_Z {
        return;
    }
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let gz = i32(gid.z);

    // 3x3x3 binomial filter [1, 2, 1] across spatial & log-luminance axes.
    var sum_3d = 0.0;
    var wsum_3d = 0.0;
    for (var dz = -1; dz <= 1; dz += 1) {
        let wz = select(1.0, 2.0, dz == 0);
        let z = u32(clamp(gz + dz, 0, i32(GRID_Z) - 1));
        for (var dy = -1; dy <= 1; dy += 1) {
            let wy = select(1.0, 2.0, dy == 0);
            let y = u32(clamp(gy + dy, 0, i32(GRID_Y) - 1));
            for (var dx = -1; dx <= 1; dx += 1) {
                let wx = select(1.0, 2.0, dx == 0);
                let x = u32(clamp(gx + dx, 0, i32(GRID_X) - 1));
                let w = wx * wy * wz;
                let base = cell_3d(x, y, z) * 2u;
                let s = f32(atomicLoad(&grid_3d[base]));
                let c = f32(atomicLoad(&grid_3d[base + 1u]));
                sum_3d += s * w;
                wsum_3d += c * w;
            }
        }
    }
    let fallback_norm = (f32(gid.z) + 0.5) / f32(GRID_Z);
    let norm_3d = select(fallback_norm, sum_3d / (wsum_3d * FIXED_SCALE), wsum_3d > 0.0);
    let log_3d = le.params1.y + norm_3d * le.params1.w;
    textureStore(bilateral_out, vec3<i32>(gid), vec4(log_3d, 0.0, 0.0, 1.0));

    // Wide 5x5 Gaussian base on the 2D spatial grid (Patry's halo-free blend).
    if gid.z == 0u {
        let k = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
        var sum_2d = 0.0;
        var wsum_2d = 0.0;
        for (var dy = -2; dy <= 2; dy += 1) {
            let wy = k[dy + 2];
            let y = u32(clamp(gy + dy, 0, i32(GRID_Y) - 1));
            for (var dx = -2; dx <= 2; dx += 1) {
                let wx = k[dx + 2];
                let x = u32(clamp(gx + dx, 0, i32(GRID_X) - 1));
                let w = wx * wy;
                let base = cell_2d(x, y) * 2u;
                let s = f32(atomicLoad(&grid_2d[base]));
                let c = f32(atomicLoad(&grid_2d[base + 1u]));
                sum_2d += s * w;
                wsum_2d += c * w;
            }
        }
        let log_2d = select(le.params0.w, le.params1.y + (sum_2d / (wsum_2d * FIXED_SCALE)) * le.params1.w, wsum_2d > 0.0);
        textureStore(gaussian_out, vec2<i32>(gid.xy), vec4(log_2d, 0.0, 0.0, 1.0));
    }
}
