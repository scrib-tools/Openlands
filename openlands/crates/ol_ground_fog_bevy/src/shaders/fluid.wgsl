// 2D toroidal Stable Fluids compute solver for interactive ground fog (ground-fog.md).
//
// Canonical pipeline (Jos Stam 1999/2003; Mark Harris, GPU Gems Ch. 38):
//   1. splat_vel      - clear newly exposed toroidal cells, apply ambient wind & body/blade velocity splats
//   2. splat_dens     - clear newly exposed toroidal cells to ambient density 1.0, carve wakes & inject swirl
//   3. curl           - scalar vorticity dvz/dx - dvx/dz
//   4. advect_vel     - vorticity confinement + semi-Lagrangian velocity advection + viscous damping
//   5. divergence     - velocity divergence with solid obstacle wall reflection + warm-start pressure
//   6. pressure       - Jacobi Poisson pressure iteration with Neumann solid boundary conditions
//   7. project        - subtract pressure gradient from velocity (incompressible swirling flow)
//   8. advect_density - semi-Lagrangian density/swirl advection, wake ridge pile-up & smooth refill -> output_field
//
// Coordinate conventions:
//   - Grid size is 128 x 128 (`SIM_SIZE`), toroidal wrapped modulo 128 (L2-resident, 25 cm/texel at 32 m).
//   - `height_solid` is 128 x 128 (`HEIGHT_SIZE`), toroidal wrapped modulo 128 covering 2× range_m (50 cm/texel): R = ground_y (m), G = solid (0 or 1).
//   - `output_field` (Rgba16Float): R = density (0..1.5), G = vx (m/s), B = vz (m/s), A = swirl energy (0..1).
//   - `pressure` (Rgba16Float): R = pressure, G = divergence, B = cached solid flag (0 or 1) for zero extra fetches in Jacobi/project.

struct ImpulseGpu {
    // xy = render-space XZ (m), zw = injected velocity XZ (m/s)
    pos_vel: vec4<f32>,
    // x = radius (m), y = density clear (0..1), z = swirl energy (0..1), w = radial push (m/s)
    shape: vec4<f32>,
}

struct FluidParams {
    // x = corner_x (m), y = corner_z (m), z = cell_m (m), w = inv_cell_m (1/m)
    corner_cell: vec4<f32>,
    // x = prev_min_x, y = prev_min_z, z = cur_min_x, w = cur_min_z
    window_cells: vec4<i32>,
    // x = dt (s), y = vorticity, z = viscosity (1/s), w = refill_s (s)
    sim_dt: vec4<f32>,
    // x = wind_x (m/s), y = wind_z (m/s), z = impulse_count, w = has_prev (0 or 1)
    wind_meta: vec4<f32>,
    // x = height_min_x, y = height_min_z, z = sim_size (128), w = height_size (128)
    grid_meta: vec4<i32>,
    // x = flow_speed advection travel multiplier, yzw = reserved
    flow_meta: vec4<f32>,
    impulses: array<ImpulseGpu, 32>,
}

@group(0) @binding(0) var<uniform> params: FluidParams;
@group(0) @binding(1) var src_a: texture_2d<f32>;
@group(0) @binding(2) var src_b: texture_2d<f32>;
@group(0) @binding(3) var height_solid: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;

// tunables: const (format: mirrors ol_ground_fog::SIM_SIZE)
const SIM_N: i32 = 128;
// tunables: const (format: mirrors ol_ground_fog::HEIGHT_SIZE)
const HEIGHT_N: i32 = 128;
// tunables: const (numerical CFL velocity clamp for semi-Lagrangian fluid stability)
const MAX_SPEED: f32 = 26.0;

fn wrap_n(c: vec2<i32>, n: i32) -> vec2<i32> {
    return ((c % n) + n) % n;
}

fn wrap_sim(c: vec2<i32>) -> vec2<i32> {
    return wrap_n(c, SIM_N);
}

// Converts a wrapped texture coordinate `tid` (0..255) to the world-space integer cell inside the current window.
fn world_cell_of(tid: vec2<i32>) -> vec2<i32> {
    let min_c = params.window_cells.zw;
    let base = wrap_sim(min_c);
    let offset = wrap_sim(tid - base);
    return min_c + offset;
}

fn is_newly_exposed(wc: vec2<i32>) -> bool {
    if params.wind_meta.w < 0.5 {
        return true;
    }
    let prev = params.window_cells.xy;
    return wc.x < prev.x || wc.x >= prev.x + SIM_N || wc.y < prev.y || wc.y >= prev.y + SIM_N;
}

fn solid_at_world_cell(wc: vec2<i32>) -> f32 {
    // 2 sim cells per height cell (128 / 64 = 2).
    let hc = vec2<i32>(
        select(wc.x / 2, (wc.x - 1) / 2, wc.x < 0),
        select(wc.y / 2, (wc.y - 1) / 2, wc.y < 0),
    );
    let ht = wrap_n(hc, HEIGHT_N);
    return textureLoad(height_solid, ht, 0).g;
}

fn is_solid_tid(tid: vec2<i32>) -> bool {
    return solid_at_world_cell(world_cell_of(tid)) > 0.5;
}

// Zero-gradient Neumann boundary condition (d_rho / d_n = 0) for density & swirl inside solid
// obstacle cells: copies the average of adjacent non-solid fluid cells (or ambient 1.0 deep inside
// a solid), so mist hugs right up against pillars, pedestals, and walls without carving an empty moat.
fn neumann_solid_density(tex: texture_2d<f32>, tid: vec2<i32>) -> vec2<f32> {
    let tl = wrap_sim(tid - vec2<i32>(1, 0));
    let tr = wrap_sim(tid + vec2<i32>(1, 0));
    let td = wrap_sim(tid - vec2<i32>(0, 1));
    let tu = wrap_sim(tid + vec2<i32>(0, 1));

    var sum = vec2<f32>(0.0, 0.0);
    var cnt = 0.0;
    if !is_solid_tid(tl) {
        let v = textureLoad(tex, tl, 0);
        sum += vec2<f32>(v.r, v.a);
        cnt += 1.0;
    }
    if !is_solid_tid(tr) {
        let v = textureLoad(tex, tr, 0);
        sum += vec2<f32>(v.r, v.a);
        cnt += 1.0;
    }
    if !is_solid_tid(td) {
        let v = textureLoad(tex, td, 0);
        sum += vec2<f32>(v.r, v.a);
        cnt += 1.0;
    }
    if !is_solid_tid(tu) {
        let v = textureLoad(tex, tu, 0);
        sum += vec2<f32>(v.r, v.a);
        cnt += 1.0;
    }
    if cnt > 0.5 {
        return sum / cnt;
    }
    return vec2<f32>(1.0, 0.0);
}

// Manual toroidal bilinear fetch at continuous world-cell coordinates `pos` (where integer centers are at `i + 0.5`).
fn sample_torus(tex: texture_2d<f32>, world_pos_cells: vec2<f32>) -> vec4<f32> {
    let p = world_pos_cells - vec2<f32>(0.5, 0.5);
    let c0 = vec2<i32>(floor(p));
    let f = fract(p);
    let t00 = wrap_sim(c0);
    let t10 = wrap_sim(c0 + vec2<i32>(1, 0));
    let t01 = wrap_sim(c0 + vec2<i32>(0, 1));
    let t11 = wrap_sim(c0 + vec2<i32>(1, 1));
    let v00 = textureLoad(tex, t00, 0);
    let v10 = textureLoad(tex, t10, 0);
    let v01 = textureLoad(tex, t01, 0);
    let v11 = textureLoad(tex, t11, 0);
    let vx0 = mix(v00, v10, f.x);
    let vx1 = mix(v01, v11, f.x);
    return mix(vx0, vx1, f.y);
}

fn catmull_rom_w(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

// Sharp-edge clamped 16-tap Catmull-Rom bicubic fetch (clamped strictly to the 4 central taps'
// min/max so density wakes and marshmallow boundaries stay crisp with zero overshoot or ringing).
fn sample_torus_bicubic(tex: texture_2d<f32>, world_pos_cells: vec2<f32>) -> vec4<f32> {
    let p = world_pos_cells - vec2<f32>(0.5, 0.5);
    let c0 = vec2<i32>(floor(p));
    let f = fract(p);
    let wx = catmull_rom_w(f.x);
    let wy = catmull_rom_w(f.y);

    var acc = vec4<f32>(0.0);
    var lo = vec4<f32>(1e9);
    var hi = vec4<f32>(-1e9);

    for (var j = -1; j <= 2; j = j + 1) {
        let wj = wy[j + 1];
        var row = vec4<f32>(0.0);
        for (var i = -1; i <= 2; i = i + 1) {
            let v = textureLoad(tex, wrap_sim(c0 + vec2<i32>(i, j)), 0);
            if (i == 0 || i == 1) && (j == 0 || j == 1) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
            row += v * wx[i + 1];
        }
        acc += row * wj;
    }
    return clamp(acc, lo, hi);
}

// Pass 1: Clear newly exposed border cells, splat velocity impulses + ambient wind, and record
// outward divergence source ("clean air from above") into `.w` so pressure genuinely expands wakes.
// src_a = vel_prev, dst = vel_a
@compute @workgroup_size(8, 8, 1)
fn splat_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let wc = world_cell_of(tid);
    let dt = params.sim_dt.x;
    let wind = params.wind_meta.xy * 0.28;

    if solid_at_world_cell(wc) > 0.5 {
        textureStore(dst, tid, vec4<f32>(0.0));
        return;
    }

    var vel = select(textureLoad(src_a, tid, 0).xy, wind, is_newly_exposed(wc));
    // Very light ambient wind pull so `viscosity` alone governs how far wakes glide.
    vel = mix(vel, wind, clamp(dt * 0.06, 0.0, 0.08));

    let offset = vec2<f32>(wc - params.window_cells.zw) + vec2<f32>(0.5, 0.5);
    let world_xz = params.corner_cell.xy + offset * params.corner_cell.z;

    var source_div = 0.0;
    let count = min(u32(params.wind_meta.z + 0.5), 32u);
    for (var i = 0u; i < count; i = i + 1u) {
        let imp = params.impulses[i];
        let d = world_xz - imp.pos_vel.xy;
        let r = max(imp.shape.x, 0.12);
        let r2 = r * r;
        let dist2 = dot(d, d);
        if dist2 > r2 * 4.0 {
            continue;
        }
        let w = exp(-dist2 / (0.48 * r2));
        // Directional drag from body or blade sweep (single-tick sword slashes inject at full strength).
        let vel_rate = select(min(dt * 12.0, 0.72), min(dt * 18.0, 0.92), imp.shape.z > 0.75);
        vel += imp.pos_vel.zw * (w * vel_rate);
        // Outward divergence source ("clean air from above"): creates a high-pressure dome in the
        // pressure solve that genuinely pushes mist outward rather than getting cancelled by div = 0.
        if imp.shape.w > 0.0 {
            source_div += (imp.shape.w / max(r, 0.35)) * w * 0.95;
            let len = sqrt(dist2);
            if len > 1e-3 {
                let dir = d / len;
                let ring_w = exp(-dist2 / (0.65 * r2)) * smoothstep(0.0, r * 0.35, len);
                vel += dir * (imp.shape.w * ring_w * min(dt * 7.5, 0.50));
            }
        }
    }

    let speed = length(vel);
    if speed > MAX_SPEED {
        vel = vel * (MAX_SPEED / speed);
    }
    textureStore(dst, tid, vec4<f32>(vel, 0.0, min(source_div, 14.0)));
}

// Pass 2: Clear newly exposed border cells to ambient density 1.0 and carve wakes + swirl energy.
// src_a = output_field (previous frame's density/vel/swirl), dst = dens_tmp
@compute @workgroup_size(8, 8, 1)
fn splat_dens(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let wc = world_cell_of(tid);
    let dt = params.sim_dt.x;

    if solid_at_world_cell(wc) > 0.5 {
        let nd = select(neumann_solid_density(src_a, tid), vec2<f32>(1.0, 0.0), is_newly_exposed(wc));
        textureStore(dst, tid, vec4<f32>(nd.x, 0.0, 0.0, nd.y));
        return;
    }

    let prev = textureLoad(src_a, tid, 0);
    var dens = select(prev.r, 1.0, is_newly_exposed(wc));
    var swirl = select(prev.a, 0.0, is_newly_exposed(wc));

    let offset = vec2<f32>(wc - params.window_cells.zw) + vec2<f32>(0.5, 0.5);
    let world_xz = params.corner_cell.xy + offset * params.corner_cell.z;

    let count = min(u32(params.wind_meta.z + 0.5), 32u);
    for (var i = 0u; i < count; i = i + 1u) {
        let imp = params.impulses[i];
        let d = world_xz - imp.pos_vel.xy;
        let r = max(imp.shape.x, 0.12);
        let r2 = r * r;
        let dist2 = dot(d, d);
        if dist2 > r2 * 4.0 {
            continue;
        }
        let w = exp(-dist2 / (0.42 * r2));
        // Floor-bounded clearing: walking gently parts a portion of the mist without flattening it
        // to zero, while fast blade sweeps (`clear > 0.72`) slice a crisp deep channel immediately.
        let is_slash = imp.shape.y > 0.72;
        let target_dens = max(1.0 - imp.shape.y * w, 0.06);
        let carve_rate = select(min(dt * 8.5, 0.48), 0.92, is_slash);
        dens = min(dens, mix(dens, target_dens, carve_rate));
        // Subtle airy wisp lift around fast sword slashes (barely any on walking so mist feels light).
        let rim = exp(-pow(sqrt(dist2) - r * 1.12, 2.0) / (0.40 * r2));
        let rim_rate = select(min(dt * 0.25, 0.025), 0.12, is_slash);
        dens = min(dens + imp.shape.y * rim * rim_rate, 1.20);
        swirl = max(swirl, clamp(imp.shape.z * max(w, rim * 0.75), 0.0, 1.0));
    }

    textureStore(dst, tid, vec4<f32>(dens, prev.g, prev.b, swirl));
}

// Pass 3: Compute scalar vorticity (curl) into vel.z, preserving outward divergence source in vel.w.
// src_a = vel_a, dst = vel_b
@compute @workgroup_size(8, 8, 1)
fn curl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let c_full = textureLoad(src_a, tid, 0);
    let l = textureLoad(src_a, wrap_sim(tid - vec2<i32>(1, 0)), 0).xy;
    let r = textureLoad(src_a, wrap_sim(tid + vec2<i32>(1, 0)), 0).xy;
    let d = textureLoad(src_a, wrap_sim(tid - vec2<i32>(0, 1)), 0).xy;
    let u = textureLoad(src_a, wrap_sim(tid + vec2<i32>(0, 1)), 0).xy;
    let w = 0.5 * params.corner_cell.w * ((r.y - l.y) - (u.x - d.x));
    textureStore(dst, tid, vec4<f32>(c_full.xy, w, c_full.w));
}

// Pass 4: Vorticity confinement + semi-Lagrangian velocity advection + viscous damping.
// src_a = vel_b (with curl in .z), dst = vel_a
@compute @workgroup_size(8, 8, 1)
fn advect_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let wc = world_cell_of(tid);
    if solid_at_world_cell(wc) > 0.5 {
        textureStore(dst, tid, vec4<f32>(0.0));
        return;
    }

    let dt = params.sim_dt.x;
    let vort_eps = params.sim_dt.y;
    let visc = params.sim_dt.z;
    let inv_cell = params.corner_cell.w;

    let cur = textureLoad(src_a, tid, 0);
    let wl = abs(textureLoad(src_a, wrap_sim(tid - vec2<i32>(1, 0)), 0).z);
    let wr = abs(textureLoad(src_a, wrap_sim(tid + vec2<i32>(1, 0)), 0).z);
    let wd = abs(textureLoad(src_a, wrap_sim(tid - vec2<i32>(0, 1)), 0).z);
    let wu = abs(textureLoad(src_a, wrap_sim(tid + vec2<i32>(0, 1)), 0).z);

    var grad = 0.5 * vec2<f32>(wr - wl, wu - wd);
    let glen = length(grad);
    var vort_force = vec2<f32>(0.0);
    if glen > 1e-4 {
        let n = grad / glen;
        vort_force = vec2<f32>(n.y * cur.z, -n.x * cur.z) * (vort_eps * min(params.corner_cell.z, 0.22));
    }

    // Clamp backtrace inside the current toroidal window (1 cell margin).
    let flow_speed = max(params.flow_meta.x, 0.1);
    let pos_cells = vec2<f32>(wc) + vec2<f32>(0.5, 0.5) - cur.xy * (dt * inv_cell * flow_speed);
    let min_c = vec2<f32>(params.window_cells.zw) + vec2<f32>(1.0, 1.0);
    let max_c = vec2<f32>(params.window_cells.zw + vec2<i32>(SIM_N - 1, SIM_N - 1));
    let clamped = clamp(pos_cells, min_c, max_c);

    var vel = sample_torus(src_a, clamped).xy + vort_force * dt;
    vel *= exp(-visc * dt);
    let speed = length(vel);
    if speed > MAX_SPEED {
        vel = vel * (MAX_SPEED / speed);
    }
    // Preserve outward divergence source `.w` into the divergence pass.
    textureStore(dst, tid, vec4<f32>(vel, cur.z, cur.w));
}

// Pass 5: Compute velocity divergence with solid wall reflection, subtract outward divergence
// source (`vel.w`, "clean air from above"), warm-start pressure, and cache `solid` in `.z`.
// src_a = vel_a, src_b = pressure_prev, dst = pressure_a
@compute @workgroup_size(8, 8, 1)
fn divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let wc = world_cell_of(tid);
    if solid_at_world_cell(wc) > 0.5 {
        textureStore(dst, tid, vec4<f32>(0.0, 0.0, 1.0, 0.0));
        return;
    }

    let c_full = textureLoad(src_a, tid, 0);
    let c = c_full.xy;
    let source_div = c_full.w;
    let tl = wrap_sim(tid - vec2<i32>(1, 0));
    let tr = wrap_sim(tid + vec2<i32>(1, 0));
    let td = wrap_sim(tid - vec2<i32>(0, 1));
    let tu = wrap_sim(tid + vec2<i32>(0, 1));

    let vl = select(textureLoad(src_a, tl, 0).x, -c.x, is_solid_tid(tl));
    let vr = select(textureLoad(src_a, tr, 0).x, -c.x, is_solid_tid(tr));
    let vd = select(textureLoad(src_a, td, 0).y, -c.y, is_solid_tid(td));
    let vu = select(textureLoad(src_a, tu, 0).y, -c.y, is_solid_tid(tu));

    let div = 0.5 * params.corner_cell.w * ((vr - vl) + (vu - vd)) - source_div;
    let warm_p = select(textureLoad(src_b, tid, 0).x * 0.85, 0.0, is_newly_exposed(wc));
    textureStore(dst, tid, vec4<f32>(warm_p, div, 0.0, 0.0));
}

// Pass 6: One Jacobi pressure solve iteration with Neumann solid boundary conditions (solid cached in .z).
// src_a = pressure_in (x = pressure, y = divergence, z = solid), dst = pressure_out
@compute @workgroup_size(8, 8, 1)
fn pressure(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let cur = textureLoad(src_a, tid, 0);
    if cur.z > 0.5 {
        textureStore(dst, tid, vec4<f32>(0.0, 0.0, 1.0, 0.0));
        return;
    }

    let tl = wrap_sim(tid - vec2<i32>(1, 0));
    let tr = wrap_sim(tid + vec2<i32>(1, 0));
    let td = wrap_sim(tid - vec2<i32>(0, 1));
    let tu = wrap_sim(tid + vec2<i32>(0, 1));

    let sl = textureLoad(src_a, tl, 0);
    let sr = textureLoad(src_a, tr, 0);
    let sd = textureLoad(src_a, td, 0);
    let su = textureLoad(src_a, tu, 0);

    let pl = select(sl.x, cur.x, sl.z > 0.5);
    let pr = select(sr.x, cur.x, sr.z > 0.5);
    let pd = select(sd.x, cur.x, sd.z > 0.5);
    let pu = select(su.x, cur.x, su.z > 0.5);

    let cell2 = params.corner_cell.z * params.corner_cell.z;
    let p_next = (pl + pr + pd + pu - cur.y * cell2) * 0.25;
    textureStore(dst, tid, vec4<f32>(p_next, cur.y, 0.0, 0.0));
}

// Pass 7: Subtract pressure gradient from velocity -> divergence-free swirling velocity field.
// src_a = vel_a, src_b = pressure_cur (x = pressure, z = solid), dst = vel_b
@compute @workgroup_size(8, 8, 1)
fn project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let pc_data = textureLoad(src_b, tid, 0);
    if pc_data.z > 0.5 {
        textureStore(dst, tid, vec4<f32>(0.0));
        return;
    }

    let cur_v = textureLoad(src_a, tid, 0);
    let pc = pc_data.x;

    let tl = wrap_sim(tid - vec2<i32>(1, 0));
    let tr = wrap_sim(tid + vec2<i32>(1, 0));
    let td = wrap_sim(tid - vec2<i32>(0, 1));
    let tu = wrap_sim(tid + vec2<i32>(0, 1));

    let sl = textureLoad(src_b, tl, 0);
    let sr = textureLoad(src_b, tr, 0);
    let sd = textureLoad(src_b, td, 0);
    let su = textureLoad(src_b, tu, 0);

    let pl = select(sl.x, pc, sl.z > 0.5);
    let pr = select(sr.x, pc, sr.z > 0.5);
    let pd = select(sd.x, pc, sd.z > 0.5);
    let pu = select(su.x, pc, su.z > 0.5);

    var vel = cur_v.xy - 0.5 * params.corner_cell.w * vec2<f32>(pr - pl, pu - pd);
    let speed = length(vel);
    if speed > MAX_SPEED {
        vel = vel * (MAX_SPEED / speed);
    }
    textureStore(dst, tid, vec4<f32>(vel, cur_v.z, 0.0));
}

// Pass 8: Semi-Lagrangian density & swirl advection + smooth ambient refill -> output_field.
// src_a = dens_tmp, src_b = vel_b (projected), dst = output_field
@compute @workgroup_size(8, 8, 1)
fn advect_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = vec2<i32>(gid.xy);
    if tid.x >= SIM_N || tid.y >= SIM_N {
        return;
    }
    let wc = world_cell_of(tid);
    if solid_at_world_cell(wc) > 0.5 {
        let nd = neumann_solid_density(src_a, tid);
        textureStore(dst, tid, vec4<f32>(nd.x, 0.0, 0.0, nd.y));
        return;
    }

    let dt = params.sim_dt.x;
    let refill_s = max(params.sim_dt.w, 0.25);
    let inv_cell = params.corner_cell.w;

    let vel_data = textureLoad(src_b, tid, 0);
    let vel = vel_data.xy;

    let flow_speed = max(params.flow_meta.x, 0.1);
    let pos_cells = vec2<f32>(wc) + vec2<f32>(0.5, 0.5) - vel * (dt * inv_cell * flow_speed);
    let min_c = vec2<f32>(params.window_cells.zw) + vec2<f32>(1.0, 1.0);
    let max_c = vec2<f32>(params.window_cells.zw + vec2<i32>(SIM_N - 1, SIM_N - 1));
    let clamped = clamp(pos_cells, min_c, max_c);

    // Clamped 16-tap bicubic (Catmull-Rom) advection keeps parted wakes and marshmallow rims crisp.
    let adv = sample_torus_bicubic(src_a, clamped);
    var dens = adv.r;
    var swirl = adv.a;

    // Smooth relaxation back to ambient density 1.0 so parted mist rolls back in naturally.
    let refill = 1.0 - exp(-dt / refill_s);
    dens = mix(dens, 1.0, refill);
    // Boost swirl glow slightly where curl is active so persistent vortices catch light.
    let curl_boost = clamp(abs(vel_data.z) * 0.06, 0.0, 0.85);
    swirl = max(swirl * exp(-dt * 1.15), curl_boost);
    dens = clamp(dens, 0.0, 1.5);

    textureStore(dst, tid, vec4<f32>(dens, vel.x, vel.y, swirl));
}
