# Interactive ground fog: fluid-deformed low mist

Local, reactive ground-hugging mist around the player: walking, rolling, and swinging a sword push, part, and swirl the fog into rolling eddies before it slowly drifts back in. Presentation only (net-ready: never feeds gameplay).

Off in the game (`ground_fog.enabled = false`) until the owner passes its look and its cost. Crates: `ol_ground_fog` (Bevy-free core), `ol_ground_fog_bevy` (GPU fluid solver and layered deformed mesh renderer).

## Owner

2027-01-01: "the 'ground fog effect' of Ocarina of Time remake is all the rage ( https://www.youtube.com/watch?v=iYIrg6ML2a8 ). check if someone has already implemented it in Bevy and if there is already an open source version we could reuse. iirc it's not fog per se but a mesh deformed by a fast fluid sim. the end result I'm expecting : a visual test scene with by character in it (with a sword), some lights, so I can test it and check the performances."

Approved choices (2027-01-01):
- **Mesh layering (updated after 1st live look 2027-01-01, matching AtSaturn `iYIrg6ML2a8`):** first look showed discrete stacked horizontal polygon sheets (`4×` overdraw) were clearly visible and slow. Replaced with **one single deformed top-surface mesh** (`64×64` quads, `1×` overdraw, `1×` PBR lighting per pixel) with **per-pixel IGN-jittered raymarching** from the deformed surface down to `min(scene_depth, ground_y)` (`ground_fog.layers` = `1..12` steps, default `6`), three scrolling periodic noise frequencies, bottom-thick / top-thin shaping, and crisp white-on-top / dark-at-bottom vertical self-shadowing.
- **Test scene:** twilight/night **open courtyard** with dark ground, warm lanterns and coloured ground lights, pillars, low walls, a ramp, stairs, a wandering NPC, and the player starting in third person with a sword (`level-ground-fog`).

## Industry comparison

Sources opened:
- Mark Harris, *Fast Fluid Dynamics Simulation on the GPU*, GPU Gems Ch. 38 (based on Jos Stam, *Stable Fluids*, SIGGRAPH 1999 / GDC 2003): https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-38-fast-fluid-dynamics-simulation-gpu
- AtSaturn, *How I Made Ocarina of Time-ish Ground Fog in Godot* (Godot 4, CC0 asset): https://www.youtube.com/watch?v=iYIrg6ML2a8
- Wojciech Cichoń (`SunneV`), *Eteru-ThreeJS-VFX* (Apache-2.0 WebGL port of Atelier Eteru's `AetherField` reactive ground mist): https://github.com/SunneV/Eteru-ThreeJS-VFX
- Paweł Jarosz, *zelda-fog-defold* (open-source Defold recreation of Ocarina of Time ground mist): https://github.com/paweljarosz/zelda-fog-defold

| Aspect | AtSaturn (Godot 4) | SunneV `Eteru-ThreeJS-VFX` | Stam / Harris GPU Gems Ch. 38 | Ours (`ol_ground_fog`) |
|---|---|---|---|---|
| Fluid solver | 2D grid fluid / trail advection | Multi-layer 2D GPU fluid atlas (`RGBA16F`) with SDF obstacles | 2D incompressible Eulerian Navier-Stokes: advect, forces, vorticity confinement, divergence, Jacobi pressure, gradient subtract | 2D toroidal world-anchored Stable Fluids compute pipeline (`256²` `Rgba16Float`): splat + scroll, vorticity confinement, velocity advect, divergence + Jacobi pressure, gradient subtract, density advect + refill |
| Geometry | Ground-projected mesh via raycasts | Layered volume slices | 2D density field | Subdivided ground-hugging mesh with 1-6 stacked shell layers deformed vertically by fluid density + rolling FBM noise |
| Terrain & obstacles | Raycasts follow ramps/ledges; no-fog areas | Per-tick SDF obstacle reflection | Boundary mask | Toroidal `64²` height + solid obstacle map sampled incrementally via `GroundProbe`; ramps/stairs lift the mesh, walls/pillars act as no-slip fluid obstacles |
| Interaction | Moving colliders leave trails/swirls | Footsteps, dashes, sword swings drag vortices | Force & dye splats | Moving characters (`Mover` / `CharacterCapsule`) push wakes; `BladeSwept` sword arcs inject directional velocity streaks + clearings |
| Shading & lighting | Custom shader with soft depth fade & FBM drift | Density + impact glow | Dye render | Bevy `apply_pbr_lighting` (sun/moon cascades, clustered point lights, ambient, env map) + soft `prepass_depth` fade + `TranslucentFog` |

## Reuse check (2027-01-01)

- **Bevy 0.20 built-in:** `DistanceFog` is distance-only; `VolumetricFog` / `FogVolume` raymarches static boxes without fluid interaction or terrain conformance (already rejected in `weather/fog.md`).
- **`narasan49/bevy_eulerian_fluid` (MIT/Apache-2.0):** GPU 2D Eulerian Navier-Stokes plugin (`v0.4`), but targets **Bevy 0.18** and couples to `avian2d`, with no 3D deformed mesh, floating-origin toroidal scrolling, terrain conformance, or lighting. Cannot be dropped into Bevy 0.20 + `rapier3d` + `big_space`.
- **`pleahmacaka/bevy-fluid` (MIT, Bevy 0.20):** 3D particle-on-grid (FLIP/MAC) liquid & gas solver (`48³` `LiquidDomain` + Avian). Overkill and wrong geometry for wide (`32 m`) ground-hugging mist.
- **`Atelier Eteru` / `AetherField` (Bevy 0.20):** closed-source game; only its Three.js/WebGL port (`SunneV/Eteru-ThreeJS-VFX`, Apache-2.0) is public.
- **AtSaturn's Godot Fog (CC0) & `paweljarosz/zelda-fog-defold`:** Godot/Defold shaders, not Rust/Bevy; used as design references for mesh deformation, depth fade, and interaction feel.
- **Openlands own systems reused:** toroidal compute pass structure and GPU pass diagnostics (`ol_surface_bevy/src/trail.rs`), translucent PBR + `prepass_depth` + `TranslucentFog` material pattern (`ol_surface_bevy/src/kickup.wesl`), `BladeSwept` sword swing rays (`ol_combat_bevy/src/swing_path.rs`), `GroundProbe` on `Physics` (`ol_physics_bevy`), and greybox test levels (`ol_level`).

Conclusion: build natively as `ol_ground_fog` + `ol_ground_fog_bevy` with zero new third-party dependencies.

## Design

### Coordinate space & toroidal window

A square window of side `ground_fog.range_m` (default `32 m`) tracks the active camera in world space (`ol_coords::WorldPos`, invariant to `big_space` floating-origin shifts). The coarse `128²` heightmap covers `2 × range_m` (`64×64 m` at `0.5 m`/cell) so stairs, ramps, and raised terraces across a courtyard always have exact ground elevation, while the `128²` fluid simulation (`0.25 m`/texel over `range_m`) locks dead-centre inside it on exact coarse cell boundaries (`sim_min_cell = (height_min_cell + 32) * 2`). Every mesh vertex stays bolted to exact fixed world `(X, Z)` coordinates as the player walks — zero vertex swimming and zero height/fluid drift. World noise coordinates wrap modulo `256 m` using an exact periodic unimodular FBM lattice so crossings are 100% seamless.

### Ground height & obstacle map (`128²` toroidal `Rgba16Float`)

A coarse `128²` toroidal map covers `2 × range_m` (`64×64 m` at `0.5 m`/cell). On first frame or whenever the window moves by a coarse cell, only newly revealed cells cast downward probes via `GroundProbe`, and `filter_height_field` runs a fast spatial filter:
- **Walkable reachability (BFS):** floods from floor seeds near `ref_y` across 4-neighbors differing by ≤ `0.42 m` (~40° slope). Continuous ramps, stairs, and connected terraces stay walkable; pillars, pedestals, obelisks, walls, and lamppost ledges are automatically marked `solid = 1.0`.
- **Isolated spike rejection & inpainting:** flattens any 1-cell protrusion higher than ≥ 3 cardinal neighbors and inpaints every `solid` cell's `ground_y` from surrounding walkable floor height (no spikes on pillars, no pits on terraces), followed by a 1-pass bilateral walkable smooth.
Standing still performs zero CPU probes.

### 2D GPU Fluid Simulation (`128²` `Rgba16Float`, compute passes)

Runs in `RenderGraph` (`RenderGraphSystems::Render`, before `camera_driver`) only when `ground_fog.enabled` is true. Wrapped in a GPU diagnostic span `ground_fog_sim`. Uses one persistent uniform buffer (`queue.write_buffer`) and cached `BindGroup`s keyed by `(field_view_id, height_view_id)` — zero per-frame GPU buffer or bind-group allocations.

Textures (each `128×128` `Rgba16Float`, 128 KB — L2-resident, toroidal repeat):
- `vel[0..2]`: `xy` = horizontal velocity (m/s), `z` = curl (vorticity), `w` = unused
- `pressure[0..2]`: `x` = pressure, `y` = velocity divergence, `z` = cached `solid` flag (eliminates `height_solid` fetches inside Jacobi & project), `w` = unused
- `dens_tmp` + `output_field` (`Handle<Image>` bound by `GroundFogMaterial`):
  - `R` = fog density / thickness (`0..1.5`, ambient `1.0`)
  - `G` = horizontal velocity X (m/s)
  - `B` = horizontal velocity Z (m/s)
  - `A` = swirl / agitation energy (`0..1`, boosts wispy lift & rim glow on fresh sword slashes and vortices)

Per-frame passes (8×8 workgroups, 16×16 = 256 groups):
1. **Border & Splat (`splat_vel`, `splat_dens`)**: clears newly exposed toroidal cells; applies gentle ambient wind drift; splats up to 32 world-space impulses (moving body capsules locally drag and partially thin a tight leg-width wake with floor-bounded clearing so tall mist never collapses to zero; `BladeSwept` sword segments inject high-velocity directional streaks, deep crisp clearing, and swirl energy); writes an **outward divergence source** ("clean air from above") into `vel.w`; zeroes velocity inside `solid` obstacle cells while preserving a zero-gradient Neumann boundary condition on density so mist hugs pillars and walls without carving empty moats.
2. **Curl (`curl`)**: computes scalar vorticity `dvz/dx - dvx/dz` into `vel.z` while preserving `vel.w`.
3. **Vorticity & Advect Velocity (`advect_vel`)**: adds vorticity confinement force `eps * (N × curl)` (creates crisp rolling eddies), semi-Lagrangian backtraces velocity, applies viscous damping, and enforces zero velocity inside `solid` obstacles.
4. **Divergence (`divergence`)**: computes `0.5 * (vx_r - vx_l + vz_u - vz_d) - source_div` (subtracting the positive outward divergence source creates a high-pressure dome that genuinely pushes fog outward instead of pulling air back in) with zero-normal-velocity wall reflection at `solid` neighbors and caches `solid` in `pressure.z`.
5. **Pressure Jacobi (`pressure`)** × `ground_fog.pressure_iters` (default `8`, live tunable 2..=32): solves Poisson pressure equation with Neumann boundary conditions reading cached `solid` from `.z`.
6. **Project (`project`)**: subtracts pressure gradient from velocity so flow parts and curls cleanly around characters, blades, and pillars.
7. **Advect Density & Refill (`advect_density`)**: **clamped 16-tap Catmull-Rom bicubic advection** (clamped to the local 4-tap min/max for zero ringing and unconditional stability) keeps parted wakes and marshmallow edges crisp, relaxes density back toward ambient `1.0` over `ground_fog.refill_s`, decays agitation energy, and writes the final `(density, vx, vz, swirl)` directly into `output_field`.

### Single Deformed Volumetric Raymarch Mesh Renderer (`GroundFogMaterial`)

- One static GPU mesh (`92×92` quads = 16,928 triangles, `1×` overdraw: `64×64` core at `0.5 m` spacing, medium `1–2 m` world-locked rings across the `64 m` heightmap, and far ambient fade skirt out to `80 m` radius).
- Placed in `Transparent3d` (`AlphaMode::Blend`, `enable_prepass() -> false`, `enable_shadows() -> false`, `NotShadowCaster`, `NoFrustumCulling`, `DrawBand::Overlay { order: -4 }` so it draws after opaque/water/sky and before rain/kickup).
- **Vertex shader**: positions each world-locked vertex at `ground_y + thickness` where fluid density, three scrolling periodic noise frequencies, and swirl lift crests high and carve parted wakes down into sculptural troughs.
- **Fragment shader**:
  - Computes exact ray path length through the fog column `min(t_floor, t_scene)` via `prepass_depth` (with sky guard and camera-inside-fog support) plus soft contact fade (`ground_fog.soft_depth_m`).
  - Marches `ground_fog.layers` (`1..12`, default `6`) **IGN-jittered** front-to-back Beer-Lambert volumetric steps from the mesh surface down to `min(scene_depth, ground_y)` with early exit at `T < 0.02` — true 3D volumetric depth and zero stacked-card seams.
  - **Bottom-thick / top-thin & white-on-top / dark-at-bottom**: denser rolling base near the floor, wispy sculpted tendrils near the top, with overhead Beer-Lambert self-shadowing blending from a deep moody shadowed cool-slate base (`~0.25×`) up to crisp luminous misty white crests (`~1.38×`).
  - **Lighting (once per pixel)**: calls Bevy's `apply_pbr_lighting` once with a sculptural 3D billow normal from the fluid density gradient so overhead sun/moonlight brightens crests while warm lanterns and coloured ground lights glow richly through the mist.
  - **Atmospheric fog**: calls `ol_render_order_bevy::translucent_fog::{view_fog, view_fog_apply}` per `render-order.md` Rule 1.

### Tunables (`ground_fog.*`)

All declared in `ol_ground_fog`, registered by `GroundFogPlugin`, and listed in `mw_devtools_bevy`'s `CATALOG`:
- `ground_fog.enabled` (`bool`, default `false`, `FeatureSwitch` with `Cost::Gpu("ground_fog_sim")`)
- `ground_fog.layers` (`int`, `6`, range `1..=12`)
- `ground_fog.height_m` (`float`, `1.10 m`, range `0.15..=3.0`)
- `ground_fog.density` (`float`, `0.78`, range `0.05..=2.0`)
- `ground_fog.relief` (`float`, `0.65`, range `0.0..=1.0`)
- `ground_fog.relief_scale` (`float`, `1.80`, range `0.25..=3.0`)
- `ground_fog.patchiness` (`float`, `0.40`, range `0.0..=1.0`)
- `ground_fog.patch_scale` (`float`, `1.05`, range `0.25..=3.0`)
- `ground_fog.vorticity` (`float`, `18.5`, range `0.0..=25.0`)
- `ground_fog.refill_s` (`float`, `3.2 s`, range `0.5..=20.0`)
- `ground_fog.viscosity` (`float`, `0.45`, range `0.0..=4.0`)
- `ground_fog.flow_speed` (`float`, `3.0`, range `0.2..=4.0`)
- `ground_fog.blade_push` (`float`, `2.1`, range `0.0..=5.0`)
- `ground_fog.body_push` (`float`, `2.1`, range `0.0..=4.0`)
- `ground_fog.light_scatter` (`float`, `1.6`, range `0.0..=4.0`)
- `ground_fog.pressure_iters` (`int`, `8`, range `2..=32`)
- `ground_fog.range_m` (`float`, `32.0 m`, range `12.0..=64.0`)
- `ground_fog.soft_depth_m` (`float`, `0.50 m`, range `0.05..=1.5`)

### Performance budget (target, 1440p, RTX 4060 Laptop)

- `ground_fog_sim` (`128²`, 8 Jacobi iterations, cached bind groups): target ≤ `0.08 ms` GPU.
- `ground_fog_draw` (1 deformed mesh, 4-step parallax, 1× PBR lighting + depth fade): target ≤ `0.25 ms` GPU.
- Total: ≤ `0.35 ms` GPU at default settings, `0.00 ms` when `ground_fog.enabled = false`.

## Test scene (`level-ground-fog`)

- `scrib/base/levels/ground-fog.ron` + `ground-fog.kit.ron` + `scenes.ron` entry `level-ground-fog` (starts in third-person player mode with `iron longsword` held; `F` to draw, LMB/R to slash, `Shift` to roll).
- Twilight/night open courtyard (`hour: 21.5`, clear): dark stone ground (`48×48 m`), colonnade pillars, low walls, a ramp, stairs, warm street lamps + coloured low point lights (warm amber, cool cyan, emerald, violet) near ground height, and a wandering NPC walking a continuous loop through the mist.
- Kit panel (`Insert`): toggle on/off, camera switcher (player/overview/lights), time-of-day buttons (twilight / midnight / dawn / noon), and sliders for layers (1-6), height, density, swirl, refill time, blade push, light scatter, and pressure iterations.
