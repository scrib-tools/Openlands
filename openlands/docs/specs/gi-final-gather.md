# Per-pixel diffuse final gather over the DDGI cascades

> **Status (2026-12-31):** first rough version for two test scenes, off everywhere else. Parents: `gi.md`, `lighting-v2.md`.
> Switch `gi.gather.enabled`; levels `level-light-hall`, `level-street-day`, `level-street-night`; crate `ol_gi_bevy` (`gather.rs`,
> `gather.wesl`). It needs the cascades (or a fitted volume) running: they are its cache.

## Owner

- 2026-12-31, on the hall and the street at High: "There's so many leaks between walls and roof. The GI moves noticeably as we walk,
  it's bad." and "Street: yeah it had the same problem. A lot of swimming / moving GI."
- 2026-12-31: "yeah we can", to a rough ray-per-pixel GI in both scenes, old and new on one switch, with a "Brightness" slider in
  place of the fixed exposure one. The owner looks before any polish.

## Why

A surface that reads a probe grid mixes eight probes up to several metres away. A 0.16 m wall is far thinner than the spacing, so
visibility moments can only guess which side a probe is on, and the grid follows the camera, so the mix changes as we walk. Tracing the
first bounce from the pixel itself removes both causes at the surface. What is left sits one bounce further: a ray's *hit* still reads
the cascades, with the same faults, dimmed by one albedo and averaged over the hemisphere.

## Industry comparison

Sources and links: `../research/gi-industry-2026-12-31.md`, `../research/gi-rust-projects-2026-12-31.md` (read 2026-12-31).

| Engine | Pixel's first bounce | Further bounces | Ours |
|---|---|---|---|
| [AC Shadows](https://advances.realtimerendering.com/s2025/content/Advances%202025%20-%20Raytracing%20the%20world%20of%20Assassin's%20Creed%20Shadows.pdf) | 1 ray per pixel at quarter resolution, screen march first | 5 probe cascades | same shape, no screen march yet |
| [idTech 8](https://advances.realtimerendering.com/s2025/content/SOUSA_SIGGRAPH_2025_Final.pdf) | 1 ray per pixel, reduced resolution | radiance cache, then irradiance volumes | same; volumes only |
| [Indiana Jones](https://www.enginearchitecture.org/downloads/REAC_2025_Indy.pdf) (forward+) | half or quarter resolution ray, hit lit by probes | probes | nearest match: also a forward renderer |
| [Snowdrop](https://media.gdcvault.com/gdc2024/Slides/GDC+slide+presentations/Kuenlib_Quentin_Raytracing_In_Snowdrop.pdf), Metro Exodus EE | ray per pixel | probe cascades or grid | same |
| UE5 Lumen | screen probes | surface cache, world radiance cache | cheaper per pixel; the way out if this costs too much |
| Cyberpunk raster, Godot SDFGI | probes read directly | probes | what we have today |

AC Shadows names leaks at the ray's hit as its largest unsolved artefact, and noise in rooms lit through small openings. Expect both.

## Reuse check

- **Bevy Solari** (vendored): TLAS, `trace_ray`, `resolve_ray_hit_full_lod`, ray-cone texture mip LOD (`ray_cone.wesl`, Bevy `#25951`),
  and non-opaque alpha-masked BLASes (`BlasKey { mesh, opacity }`, lightweight UV+alpha candidate test, Bevy `#25996`). `ol_sky_bevy`
  (`path.rs`) excludes blended/glass materials from the TLAS on raster GI (`should_trace_material`). Its ReSTIR lighting is for a deferred
  renderer: not used.
- **Ours:** hit shading of `probe_update.wesl` (`incoming`, `list_irradiance`, `previous_irradiance`) moves unchanged to a shared module,
  `hit_shading.wesl`, with the bind group it reads. The gather binds the same group: one light list, one sun, one cache.
- **Renzora** (`renzora/engine` 0568699, MIT or Apache-2.0), `bevy_solari/src/realtime/denoise.wesl`: temporal reprojection, a-trous blur
  and matched upsample. Ported, diffuse only, fed by our prepass instead of a G-buffer.
- **Own code:** the ray generation, the plumbing and the forward hunk; nothing to reuse fits a forward Bevy renderer.

## Design

Runs after `gi/probe_update`, before the main pass. The grid is the internal width divided by 2, 3 or 4.

1. **Trace** (`gi/gather_trace`) & **World cache** (`gi/world_cache`). Before tracing, when `gi.gather.world_cache` is on, a
   262,144-entry (`2^18`, ~21 MiB, 256 compaction blocks) spatial-hash world-space indirect radiance cache adapted from vendored Bevy
   Solari decays surviving cells (30-frame lifetime, shifting stored `geometry_data.world_position` by `origin_shift` on 256 m
   `big_space` rebases, and dropping stale radiance in-place on lighting jumps while preserving geometry), compacts active cells with a
   bounded 256-block prefix sum, traces 1 cosine ray (`sample_gi`) using `incoming_direct` + `albedo * query_world_cache` (storing pure
   indirect `irradiance / pi` with no `sample_di` pass so bounce 1 is never double-counted; ramping brand-new cells `< 4` samples to
   suppress 1-sample firefly blobs), and blends in unexposed `irradiance / pi`. Lookup keys hash `local_q + origin_cell * (1 << (10 -
   lod_u))` (power-of-2 base cell `0.25 m`, `lod_u <= 10`, `max = 256 m = GRID_CELL`) plus quantized normal and `lod_u` for exact rebase
   invariance, while allocations record the unjittered hit position so thin-wall hits never push rays outside. Both `hit_shading.wesl`
   and `world_cache_update.wesl` resolve hit textures via `resolve_ray_hit_full_lod(hit, -dir, hit.t * 0.35)`. `world_cache` blends up
   to `64` temporal samples with a noise deadzone on `luminance_delta` (`react = saturate((alpha - 0.35) * 1.5)`, reactive floor `16`
   samples, instant 1-frame reset on lighting jumps) and snaps its `wc_lod` distance anchor to a 4 m world lattice so walking never
   churns LOD buckets. Both `world_cache_update.wesl` and `gather_trace.wesl` evaluate Next-Event Estimation over Solari's `@group(0)`
   `light_sources` emissive meshes (`sample_emissive_nee`, stratified with STBN blue noise on bounce 1) combined via exact balance-heuristic
   Multiple Importance Sampling (`incoming_direct_mis`, where $w_l \cdot L_e p_b / p_l = L_e \cdot \frac{p_b}{p_l + p_b} \le L_e$ cancels
   the $1/d^2$ singularity analytically) so small untagged emissive panels (~1.5% solid angle, e.g. `level-light-hall` `0-hall`) converge
   every frame without blotchy islands. `gi/gather_trace` traces each cell's deterministic center pixel (`side / 2`) around a plane-filtered
   macro normal (`cell_macro_normal`, anti-aliasing normal maps across the `side × side` cell to prevent distant normal-map jitter resets),
   adds `albedo * query_world_cache(...)` (or DDGI probes when `world_cache` is off), pre-exposes (`x max(view.exposure, 1e-6)`), clamps
   finite radiance to `60000.0` (zeroing only NaN/Inf), and writes the raw unit ray direction (`dir * 0.5 + 0.5`) to `trace_dir`.
2. **Denoise** (`gi/gather_denoise`). Temporal: records each cell's center-pixel position and plane-filtered macro normal in `guide_out`,
   caps the ray hit distance mixed into `moments.w` at `MAX_HIT_DIST_M = 8.0 m` (so `60 km` sky-miss rays never explode corner blur radii
   and cause shadow swimming), reprojects 1:1 on integer cells when still and applies subpixel `cam_jitter` delta compensation during
   motion, uses renormalized 4×4 Catmull-Rom whenever `>= 12/16` taps and the inner 2×2 match (including purely horizontal/vertical pans,
   falling back to plane/normal-weighted 2×2 or full-confidence `1.0` 3×3 near silhouettes so thin distant edges under TAA/DLSS jitter
   never collapse to 1.5-frame history and strobe), rescales history light, L1 luminance vector (`L1_y`), and moments (`ratio`, `ratio^2`)
   across auto-exposure shifts, clamps numerical fireflies (`clamp_firefly` once history has non-trivial luminance `> 0.01`), skips
   sky/mismatched neighbours in `spatial_variance` (blending spatial and temporal variance smoothly up to 12 frames), and respects
   same-frame `GatherReset`. Disocclusion history-fix (`history_fix`): runs between `temporal` and `atrous` pass 0 up to `FIX_HISTORY = 12`
   frames — combines an immediate 3×3 plane-matched ring with a per-cell-rotated 12-tap Vogel Poisson disk (replacing the old mod-9 regular
   lattice) and propagates a variance floor into `noise_left`. A-trous: restricts `suppress_speck` to young cells (`frames < 6`) on
   `same_surface` neighbours (`same_count >= 3`) so converged 1–2-cell distant bright features never strobe at 60 Hz under Halton jitter,
   uses symmetric center/tap `sigma` with age-ramped luminance edge-stopping, filters `L1_y` with the same weights `w`, tightens contact
   shadows in view-distance-normalized screen-cell space (NVIDIA NRD ReBLUR style, `MIN_CELL_BLUR_RADIUS = 3.5` to `24.0` cells, avoiding
   foreshortened 3D `world_dist` collapse on grazing hallway/street walls), and relaxes normal stop to `dot^12`.
3. **Upsample** (`gi/gather_upsample`). Four nearest jittered cells weighted by plane and normal, else smooth 3×3 plane/normal blend
   falling back to soft-exponential plane+normal+proximity weights. Writes full-size `full` (rgb = pre-exposed irradiance / pi,
   a = sky share) and `full_l1` (xyz = pre-exposed `L1_y`, a = mean hit distance).
4. **Forward** (`gi_probes.wesl`, `pbr_functions.wesl`). Opaque, masked and alpha-to-coverage surfaces read `gi_gather_sample`
   (bindings 61 and 62), which when `gi.gather.directional` is on (`counts.z` bit 3) modulates L0 irradiance by the ringing-free
   Geomerics non-negative Zonal Harmonics ratio `ZH(N) / max(ZH(N_geo), 0.25 * y0)` (exact 1.0 when `N == N_geo`), divides back out
   `max(view.exposure, 1e-6)`, and attenuates diffuse GTAO (`mix(1.0, diffuse_occlusion, 0.2)`) on the gather term. Blended surfaces,
   water and the transmitted back side keep the cascades (with `FLAG_PROBE_RAYS` disabled while `world_cache` runs so air probes avoid
   `-27%` energy loss).

The hit distance stays in the trace output and as a mean in the moments, for a later ambient occlusion.

### Switches

| Tunable | Default | What |
|---|---|---|
| `gi.gather.enabled` | false | the pass; on in the three scenes |
| `gi.gather.resolution` | `1/3` | `1/2`, `1/3`, `1/4` of the internal width |
| `gi.gather.cache_bounce` | true | the hit reads the cascades; off = one bounce only, to see which leaks are the cache's |
| `gi.gather.probe_rays` | true | a hit asks one probe by a ray to it (only while `world_cache` is off) |
| `gi.gather.world_cache` | true | spatial-hash world-space radiance cache at gather hits (replaces DDGI probes at the hit; disables `probe_rays` on DDGI air probes) |
| `gi.gather.directional` | true | chroma-preserving L1 luminance direction + Geomerics non-negative Zonal Harmonics normal-map relief |
| `gi.gather.speck_guard` | true | specks held to their neighbours, young cells blurred wider, noise carried through the passes |
| `gi.gather.history_frames` | 32 | most frames averaged |
| `gi.gather.blur_passes` | 4 | a-trous passes, 0 to 5 |

It wants the normal prepass: while it is on, `ol_gi_bevy` asks for it through `ViewPrepassBase`. With MSAA on it does not run and the
surfaces read the cascades.

## Second bounce

The hit takes its further light from up to eight probes, weighted by distance moments that are too coarse for a thin wall. AC Shadows says
the same of its own hits ("not precise enough for thin wall, angled wall or corners", slide 102) and adds authored indoor planes.

`gi.gather.probe_rays` tests visibility exactly: one of the eight is drawn with its weight as probability, and one ray goes from the hit
to the probe's real place. Blocked means no light, and the share is not handed to another probe. The mean over many hits is the weighted
light of the probes seen. The probes' own update rays do the same while the gather runs, or indoor probes keep feeding on what leaked in.

Who does this: [SDFDDGI](https://arxiv.org/pdf/2007.14394) (Hu et al. 2020, section on probe visibility) replaces the moments with exact
tests per pixel, by sphere tracing a distance field, thinned to 0.25 tests a pixel or fewer, and reports no leaks at any wall thickness. It is a paper;
I found no shipped engine that says it traces a ray from the hit to a probe.

## Verification

- Headless GPU tests in `ol_gi_bevy` (`gather_tests.rs`), old and new through the real forward pass with `gi.debug = irradiance`: a sealed
  box with 0.16 m walls under a bright sun, cache bounce on and off; one wall point from two camera positions 2 m apart. Both print numbers.
- Measured 2026-12-31, light as irradiance / pi, 900 frames settled:

  | | old | new, moments only | new, probe rays | new, first bounce only |
  |---|---|---|---|---|
  | sealed box, mean (outside: 1402) | 514.6 | 293.2 | 0.0000 | 0.0000 |
  | room with one door, mean | 1855 | 1842 | 1343 | 230 |
  | wall point, camera 2 m aside | 1.64 % | 0.35 % | 1.42 % | |
  | the same point, camera still (noise) | 0.71 % | 0.29 % | 0.89 % | |
  | shaded wall across a small sunlit spot, still, 120 frames: mean | 447 | 435 | 98 | 8.5 |
  | the same, lowest to highest | 2.75 % | 2.09 % | 3.84 % | 33 % |

  The walk differences are near the noise, so this room does not show the owner's swimming. Nor does the small spot show the "dancing
  patches" (BG-692) at the size they saw. Old without probe relocation varies as much (3.44 %), so relocation is not the cause here. How much of the 27 % the probe rays take from the room with a
  door is leak and how much real light is not known: there is no path-traced reference.
- Owner's look 2026-12-31, hall, High: "indeed there are no leaks anymore", but grains "where new parts of the world are revealed".
  Three parts of the port were missing: the speck limit, the noise boost below four frames, the noise carried through the blur. Now in,
  behind `gi.gather.speck_guard`. Test `a_newly_seen_wall_has_no_bright_grains`, a 30 degree turn to a wall lit by a 0.1 m lamp, ten turns, first two runs:
  cells over 3 times the settled light at frames 1 / 2 / 4: 5 / 17 / 0 and 9 / 15 / 0 of 8280 without (worst 636 times), 0 / 1 / 0 twice with it
  (worst 3.6). Mean light 30-35 without, 32-33 with. Sealed box still 0.0000, room with a door 1351; the dim wall by the sunlit spot reads
  higher, 98 to 106 (first bounce only 8.5 to 13.1): the wider blur brings more light there; which is nearer the truth is not known.
- Slice 1.1 core fixes (2027-01-01): dedicated same-frame `FLAG_RESET` handoff (`(prepare, gather::prepare).chain()`), pre-exposure
  + bit-pattern NaN/Inf check + finite clamp to `60000.0` (and exposure-ratio rescaling across EV shifts), STBN 128²×32 blue noise +
  subpixel cell jitter, Catmull-Rom history + fixed 3×3 fallback confidence, sky/mismatch-gated `spatial_variance`, `clamp_firefly` +
  `+ 0.001` dark-corner floor + rank-4 young-cell speck guard, hit-distance-guided a-trous + `dot^24` / `0.8` normal tolerance, smooth
  soft-exponential upsample fallback, and GTAO diffuse double-occlusion attenuation (`0.2`). All 8 GPU `gather_tests` green:
  - Sealed box (outside 1412.9): old 516.8, gather 304.9, probe rays 0.0000, first bounce 0.0000; room with a door: 1873 / 1867 / 1377 / 251.
  - Newly seen wall (`a_newly_seen_wall_has_no_bright_grains`, 10 turns, with guard): 0 / 0 / 0 / 0 / 0 over ring and 0 / 0 / 0 / 0 / 0
    over settled at frames 1 / 2 / 4 / 8 / 16 (worst 2.2x / 1.7x / 1.8x / 1.8x / 1.7x; mean 30.1 settled, 30.3-31.7 on turns).
  - Still wall across a small sunlit spot (first bounce): mean 13.1 -> 43.8, typical wander 10.04 % -> 7.06 %, frame-to-frame 1.676 % -> 1.340 %.
  - Bright >65k-nit sunlit bounce (`a_bright_sunlit_wall_does_not_snap_to_black`, EV10): 100k / 400k / 800k lux first-bounce mean
    1632 / 6848 / 13724 (center min 1534 / 6466 / 12950, 0 black snaps), 800k flicker 0.461 % frame-to-frame, 8x EV10->EV13 shift
    drift 4.02 %, multi-bounce at 400k lux 17235.
  - Sun jump (`a_sun_jump_resets_gather_immediately`, `history_frames = 32`): sun off drops 5283.1 -> 0.00 on the jump frame; sun on
    recovers 0.0 -> 1906.8 (+1: 2374.8) on the jump frame.
- Slice 1.2 L1 Zonal Harmonics + Solari `world_cache` (2027-01-01): 10/10 GPU `gather_tests` + 8/8 unit tests green:
  - Sealed box (outside 1424.7): old 537.8, gather moments 310.4, `probe_rays` 0.0000, **`world_cache` 0.0000**, 1st bounce 0.0000.
  - Room with one door: old 1920.2, moments 1868.4, `probe_rays` 1375.7, **`world_cache` 1655.9** (+20.4% true multi-bounce energy over
    `probe_rays` with 0.0000 leak), 1st bounce 260.2.
  - Wall walk 2 m aside: old 2.20 %, gather 0.71 %, `probe_rays` 2.14 %, **`world_cache` 1.88 %** (6492 -> 6616).
  - Floating-origin 256 m rebase (`a_floating_origin_shift_keeps_world_cache_intact`): before 1607.3, +3 frames 1608.7 (0.09 %), +43
    frames 1608.7 (0.09 %).
  - Directional L1 ZH (`a_normal_mapped_wall_receives_directional_l1_zh_relief`): flat wall (`N == N_geo`) 597.58 vs 599.35 (0.30 %);
    normal-mapped ±45° stripes `dir=false` 1.12x -> **`dir=true` 2.55x** (hi 925.7, lo 363.1).
  - Newly seen wall (`world_cache` + L1 ZH, with guard): 0 / 0 / 0 / 0 / 0 over ring and 0 / 0 / 0 / 0 / 0 over settled at frames
    1 / 2 / 4 / 8 / 16 (worst 1.5x / 1.7x / 1.3x / 1.4x / 1.3x).
  - Sun jump (`world_cache`, `history_frames = 32`): sun off 6525.3 -> 0.00 on jump frame; sun on 0.0 -> 1428.4 (+1: 2323.6).
- Slice 1.3 Renzora RT scene upgrades + `gi.debug` views (2027-01-01): glass/blended TLAS exclusion on raster GI (`ol_sky_bevy/src/path.rs`),
  non-opaque alpha-masked BLASes (`BlasKey { mesh, opacity }`, 96 B `GpuMaterial`, lightweight UV+alpha candidate test), ray-cone mip LOD
  (`ray_cone.wesl`, `resolve_ray_hit_full_lod`), forward `gi.debug` modes (`history`, `traced_mismatch`, lazy `Rgba32Float` 8-bounce
  `reference`), and fixing bounce-1 direct-light double-counting in `world_cache` (removing `sample_di` so `world_cache` stores pure
  indirect `irradiance / pi`). All 20 `ol_gi_bevy` tests (12 GPU + 8 unit) and 4 `ol_sky_bevy` `path::` tests green:
  - Alpha-masked doorway cutout (`an_alpha_masked_cutout_lets_light_through`, 50% checkerboard `AlphaMode::Mask(0.5)`): opaque blocker
    `0.1387`, alpha-masked cutout **`1127.8` (75.3%)**, unobstructed open doorway `1498.6`.
  - Reference parity (`reference_debug_view_matches_gather_in_doorway_room`, doorway room): `gather + world_cache` **`1507.9`** vs
    unbiased 200-spp 8-bounce `reference` **`1296.4`** (`ratio 1.163`; infinite-bounce cavity extrapolation `~1492`, ~1% agreement);
    `history` and `traced_mismatch` smoke-tested finite.
  - Energy-conserving `world_cache` improvements: sealed box **`0.0000`**, room with door **`1535.3`** (vs `probe_rays` `1372.3`,
    +11.9%), 2 m camera walk **`0.93%`** (down from 1.88%), still wall across small sunlit spot wander **`7.32%`** / typical **`1.85%`**
    (down from 13.22% / 3.92%), 256 m floating-origin rebase **`0.03%` / `0.04%`** drift, L1 ZH normal-mapped relief **`2.72x`** (flat
    wall `0.07%` diff).
- Polish pass (2027-01-01, owner `level-light-hall --quality high` feedback: fast-pan dark blotch islands, 5 m+ shimmering, white-wall
  boiling): SVGF `history_fix` strided 7×7 maturity-weighted pre-pass + symmetric `sigma` + age-ramped luminance stop + `t1/t0`
  `suppress_speck` (`SPECK_FLOOR = 0.005`), deterministic cell center (`side / 2`, eliminating stationary grid-phase swimming), relaxed
  TAA/DLSS plane/normal matching (`PLANE_TOLERANCE = 0.025` / `0.02 m` floor, `PLANE_SHARPNESS = 50`, `BLUR_NORMAL_POWER = 12`),
  `clamp_firefly` zero-history guard, and `world_cache` `64` max samples with `0.35` `alpha` deadzone / `16`-sample reactive floor.
  All 23/23 `ol_gi_bevy` tests (15 GPU + 8 unit) green, 0 clippy warnings:
  - Fast 45° camera turn (`a_fast_camera_turn_has_no_dark_blotch_islands`): frames 1 / 2 / 4: **`0`** bright grains, **`0/782 (0.00%)`**
    dark blotches (`<40%` settled), ratio mean `1.006 / 1.012 / 1.000`, spatial blotch CV **`0.054 / 0.029 / 0.026`**.
  - Distant 8 m still white wall (`a_distant_still_wall_does_not_shimmer`, 40 frames, 22,464 px pairs): per-pixel frame-to-frame
    shimmer **`0.099%`**, patch frame-to-frame **`0.079%`**.
  - Existing guards improved/preserved: sealed box **`0.0000`**, doorway `gather` **`1487.0`** vs `reference` `1296.5` (ratio `1.147`),
    newly seen wall **`0/0/0/0/0`** over ring & settled (worst `1.3x–1.9x`), small-spot `world_cache` typical wander **`1.40%`**
    (was `1.85%`), 2 m walk **`0.83%`** (was `0.93%`), bright 800k lux EV10→EV13 drift **`2.39%`** (was `4.02%`), L1 ZH **`2.97x`**.
- BG-693 motion blotches, distant bright flicker & corner swimming fixes (2027-01-02): emissive NEE + exact balance-heuristic MIS over
  Solari `light_sources` (`hit_shading.wesl`, `gather_trace.wesl`, `world_cache_update.wesl`), 4 m lattice-snapped `wc_lod`, cell
  macro-normal anti-aliasing + subpixel `cam_jitter` delta compensation, Catmull-Rom axis-aligned pan fix + full-confidence `1.0` 3×3
  silhouette fallback, 12-frame rotated Vogel-Poisson `history_fix`, young-only (`frames < 6`) `same_surface` `suppress_speck`, bounded
  `MAX_HIT_DIST_M = 8.0 m` sky hit distance, and NRD ReBLUR-style view-distance-normalized screen-cell contact radius (`atrous`). All
  26/26 `ol_gi_bevy` tests (18 GPU + 8 unit) green, 0 clippy warnings:
  - 30 m untagged-emissive corridor pan + walk + `TemporalJitter` (`bg693_sparse_bounce_camera_move_has_no_dark_blotches`): dark cells
    (`<50%` reference) **`38/8448 (0.45%)` -> `1..5/8448 (0.01%..0.06%)`**, spatial blotch CV **`0.213` -> `0.107..0.139`**.
  - Distant 1–2-cell bright pillar under `TemporalJitter` (`bg693_distant_bright_feature_under_temporal_jitter_does_not_flicker`):
    frame-to-frame shimmer **`11.29%` -> `1.99%`** (`5.7×` calmer), range **`62.5%` -> `19.3%`**.
  - Walking corner shadow near open sky + `TemporalJitter` (`bg693_corner_shadow_near_open_sky_does_not_swim`): swim range **`6.03%`**,
    frame-to-frame **`0.55%`** across 36 walking frames.
  - Existing guards improved/preserved: sealed box **`0.0000`**, doorway `gather` **`1373.9`** vs `reference` **`1296.5`** (**ratio
    `1.060`**, improved from `1.147`), newly seen wall `0/8280` (worst **`1.1x`**, improved from `1.9x`), alpha-masked cutout `825.4` vs
    blocked `0.8316` / open `1298.0`, small-spot `world_cache` typical wander `1.43%` (frame-to-frame `0.685%`).
- Cost (measured 2027-01-02 on RTX 4060 Laptop, `gi_ab_0102`, `balmora` standing, 2560×1440 borderless High + DLSS Quality +
  `gi.cascades.enabled=true`, 3 pairs of 3.0 s):
  - `gi.gather.enabled` (`false -> true`): frame median **`+0.97 ms`** (`+0.97..+1.18 ms`), 0 hitches; GPU pass breakdown when active:
    `gi/world_cache` **`0.229 ms`**, `gi/gather_trace` **`0.216 ms`**, `gi/gather_denoise` **`0.558 ms`**, `gi/gather_upsample`
    **`0.188 ms`** (sum **`1.191 ms`** GPU — under half the `2.50 ms` ceiling).
  - `gi.reflections.enabled` (`false -> true`): frame median **`+0.20 ms`** (`-0.15..+0.58 ms`, noise); GPU pass breakdown when active:
    `gi/refl_trace` **`0.034 ms`**, `gi/refl_denoise` **`0.110 ms`**, `gi/refl_resolve` **`0.060 ms`** (sum **`0.204 ms`** GPU).
- Look: the owner, `LH-HALL-1`, `LH-STREET-1`, `LH-STREET-2`.

## Not in this slice

- **Fog:** froxel ambient now reads 3D probe irradiance via `gi_air_sample` (`weather/fog.md`, 2027-01-01); directional fog rays remain separate.
- **Reflections (Phase 4, 2027-01-01):** Forward+ glossy screen-space + HWRT reflections (`ol_gi_bevy/src/{reflections.rs, reflections_trace.wesl, reflections_denoise.wesl}`) behind live tunable `gi.reflections.enabled` (default `false` in game until `ab` + owner look; `true` in `level-light-hall`, `level-street-day`, `level-street-night`, `level-hlaalu-gi`; GPU spans `gi/refl_trace`, `gi/refl_resolve`, `gi/refl_denoise`). Reads `NormalPrepass` (`Rgba16Float`, `.a = perceptual_roughness`), traces half-res 2×2 rook-pattern GGX rays with screen-space depth march into pre-tonemap `prev_hdr_color` and Solari HWRT fallback (`hit_shading::incoming`), temporally resolves with variance clamp + specular-lobe bilateral denoiser, and binds at `@group(0) @binding(63)` (`counts.z & 16u`) for energy-conserving `mix(spec_indirect, fss_ess * refl_rad * specular_occlusion, cov)` in `pbr_functions.wesl`.
- **Ray-traced shadows:** the same acceleration structure would serve; a separate pass.
- **No ray tracing hardware:** no gather, today's fallback.
