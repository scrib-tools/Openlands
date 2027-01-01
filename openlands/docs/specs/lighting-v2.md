# Lighting & Material Architecture Refactor v2 (Zero-Bake Unified Indirect Light)

Status: approved by owner 2026-12-29 (Option A: Zero-Bake Unified Runtime Cascaded DDGI; branch `refactor/lighting-v2`).
Audits: [Gemini audit](../../../docs/reviews/lighting-architecture-audit-2026-12-29-gemini.md), [Opus 5.6 audit](../../../docs/reviews/lighting-architecture-audit-2026-12-29-opus.md).
Related specs: [gi](gi.md), [shadows](shadows.md), [local-shadows](local-shadows.md), [exposure-tonemap](exposure-tonemap.md), [clouds-in-sky-light](clouds-in-sky-light.md).

## Goal

Replace the accumulated pile of disconnected lighting workarounds (2.5D outdoor `sky_visibility`, underside captures, water/translucent sky-visibility layers, `shade_bounce`, flat `CloudAmbient`, `TwilightHold`, sun-anchored exposure + `exposure.enclosed` camera raycasts, and superseded local-shadow v1/CW-4 code) with **one coherent, physically grounded lighting architecture** that treats exteriors, separate interiors, and seamless open-world buildings (`level-hlaalu-house`) identically — inside the High frame budget (≤ 16.7 ms median on RTX 4060 Laptop, 1440p DLSS Quality; 120 fps aim).

## Owner

2026-12-29:
- Audited lighting/material architecture after recurring quirks (blue terrain sheen `RO-16`, blue indoor shade `BG-675`, evening lamp jump `BG-684`/`BG-686`, pale blocks in `level-hlaalu-house`).
- Owner ("I'm asking for an entire refactor, yes." / "ok for A", 2026-12-29): chose **Option A** — zero-bake unified runtime cascaded 3D DDGI (hardware ray queries as High/Medium baseline; test thin-wall sealing on a synthetic closed box + `level-hlaalu-house` first), full refactor on `refactor/lighting-v2` (reverted uncommitted `gi.sky.floor_inside`).

## Industry Comparison

| Engine / Title | Technique | Indoor / Outdoor Continuity | Relevance to Openlands |
|---|---|---|---|
| **idTech 8** (*DOOM: The Dark Ages*, Sousa, [SIGGRAPH 2025](https://advances.realtimerendering.com/s2025/content/SOUSA_SIGGRAPH_2025_Final.pdf)) | One ray per pixel at reduced resolution, over cascaded real-time irradiance volumes; zero lightmap bake; ≥ 60 fps consoles | Single unified solver across open exteriors and enclosed interiors | Direct blueprint for Stage 3 |
| **Anvil** (*Assassin's Creed Shadows*, Conte & Leblanc, [SIGGRAPH 2025](https://advances.realtimerendering.com/s2025/content/Advances%202025%20-%20Raytracing%20the%20world%20of%20Assassin's%20Creed%20Shadows.pdf)) | 5 camera-following toroidal DDGI probe cascades (2–32 m), ~1 ms probe update on PS5/4070 + near-field pass | Fully dynamic ToD, weather, seasons, and seamless buildings | Direct blueprint for Stage 3 cascades + probe relocation |
| **DDGI / RTXGI** (Majercik et al. 2019, JCGT 8(2); [RTXGI docs](https://raw.githubusercontent.com/NVIDIAGameWorks/RTXGI-DDGI/main/docs/DDGIVolume.md)) | Octahedral irradiance + Chebyshev visibility moments + per-probe relocation & backface classification | Relocates probes out of thin walls, classifies inactive probes inside solids | Already implemented in `ol_gi`; adds relocation + toroidal cascades |
| **Unity HDRP** ([VolumetricCloudsSky](https://github.com/Unity-Technologies/Graphics)) & **UE5** (`SkyAtmosphere` + `SkyLight`) | Single sky cubemap (atmosphere + clouds) feeds all IBL diffuse/specular; zero flat cloud ambient | Eliminates double-counting between env map and flat ambient | Direct blueprint for Stage 4 sky fill |
| **Ghost of Tsushima** (Patry, [SIGGRAPH 2021](https://advances.realtimerendering.com/s2021/jpatry_advances2021/index.html)) & **UE5** | Standard histogram auto-exposure + bilateral-grid Local Exposure (~0.25 ms PS4) | Smooth doorway contrast without sun-anchored hacks or camera raycasts | Direct blueprint for Stage 4 exposure (`exposure-tonemap.md` Slice 3) |
| **Unity HDRP / Doom 2016 / HypeHype 2025** | Single 2D persistent cached static + live mover shadow atlas | Already matched by Openlands Local Shadows v2 + 2D Atlas | Keep v2/atlas; delete legacy v1 + CW-4 |
| **AMD Brixelizer GI-1.0** ([GPUOpen 2024](https://gpuopen.com/)) | Compute-only sparse distance fields feeding a world radiance cache | No RT cores required | Future tracer-swap option under the same probe grid for non-RT Low tier (not built now) |

## Reuse Check

- **Bevy 0.20:** Keep stock PBR, GPU light clustering, cascaded directional shadows, GTAO, atmosphere LUTs, and vendored pre-exposure (`#26210/#26211`). Keep `bevy_solari::scene::RaytracingScenePlugin` (BLAS/TLAS + `trace_ray` + `resolve_ray_hit_full`) on the forward raster path.
- **Ours (kept & extended):** `ol_gi` / `ol_gi_bevy` (DDGI core + compute update + `gi_probes.wesl`), `ol_sky_bevy::local_shadows` + vendored `point_shadow_atlas.rs`, `ol_atmos_bevy::env_clouds`, `ol_sky_bevy::exposure` + `ol_diag` telemetry.
- **No new crates required** unless separating shared indirect shader bindings makes the graph cleaner.

## Architecture: One World-Space Indirect Contract

Every surface, particle, water, terrain, and fog shader asks **one** world-space function (never camera raycasts or opaque-depth screen hacks):

```wgsl
struct IndirectSample {
    diffuse_irradiance: vec3<f32>, // irradiance / pi (Bevy env-map diffuse units)
    sky_visibility: f32,           // 0..1 share of upper hemisphere seeing sky (probe sky-hit fraction)
    specular_occlusion: f32,       // 0..1 cone/visibility occlusion for env-map specular
    indoors: f32,                  // 0..1 (1 - sky_visibility) for fog/exposure/audio
    valid: bool,                   // true when covered by a live GI probe volume/cascade
}
```

- **When covered by DDGI cascades (High/Medium on RT hardware):** `diffuse_irradiance` replaces env-map diffuse and flat ambient; `sky_visibility` (stored in the probe irradiance atlas alpha channel during `probe_update.wesl`!) drives specular occlusion, fog attenuation, and indoor adaptation naturally from the exact same rays already being traced — **zero extra rays, zero extra passes**.
- **Outside all cascades (far field) or on Low / non-RT:** Clean fallback to sky env map (with `sky_visibility = 1.0`, `diffuse_irradiance` from env map) + GTAO.

## Stages & Commit-Sized Slices

### Stage 1 — Safe Subtraction & Foundational Bug Fixes (No Visual Regression)
Goal: Remove ~3,000+ lines of dead/superseded code and fix two concrete bugs exposed by the audit.

- **Slice 1a — Separate shared helpers from `lamp_cache.rs` and delete local-shadow v1 + CW-4 cube cache:**
  - Move the shared types/helpers imported by `local_shadows.rs` (`cube_frusta_fov`, `shadowed_reach`, `tier_input`, `CarriedLight`, `LampCaptureWarmup`, `LampAdmission`, `LampFixture`, `LampShadowMobility`, `OriginShifts`, `Viewer`, `apply_lamp_bias`, etc.) into a clean small module (`ol_sky_bevy/src/lamp_common.rs`).
  - Delete local-shadow v1 (`lamp_cache.rs` v1 tracking/plan systems, `shadow.lamp.cache.enabled` v1 path, `shadow.lamp.v2` off-arm toggle -> v2 is the sole atlas driver, `shadow.lamp.batched_pass` cube-only path if unused).
  - Delete `vendor/bevy_pbr/src/render/point_shadow_cache.rs` (832 lines) and its hooks in `vendor/bevy_pbr/src/{lib.rs, render/light.rs}`, updating `openlands/vendor/README.md` and tunable catalog (`mw_devtools_bevy/src/perf/tunables.rs`, `mw_environment_bevy/src/shadow_tunables.rs`).
  - Keep stock Bevy cube path only when `shadow.lamp.atlas.enabled` is off (or Low where `count = 0`).
- **Slice 1b — Delete rejected sky-shadow arms + fix `shadow.sun.gate` + enable `GiPlugin` on outdoor starts:**
  - Remove rejected A/B arms `sky.aerial.shadow` (`aerial_shadow.rs` + `ATMOSPHERE_HEIGHT_SHADOW` vendor hunks) and `sky.shafts.enabled` (keep the A3 `aerial_view_key_lut` + `AtmosphereLightShafts` path that `sun_visibility` actively uses!).
  - Fix `ol_sky/src/sun_gate.rs` (and `ol_sky_bevy/src/sun_gate.rs`): **never** turn off sun shadow maps while direct sun illuminance > 0 (sun above horizon), preventing low dusk sun from leaking through walls of seamless interiors (`BG-686`). Keep gating for dim moonlight at night.
  - Fix `scrib/crates/mw_exterior_bevy/src/exterior.rs:600-604`: drop `&& options.worldspace != ext` so `GiPlugin` is registered on outdoor starts too (interiors entered through loading doors get GI, and Stage 3 exterior cascades can activate seamlessly).
  - *Review gate:* Independent Opus 5.6 review of Stage 1 diff + narrow tests + clippy.

### Stage 2 — Unified `indirect()` Shader Interface & Leak Fixes
Goal: Eliminate unoccluded ambient/sky leaks across all custom shaders and prepare one clean indirect-light call site.

- **Slice 2a — Central `indirect` helper in `bevy_pbr` + sky-hit visibility in DDGI irradiance alpha:**
  - In `ol_gi_bevy/src/probe_update.wesl`, accumulate the fraction of rays that hit the sky (`sky_vis` in `[0, 1]`) and store it in the `.a` channel of the `Rgba16Float` irradiance atlas (which is currently unused/1.0!).
  - In `vendor/bevy_pbr/src/render/gi_probes.wesl`, expose `gi_probe_sample(P, N, V) -> GiProbeSample { irradiance, sky_visibility, valid }` (sampling both `.rgb` and `.a` in the exact same texture fetch — zero extra bandwidth!).
  - In `vendor/bevy_pbr/src/render/pbr_functions.wesl`, route diffuse indirect, env-map specular occlusion, and flat ambient through one clean `resolve_indirect_lighting(...)` helper that uses `gi_probe_sample` when covered by probes, and falls back cleanly otherwise.
- **Slice 2b — Fix the 5 leaking shaders:**
  - NIF particles (`mw_assets/src/shaders/particles.wesl`), terrain sand (`ol_terrain_bevy/src/shaders/terrain.wesl`), shore foam (`ol_water_bevy/src/shaders/water_material.wesl`), water SSPR reflection subtraction (`water_material.wesl` — align subtracted sky term with actual applied sky term so `BG-279` cannot regress), and volumetric/analytic fog (`ol_atmos_bevy/src/shaders/fog_light.wesl` — read sky visibility / probe indoors factor so fog stops flooding closed seamless rooms!).
  - *Review gate:* Naga/WESL shader link & validate tests + headless tests + independent Opus 5.6 review.

### Stage 3 — Unified Zero-Bake Cascaded 3D DDGI (Exteriors + Seamless Interiors)
Goal: One dynamic 3D indirect-lighting solver everywhere, tested first on thin-wall synthetic rooms + `level-hlaalu-house`.

- **Slice 3a — Probe relocation, backface classification, and toroidal multi-cascade grid (`ol_gi` + `ol_gi_bevy` + `gi_probes.wesl`):**
  - Pure `ol_gi` module `cascades.rs`: 3–4 camera-following toroidal cascades (e.g. 16×8×16 probes at spacing `1.0 m`, `2.5 m`, `6.0 m`, `16.0 m` — 4 cascades covering ±128 m around the camera, 1 m resolution inside rooms/streets!). Toroidal integer scroll offsets preserve already-converged probes with zero reconvergence hitch on camera movement, and clear only newly scrolled slices.
  - DDGI probe relocation + backface classification (Majercik et al. 2019 / RTXGI): move probes caught inside walls/floors along the shortest backface hit; mark fully trapped probes inactive (`state` buffer, 16 B/probe). Reduces thin-wall leaks but cannot remove them: RTXGI still asks for walls as thick as the probe density allows (corrected 2026-12-31; surfaces get `gi-final-gather.md`).
  - Extend `GiProbeVolumeUniform` / `gi_probes.wesl` to support `MAX_GI_CASCADES = 4` (finest containing cascade wins with smooth border blend into the next cascade). Single stacked atlas texture (or 2D array) keeps bindings minimal (`bindings 39–42` unchanged!).
  - Live switch `gi.cascades.enabled` (default off until owner look) + tunables `gi.cascades.*`.
- **Slice 3b — Exterior RT scene coverage (`GpuBatchedMesh3d` + terrain RT proxies + BLAS build budget):**
  - Wire static scene batches (`ol_scene_bevy` / `GpuBatchedMesh3d`) into `bevy_solari`'s TLAS as RT instances (per-batch or per-cell mesh BLAS) and add coarse terrain RT proxy meshes (`ol_terrain_bevy`, centered around the camera covering the finest cascades) so outdoor probe rays hit real buildings, walls, floors, and terrain!
  - Add a per-frame BLAS build budget (`vendor/bevy_solari/src/scene/blas.rs`: e.g. `solari.blas.max_builds_per_frame` / time budget 1.5 ms) so streaming exterior cells never causes frame hitches.
  - Ensure exterior `ol_world_bevy::RayTracingVariants` covers streamed worldspaces when `gi.cascades.enabled` is active.
- **Slice 3c — Synthetic thin-wall lab (`level-gi-rooms`) & `level-hlaalu-house` live A/B:**
  - Dedicated synthetic level `scrib/base/levels/gi-rooms.ron` + scene `level-gi-rooms`: (1) sealed windowless box (0.15 m thin walls — must be completely dark inside from every camera angle, proving zero leaks), (2) windowed box (daylight gradient from window, warm wall bounce), (3) open overhang/eave, (4) two-story house with furniture under the upper floor.
  - Add live A/B toggle on `level-hlaalu-house` and `level-gi-rooms` comparing **Old (O1 heightmap `sky_visibility`)** vs. **New (Unified Cascaded DDGI)** in the same window.
  - Register visual checks in `scrib/docs/visual-checks/gi.md` + `visual-checks.md`.
  - *Review gate:* Headless & GPU-readback tests (closed box irradiance near zero, windowed room > closed box, toroidal scroll preserves probe identity, BLAS budget caps builds/frame) + independent Opus 5.6 review + **Owner Visual Sign-off**.

### Stage 4 — Single-Source Sky IBL, Clean Exposure & O1 Retirement
Goal: Eliminate competing fake ambient fills, eliminate sun-anchored exposure hacks, and retire the 2.5D O1 stack once Stage 3 passes owner look.

- **Slice 4a — Single-source sky IBL:**
  - Promote `sky.clouds.env.enabled` as the sole sky light source (marched clouds + atmosphere + night airglow/moon inside the sky cubemap).
  - Verify overcast/storm/twilight brightness in `light_budget_tests.rs` and GPU tests without flat `CloudAmbient` or `TwilightHold`.
  - Remove `CloudAmbient`, `TwilightHold`, and `DeckShare` / `thin_flat_light` (keeping a single clean night airglow / artistic floor inside the sky LUT, occluded by GI probes like the rest of the sky).
- **Slice 4b — Standard Histogram Auto-Exposure + Patry Bilateral Local Exposure:**
  - Implement Patry's bilateral-grid Local Exposure post-pass (`exposure-tonemap.md` Slice 3: 32×18×32 bilateral + 32×18 wide Gaussian log-luminance grid, highlight/shadow contrast, Gaussian base blend, ~0.25 ms target) behind live switch `exposure.local.enabled`. Both `local_exposure_grid.wesl` and `local_exposure_apply.wesl` bind `ViewUniform` and add `view.color_grading.exposure` to `log2(lum)` so raster (`pre_exposure = true`) and `--rt` (`pre_exposure = false`) center identically on `middle_grey`.
  - Calibrated `ExposureMode::Standard` compensation curve (`ol_sky/src/local_exposure.rs`: `[(-4, -2.60), (2, -2.20), (6, -1.50), (10, -0.45), (18, -0.15)]` relative to `log2(0.18)`), plus zero-raycast DDGI camera sky visibility (`ol_gi_bevy/src/camera_sky_vis.wesl`, `GiCameraSkyVis`) feeding `CameraSkyShare` before `SkySystems::Apply` (skipping the 16 physics raycasts in `mw_exterior_bevy/src/enclosure.rs` whenever exterior DDGI cascades run). Both `exposure.enclosed.enabled` and `exposure.local.enabled` stay off in the framework defaults until Gate 1's `ab` perf measurement and are turned on across Gate 1 test scenes in `scrib/base/scenes.ron`.
  - Register live A/B on `level-hlaalu-house` and `level-gi-rooms` (doorway looking out from dark room into bright street).
- **Slice 4c — Retire 2.5D O1 Stack (ONLY after owner passes Stage 3 + 4a/b looks and `ab` perf):**
  - Remove `sky_visibility.rs/.wesl` O1 heightmap march, `UndersideFrame`, `RefractivePlanes` sky march, `see-through-light` frustum volume (binding 59), and `shade_bounce` from `ol_surface_bevy` and `vendor/bevy_pbr`, reclaiming ~0.9+ ms GPU and trimming `vendor/bevy_pbr`.

## Verification & Budget Gates

- **Frame budget:** Stage 3 cascaded DDGI total GPU cost must sit **≤ 0.9 ms** on High (1440p DLSS Quality, RTX 4060 Laptop) — net zero or faster once `sky_visibility` (0.89 ms) is retired!
- **Correctness proofs (headless + ignored GPU tests):**
  1. Closed 0.15 m box under bright noon sun has near-zero interior sky visibility & irradiance from any camera angle (inside or outside).
  2. Windowed room has bright window side, warm wall bounce, dimmer corners, and visibly lit lamps in storms/daytime.
  3. Toroidal cascade scroll preserves probe identity across camera moves and floating-origin shifts.
  4. BLAS build budget caps builds per frame during streaming.
  5. Every modified/new tunable is registered in `CATALOG` and passes `tools/tunables-catalog.mjs --check`, `tools/tunables-census.mjs --check`, and `tools/design-census.mjs --check`.
- **No visual verdicts by agents:** Every visible stage pauses cleanly with test scenes and live toggles ready for the owner's eyes.

### Phase 4 Additions (2027-01-01)
- **Local Reflection Probes & Indoor `LightProbe` Protection (`ol_sky_bevy/src/reflection_probes.rs`, `environment_map.wesl`, `pbr_functions.wesl`):**
  - `ReflectionProbe` + `BakeProbe` captures 6 HDR faces in Bevy's Y-up `-Z` forward frame (`GlobalTransform`, floating-origin safe) into an `Rgba16Float` cubemap and attaches `(LightProbe { falloff, parallax_correction: ParallaxCorrection::Auto }, GeneratedEnvironmentMapLight)`.
  - `EnvironmentMapRadiances::view_sky_share` tracks the fraction of specular IBL from the view's fallback outdoor sky map so `spec_sky_vis = mix(1.0, effective_sky_vis, view_sky_share)` occludes outdoor sky specular indoors without blacking out local interior `LightProbe` cubemaps.
- **Forward+ Foliage Backlit Mie Lobe (`pbr_lighting.wesl`, `pbr_functions.wesl`):**
  - Directional diffuse-transmission surfaces (gated off for cloth `through_sharpness > 0.0`) add a forward-scattering Mie backlit lobe (`foliage_leaf_tint` + `directional_foliage_backlit`), offset their shadow lookup by `L * 0.05` so thin double-sided leaf cards do not self-shadow, and fade cleanly to `0` across `[0.7 * far, far]` of the last CSM cascade (`205 m`).
