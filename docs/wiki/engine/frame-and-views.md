# Frame and views (exterior) and how the perf suite measures it

## What it does

Describes which render views one exterior frame has and what the perf suite records about them. The exterior has **one**
`Camera3d` (the player or fly camera) plus a UI `Camera2d`; everything else is a shadow-pass view or a compute pass inside the
main view.

## How it works

**Cameras.** The exterior camera is spawned in `mw_exterior_bevy/src/exterior.rs:788` (`Camera3d`, `Hdr`, `FloatingOrigin`,
`StreamingAnchor::visual()`, `SkyCamera`, optional `TerrainCamera`, SSAO/prepass components, `exterior.rs:795-843`). The UI is a
`Camera2d` at order 1 (`exterior.rs:869`). No other `Camera3d` exists in the exterior: water, sky, atmosphere, GI and fog extract
the main camera and add passes in its `Core3d` schedule (`ol_water_bevy/src/render.rs`, `ol_atmos_bevy/src/render.rs:1-3`).

**Views per frame** (what `ol_diag::views::ViewKind` counts: `Main`, `Cascade`, `LampFace`, `Other`, `ol_diag/src/views.rs:5-17`):
- `main`: the camera.
- `cascade<i>`: sun cascades per `sg.shadows` level: 1 on Extremely low (120 m), 3 on Low/Medium/High (160/190/205 m), 4 on
  Ultra (280 m), live (`shadow.sun.cascades`; records `scrib/base/records/graphics_presets.ron`, tunables T5b)
  (built by `ol_sky_bevy::CascadeSplits`). The moon is a second directional light (`MoonLight`)
  that spawns with shadows off and has them switched per frame by `apply_lights` (`ol_sky_bevy/src/lib.rs:470-476, 682`), so a night frame can have moon cascades.
- `lamp.face<f>` / `lamp.spot`: point-light cube faces, six per shadowed lamp. `PointShadowBudget` (`ol_sky_bevy/src/shadow_budget.rs:51`)
  caps shadowed lamps (default 8 at 512 px; fade 35-45 m is the builtin mod's `ol.tunable` record `shadow.lamp.fade_m`; per preset
  level `sg.shadows`: 0/0/6/8/12 from Extremely low to Ultra). Face caching is **vendored `bevy_pbr`'s** `skip_unchanged_shadow_views`
  (`vendor/bevy_pbr/src/lib.rs:410`) plus the lamp cache (`ol_sky_bevy::lamp_cache`); the old `ol_shadow_cache_bevy` was
  deleted 2026-11-29 (shadow fix F3).
- `other` (extra depth views drawn by Bevy's shadow pass through `ol_sky_bevy::sun_view`, `sun_view.rs:1-30`, only on redraw
  frames): rain occlusion map (`ol_precip_bevy/src/occlusion.rs`) and the surface shelter and canopy maps
  (`ol_surface_bevy/src/lib.rs:212-213`).
- Not views: probe GI traces rays in compute through Solari's scene plugin (`ol_gi_bevy`), and only in interiors, High/Ultra
  (`exterior.rs:346-353`); when exterior RT GI cascades (`GiCascades`) supply 3D sky occlusion (`ol_sky_bevy::GiSkyOcclusionActive`),
  legacy 2.5D O1 `sky_visibility` (`ol_surface_bevy/src/sky_visibility.rs`) and `UndersideFrame` bottom-up shadow captures
  stand down automatically; the sky environment map is Bevy's `AtmosphereEnvironmentMapLight` (time-sliced by
  `ol_sky_bevy::EnvMapRefresh`, `--off envslice`); the far shadow is a map read by materials (`ol_lod_bevy` `FarShadowInput`).
- Unified `Core3d` pass order (H3, `ol_render_order_bevy/src/passes.rs`): every custom `Core3d` pass binds to a `FrameStage`
  slot (`PrePrepass` -> `PreMain` -> `Snapshot` -> `Reflection` -> `PostWaterInputs` -> `Night` -> `DepthCopy` -> `AtmosMarch`
  -> `Clouds` -> `TranslucentMedia` -> `Medium` -> `PostTransparent` -> `WaterMotion` -> `SkyMotion` -> `TranslucentMotion`
  -> `HeatHaze` -> `SunGlare` -> `Lens` -> `Capture`), validated by `assert_frame_order`.

**Plugins that drive the render** (`exterior.rs`): `DefaultPlugins` (`:287`), `WorldStreamingPlugin` (`:295`), `ScenePlugin`
(`:299`), `SkyPlugin` (`:360`), `ol_atmos_bevy` clouds and fog (`:441, :478`), `FarFieldPlugin` (`:483`), `TerrainPlugin`
(`:499`), `ol_water_bevy`, `ol_wind_bevy` (`:429`), `ol_gi_bevy` (interiors).

### A picture of the view

`ol_view_picture_bevy` (`ViewPictures`: `ask(size)`, `answer(id)`, `cancel`) shrinks the game's view (the last active `GameView` camera
with pixels) for a save's picture. Never seen or timed on a GPU yet.
- **Pass** `view_picture` (`src/render.rs`), in `Core3d` after `Core3dSystems::PostProcess`, before Bevy's `ui_pass` and `upscaling`: the view
  is tonemapped, at output size (TAA and DLSS resolve in `EarlyPostProcess`; the main texture is always the target's size) and without
  UI, whichever camera draws that. Its encoding is `ResolvedCompositingSpace` (linear in the game), decoded as Bevy's blit does.
- **Shrink**: the asked shape cut from the centre, each pixel the mean in linear light of all texels it covers (1440p to 256x144: 5x5 bilinear
  taps), into `Rgba8UnormSrgb`. A smaller view is not scaled up.
- **Readback**: the same encoder copies to a buffer that maps itself (`map_buffer_on_submit`); no wait. Texture and buffer live for that picture only.
- Nobody asks: one resource check per 3D camera and frame. The pipeline compiles in the background at the first question.
- No view, a minimised window or a broken shader answers `None`. An answer carries its question's id, so a late one reaches nobody.

**The perf suite.** `scrib perf suite <tag> [scenarios] [--repeat N] [--resolution WxH] [--off a,b] [--arg=--scene]
[--env K=V] [--floor]` (`scrib/apps/scrib/src/perf/cli.rs:137`). Scenarios are `SCENARIOS` (`cli.rs:25`): balmora,
seyda_neen, red_mountain, run, balmora_walk (+ `_night`), balmora_night, flight, census (interior), light_lab; each launches the
game with `--bench <json> --bench-out --resolution`. Before each run it waits for a quiet machine (no busy process, GPU and CPU
idle) and retries busy runs (`cli.rs:437, 501`); results go to `target/perf/<tag>/summary.md` (`cli.rs:371-402`).
In the game, `--bench` adds (`mw_devtools_bevy/src/perf.rs:164-192`) `OlDiagPlugin` (frame times, Bevy diagnostics, scenario
camera path, JSON/CSV report), `RenderDiagnosticsPlugin` (GPU pass timings, unless `SCRIB_NO_GPU_TIMERS`), `ChurnPlugin`, `FramePhasePlugin`
(`main/busy/ms`, `render/thread/ms`, `render/acquire/ms`, `render/graph/ms`, `render/present/ms`, `gpu/frame/ms` via
`ol_diag_bevy/src/gpu_frame.rs`, `ol_diag_bevy/src/phases.rs:1-18`),
`RenderViewsPlugin` (per-view counts) and asset churn plugins. Untraced stage walls (2026-11-15, M1/M3 of
`openlands/docs/research/cpu-frame-audit-2026-11-15.md`; `ol_diag_bevy/src/{stages,encode}.rs`): `stage/main/<schedule>`
(first .. last), `stage/render/<set>` (extract_commands .. cleanup, completion-to-completion), `stage/render/{camera_driver,
graph_submit}`; per encoder `encode/<system>/{sum,max,count}`, `encode/finish_critical`, `encode/finish_wall`,
`encode/submit` (vendored `bevy_render` `renderer/encode_timing.rs`, `bevy_core_pipeline` `schedule.rs`). Submit split
(CW-5b, 2026-11-16): `encode/queue/{submits,command_buffers}` and `encode/queue/{write_buffer,write_buffer_with,
write_texture}/{calls,bytes}` count every call through `RenderQueue` (inherent methods shadowing `wgpu::Queue`'s,
`bevy_render/src/renderer/mod.rs:171-215`, counters `encode_timing.rs:57-111`; bare `&wgpu::Queue` calls unseen);
`encode/poll` times the opt-in poll before the main submit (`schedule.rs:323`, `encode_timing.rs:118-140`). Passes are not
counted (56+ direct `begin_*_pass` sites).

**Report sections** (`ol_diag/src/markdown.rs`): Gates, GPU passes (GPU ms, p95, CPU ms), Per-frame costs (ms counters: mean, p95,
max), Gauges (counts, sizes), Churn, Hitches (frames over `max(2.5 x median, 25 ms)`, `report.rs:224`, with the counters that
changed). The suite summary adds columns for entities, meshes, point lights, CPU %, `views/all/{count,items,batch_sets,work_items}`,
`preprocess/bind_groups` and the `scene/*` gauges (`cli.rs:372-387`). Per-view counters are `views/<kind>/{count,items,bins,
batch_sets,work_items,pipelines,instance_*}` and `views/all/pipelines_distinct` (`ol_diag/src/views.rs:11-18`), one frame behind.

## Bevy features used

`Camera3d`, cascaded and point shadow views, Bevy `RenderDiagnosticsPlugin` GPU timers, pipelined rendering (the render thread
timers above), vendored `bevy_pbr` shadow-view skipping. See `bevy/` pages when they exist.

## Switches and counters

`--off shadows|lights|movershadows|lampfilter|softshadows|contactshadows|ssao|bloom|gi|envslice|clouds|fog|froxels|
sky|terrain|particles|actors|walkers|physics|precipocc|surface` (`mw_game_core/src/perf.rs`). Env `SCRIB_WINDOW`, `SCRIB_PRESENT`, `SCRIB_DLSS`;
`SCRIB_POLL_BEFORE_SUBMIT=1` (wgpu `maintain` moves from `encode/submit` to `encode/poll`, meta `poll_before_submit: on`)
and `SCRIB_NO_GPU_TIMERS=1` (bench without `RenderDiagnosticsPlugin`: every `render/*/elapsed_gpu|cpu` column empty, meta
`gpu_timers: off`, DLSS check skipped) (`mw_devtools_bevy/src/perf.rs:166-178, 396-415`; `perf/cli.rs:1034`). Both stay env
switches (diagnostics and process wiring, read once at startup), not tunables (tunables T4).

Who upscales: `render.upscaler` (`dlss|auto|fsr`, default `dlss`; FSR 3.1 on every GPU, `ol_upscale_bevy`), resolved in `ol_sky_bevy/src/upscale.rs`
(`Upscaling::resolve`; TAA where the choice cannot run), `render.fsr.sharpness`, and live CAS sharpening `render.cas.strength` (`ol_sky_bevy/src/quality.rs`, driving Bevy's `ContrastAdaptiveSharpening`). `ActiveUpscaling` is what runs. `bevy_core_pipeline::prepass::ViewReactiveMask` carries per-view reactive masks (populated by `ol_precip_bevy/src/reactive.rs` in `FrameStage::TranslucentMotion`) into DLSS SR `bias` and RR `responsivity_mask`.

Tunables (T5a): `render.upscaling` (`off|taa|auto|native|dlaa|quality|balanced|performance|ultra-performance`; `--dlss` at
`CommandLine`, alias `SCRIB_DLSS`; F4 sets it at the console layer) into `UpscalingSetting`; `render.dlss.model`
(`default|e|f|j|k|l|m`: which DLSS network runs, NVIDIA's own pick per mode by default, `k` on Medium and Extremely Low through `sg.post`; rebuilds the context live) into
`DlssModel`; `render.bloom` and
`render.bloom.intensity` (`--off bloom`) on `ViewQualityCamera` views. Prepasses and MSAA follow their consumers live
(`ol_sky_bevy/src/quality.rs` `prepasses_follow_consumers`): depth + motion vectors for contact shadows, GTAO or a temporal
resolve, normals for GTAO, MSAA off under GTAO or TAA/DLSS, else the view's `ViewPrepassBase` (`--prepass`); skipped on the
ray-traced path. `render.gi.probes` is `Restart` (the GI plugin is added at start; console `render.gi` toggles it live).

Schedule executors (perf pass 2026-12-06): `app.executor.single.{pre_update,update,post_update,fixed_update}` (`update` and
`fixed_update` on since 2026-12-23, the others off = Bevy's multithreaded executor) put that schedule on Bevy's `SingleThreadedExecutor`, live, applied in the next `First`
(`ol_app_bevy/src/executors.rs`, added in `mw_exterior_bevy/src/exterior.rs` after `phase::add`). Opt-in live `app.executor.adaptive`
(default off, ported from Oxide `oxide_runtime/src/threads.rs`, commit `0f3f098`) replaces all four schedules with `Measured`,
periodically sampling both executors in staggered trials and switching only when the challenger wins by `> 10%` and `>= 50 us`
(flipping it off restores `app.executor.single.*` on the next `First`). Headless: 384 small systems
cost 0.52 us each under the multithreaded executor, 0.05 single-threaded (`measure_small_system_schedules`).
Resting systems: `app.idle.rest` (on, live) stands over run conditions made with `ol_tunables_bevy::rest::when(due)`: off, those systems start
every time and return at once, so `ab app.idle.rest true,false` measures them. It pays where a system fetches much or one condition covers a set,
and in the multithreaded schedules.

Render-thread fixes (perf render pass 2026-12-06): particles upload only the runs their emitters wrote this frame, runs less than `mw.particles.upload_gap` particles apart joined (`mw_assets::particles::ParticleUpload`; the `ShaderBuffer` asset carries the whole buffer only when it grows), and emitters farther than `mw.particles.far_from_m` can move once in `mw.particles.far_every` frames, in equal turns (`FarRate`; 1 = off, the default until looked at); GPU light clustering keeps each view's buffers across frames (vendored `bevy_pbr` `cluster/gpu.rs`, live `render.cluster.keep_gpu_buffers`, off = stock).
Async submission and shared command encoders (Oxide `0f3f098`, vendored `wgpu-hal` + `bevy_render` + `bevy_core_pipeline`): encoders start `finish()` immediately on a private 3-thread `"Encoding"` pool (`bevy_render/src/renderer/submission.rs`); `render.submit.async_thread` (live, default off) moves Vulkan `queue.submit` and `surface.present` onto a dedicated `"Submission"` thread (unblocking `RenderQueue` writes via `wgpu_hal::vulkan::AFTER_SUBMIT` right after `vkQueueSubmit`, skipping the empty second submit, and reporting `encode/submit` one frame behind without stalling `Cleanup`); `render.submit.shared_encoders` (restart, default off) puts `RenderApp` sub-schedules on `SingleThreadedExecutor` (`mw_exterior_bevy/src/quality_presets.rs` `SharedEncodersPlugin`) so consecutive `RenderContext` systems share one encoder (`RECORDED_IN_ONE = 60 us`). Render-app trace slicing: `scrib/tools/trace_render.py` (hand-off per frame, Render sets by the stage marks).

## Known limits

- Render-thread cost grows with views times statics: [ledger/statics.md](../../ledger/statics.md), [ledger/perf.md](../../ledger/perf.md).
- Streaming spikes show as hitches: [ledger/streaming.md](../../ledger/streaming.md).

## Specs

[`frame-budget.md`](../../../openlands/docs/specs/frame-budget.md): the frame target, the share of each system, the gate for a new feature.
`openlands/docs/specs/diag.md`, `shadows.md`, `sky-lighting.md`, `gi.md`.
