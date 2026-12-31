# renzora/engine, second look (2026-12-31)

Read at `0568699`; nothing built or run. Adds to [the first survey](renzora-engine-survey-2026-12-25.md). `R:` = their
`crates/`, `RS:` = their `bevy/crates/bevy_solari/src/`, ours = repo root (`ol/` = `openlands/crates/`, `vs/` =
`openlands/vendor/bevy_solari/src/`). Lines of work are rough. No GPU costs measured here. Denoiser not audited.

## Candidates, ranked by gain

**1. Kept sun shadows for still things ("Baked Shadows").** Still casters are drawn once per cascade into a kept depth
map; each frame copies it and draws only what moves (`R:renzora_lighting/src/baked/mod.rs:1-30`, `cells.rs:172`).
Ours: far cascades held a few frames (`ol/ol_sky_bevy/src/cascade_hold.rs:90`); static/mover split "logged as the next
step, not built" (`openlands/docs/specs/shadows.md:270-273`). Gain: frame time; their map spent 10 of 29 ms redrawing
sun shadows (their comment). Work: large (~1600 lines). Blockers: their planner loops over every caster for every
cascade every frame (`cells.rs`, `ShadowPlan::step`); our `GpuBatchedMesh3d` batches need a change report
(`StaticCastersChanged`); must fit our vendored hold. Look: the kept box covers all view directions plus room to walk, so
texels are coarser ("paid for in texels"); first cascade stays live. Idea for the design we already planned.

**2. Glass is solid to our rays (GI fix).** Ours mirrors every visible mesh with no alpha test
(`ol/ol_sky_bevy/src/path.rs:557-570`) and builds opaque geometry only (`vs/scene/blas.rs:317`), so a `Blend` window
blocks probe and gather rays (read in code, not seen in game). They give blended surfaces their own ray mask that shadow
and bounce rays ignore (`RS:scene/binder/assets.rs:82`, `scene/bindings.wesl:182`). Gain: light through windows, in and
out. Work: small; simplest is not mirroring non-emissive blended materials. No deferred needed. Not the same as BG-677's
raster shadow question.

**3. Leaves and fences cut out in ray-traced light.** Alpha-tested ray hits (`RS:scene/bindings.wesl:182-215`). This is
upstream Bevy, merged for 0.21: [#25951](https://github.com/bevyengine/bevy/pull/25951),
[#25996](https://github.com/bevyengine/bevy/pull/25996). Ours: solid quads (`gi.md:184-185` plans it "later"). Gain: light
under trees and through lattices. Work: medium backport into our vendored solari. Cost of the extra hit loop unmeasured.

**4. Point, spot and rect lights in the ray-traced scene.** Upstream [#25913](https://github.com/bevyengine/bevy/pull/25913),
merged for 0.21 (`RS:scene/extract.rs:344`, `binder/lights.rs`, `sampling.wesl`). Ours: none; point lights faked as
glowing spheres, spot lights dark on the ray-traced path (`ol/ol_sky_bevy/src/proxy.rs:1-13`). Gain: spot lights work in
Ultra, proxies go. Our probe GI has its own light list and is unaffected. Keep their added filter so lights of other
render layers stay out (`extract.rs:276`); we separate worldspaces by layer. Analytic lights do not show in reflections.

**5. Right texture mip at ray hits.** Ray cones (`RS:scene/ray_cone.wesl`, `bindings.wesl:215`). Ours samples mip 0
(`vs/scene/bindings.wesl:127`, "TODO"). Gain: less sparkle in bounced colour, less texture bandwidth (expected, not
measured). Unmarked in their fork, so probably upstream; PR not found. Work: medium.

**6. Ray-scene diagnostics.** A view painting magenta where the traced scene differs from the drawn one, ray counts per
pass, history length, rejected history, noise (`RS:realtime/debug.rs:117`, `debug.wesl:114`). Ours: irradiance, diffuse,
sky visibility only (`ol/ol_gi_bevy/src/lib.rs:56`). Gain: missing or wrong geometry is seen at once; the history views
are the ones to copy for grain where new ground appears. Work: small to medium; needs only depth, so forward is fine.

**7. Drop non-finite samples before blending.** One bad sample stays for as long as its cell lives
(`RS:realtime/world_cache_update.wesl:50`). No such guard found by grep in our `probe_update.wesl` or gather shaders.
Work: a few lines.

**8. Cap on drawn pixels.** `max_pixels` keeps the frame rate the same on any window size
(`R:renzora_runtime/src/render_scale.rs:134`). No equivalent found by grep in ours. Gain: a 4K screen costs like the
target. Work: small; keep our DLSS/FSR, which beat their spatial `upscale.wesl`.

**9. Live simulated smoke and fire, and pushers.** A 3D gas grid fed by particles, lit and shadowed, resting when out of
view; a sphere component that parts particles and smoke (`R:renzora_particles/src/gas.rs`, `gpu/gas.wgsl`, `pusher.rs`).
Ours: pictures of a simulation made offline and flames with depth (`openlands/tools/fluid_sheet`,
`docs/wiki/engine/particles.md`); no pusher found. Gain: smoke that swirls round bodies, blasts, spell fire. Work: very
large. Blockers: the gas reads their particle pool, we run `bevy_hanabi`; up to 200 MB per box (`gas.rs` limits). A
pusher alone for our effects is small to medium.

**10. Liquid particles.** Pouring, pooling water that runs over the level, drawn as a smoothed see-through surface
(`R:renzora_particles/src/gpu/fluid.wgsl`, `fluid_level.wgsl`, `liquid.rs`). Ours: none (splashes and wading only).
Gain: spills, blood, spell liquids. Work: very large; same pool blocker. No shadow, not in ray tracing (`liquid.rs` head).

**11. Cloud looks (since 29 December).** Height per cloud type, a thin high layer, wind shear, moonlit night clouds
(release notes 12-29 19:14). Ours has a cloud type (`ol/ol_weather/src/book.rs:184`); no cirrus or shear found by grep.
Their code for these was not read. Work: unknown, likely medium.

## Forward or deferred

Works with our forward renderer: 1, 2, 3, 5, 6, 7, 8, 9, 10 (all are raster-side or in the ray scene). 4 matters for the
deferred ray-traced path only. Deferred only, Ultra tier if ever: their ray-traced glass pass
(`RS:realtime/transparent.wesl`), particles and liquid in reflections, the lighting grid, the crowded-world-cache patch.

## Already ours or better

- Acceleration structures: GPU-written instances and compaction are upstream and in ours; our per-frame BLAS budget is
  extra (`vs/scene/blas.rs:185`); their empty-build fix is already covered (we return early); their 3 ms off-thread
  tangent repair is replaced by our cooked ray-tracing mesh variants (`ol/ol_model_bevy/src/loader.rs:55`).
- Skinned or moving bodies: nothing to take. No refit in either. Their wrapper strips joint data from the traced copy, so
  a skinned mesh would sit in its rest pose (inferred, not run). We keep characters out (`gi.md:145`).
- Reduced-resolution tracing: our gather uses whole-number cell sizes (`gather_types.wesl:23-30`), so their uneven-ratio
  bug cannot occur.

## Seen, not proposed (owner decides)

| Theirs | Why not |
|---|---|
| Virtual geometry and `.rvg` | Per-cluster LOD with streaming, but culling is frustum + LOD only (`cull.wesl:1-8`), no occlusion; shadows draw the full ordinary mesh. Ours: LOD levels, static batches, far field. If dense meshes become the limit, their baker (`renzora_rvg`, meshopt cluster LOD) is the part to read |
| Profiler | No change since 24 December found; sampler and bench are in the first survey. One extra: machine CPU/GPU memory counters recorded beside each capture (`resources.rs`), a small addition to `perf suite` |
| Other new performance fixes (virtual geometry, UI name list, material search, particle reflections) | Specific to their code |
| Fog, terrain textures, Android, export, gamepad menus, seasonal launcher | Fixes to their features or outside this question; code not read |
