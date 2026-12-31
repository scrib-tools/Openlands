# Real-time GI in Bevy and Rust projects, and what to reuse (2026-12-31)

Research only, by a research agent; asked for by the owner. First part: `gi-industry-2026-12-31.md`.

**Answer.** I found no Rust or Bevy project that demonstrates GI free of leaks at 0.16 m walls and free of swimming. The most reusable denoiser is the one in Renzora's Solari fork. It is WESL, built on Solari, and does the half-resolution upsample too. This is from reading source and docs only; nothing was run.

Paths are inside a clone of each project, at the commit in the table.

| Project (commit, date) | Licence; version | A pixel's first bounce | Leak / swim | Use |
|---|---|---|---|---|
| [bevy_solari](https://github.com/bevyengine/bevy) (ours) | MIT/Apache; 0.20 | Traced ray, then a world cache | Cache can leak | Ray generation |
| [Renzora](https://github.com/renzora/engine) (0568699, 2026-12) | MIT/Apache; fork, wgpu 31 | Same as Solari | Not measured by me | Denoiser, upsample, point lights |
| [bevy_solarik](https://github.com/AlrikOlson/bevy_solarik) (de6fb8b, 2026-12-14) | MIT/Apache; 0.20, wgpu 30 | Solari fork | Not assessed | Local lights |
| [surface-cascades](https://github.com/aevyrie/surface-cascades) (73a3cf1, 2026-12-30) | MIT/Apache; 0.20 | Surface probes, SDF | Thin-wall rule below | Design reference |
| [bevy_radiance_cascades](https://github.com/Nub/bevy_radiance_cascades) (d208054, 2026-11-22) | MIT/Apache; 0.20.1 | Screen probes and voxels | Known leaks; deferred only | Little (no hardware RT) |
| [bevy_lux](https://github.com/HyperExtendedReality/bevy_lux) (8d0915b, 2026-10-31) | MIT/Apache; 0.20, wgpu 30 | Cascades or RT with irradiance volumes; deferred only | Unconfirmed | Slang shaders |
| [Oxide Patina](https://github.com/oxide-engine/engine) (0f3f098, 2026-12-30) | MIT/Apache; 0.20.1 | Screen probe per 16x16 tile | Simplified; probe filter is plane and normal weighted | GI-lit fog |
| [kajiya](https://github.com/EmbarkStudios/kajiya) (9fdec0f, 2025-07) | MIT/Apache; Vulkan, HLSL | Half-res traced ray with ReSTIR | Small geometry leaks and is unstable; unmaintained | Algorithms |
| [Blade](https://github.com/kvark/blade) (5672ad0, 2026-12-25) | MIT | ReSTIR | Not assessed | SVGF |
| [Strolle](https://github.com/Patryk27/strolle) (69cbcdd, 2025-04) | MIT; Bevy 0.12, rust-gpu | ReSTIR | Not assessed | SVGF reference |
| [bevy-hikari](https://github.com/cryscan/bevy-hikari) (3322d03, 2023-05) | MIT/Apache; Bevy 0.9 | ReSTIR | Not assessed | Old |

**Leaks and swimming**
- surface-cascades requires occluders at least two SDF voxels **and** one level-0 probe spacing thick (`surface-cascades/README.md:240-241`). Its probes sit on surfaces and never read across a wall of that thickness in the fallback (`docs/ALGORITHM.md:172-176`). Its error list still names wall leaks from probe interpolation (`ALGORITHM.md:192-193`). It uses its own SDF, not our TLAS.
- bevy_radiance_cascades warns that walls thinner than its 12.5 cm voxels can leak, and lists an open shelf leak (`README.md:119-124`).
- Solari's world cache base cell is 0.15 m (vendor `realtime/mod.rs:242`), about the wall thickness. It skips the cache for rays shorter than the cell diagonal (`initial_path.wesl:418-421`). [PR 22348](https://github.com/bevyengine/bevy/pull/22348) fixed corner leaks but not tiny geometry. [PR 22252](https://github.com/bevyengine/bevy/pull/22252) says turning jitter off reduces thin-geometry leaks.
- Bevy irradiance volumes are [baked](https://docs.rs/bevy/latest/bevy/pbr/irradiance_volume/index.html), so they do not fit. I found no maintained DDGI crate.

**Denoisers**
- **Renzora** (`renzora_engine/bevy/crates/bevy_solari/src/realtime/denoise.wesl`): temporal SVGF plus five a-trous passes, separate diffuse and specular, surface-aware upsample. Written from papers. Its header says feeding the blur back into history compounded leaks, so it does not. No GPU cost found.
- **Blade** `blade/blade-render/code/a-trous.wgsl`: 310-line SVGF, a second option.
- **Upstream Bevy:** a non-DLSS denoiser is still a wish ([issue 20203](https://github.com/bevyengine/bevy/issues/20203)). The open [PR 26306](https://github.com/bevyengine/bevy/pull/26306) is MetalFX only.
- **NRD** is under NVIDIA's SDK licence ([noted here](https://github.com/hlava0/engine)), so I would not port it. I found no FSR Ray Regeneration binding for Rust.

**Upstream Solari**
- [0.20](https://bevy.org/news/bevy-0-20/) turns ReSTIR off by default. Point, spot and rect lights are hoped for "in the near future".
- Our vendored copy lists only emissive mesh and directional lights (`scene/binder/lights.rs:90-104`). Renzora has point and rect kinds (`lights.rs:19-22`).
- Solari requires a deferred prepass (vendor `realtime/mod.rs:121`). I saw no forward support.

**Published costs** (none on an RTX 4060 laptop)
- Solari 0.17 ReSTIR GI, RTX 3080, 1600x900: 0.81 ms (PICA PICA), 3.35 ms (Bistro), both passes ([blog](https://jms55.github.io/posts/2025-09-20-solari-bevy-0-17/)).
- Patina final gather: 1.55-1.86 ms, RTX 4080, 1600x900 (`oxide/docs/patina.md:1097-1105`).
- bevy_radiance_cascades: 0.9-1.0 ms, RTX 5090, 1440p (`README.md:83-85`).
- [Path-guiding experiment](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment): Solari lighting 1.94 ms, RTX 3070 Ti laptop, 768x512. Guiding was not worth it.

**Shortest path for us** (my recommendation, not tested)
- **(a) Rays and hit shading:** start from vendor `realtime/no_restir.wesl` and `generate_initial_path` in `initial_path.wesl`. Feed it depth plus a normal prepass in place of `gpixel_resolve`, and output diffuse irradiance for the forward material to sample. Keep the world cache at first, then try our probes at `terminate_into_cache`. Port point lights from Renzora's `scene/binder/lights.rs` and its sampling code.
- **(b) Denoising:** Renzora `denoise.wesl`, `denoise_input.wesl`, `denoise_utils.wesl`, `denoise.rs`. It expects a G-buffer, so its guides need adapting.
- **(c) Half resolution:** Renzora `lighting_grid.wesl` and `upsample()` at `denoise.wesl:692`. Fallback: kajiya `assets/shaders/rtdgi/restir_resolve.hlsl`.
- **(d) Fog:** Oxide `patina/shaders/translucency_volume.wesl` and `fog_inscatter.wesl`, as a model for our own froxel pass. Its hits use an SDF, so replace the tracing.

**Open questions**
- Renzora's denoiser cost and quality on our scenes.
- Oxide's Patina is published under MIT/Apache by its author: usable like any other source (owner 2026-12-31).
  Its GPU passes add up to about 3.3-4.3 ms on an RTX 4080 at 1600x900 (`oxide/docs/patina.md`, 20 December table).
- A search result claimed an SVGF option in `01-ws/bevy-render-targets`, but the repository returned 404. Unconfirmed.
- I did not check rend3, and did not read SDFGI or voxel cone tracing code. The voxel crates I saw ([bevy_voxel_gi](https://github.com/nathanaelneveux/global-illumination), voxel worlds only; [bevy-vxgi](https://github.com/Dimev/bevy-vxgi), 2021) look unsuited.

## Clockwork (OpenMW fork), read from source on 2026-12-31

`gitlab.com/OursCodeur/openmw`, branch `clockwork-alpha`, commit `d65faf4` (2026-12-30), GPL-3.0. Read, not run. Replaces row 13
("skip") of `clockwork-code-2026-10-25.md`: the voxel and world-point GI described there is gone, this is a new method.

- **Patches on surfaces, fixed in the world.** Static geometry is voxelised (32 units indoors, 64 outdoors, about 0.46 and 0.91 m);
  each voxel holds up to six patches, one per facing, with their mean normal, place and a 4x4 coverage mask
  (`gpuscene_bakevoxels.comp`, `gpuscene_bakepatches.comp`, `lib/light/bakegrid.glsl`). Cap 262,144 patches, nearest kept.
- **Links once, light every frame.** 64 rays per patch through the voxels, up to 48 links kept (`gpuscene_bakelinks.comp`). Each frame:
  sun and lamps on every patch (shadow maps, or rays), then two gathers over the links = two bounces (`gpuscene_bakelight.comp`).
  No history and no random rays per frame, so no temporal denoiser.
- **Rebuilt** on loading or streaming, or when the eye moved over 2048 units (about 29 m) sideways, 1024 up (`gpuscenedraw.cpp:2254-2302`).
  The origin snaps to the voxel size, so patches stay on the same world lattice. Reach 4096 units (about 58 m) sideways, 2048 up.
- **Reading** (`lib/light/bakesolve.glsl` `bakeLightAt`): 8 voxels around the pixel, only patches whose normal agrees and whose plane is
  within 0.6 voxel; quarter resolution, then a blur. The two faces of a thin wall are separate patches and never mix.
- **Weak spots seen in the code:** floor patches on both sides of a thin wall share normal and plane, so they can blend at its foot; the
  fallbacks (air probes, coarser voxels) and the probes used for actors have no visibility test; moving objects (doors) neither block nor
  reflect; no sky light is injected (sun, lamps, glow only); nothing beyond its reach. No published cost. About 146 MB by its array sizes.
