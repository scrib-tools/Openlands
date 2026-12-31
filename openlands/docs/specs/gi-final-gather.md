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

- **Bevy Solari** (vendored): TLAS, `trace_ray`, `resolve_ray_hit_full`. Used as is. Its ReSTIR lighting is for a deferred renderer: not used.
- **Ours:** hit shading of `probe_update.wesl` (`incoming`, `list_irradiance`, `previous_irradiance`) moves unchanged to a shared module,
  `hit_shading.wesl`, with the bind group it reads. The gather binds the same group: one light list, one sun, one cache.
- **Renzora** (`renzora/engine` 0568699, MIT or Apache-2.0), `bevy_solari/src/realtime/denoise.wesl`: temporal reprojection, a-trous blur
  and matched upsample. Ported, diffuse only, fed by our prepass instead of a G-buffer.
- **Own code:** the ray generation, the plumbing and the forward hunk; nothing to reuse fits a forward Bevy renderer.

## Design

Runs after `gi/probe_update`, before the main pass. The grid is the internal width divided by 2, 3 or 4.

1. **Trace** (`gi/gather_trace`). One pixel per cell: position from the depth prepass, normal from the normal prepass, one
   cosine-distributed ray, `incoming()` at the hit. Writes radiance and hit distance. The mean of cosine rays is irradiance / pi, the unit the
   probes store, so the strength slider and the material code stay the same.
2. **Denoise** (`gi/gather_denoise`). Temporal: reproject by motion vector, keep a tap only on the same plane with a like normal, mean of
   up to N frames, luminance moments, sky share, mean hit distance. Then a-trous passes stopped by plane, normal and luminance. The guide
   (position, normal) of the last frame is kept, shifted by the floating origin's move.
3. **Upsample** (`gi/gather_upsample`). Four nearest cells weighted by plane and normal, else the best match in 3x3. Full internal size,
   rgb = irradiance / pi, a = sky share.
4. **Forward** (`pbr_functions.wesl`). Opaque, masked and alpha-to-coverage surfaces read this texture instead of `gi_probe_sample_geo`.
   Blended surfaces, water and the transmitted back side keep the cascades. The texture is always bound with the probes and a flag in
   `GiProbeVolumeUniform.counts.z` says whether to read it, so the switch does not rebuild the main-pass bind group layout.

The hit distance stays in the trace output and as a mean in the moments, for a later ambient occlusion.

### Switches

| Tunable | Default | What |
|---|---|---|
| `gi.gather.enabled` | false | the pass; on in the three scenes |
| `gi.gather.resolution` | `1/3` | `1/2`, `1/3`, `1/4` of the internal width |
| `gi.gather.cache_bounce` | true | the hit reads the cascades; off = one bounce only, to see which leaks are the cache's |
| `gi.gather.probe_rays` | true | a hit asks one probe by a ray to it ("Second bounce"); the probes' own hits too, only while the gather runs |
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
- Cost: spans on the owner's GPU, `ab gi.gather.enabled true,false`. Industry figures scale to roughly 1.3-3 ms here; not measured yet.
- Look: the owner, `LH-HALL-1`, `LH-STREET-1`, `LH-STREET-2`.

## Not in this slice

- **Fog:** still reads the cascades in mid-air; needs its own rays.
- **Foliage:** every BLAS is `OPAQUE` (`bevy_solari/src/scene/blas.rs:317`), so a leaf card blocks light as a full quad.
- **Reflections:** unchanged, sky map with the gather's sky share.
- **Ray-traced shadows:** the same acceleration structure would serve; a separate pass.
- **No ray tracing hardware:** no gather, today's fallback.
- **Normal-map detail:** the result is one colour per pixel, not a directional (SH) one, so fine normals flatten at low resolution.
- **Hit cache:** Solari's world cache could replace the cascades at the hit if second-bounce leaks still show.
