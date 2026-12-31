# How shipped games do dynamic GI: first bounce, leaks, stability, fog, cost (2026-12-31)

Research only, sources opened by a research agent on 2026-12-31; asked for by the owner after the light hall and the Japanese street failed
(`scrib/docs/visual-checks/lights.md`). Second part (Bevy and Rust projects): `gi-rust-projects-2026-12-31.md` once done.

**Answer.** No shipped system I read is leak-proof with surfaces reading a coarse probe grid. The big dynamic-GI titles trace a short ray per low-res pixel and use probes only to light the ray's hit. We should do the same and keep our cascades as that cache.

| System | Pixel's first bounce | Thin walls / admitted leaks | Camera stability | Fog / indoors | Published cost |
|---|---|---|---|---|---|
| [AC Shadows][acs] | quarter-res ray, screen trace then world; 5 probe cascades as cache | indoor/outdoor probe classes from authored planes; "no good way to resolve leak-proof" | toroidal cascades | probes flagged indoor; indoor fog not covered | probes ~1 ms; diffuse 2.65 ms (1.90 async), RTX 4070, 1440p; baked fallback |
| [idTech 8][idt] | 1 ray/px, reduced res; screen, radiance cache, then volumes | up to 100 hand-placed local volumes beside 6 cascades; leaks not discussed | not discussed | froxel irradiance volume | whole GI 1.9 ms serial, 1.4 async, Series X 1440p |
| [Indiana Jones][indy] (forward+) | half/quarter-res, screen then HW ray, hit lit by probes | not discussed | accumulation | not covered | not extracted |
| [Lumen][lt] (High) | screen probes + [world radiance cache][l21] | walls ≥10 cm; world probes see through walls, fixed with parallax correction | world cache for distant light only | [lower-quality GI for fog][ldoc] | [4 ms at 60 fps, 8 ms at 30, 1080p][lp]; software RT fallback |
| [Snowdrop][snow] | per-pixel ray; fallback 4 cascades (2, 8, 64, 1024 m) | probe depth visibility, validity texture | cascades | average + validity volumes | 3.3 ms Series X 1440p; 2.6 ms RTX 4080 2160p |
| [Metro EE][metro] | per-pixel diffuse ray; DDGI grid for further bounces | not covered | denoiser | not covered | none |
| [Cyberpunk raster][cp] | probe grid, 1.5-4 m set per location | not stated | not stated | not stated | none |
| [RDR2][rdr] | surfaces: unconfirmed | authored interior fog volumes | reprojection scaled to stop interior leaks | froxels read probe field (sky + bounce x AO) | sky probes 0.22 ms PS4 |
| [Godot SDFGI][god] | camera-cascade probes, directly | walls must be [thicker than a voxel][goda]; extra occlusion rays | "cascade shifts may be visible" | not covered | no ms; no RT needed |
| [Unity APV][apv] | baked probes, directly | rendering layers, leak reduction, walls near probe spacing; "often not all" | baked | unconfirmed | baked, ruled out |
| [GI-1.0][gi10] | screen probes + hash cache | no screen-probe leaks; hash cache can leak | temporal reuse, wobbles on thin geometry | not covered | 1.9-3.4 ms, 1080p, RTX 3080 / 6900 XT |
| [Brixelizer GI][brix] | screen probes, SDF tracing | not stated | not stated | not stated | none; no RT cores |
| [SHaRC][sharc] | cache queried at secondary hits only | not covered | occupancy rises with fast motion | n/a | none |

**How many read a probe grid as the final answer**
- Three of the dynamic or raster systems: Cyberpunk, Godot SDFGI and Lumen's low-end [Irradiance Field Gather][lp] (Medium, Switch 2). APV does too, but baked.
- None guarantees thin walls. Godot asks for thick walls, Cyberpunk hand-sets spacing, Lumen calls its version lower quality.
- AC Shadows, idTech 8, Snowdrop, Metro EE and Indiana Jones do not.

**Recommendation (my judgement)**

1. **Best: per-pixel final gather over the existing cascades.**
   - Depth/normal prepass, then a low-res ray (screen trace, then ray query), hit lit by our lights plus probes, stored as SH, denoised, upscaled, applied in the forward pass. Indiana Jones ships this shape on forward+.
   - Cascades then affect only secondary light, so both joint leaks and camera-dependent blending should largely stop showing (inference).
   - Leaks remain at ray hits. AC Shadows' main leak is exactly there, so keep indoor/outdoor classification.
   - Rough cost: scaling AC's 2.65 ms from 1440p to 960p gives about 1.2 ms on a desktop 4070. My arithmetic; a 4060 laptop will be slower.
   - Risk: noise in interiors lit through small openings (AC says so).

2. **Cheaper second: keep direct probe sampling, but world-anchored.**
   - Probes fitted to each building that do not move with the camera (cf. idTech 8 local volumes).
   - Indoor/outdoor tags on probes and surfaces (AC planes, Unity rendering layers), generated from level data.
   - Camera-aware cascade blending from [Majercik 2021][maj].
   - This reduces leaks; it will not remove them.

Our blend is at `openlands/vendor/bevy_pbr/src/render/gi_probes.wesl:226-265` (commit f7af93aba): it fades at the edge of each camera-following box.

**Corrections to our docs**
- **Wrong:** `gi.md` "Canonical technique" and both comparisons present AC Shadows and idTech 8 as probe-sampled surface GI. Both do a per-pixel final gather, so it is not an optional "Tier B".
- **Wrong:** "Metro Exodus EE, Snowdrop: RT probe grids / caches" omits their per-pixel rays.
- **Wrong:** `lighting-v2.md` slice 3a says relocation "eliminates thin-wall light leaks". [RTXGI][rtxgi] still requires wall thickness proportional to probe density, and AC reports leaks.
- **Bad link:** `lighting-v2.md` cites idTech 8 as the bare realtimerendering.com home page; use [the slides][idt].
- **Needs qualifying:** SVOGI "2-3 ms" is [low-spec AO + sun bounce, no point lights][svo].
- **Confirmed:** idTech 8 1.4/1.9 ms; AC 5 cascades 2-32 m and ~1 ms probes; Lumen 4-8 ms.
- **Not checked:** the Enlighten row, licence claims, and the wiki's Cyberpunk capture's "64x64x64 GI volume".

**Open questions / not found**
- Decima (Forbidden West, Death Stranding 2): no primary GI source.
- RDR2 surface ambient and interior leak handling.
- Cyberpunk raster leak handling.
- Exact Lumen High settings.
- Leak discussion in the idTech 8 or Indiana Jones talks beyond the above. I searched their text, not the slide images.
- NVIDIA's neural radiance cache (NRC): not researched.
- Any published cost on a 4060 laptop.

[acs]: https://advances.realtimerendering.com/s2025/content/Advances%202025%20-%20Raytracing%20the%20world%20of%20Assassin's%20Creed%20Shadows.pdf
[idt]: https://advances.realtimerendering.com/s2025/content/SOUSA_SIGGRAPH_2025_Final.pdf
[indy]: https://www.enginearchitecture.org/downloads/REAC_2025_Indy.pdf
[lt]: https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine
[ldoc]: https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-global-illumination-and-reflections-in-unreal-engine
[lp]: https://dev.epicgames.com/documentation/unreal-engine/lumen-performance-guide-for-unreal-engine
[l21]: https://advances.realtimerendering.com/s2021/Radiance%20Caching%20for%20real-time%20Global%20Illumination%20(SIGGRAPH%202021).pptx
[snow]: https://media.gdcvault.com/gdc2024/Slides/GDC+slide+presentations/Kuenlib_Quentin_Raytracing_In_Snowdrop.pdf
[metro]: https://www.4a-games.com.mt/4a-dna/in-depth-technical-dive-into-metro-exodus-pc-enhanced-edition
[cp]: https://www.nvidia.com/en-au/geforce/news/cyberpunk-2077-ray-tracing-overdrive-mode-interview/
[rdr]: https://advances.realtimerendering.com/s2019/slides_public_release.pptx
[god]: https://docs.godotengine.org/en/stable/tutorials/3d/global_illumination/using_sdfgi.html
[goda]: https://godotengine.org/article/godot-40-gets-sdf-based-real-time-global-illumination/
[apv]: https://docs.unity.com/en-us/engine/6000.0/manual/lighting-overview/lighting/probevolumes/fixissues/troubleshoot-light-leaks
[gi10]: https://ar5iv.labs.arxiv.org/html/2310.19855
[brix]: https://gpuopen.com/manuals/fidelityfx_sdk/techniques/brixelizer-gi/
[sharc]: https://github.com/NVIDIAGameWorks/Spatial-Hash-Radiance-Cache/blob/main/docs/Integration.md
[maj]: https://ar5iv.arxiv.org/html/2009.10796
[rtxgi]: https://github.com/NVIDIAGameWorks/RTXGI-DDGI/blob/main/docs/DDGIVolume.md
[svo]: https://www.cryengine.com/docs/static/engines/cryengine-5/categories/23756816/pages/25535599
