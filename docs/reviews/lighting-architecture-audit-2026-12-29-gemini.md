# Lighting & Material Architecture Audit (2026-12-29, Gemini)

Independent architectural audit requested by the owner on 2026-12-29, grounded in the current Openlands/Scrib codebase, vendored Bevy 0.20.1 patches, wiki/specs/ledgers, and 2024–2026 real-time rendering literature.

---

## 1. Executive Verdict

**The concern is well-founded.** Openlands does not suffer from "lighting being inherently arcane" — it suffers from a classic rendering-architecture failure mode: **accumulating disconnected heuristic compensations on top of an incomplete physical light-transport equation, while leaving superseded generations of code alive beside them.**

By the numbers (measured 2026-12-29):
- **828 `openlands patch` hunks** inside `openlands/vendor/bevy_pbr/src` alone (84 vendored rows in `openlands/vendor/README.md`).
- **273 lighting/sky/shadow/GI/exposure tunables** (`shadow.*`, `light.*`, `gi.*`, `exposure.*`, `sky.*`) cross-interacting across 6+ crates.
- **Three overlapping local-shadow implementations** still live simultaneously in the tree:
  1. Stock Bevy cube-array + vendored `#26149/#26161` hash-skipping + `ShadowMoverRefresh` + `point_face_cull.rs`
  2. CW-4 cube cache (`vendor/bevy_pbr/src/render/point_shadow_cache.rs`, 832 lines) + v1 host (`ol_sky_bevy/src/lamp_cache.rs`, 2,155 lines)
  3. Local Shadows v2 (`ol_sky_bevy/src/local_shadows.rs`, 809 lines) + 2D Persistent Atlas (`vendor/bevy_pbr/src/render/point_shadow_atlas.rs`, 1,613 lines)
- **Zero GPU headroom on High** (`openlands/docs/specs/frame-budget.md` §1–2): 15.38 ms standing in an almost empty Balmora street on RTX 4060 Laptop (1440p DLSS Quality), where the outdoor 2.5D sky-occlusion pass (`sky_visibility`) alone spends **0.89 ms**.

Bevy 0.20's own PBR shading, GPU light clustering, cascaded shadows, physically based atmosphere, GTAO, and pre-exposure (`#26210/#26211`) form a clean direct-lighting foundation. The spaghetti comes from what was layered *around* Bevy to compensate for missing indirect lighting and non-physical sky/exposure overrides.

---

## 2. Root-Cause Diagnosis: Why Bugs Keep Appearing as Whack-a-Mole

Every recurring lighting quirk — the blue terrain sheen (`RO-16`), the blue indoor shade (`BG-675`), white vertical blocks on benches inside the seamless Hlaalu house (`indoors-options-2026-12-29.html`), darkened water reflections (`BG-279`), dark-bleeding curtains (`BG-281`/`BG-678`), broken auto-exposure in seamless rooms (`BG-676`), overcast/dusk brightness inversions, and abrupt 19:00–20:30 room brightness jumps (`BG-684`/`BG-686`) — stems from **two architectural splits**.

### Split A: Two Incompatible Indirect-Lighting Universes (3D Indoors vs. 2.5D Outdoors)

- **Separate interior cells** run genuine **3D hardware-ray-queried DDGI probes** (`ol_gi`, `ol_gi_bevy`), costing only **~0.08 ms** in Census Office (`openlands/docs/specs/gi.md`). They handle real wall/floor bounce, dynamic carried torches, and room enclosure cleanly.
- **Exteriors (which include seamless buildings like the Hlaalu house)** run **no 3D GI at all**. On 2026-12-09 (`gi.md` "Outdoors"), exterior DDGI was parked because `GpuBatchedMesh3d` wasn't wired into Solari's TLAS and BLAS builds lacked a per-frame budget. Instead, the engine built **O1 (`ol_surface_bevy/src/sky_visibility.wesl`, 468 lines)** — a 2.5D top-down heightmap raymarch.

That single 2.5D shortcut triggered a five-layer cascade of patches:

1. **Heightmaps cannot represent overhangs or rooms:** Added a bottom-up `UndersideFrame` capture pass + 32-bit elevation visibility bitmask (`sky_visibility.wesl`). Still mathematically incapable of representing more than one solid interval per column (breaks on two-story houses, furniture under roofs, balconies, docks, and interior walls hidden under roofs — producing the 0.2%–10.8% sky-leak blocks diagnosed on the Hlaalu house bench).
2. **O1 samples the opaque depth prepass, breaking non-opaque surfaces:**
   - **Water** read the dark riverbed's sky visibility (`BG-279`) → bolted a second raymarch layer into `sky_visibility.wesl` over up to 8 `RefractivePlanes`.
   - **Curtains / glass / blended meshes** read the dark room behind them (`BG-281`, `BG-678`) → bolted a **third** pass (`fill`) writing a 3D frustum sky-visibility volume bound at `@group(0)` binding 59 (`openlands/docs/specs/see-through-light.md`).
3. **O1 multiplies the blue sky cubemap down to `gi.sky.floor = 0.25` with zero real bounce light:**
   - Under clear daylight, the sky cubemap has ~4× more blue than red. Clamping occluded surfaces to 25% of the sky cubemap paints every shaded wall, alley, and seamless interior **blue** (`BG-675`).
   - Patched with `shade_bounce` (`vendor/bevy_pbr/src/render/pbr_functions.wesl:971-983`, `openlands/docs/specs/shade-bounce.md`), which swaps the floor tint to `view_map_from_below()` — an imaginary global `ground_albedo` blind to real room walls, wood, plaster, or sunlit surfaces.
   - *(The earlier terrain blue sheen `RO-16` was the sister symptom: flat blue night `AmbientLight` feeding Bevy's specular Fresnel lobe on terrain reflectance 0.5, patched via terrain reflectance 0.3 + vendor patch `N1` `AmbientLightSpecular(false)`.)*
4. **Fake daytime indoor brightness broke auto-exposure:**
   - Because `gi.sky.floor = 0.25` supplied ~90% of a seamless room's daytime light (`openlands/docs/specs/exposure-tonemap.md:120`), the camera meter could not distinguish a room from an overcast street.
   - Patched with `exposure.enclosed.*` (`BG-676`), casting **16 physics rays from the camera** (`mw_exterior_bevy/src/enclosure.rs`) to estimate an `enclosed` scalar and warp the exposure curve.
5. **Economic irony:** Exterior DDGI was parked to save ~0.6–1.0 ms GPU, and the engine ended up spending **0.89 ms GPU** on `sky_visibility` + underside depth views + water second march + translucent frustum volume + camera raycasts — paying the same cost for a leaky 2.5D approximation.

### Split B: Competing Non-Physical Sky Fills & Sun-Anchored Exposure

- **Three competing sky-fill sources:**
  1. Bevy's `AtmosphereEnvironmentMapLight` (clear sky only, until `env_clouds.rs`).
  2. `CloudAmbient` (up to **5,000 nits** of flat directional-less ambient in `ol_sky/src/fill.rs`) added so Overcast wouldn't be darker than night.
  3. `TwilightHold` (`ol_sky/src/fill.rs`) artificially scaling the night ambient floor *upward* with sun elevation to fight the exposure schedule during twilight.
  - When `sky.clouds.env.enabled` (`openlands/docs/specs/clouds-in-sky-light.md`) finally marched clouds into the sky cubemap, it double-counted `CloudAmbient`, requiring `DeckShare` + `thin_flat_light` to subtract it back out in the render world.
- **Anchored exposure fighting real geometry:**
  - `ol_sky_bevy/src/exposure.rs` uses a non-standard "anchored departure" formula (`EV = reference(sun) + f(metered - expected)`) with per-game fudge offsets (`exposure.expected.{day,horizon,night}`, `exposure.indoor.expected`).
  - Because it assumes *"outdoor worldspace = sunlit street"*, it fights storms, caves, and seamless houses. In `level-hlaalu-house` (`BG-686`), this combined with `exposure.min_ev100 = 4.5` (vs. indoor EV 7) caused a **40×** jump in on-screen lamp brightness between 19:00 and 20:30, while `shadow.sun.gate` simultaneously dropped sun shadow maps at ~19:30 (letting low sun leak through walls) and `shadow.lamp.day_gate` dropped lamp shadows by day.

---

## 3. Component-by-Component Audit

| Subsystem | Verdict | Evidence & Assessment |
|---|---|---|
| **Local Shadows v2 + 2D Persistent Shadow Atlas** (`ol_sky_bevy/src/local_shadows.rs`, `vendor/bevy_pbr/src/render/point_shadow_atlas.rs`) | **KEEP** | Industry-standard architecture (Unity HDRP mixed cached atlas, Doom 2016, HypeHype 2025). Shadowed 48 lamps simultaneously while beating 8 stock cubes on frame time and p99 (-2 to -3.5 ms). |
| **Lamp Shadow v1 + CW-4 Cube Cache** (`ol_sky_bevy/src/lamp_cache.rs`, `vendor/bevy_pbr/src/render/point_shadow_cache.rs`) | **DELETE** | ~3,000 lines of superseded code + 4 redundant per-face state structs (`Tile`, `ShadowAtlasManager`, `AtlasWritten`, `AtlasShadowFaceState`) still maintained next to v2/atlas. Planned for deletion in `local-shadows.md` L4; never deleted. |
| **Sun Cascades + Far-Cascade Hold + Bend Contact Shadows + Terrain Far Shadows** | **KEEP (simplify)** | Canonical open-world direct-shadow stack. **Fix:** `shadow.sun.gate` must never disable sun cascades while direct sun illuminance > 0 (prevents sun leaking through walls at dusk). Drop `ol_lamp_place_bevy` (40 physics rays/lamp every 2 s) once unified GI + `lamp_hours` handle day/indoor lighting cleanly. |
| **Interior DDGI (`ol_gi`, `ol_gi_bevy`)** | **EXPAND TO UNIFIED GI** | Clean Bevy-free core, 0.08 ms GPU in interiors. Natural foundation for a single world-wide indirect lighting system (see §4). |
| **Outdoor Sky Visibility O1 + Undersides + Water Layer + Translucent Volume + `shade_bounce`** (`ol_surface_bevy/src/sky_visibility.*`) | **RETIRE** | Five stacked 2.5D patches costing ~0.9+ ms GPU. Inherently broken for seamless 3D interiors and multi-story geometry. Keep at most a stripped-down single-pass version as a Low/non-RT fallback if needed. |
| **Sky Env Map + `env_clouds.rs` vs. `CloudAmbient` + `TwilightHold`** (`ol_sky/src/fill.rs`, `ol_atmos_bevy/src/env_clouds.rs`) | **UNIFY** | Make the sky cubemap (atmosphere + marched clouds + night airglow/moon) the **single source of truth** for sky light. Delete `CloudAmbient`, `TwilightHold`, and `DeckShare`. |
| **Anchored Exposure + `exposure.enclosed` Raycasts** (`ol_sky_bevy/src/exposure.rs`, `mw_exterior_bevy/src/enclosure.rs`) | **REPLACE** | Replace with standard histogram auto-exposure (smooth artist compensation curve over metered EV100) + **Local Exposure** (bilateral grid). Delete camera enclosure raycasts. |
| **Vendored `bevy_pbr` (828 patch hunks)** | **PRUNE** | Keep genuine upstream bug fixes (`#26234–#26237` DLSS, `#26432` bindless, `#26208` optical depth, `#26210/#26211` pre-exposure) and core missing engine primitives (`GpuBatchedMesh3d`, 2D shadow atlas, pipeline precache, `GI_PROBES`). Delete CW-4, O1/see-through/shade-bounce bindings, and unaccepted dead switches to keep Bevy 0.21+ upgrades survivable. |

---

## 4. Grounding in Modern Computer Science (2024–2026)

Four architectural pillars define current real-time open-world lighting (SIGGRAPH 2024–2026 *Advances in Real-Time Rendering*, GDC, GPUOpen):

### Pillar 1: One Unified 3D Cascaded Indirect-Lighting Field (No Indoor/Outdoor Split)
Both **idTech 8** (*DOOM: The Dark Ages*, Tiago Sousa, SIGGRAPH 2025 "Fast as Hell") and **Anvil** (*Assassin's Creed Shadows*, Melino Conte & Luc Leblanc, SIGGRAPH 2025) solved dynamic 60+ fps open worlds with seamless interiors using the same core pattern:
- **Camera-centered toroidal 3D probe cascades** (e.g., 4–5 cascades of 16×8×16 probes at 1.5 m → 32 m spacing; toroidal scrolling avoids reconvergence hitches as the player moves).
- **DDGI irradiance + Chebyshev visibility moments** (Majercik et al. 2019), updated at a fixed per-frame ray budget (~512 probes/frame × 32–64 rays), feeding back into itself for multi-bounce diffuse GI.
- **Tracer decoupling (hardware + software portability):**
  - **High / Medium (RT hardware — RTX 2000+, RX 6000+, Arc, Apple M3+):** Hardware ray queries against static+terrain TLAS (exact mechanism `ol_gi_bevy` already runs).
  - **Low / Non-RT fallback:** Swap *only* the ray-tracing backend behind the same probe atlas to **Sparse Distance Fields** (AMD **Brixelizer / GI-1.0**, GPUOpen 2024, compute-only, no RT cores) or a coarse voxel clipmap — the pixel shader and probe representation remain identical.
- **Near-field detail & thin walls:** Pair world-space cascades with **GTAO + bent normals** (or a short-range 1-ray/px screen-space/RTGI pass, as in *AC Shadows* / UE5 Lumen) to handle 0–1 m crevices and thin modular walls without light leaks.
- **Why this kills five hacks at once:** Sky occlusion, room enclosure, colored wall/floor bounce, dynamic torch/lamp bounce, water indirect light, and translucent curtain indirect light all sample **one** 3D field. Seamless houses require zero special cases.
- **Note on 3D Radiance Cascades (Sannikov / Path of Exile 2):** Deterministic, zero-noise, zero-temporal-lag solution to the penumbra theorem — compelling for 2D and screen-space near-field GI, but full 3D world-space open-world RC still has steep VRAM/bandwidth and merge-parallax tradeoffs compared to production-proven cascaded DDGI + world radiance caches. Track as a future near-field upgrade, not an immediate open-world backbone.

### Pillar 2: Single Source of Truth for Sky & Atmosphere
In **UE5** (`SkyAtmosphere` + `SkyLight`), **Unity HDRP** (`VolumetricCloudsSky` + `SkyManager`), and **Decima**:
- One time-sliced sky cubemap holds atmosphere + volumetric clouds + night airglow/moon.
- Flat `AmbientLight` outdoors is **zero** (night readability lives in physical airglow/moonlight + exposure floor, never a second flat light bolted onto `pbr_ambient.wesl`).
- Surfaces, GI probe sky-misses, water, and fog all read that same sky irradiance. Weather transitions and dusk remain mutually consistent by construction.

### Pillar 3: Standard Auto-Exposure + Bilateral Local Exposure
Shipped open-world engines with seamless interiors (**Ghost of Tsushima** [Patry, SIGGRAPH 2021], **UE5**, **Unity HDRP**) do **not** anchor exposure to a predicted clear-sky sun schedule or cast camera enclosure rays:
- **Histogram Auto-Exposure** with a smooth artist compensation curve over metered EV100 + `min_ev100` clamp. Once real 3D GI makes a room genuinely 4–6 stops darker than a sunlit street (rather than 90% flat `gi.sky.floor`), the eye adapts naturally when crossing a doorway.
- **Local Exposure (Bilateral Grid, ~0.25 ms)** before tonemapping (already specced in `openlands/docs/specs/exposure-tonemap.md` Slice 3) compresses doorway/window dynamic range so outdoors doesn't blow out to pure white while indoors stays readable.
- *(Note on non-lighting seamless-interior concerns: fog, wind, and rain-audio attenuation inside open-world buildings are genuinely separate from indirect lighting — as RDR2 and CryEngine show, those use either a coarse 3D enclosure/signed-distance volume or per-building interior masks, NOT a 2.5D sky-visibility heightmap.)*

### Pillar 4: Direct Local Shadows — Keep Atlas, Watch Stochastic RT
- Your **2D Persistent Shadow Atlas (Local Shadows v2)** + **Bend Contact Shadows** is already at the modern raster state of the art.
- Future optional upgrades: **Bend Screen-Space Shadows** for lights beyond the shadow-map budget (zero extra render views), or stochastic RT direct shadows (**UE5 MegaLights**, SIGGRAPH 2025; *Cyberpunk 2077* RT local shadows) on the Ultra/RT tier. Do not rewrite local shadows today — simply delete the dead v1/CW-4 layers.

---

## 5. Recommended Consolidation Roadmap (3 Phases, No Big Rewrite)

### Phase 1 — Subtraction (Zero Visual Change, Immediate Maintenance Relief)
1. Delete local-shadow v1 (`ol_sky_bevy/src/lamp_cache.rs`, 2,155 lines) and CW-4 (`vendor/bevy_pbr/src/render/point_shadow_cache.rs`, 832 lines); unify per-face state into one struct.
2. Fix `shadow.sun.gate` so sun cascades stay active whenever direct sun illuminance > 0.
3. Freeze new `off`-by-default 2.5D lighting patches (`shade_bounce`, `see-through-light`, `exposure.enclosed`) pending Phase 2.

### Phase 2 — Unified Indirect Lighting (Cascaded 3D DDGI Everywhere)
1. Solve the two narrow engineering blockers from `gi.md`:
   - Feed `GpuBatchedMesh3d` static cells and coarse terrain proxy meshes into the RT TLAS.
   - Add a per-frame BLAS build time budget (1–2 ms) so exterior cell streaming never hitches.
2. Extend `ol_gi` / `ol_gi_bevy` from one static interior box to **3–4 toroidal camera-following cascades** (reusing the existing octahedral atlas, Chebyshev visibility, and `GI_PROBES` shader).
3. Validate in `level-hlaalu-house` and `balmora` (day, dusk, storm, night), then **retire** `sky_visibility` O1, `UndersideFrame`, `RefractivePlanes` sky march, `see-through-light` volume, and `shade_bounce` — reclaiming ~0.9+ ms GPU and stripping hundreds of vendored lines.

### Phase 3 — Single-Source Sky & Standard Exposure
1. Promote `sky.clouds.env` as the sole sky light; delete `CloudAmbient`, `TwilightHold`, and `DeckShare`.
2. Replace sun-anchored exposure + `exposure.enclosed` raycasts with standard histogram auto-exposure + Patry bilateral Local Exposure (`exposure-tonemap.md` Slice 3).
3. Handle **non-lighting** seamless-room shelter (volumetric fog carving, wind, rain audio) cleanly via a single lightweight enclosure signal (either derived from the same 3D GI probe sky-hit fraction or per-building volumes, never a 2.5D heightmap).
