# Lighting and material architecture audit, 2026-12-29 (Opus)

Read-only audit: code, wiki, ledgers, specs, vendored patches. Nothing was built, run or measured for it; every number is an earlier
reading, cited. "Derived" marks my arithmetic on those readings. The Gemini audit was not opened.

## 1. Diagnosis

**You are right about indirect light, and mostly wrong about the rest.**

- **Direct light, sun shadows, atmosphere and clouds are real engineering.** Complicated, but they follow known techniques.
- **Indirect light has no model.** Nothing in the engine knows how much light reaches a point that does not see the sky. A constant stands in
  for it, and each quirk has been repaired by a new term, switch or special case around that constant.
- **The lamp shadow stack has the right design with its old versions still attached.** That is clutter, and it does not explain the quirks.

The central number: in the Hlaalu room at 11:00, clear, lowering `gi.sky.floor` from 0.25 to 0.03 dropped the metered light from EV 10.26 to
8.12 (`docs/ledger/sky-weather.md:6`). Derived: **about 88 % of the light in that room at noon is the invented constant**. It is not window
light, bounce or lamps. (The meter is a trimmed log average, so treat this as an estimate.)

## 2. Why the lights seem to come on in the evening

Same ledger line, room metered with and without lamps:

| Time | With lamps | Without | Derived: what the lamps add |
|---|---:|---:|---:|
| 11:00, thunderstorm | 7.67 | 7.60 | **5 %** |
| 20:00 | 3.96 | 3.61 | 27 % |
| 23:00 | 0.12 | -2.41 | **480 %** |

The lamps hardly change. False sky light drowns them by day, and when it fades at dusk they appear. This fits your LH-1 report
("light the candles, but not their associated lights"), and it holds whatever the camera does. You were right to reject the eye as the cause.

What adds to it:
1. **The eye.** In the storm the room metered 7.67 while the camera stood at 12.62, about 5 stops too dark, because it is anchored to the
   street's sun schedule (`ol_sky/src/exposure.rs:406`). Secondary, but real.
2. **The lamp switch in this scene.** `interact.lamp_hours` is on or off at one night edge, spread over only 6 real seconds
   (`lamp-hours.md`, Tunables). It is off in the game and on in this level.
3. **Two shadow gates that treat the room as a street.** The lamp gate compares a lamp with sun and moon on *open level ground*
   (`ol_sky_bevy/src/shadow_budget.rs:345`, `:609`), so lamp shadows can arrive at dusk. The sun gate removes the sun's maps around 19:30
   (`docs/bugs.md:514`). Neither was measured for where the shadows fall.

## 3. Root causes of the recurring quirks

**A. Four stand-ins for one missing quantity.** The sky's environment map, which has no clouds in it; a flat cloud term of up to 5000 nits
(`ol_sky/src/fill.rs:50`); a night and dusk floor (`fill.rs:140`); the 0.25 floor (`ol_surface_bevy/src/sky_visibility.rs`, source `Guess`).
They were tuned against each other, so correcting one exposes the next. The blue sheen was the floor handing out the sky's own blue (BG-675).

**B. A top-down height map cannot describe a room.** `sky_visibility.wesl` holds one underside and one top per column. `gi.md` lists the limits
itself: furniture under a roof, a lower eave under a higher one, floors that are meshes. It is sound for streets and eaves. The pale blocks
on the bench are this limit, so finer settings will not remove them.

**C. Properties of a place are decided by the camera.** `exposure.enclosed` asks whether the *camera* is inside. The uncommitted
`gi.sky.floor_inside` goes further: it changes the sky light of **every pixel on screen** when the camera steps in, so shade in the street seen
through the door darkens too. Light at a point must not depend on who looks at it.

**D. Ambient light is written several times.** The main path is good: terrain, grass, rocks, skin, impostors and proxies all call
`apply_pbr_lighting`. The exceptions, found by reading:
- NIF particles never read sky visibility (`mw_assets/src/shaders/particles.wesl:152-176`), so smoke in a closed room takes the full sky.
- Sand adds the flat ambient unoccluded (`terrain.wesl:396`).
- Shore foam takes ambient and sky unoccluded (`water_material.wesl:533-544`).
- Water subtracts a copy of the environment reflection (`water_material.wesl:398-423`) that lacks the new bounce factor, so **turning on
  `gi.bounce.enabled` should bring back a form of BG-279** on water.
- Fog adds the flat ambient and knows no roofs (`fog_light.wesl:55`).

**E. Screen-space storage for a world-space fact.** Visibility lives per depth-prepass pixel. Water needed a second layer (BG-279), cloth and
glass a third volume (BG-678, BG-281). A world-space field needs none of these.

**F. Decisions left open.** Built and off in the game: `gi.bounce`, `gi.sky.volume`, `exposure.enclosed`, `interact.lamp_hours`,
`shadow.lamp.day_gate.by_sight`, `sky.clouds.env`, `render.specular_aa`, `render.night_vision`. A look verdict on one is taken with the others
missing. A search finds roughly 290 lighting tunables declared in code.

## 4. Why GI "doesn't seem to do a lot"

Because it is almost never running:
- Volumes are made only for worldspaces that load whole; exteriors get none (`mw_exterior_bevy/src/gi_volume.rs:94`). The Hlaalu house is in
  the exterior.
- The plugin is not even added when the game starts outdoors (`exterior.rs:600-604`), so **interiors entered later have no GI either**.
- It is on for High and Ultra only (`graphics_presets.ron:124-128`).

The probe code is a sensible DDGI implementation and looks cheap: 0.05 to 0.15 ms for 512 probes and 32,768 rays in the Census office (`gi.md`,
slice 2 run; one small interior, update pass only). Sky visibility costs **0.89 ms** on High (`frame-budget.md:69`) against its own budget of
0.3 ms (`gi.md`, O1).

## 5. Verdict by component

| Component | Verdict | Reason |
|---|---|---|
| Bevy PBR, GPU clustering | **Keep** | Solid base; one shared lighting function |
| Sun cascades, PCSS, far terrain shadow | **Keep** | Standard split. Finish `shadow.sun.anchor` (BG-522); remove the stepped sun if it passes |
| Contact shadows | **Keep** | Capped at 8 lamps |
| Lamp shadows v2 with 2D atlas | **Keep** | Cached static layer plus live movers |
| Lamp shadows v1, cube cache, batched cube pass | **Delete** (planned as L4) | `point_shadow_cache.rs` 832 lines; `lamp_cache.rs` 2,155, partly shared with v2, so separate first |
| Lamp and sun shadow gates | **Simplify** | Compare with light at the lamp's place, or drop: lamp shadows at noon cost under the noise (BG-120) |
| Atmosphere patches, haze shadowing | **Keep** | Fix real gaps. Delete the rejected arms `sky.aerial.shadow`, `sky.shafts` |
| Clouds and fog | **Keep**, one change | Fog must read the indoor field |
| Flat cloud ambient | **Replace** | Put the clouds into the environment map (`sky.clouds.env`, built, off) |
| Dusk and night floor | **Simplify** | One artistic night floor, occluded like the sky |
| `sky_visibility` | **Replace as the source, keep as far fallback** | Causes B and E |
| `gi.sky.floor`, `floor_inside`, `gi.bounce`, `gi.sky.volume` | **Delete once replaced** | Four patches on one constant |
| DDGI probes (`ol_gi`) | **Keep and extend** | Right method, wrong coverage |
| Exposure, pre-exposure | **Keep the core** | Take "inside" from the field; delete the 16-ray camera test |
| Tonemapping | **Keep** | No evidence that it causes these faults |
| Materials (sheen, light through, skin) | **Keep** | Local, compiled out when unused |
| Weather, sky visibility and moss in one binding group | **Split** | Indirect light should not depend on the weather system |
| Vendored `bevy_pbr` | **Reduce** | 828 patch markers in 64 files; `light.rs` is 4,738 lines |

Starting again from stock Bevy is not worth it: its sky environment map has no occlusion, so it lights a closed room fully.

## 6. What shipped engines do

Opened by a research agent of this audit, not by me. "Snippet" = seen only in a search result. No source gives figures for a 4060 laptop.

| Engine | Method | Published cost | Rooms and leaks | For us |
|---|---|---|---|---|
| [Ghost of Tsushima](https://advances.realtimerendering.com/s2021/jpatry_advances2021/index.html) | Baked sky-visibility and bounce probes, relit live | Not found for probes | **Probes tagged inside or outside; surfaces carry an interior mask** | Closest match, no ray tracing |
| [Unity probe volumes](https://docs.unity.com/en-us/engine/current/manual/lighting-overview/lighting/probevolumes/probe-volumes-change-lighting-at-runtime/skyocclusion) | Baked probes, sky occlusion times live sky | None | [Layer masks, bias, probe offset](https://docs.unity.com/en-us/engine/current/manual/lighting-overview/lighting/probevolumes/fixissues/troubleshoot-light-leaks) | Same idea |
| [Far Cry 4](https://archive.org/stream/GDC2015McAuley/GDC2015-McAuley_djvu.txt) | Probes *plus* a top-down height map | Height map 0.28 ms, full-screen 0.98 ms (PS4) | Not covered | **We took the height map without the probes** |
| [DDGI / RTXGI](https://raw.githubusercontent.com/NVIDIAGameWorks/RTXGI-DDGI/main/docs/DDGIVolume.md) | Ray-traced probes with distances | By budget | Walls without thickness leak | Ours, indoors only |
| [AC Shadows](https://advances.realtimerendering.com/s2025/content/Advances%202025%20-%20Raytracing%20the%20world%20of%20Assassin's%20Creed%20Shadows.pdf) (snippet) | Ray-traced probe cache | 1.03 ms probe tracing, PS5 | Blocker meshes, filtering | Model for layer 2 |
| [Unreal Lumen](https://dev.epicgames.com/documentation/unreal-engine/lumen-performance-guide-for-unreal-engine) | Surface cache plus tracing | 4 ms at 60 fps, 1080p internal, consoles | Needs walls of 10 cm or more | Too dear |
| [MegaLights](https://dev.epicgames.com/documentation/unreal-engine/megalights-in-unreal-engine) | Sampled direct light | - | - | Not for forward rendering, which we use |

My conclusion: the engines nearest to our constraints store sky visibility **in the world** with an explicit inside/outside mark.
Marking legacy or modded content automatically is unproven, so a maker must be able to correct it by file.

Outside research on shadows, exposure and Bevy's roadmap was not finished; those verdicts rest on this repo alone.

## 7. Recommendation: one indirect light field

Every shader and system asks one function about a **world position**, never about the camera or a pixel:

`indirect(position, normal, reflection) -> diffuse light, share of sky seen, reflection occlusion, indoors 0..1`

1. **Layer 1, all hardware: sky visibility probes.** Per cell, a sparse grid of directional sky visibility with an inside/outside mark, traced
   against real triangles when content is baked, multiplied by the live sky. Doors scale the probes behind them.
2. **Layer 2, High and up: bounce and lamp light.** The existing DDGI probes in camera-following cascades.

The "room map" of `indoors-options-2026-12-29.html` is the same data. Build it as this field, not as a separate system.

**Main risks.** Thin walls leak between probes, hence the mark. Outdoor ray tracing is blocked today: Solari cannot read the static batches,
and BLAS builds have no per-frame budget (`gi.md`, "Outdoors"). That is why layer 1 comes first.

| # | Step | Done when |
|---|---|---|
| 0 | Stop adding indoor switches. Do not commit `gi.sky.floor_inside` | - |
| 1 | Prove it on synthetic levels: closed box, box with a window, eave, two-storey house | The closed box gets no sky light, from any camera position |
| 2 | One indirect function; move particles, sand, foam, water and fog onto it | No other shader reads ambient or the sky map for lighting |
| 3 | Layer 1 behind it, then the Hlaalu house, old and new on one switch | Your look, and cost within today's 0.9 ms |
| 4 | Clouds into the sky map; remove the flat cloud light and floors; then tune exposure **once** | One ambient source by day, one night floor |
| 5 | Lamps judge need by light at their own place, spread over minutes, with a short fade | LH-1 |
| 6 | Delete lamp shadows v1 and the rejected arms | Independent, any time |
| 7 | GI plugin on outdoor starts too, then cascades outdoors | Interiors entered from the street have GI; cost measured |

Expect rooms to look **too dark** after step 3: the false light is gone. Answer that with windows, lamps and bounce, not a new floor.

## 8. Decisions for you

1. **May sky visibility be computed in the one-time bake?** The GI decision of 2026-11-01 says no bake; the general rule allows a few minutes.
   *Suggestion: yes.* Otherwise only ray-tracing cards get correct rooms.
2. **How dark may a room without lamps be at noon?** *Suggestion: lit from windows and doors, with dim corners.*
3. **Pause single indoor fixes until step 3?** *Suggestion: yes*, including the open switches for bounce, inside exposure and lamp hours.

## 9. Not verified

- No game run, no new measurement, no judgement of any picture.
- The `gi.bounce` conflict on water and the particle, sand, foam and fog gaps come from reading shaders. Each needs a small test.
- The 88 %, 5 %, 27 % and 480 % are derived from single readings of one room.
- Cost and memory of the proposed field are unknown; step 1 measures them.
- Audited lightly: Solari path, water optics, texture and material conversion, far-field impostors.
