# Visual checks: global illumination (`openlands/docs/specs/gi.md`)

### GI-1: Dynamic probe GI, Census office (slices 1-2)
- Kind: game location, High preset, raster. Run: `.\scrib view "Seyda Neen, Census and Excise Office"`;
  A/B live with the console (backquote) `flip gi` (or start with `--off gi`). Log: `gi: volume AxBxC probes at S m (worldspace ...)`,
  then `gi: probe_update N ms, ...; lights 21 (0 changed), sun no` once per second.
- Look for: warm bounce on walls, ceiling and under tables near the candles and lamps (stronger than `--off gi`);
  a carried torch's bounce follows it within a few frames; no black or flat-coloured box over the room, no flicker
  or crawl; after a door into another interior, that room lights without a dark flash once the fade lifts. Known limits: light
  leaks through thin walls, a volume fitted to the cell bounds (outside it: today's ambient).
- Status: partial (owner 2026-11-02): toggling GI barely changes the room; with `--ambient 0 --range 1.5` the difference exists but is mild (a bit more in dark areas). Diagnosis: `.sessions/gi-weak.md` (cell ambient + unshadowed long-range lamps swamp a physically small bounce). Exterior fps drop is not the GI (SH-22).

### GI-2: DDGI visibility sampling, Census office (slice 3)
- Kind: game location, High preset, raster. Run (dev exe): `powershell -File scrib/tools/run_dev.ps1 view "Seyda Neen, Census and Excise Office" --resolution 1280x720`;
  A/B with `flip gi` in the console or a second run with `--off gi`. Log: `gi: volume traced, sampled by the PBR shader (DDGI probes)`,
  then `gi: probe_update N ms, 512 probes, 32768 rays, atlas 105x21 tiles; ...` once per second; no `naga`/`wgsl`/validation error.
- Look for: no light leaking through the floor or walls of the office (no glow under walls, no bright patches in the
  rooms next to a lamp's room); bounce reaches the corners and under tables; no black blotches or blocky 2 m steps;
  compare `--off gi`. Known limits: hard switch to today's ambient at the volume's edge, no specular occlusion yet.
- Status: partial (owner 2026-11-02): no blotches or flicker seen, but the GI is too weak to judge leaks; revisit once it is visible.


### GI-lampbody: lamp bodies don't light twice at GI hits, ambient floor 0.1, Census office
- Kind: game location, High preset, raster. Run (dev exe): `powershell -File scrib/tools/run_dev.ps1 view "Seyda Neen, Census and Excise Office"`;
  stand with the chandelier (or a lantern) in view and A/B with `flip gi` in the console. Log: no `naga`/`wgsl`/validation error.
- Look for, GI on: the warm bounce on the ceiling and walls right around a lamp is less hot than before (the flame mesh
  no longer adds to its own point light in the probes), while the room fill elsewhere stays; the lamps themselves still
  glow exactly as with GI off. Unlit corners are dim but not pitch black (interior ambient floor 0.1).
- Tune live: `render.gi_ambient 0` / `0.1` / `0.2` compares the floor; report the value you like.
- Status: awaiting owner.

### GI-sky-1: outdoor sky light blocked in enclosed places (gi.md O1, with the undersides)
- Kind: test scene, dev build. Run: `bash scrib/tools/owner_launch.sh scene level-sky-light` (brief first: `--brief scene level-sky-light`).
  Grey ground at clear noon, clock stopped, no NPCs. Second look: a hall 24 m deep, open at one end, on the left of the start; eye adaptation on
  (`exposure.mode auto`, `exposure.expected.day` 2.4 for open ground), `gi.sky.floor` 0.1 (default 0.25). Also an alley, an eave, a bridge, a roof on four posts.
- Keys: Alt+5 sky light, Alt+6 eye adaptation (both start on); Insert opens the panel: strength, floor, how far the eye opens.
- Do: walk to the back of the hall, wait 5 s, turn round, walk out; again with each key off.
- Questions: From the sun, is the inside of the hall dark enough? At the back, do your eyes open up enough? Is the daylight outside blown out the way you
  wanted? Any flicker, halo or sudden change while walking?
- First look (owner 2026-12-09, e8af9da9, exposure fixed, floor 0.25, no hall): "still not where I wanted it to be. I expected blown out light and dark
  patches, to have a significant eye adaption in dark areas (maybe these areas are not big enough to be very dark)"; "not sure what the stall is".
- Reachable (headless, `level/sky_light_tests.rs`): the level loads, its parts are shelter casters and the ground is not, the camera is a surface
  weather camera, the keys flip `gi.sky.enabled` and `exposure.mode`. Not proven: the look; the GPU pass on a level (the alley test with a GPU is `the_alley_is_darker_than_open_ground`).
- Second look (owner 2026-12-09, 70b9b7d2): "okay now it works inside the tunnel". The four questions were not answered one by one.
- Status: works in the test level (owner 2026-12-09); open: a real town (Balmora, noon, broken clouds), then the default can go on.
- Real town (2026-12-13): `scene balmora-sky-light`, Balmora noon `--weather cloudy`, eye height by the Odai bridge (ph-balmora-colliders'
  camera lowered; canal and stairs in view, arches not checked), same flags and kit as the level. Reachable: `mw_devtools_bevy` `look_reach_tests`.
- Balmora look (owner 2026-12-13, 5e8bb2d8): "sky occlusion is very nice but it's messing up the water big time (especially under the
  bridges)" (BG-279). Diagonal bands on a house wall seen in the same run (BG-280; owner: not gone with Alt+5, so not the sky occlusion).
- Water fix 10ba7a3f (owner 2026-12-13): "yes it's fixed".
- Status: confirmed in a real town; `gi.sky.enabled` on by default 2026-12-14 (owner); next: cost per preset (`perf ab`).

### GI-through-1: light on see-through things (see-through-light.md, BG-678)
- Kind: test scene, dev build. Run: `bash scrib/tools/owner_launch.sh scene level-see-through`. 11:00, clear, exposure fixed; starts with new and the screen as real cloth.
- Panel (Insert), no keys: light today / new, folding screen see-through / real cloth, cameras.
- Do: camera both, switch the first row and watch the middle of the panel; the screen see-through, the same; real cloth again; the two cameras in the hall.
- Questions: Is the dark patch in the panel gone with new? Does the folding screen look right as real cloth? In the hall, are both as dark as the room?
- Reachable: `mw_exterior_bevy` `level/see_through_tests.rs`. Status: owner PASS 2026-12-28 ("yes it's solved", after gating `LOAD_PREPASS_NORMALS` / `CONTACT_SHADOWS` on `depth_write_enabled`). Next: `ab gi.sky.volume.enabled false,true` for the cost.

### GI-shade-1: the colour of the shade by day (shade-bounce.md, BG-675)
- Kind: test scene, dev build. Run: `bash scrib/tools/owner_launch.sh scene level-shade-colour`. The level of GI-sky-1, grey, clear noon, exposure fixed, starts with new.
- Panel (Insert), no keys: today / new, sunlight thrown back (0 at the start), light left where no sky is seen, cameras.
- Do: alley, eave, bridge; switch today / new in each; then the sunlight slider from 0 to 2 with new on.
- Questions: Is the blue sheen gone, or weak enough? Which number on the sunlight slider looks right? Does anything look worse: too brown, too bright, flat?
- Measured (GPU test, grey): alley blue / red 4.1 -> 2.0 at the same light, 1.3 and 2.3 x the light with the slider at 1. Open ground does not change.
- Reachable: `mw_devtools_bevy` `look_reach_tests` `the_shade_scene_switches_the_colour_of_the_shade`.
- First look (owner 2026-12-27, `level-shade-colour`): "huh that wasn't the good test place to see the effect". Moved to where they saw the sheen:
  `bash scrib/tools/owner_launch.sh scene level-shade-house --profile hlaalu-house --cache "C:\\Users\\leogloglo\\AppData\\Local\\scrib-hlaalu-house\\bake"` (11:00, sunlight starts at 1).
- Status: awaiting owner. After a yes: `ab gi.bounce.enabled` for the cost, then the default.

### GI-v2-1: Unified zero-bake cascaded DDGI — thin walls, windowed room, overhang, two-story (`lighting-v2.md` Stage 3)
- Kind: test scene, dev build. Run: `bash scrib/tools/owner_launch.sh scene level-gi-rooms` (clear noon, starts inside the 0.15 m thin-wall sealed box with `gi.cascades.enabled=true`).
- Panel (Insert) / Key: `Alt+5` flips live between **Cascaded DDGI (new)** and **O1 heightmap (old)**; panel also has `Probe relocation & backface seal`, `DDGI intensity`, `DDGI ambient floor`, and camera picker (`sealed-inside`, `sealed-outside`, `window-inside`, `overhang`, `two-story-lower`, `two-story-upper`).
- Do:
  1. In `sealed-inside`, flip `Alt+5` (DDGI vs O1) and flip `Probe relocation & backface seal` off/on.
  2. Visit `window-inside`, `overhang`, `two-story-lower`, and `two-story-upper`; flip `Alt+5` in each.
- Questions:
  - In `sealed-inside` with Cascaded DDGI (new): is the 0.15 m sealed box dark with zero sky/sun leak on walls, white block, or metal block?
  - In `window-inside`: is there a natural daylight gradient from the window, warm bounce off the orange floor onto the ceiling, and a visibly lit warm lamp at noon?
  - In `overhang`: is the shade warm/neutral without blue sheen?
  - In `two-story-lower` vs `two-story-upper`: is the lower room under the second-story slab shaded independently of the bright upper story?
- Reachable (headless): `mw_exterior_bevy` `level::gi_rooms_tests` (all 4 rigs, 0.15 m walls, exact Solari BLAS attribute layout on every spawned mesh, kit + scenes wiring).
- Status: **FAIL** (owner 2026-12-29, branch `refactor/lighting-v2` at `c3e5e7afd` / `7b74bd20d`):
  - Z-fighting fixed, grey room mist removed, metal block in `sealed-inside` dark, and `gi/probe_update` measured ~0.10 ms.
  - **Still broken:**
    1. `sealed-inside` does not read as pitch black: hairline corner leaks along the 0.15 m roof/wall junctions + auto-exposure boosts the dark room unbounded (`metered EV100 2.09`, `camera 6.15`).
    2. Viewing the open windowed room from outside shows a visible pattern at the wall/roof seam that disappears/changes as you walk closer (cascade handoff / coarse cascade bias across walls).
    3. Visible lighting/"texture" change on walls when walking closer/farther (Cascade 0 ↔ Cascade 1 transition).

### GI-v2-2: Unified cascaded DDGI + single-source sky IBL + Patry local exposure in the seamless Hlaalu house (`lighting-v2.md` Stages 3 & 4a/4b)
- Kind: test scene, dev build. Run: `bash scrib/tools/owner_launch.sh scene level-hlaalu-gi --profile hlaalu-house --cache "C:\\Users\\leogloglo\\AppData\\Local\\scrib-hlaalu-house\\bake"` (11:00, clear, starts in `new inside` with `gi.cascades.enabled=true`, `sky.clouds.env.enabled=true`, `exposure.local.enabled=true`).
- Panel (Insert) / Keys: `Alt+5` flips live between **Cascaded DDGI (new)** and **O1 heightmap (old)**; `Alt+6` flips **Patry local exposure**; panel also has `Exposure mode` (`standard` vs `auto`), `Single-source sky IBL`, `DDGI probe relocation`, local exposure highlight/shadow sliders, hours (`Morning 08:00`, `Noon 12:00`, `Evening 19:00`, `Night 23:00`), weather, and camera picker.
- Do: inside the remade Hlaalu house (`new inside`, `new window from inside`), flip `Alt+5` and `Alt+6` and try `Exposure mode: standard`; walk out to the street (`new door`, `new street`) and back in; test `Noon 12:00`, `Evening 19:00` (check for the old 18:00-19:00 sun-gate jump), and `Rain`.
- Questions:
  - With Cascaded DDGI (new): is the blue sheen on indoor wood/furniture gone, and do the lamps read clearly indoors?
  - Looking out the doorway/window (`new window from inside`) with `Alt+6` (Patry local exposure) on vs off: is the bright street legible without halos or washed-out indoor shade?
  - Walking between the street and the room (try `Exposure mode: standard` vs `auto`): is adaptation smooth without `exposure.enclosed` raycasts?
  - At `Evening 19:00` / dusk: is the abrupt lighting jump (`BG-686`) gone?
- Status: **FAIL** (owner 2026-12-29, branch `refactor/lighting-v2` at `7b74bd20d`, `gi/probe_update` ~0.11–0.13 ms on 404 meshes):
  - **Broken visually across multiple systems:**
    1. **Randomly moving, sharp-cut dark shadow patches indoors** on floor/rugs/furniture (persisted after `7b74bd20d`; changed appearance slightly but still severe; unaffected by Patry/IBL/relocation toggles). Likely caused by the hard `1e-6 → 0.25×` B4 fallback step in `gi_probes.wesl:196-205` combined with rotated-ray probe visibility/backface variance (also flagged in Opus 5.6 re-review item 1).
    2. **Conflicting systems on see-through cloth** (room divider screen): works intermittently / sometimes barely works (`see-through-light` O1 volume + `effective_sky_vis` + DDGI interaction).
    3. **Night outdoors completely overblown + two darker camera-following squares on the ground** (visible cascade footprints — Cascade 0 / Cascade 1 boxes — darker than the overexposed surrounding ground outside the cascades, likely `exposure.mode=standard` / `Patry local exposure` / DDGI vs environment-map mismatch at night!).
  - **Remaining Opus 5.6 re-review items on `7b74bd20d` (verdict: PASS WITH FIXES, code-only):**
    1. `gi_probes.wesl:196-205`: hard `1e-6` → `0.25×` step and visibility-ignoring `fb_sum` leak (skips coarser cascades); needs smooth blend after walking coarser cascades.
    2. `particles.wesl:161-168,183` (and `terrain.wesl:382`, `water_material.wesl:550`): missing `gi_probe_sky_occlusion_enabled()` gate on separate-interior ambient floor.
    3. `ol_gi_bevy/src/render.rs:683-699`: same-worldspace teleport flashes GI black for 4–16 frames while probes re-trace; also order `prepare` `.after(prepare_raytracing_scene_bind_group)` and cap second-bounce bias in `probe_update.wesl:200`.
    4. Minor: one-sided backface EMA hysteresis for inactive probes (`probe_update.wesl:396-400`), CPU twin `ddgi.rs` still at 0.25 threshold, valley/translucent fog not GI-occluded, triplicated air-visibility shader helper.
  - **Do NOT proceed to Stage 4c (O1 retirement)** until all visual failures above are diagnosed cleanly from first principles and re-verified by the owner.
