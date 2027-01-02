# Visual checks: lights

Open visual checks: lighting, night exposure, lamp light (LT-*, LM-*). Index and how-to: [`../visual-checks.md`](../visual-checks.md).

### LH-HALL-1: The light hall, one lighting problem a room (`scene level-light-hall`)
- Kind: test scene. Once: `bash scrib/tools/fetch_scene_files.sh`. Run: `bash scrib/tools/owner_launch.sh scene level-light-hall` (clear,
  8.23 h, camera `0-hall`, bounced light on, exposure auto). Panel (Insert): Room, Bounced light, its method (old: probe grid,
  new: a ray per pixel), Further bounces, Rays, Show, Lamps, Lamp shadows, Contact shadows, Exposure, Brightness.
- Log: `scene file ...zoo.glb: N meshes (...), N colliders, 12 lamps, 17 cameras, a sun`; no `naga`/`wgsl`/validation error.
- Look for, bounced light on and off: 1.4 dark on this side of the thin wall; 2.1 red and green on the white box and ball; 2.5 and 2.6 lit by
  bounce alone, no spots or flicker; 2.3 the sun's patch and its bounce. Then: which room looks most wrong?
- Known: the door, the circling lamp and the robot stand still; lamps' shadows are sharp whatever their size (2.2's plates should have soft ones);
  walls get little light just under a flat ceiling lamp; the sun and the sky are ours, not the file's strength; no clearcoat on the robot.
- Proven reachable: `mw_exterior_bevy` `level::scene_files::tests`.
- Status: **FAIL** (owner 2026-12-31, Medium): "There's so many leaks between walls and roof. The GI moves noticeably as we walk, it's bad." In that run the day
  gate left the 8 round lamps without shadows (computed, not measured); since then the scene sets `shadow.lamp.day_gate=false`. The GI is under review; no fix before it.
- New GI (`gi.gather.enabled`), first look, owner 2026-12-31, High: **leaks PASS** ("indeed there are no leaks anymore"); **grain FAIL**: bright specks where turning or moving reveals new surfaces, gone after a moment. Cause: the port left out two parts of Renzora's filter (`suppress_speck`, the wider blur below 4 frames of history). Walking, standing still, darkness: not answered yet.
- Second look, owner 2026-12-31, High, grain fix in: darkness **OK** ("it's alright"); grains "still there but they disappear faster"; "there is still flicker in the distance, on white materials I think"; "shadows swimming / shimmering in the corners". "Don't fix anything yet." From 02:07 on the strength was 3.00, from 02:11 the rays 1/4. Read, not measured: white noise per cell (no blue noise; what shipped games use for these rays is not checked), one middle pixel per cell, no history fix and no temporal stabilisation (AC slide 58), one random probe per hit, screen-space AO multiplied on top.
- Overhaul 2027-01-01: pre-exposed gather + >65k-nit clamp (no black snap on sunlit white), STBN blue noise + locked cell-center phase, SVGF `history_fix` + Catmull-Rom history + hit-distance-guided a-trous + sky-gated variance + smooth upsample, GTAO diffuse decoupled under gather, L1 ZH directional normal-map relief, `big_space`-invariant Solari `world_cache` 2nd bounce (`0.0000` 0.16 m box leak, ~1% parity with `gi.debug = reference`), blended glass skipped + alpha-masked cutout BLAS + `ray_cone.wesl` mips, and Forward+ glossy screen/RT reflections (`Reflections` on the panel).
- Third & fourth looks, owner 2027-01-01 / 2027-01-02 (`level-light-hall --quality high`, 2057e174e, `%TEMP%/bw-owner-2027-01-01-235613`; loading held 9.40 s with warm `composed-shaders.bin`, `gi/probe_update` ~0.32 ms, 188 BLAS meshes, 0 errors):
  - **2.1-bleed:** **PASS** ("yep").
  - **2.5-emissive & 2.6-cove:** **PASS** ("I'd say yes"; owner also compared `Show: reference` twice).
  - **1.4-leaks (thin wall):** **NEAR-PASS / minor nit** ("yeah almost, just a tiny teeny patch of light in a corner", BG-695).
  - **2.4-glossy (`gi.reflections.enabled`):** **PARTIAL / FAIL** — reflections show ("yeah"), "but there are black outlines" (BG-694).
  - **Camera motion (`Show: irradiance` & walking/turning):** **FAIL** — white grains remain gone, but "blotchy patterns are still there", "everytime the camera moves there are dark blotchy clouds everywhere and some distant shimmering" (BG-693). Owner: "don't fix anything, that's for another session. just take notes."
- Fifth look, owner 2027-01-02 (`level-light-hall --quality high`, BG-693 fixes in `ol_gi_bevy`, `%TEMP%/bw-owner-2027-01-02-145851`, loading held 11.53 s, `gi/probe_update` ~0.35 ms, 0 errors): **PASS on GI blotches & overall hall** ("much much better ! the blotches have almost entirely disappeared... Apart from that it seems that we're in a very good place"). Remaining nits parked in `docs/bugs.md`: soft faint distant shadow shimmer while turning ("a bit of shimmering / swimming faint shadows especially in the distance, and when turning the camera but it's soft. Probably some tuning (for later)", BG-693), and **BG-694** black reflection outline on the `2.4-glossy` donut and sphere ("there is still the black outline that is very visible").

### LH-STREET-1, LH-STREET-2: A Japanese lane, by day and at night (`scene level-street-day`, `scene level-street-night`)
- Kind: test scenes. Once: `bash scrib/tools/fetch_scene_files.sh`. Run: `bash scrib/tools/owner_launch.sh scene level-street-day`, then `...-night` (clear,
  8.69 h and 21.25 h, clock still, camera `lane`, bounced light on, exposure auto). Panel (Insert), the same in both: Quality, Camera, Bounced light,
  its method (old, new), Further bounces, Rays, Show, Reflections, Lamps, Lamp shadows, Contact shadows, Exposure, Brightness.
- Log: `scene file ...street.glb: 22 meshes (...), 22 colliders, 0 lamps, 4 cameras, a sun` (night: `5 lamps`, `a moon`); no `naga`/`wgsl`/validation error.
- Look for by day: the shaded side lit by the sunny side and the sky; clean shadows, no light through walls. At night: lanterns and windows light the
  lane around them, no spots or flicker; the rest dark but readable.
- Known: the middle lantern of each stack is a lamp with a sharp shadow, the other lanterns and the windows light through the probes alone; sun, moon,
  sky and exposure are ours, not the file's; base colour maps only, one roughness; nothing around the lane; `fly` stands still.
- Proven reachable: `mw_exterior_bevy` `level::scene_files::tests`, `quality_presets::tests::a_scene_panels_quality_row_switches_live`.
- Status: **FAIL** (owner 2026-12-31, High, by day and with the clock turned to night): "it had the same problem. A lot of swimming / moving GI." Overhaul 2027-01-01: L1 ZH + surface `world_cache` + STBN/Catmull-Rom gather + `ray_cone` mips + glossy reflections + Patry local exposure + cloud-marched sky IBL. Status: **awaiting owner**.

## Lighting: night exposure floor, point-light shadows (openlands `sky-lighting.md` "Exposure range", "Local-light shadows"; `.sessions/lighting.md`)

Shots in `shots/lighting/` (`before_night.png` / `night_old.png`: the old night; `night2.png`: floor 3.5 + night ambient 1;
`cave_in1*.png`; `torch_stage.png`).

### LT-2: Dark interior keeps its lights (`scene lt-cave`)
- Kind: game location. Run: `cargo dev scene lt-cave` (Addamasartus, mine tunnel).
- Look for: rock texture readable in the torch pools, the far tunnel dark but not black; the wooden beam and post
  shadow the rock (point-light shadows). A/B `--portals`: auto exposure meters this cave at the same level with or
  without the floor (luma 50.8 vs 50.4): the floor never darkens it.
- Status: partial, owner 2026-10-19 (round 9, scene lt-cave): lighting OK (rock readable, far tunnel dark not black); beam/post shadows only when very close, and very grainy (SH-13).

### LT-3: Point-light shadows, torch-bearers (`scene lt-torch-shadows`; stage: `character "imperial guard" --night`)
- Kind: game location + game models.
- Look for: railings, crates and pillars near lamps throw shadows on the street and walls; a torch-bearer within
  ~15 m throws a shadow on the ground (and on a wall beside them) that moves with the torch; walkers passing ~20 m
  lose their shadow by fading, not popping; lantern cages do not stripe the walls (0.25 m shadow near plane). On the
  stage (`.\scrib character "imperial guard" --night`): a long shadow of the guard on the floor away from the torch.
- A/B: `--point-shadows 0` / `2` / `4`; default by `--quality` (Low 0, Medium 0, High 1, Ultra 4). Cost (1440p, RTX 4060 laptop,
  median frame, N = 0/1/2/4/8): 9.4 / 10.2 / 13.3 / 13.8 / 13.6 ms; render-thread CPU for the casters in each
  light's range is most of it (GPU +0.35 to +1.6 ms). With the High default only the nearest light (a torch
  within 2x the nearest lamp's distance) shadows; `--point-shadows 4` shows the lamps' railings and crates too.
- Status: rejected by owner 2026-10-19 (round 5, Balmora lamps at 22:00): see SH-13.

## Haze and dust (openlands `weather/distant-shadows.md` "Aerial perspective and haze" N1/N2; ROADMAP M6 F1; `.sessions/m6-f1.md`)

The `--clouds` weather now also sets the atmosphere's aerosol haze and an absorbing dust/ash term (table in
`weather-adapter.md` "Haze and dust"); `--haze <x>` and `--dust <x>` fix them for A/B. The C key's genera use the
fair-weather look. Near fog, ground fog banks and god rays are F2/F3, not this check.


### LT-reach: Lamp reach follows shadow state (L-A, 2026-11-05; spec lights.md "Reach follows shadow state")
- Kind: game location, High preset (8 lamp shadows). Run (dev exe): `powershell -File scrib/tools/run_dev.ps1 view "Seyda Neen, Census and Excise Office"`,
  camera in the upstairs room, 14:00; A/B `flip gi` in the console. Old reach: add `--range-unshadowed 4`.
- Look for: no lamp light on the far side of walls; pool edges on floors fade without a ring and don't pop when a
  lamp gains or loses its shadow (walk around); the GI bounce now visible next to lamps with `flip gi`. Pools within
  ~0.75 r are ~12 % dimmer at their edge (Bevy's window); say if rooms read too dark.
- Second: Balmora square at 22:00, walk up to a house: nearby unshadowed lamps don't paint the facade across the street.
- Status: owner 2026-11-05: 1.5 x rejected (towns less lit at night, interiors very dark); default back to 4 x. Mechanism kept.
