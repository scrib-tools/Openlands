# Burning grass: how it is done (research, 2026-12-29)

For [reacting-world.md](../../openlands/docs/specs/reacting-world.md) "Burning grass" and BG-691 ("a poor approximation of how grass burns in games"). Read at the links by two
research helpers on 2026-12-29, not checked a second time. "[snippet]" = only the search summary was seen. "Inference" = nobody states it.

## 1. Shipped games

The rules are well sourced, mainly for Far Cry 2. The look is not: no official talk was read that describes burning blades, char or ash. No GDC video or slides were opened.

**Far Cry 2** ([Lévesque's article](https://jflevesque.com/2012/12/06/far-cry-how-the-fire-burns-and-spreads/), [interview](https://www.gamedeveloper.com/pc/interview-how-i-far-cry-2-i-s-fire-fuels-spreads))
- Stored: an even grid, made on demand; flat on the terrain for grass, 3D for things and trees. A cell has a place, radius, hit points (50 in the grass example) and a finite life. Cells under water or rock are off.
- Spreads: a burning cell damages its edge neighbours; at zero hit points they catch. Wind scales the damage by a dot product, slope likewise (faster uphill). Wet ground: more hit points, shorter life.
- Limit: "spreading points". A Molotov gives 60, a grass cell costs 8: about 7 cells; two give about 15.
- Emitters: moved from behind the camera to the front, denser near the player, with bigger particles to fill space. A wildfire several metres wide needs relatively few. No number per metre.
- Burning cells are grouped in boxes and tell AI and things, over several frames. AI flees. Rain delays catching. The team studied film of the savanna.
- After: grass "will blacken and smolder", trees burn to husks. Far Cry 5 blackens the ground, but grass and trees survive ([GameGrin](https://www.gamegrin.com/articles/15-things-far-cry-2-did-better-than-far-cry-5/), a fan's article).

**Zelda, Breath of the Wild and Tears of the Kingdom**
- Elements change materials and other elements; materials do not change each other ([Thumbsticks](https://www.thumbsticks.com/gdc-17-breath-of-the-wild-science-lies/)).
- Burning grass lifts the paraglider, also when enemies lit it ([GameWith](https://gamewith.net/zelda-totk/article/show/38927)). Wind blows fire around ([a fan's page](https://saschb2b.github.io/game-mechanics/games/zelda-botw/chemistry-engine)). Rain puts out open fires [snippet] ([wiki](https://zelda.fandom.com/wiki/Rain)).
- Storage, front, scorched ground, regrowth: not found.

**Ghost of Tsushima**
- Fire arrows light pampas grass; it spreads fast over a large area, enemies in it burn ([walkthrough](https://samurai-gamers.com/ghost-of-tsushima/the-way-of-the-bow-walkthrough/)).
- Smoke, sparks and fire follow one global wind; campfires lift leaves; the wind's particles turn to ash in burnt places ([PlayStation blog](https://blog.playstation.com/2021/01/12/how-stunning-visual-effects-bring-ghost-of-tsushima-to-life/)). Particles can read wind emitters and a height map of the ground ([Game Developer](https://www.gamedeveloper.com/design/using-vorticles-to-simulate-wind-in-i-ghost-of-tsushima-i-)).
- How the burning grass itself is drawn or spreads: not found.

**Baldur's Gate 3:** fire on the ground deals 1d4 a turn; oil and alcohol turn into it when lit ([bg3.wiki](https://bg3.wiki/wiki/Surfaces)). Nothing on grass or drawing.

**Nothing found** on the grass fires of Red Dead Redemption 2, Horizon, The Last of Us 2, Just Cause, Metal Gear Solid V.

## 2. Not shipped games, but the most concrete on the look

- [pxe-engine, PR 18](https://github.com/OlliePrentice/pxe-engine/pull/18): cells of 0.25 m on the graphics card (fire, fuel, wetness, embers) at 20 Hz. One burn texture: the grass shader scorches and shortens blades, the ground chars. One point light per burning 2 m patch. Rain puts it out in 3 to 4 s.
- [Frontline, PR 522](https://github.com/Dynasty9/Frontline/pull/522): no flames at all on open grass. The front is a broken band of embers (orange edge, deep red behind) with dark smoking gaps, singed grass just ahead, 6 to 28 flecks a fire, behind it ash with coals that cool with distance. One developer's choice.
- [A fire system for Unreal](https://realtimevfx.com/t/fire-propagation-system-shader-bp-vfx/5245): the grid is copied to a texture for the materials; a coarser grid gives large emitters where all burns alike and small ones for detail; flame sheet of 128 frames; its own grid of lights.

## 3. What the good ones share

1. A fine grid for the fire, apart from the emitters (Far Cry 2).
2. Fuel and a life per cell, so the fire leaves its origin behind; wind and slope weigh the spread (Far Cry 2).
3. A hard budget for spreading, for fun and for speed (Far Cry 2).
4. Inference: one texture of the fire's state drives the blades' colour and height, the ground's char and the embers.
5. Inference: flames only on the edge that moves, near the camera; embers and smoke behind.
6. Inference: what is burnt stays, since the contrast makes the front readable.
7. Inference: it matters to play: people flee, it hurts, it lifts.
8. Inference: smoke, sparks and flames share the grass's wind.

**Gaps:** flame height, emitters a metre, curling blades, sound, time to regrow. Film of the games is the next source for the look.

**Not opened:** [Zelda Wiki](https://zeldawiki.wiki/wiki/Fire) and [Zelda Dungeon](https://www.zeldadungeon.net/wiki/Fire) (403), [Updraft](https://zelda.fandom.com/wiki/Updraft) (402), [Weird West's fire post](https://cohost.org/joewintergreen/post/1459808-game-dev-post-fire) (moved to an archive), [PC Gamer on Far Cry 2](https://www.pcgamer.com/great-moments-in-pc-gaming-watching-fire-spread-in-far-cry-2/) (cut off).

## 4. Open code, papers, real numbers

No whole grass fire for Bevy was found. Code read by the helper at the commits in the links; nothing was run.

- **[chronicle-of-chagy](https://github.com/jossyd11/chronicle-of-chagy/tree/9a1a5f38ee950740b8e76400eb8943318c4823f8)** (MIT, three.js), the closest to what we need. Field on the CPU, 512², cells of 0.51 m, 15 Hz: pending, burning, cooling, charred, regrowing; wind, slope, fuel, weather
  and a budget for spreading (`src/core/fire/fireField.ts:255-330`). One map of heat, char, flame, ash (`burnMap.ts:88-91`). Blades burn from the tip down with a glowing band, lose up to 80 % of their height and curl downwind
  (`src/render/grass.ts:132-183`). Ground: scorch, line of fire, embers (`burnGlsl.ts:48-78`). Flame cards on fresh cells only, about one for five that burn (`fireParticles.ts:186-201`).
- **[bestia-behemoth](https://github.com/tfelix/bestia-behemoth/tree/83478e1168e4c45066bd4d8a320a8117bca12391)** (GPL-3.0, Godot, Kotlin server). Chance = base x fuel x dryness x wind x rain (`GroundFireService.kt:243-247`), 0.6 s a step. **A texture of the times of catching and burning out**, so the
  shaders reckon the stage from the clock. Blades shrink, char climbs from the root, ember edge (`grass.gdshaderinc:283-295, 339, 466-468`; own permission header: check who to credit). Ground: char, ember specks
  (`terrain_common.gdshaderinc:605-638`). One volume flame per burning cell (`ground_flame.gdshader:86-188`).
- [ascmearc](https://github.com/jannef/ascmearc/tree/6cd87d94b6bad97c6ab9953bbd2a703a37e7941e) (Rust, wgpu; GPL-3.0 by GitHub, MIT and Apache files too): times per cell, blended by hand with frayed noise, so the front moves smoothly (`crates/ascmearc-render/src/burn.wgsl`, only its header read). Flat map.
- [vgpu](https://github.com/vercel-labs/vgpu/tree/542bc017190f2d09fb6728aada629d102ab59660) (MIT, WebGPU): heat, fuel, burning per point (`apps/docs/registry/fire-spread/fire-spread.wgsl:20-34`); for plants with a model.
- [FirePropagationUnity](https://github.com/MichaelGruszka/FirePropagationUnity/tree/80ace604e7dbca692151b20420f541359ac57976) (MIT): little to port. pxe-engine (section 2) has **no licence: port nothing**. [Recourse](https://recourse.nz/index.php/generaltutorial1/) (prose): map on the card, the CPU reads a ninth of it a frame and spawns effects at the edge.

**Real grass fires**

| What | Value | Source |
|---|---|---|
| Speed, rule for wildfires | about 20 % of the wind at 10 m; seen 1.6 to 17 km/h at 20 to 62 km/h of wind | [Cruz 2022](https://www.mdpi.com/2571-6255/5/2/55) |
| Speed, experiments | 17.4 to 117 m/min at 7 to 25 km/h (wind at 2 m) | [CSIRO review](https://www.frames.gov/documents/catalog/cruz_sullivan_leonard_malkin_matthews_gould_mccaw_alexander_2014.pdf) |
| Cheney, natural grass, U from 5 km/h | R = (1.4 + 0.838 (U-5)^0.844) x moisture x curing, km/h (its text says m/min, its table km/h) | same |
| Cut or grazed | (1.1 + 0.705 (U-5)^0.844) x the same two | same |
| Moisture | exp(-0.108 x MC %), below 12 % | same |
| Slope | x exp(0.069 x degrees), 0 to 20 degrees, from forests | same |
| A point burns | about 10 s | [Alexander](https://wpcdn.web.wsu.edu/extension/uploads/sites/54/2015/08/Alexander_VICFFR_keynote_address_Pgs2-14.pdf) |
| Depth of the front | 1.7, 3.4, 6.8 m at 10, 20, 40 m/min | same |
| One experiment (F19) | flames 2.04 m, wind 4.83 m/s at 2 m, 8.1 s | [paper](https://arxiv.org/pdf/1402.6187) |

Reckoned by the helper from Cheney, 5 % moisture, fully dry grass: wind 10 km/h gives about 0.75 m/s, 20 km/h about 1.6 m/s.

**`bevy_grass` 0.20.6** (the latest release; its `main` was not looked at): **no burn operation of its own.** A fire is a brush with a rate, or repeated clears; the game brings spread, flames, smoke (`docs/editing.md:170-181`). Stubble is a second field in
the style `BURNT_REGROWTH` (`src/presets/biomes.rs:380`), painted where the live grass is cleared. No char, glow or curl per blade in its docs; ours, read: the mask holds density and height only (`shaders/generate.wesl` `sample_mask`).

**The helper's proposal (inference, for the spec to weigh):** (1) sparse cells of 0.5 to 1 m on the CPU, fixed tick, chagy's states, Cheney's speed with slope and fuel, scaled by a tunable; (2) upload only changed texels with the times of catching and
burning out, and let blades, ground and plants reckon the stage from the clock; (3) patch the blade shader for char from the tip, glow, shrinking, curl, and clear the mask only once burnt out; (4) flames on fresh cells only, capped; embers and smoke
as particles; (5) to start: 8 to 10 s of flames, 0.5 to 1.5 m/s downwind, flames of 1 to 2 m (thin evidence).

**Not opened:** the USDA reports on Rothermel (GTR-371, 4617), CSIRO Pyropage 33, EP114880, WF23100 (403), WF24095 (timeout), the paper of "Fire in Paradise" (abstract only: trees at forest scale), any video. No open text was found for a grass fire in Niagara or VFX Graph.
