# Burning grass: a fire that runs with the wind and leaves black ground

Status 2026-12-29: **spec, nothing built.** Replaces the lawn cells of [reacting-world.md](reacting-world.md) "Burning grass", which failed the owner's look (BG-691).
Research with all sources and what was not found: [burning-grass-2026-12-29.md](../../../docs/research/burning-grass-2026-12-29.md). Code read at `c3e5e7afd` + working tree.

## What the player gets

- A fire spell lights a patch of grass. The wind draws it out some 13 to 16 m at about walking pace or slower, then it dies by itself. A second fire
  spell at its edge carries it on. No wind: a slow ragged round of about 8 m each way.
- The flames stand only on the moving edge, about waist high; lower in short grass, higher in tall dry grass and strong wind.
- Blades blacken from the tip down with a thin glowing edge, shrink and curl. Behind the edge: black ground, stubble, smoke, a few coals.
- The ground stays black for days of the game and grows back slowly, short and fresh green first. The save game remembers it.
- Roads, rock, water, wet grass, rain and a water spell stop it. It burns whoever stands in it, friends too, and lights wood it reaches.

## Owner

Page: `docs/reviews/sheet-burning-grass-2026-12-29.html` (three reaches, three heights, three times). Answer, 2026-12-29 about 16:30, passed on by the
sitting session: **"for grass, A is better, waist high, few days in game"**. So: runs, then dies; waist high; black for a few days, saved.
Not answered: a game whose burning grass they like. Before, 2026-12-29: the lawn is "a poor approximation of how grass burns in games", "half baked work".
2026-12-25: "Fire can burn us and our friends. We should have burning grass early though." 2026-12-26 on crates: fire spreads "a bit too quick".

## Industry comparison

The first four rows are from the research of 2026-12-29 (pages opened by its helpers); the two open projects were read again in their code for this spec.

| Source | How it does it | Ours |
|---|---|---|
| Far Cry 2, [Lévesque](https://jflevesque.com/2012/12/06/far-cry-how-the-fire-burns-and-spreads/) | An even grid made on demand. A burning cell damages its neighbours, weighed by wind and slope. Each source has "spreading points", so a fire ends. Emitters go to the front, dense near the player. Cells are grouped in boxes that hurt things and warn AI | **Same:** grid on demand, wind and slope, a budget for each source, emitters at the front, boxes. **Differs:** time of arrival instead of damage points (below) |
| Ghost of Tsushima, [PlayStation blog](https://blog.playstation.com/2021/01/12/how-stunning-visual-effects-bring-ghost-of-tsushima-to-life/) | Smoke, sparks and fire follow the one wind of the world | **Same:** `ol_wind` moves fire, flames, smoke and blades |
| Real grass, [Cruz 2022](https://www.mdpi.com/2571-6255/5/2/55) | A grass fire runs at about 20 % of the wind's speed | The starting value of the pace |
| [Frontline, PR 522](https://github.com/Dynasty9/Frontline/pull/522) | No tall flames on open grass, a broken band of embers | **Differs:** the owner chose waist-high flames; the broken band stays behind them |
| [chronicle-of-chagy](https://github.com/jossyd11/chronicle-of-chagy/tree/9a1a5f38ee950740b8e76400eb8943318c4823f8) (MIT): `src/core/fire/fireField.ts:255-330`, `src/render/grass.ts:132-183`, `burnGlsl.ts` | Cells of 0.51 m with a budget in metres that costs more across and against the wind. One map read by grass and ground, both warped by the same noise so that they share one ragged edge. Tip-down char with a glowing band. About one flame card for five burning cells | **Same,** and the source of the port. **Differs:** its spread is a chance for each tick |
| [bestia-behemoth](https://github.com/tfelix/bestia-behemoth/tree/83478e1168e4c45066bd4d8a320a8117bca12391) (GPL-3.0): `grass.gdshaderinc:283-295`, `terrain_common.gdshaderinc:605-638` | The texture holds the **times** of catching and burning out; the shaders work out the stage from a clock and blend the four texels by hand, since times do not blend. A second, blendable texture holds the old scar | **Same split:** times for the young fire, a scar for the old one |

Not found: how any shipped game draws its burning blades or its char. The look rests on the two open projects, real photos and the owner's eye.

## Reuse check

- **Bevy, crates:** the research found no grass fire for Bevy. `bevy_grass` 0.20.6 brings only the brush (`docs/editing.md:170-181`).
- **Ported:** chagy's distance budget, noise warp, tip-down char and ground stages (MIT); bestia's hand blend of times (GPL-3.0; its grass file carries an MIT header
  of another author: credit both). Entries in `openlands/THIRD_PARTY_NOTICES.md` in the same commit.
- **Ours, used:** `WindField::sample` (`ol_wind_bevy/src/lib.rs:142`: gusts, shelters, local sources), the `Turf` hook (`ol_reactions_bevy/src/turf.rs`), states and reactions as records,
  `GameClock` (`ol_ids/src/clock.rs`: rest and travel count), `SaveSection` (`ol_save_bevy/src/section.rs`), `ol_fx` flames that lean with the wind.
- **Not used, and why:**
  - `GrassEdit`: its mask has only density and height, takes our 0.5 m map as it is (`edit.rs` `layer_mut`), and is lost when a field leaves the ring. The blades read the burn map instead.
  - The trail ring: 64 m around the camera, forgets what leaves it, all four channels taken. The weather cells: 32 m each.
  - Chance: "the same strike does the same thing for every player" (reacting-world.md) stays true.

## Design

**1. The field, `ol_burn` (new, Bevy-free).** Cells of 0.5 m on a world lattice, in tiles of 32 m that exist only where something burns or is burnt.
- **Arrival, not chance.** When a cell catches, it works out when each of its eight neighbours catches: distance / speed, and puts that in a queue; the earliest arrival wins.
  Speed in m/s = (calm + share x wind along that direction) x slope x fuel x a fixed variation of the cell (hash of its place, 0.7 to 1.3). The wind is asked when the cell catches, so a turning wind turns the fire.
  So the pace is a number in metres per second, the same on every machine and frame rate, and nothing is computed for cells that wait.
- **Reach.** A source hands out metres. Each step costs its length, more across the wind and most against it. At zero it ends. That is option A; option B is the same number without a limit.
- **Stages:** burning, coals, black, growing back. The first two run in game seconds (paused with the game), the last two in hours of `GameClock`.
- **Ceiling:** most burning cells at once; full, nothing new catches.

**2. What burns is data.** `ol.effects.state` gets a field `runs` (reach, speeds, times, days, flame effect, ground boxes' tags); `burning_grass` and `scorched_grass` in `world_reacts.ron` use it.
The reactions still decide *whether* something catches or goes out. One more kind (straw, a burning oil) needs a file.

**3. The join, `ol_burn_bevy` (new) with `ol_reactions_bevy`.** What arrives with fire lights cells; water and frost put out the cells in reach; rain ends all under the open sky. Burning cells are grouped in boxes of 2 m; each box
sends `spread.fire` to bodies and things once a second, as today's cells do. `TurfCell` and its entities go when this stands. `Turf` answers for a place once and the answer is kept with the tile.

**4. The burn map.** A window of 256 m around the camera, 512² texels, a torus like the trail ring. Two textures: times of catching and going out (`Rg32Float`, blended by hand) and the scar (`R8`: 1 black, falling to 0 as it grows back).
Only changed texels are written; a tile that enters the window is written once. No fire, no scar in the window: nothing is uploaded and the shaders skip it by a flag.

**5. Who reads it.**
- **Blades:** a patch "burn source" in `bevy_grass`, built like our patch "trample source". `generate.wesl` shortens and curls the blade downwind; the vertex shader reads the map again at the root, since the packed instance has
  no free bits, and `look.wesl` blackens from the tip. The glow travels in `look_terms.z`, which is free, and is added after lighting.
- **Ground:** soot in `ol_surface_bevy/src/layer.wesl`, beside ash and moss, so terrain, stones and floors get it alike. Black, then greyer; coals as sparse specks.
- **Plants with a model:** the same read in their material; `Cleared` goes.
- All warp the lookup by the same noise, so a black blade never stands on green ground and 0.5 m squares never show.

**6. Flames, smoke, light.** For each 2 m box whose cells caught in the last 2 s one emitter, nearest first, capped; larger ones farther away. `fx.max_instances` is 64 for everything, so the cap stays well below it. Smoke and sparks drift with the wind.
One light for the nearest few fires, never one a cell.

**7. Save.** Section `burnt`: for each tile its burnt cells (run lengths) and the game hour of burning. A running fire is saved as burnt. Fully grown back: the tile goes.

### Starting values (all tunables or record fields, `Guess` unless sourced)

| Value | Start | From |
|---|---|---|
| Cell | 0.5 m | chagy 0.51 m |
| Pace in calm / share of the wind | 0.3 m/s / 0.2 | Cruz 2022 for the share |
| Reach of a fire spell | such that a breeze gives 13 to 16 m | the page the owner picked from |
| A point burns / coals | 3 to 5 s / 6 to 10 s | real: about 10 s; shorter so that you can cross it |
| Flame height | 0.9 m in ordinary grass | owner |
| Black / growing back | 1 day / 2 days of the game | owner: "few days" |
| Burning cells at once | 1500 | the page: 145 in a breeze, 290 in strong wind |
| Emitters / lights | 24 / 4 | |
| Cost with a fire in view | GPU under 0.3 ms, main thread under 0.1 ms; none without | target, to be measured |

## Build order

1. **The field:** `ol_burn` with tests (made-up meadow: ends, same twice, stops at road and water, rain ends it, second source carries on); a printed measurement of length, width and time in calm, breeze and strong wind.
2. **Blades and ground:** map, blade patch, soot, in a new level `grass-fire`: flat ground, real blades, a road, a pond, wind and "light it here" on the panel. A level grows no blades today, so its file format gets a generic patch of a blade style.
3. **Flames, smoke, light** on the front. **First look of the owner, rough.** Not earlier: without blades, front and black ground it would be BG-691 again.
4. **Join with the reactions:** spells, water, frost, rain, bodies, wood; the old cells go.
5. **Days and saves;** plants with a model.
6. **Cost** in the running game, then on in the game by the owner's word.

**Later, not in this:** people who flee or walk around fire (nothing does today, and option B needs it first), lift over fires, burning trees.

**Waits for:** slices 2 and 3 touch `ol_surface_bevy`, which the lighting refactor holds, and the checkout is on its branch. No code before that branch is merged or its session hands the checkout over.

## Open

- Whether times in `Rg32Float` can be read in the grass vertex shader without cost worth naming: measured in slice 2.
- Flames with depth (`fx.flame.volume`) for a whole front: cost unknown; the campfire's flat pictures come first.
