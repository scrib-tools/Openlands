# Lamps by day, by night and in bad weather (`ol_interaction::lamp_hours`, BG-684)

Status 2026-12-28: decided by the owner, being built. Switch `interact.lamp_hours.enabled`, off in the game until the owner passed it; on in scene
`level-hlaalu-house` (check LH-1).

## Goal
A lamp under the sky is out while nobody needs it: no light, no flame, no glow. It burns in the evening, at night and in bad weather.
A room whose walls stand in the open world counts as under the sky. A real interior cell keeps its lamps as they are.

## Industry comparison
Sources opened 2026-12-28.

- **[The Midnight Oil](https://github.com/jhaakma/TheMidnightOil)** (Morrowind, MWSE; `nightDay.lua`, `config.lua`, `common.lua` at 062082b): on before 6 and after 20 h. Each
  lamp has its own offset of up to 30 game minutes, made from where it stands. Settlements only; lights by name (candle, lantern, lamp, torch), so no fire pit.
  A lamp switched by hand is left alone until the next day. No weather. Its automatic switching is commented out in that version.
- **[Leave The Lights Off](https://github.com/dejunai/openmw-mwse)** (OpenMW; its defaults in `sidecars/LeaveTheLightsOff.omw2mwse.toml` at 72d2b3a): on before 7 and after 18 h, and
  by day in a list of weathers: ash storm, blight, blizzard; rain and thunder can be added. A changing weather counts from its half.
- **[GTA V, read by CodeWalker](https://github.com/dexyfex/CodeWalker)** (`Archetype.cs:92,122-125` at 485d56b): one bit per hour of the day for each timed object. Weather: not found.
- **[OMSI, as openOMSI measured it](https://github.com/openOMSI-org/openOMSI/pull/4219)**: one daylight sum of sun height, cloud and visibility; lamps on below 0.6.
- **[Street light photocells](https://esr.snopud.com/Content/Material/L-Lighting/485020.1.htm)**: on at 2.8 fc, off at 5.1 fc (1.8 times), after 0.5 to 5 s.

| | Midnight Oil | Leave The Lights Off | GTA V | Ours |
|---|---|---|---|---|
| Hours | yes | yes | per object | the world's night edges |
| Weather | no | a list | not found | a tag of the weather's record, a strength 0 to 1 |
| Not all at once | up to 30 game min | no | no | a few real seconds, each lamp its own |
| Two thresholds | no | half | no | yes |
| Switched by hand | kept for the day | not read | - | put out at night stays out; lit by day burns until the next change |
| Which lights | names | not candles | per object | a record: name patterns |

**Weather by a tag, not by a light level.** A level needs no list, but then a cloud decides what the owner decided by kind of weather. The tag is one number per
weather in a file, and any weather can have it.

## Reuse check
- Bevy 0.20 has nothing for this; no crate either (it is a rule over our own light state).
- Ours, used as it is: light as state (`ol_interaction::light`, `Lights`), what hides light, flame and glow of a lamp that is out
  (`mw_interaction_bevy/src/light.rs` `apply_anchors`), the night edges and the weather over the player's place (`ai_ambient.rs` `read_ambient`), `ol_records::glob`.
- The two Morrowind mods: ideas only, no code taken.

## Owner
2026-12-28, in the Hlaalu house by day: "these lights are shut off. It makes sense (and we should turn off the effects, like the candles etc). BUT these lights should be
brought back on during bad weather". The house in the open counts as under the sky. 2026-12-01 (AI27g): street lamps are dark by day, a lamplighter walks round.

## Design

**The need** (`LampNeed`, from the host each fixed tick): `night`, `weather`, and `tended_night`, the night `tended_grace_h` later.

**Per lamp** (`LampHours`, by placement; pure, no Bevy): what people left it as (`lit`, saved as before) and whether it *rests*. It burns when it is lit and does not rest.

- The need changes: after its own delay (0 to `spread_s`, from its id) each lamp wakes or goes to rest. Only at a change, never in between.
- The clock jumps (a wait, a fast travel), the switch turns, a cell streams in: at once, no delay.
- Somebody lights a resting lamp: it burns until the next change. Somebody puts one out *while it is needed*: it stays out, as today. Somebody puts one out
  while it is *not* needed: it only rests, and is back in the evening.
- Resting is never saved. A lamp nobody touched has no saved state, as before.
- A lamp that wakes or rests tells the host with `LampTurned`, not `LightChanged`: nobody in the world reacts to it as to a lamp somebody blew out.

**The lamplighter** (AI27e, AI27g) keeps his work. The lamps of a round follow `tended_night`: at dusk they wait for him, and what he has not lit after the grace
comes on by itself (he is dead, away, or far from the player). At dawn the same: he puts them out (not needed: they rest). In bad weather they burn like all others, and he puts none out.

**The host (Scrib).**
- *Which lights:* records of kind `mw.light.hours` (`scrib/base/records/lamp_hours.ron`): name patterns with `lights` and `not`. Counted in the game's own data: 3,123 lights under
  the sky, about 760 of them lamps. Most street lamps of Balmora and Vivec are *not* marked as fire, so the fire mark cannot decide. Never listed: fire pits, log piles, lava,
  mushrooms, the Ghostgate's glow, braziers of ruins.
- *Under the sky:* the worldspace has a sky (`WorldspaceEnvironments`), so Mournhold's streets too.
- *Weather:* tag `mw_tag/lamps` on the preset, blended as the rain is. 1 for Rain, Thunderstorm, Ashstorm, Blight, Blizzard and Drizzle. Cloudy, Overcast, Foggy and Snow have none.
- A listed light that cannot be snuffed gets the anchor that hides its parts, and no verb.

One more kind of lamp, or one more weather: a line in a file.

## Tunables (`interact.lamp_hours.*`)
| Name | Default | Source |
|---|---|---|
| `enabled` | off | the owner's look |
| `spread_s` | 6 s | Guess (Midnight Oil: up to 30 game min, 60 s at our clock) |
| `weather_on`, `weather_off` | 0.5, 0.3 | Leave The Lights Off counts from half; as `ai.ambient.storm_*` |
| `tended_grace_h` | 2 h | Guess: a round of 8 lamps |

## Cost
Lamps are looked at only while a change runs through them. A resting lamp is a hidden light: it leaves the clusters, the shadow budget and the GI's list. Measured after the look (`ab`).

## Known limits
- The far picture of a town shows lamps as it was baked (`mw_bake/src/far.rs`), also by day.
- Fires that rain puts out (`water_puts_lamps_out`, `fire_things.ron`) know nothing of this: they touch only objects with the tag `thing.lamp`, which no lamp of the world has.
- The AI's own list of placed lights without a snuff verb does not follow; by day that light is under the daylight.

## Slices
1. LH-a: the rule, the shell, the tunables, tests.
2. LH-b: the records, the weather tag, the anchors, the need from clock and weather, the lamplighter, the switch on the house's panel.
