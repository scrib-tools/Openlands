# The colour of the shade (BG-675)

Status 2026-12-27: built, both off (`gi.bounce.enabled` false, `gi.bounce.sun` 0); not seen in the game, cost not measured, no scene yet. Part of [gi](gi.md) "Outdoors": between O1 (sky visibility, built) and O2 (sun bounce by a grid, parked).

## Fault
By day the sky's map is all the light in the shade (the flat ambient is 0), and blue in it is ~4 x red on a face that looks up. That is right for a clear
sky. O1 multiplies all of it by the visibility, the map's sunlit ground half included, and `gi.sky.floor` (0.25), meant as light from ground and walls,
is a share of the sky's own light. So what hides the sky throws nothing back, and every surface in the shade is blue.
Computed: plaster (blue / red 0.52 of its own) has 0.47 in the sun and 2.1 in the shade.

## Design
`v`: the sky a point sees (O1). `E`: the map's light along the normal. `G`: the map's light from straight below, the lit ground (`ground_albedo` x sun and
sky), one more cube sample. `Y`: luminance.

    light = v E + (1 - v) (floor Y(E) / Y(G) + sun v) G

- **Colour of the floor** (`gi.bounce.enabled`): the floor keeps its brightness and takes the ground's colour. Nothing gets darker or brighter.
- **Sun thrown back** (`gi.bounce.sun`, 0 until the look): sunlit ground and walls in place of the hidden sky. The factor `v` stands for how much of what
  hides the sky is itself lit (Ghost of Tsushima: the average sky visibility estimates the shadowing); a closed room, `v` = 0, gets none. Only brighter.
- Sky reflections take the same rule with the map's radiance for `E`. Sun, lamps and probes don't change.
- Known limits: the ground's colour is the atmosphere's `ground_albedo`, not the place's; lit walls on one side don't count more than shaded ones (O2);
  water and wet sand read O1 as before; Low has no depth prepass, so no O1 and none of this.
- Off: today's picture to the bit.

## Industry comparison
| Source (opened 2026-12-27) | What it does | Ours |
|---|---|---|
| [Ghost of Tsushima, Patry 2021](https://advances.realtimerendering.com/s2021/jpatry_advances2021/index.html) | light reflected by an imaginary ground and wall x bounced sky visibility x sun and moon irradiance; says itself that it is "often wrong", too strong or too dim | the same idea with run-time visibility |
| [Far Cry 4, McAuley 2015](https://media.gdcvault.com/gdc2015/presentations/McAuley_Stephen_Rendering_the_World.pdf) | height map sky occlusion on the direct sky light only; indirect light from probes | O1 is this; the probes' part was missing |
| [Unreal, Sky Lights](https://dev.epicgames.com/documentation/unreal-engine/sky-lights-in-unreal-engine) | `Occlusion Tint` and `Min Occlusion` for occluded places, a colour for the lower hemisphere | floor with the ground's colour |

Real open shade stays blue: a white plate in cast shadow never read below 8500 K ([daylight study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7612288/)). Aim: less blue, not grey.

## Reuse check
Bevy 0.20 has no bounce outdoors without baked volumes or ray tracing. Its multi-bounce AO (`vendor/bevy_pbr/src/ssao/utils.wesl`) lifts by the receiver's own
albedo and keeps the light's colour. The ground's light is already in the sky map (`functions.wesl` `raymarch_atmosphere`, `ground`), so no new pass.

## Owner
2026-12-27: "there's a blue sheen on every object in the shadows (plain day), and I know it's been there already but it feels wrong."

## Verification
Shader links and off is unchanged; an override of both tunables reaches the uniform; a GPU readback (ignored test) prints blue / red and luminance in an alley and in a
closed room, off, on and with sun. Look: one scene, live switch and slider. Cost: one cube sample a pixel, `ab gi.bounce.enabled` after the look.

As built: `ol_surface_bevy` sky_visibility.rs (tunables), view.wesl `surface_sky_bounce`; `bevy_pbr` `shade_bounce`, `view_map_from_below`. GPU test
`the_shade_takes_the_colour_of_the_ground`, grey under a made-up clear sky, blue / red and light, off -> colour -> with sun 1: open 4.14, 0.0495 in all three;
alley 4.14, 0.0199 -> 2.01, 0.0199 -> 1.33, 0.0459; closed room 4.14, 0.0126 -> 0.99, 0.0126 -> 0.98, 0.0138. Light through leaves and cloth keeps the sky's colour.
