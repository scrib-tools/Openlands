# Sky light on see-through surfaces (BG-281, BG-678)

Status 2026-12-27: built, off (`gi.sky.volume.enabled`); look GI-through-1 and cost open. Part of [gi](gi.md) "Outdoors" O1 (sky visibility).

## Fault
O1 multiplies the sky's light by a screen map of how much sky each pixel sees, marched from the depth prepass. Blended surfaces (gauze, glass, force fields,
far blended proxies) are in no depth prepass, so they read the value of the solid surface behind them: dark behind, dark in front. In the shade that light is
nearly all they have, so what is dark behind a cloth stays dark through it. Water had the same fault (BG-279) and got a layer at its own plane.
Measured on the same mechanism (`sky_visibility_tests.rs`, "bed's layer"): a blended sheet over a 2 m slot 73, over open ground 114 (sRGB).

## Design
A coarse volume over the view frustum holds how much sky each place in the air sees; blended surfaces read it at their own place.

- **Filled** by a third entry of `sky_visibility.wesl`, with O1's own march through the same height maps. Tiles across the screen, slices that grow by one ratio
  from near to reach. A place in the air has no normal: it takes the share of the open sky by solid angle. Fixed directions, no pattern, no blur.
- **Inside solid things** a cell counts for almost nothing in the filtered value (as probes in walls do), so walls don't darken what hangs before them.
- **Read one slice nearer the eye**: that space is seen through, and filtered between slices nothing behind the surface has a share (half a slice still gave the cell behind up to half).
- **Who reads it:** draws whose alpha mode blends, in `apply_pbr_lighting`. Solid, masked and refractive draws read what they read before.
- **Switch** `gi.sky.volume.enabled` (needs `gi.sky.enabled`), off in the game until look and cost pass; off is today's picture to the bit and runs no pass.
  Tunables `gi.sky.volume.tiles`, `.slices`, `.near_m`, `.reach_m`, `.directions`.
- **Limits:** no normal, so both faces of a sheet get the same; a gap narrower than a tile is smoothed over; particles that are not lit by `apply_pbr_lighting` don't read it.

- **Measured** (`a_curtain_does_not_show_the_dark_behind_it`, sRGB, a curtain before a dark hall's mouth / before the wall beside it / in the open): today 61 / 115 / 114, with the volume
  109 / 112 / 114, deep in the hall 58. Cost not measured.
- **Ghostfence:** with `render.emitters` on `classes` it glows on its own and is not lit; on `classic` it has the fault. A segment is 58 m wide, so the test level has a plain panel in its place.

## Industry comparison
| Source (opened 2026-12-27) | What it does | Ours |
|---|---|---|
| [Unreal, Lit Translucency](https://dev.epicgames.com/documentation/unreal-engine/lit-translucency-in-unreal-engine) | "a series of cascaded volume textures oriented around the view frustum", 64 cells a side by default; its older indirect light is one sample at the middle of the object | one volume, for the sky's share only; lamps and sun stay per pixel. One sample per object fails on long panels |
| [Unreal, Lumen](https://dev.epicgames.com/documentation/unreal-engine/lumen-global-illumination-and-reflections-in-unreal-engine) | "lower-quality global illumination for Lit Translucency and Volumetric Fog" | the same trade |
| Unity URP, [`AmbientOcclusion.hlsl:42`](https://github.com/Unity-Technologies/Graphics/blob/09e812d2cbd497aa507fe67c07319cd9e384388c/Packages/com.unity.render-pipelines.universal/ShaderLibrary/AmbientOcclusion.hlsl) | the screen-space occlusion map is skipped when the surface is transparent (`!isSurfaceTypeTransparent`) | the rule our patch missed |
| Bevy 0.20, `openlands/vendor/bevy_pbr/src/render/mesh.rs:3957` | screen-space occlusion is left out of draws that write no depth | the same rule; skipping it alone would make cloth glow in dark rooms, so it needs a value of its own |

Rejected: the march in each blended pixel (cost grows with every layer of smoke or glass); a depth pass of the nearest see-through layer (wrong for all layers behind it).

## Reuse check
Bevy has no volume for this; its irradiance volumes are baked. The march, the height maps, their uniforms and the pass are O1's. The fog's froxel volume is much finer
(160 x 90 x 107) and holds light, not visibility.

## Stretched cloth
A panel of cloth in a frame is a kind of cloth held on all edges (`records/cloth/`, [cloth](cloth.md)): solid, moves hardly at all, lit through from behind. Which models have one is a rule in
`parts.ron`: kind `panel`, rule `screens` (the word `wallscreen`, material `fabric`; both models hold one flat sheet, drawn from two sides). It is no answer to the fault: glass and force fields stay see-through.

## Owner
2026-12-27: "The fabric in the curtain by the bed has a weird rendering thing. It just tints everything but not the dark parts of what's behind."
2026-12-27, on the fix and the cloth: "yeah ok we need that fix. Idk if this particular curtain should be a see-through or a cloth. I guess a cloth would make sense"

## Verification
Headless: an override of each tunable reaches the pass; off, no pass. GPU readback (ignored test): a blended sheet over a slot is as bright as over open ground with the volume on, darker with
it off; under a roof it is darker than in the open. Look: `level-see-through`, live switch. Cost: `ab gi.sky.volume.enabled false,true`.
