# Light through glass: shadows of see-through surfaces

Status: designed 2026-12-27, not built. BG-677. Checks: none yet. Wiki: [shadows](../../../docs/wiki/engine/shadows.md). Ledger:
[shadows](../../../docs/ledger/shadows.md). Switch: `shadow.see_through.enabled`. Level: `hlaalu-house` (exists), then a synthetic one with panes of three colours.
Crates: vendored `bevy_pbr`, `ol_sky_bevy`. The light that falls ON a see-through surface is another spec: [see-through-light](see-through-light.md).

## Owner

2026-12-27, the remade house at night: "Strange to not have the light indoors spilling outside." On the proposal that glass lets lamp and sun light
through, tinted by its colour: "yes it should be done this way".

## The fault

> **Audit warning (2026-12-28, read before building):** In the running game (`scrib/crates/mw_exterior_bevy/src/exterior.rs:821-823`,
> enabled by default when `fog_on && !perf.off.has(Part::TransFog)`), `ol_atmos_bevy::FogTranslucentsPlugin`
> (`openlands/crates/ol_atmos_bevy/src/fog_translucents.rs`) already swaps every `AlphaMode::Blend | Add | Premultiplied | Multiply`
> `StandardMaterial` entity to `FroxelFogMaterial` (`FroxelFogExt::enable_shadows() == false`, `transparent.rs`) **and inserts
> `NotShadowCaster`**. So blended `StandardMaterial` panes do not currently reach `pbr_prepass_functions.wesl:18` at all in the
> game. Before building Slices 1–2:
> (1) check what actually blocks the window light in `level-hlaalu-house` (e.g. an opaque/masked window mesh, a cached lamp capture
> before `FogTranslucentsPlugin::swap`, or the wall/reveal/lamp placement), and (2) decide how translucent fog and translucent shadow
> casting coexist (either fold translucent fog into `pbr.wesl` or let `FroxelFogExt` opt into the translucent shadow pass).

The shadow pass draws a blended surface as solid wherever it is over 5 % opaque (`vendor/bevy_pbr/src/render/pbr_prepass_functions.wesl:18`, upstream's own value).
A window pane (about 70 % opaque) therefore stops lamps and the sun like a wall. Read in the running game at 22:00, ground before the window, meter EV100: lamps
off 0.20, on 0.25, on without lamp shadows 1.69 (an upper bound: the walls let light through too). Any game with windows has this fault.

## Design

Two slices; the first stays as the gate of the second.

1. **A pane is no wall.** A blended texel casts a solid shadow only from `shadow.see_through.solid_from` opacity up (first guess 0.9), sun and lamps alike. Frames,
   bars and leading are opaque and still cast. Light comes through at full strength, not tinted. The value is live, so one switch shows both states; the cached
   lamp shadows are redrawn when it turns.
2. **The pane's colour.** Beside the depth, a colour target for the lights that have a see-through caster in reach: panes multiply in what they let through
   (`mix(1, colour, opacity)`), and keep the depth of the nearest pane, so only what lies behind it is tinted. The receiver filters it with the same taps as the
   shadow. Lights without a see-through caster pay nothing. Which lamps and which sun cascades get one is a budget, measured before it is on.

Readers of the shadow maps to keep in step: `shadows.wesl`, `shadow_sampling.wesl`, `pbr_functions.wesl`, `volumetric_fog.wesl`, the terrain's and the water's shaders.

**Panes that multiply** (`AlphaMode::Multiply`, BG-679): the shadow pass's discard has no arm for them, so whatever their alpha they are solid casters, as the
blended pane over them is today. Slice 1 must let them cast nothing; in slice 2 their colour is the tint, without the opacity. The remade house's windows have both layers.

**Known limits.** One pane depth per texel: a thing between two panes is tinted by both. Light through glass is not bounced on by the floor (probe GI, no outdoor zone).
Soft-edged blended things other than glass (hair, gauze, some leaves) lose the faint rim of their shadow in slice 1; the look has to say if that shows.

## Industry comparison (sources opened 2026-12-27)

| Who | What | Ours |
|---|---|---|
| [Godot](https://github.com/godotengine/godot/blob/1d0a6fe97e8e19781f4915dafa6f745f795ce73e/servers/rendering/renderer_rd/forward_clustered/scene_shader_forward_clustered.cpp) | Blended materials cast no shadow unless they ask for a depth prepass | slice 1, but per texel, so a painted frame in the same texture still casts |
| [Wicked Engine](https://github.com/turanszkij/WickedEngine/tree/cd3e16936cba826709797d53b9403a8ae0bf7af2/WickedEngine) | A colour target beside the shadow depth: colour multiplies, alpha keeps the pane's depth, each filter tap is tinted if behind it | slice 2 |
| [Unreal](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-colored-translucent-shadows-in-unreal-engine) | Coloured translucent shadows: opacity sets how much passes, base colour the tint; static lights only | same rule for the tint, live lights too |
| [McGuire and Enderton 2011](https://research.nvidia.com/sites/default/files/pubs/2011-02_Colored-Stochastic-Shadow/McGuireI3D11Shadows.pdf) | Coloured stochastic shadow maps: any number of layers, needs wide filtering against colour noise | not taken: noise, and a cached lamp map would hold one fixed pattern |

Also not taken: dithered shadows (Unity's built-in pipeline has a setting for them): grey, grainy without many taps.

## Reuse check

Bevy: `NotShadowCaster` and `Material::enable_shadows()` switch a whole entity or material type, not a pane inside a window; coloured shadows are open requests
([#15403](https://github.com/bevyengine/bevy/issues/15403), [#15404](https://github.com/bevyengine/bevy/issues/15404)), no pull request found. No crate found. Wicked Engine (MIT) is the code to port for slice 2, with its notice.

## Tests

- Slice 1: on the GPU, a lamp behind a pane lights the floor, behind an opaque bar it does not; off is upstream's picture; the override reaches the shader; a cached lamp follows the switch.
- Slice 2: the CPU twin of the tint; white glass changes nothing; two panes multiply; a light without panes allocates nothing.
- The look: the house at night from the street and by day from the room, one switch on the panel. The cost after the look, in the running game.
