# Breakables: real pieces for anything that breaks (`ol_fracture`)

Written 2026-12-29, row A of the Overclock.js port. Replaces the cut of [interaction-fragments.md](interaction-fragments.md) (parked
2026-12-01, never built; its research and reuse tables stand). Health, damage, stages and the `Destroyed` event stay as in
[interaction-destruction.md](interaction-destruction.md). "Theirs" = Overclock.js e2c84df (MIT), `engine/src/destruction/`.

## Owner

- 2026-12-29: "yes too for the breakable stuff. our breakable system isn't generic enough (most broken objects will spawn squares pieces
  with texture that takes time to load, not related to the material itself)".
- 2026-12-29: "we take as much as we can. we don't reinvent the wheel. if their solution is good, we port it as is, tuning included."
- 2026-12-29, after their four scenes: "we take everything (or fit into our code)" and "don't be lazy and implement everything".
- 2026-12-26 (BG-527): "the pot breaks into flat slabs..."; (BG-627): "breaking a crate for the first time show no texture for its
  parts, just grey... until the textures load".

## What a player sees

- A pot leaves curved shards with its own glaze outside and raw clay inside. A crate leaves long splintered boards, a barrel its staves,
  a pane a fan of splinters from the point of the hit. Chips and dust fly, in the colour of the material.
- Pieces near the blow fly singly. What is further off comes away in larger clumps and falls.
- A wall takes a hole where it is hit. What loses its support comes down. The hole stays after a save.

## What is theirs, what fits where

| Theirs | What it does | Ours |
|---|---|---|
| `cells.js` | bricks in courses, Voronoi (stretched along the grain for wood), a glass fan from the hit; all closed convex cells that know their neighbours | `ol_fracture::cells`, as is, in `f64` |
| `structure.js` | a hit frees cells through neighbours, cheap along the grain; flood fill from the supports finds what falls; state = seed, bits, weak cells | `ol_fracture::structure`, as is; state as bytes, not JSON |
| `materials.js`, `physics/matter.js` | numbers per material | records `ol.fracture.material` in `openlands/`, their numbers, source "Overclock.js e2c84df" |
| `bodies.js` | clumps when pieces outnumber bodies; launch speed `min(16, sqrt(2 E / m))`; masonry tips out of plane; still packs of 64 hulls | `ol_fracture::bodies` (pure), driven by `ol_interaction_bevy` over `ol_physics` |
| `mesh.js` | brick chamfers and mortar, chipped inside faces, a torn rim that shows when the neighbour goes | `ol_fracture::skin`, as is for walls |
| `surface.js`, `layered/volumes.js` | one pair of small maps per kind (wood, mineral), made once in code | `ol_fracture::surface`, made at start |
| `debris.js` | chips on a computed arc that lie down where they land; dust from the shared emitters | chips: one instanced mesh; dust: an `ol_fx` record |
| `destruction.js` | ties it together; budget of 96 moving bodies, oldest recycled | the shell in `ol_interaction_bevy`; `interact.debris.awake_max` 48 to 96 |

**The gap: theirs breaks boxes only.** A pot is no box. Ours to design:

- Things that break are hollow. Every triangle of the object's own mesh becomes a slab, pushed inwards by the material's wall (`wall_m`, exists),
  as thick across every face that meets at a corner. A slab is convex, so their `clip` cuts it by a cell's faces with no triangulation of caps, no closed
  mesh and no boolean. It works on open meshes, which the parked spec could not promise.
- Of a slab the outer face keeps the object's own texture, normal and colour (interpolated at each cut). The inner face and the cuts take
  the material's inside. Faces between two slabs of one piece are dropped.
- Cells for an object: `faces` (a crate: the box's six sides, each with the grain along its longer way), `staves` (a barrel, with the iron
  hoops of `round.rs`), `body` (a pot: Voronoi through the whole), `courses` and `radial` as theirs.
- A solid thing (`wall_m` 0) needs capped cuts: `spade`, as the parked spec says. Not before something solid breaks.

**Pieces are ready before the hit** (BG-627). A breakable that streams in is cut on a worker thread, once per model; its meshes and the
inside material exist from then on. The pieces have the vertex layout of the object plus colour, and their pipelines are asked for from the
warm-up. Until the cut is done a break gives no grey boxes: chips and dust only. Later the cut is a bake step; the worker stays for mods
added afterwards (owner 2026-12-01: "the runtime break could be a good fallback if there are no bake").

**Seams for others.** Each piece carries the `PlacementId` it came from (`DebrisPiece::placement`, exists), so it can go on burning. A
break without a blow (fire) launches nothing: all supports let go. `PropDamage` and `Destroyed` keep their form.

## Industry comparison

- Overclock.js, read whole: [cells](https://github.com/Cookiebubba/Overclock.js/blob/e2c84df/engine/src/destruction/cells.js),
  [structure](https://github.com/Cookiebubba/Overclock.js/blob/e2c84df/engine/src/destruction/structure.js),
  [bodies](https://github.com/Cookiebubba/Overclock.js/blob/e2c84df/engine/src/destruction/bodies.js).
- Unreal Chaos: Voronoi pieces cut while authoring, a second material inside, a connection graph that lets clusters go
  ([guide](https://dev.epicgames.com/documentation/unreal-engine/fracturing-geometry-collections-user-guide)). Same parts as here.
- OpenFracture ([source](https://github.com/unitycoder/OpenFracture)): plane cuts with capped insides, needs closed meshes. The slabs avoid that.
- Smash Hit ([Cracking destruction](https://blog.voxagon.se/2014/05/13/cracking-destruction.html)): convex parts only, so every cut stays
  convex. The slabs use the same idea.

The last three were read for the parked spec (2026-12-01), not again.

## Reuse check

Bevy 0.20 has no mesh split. No crate cuts a textured mesh with a licence and Bevy version that fit (table in the parked spec). So:
Overclock.js ported (MIT, entry in `THIRD_PARTY_NOTICES.md`), hulls and bodies from `ol_physics::cook`, effects from `ol_fx`, maps through
`ol_texture`. New code: the slabs and the two arrangements `faces` and `staves`.

## Proof

Their JS run in Node is the oracle: `openlands/crates/ol_fracture/oracle/make.mjs` writes cells, damage, clumps and launches for fixed
inputs. The Rust port must give the same cell ids, links and freed sets, and numbers equal within 1e-9 (both use doubles).
The slabs have exact tests of their own: the pieces' volumes add up to the shell's, no piece leaves its cell, an open bowl works.

## Switch and numbers

`interact.fracture.enabled`: off in the game, on in the test level, until the owner passed look and cost; off = today's boxes.
Numbers of a kind of material are record fields; budgets and distances are tunables beside `interact.debris.*`.
One more breakable thing or material needs: a file.

## Rows

1. **Core**: cells, structure, clumps, launch, oracle tests. *Built 2026-12-29.*
2. **Slabs** (`shell.rs`): any mesh cut by cells, `faces` and `staves`. *Built 2026-12-29, headless only.* The hoops of a barrel are not in it.
3. **Inside look**: the two maps (`surface.rs`), records (`data.rs`, `framework/records/fracture_materials.ron`). *Built 2026-12-29.* Thin things
   (clay, glassware, cloth, straw, iron) have numbers of our own: the original has none for them.
4. **Things**: `thing.rs` breaks a whole thing at once (*built 2026-12-29, headless only*); open: worker cut, pieces in `ol_interaction_bevy`, the game's classes mapped. Level `breakables`: crate, barrel, urn, pot, bottle,
   switch on the panel. **First look of the owner.**
5. **Chips and dust.**
6. **Walls**: brick, stone, wood, glass, concrete as in their scene; holes in the body, falling sections, torn rims. Second look, beside theirs.
7. **Kept**: the wall's state in the save and over the net; blows and flying things as energy.
8. **Bake step and cost**, then on by default if both looks and the budget pass.
