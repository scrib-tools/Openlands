# Visual checks: textures

Open visual checks: texture streaming (TX-3). Older TX- checks (TX-lab, TX-5, TX-6) live in
[`rendering.md`](rendering.md). Index and how-to: [`../visual-checks.md`](../visual-checks.md).

## Streaming (openlands `textures.md` §6, S4)

### TX-3: Textures stream in by distance, no pop, nothing missing (textures.md S4d, ROADMAP 1.20, built 2026-11-30)
- Built: big textures load only their small mip levels (down to 256 px, the floor) and the sharp ones stream in for
  what is near on screen, under a budget; the GPU copies the levels it keeps (first run on a GPU: this check).
- Run: `bash scrib/tools/owner_launch.sh scene level-texture-stream-lab` (synthetic `levels/texture-stream-lab.ron`,
  camera `start`, 12:00, `--weather clear`, `--set texture.stream.enabled=true`). 16 panels at 3-200 m, each a 4096²
  chart whose every mip level shows its number (red 0, orange 1, yellow 2, green 3, cyan 4 = the floor, blue 5...;
  High caps textures at 2048, so the nearest panels top out at 1).
  Keys: Up/Down fly along the row, B halves the budget, Shift+B automatic budget, N tinted/neutral charts. Bottom line:
  resident / budget MiB, queue, largest upload per frame. Log: `texture.stream:` lines.
- Look at: the near panels in the first seconds, then fly to the far end and back.
- Questions: (1) Do the near panels turn from a blurry cyan 4 to a crisp low digit within a second or two, with no
  black, missing or garbled frame? (2) Flying with Up/Down, do digits step down ahead and back up behind with no
  flicker? (3) B a few times: do the sharpened panels fall back toward 4 while none goes black or vanishes?
  (4) N: do all panels switch at once and stay sharp near?
- Reachable: `mw_exterior_bevy` `level::texture_stream_lab::tests` (headless: 32 charts at their floor in the
  `StreamCatalog` through the VFS source, nearest panel promoted to 0, farthest at its floor, N and B act).
- Status: FAIL 2026-11-30, run 1 (owner): "minimum digit was 4, nothing under 4 even being very close"; floor levels
  changed smoothly with no flicker (Q2 only at the floor); B not judged (nothing above the floor to drop); N switches all
  at once (Q4 yes). Cause: the wanted pass read `ViewVisibility` between Bevy's reset and `CheckVisibility`, so every
  panel looked hidden (no `texture.stream:` line all run). Fixed (Wanted after `CheckVisibility`); re-check all four.
  PASS 2026-11-30, run 2 (807306ca, owner): nearest panels sharpen to 2 = the cap of the owner's saved Medium preset
  (1024 on a 4096 chart; log "sg.textures medium"), no flicker, B: none black or vanishing, N all at once. Log: ~100
  promotions, B demotes and Shift+B re-promotes, no GPU error: first GPU run of the level copy OK.

### REMAKE-1: the remade Hlaalu house beside Morrowind's own (`owner_launch.sh scene level-hlaalu-house --profile hlaalu-house --cache <its store>`)
- Kind: test scene `level-hlaalu-house` (dev build), 11:00, clear, camera `side by side`. Needs the mod and profile `hlaalu-house` (local, unpublished) baked in a store of its own, else the game's own store is baked over.
- Built: left the remade house: outside from kit pieces, its room inside the same walls, one swing door, a real window. Right Morrowind's house (Balmora, Dralcea Arethi's) with the installed texture packs; its door loads into its cell and does not lead back here.
- Do: F11 to walk. Left: up the steps, `E` on the door, walk in, look back through the door and out of the window. Right: `E` on the door.
- Not in it yet: streaming (all is loaded at once), low levels, its own collision shapes, things in the niche, urns and lantern outside.
- Ask (yes/no): (1) Do inside and outside read as one house, door and window at the same places? (2) Is the room's light right by day, from the street and standing in it? (3) Is the remade house the better one from the street? (4) Can you walk in and about without getting stuck?
- Reachable (runs of 2026-12-27, their logs): `activate: Door (hl_door`, `interact: 1 swing doors indexed`; the old door: `reveal: door ... dralcea arethi's house`. Not proven: walking in on foot. Known: the light in the room is the street's sky light, even and bluish; no indoor light inside an outdoor place exists yet.
- Owner 2026-12-27: (1) yes; (2) yes and no: too dark inside, more than one window if possible, blue sheen in the shade, no eye adaptation, at night no light spills out (BG-675, 676, 677); (3) yes, "maybe a little bit too bright and clean but I guess it's a taste thing"; the glass should be green; the folding screen's cloth (BG-678); (4) yes, but the first-person camera is jumpy and the arms pop in (BG-529, BG-644).
- Second look, ready 2026-12-27: rain and hours on the panel (Insert), green glass, two more windows (over the bed, left side; two wall hangings gone for them); the five others are our own shorter ones, clear of the bench.
  Ask: (5) Does the rain stop at the roof and the awning, with no drop falling in the room? (6) Do the three windows sit right, from the street and from the room? (7) Is the glass the right green? (8) Do the hangings look right? Ran in the rain (log: `weather Rain (forced)`, kit 6 rows).
  Third look, ready to bake 2026-12-27 (BG-679): the panes have a tint layer. First bake the profile `hlaalu-house` into its own store again (one model and one texture are new), with a dev build of today. Fixed: 11:00, clear.
  Ask: (9) Camera `new window from inside`: is the street green through the panes, and still bright (not black)? (10) Camera `new street`: do the windows look as they did before, green with a dark room behind?
  Known: in rain the street's haze also stands in the room.
- Status: shape and outside passed; the light inside not; second look awaiting owner.
