# Visual checks: interactive ground fog

Spec: [ground-fog.md](../../../openlands/docs/specs/ground-fog.md).

### GRF-1 — Interactive fluid ground fog courtyard (`level-ground-fog`)
- **Status:** awaiting owner (run 8, 2027-01-01; run 7 owner called look "perfect" and tuned final defaults — one nitpick: sawtooth triangles visible along terrace cliff edge from back-facing downward slopes; fixed by discarding `!is_front && ray_dir.y <= 0.015` + baked owner's run 7 tuned defaults)
- **Scene:** `scrib scene level-ground-fog` (hour 21.5, clear, starts in third-person player mode with `iron longsword`, `--set ground_fog.enabled=true`)
- **Reachability:** `mw_exterior_bevy::level::ground_fog_lab::tests::ground_fog_level_and_kit_load_and_hold_sword_and_lights`, `ol_ground_fog_bevy::tests::*`, `ol_ground_fog::tests::*`
- **Look for:** walk, roll (`Shift`), draw sword (`F`) and swing (`LMB` / `R`) through the ground mist; check (1) no visible stacked horizontal slices even at low camera angles (single deformed mesh + IGN raymarch), (2) fast frame rate & low `ground_fog_sim` / transparent GPU ms (`F3`), (3) vertices stay world-locked when walking (zero global swimming), (4) no spikes climbing pillars/pedestals/lampposts while ramps & stairs stay smooth, (5) clear bright-white top / darker shadowed bottom gradient + sharp outward-pushed sword wakes.
