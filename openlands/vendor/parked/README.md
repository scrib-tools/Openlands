# Parked patches (all applied)

All three previously parked patches have been verified and applied to the vendored crates and game app in Slice 1:

1. `LT-4-cluster-main-pass-viewport.diff`: applied via upstream `#26236` (`openlands/vendor/bevy_pbr/src/render/clustered_forward.wesl`).
2. `SH-20-mover-shadow-refresh.diff`: applied to `openlands/vendor/bevy_pbr/src/render/light.rs` (`ShadowMoverRefresh`).
3. `SH-20-scrib-app.diff`: applied to `scrib/crates/mw_game_core/src/perf.rs`, `scrib/crates/mw_environment_bevy/src/render.rs`, and `scrib/apps/scrib/src/main.rs` (`--off movershadows`).
