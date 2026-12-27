<p align="center"><img src="logo.png" alt="Openlands" width="256"></p>

# Openlands

An engine for open-world RPGs, on [Bevy](https://bevy.org). Morrowind runs on it as a showcase, under the name Scrib;
any other game could take its place.

| Part | What it is | Start here |
|---|---|---|
| [`openlands/`](openlands) | **Openlands**, the engine (`ol_*` crates), which knows no game: streaming, records and mods, rendering, weather, animation, physics, UI, saves | [ARCHITECTURE](openlands/docs/ARCHITECTURE.md) |
| [`scrib/`](scrib) | **Scrib**, the Morrowind layer and game (`mw_*` crates, `apps/scrib`) | [ROADMAP](scrib/docs/ROADMAP.md) |

Morrowind's data is not included: point the game at your own install.

## License

[GPL-3.0-or-later](LICENSE), with an additional permission (GPLv3 section 7) for GPU vendor runtimes such as
NVIDIA DLSS ([LICENSE-EXCEPTION.md](LICENSE-EXCEPTION.md)). The game binary contains no NVIDIA code: DLSS is an
optional plugin package (`openlands/plugins/ol_dlss`) installed separately. Vendored crates under
`openlands/vendor/` keep their own licences. Bundled third-party assets: the Quaternius Universal Animation
Library 1 and 2 (CC0 1.0, by Quaternius; Git LFS) in `scrib/assets/animation/quaternius/` (`PROVENANCE.md`).

Until 2026-12-27 the engine was called superfargoth (crates `sf_*`) and the game Bevyrrowind; older documents and
commits use those names. Until 2026-10-25 they were two repositories (`superfargoth`, MIT OR Apache-2.0 then, and
`bevyrrowind`); both histories are merged here.
