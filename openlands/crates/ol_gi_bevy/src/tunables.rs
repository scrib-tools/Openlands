//! Live tunables for dynamic probe GI cascades and probe relocation (`lighting-v2.md` Stage 3).

use ol_tunables::{Cost, Def, Effect, FeatureSwitch, Source, Unit, def};

/// `gi.cascades.enabled`: camera-following toroidal DDGI probe cascades outdoors (off in the
/// real game until the owner signs off on look and GPU cost; on in test scenes).
// spec: openlands/docs/specs/lighting-v2.md
pub const CASCADES_ENABLED: Def<bool> = def!(bool "gi.cascades.enabled" = false)
    .help("Outdoors, run 4 camera-following toroidal DDGI probe cascades as the unified indirect light solver")
    .source(Source::Owner("lighting-v2.md Stage 3 (off until visual sign-off)"));

/// Live switch for [`CASCADES_ENABLED`].
pub const CASCADES_SWITCH: FeatureSwitch = FeatureSwitch::new(&CASCADES_ENABLED)
    .label("Unified cascaded DDGI outdoors")
    .effect(Effect::Skips)
    .cost(&[Cost::Gpu("gi/probe_update")])
    .at(file!(), line!());

/// `gi.relocation.enabled`: per-probe relocation and backface classification (Majercik et al. 2019).
// spec: openlands/docs/specs/lighting-v2.md
pub const RELOCATION_ENABLED: Def<bool> = def!(bool "gi.relocation.enabled" = true)
    .help("Relocate DDGI probes out of thin walls and deactivate probes trapped inside solid geometry")
    .source(Source::Industry("Majercik et al. 2019 / RTXGI"));

/// `gi.cascades.probes_per_frame`: total probe updates traced per frame across all outdoor cascades.
pub const CASCADES_PROBES_PER_FRAME: Def<i64> = def!(int "gi.cascades.probes_per_frame" = 1024)
    .range(64, 4096)
    .unit(Unit::Count)
    .help("Probes re-traced per frame across all exterior DDGI cascades")
    .source(Source::Guess);

/// `gi.cascades.rays`: rays traced per probe update in exterior cascades (clamped to `ol_gi::MAX_RAYS`).
pub const CASCADES_RAYS: Def<i64> = def!(int "gi.cascades.rays" = 128)
    .range(16, 128)
    .unit(Unit::Count)
    .help("Rays traced per probe update in exterior DDGI cascades (32 fixed + remaining rotated)")
    .source(Source::Industry("Majercik et al. 2019 / RTXGI"));

/// `gi.cascades.hysteresis`: steady-state temporal hysteresis for exterior DDGI cascades.
pub const CASCADES_HYSTERESIS: Def<f32> = def!(float "gi.cascades.hysteresis" = 0.97)
    .range(0.0, 0.995)
    .unit(Unit::Ratio)
    .help("Steady-state temporal EMA hysteresis for exterior DDGI probe irradiance/sky visibility")
    .source(Source::Industry("Majercik et al. 2019 / RTXGI (0.97 calm steady state with 1/n warm-up)"));

/// `gi.cascades.intensity`: irradiance multiplier applied when sampling exterior cascades.
pub const CASCADES_INTENSITY: Def<f32> = def!(float "gi.cascades.intensity" = 1.0)
    .range(0.0, 4.0)
    .help("Irradiance multiplier on exterior DDGI probe cascades")
    .source(Source::Guess);

/// `gi.cascades.ambient_scale`: multiplier on flat ambient inside exterior DDGI cascades (0: probes replace it).
pub const CASCADES_AMBIENT_SCALE: Def<f32> = def!(float "gi.cascades.ambient_scale" = 0.0)
    .range(0.0, 1.0)
    .help("Flat ambient multiplier inside exterior DDGI cascades (0 lets probes replace flat ambient)")
    .source(Source::Industry("DDGI / Lumen"));

/// `gi.blas.max_builds_per_frame`: per-frame Solari BLAS build cap (`lighting-v2.md` Stage 3b).
pub const BLAS_MAX_BUILDS_PER_FRAME: Def<i64> = def!(int "gi.blas.max_builds_per_frame" = 16)
    .range(1, 256)
    .unit(Unit::Count)
    .help("Maximum ray-tracing BLAS builds submitted per frame during exterior cell streaming")
    .source(Source::Guess);

/// `gi.debug`: live GI-only visualization in the PBR shader (`off`, `irradiance`, `diffuse`, `sky_vis`, `history`, `traced_mismatch`, `reference`).
// spec: openlands/docs/specs/lighting-v2.md
pub const DEBUG_VIEW: Def<&'static str> = def!(choice "gi.debug" = "off")
    .choices(&["off", "irradiance", "diffuse", "sky_vis", "history", "traced_mismatch", "reference"])
    .help("GI debug view: off (normal PBR), irradiance (pure GI on neutral grey), diffuse (GI x albedo), sky_vis (0..1), history (gather history heat map), traced_mismatch (RT vs depth prepass), reference (progressive path-traced ground truth)")
    .source(Source::Owner("2026-12-29: GI-only view via dev console"));

/// `gi.gather.enabled`: the per-pixel final gather (off in the real game until the owner passed its look and cost).
// spec: openlands/docs/specs/gi-final-gather.md
pub const GATHER_ENABLED: Def<bool> = def!(bool "gi.gather.enabled" = false)
    .help("Bounced light of opaque surfaces from one ray per low-resolution pixel; the probes only light the ray's hit")
    .source(Source::Owner("gi-final-gather.md (off until visual sign-off)"));

/// Live switch for [`GATHER_ENABLED`].
pub const GATHER_SWITCH: FeatureSwitch = FeatureSwitch::new(&GATHER_ENABLED)
    .label("Per-pixel bounced light")
    .effect(Effect::Skips)
    .cost(&[Cost::Gpu("gi/world_cache"), Cost::Gpu("gi/gather_trace"), Cost::Gpu("gi/gather_denoise"), Cost::Gpu("gi/gather_upsample")])
    .at(file!(), line!());

/// `gi.gather.resolution`: rays across the view as a share of the internal width.
pub const GATHER_RESOLUTION: Def<&'static str> = def!(choice "gi.gather.resolution" = "1/3")
    .choices(&["1/2", "1/3", "1/4"])
    .help("Rays across the picture as a share of the internal width, one ray each")
    .source(Source::Guess);

/// `gi.gather.cache_bounce`: second and later bounces from the probes.
pub const GATHER_CACHE_BOUNCE: Def<bool> = def!(bool "gi.gather.cache_bounce" = true)
    .help("Add the probes' light where a gather ray lands (second and later bounces); off shows the first bounce alone")
    .source(Source::Industry("AC Shadows, Indiana Jones: ray hits lit by the probe cascades"));

/// `gi.gather.probe_rays`: a ray's hit asks one probe by a ray to it. Only while the gather runs without `world_cache`.
pub const GATHER_PROBE_RAYS: Def<bool> = def!(bool "gi.gather.probe_rays" = true)
    .help("Where a GI ray lands, trace one more ray to the probe it takes light from: a probe behind a wall gives nothing")
    .source(Source::Industry("SDFDDGI, Hu et al. 2020: exact probe visibility per pixel, thinned"));

/// `gi.gather.world_cache`: spatial-hash world-space radiance cache for gather hit bounces (replaces DDGI at the hit).
// spec: openlands/docs/specs/gi-final-gather.md
// cost: none (inactive while gi.gather.enabled is false; measured under gi.gather.enabled / gi/world_cache)
pub const GATHER_WORLD_CACHE: Def<bool> = def!(bool "gi.gather.world_cache" = true)
    .help("Use a spatial-hash world-space radiance cache at gather ray hits instead of DDGI probes (no thin-wall leak or cascade snap)")
    .source(Source::Industry("Bevy Solari / ReGIR world-space radiance hash cache"));

/// `gi.gather.directional`: L1 Zonal Harmonics directional gather for full-resolution normal-map indirect relief.
// spec: openlands/docs/specs/gi-final-gather.md
// cost: none (inactive while gi.gather.enabled is false; measured under gi.gather.enabled)
pub const GATHER_DIRECTIONAL: Def<bool> = def!(bool "gi.gather.directional" = true)
    .help("Carry chroma-preserving L1 luminance direction through the gather denoiser and evaluate Geomerics ZH against the shading normal")
    .source(Source::Industry("Geomerics Enlighten / Frostbite non-negative Zonal Harmonics"));

/// `gi.gather.speck_guard`: no bright specks on surfaces that just came into view.
pub const GATHER_SPECK_GUARD: Def<bool> = def!(bool "gi.gather.speck_guard" = true)
    .help("Hold lone bright cells to their neighbours and blur newly seen surfaces wider, until enough frames are averaged")
    .source(Source::Industry("Renzora denoise.wesl suppress_speck and SHORT_HISTORY"));

/// `gi.gather.history_frames`: most frames a pixel averages over.
pub const GATHER_HISTORY_FRAMES: Def<i64> = def!(int "gi.gather.history_frames" = 32)
    .range(1, 128)
    .unit(Unit::Count)
    .help("Most frames the gather averages over: more is calmer and slower to follow a change of light")
    .source(Source::Industry("Renzora denoise.wesl DIFFUSE_MAX_HISTORY"));

/// `gi.gather.blur_passes`: a-trous passes after the temporal one.
pub const GATHER_BLUR_PASSES: Def<i64> = def!(int "gi.gather.blur_passes" = 4)
    .range(0, 5)
    .unit(Unit::Count)
    .help("Blur passes over the gathered light, each twice as wide as the last")
    .source(Source::Industry("SVGF, Schied et al. 2017 (five)"));

/// `gi.reflections.enabled`: forward+ glossy screen-space + HWRT reflections (off in the real
/// game until the owner signs off on look and GPU cost; on in test scenes).
// spec: openlands/docs/specs/gi-final-gather.md
pub const REFLECTIONS_ENABLED: Def<bool> = def!(bool "gi.reflections.enabled" = false)
    .help("Glossy reflections on smooth opaque surfaces (roughness < 0.55): screen-space depth march with HWRT fallback, temporal + lobe-footprint bilateral denoise")
    .source(Source::Owner("gi-final-gather.md (off until visual sign-off)"));

/// Live switch for [`REFLECTIONS_ENABLED`].
pub const REFLECTIONS_SWITCH: FeatureSwitch = FeatureSwitch::new(&REFLECTIONS_ENABLED)
    .label("Glossy reflections (SSRT + HWRT)")
    .effect(Effect::Skips)
    .cost(&[Cost::Gpu("gi/refl_trace"), Cost::Gpu("gi/refl_resolve"), Cost::Gpu("gi/refl_denoise")])
    .at(file!(), line!());

/// Every tunable declared by `ol_gi_bevy`.
pub const TUNABLES: &[&dyn ol_tunables::AnyDef] = &[
    &CASCADES_ENABLED,
    &RELOCATION_ENABLED,
    &CASCADES_PROBES_PER_FRAME,
    &CASCADES_RAYS,
    &CASCADES_HYSTERESIS,
    &CASCADES_INTENSITY,
    &CASCADES_AMBIENT_SCALE,
    &BLAS_MAX_BUILDS_PER_FRAME,
    &DEBUG_VIEW,
    &GATHER_ENABLED,
    &GATHER_RESOLUTION,
    &GATHER_CACHE_BOUNCE,
    &GATHER_PROBE_RAYS,
    &GATHER_WORLD_CACHE,
    &GATHER_DIRECTIONAL,
    &GATHER_SPECK_GUARD,
    &GATHER_HISTORY_FRAMES,
    &GATHER_BLUR_PASSES,
    &REFLECTIONS_ENABLED,
];
