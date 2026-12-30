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

/// `gi.debug`: live GI-only visualization in the PBR shader (`off`, `irradiance`, `diffuse`, `sky_vis`).
// spec: openlands/docs/specs/lighting-v2.md
pub const DEBUG_VIEW: Def<&'static str> = def!(choice "gi.debug" = "off")
    .choices(&["off", "irradiance", "diffuse", "sky_vis"])
    .help("GI debug view: off (normal PBR), irradiance (pure GI on neutral grey), diffuse (GI x albedo only, no direct/specular), sky_vis (probe sky-hit visibility 0..1)")
    .source(Source::Owner("2026-12-29: GI-only view via dev console"));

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
];
