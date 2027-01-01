//! Tunables and feature switch for interactive ground fog (`docs/specs/ground-fog.md`).

use ol_tunables::{AnyDef, Cost, Def, Effect, FeatureSwitch, Group, Source, Unit, def};

// spec: openlands/docs/specs/ground-fog.md
/// `ground_fog.enabled`.
pub const GROUND_FOG_ENABLED: Def<bool> = def!(bool "ground_fog.enabled" = false)
    .help("Interactive fluid-simulated ground fog around the player (off in the game until the owner passed its look and cost)")
    .source(Source::Guess)
    .group(Group::Effects);

/// `ground_fog.layers`.
pub const GROUND_FOG_LAYERS: Def<i64> = def!(int "ground_fog.layers" = 6)
    .range(1, 12)
    .unit(Unit::Count)
    .help("Ground fog: IGN-jittered volumetric raymarch steps inside the single deformed mesh (1 = flat single step, 6 = default smooth volume, 12 = finest)")
    .source(Source::Guess)
    .group(Group::Effects);

/// `ground_fog.height_m`.
pub const GROUND_FOG_HEIGHT_M: Def<f32> = def!(float "ground_fog.height_m" = 1.10)
    .range(0.15, 3.0)
    .unit(Unit::Meters)
    .help("Ground fog: peak thickness of the mist blanket above the ground")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.density`.
pub const GROUND_FOG_DENSITY: Def<f32> = def!(float "ground_fog.density" = 0.78)
    .range(0.05, 2.0)
    .unit(Unit::Ratio)
    .help("Ground fog: overall opacity multiplier")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.relief`.
pub const GROUND_FOG_RELIEF: Def<f32> = def!(float "ground_fog.relief" = 0.65)
    .range(0.0, 1.0)
    .unit(Unit::Ratio)
    .help("Ground fog: 3D surface billow relief (0 = flat sheet, 1 = tall sculptural marshmallow domes and valleys)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.relief_scale`.
pub const GROUND_FOG_RELIEF_SCALE: Def<f32> = def!(float "ground_fog.relief_scale" = 1.80)
    .range(0.25, 3.0)
    .unit(Unit::Ratio)
    .help("Ground fog: spatial scale of the 3D surface bumps (smaller = tighter marshmallow puffs, larger = broad rolling mounds)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.patchiness`.
pub const GROUND_FOG_PATCHINESS: Def<f32> = def!(float "ground_fog.patchiness" = 0.40)
    .range(0.0, 1.0)
    .unit(Unit::Ratio)
    .help("Ground fog: spatial heterogeneity and open patches (0 = continuous blanket, 1 = distinct drifting mist islands with gaps)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.patch_scale`.
pub const GROUND_FOG_PATCH_SCALE: Def<f32> = def!(float "ground_fog.patch_scale" = 1.05)
    .range(0.25, 3.0)
    .unit(Unit::Ratio)
    .help("Ground fog: spatial scale of the fog patches and open clearings (smaller = small scattered wisps, larger = wide drifting banks)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.vorticity`.
pub const GROUND_FOG_VORTICITY: Def<f32> = def!(float "ground_fog.vorticity" = 18.5)
    .range(0.0, 25.0)
    .unit(Unit::Ratio)
    .help("Ground fog: vorticity confinement strength (higher makes sharper swirling eddies behind feet and sword slashes)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.refill_s`.
pub const GROUND_FOG_REFILL_S: Def<f32> = def!(float "ground_fog.refill_s" = 3.2)
    .range(0.5, 20.0)
    .unit(Unit::Seconds)
    .help("Ground fog: e-folding time for parted mist to drift back in")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.viscosity`.
pub const GROUND_FOG_VISCOSITY: Def<f32> = def!(float "ground_fog.viscosity" = 0.45)
    .range(0.0, 4.0)
    .unit(Unit::Ratio)
    .help("Ground fog: velocity damping rate (1/s; lower lets swirls glide farther)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.flow_speed`.
pub const GROUND_FOG_FLOW_SPEED: Def<f32> = def!(float "ground_fog.flow_speed" = 3.0)
    .range(0.2, 4.0)
    .unit(Unit::Ratio)
    .help("Ground fog: advection travel multiplier (higher makes pushed mist and swirling eddies travel farther when you move or slash)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.blade_push`.
pub const GROUND_FOG_BLADE_PUSH: Def<f32> = def!(float "ground_fog.blade_push" = 2.1)
    .range(0.0, 5.0)
    .unit(Unit::Ratio)
    .help("Ground fog: velocity and clearing impulse multiplier for sword swings")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.body_push`.
pub const GROUND_FOG_BODY_PUSH: Def<f32> = def!(float "ground_fog.body_push" = 2.1)
    .range(0.0, 4.0)
    .unit(Unit::Ratio)
    .help("Ground fog: velocity and clearing impulse multiplier for moving characters")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.light_scatter`.
pub const GROUND_FOG_LIGHT_SCATTER: Def<f32> = def!(float "ground_fog.light_scatter" = 1.6)
    .range(0.0, 4.0)
    .unit(Unit::Ratio)
    .help("Ground fog: light scattering brightness multiplier for lanterns, point lights and sun")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.pressure_iters`.
pub const GROUND_FOG_PRESSURE_ITERS: Def<i64> = def!(int "ground_fog.pressure_iters" = 8)
    .range(2, 32)
    .unit(Unit::Count)
    .help("Ground fog: Jacobi pressure solver iterations per frame (fewer is faster, more gives cleaner vortices)")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.range_m`.
pub const GROUND_FOG_RANGE_M: Def<f32> = def!(float "ground_fog.range_m" = 32.0)
    .range(12.0, 64.0)
    .unit(Unit::Meters)
    .help("Ground fog: world width of the simulated fog window centred on the player/camera")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// `ground_fog.soft_depth_m`.
pub const GROUND_FOG_SOFT_DEPTH_M: Def<f32> = def!(float "ground_fog.soft_depth_m" = 0.50)
    .range(0.05, 1.5)
    .unit(Unit::Meters)
    .help("Ground fog: soft depth-fade distance where the mist meets legs, walls, pillars and floor")
    .source(Source::Owner("2027-01-01"))
    .group(Group::Effects);

/// All `ground_fog.*` tunables, for `mw_devtools_bevy`'s `CATALOG`.
pub const TUNABLES: &[&dyn AnyDef] = &[
    &GROUND_FOG_ENABLED,
    &GROUND_FOG_LAYERS,
    &GROUND_FOG_HEIGHT_M,
    &GROUND_FOG_DENSITY,
    &GROUND_FOG_RELIEF,
    &GROUND_FOG_RELIEF_SCALE,
    &GROUND_FOG_PATCHINESS,
    &GROUND_FOG_PATCH_SCALE,
    &GROUND_FOG_VORTICITY,
    &GROUND_FOG_REFILL_S,
    &GROUND_FOG_VISCOSITY,
    &GROUND_FOG_FLOW_SPEED,
    &GROUND_FOG_BLADE_PUSH,
    &GROUND_FOG_BODY_PUSH,
    &GROUND_FOG_LIGHT_SCATTER,
    &GROUND_FOG_PRESSURE_ITERS,
    &GROUND_FOG_RANGE_M,
    &GROUND_FOG_SOFT_DEPTH_M,
];

// spec: openlands/docs/specs/ground-fog.md
/// Feature switch on [`GROUND_FOG_ENABLED`].
pub const GROUND_FOG: FeatureSwitch = FeatureSwitch::new(&GROUND_FOG_ENABLED)
    .label("Ground fog (fluid)")
    .effect(Effect::Skips)
    .cost(&[Cost::Gpu("ground_fog_sim")])
    .at(file!(), line!());
