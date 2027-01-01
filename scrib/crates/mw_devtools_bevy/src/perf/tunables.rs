//! Tunables overrides of a game run (`openlands/docs/specs/tunables.md` "Live in Bevy", slice T3):
//! `--set name=value` and `--tunables <file.toml>` (view flags, [`super::PerfFlags`]) and, in
//! interactive runs only, the user dev file `<user data>/tunables.toml` (UE `ConsoleVariables.ini`),
//! all at the `CommandLine` layer. How they apply, what a refused one does and what a benchmark records is the engine's
//! ([`RunTunables`]); here is what only this game knows: its [`CATALOG`], its files and its commands.
//!
//! [`CATALOG`] lists every crate's `TUNABLES` slice, for `scrib tunables --md` (no window, no
//! app); a run warns about a declared tunable missing from it.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use bevy_app::prelude::*;
pub use ol_devpanel_bevy::run_tunables::TUNABLES_META;
use ol_devpanel_bevy::run_tunables::RunTunables;
use ol_tunables_bevy::catalog::TunableList;
use ol_tunables_bevy::{Catalog, TunablesAppExt};
pub use ol_tunables_bevy::catalog::{non_default_label, run_overrides};
pub use ol_tunables_bevy::overrides::OverrideSet;
use ol_tunables_bevy::ol_tunables::{self, AnyDef};

/// The file name of the user dev file in the user data folder.
pub const USER_FILE_NAME: &str = "tunables.toml";

/// Every crate's `TUNABLES` list (crate, list). A crate that declares tunables adds its list here, so
/// `scrib tunables --md` shows them; a run logs a warning for a declared tunable that isn't, and CI fails
/// (`node tools/tunables-catalog.mjs --check`, which reads this list and `live_switches::LIVE`).
pub const CATALOG: &[(&str, &[&dyn AnyDef])] = &[
    // Game copies carrying the old env names first: a def listed twice keeps its first metadata.
    ("mw_devtools_bevy::live_ab", crate::live_ab::PANEL_ALIASES),
    ("mw_environment_bevy::shadow_tunables", mw_environment_bevy::shadow_tunables::ALIASES),
    ("ol_fx", ol_fx::TUNABLES),
    ("ol_cloth", ol_cloth::TUNABLES),
    ("ol_cloth::drawing", ol_cloth::DRAWING_TUNABLES),
    ("ol_cloth::near", ol_cloth::NEAR_TUNABLES),
    ("ol_cloth::sim", ol_cloth::SIM_TUNABLES),
    ("ol_cloth::push", ol_cloth::PUSH_TUNABLES),
    ("ol_cloth::parts", ol_cloth::PARTS_TUNABLES),
    ("ol_heat", ol_heat::TUNABLES),
    ("ol_ground_fog", ol_ground_fog::TUNABLES),
    ("ol_mount", ol_mount::settings::TUNABLES),
    ("ol_human", ol_human::TUNABLES),
    ("ol_skin_bevy", ol_skin_bevy::TUNABLES),
    ("ol_wildlife", ol_wildlife::settings::TUNABLES),
    ("ol_effects", ol_effects::TUNABLES),
    ("ol_reactions_bevy", ol_reactions_bevy::TUNABLES),
    ("ol_audio", ol_audio::TUNABLES),
    ("mw_assets", mw_assets::TUNABLES),
    ("ol_character_bevy", ol_character_bevy::TUNABLES),
    ("ol_app_bevy::executors", ol_app_bevy::executors::TUNABLES),
    ("ol_tunables_bevy::rest", ol_tunables_bevy::rest::TUNABLES),
    ("ol_world", ol_world::TUNABLES),
    ("ol_physics", ol_physics_bevy::ol_physics::TUNABLES),
    ("ol_physics_bevy::body_block", ol_physics_bevy::body_block::TUNABLES),
    ("ol_controller::balance", ol_controller::balance::TUNABLES),
    ("ol_controller::brush", ol_controller::brush::TUNABLES),
    ("ol_physics_bevy::stream", ol_physics_bevy::stream::TUNABLES),
    ("ol_physics_bevy::knockdown", ol_physics_bevy::knockdown::TUNABLES),
    ("ol_water_bevy", mw_environment_bevy::water::WATER_TUNABLES),
    ("ol_water_fx_bevy", mw_environment_bevy::water::WATER_SPRAY_TUNABLES),
    ("mw_water::sea_state", mw_environment_bevy::water::SEA_STATE_TUNABLES),
    ("mw_water::optics", mw_environment_bevy::water::WATER_OPTICS_TUNABLES),
    ("ol_water_bevy::caustics", mw_environment_bevy::water::WATER_CAUSTICS_TUNABLES),
    ("ol_water::caustics", mw_environment_bevy::water::WATER_CAUSTICS_LOOK_TUNABLES),
    ("ol_water_bevy::shafts", mw_environment_bevy::water::WATER_SHAFTS_TUNABLES),
    ("ol_water::shafts", mw_environment_bevy::water::WATER_SHAFTS_LOOK_TUNABLES),
    ("ol_water", mw_environment_bevy::water::WATER_CORE_TUNABLES),
    ("mw_environment_bevy::water_network", mw_environment_bevy::water_network::TUNABLES),
    ("ol_water::lens", mw_environment_bevy::water::WATER_LENS_LOOK_TUNABLES),
    ("ol_water::lens_rain", mw_environment_bevy::water::WATER_LENS_RAIN_TUNABLES),
    ("ol_water::waterline", mw_environment_bevy::water::WATERLINE_TUNABLES),
    ("ol_water::level_map", mw_environment_bevy::water::WATER_LEVEL_MAP_TUNABLES),
    ("ol_lod_bevy", ol_lod_bevy::TUNABLES),
    ("ol_bigworld", ol_bigworld::tunables::TUNABLES),
    ("ol_rockgen::boulder", ol_rockgen::boulder::tunables::TUNABLES),
    ("ol_rockgen_bevy", ol_rockgen_bevy::tunables::TUNABLES),
    ("ol_scatter_bevy", ol_scatter_bevy::tunables::TUNABLES),
    ("ol_scenekit", ol_scenekit_bevy::ol_scenekit::TUNABLES),
    ("ol_terrain_bevy", ol_terrain_bevy::TUNABLES),
    ("ol_bake", ol_bake::TUNABLES),
    ("ol_shore", ol_shore::TUNABLES),
    ("ol_terrain::ground_shapes", ol_terrain_bevy::GROUND_SHAPE_TUNABLES),
    ("ol_surface_bevy", ol_surface_bevy::TUNABLES),
    ("ol_gi_bevy", ol_gi_bevy::TUNABLES),
    ("ol_picture_bevy", ol_picture_bevy::TUNABLES),
    ("ol_stage_bevy", ol_stage_bevy::TUNABLES),
    ("ol_groundcover", ol_groundcover::tunables::TUNABLES),
    ("ol_groundcover::statics", ol_groundcover::tunables::STATICS_TUNABLES),
    ("ol_groundcover_bevy", ol_groundcover_bevy::tunables::TUNABLES),
    ("ol_atmos_bevy", ol_atmos_bevy::TUNABLES),
    ("ol_precip_bevy", ol_weather_bevy::ol_precip_bevy::TUNABLES),
    ("ol_weather_bevy", ol_weather_bevy::TUNABLES),
    ("ol_weathermap_bevy", ol_weathermap_bevy::TUNABLES),
    ("ol_sky::enclosure", ol_sky_bevy::ol_sky::enclosure::TUNABLES),
    ("ol_sky::exposure", ol_sky_bevy::ol_sky::exposure::TUNABLES),
    ("ol_sky::face_light", ol_sky_bevy::ol_sky::face_light::TUNABLES),
    ("ol_sky::fill", ol_sky_bevy::ol_sky::fill::TUNABLES),
    ("ol_sky::glare", ol_sky_bevy::ol_sky::glare::TUNABLES),
    ("ol_sky::local_exposure", ol_sky_bevy::ol_sky::local_exposure::TUNABLES),
    ("ol_sky::local_shadows", ol_sky_bevy::ol_sky::local_shadows::TUNABLES),
    ("ol_sky::shadow_atlas", ol_sky_bevy::ol_sky::shadow_atlas::TUNABLES),
    ("ol_sky::sun_gate", ol_sky_bevy::ol_sky::sun_gate::TUNABLES),
    ("ol_sky::sun_step", ol_sky_bevy::ol_sky::sun_step::TUNABLES),
    ("ol_sky::cascade_hold", ol_sky_bevy::ol_sky::cascade_hold::TUNABLES),
    ("ol_sky_bevy::moon", ol_sky_bevy::MOON_TUNABLES),
    ("ol_sky_bevy::lamp_shadow_switch", ol_sky_bevy::lamp_shadow_switch::TUNABLES),
    ("ol_sky_bevy::local_lights", ol_sky_bevy::local_lights::TUNABLES),
    ("ol_sky_bevy::shadow_budget", ol_sky_bevy::SHADOW_BUDGET_TUNABLES),
    ("ol_lamp_place_bevy", ol_lamp_place_bevy::TUNABLES),
    ("ol_sky_bevy::quality", ol_sky_bevy::quality::TUNABLES),
    ("ol_diag_bevy::crash", ol_diag_bevy::crash::TUNABLES),
    ("ol_devpanel_bevy::perf_panel", crate::perf_panel::TUNABLES),
    ("ol_devpanel_bevy::switch_probe", crate::switch_probe::TUNABLES),
    ("ol_devpanel_bevy::flip_ab", crate::perf::flip_ab::TUNABLES),
    ("ol_devpanel_bevy::console_ab", crate::perf::console_ab::TUNABLES),
    ("mw_environment_bevy::quality_tunables", mw_environment_bevy::quality_tunables::TUNABLES),
    ("mw_environment_bevy::look", mw_environment_bevy::look::TUNABLES),
    ("mw_environment_bevy::worldgen_water", mw_environment_bevy::worldgen_water::TUNABLES),
    ("ol_water::swim", mw_environment_bevy::swim::TUNABLES),
    ("ol_controller::body_turn", mw_walkers_bevy::walkers::TURN_TUNABLES),
    ("ol_anim_graph::foot", mw_walkers_bevy::walkers::FOOT_TUNABLES),
    ("ol_anim_graph::body", mw_walkers_bevy::walkers::BODY_TUNABLES),
    ("ol_anim_bevy::param_switch", mw_walkers_bevy::walkers::SWITCH_TUNABLES),
    ("ol_anim_graph::foot_steps", mw_walkers_bevy::walkers::STEP_TUNABLES),
    ("ol_anim_graph::join", mw_walkers_bevy::walkers::JOIN_TUNABLES),
    ("ol_controller::swim", mw_environment_bevy::swim::SPEED_TUNABLES),
    ("ol_action::swim", mw_environment_bevy::swim::STROKE_TUNABLES),
    ("ol_water::breath", mw_environment_bevy::breath::TUNABLES),
    ("ol_buoyancy_bevy", mw_environment_bevy::float::TUNABLES),
    ("mw_environment_bevy::float", mw_environment_bevy::float::CORPSE_TUNABLES),
    ("mw_environment_bevy::water_fx", mw_environment_bevy::water_fx::TUNABLES),
    ("ol_tunables::presets", ol_tunables::presets::TUNABLES),
    ("ol_ai_bevy::perception", ol_ai_bevy::perception::PERCEPTION_TUNABLES),
    ("ol_ai_bevy::concerns", ol_ai_bevy::concerns::CONCERN_TUNABLES),
    ("ol_ai_bevy::combat", ol_ai_bevy::combat::COMBAT_TUNABLES),
    ("ol_ai_bevy::fighter", ol_ai_bevy::fighter::FIGHTER_TUNABLES),
    ("ol_ai_bevy::link_cross", ol_ai_bevy::link_cross::TUNABLES),
    ("ol_ai_bevy::cover", ol_ai_bevy::cover::COVER_TUNABLES),
    ("ol_ai_bevy::flight", ol_ai_bevy::flight::FLIGHT_TUNABLES),
    ("ol_ai_bevy::callouts", ol_ai_bevy::callouts::CALLOUT_TUNABLES),
    ("ol_ai_bevy::memory", ol_ai_bevy::memory::MEMORY_TUNABLES),
    ("ol_anim::tint", ol_anim::tint::TUNABLES),
    ("ol_anim::foot_lock", ol_anim::foot_lock::TUNABLES),
    ("ol_ai_bevy::discovery", ol_ai_bevy::discovery::DISCOVER_TUNABLES),
    ("ol_ai_bevy::exec", ol_ai_bevy::exec::TUNABLES),
    ("ol_ai_bevy::alloc", ol_ai_bevy::alloc::ALLOC_TUNABLES),
    ("ol_ai_bevy::labels", ol_ai_bevy::labels::TUNABLES),
    ("ol_ai_bevy::slots", ol_ai_bevy::slots::TUNABLES),
    ("ol_ai_bevy::errand", ol_ai_bevy::errand::TUNABLES),
    ("ol_ai_bevy::follow", ol_ai_bevy::follow::TUNABLES),
    ("ol_ai_bevy::schedule", ol_ai_bevy::schedule::SCHEDULE_TUNABLES),
    ("ol_ai_bevy::logical", ol_ai_bevy::PROMOTE_TUNABLES),
    ("ol_ai_bevy::ambient", ol_ai_bevy::AMBIENT_TUNABLES),
    ("ol_crime_bevy", ol_crime_bevy::TUNABLES),
    ("ol_save_bevy", ol_save_bevy::TUNABLES),
    ("ol_death_bevy", ol_death_bevy::TUNABLES),
    ("mw_walkers_bevy::ambient", mw_walkers_bevy::ambient::SHELTER_TUNABLES),
    ("ol_people_bevy::directive_drive", ol_people_bevy::directive_drive::TUNABLES),
    ("ol_people_bevy::in_view", ol_people_bevy::in_view::TUNABLES),
    ("mw_walkers_bevy::door_openers", mw_walkers_bevy::door_openers::SCHEDULE_TUNABLES),
    ("ol_crime_bevy::host", ol_crime_bevy::HOST_TUNABLES),
    ("ol_crime_bevy::challenge", ol_crime_bevy::CHALLENGE_TUNABLES),
    ("ol_crime_bevy::reports", ol_crime_bevy::REPORT_TUNABLES),
    ("ol_crime_bevy::pursuit", ol_crime_bevy::PURSUIT_TUNABLES),
    ("ol_crime_bevy::walk_report", ol_crime_bevy::WALK_TUNABLES),
    ("ol_crime_bevy::concern", ol_crime_bevy::CONCERN_TUNABLES),
    ("ol_crime_bevy::arrest", ol_crime_bevy::ARREST_TUNABLES),
    ("ol_crime_bevy::jail", ol_crime_bevy::JAIL_TUNABLES),
    ("ol_interaction_bevy", ol_interaction_bevy::TUNABLES),
    ("mw_interaction", mw_interaction::TUNABLES),
    ("mw_walkers_bevy::follow_doors", mw_walkers_bevy::follow_doors::TUNABLES),
    ("mw_walkers_bevy::head_track", mw_walkers_bevy::head_track::TUNABLES),
    ("mw_walkers_bevy::labels", mw_walkers_bevy::labels::TUNABLES),
    ("ol_people_bevy::stand_in", ol_people_bevy::stand_in::TUNABLES),
    ("mw_walkers_bevy::lamp_round", mw_walkers_bevy::lamp_round::TUNABLES),
    ("mw_walkers_bevy::light_inputs", mw_walkers_bevy::light_inputs::TUNABLES),
    ("mw_walkers_bevy::mannerism", mw_walkers_bevy::mannerism::TUNABLES),
    ("ol_interaction_bevy::mannerism", ol_interaction_bevy::mannerism::MANNERISM_TUNABLES),
    ("mw_walkers_bevy::noise_emitters", mw_walkers_bevy::noise_emitters::TUNABLES),
    ("mw_walkers_bevy::reactions", mw_walkers_bevy::reactions::TUNABLES),
    ("mw_walkers_bevy::relations", mw_walkers_bevy::relations::TUNABLES),
    ("mw_walkers_bevy::walkers", mw_walkers_bevy::walkers::TUNABLES),
    ("ol_nav_bevy::residency", mw_walkers_bevy::nav::RING_TUNABLES),
    ("ol_nav_bevy::arrival", mw_walkers_bevy::nav::ARRIVAL_TUNABLES),
    ("ol_nav_bevy::rebuild", mw_walkers_bevy::nav::REBUILD_TUNABLES),
    ("ol_nav_bevy::queries", mw_walkers_bevy::nav::QUERY_TUNABLES),
    ("ol_nav_bevy::corridor", mw_walkers_bevy::nav::CORRIDOR_TUNABLES),
    ("ol_nav_bevy::link_view", mw_walkers_bevy::nav::LINK_VIEW_TUNABLES),
    ("ol_nav_bake::area", mw_walkers_bevy::nav::AREA_BAKE_TUNABLES),
    ("ol_nav_bevy::free_place", mw_walkers_bevy::nav::FREE_PLACE_TUNABLES),
    ("ol_nav_bake::links", mw_walkers_bevy::nav::LINK_BAKE_TUNABLES),
    ("mw_ai::nav", mw_walkers_bevy::nav::DOOR_APPROACH_TUNABLES),
    ("ol_nav_bake::routes", mw_walkers_bevy::nav::ROUTE_BAKE_TUNABLES),
    ("ol_texture::stream", ol_texture::stream::TUNABLES),
    ("ol_rpg", mw_rpg_bevy::dialogue::RPG_TUNABLES),
    ("ol_rpg_ui", mw_rpg_bevy::dialogue::RPG_UI_TUNABLES),
    ("mw_rpg_bevy::dialogue", mw_rpg_bevy::dialogue::TUNABLES),
    ("mw_script", mw_script::SCRIPT_TUNABLES),
    ("mw_rpg_bevy::dialogue::spellmaking", mw_rpg_bevy::dialogue::spellmaking::TUNABLES),
    ("ol_player_bevy::drop", mw_rpg_bevy::item_drop::TUNABLES),
    ("mw_rpg_bevy::alchemy", mw_rpg_bevy::alchemy::TUNABLES),
    ("mw_rpg_bevy::chargen_figure", mw_rpg_bevy::chargen_figure::TUNABLES),
    ("mw_rpg_bevy::chargen_shape", mw_rpg_bevy::chargen_shape::TUNABLES),
    ("mw_rpg_bevy::rest", mw_rpg_bevy::rest::TUNABLES),
    ("mw_rpg_bevy::visitors", mw_rpg_bevy::visitors::TUNABLES),
    ("mw_rpg_bevy::self_repair", mw_rpg_bevy::self_repair::TUNABLES),
    ("mw_rpg_bevy::cast", mw_rpg_bevy::cast::readied::TUNABLES),
    ("mw_rpg_bevy::cast::items", mw_rpg_bevy::cast::items::TUNABLES),
    ("mw_rpg_bevy::wear", mw_rpg_bevy::wear::TUNABLES),
    ("mw_rpg_bevy::cast::strikes", mw_rpg_bevy::cast::strikes::TUNABLES),
    ("mw_rpg_bevy::cast::souls", mw_rpg_bevy::cast::souls::TUNABLES),
    ("mw_rpg_bevy::worn", mw_rpg_bevy::worn::TUNABLES),
    ("mw_rpg_bevy::cast::bolts", mw_rpg_bevy::cast::bolts::TUNABLES),
    ("mw_rpg_bevy::cast::bolt_look", mw_rpg_bevy::cast::bolt_look::TUNABLES),
    ("ol_rpg::level_up", mw_rpg_bevy::level_up::TUNABLES),
    ("mw_player_bevy::dummy", mw_player_bevy::dummy::TUNABLES),
    ("ol_held_page_bevy", mw_player_bevy::held_page::TUNABLES),
    ("mw_player_bevy::sneak_use", mw_player_bevy::sneak_use::TUNABLES),
    ("mw_player_bevy::console_pick", mw_player_bevy::console_pick::TUNABLES),
    ("ol_ui::legend", mw_rpg_bevy::feel::LEGEND_TUNABLES),
    ("ol_ui::typing", mw_rpg_bevy::feel::TYPING_TUNABLES),
    ("mw_player_bevy::ladder_climb", mw_player_bevy::ladder_climb::TUNABLES),
    ("ol_ui::backdrop", mw_rpg_bevy::player_options::BACKDROP_TUNABLES),
    ("ol_ui::hud_layout", mw_player_bevy::hud::HUD_TUNABLES),
    ("ol_ui_screens::chargen_screen", mw_rpg_bevy::chargen_screen::CHARGEN_TUNABLES),
    ("ol_ui_screens::stealth_eye", mw_player_bevy::hud::STEALTH_EYE_TUNABLES),
    ("ol_ui::main_menu", mw_rpg_bevy::player_options::MAIN_MENU_TUNABLES),
    ("mw_boot_bevy::first_start", mw_rpg_bevy::player_options::SETUP_TUNABLES),
    ("ol_ui::progress", mw_rpg_bevy::player_options::PROGRESS_TUNABLES),
    ("ol_ui_screens::start_page", mw_rpg_bevy::player_options::START_TUNABLES),
    ("ol_ui::sizes", mw_rpg_bevy::player_options::SIZE_TUNABLES),
    ("ol_ui::theme", mw_rpg_bevy::player_options::THEME_TUNABLES),
    ("mw_player_bevy::use_gesture", mw_player_bevy::use_gesture::TUNABLES),
    ("ol_ui::motion", mw_rpg_bevy::feel::MOTION_TUNABLES),
    ("ol_ui::page", mw_rpg_bevy::feel::PAGE_TUNABLES),
    ("ol_ui::scroll", mw_rpg_bevy::feel::SCROLL_TUNABLES),
    ("ol_ui::turn", mw_rpg_bevy::feel::TURN_TUNABLES),
    ("ol_ui_inventory", mw_rpg_bevy::inventory_ui::INVENTORY_TUNABLES),
    ("ol_combat", ol_combat::ALL_TUNABLES),
    ("mw_combat", mw_combat::ALL_TUNABLES),
    ("ol_camera::aim", ol_camera_bevy::AIM_TUNABLES),
    ("ol_camera::player", ol_camera_bevy::PLAYER_VIEW_TUNABLES),
    ("ol_camera::talk", ol_camera_bevy::TALK_TUNABLES),
    ("ol_camera::eye", ol_camera_bevy::EYE_TUNABLES),
    ("ol_camera::feel", ol_camera_bevy::FEEL_TUNABLES),
    ("ol_camera::edges", ol_camera_bevy::EDGE_TUNABLES),
    ("ol_action::view", ol_action_bevy::VIEW_FACING_TUNABLES),
    ("ol_action::freerun", ol_action_bevy::FREERUN_TUNABLES),
    ("ol_action::input", ol_action_bevy::INPUT_TUNABLES),
    ("ol_travel", ol_travel::TUNABLES),
    ("ol_map", ol_map::TUNABLES),
    ("mw_rpg::travel", mw_rpg::travel::TUNABLES),
    ("mw_bake::nav::routes", mw_walkers_bevy::nav::ROUTE_JOIN_TUNABLES),
    ("ol_nav::world_graph", mw_walkers_bevy::nav::TRAVERSE_TUNABLES),
    ("ol_anim_graph::style", mw_walkers_bevy::walkers::STYLE_TUNABLES),
    ("ol_anim::distance", ol_anim::DISTANCE_TUNABLES),
    ("ol_anim::pelvis_fit", ol_anim::PELVIS_FIT_TUNABLES),
    ("ol_controller::mover", ol_controller::MOVER_TUNABLES),
    ("ol_sky::night", ol_sky_bevy::ol_sky::MOON_GLOW_TUNABLES),
    ("ol_map_bake", mw_rpg_bevy::map_ui::MAP_BAKE_TUNABLES),
];

/// Every tunable of this game: the [`CATALOG`] lists, then the live A/B switches' (`live_switches::LIVE`, built per
/// row, so not a `TUNABLES` list of their own).
pub fn catalog() -> Catalog {
    let live = crate::live_switches::LIVE.iter().map(|row| row.def as &'static dyn AnyDef);
    Catalog::new(CATALOG).with("mw_devtools_bevy::live_switches", live)
}

/// [`catalog`] and `more`, the lists of crates above this one.
pub fn catalog_with(more: &[TunableList]) -> Catalog {
    more.iter().fold(catalog(), |all, (krate, defs)| all.with(krate, defs.iter().copied()))
}

/// [`catalog`] in a fresh store (defaults only): the source of `scrib tunables --md` / `--json`.
pub fn catalog_store() -> Result<ol_tunables::Tunables, String> {
    catalog().store()
}

/// The index `scrib tunables --md` writes: a generated header, the catalog's dump table, then the graphics preset
/// levels (the builtin mod's `ol.tunable_preset` records, this build's capabilities).
pub fn index_markdown() -> Result<String, String> {
    let store = catalog_store()?;
    let crates: Vec<&str> = CATALOG.iter().map(|(k, _)| *k).collect();
    Ok(format!(
        "# Tunables index\n\n\
         Generated by `scrib tunables --md` (a local copy, not in git: do not edit; run it again for the current one). \
         Every tunable a crate declares in its `TUNABLES` list ({}), at its default: set one for a run with \
         `--set name=value` or a `--tunables <file.toml>`, live in the console (`<name> <value>`, `help <name>`, \
         `tunables diff`). Spec: `openlands/docs/specs/tunables.md`.\n\n{}\n{}",
        crates.join(", "),
        store.dump_markdown(),
        levels_markdown(&store)
    ))
}

/// The value each graphics preset level writes, per `sg.*` group (the `Preset` layer; switch with
/// `preset <level>`, `set sg.<group> <level>`, the options menu's Graphics page).
fn levels_markdown(store: &ol_tunables::Tunables) -> String {
    use ol_tunables::presets::{MergedPresets, PresetBook};
    let db = mw_environment_bevy::shadow_tunables::base_records();
    let records = ol_tunables_bevy::presets::preset_records(db);
    let merged = MergedPresets::merge(records.iter().map(|(r, m)| (r, m)), mw_environment_bevy::render::capabilities());
    let (book, _) = PresetBook::build(store, &merged);
    format!(
        "## Graphics preset levels\n\n\
         `ol.graphics_preset` sets every `sg.*` group to its level; each group writes these values at the `Preset` \
         layer (records: `scrib/base/records/graphics_presets.ron`; this build: {}).\n\n{}",
        if cfg!(feature = "dlss") { "with DLSS" } else { "without DLSS" },
        ol_tunables_bevy::presets::levels_markdown(&book)
    )
}

/// `scrib tunables --json`: the catalog's dump rows.
pub fn index_json() -> Result<String, String> {
    Ok(ol_tunables_bevy::brp::rows_json(&catalog_store()?))
}

static USER_FILE: OnceLock<PathBuf> = OnceLock::new();

/// Names the user dev file (`<user data>/tunables.toml`); the app calls it once, for interactive
/// commands only. Benchmark runs ignore it whatever is set ([`run_overrides`]).
pub fn set_user_file(path: PathBuf) {
    let _ = USER_FILE.set(path);
}

/// The user dev file named by [`set_user_file`], if any.
pub fn user_file() -> Option<&'static Path> {
    USER_FILE.get().map(PathBuf::as_path)
}

/// Checks a `--set` value before the perf harness starts any run ([`Catalog::check_set`]).
pub fn check_set(arg: &str) -> Result<(), String> {
    catalog().check_set(arg)
}

/// Refuses a value text that tunable `name` of the [`CATALOG`] does not take.
pub fn check_value(name: &str, value: &str) -> Result<(), String> {
    catalog().check_value(name, value)
}

/// The store of a command without a window (`scrib bake`): the [`CATALOG`] at its defaults, then `sets`.
pub fn store_with(sets: &[OverrideSet]) -> Result<ol_tunables::Tunables, String> {
    catalog().store_with(sets)
}

/// The run's overrides over this game's catalog and `more`, the lists of crates above this one ([`RunTunables`]).
pub(super) fn add(app: &mut App, sets: Vec<OverrideSet>, bench: bool, more: &[TunableList]) {
    // What the start before the game reads, in an app of its own: the player's file may name it, so every app that reads the file knows it.
    use mw_rpg_bevy::player_options::{PROGRESS_TUNABLES, SETUP_TUNABLES, START_TUNABLES};
    for known in [SETUP_TUNABLES, START_TUNABLES, PROGRESS_TUNABLES] {
        app.register_tunables(known);
    }
    app.add_plugins(RunTunables {
        sets,
        bench,
        catalog: catalog_with(more),
        listed_in: "mw_devtools_bevy::perf::tunables::CATALOG",
        names_from: "`scrib tunables --md`",
    });
}

#[cfg(test)]
mod tests {
    use ol_tunables_bevy::{CommandLineOverrides, OverrideRefusals, Tunables};

    use super::*;

    fn temp(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mw-tunables-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(USER_FILE_NAME);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn a_bench_run_ignores_the_user_dev_file() {
        let user = temp("bench", "shadow.lamp.count = 4\n");
        let interactive = run_overrides(&[], &[], false, Some(&user)).unwrap();
        assert_eq!(interactive.len(), 1);
        assert!(interactive[0].origin.starts_with("user file "));
        assert_eq!(interactive[0].overrides[0].name, "shadow.lamp.count");
        assert!(run_overrides(&[], &[], true, Some(&user)).unwrap().is_empty());
        // Passed explicitly, a bench run reads it.
        let explicit = run_overrides(&[], std::slice::from_ref(&user), true, Some(&user)).unwrap();
        assert_eq!(explicit.len(), 1);
        assert!(explicit[0].origin.starts_with("file "));
        // A missing user file is no error.
        assert!(run_overrides(&[], &[], false, Some(Path::new("no/such/tunables.toml"))).unwrap().is_empty());
    }

    #[test]
    fn sets_come_last_and_bad_ones_are_errors() {
        let file = temp("order", "[select]\ngate = true\n");
        let sets = run_overrides(&["select.gate=off".into()], std::slice::from_ref(&file), false, None).unwrap();
        assert_eq!(sets.iter().map(|s| s.origin.split(' ').next().unwrap()).collect::<Vec<_>>(), ["file", "--set"]);
        assert_eq!(sets[1].overrides[0].value, "off");
        assert!(run_overrides(&["select.gate".into()], &[], false, None).unwrap_err().contains("expected name=value"));
        let bad = temp("bad", "not toml = = 1\n");
        assert!(run_overrides(&[], &[bad], false, None).is_err());
    }

    /// `scrib bake --set bake.chains_at_once=1`: one chain after another.
    #[test]
    fn a_bake_takes_how_many_chains_run_at_once() {
        let store = |args: &[String]| store_with(&run_overrides(args, &[], true, None).unwrap());
        let at_once = |args: &[String]| store(args).map(|s| s.read(s.id_of(&ol_bake::CHAINS_AT_ONCE).unwrap()));
        assert_eq!(at_once(&[]), Ok(ol_bake::CHAINS_AT_ONCE.default_value()));
        assert_eq!(at_once(&["bake.chains_at_once=1".into()]), Ok(1));
    }

    /// `scrib bake --set` reaches the link bake, and a misspelt name stops it.
    #[test]
    fn a_bake_reads_its_sets_from_the_catalog() {
        let store = |arg: &str| store_with(&run_overrides(&[arg.into()], &[], true, None).unwrap());
        let on = store("ai.nav.link.enabled=true").unwrap();
        assert!(on.flag(on.id("ai.nav.link.enabled").unwrap()));
        assert!(!store_with(&[]).unwrap().flag(on.id("ai.nav.link.enabled").unwrap()));
        assert!(store("ai.nav.link.enable=true").unwrap_err().contains("no such tunable"));
        assert!(store("ai.nav.link.enabled=maybe").is_err());
    }

    #[test]
    fn the_catalog_registers_and_every_tunable_is_listed_once() {
        let store = catalog_store().unwrap();
        assert!(store.len() >= CATALOG.len());
        assert!(catalog().uncatalogued(&store).is_empty());
        assert_eq!(non_default_label(&store), "none");
        assert!(["map.hand.enabled", "journal.hand.enabled"].iter().all(|name| store.id(name).is_some()));
    }

    /// AI48: the AI perception, light and noise tunables the game registers are catalogued.
    #[test]
    fn the_catalog_lists_the_ai_perception_light_and_noise_tunables() {
        const PERCEPTION: &[&str] = &[
            "sight_range_m", "lose_sight_range_m", "near_m", "keep_m", "central_half_deg", "peripheral_half_deg",
            "peripheral_mul", "rate", "skip_gain", "sight_period_s", "tier1_period_s", "max_rays_per_tick",
            "sight_cache_s", "cache_move_m", "search_ttl_s", "search_error_m", "search_widen_mps",
            "search_ring_points", "search_look_half_deg", "search_uncertain_mul", "search_inner_frac",
            "closed_door_m", "light_search_m", "light_rays", "dark_threshold", "roof_sky_mul", "light_falloff_exp",
            "noise_max_hops",
        ];
        const AWARENESS: &[&str] = &[
            "curious", "suspicious", "searching", "band_hysteresis", "alert_hold_s", "decay_delay_s",
            "decay_curious", "decay_suspicious", "decay_searching", "noise_gain", "noise_cap", "noise_confidence",
            "asleep_wake_m", "groggy_s", "max_entries", "distraction_ttl_s", "alert_alertness", "groggy_alertness",
            "notify_speed_mps", "notify_react_s", "notify_confidence_mul", "notify_max_hops",
        ];
        const LIGHT: &[&str] = &[
            "sky_dark_lux", "sky_day_lux", "interior_ambient_ref", "source_lift_m", "lamp_intensity", "twilight_horizon_lux",
            "twilight_civil_lux",
        ];
        const NOISE: &[&str] = &[
            "sneak_step_m", "walk_step_m", "run_step_m", "sprint_step_m", "sneak_stride_m", "walk_stride_m",
            "run_stride_m", "sprint_stride_m", "land_min_drop_m", "land_base_m", "land_per_drop", "land_max_m",
        ];
        let store = catalog_store().unwrap();
        let groups = [("ai.perception.", PERCEPTION), ("ai.awareness.", AWARENESS), ("mw.ai.light.", LIGHT), ("mw.ai.noise.", NOISE)];
        for (prefix, keys) in groups {
            for key in keys {
                let name = format!("{prefix}{key}");
                assert!(store.id(&name).is_some(), "{name} is not in CATALOG");
            }
        }
        // One of each list a run of 2026-12-23 reported missing.
        for name in [
            "ai.exec.stuck_timeout_s", "mw.ai.wander.walk_slack_s", "ai.shelter.cover_rays", "ai.tier.promote_per_tick", "ai.view.max_m",
            "mw.nav.door_approach_m", "groundcover.statics.reach_m", "sky.lightning.flash_max", "sky.moon.sky_scatter",
        ] {
            assert!(store.id(name).is_some(), "{name} is not in CATALOG");
        }
    }

    /// TUN-W: every def of the water and swim lane's lists is catalogued (so `scrib tunables
    /// --md` and the console list it).
    #[test]
    fn the_catalog_lists_every_water_and_swim_tunable() {
        let store = catalog_store().unwrap();
        let missing: Vec<String> = mw_environment_bevy::water::LANE_TUNABLES
            .iter()
            .flat_map(|(list, defs)| defs.iter().map(move |d| (*list, d.name())))
            .filter(|(_, name)| store.id(name).is_none())
            .map(|(list, name)| format!("{list}: {name}"))
            .collect();
        assert!(missing.is_empty(), "not in CATALOG: {missing:?}");
    }

    /// IN-TUN (BG-135): every def of the interaction lists (`interact.*`, `mw.interact.*`,
    /// `mw.rules.interaction.*`) is catalogued.
    #[test]
    fn the_catalog_lists_every_interaction_tunable() {
        let store = catalog_store().unwrap();
        let missing: Vec<&str> = ol_interaction_bevy::TUNABLES
            .iter()
            .chain(mw_interaction::TUNABLES)
            .map(|d| d.name())
            .filter(|name| store.id(name).is_none())
            .collect();
        assert!(missing.is_empty(), "not in CATALOG: {missing:?}");
    }

    /// A refused value would end the run (here: the test program).
    #[test]
    fn a_players_own_value_for_the_start_page_does_not_end_the_game() {
        let user = temp("start", "ui.setup.start_page = true\nui.setup.mods_settle_s = 2.0\nui.setup.known_after_s = 9.0\n");
        let mut app = App::new();
        app.add_plugins(ol_tunables_bevy::TunablesPlugin);
        add(&mut app, run_overrides(&[], &[], false, Some(&user)).unwrap(), false, &[]);
        app.finish();
        assert!(app.world().resource::<OverrideRefusals>().0.is_empty());
        let tunables = app.world().resource::<Tunables>();
        assert!(tunables.flag(tunables.id("ui.setup.start_page").unwrap()));
        assert!(!catalog_store().unwrap().flag(catalog_store().unwrap().id("ui.setup.start_page").unwrap()), "off as shipped");
    }

    #[test]
    fn a_refused_set_is_collected_for_the_run_to_fail() {
        let mut app = App::new();
        app.add_plugins(CommandLineOverrides(run_overrides(&["select.gat=on".into(), "select.gate=maybe".into()], &[], true, None).unwrap()));
        app.world_mut().get_resource_or_init::<Tunables>().register_all(ol_world::TUNABLES).unwrap();
        app.finish();
        let refused = &app.world().resource::<OverrideRefusals>().0;
        assert_eq!(refused.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(), ["select.gat", "select.gate"]);
        let tunables = app.world().resource::<Tunables>();
        assert_eq!(non_default_label(tunables), "none");
    }
}
