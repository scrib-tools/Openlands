//! The engine's developer tools in this game ([`DevTools`]): frame times (F3), feature switches with their cost (Ctrl+F3), the
//! console (backquote or F1) with `ab`, `sweep` and
//! the `level.` commands that change the level one stands in, and what the command line changes (`--set`, `--tunables`). While a benchmark
//! measures there are no panels and no console, and its report says which values were not the game's own; what it compares
//! (`--ab`) is changed here.

use std::path::PathBuf;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy_enhanced_input::prelude::EnhancedInputSystems;
use ol_camera_bevy::PlayerCamera;
use ol_console_bevy::overlay::{ConsoleInputSystems, ConsoleOverlayPlugin};
use ol_console_bevy::{ConsoleOpen, ConsolePlugin};
use ol_devpanel_bevy::console_ab::ConsoleAbPlugin;
use ol_devpanel_bevy::features_panel::FeaturesPanelPlugin;
use ol_devpanel_bevy::flip_ab::{self, FlipAbPlugin};
use ol_devpanel_bevy::keys::PanelKeysPlugin;
use ol_devpanel_bevy::perf_panel::PerfPanelPlugin;
use ol_devpanel_bevy::run_tunables::RunTunables;
use ol_devpanel_bevy::switch_probe::SwitchProbePlugin;
use ol_devpanel_bevy::{MeasuredCamera, RunPlace};
use ol_diag_bevy::{DiagScenario, DiagSettings};
use ol_level::Level;
use ol_level_edit_bevy::{LevelEditHost, LevelEditPlugin};
use ol_scenekit_bevy::ControlsPause;
use ol_tunables_bevy::catalog::{Catalog, TunableList, run_overrides};
use ol_tunables_bevy::overrides::OverrideSet;
use ol_world::WorldspaceId;
use ol_world_bevy::ActiveWorldspace;

use crate::ActiveLevel;

/// Every list of tunables a run of the sample registers; the sky's only with a window, where the start warns of a missing one.
const TUNABLES: &[TunableList] = &[
    ("ol_sample", crate::TUNABLES),
    ("ol_ai_bevy::perception", ol_ai_bevy::perception::PERCEPTION_TUNABLES),
    ("ol_ai_bevy::concerns", ol_ai_bevy::concerns::CONCERN_TUNABLES),
    ("ol_ai_bevy::combat", ol_ai_bevy::combat::COMBAT_TUNABLES),
    ("ol_ai_bevy::fighter", ol_ai_bevy::fighter::FIGHTER_TUNABLES),
    ("ol_ai_bevy::memory", ol_ai_bevy::memory::MEMORY_TUNABLES),
    ("ol_controller::balance", ol_controller::balance::TUNABLES),
    ("ol_ai_bevy::cover", ol_ai_bevy::cover::COVER_TUNABLES),
    ("ol_controller::brush", ol_controller::brush::TUNABLES),
    ("ol_ai_bevy::flight", ol_ai_bevy::flight::FLIGHT_TUNABLES),
    ("ol_ai_bevy::callouts", ol_ai_bevy::callouts::CALLOUT_TUNABLES),
    ("ol_ai_bevy::discovery", ol_ai_bevy::discovery::DISCOVER_TUNABLES),
    ("ol_combat", ol_combat::ALL_TUNABLES),
    ("ol_death_bevy", ol_death_bevy::TUNABLES),
    ("ol_devpanel_bevy::console_ab", ol_devpanel_bevy::console_ab::TUNABLES),
    ("ol_devpanel_bevy::flip_ab", flip_ab::TUNABLES),
    ("ol_devpanel_bevy::perf_panel", ol_devpanel_bevy::perf_panel::TUNABLES),
    ("ol_devpanel_bevy::switch_probe", ol_devpanel_bevy::switch_probe::TUNABLES),
    ("ol_fx", ol_fx_bevy::ol_fx::TUNABLES),
    ("ol_interaction_bevy", ol_interaction_bevy::TUNABLES),
    #[cfg(feature = "net")]
    ("ol_net", ol_net::TUNABLES),
    #[cfg(feature = "net")]
    ("ol_ui_screens::name_tags", ol_ui_screens::name_tags::TUNABLES),
    ("ol_physics_bevy::body_block", ol_physics_bevy::body_block::TUNABLES),
    ("ol_physics_bevy::knockdown", ol_physics_bevy::KNOCKDOWN_TUNABLES),
    ("ol_physics_bevy::stream", ol_physics_bevy::stream::TUNABLES),
    ("ol_rpg", ol_rpg::TUNABLES),
    ("ol_rpg_ui", ol_rpg_ui::TUNABLES),
    ("ol_save_bevy", ol_save_bevy::TUNABLES),
    ("ol_sky::cascade_hold", ol_sky_bevy::ol_sky::cascade_hold::TUNABLES),
    ("ol_sky::exposure", ol_sky_bevy::ol_sky::exposure::TUNABLES),
    ("ol_sky::fill", ol_sky_bevy::ol_sky::fill::TUNABLES),
    ("ol_sky::lamp_cache", ol_sky_bevy::ol_sky::lamp_cache::TUNABLES),
    ("ol_sky::local_shadows", ol_sky_bevy::ol_sky::local_shadows::TUNABLES),
    ("ol_sky::shadow_atlas", ol_sky_bevy::ol_sky::shadow_atlas::TUNABLES),
    ("ol_sky::sun_gate", ol_sky_bevy::ol_sky::sun_gate::TUNABLES),
    ("ol_sky::sun_step", ol_sky_bevy::ol_sky::sun_step::TUNABLES),
    ("ol_sky_bevy::moon", ol_sky_bevy::MOON_TUNABLES),
    ("ol_sky_bevy::quality", ol_sky_bevy::quality::TUNABLES),
    ("ol_sky_bevy::shadow_budget", ol_sky_bevy::SHADOW_BUDGET_TUNABLES),
    ("ol_shore", ol_shore::TUNABLES),
    ("ol_ship_bevy", ol_ship_bevy::TUNABLES),
    ("ol_swim_bevy::speed", ol_swim_bevy::swim::SPEED_TUNABLES),
    ("ol_swim_bevy::stroke", ol_swim_bevy::swim::STROKE_TUNABLES),
    ("ol_ui::hud_layout", ol_ui::HUD_TUNABLES),
    ("ol_ui::page", ol_ui::page::PAGE_TUNABLES),
    ("ol_ui::sizes", ol_ui::SIZE_TUNABLES),
    ("ol_ui::typing", ol_ui::typing::TYPING_TUNABLES),
    ("ol_water", ol_water::TUNABLES),
    ("ol_water::breath", ol_water::breath::TUNABLES),
    ("ol_water::buoyancy", ol_water::buoyancy::TUNABLES),
    ("ol_water::caustics", ol_water::caustics::TUNABLES),
    ("ol_water::joins", ol_water::joins::TUNABLES),
    ("ol_water::lens", ol_water::lens::TUNABLES),
    ("ol_water::level_map", ol_water::level_map::TUNABLES),
    ("ol_water::shafts", ol_water::shafts::TUNABLES),
    ("ol_water::swim", ol_water::swim::TUNABLES),
    ("ol_water::waterline", ol_water::waterline::TUNABLES),
    ("ol_water_bevy", ol_water_bevy::TUNABLES),
    ("ol_water_bevy::caustics", ol_water_bevy::CAUSTICS_TUNABLES),
    ("ol_water_bevy::shafts", ol_water_bevy::SHAFTS_TUNABLES),
];

/// Adds the tools. After [`crate::SamplePlugin`]; a game that ships without them leaves this out.
pub struct DevTools {
    sets: Vec<OverrideSet>,
    levels: Option<PathBuf>,
}

impl DevTools {
    /// `set`: `name=value` each; `files`: TOML files of the same. A later one wins, `set` over the files.
    ///
    /// # Errors
    /// A file that cannot be read, or something that is no `name=value`. A name or value the game refuses ends its start.
    pub fn new(set: &[String], files: &[PathBuf]) -> Result<Self, String> {
        Ok(Self { sets: run_overrides(set, files, false, None)?, levels: None })
    }

    /// The console's `level.save` writes into `folder`; without one it saves nothing.
    #[must_use]
    pub fn saving_levels_in(self, folder: impl Into<PathBuf>) -> Self {
        Self { levels: Some(folder.into()), ..self }
    }

    /// Every tunable a run of the sample has, without starting one.
    #[must_use]
    pub fn catalog() -> Catalog {
        Catalog::new(TUNABLES)
    }
}

impl Plugin for DevTools {
    fn build(&self, app: &mut App) {
        let measured = app.world().contains_resource::<DiagScenario>();
        app.add_plugins(RunTunables {
            sets: self.sets.clone(),
            bench: measured,
            catalog: Self::catalog(),
            listed_in: "ol_sample/src/dev.rs `TUNABLES`",
            names_from: "`tunables` in the console",
        });
        if measured {
            // After the values of the command line: it checks the number against what they left.
            let ab = app.world().resource::<DiagSettings>().ab.clone();
            if !ab.is_empty() {
                app.add_plugins(FlipAbPlugin(ab));
            }
            return;
        }
        app.init_resource::<PanelHolds>()
            .insert_resource(ControlsPause {
                get: |w| w.get_resource::<PanelHolds>().map(|p| p.0),
                set: |w, on| w.insert_resource(PanelHolds(on)),
                // The menus hold the player on their own (`pause::wait`), so none is ever left over here.
                menu: |_| false,
            })
            .insert_resource(RunPlace { scene: |w| Some(format!("sample {}", w.get_resource::<ActiveLevel>()?.0.name)), upscaler: |_| None })
            .register_required_components::<PlayerCamera, MeasuredCamera>();
        // The open console takes the keys before the game's actions read them.
        app.configure_sets(PreUpdate, ConsoleInputSystems.before(EnhancedInputSystems::Prepare).before(EnhancedInputSystems::Update))
            .add_plugins((ConsolePlugin, ConsoleOverlayPlugin, PerfPanelPlugin, FeaturesPanelPlugin, SwitchProbePlugin, ConsoleAbPlugin, PanelKeysPlugin))
            .insert_resource(LevelEditHost { level: standing, folder: self.levels.clone(), built: |_, _, _| {} })
            .add_plugins(LevelEditPlugin);
    }
}

/// The level one plays, for the console's `level.` commands.
fn standing(world: &World) -> Option<(Level, WorldspaceId)> {
    let ws = world.get_resource::<ActiveWorldspace>()?.0.clone()?;
    Some((world.get_resource::<ActiveLevel>()?.0.clone(), ws))
}

/// An open panel has the mouse and the keys; the game goes on, so that what it shows is the game's.
#[derive(Resource, Default)]
pub(crate) struct PanelHolds(bool);

/// What of the tools is open; without [`DevTools`], nothing.
#[derive(SystemParam)]
pub(crate) struct OpenTools<'w> {
    panel: Option<Res<'w, PanelHolds>>,
    console: Option<Res<'w, ConsoleOpen>>,
}

impl OpenTools<'_> {
    /// The player's keys rest.
    pub(crate) fn hold_keys(&self) -> bool {
        self.panel.as_ref().is_some_and(|p| p.0)
    }

    /// The mouse is free to click.
    pub(crate) fn free_cursor(&self) -> bool {
        self.hold_keys() || self.console.as_ref().is_some_and(|c| c.0)
    }
}
