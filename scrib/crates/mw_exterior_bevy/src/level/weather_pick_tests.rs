//! It rains in the fire level (scene `level-fire`), and the panel's switch reaches the effects around the eye: the shipped weathers, kit
//! and level, the game's own site and weather systems. No window, no renderer, no install.

use bevy::time::TimeUpdateStrategy;
use mw_game_core::exterior::ExteriorCamera;
use ol_precip_bevy::Precip;
use ol_scenekit_bevy::{ActiveKit, KitToast, press};
use ol_sky_bevy::ol_ids::GameInstant;
use ol_sky_bevy::{GameClock, SkyConfig};
use ol_tunables_bevy::{TunablesAppExt, TunablesPlugin};
use ol_weather_bevy::ol_precip_bevy;
use ol_weather_bevy::{CurrentWeather, WeatherPlugin, WeatherSite, WeatherSystems, WorldWeatherMap};
use ol_world_bevy::ActiveWorldspace;
use ol_fx_bevy::{FxRequest, PlayFx};

use super::*;

const LEVEL: &str = "fire-lab";

/// The level's eye in its rain.
fn stand() -> App {
    let db = crate::level::cloud_lab::tests::db_with(&mw_base::GAME.text(mw_weather::CLOUD_RECORDS));
    let setup = mw_environment_bevy::weather::WeatherSetup::build(&db, bevy::math::DVec3::ZERO, 19.0, None, 7);
    let map = WorldWeatherMap::new(setup.raster().expect("a climate raster"));
    let kit = crate::level::kit::find(LEVEL).expect("the kit parses").expect("the level has a kit");
    let ws = crate::level::worldspace(LEVEL);
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TunablesPlugin))
        .insert_resource(TimeUpdateStrategy::ManualDuration(std::time::Duration::from_millis(16)))
        .insert_resource(GameClock::default())
        .init_resource::<SkyConfig>()
        .init_resource::<ol_sky_bevy::WeatherState>()
        .init_resource::<Precip>()
        .init_resource::<ol_terrain_bevy::TerrainOrigin>()
        .init_resource::<KitToast>()
        .insert_resource(map)
        .insert_resource(ActiveWorldspace(Some(ws.clone())))
        .add_plugins(WeatherPlugin { book: setup.book.clone(), state: setup.state.clone() })
        .init_resource::<WeatherSite>()
        .add_systems(Update, crate::exterior::weather_site.before(WeatherSystems::Evaluate));
    app.add_tunable(&ol_fx_bevy::ol_fx::FX_ENABLED);
    add(&mut app, &ws, of_kit(&kit).expect("the panel has a weather row"));
    app.insert_resource(ActiveKit { scene: "level-fire".into(), kit });
    let world = app.world_mut().spawn(Transform::default()).id();
    app.world_mut().spawn((Camera3d::default(), ExteriorCamera, Transform::default(), ChildOf(world)));
    run(&mut app);
    app
}

fn run(app: &mut App) -> Vec<FxRequest> {
    let mut asked = Vec::new();
    for _ in 0..4 {
        app.update();
        asked.extend(app.world_mut().resource_mut::<Messages<FxRequest>>().drain());
    }
    asked
}

/// The panel's option by its label.
fn pick_weather(app: &mut App, label: &str) -> Vec<FxRequest> {
    let i = app.world().resource::<WeatherPick>().options.iter().position(|o| o.0 == label).expect(label);
    assert_eq!(press(app.world_mut(), "weather", Some(KitValue::Index(i))).map(|_| app.world().resource::<WeatherPick>().now), Ok(i), "{label}");
    run(app)
}

fn effects(asked: &[FxRequest]) -> Vec<&str> {
    asked.iter().filter_map(|r| if let FxRequest::Play(PlayFx { effect, .. }) = r { Some(effect.as_str()) } else { None }).collect()
}

/// FX-4 is reachable: its scene is this level, in rain, with what it asks about switched on; in the game it is off.
#[test]
fn the_rain_scene_switches_on_what_it_shows() {
    let scenes = mw_base::GAME.text("scenes.ron");
    let scene = &scenes[scenes.find("name: \"level-rain-lands\"").expect("the scene")..];
    let scene = &scene[..scene.find("),").expect("its end")];
    for said in ["level: \"fire-lab\"", "\"rain\"", "\"weather.precip.landing=true\"", "\"weather.precip.lamps=true\"", "\"FX-4\""] {
        assert!(scene.contains(said), "{said}");
    }
    assert!(!ol_precip_bevy::PRECIP_LAMPS.default_value() && !ol_weather_bevy::PRECIP_LANDING.default_value());
}

#[test]
fn it_rains_from_drizzle_to_storm_and_the_switch_reaches_the_effects() {
    let mut app = stand();
    let falls = |app: &App| {
        assert!(app.world().resource::<Precip>().enabled, "the level counts as outdoors");
        app.world().resource::<CurrentWeather>().frame.precip.iter().map(|p| p.intensity).sum::<f32>()
    };
    press(app.world_mut(), "effects", Some(KitValue::Bool(true))).unwrap();
    assert_eq!(pick_weather(&mut app, "Clear"), vec![]);
    assert!(falls(&app) <= 0.0);

    // It rains, nothing lands yet: the switch is off by itself.
    assert_eq!(pick_weather(&mut app, "Drizzle"), vec![]);
    let drizzle = falls(&app);
    assert!(drizzle > 0.0);
    press(app.world_mut(), "landing", Some(KitValue::Bool(true))).unwrap();
    assert_eq!(effects(&run(&mut app)), ["rain_splash", "rain_water", "rain_drip", "rain_drip_splash"]);

    // More of the same, and the mist with the storm alone.
    assert!(effects(&pick_weather(&mut app, "Rain")).is_empty());
    let rain = falls(&app);
    assert_eq!(effects(&pick_weather(&mut app, "Thunderstorm")), ["rain_mist"]);
    assert!(drizzle < rain && rain < falls(&app));

    press(app.world_mut(), "landing", Some(KitValue::Bool(false))).unwrap();
    assert_eq!(run(&mut app).iter().filter(|r| matches!(r, FxRequest::Stop(_))).count(), 5);
}

/// Rain picked in the evening still falls when the hour is set back to the day (owner 2026-12-28: "no rain at all").
#[test]
fn the_pick_stays_when_the_hour_goes_back() {
    let mut app = stand();
    let falls = |app: &App| app.world().resource::<CurrentWeather>().frame.precip.iter().any(|p| p.intensity > 0.0);
    let hour = |app: &mut App, back: f64| {
        let mut clock = app.world_mut().resource_mut::<GameClock>();
        clock.now = GameInstant(ol_sky_bevy::ol_ids::clock::hours_ms(clock.now.hours() + back));
        run(app);
    };
    // Nobody picked: the scene's own weather is left alone.
    hour(&mut app, 24.0);
    assert!(!app.world().resource::<WeatherPick>().picked);
    pick_weather(&mut app, "Rain");
    assert!(falls(&app));
    hour(&mut app, -8.0);
    assert!(falls(&app), "8 hours before the pick");
    // Another way to force a weather (the C key, the console) is not taken back.
    force_everywhere(app.world_mut(), &preset("clear"), Some(0.0)).unwrap();
    run(&mut app);
    assert!(!falls(&app), "forced past the panel");
    pick_weather(&mut app, "Clear");
    hour(&mut app, -8.0);
    assert!(!falls(&app), "the last pick holds, not the first");
}

/// CB-REACTS: what the panel lets fall is rain to what reacts, and stops with it.
#[test]
fn the_picked_rain_reaches_what_reacts() {
    let mut app = stand();
    crate::reacts::add(&mut app);
    let rain = |app: &App| app.world().resource::<ol_reactions_bevy::Rain>().0;
    pick_weather(&mut app, "Rain");
    assert!(rain(&app) > 0.0);
    pick_weather(&mut app, "Clear");
    assert!(rain(&app) <= 0.0);
}

/// The water shows in the pool and drowns nothing that burns; the roof stands over dry ground beside it.
#[test]
fn the_levels_water_stays_below_its_floor() {
    let (_, level) = crate::level::find(LEVEL).expect("the level loads");
    let water = level.water.expect("a pool").level;
    assert!(level.standing.iter().all(|s| s.at.y > water) && level.spawns.iter().all(|s| s.at.y > water));
    let named = |start: &str| level.objects.iter().filter(|o| o.name.as_ref().is_some_and(|n| n.starts_with(start))).map(|o| o.at.y).collect::<Vec<_>>();
    assert!(named("floor").len() == 4 && named("floor").iter().all(|y| *y > water));
    assert!(!named("pool").is_empty() && named("pool").iter().all(|y| *y < water) && !named("roof").is_empty());
}
