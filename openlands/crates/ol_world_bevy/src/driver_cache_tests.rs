//! Pipeline warm-up W5: when the driver cache file is written, and the switch on a real device (a software one will do).

use std::path::Path;

use bevy::prelude::*;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::render_resource::{PipelineCompilationOptions, RawComputePipelineDescriptor, ShaderModuleDescriptor, ShaderSource};
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice, driver_cache_key};
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;
use ol_tunables_bevy::Tunables;

use super::{DriverCache, DriverCachePlugin, WhenToWrite};

/// An app with the plugin as a game adds it, the switch set before it starts; `None`: no pipeline cache here (not Vulkan).
fn app(folder: &Path, on: bool) -> Option<App> {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins((ol_tunables_bevy::TunablesPlugin, DriverCachePlugin { folder: folder.into() }));
    set(&mut app, on);
    while app.plugins_state() == bevy::app::PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let world = app.world();
    let adapter = world.get_resource::<RenderAdapterInfo>()?;
    eprintln!("adapter: {} ({:?})", adapter.name, adapter.backend);
    driver_cache_key(adapter).is_some().then_some(app)
}

fn set(app: &mut App, on: bool) {
    let mut tunables = app.world_mut().resource_mut::<Tunables>();
    let id = tunables.id("stream.warmup.driver_cache").expect("the plugin registers it");
    tunables.set_text(id, if on { "true" } else { "false" }).expect("a bool");
}

fn device(app: &App) -> RenderDevice {
    app.world().resource::<RenderDevice>().clone()
}

/// Makes one compute pipeline the way Bevy's pipeline cache does.
fn make_a_pipeline(app: &App) {
    let device = device(app);
    let source = ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> x: array<u32>;\n@compute @workgroup_size(1) fn main() { x[0] = 7u; }".into());
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor { label: None, source });
    let _pipeline = device.create_compute_pipeline(&RawComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    });
}

fn leave(app: &mut App) {
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

fn on_disk(app: &App) -> Option<[u8; 32]> {
    app.world().resource::<DriverCache>().on_disk
}

/// Off (the default) is today: no cache is opened, none is given to a pipeline, nothing is written.
#[test]
fn driver_cache_off_means_none() {
    let folder = tempfile::tempdir().expect("a folder");
    let Some(mut app) = app(folder.path(), false) else { return };
    make_a_pipeline(&app);
    app.update();
    let device = device(&app);
    assert!(device.lend_driver_cache().is_none());
    assert_eq!(device.driver_cache_made(), 0);
    leave(&mut app);
    assert_eq!(std::fs::read_dir(folder.path()).expect("the folder").count(), 0);
    // The switch is live, both ways. Bevy's own pipelines are made meanwhile on other threads, so no exact count.
    set(&mut app, true);
    app.update();
    make_a_pipeline(&app);
    assert!(device.driver_cache_made() > 0);
    assert!(device.lend_driver_cache().is_some());
    set(&mut app, false);
    app.update();
    assert!(device.lend_driver_cache().is_none());
}

/// A second start takes the first one's file; a damaged one is dropped and replaced.
#[test]
fn driver_cache_file_serves_the_next_start() {
    let folder = tempfile::tempdir().expect("a folder");
    let Some(mut first) = app(folder.path(), true) else { return };
    make_a_pipeline(&first);
    leave(&mut first);
    let path = first.world().resource::<DriverCache>().file.path().to_owned();
    let written = on_disk(&first).expect("written at exit");
    drop(first);

    let second = app(folder.path(), true).expect("as the first");
    assert_eq!(on_disk(&second), Some(written), "the driver took it");
    drop(second);

    let mut bytes = std::fs::read(&path).expect("the file");
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&path, bytes).expect("writable");
    let mut third = app(folder.path(), true).expect("as the first");
    assert_eq!(on_disk(&third), None, "damaged: not given to the driver");
    make_a_pipeline(&third);
    leave(&mut third);
    assert!(on_disk(&third).is_some());
    drop(third);
    assert!(on_disk(&app(folder.path(), true).expect("as the first")).is_some(), "whole again");
}

#[test]
fn driver_cache_is_written_after_the_warm_up_and_at_exit() {
    let mut when = WhenToWrite::default();
    // A menu: nothing held yet, however much was made.
    assert_eq!(when.due(false, 0, 5, false), None);
    // The first load, then the rest of the catalog in the background.
    assert_eq!(when.due(true, 40, 20, false), None);
    assert_eq!(when.due(false, 12, 50, false), None);
    assert_eq!(when.due(false, 0, 62, false), Some("after the warm-up"));
    // Once: a door's few new pipelines wait for the exit.
    assert_eq!(when.due(true, 0, 62, false), None);
    assert_eq!(when.due(false, 0, 70, false), None);
    assert_eq!(when.due(false, 0, 70, true), Some("at exit"));
    assert_eq!(when.due(false, 0, 70, true), None, "nothing new");
}
