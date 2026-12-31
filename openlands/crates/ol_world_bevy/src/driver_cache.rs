//! Pipeline warm-up W5 (`docs/specs/pipeline-warmup.md` §5.7): our own file of the driver's compiled pipelines, so a
//! start does not depend on the driver's shared cache having room (NVIDIA's stops storing when it is full, BG-300).
//!
//! `stream.warmup.driver_cache` on: before the first frame the file ([`ol_world::driver_cache`]) is read and becomes the
//! device's cache (vendored `bevy_render`, `own, W5`), which every pipeline made through `RenderDevice` then uses. It is
//! written twice at most: when the first reveal is over and the catalog is through, on an IO thread, and at exit if more
//! was made since. Off (the default): no cache is opened and pipelines are made as before.

use std::path::PathBuf;
use std::time::Instant;

use bevy_app::{App, AppExit, Last, Plugin};
use bevy_ecs::prelude::*;
use bevy_render::renderer::{RenderAdapterInfo, RenderDevice, driver_cache_key};
use bevy_tasks::futures::check_ready;
use bevy_tasks::{IoTaskPool, Task, block_on};
use ol_tunables_bevy::{Tunables, TunablesAppExt};
use ol_world::driver_cache::{DriverCacheFile, Read, Written, digest};
use ol_world::warmup::{DRIVER_CACHE, DRIVER_CACHE_MAX_MIB};

use crate::{CatalogWarmup, Precache, RevealGate};

/// Keeps the driver's compiled pipelines in `folder` (one subfolder per graphics adapter). Without a renderer, or on a
/// backend without pipeline caches, it does nothing.
#[derive(Debug, Clone)]
pub struct DriverCachePlugin {
    pub folder: PathBuf,
}

/// The values of `stream.warmup.driver_cache*`.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
struct DriverCacheSettings {
    on: bool,
    max_mib: u32,
}

impl DriverCacheSettings {
    fn max_bytes(self) -> u64 {
        u64::from(self.max_mib) << 20
    }
}

/// The cache file and what is stored of it.
#[derive(Resource)]
struct DriverCache {
    file: DriverCacheFile,
    opened: bool,
    /// It cannot be opened on this device: not tried again.
    refused: bool,
    /// The hash of the contents on disk.
    on_disk: Option<[u8; 32]>,
    when: WhenToWrite,
    writing: Option<Task<Outcome>>,
}

/// When the file is due (see the module docs).
#[derive(Debug, Default)]
struct WhenToWrite {
    /// Pipelines made when it was last written.
    made: u64,
    held: bool,
    warmed_up: bool,
}

impl WhenToWrite {
    fn due(&mut self, holding: bool, catalog_pending: usize, made: u64, exiting: bool) -> Option<&'static str> {
        self.held |= holding;
        let why = if exiting {
            "at exit"
        } else if !self.warmed_up && self.held && !holding && catalog_pending == 0 {
            "after the warm-up"
        } else {
            return None;
        };
        self.warmed_up |= !exiting;
        (made > self.made).then(|| {
            self.made = made;
            why
        })
    }
}

/// What a write did: the line for the log, and the hash now on disk.
struct Outcome {
    line: Result<String, String>,
    on_disk: Option<[u8; 32]>,
}

#[allow(clippy::cast_precision_loss)] // a size for the log
fn mib(bytes: usize) -> f64 {
    bytes as f64 / f64::from(1u32 << 20)
}

impl Plugin for DriverCachePlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(DriverCacheSettings { on: DRIVER_CACHE.default_value(), max_mib: DRIVER_CACHE_MAX_MIB.default_value() });
        let _on = app.add_tunable(&DRIVER_CACHE).bind_resource(|s: &mut DriverCacheSettings, v| s.on = v);
        let _max = app.add_tunable(&DRIVER_CACHE_MAX_MIB).bind_resource(|s: &mut DriverCacheSettings, v| s.max_mib = v);
    }

    fn finish(&self, app: &mut App) {
        let on = app.add_tunable(&DRIVER_CACHE).id();
        let max = app.add_tunable(&DRIVER_CACHE_MAX_MIB).id();
        let world = app.world_mut();
        let (Some(device), Some(adapter)) = (world.get_resource::<RenderDevice>(), world.get_resource::<RenderAdapterInfo>()) else { return };
        let Some(key) = driver_cache_key(adapter) else { return };
        let driver = format!("{key} {} {}", adapter.driver, adapter.driver_info);
        let mut cache = DriverCache {
            file: DriverCacheFile::new(&self.folder, &key, &driver),
            opened: false,
            refused: false,
            on_disk: None,
            when: WhenToWrite::default(),
            writing: None,
        };
        // Bound values arrive with the first frame; the first pipelines may be made before it.
        let tunables = world.resource::<Tunables>();
        let settings = DriverCacheSettings { on: tunables.read(on), max_mib: tunables.read(max) };
        if settings.on {
            cache.open(device, settings);
        }
        world.insert_resource(settings);
        world.insert_resource(cache);
        app.add_systems(Last, keep_driver_cache);
    }
}

impl DriverCache {
    /// Reads the file and gives it to the device.
    fn open(&mut self, device: &RenderDevice, settings: DriverCacheSettings) {
        let started = Instant::now();
        let read = self.file.read(settings.max_bytes());
        let (stored, mut state) = match read {
            Read::Stored(stored) => (Some(stored), String::new()),
            Read::Missing => (None, "no file yet".into()),
            Read::Dropped(why) => (None, format!("file dropped ({why})")),
        };
        match device.open_driver_cache(stored.as_ref().map(ol_world::driver_cache::Stored::data)) {
            Ok(taken) => {
                self.opened = true;
                if let Some(stored) = stored {
                    let what = if taken { "file loaded" } else { "file dropped (refused by the driver)" };
                    state = format!("{what}, {:.1} MiB", mib(stored.data().len()));
                    self.on_disk = taken.then(|| stored.digest());
                }
                log::info!("pipelines: driver cache on, {state}, {} ms, {}", started.elapsed().as_millis(), self.file.path().display());
            }
            Err(why) => {
                self.refused = true;
                log::warn!("pipelines: driver cache off: {why}");
            }
        }
    }

    /// The work of one write, for another thread. Copying the cache out of the driver is part of it.
    fn write(&self, device: &RenderDevice, settings: DriverCacheSettings, why: &'static str) -> impl FnOnce() -> Outcome + Send + use<> {
        let (device, file, on_disk, made) = (device.clone(), self.file.clone(), self.on_disk, self.when.made);
        move || {
            let started = Instant::now();
            let Some(data) = device.driver_cache_data() else {
                return Outcome { line: Err("the driver gave nothing to write".into()), on_disk };
            };
            let hash = digest(&data);
            let size = mib(data.len());
            if on_disk == Some(hash) {
                return Outcome { line: Ok(format!("file unchanged {why}, {size:.1} MiB, {made} pipelines made")), on_disk };
            }
            match file.write(&data, &hash, settings.max_bytes()) {
                Ok(Written::Stored) => Outcome {
                    line: Ok(format!("file written {why}, {size:.1} MiB, {made} pipelines made, {} ms", started.elapsed().as_millis())),
                    on_disk: Some(hash),
                },
                Ok(Written::OverLimit) => Outcome {
                    line: Err(format!("file removed {why}: {size:.1} MiB is over {} (`{}`); the next start begins a new one", DRIVER_CACHE_MAX_MIB.name(), settings.max_mib)),
                    on_disk: None,
                },
                Err(e) => Outcome { line: Err(format!("file not written {why}: {e}")), on_disk },
            }
        }
    }

    fn done(&mut self, outcome: Outcome) {
        self.on_disk = outcome.on_disk;
        match outcome.line {
            Ok(line) => log::info!("pipelines: driver cache {line}"),
            Err(line) => log::warn!("pipelines: driver cache {line}"),
        }
    }
}

/// Follows the switch, and writes the file when it is due.
#[allow(clippy::needless_pass_by_value)] // system parameters
fn keep_driver_cache(
    mut cache: ResMut<DriverCache>,
    device: Res<RenderDevice>,
    settings: Res<DriverCacheSettings>,
    gate: Option<Res<RevealGate>>,
    (warmup, precache): (Option<Res<CatalogWarmup>>, Option<Res<Precache>>),
    mut exits: MessageReader<AppExit>,
) {
    if settings.is_changed() {
        if settings.on && !cache.opened && !cache.refused {
            cache.open(&device, *settings);
        }
        device.use_driver_cache(settings.on);
    }
    if let Some(outcome) = cache.writing.as_mut().and_then(check_ready) {
        cache.writing = None;
        cache.done(outcome);
    }
    // After an error (a lost device) the driver's data is not worth keeping.
    let exiting = exits.read().last().is_some_and(AppExit::is_success);
    if exiting && let Some(writing) = cache.writing.take() {
        let outcome = block_on(writing);
        cache.done(outcome);
    }
    if !(settings.on && cache.opened) || cache.writing.is_some() {
        return;
    }
    let holding = gate.is_some_and(|g| g.is_holding());
    let pending = warmup.map_or(0, |w| w.pending(precache.as_deref()));
    let Some(why) = cache.when.due(holding, pending, device.driver_cache_made(), exiting) else { return };
    let write = cache.write(&device, *settings, why);
    if exiting {
        let outcome = write();
        cache.done(outcome);
    } else {
        cache.writing = Some(IoTaskPool::get().spawn(async move { write() }));
    }
}

#[cfg(test)]
#[path = "driver_cache_tests.rs"]
mod tests;
