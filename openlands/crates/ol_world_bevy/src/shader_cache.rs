//! Pipeline warm-up W8 (`openlands/docs/specs/pipeline-warmup.md` §5.7): disk cache of composed
//! WESL shaders (`<folder>/composed-shaders.bin`), bridging [`ol_world::shader_cache`] into
//! vendored `bevy_shader::ComposedShaders` via `PipelineCache::keep_composed_shaders_in`.
//!
//! Ported from Oxide's composed-shader cache design (`commit 0f3f098`, MIT OR Apache-2.0), wired
//! alongside [`crate::DriverCachePlugin`]: loaded before the first frame in `Plugin::finish` when
//! `stream.warmup.shader_cache` is on (default), written asynchronously on an IO thread once the
//! first reveal and catalog warm-up finish, and flushed synchronously on clean exit if new shaders
//! were composed or stale entries aged.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use bevy_app::{App, AppExit, Last, Plugin};
use bevy_ecs::prelude::*;
use bevy_render::render_resource::PipelineCache;
use bevy_render::{RenderApp, RenderStartup};
use bevy_shader::{Composed, ComposedShaders};
use bevy_tasks::futures::check_ready;
use bevy_tasks::{IoTaskPool, Task, block_on};
use ol_tunables_bevy::{Tunables, TunablesAppExt};
use ol_world::shader_cache::{Read, ShaderCacheBook, ShaderCacheFile, Written};
use ol_world::warmup::{SHADER_CACHE, SHADER_CACHE_MAX_MIB};

use crate::{CatalogWarmup, Precache, RevealGate};

/// Persists composed WESL shaders in `<folder>/composed-shaders.bin`. Without a renderer
/// (`RenderApp`), it registers its tunables and does nothing.
#[derive(Debug, Clone)]
pub struct ComposedShaderCachePlugin {
    pub folder: PathBuf,
}

/// Live values of `stream.warmup.shader_cache*`.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
struct ShaderCacheSettings {
    on: bool,
    max_mib: u32,
}

impl ShaderCacheSettings {
    fn max_bytes(self) -> u64 {
        u64::from(self.max_mib) << 20
    }
}

/// Shared store handed to `PipelineCache::keep_composed_shaders_in`.
pub(crate) struct ComposedShaderStore {
    enabled: AtomicBool,
    book: Mutex<ShaderCacheBook>,
}

impl ComposedShaderStore {
    pub(crate) fn new(book: ShaderCacheBook) -> Self {
        Self {
            enabled: AtomicBool::new(true),
            book: Mutex::new(book),
        }
    }

    fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn puts(&self) -> u64 {
        self.book.lock().unwrap_or_else(PoisonError::into_inner).puts()
    }

    fn stats(&self) -> (u64, u64, u64, bool) {
        let book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        (book.hits(), book.misses(), book.puts(), book.has_aging_changes())
    }

    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.book.lock().unwrap_or_else(PoisonError::into_inner).hits()
    }

    #[cfg(test)]
    pub(crate) fn misses(&self) -> u64 {
        self.book.lock().unwrap_or_else(PoisonError::into_inner).misses()
    }

    fn prepare_save(&self) -> (Vec<(u128, ol_world::shader_cache::ComposedEntry)>, usize) {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .prepare_save()
    }
}

impl ComposedShaders for ComposedShaderStore {
    fn get(&self, key: u128) -> Option<Composed> {
        if !self.enabled.load(Ordering::Relaxed) {
            return None;
        }
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        book.get(key).map(|(wgsl, modules)| Composed {
            wgsl: wgsl.to_owned(),
            modules: modules.to_vec(),
        })
    }

    fn put(&self, key: u128, composed: &Composed) {
        if !self.enabled.load(Ordering::Relaxed) {
            return;
        }
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        book.put(key, composed.wgsl.clone(), composed.modules.clone());
    }
}

/// Render-world holder so a recreated `PipelineCache` on `RenderStartup` keeps the same store.
#[derive(Resource, Clone)]
struct RenderComposedStore(Arc<ComposedShaderStore>);

/// Main-world state driving disk reads and writes.
#[derive(Resource)]
struct ComposedShaderCache {
    file: ShaderCacheFile,
    store: Option<Arc<ComposedShaderStore>>,
    when: WhenToWrite,
    writing: Option<Task<Result<String, String>>>,
}

/// When the composed-shader file is due (mirrors `DriverCache`'s `WhenToWrite`).
#[derive(Debug, Default)]
struct WhenToWrite {
    puts: u64,
    held: bool,
    warmed_up: bool,
    written_once: bool,
}

impl WhenToWrite {
    fn due(
        &mut self,
        holding: bool,
        catalog_pending: usize,
        puts: u64,
        has_aging_changes: bool,
        exiting: bool,
    ) -> Option<&'static str> {
        self.held |= holding;
        let why = if exiting {
            "at exit"
        } else if !self.warmed_up && self.held && !holding && catalog_pending == 0 {
            "after the warm-up"
        } else {
            return None;
        };
        self.warmed_up |= !exiting;
        let should_write = puts > self.puts || (exiting && !self.written_once && has_aging_changes);
        should_write.then(|| {
            self.puts = puts;
            self.written_once = true;
            why
        })
    }
}

#[allow(clippy::cast_precision_loss, reason = "byte size for human log line")]
fn mib(bytes: usize) -> f64 {
    bytes as f64 / f64::from(1u32 << 20)
}

impl Plugin for ComposedShaderCachePlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ShaderCacheSettings {
            on: SHADER_CACHE.default_value(),
            max_mib: SHADER_CACHE_MAX_MIB.default_value(),
        });
        let _on = app
            .add_tunable(&SHADER_CACHE)
            .bind_resource(|s: &mut ShaderCacheSettings, v| s.on = v);
        let _max = app
            .add_tunable(&SHADER_CACHE_MAX_MIB)
            .bind_resource(|s: &mut ShaderCacheSettings, v| s.max_mib = v);
    }

    fn finish(&self, app: &mut App) {
        let on = app.add_tunable(&SHADER_CACHE).id();
        let max = app.add_tunable(&SHADER_CACHE_MAX_MIB).id();
        let settings = {
            let tunables = app.world().resource::<Tunables>();
            ShaderCacheSettings {
                on: tunables.read(on),
                max_mib: tunables.read(max),
            }
        };
        app.insert_resource(settings);
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        let file = ShaderCacheFile::new(&self.folder);
        let store = settings.on.then(|| {
            let store = Arc::new(open_store(&file, settings));
            if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
                if let Some(pipeline_cache) = render_app.world().get_resource::<PipelineCache>() {
                    pipeline_cache.keep_composed_shaders_in(Some(store.clone()));
                }
                render_app
                    .insert_resource(RenderComposedStore(store.clone()))
                    .add_systems(RenderStartup, attach_store_on_startup);
            }
            store
        });
        app.insert_resource(ComposedShaderCache {
            file,
            store,
            when: WhenToWrite::default(),
            writing: None,
        });
        app.add_systems(Last, keep_shader_cache);
    }
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn attach_store_on_startup(
    store: Res<RenderComposedStore>,
    pipeline_cache: Option<Res<PipelineCache>>,
) {
    if let Some(pipeline_cache) = pipeline_cache {
        pipeline_cache.keep_composed_shaders_in(Some(store.0.clone()));
    }
}

fn open_store(file: &ShaderCacheFile, settings: ShaderCacheSettings) -> ComposedShaderStore {
    let started = Instant::now();
    let (book, state) = match file.read(settings.max_bytes()) {
        Read::Stored(entries) => {
            let count = entries.len();
            (
                ShaderCacheBook::from_entries(entries),
                format!("file loaded ({count} shaders)"),
            )
        }
        Read::Missing => (ShaderCacheBook::default(), "no file yet".into()),
        Read::Dropped(why) => (ShaderCacheBook::default(), format!("file dropped ({why})")),
    };
    log::info!(
        "pipelines: shader cache on, {state}, {} ms, {}",
        started.elapsed().as_millis(),
        file.path().display()
    );
    ComposedShaderStore::new(book)
}

fn write_task(
    file: ShaderCacheFile,
    store: Arc<ComposedShaderStore>,
    settings: ShaderCacheSettings,
    why: &'static str,
) -> impl FnOnce() -> Result<String, String> + Send + use<> {
    move || {
        let started = Instant::now();
        let (hits, misses, puts, _) = store.stats();
        let (entries, evicted) = store.prepare_save();
        match file.write(&entries, settings.max_bytes()) {
            Ok(Written::Stored { bytes, entries }) => Ok(format!(
                "file written {why}, {:.1} MiB, {entries} shaders ({hits} hits, {misses} misses, {puts} added, {evicted} evicted), {} ms",
                mib(bytes),
                started.elapsed().as_millis()
            )),
            Ok(Written::OverLimit) => Err(format!(
                "file removed {why}: over {} (`{}`); the next start begins a new one",
                SHADER_CACHE_MAX_MIB.name(),
                settings.max_mib
            )),
            Err(e) => Err(format!("file not written {why}: {e}")),
        }
    }
}

fn log_outcome(outcome: Result<String, String>) {
    match outcome {
        Ok(line) => log::info!("pipelines: shader cache {line}"),
        Err(line) => log::warn!("pipelines: shader cache {line}"),
    }
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn keep_shader_cache(
    mut cache: ResMut<ComposedShaderCache>,
    settings: Res<ShaderCacheSettings>,
    gate: Option<Res<RevealGate>>,
    (warmup, precache): (Option<Res<CatalogWarmup>>, Option<Res<Precache>>),
    mut exits: MessageReader<AppExit>,
) {
    if settings.is_changed()
        && let Some(store) = &cache.store
    {
        store.set_enabled(settings.on);
    }
    if let Some(outcome) = cache.writing.as_mut().and_then(check_ready) {
        cache.writing = None;
        log_outcome(outcome);
    }
    let exiting = exits.read().last().is_some_and(AppExit::is_success);
    if exiting && let Some(writing) = cache.writing.take() {
        log_outcome(block_on(writing));
    }
    if !settings.on || cache.writing.is_some() {
        return;
    }
    let Some(store) = cache.store.clone() else {
        return;
    };
    let (_, _, puts, aging) = store.stats();
    let holding = gate.is_some_and(|g| g.is_holding());
    let pending = warmup.map_or(0, |w| w.pending(precache.as_deref()));
    let Some(why) = cache.when.due(holding, pending, puts, aging, exiting) else {
        return;
    };
    let write = write_task(cache.file.clone(), store, *settings, why);
    if exiting {
        log_outcome(write());
    } else {
        cache.writing = Some(IoTaskPool::get().spawn(async move { write() }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::AssetId;
    use bevy_shader::{Shader, ShaderCache, ShaderCacheError, ShaderCacheSource, ShaderDefVal};

    type TestCache = ShaderCache<String, ()>;

    const MATHS: AssetId<Shader> = AssetId::Uuid {
        uuid: bevy_asset::uuid::Uuid::from_u128(11),
    };
    const LIGHTING: AssetId<Shader> = AssetId::Uuid {
        uuid: bevy_asset::uuid::Uuid::from_u128(12),
    };
    const ROOT: AssetId<Shader> = AssetId::Uuid {
        uuid: bevy_asset::uuid::Uuid::from_u128(13),
    };

    const LIGHTING_V1: &str = "fn brighten(x: f32) -> f32 { return x + 0.1; }";
    const LIGHTING_V2: &str = "fn brighten(x: f32) -> f32 { return x + 0.9; }";
    const MATHS_V1: &str = "fn double(x: f32) -> f32 { return x * 2.0; }";
    const MATHS_V2: &str = "fn double(x: f32) -> f32 { return x * 3.0; }";
    const ROOT_SRC: &str = "
        import bevy_pbr::render::lighting::brighten;
        @fragment fn fragment() -> @location(0) vec4<f32> {
            var value = bevy_render::maths::double(1.0);
            @if(BRIGHT) { value = brighten(value); }
            return vec4<f32>(value);
        }";

    fn make_cache(store: Arc<ComposedShaderStore>, maths: &str, lighting: &str) -> TestCache {
        let mut cache = ShaderCache::new((), |(), source, _| match source {
            ShaderCacheSource::Wgsl(wgsl) => Ok(wgsl),
            ShaderCacheSource::SpirV(_) => {
                Err(ShaderCacheError::CreateShaderModule("spir-v".into()))
            }
        });
        cache.keep_composed_shaders_in(Some(store));
        cache.set_shader(
            MATHS,
            Shader::from_wesl(maths.to_owned(), "embedded://bevy_render/maths.wesl"),
        );
        cache.set_shader(
            LIGHTING,
            Shader::from_wesl(lighting.to_owned(), "embedded://bevy_pbr/render/lighting.wesl"),
        );
        cache.set_shader(ROOT, Shader::from_wesl(ROOT_SRC, "shaders/root.wesl"));
        cache
    }

    #[test]
    fn shader_cache_second_compile_hits_disk_and_skips_wesl_composition() {
        let folder = tempfile::tempdir().expect("temp folder");
        let file = ShaderCacheFile::new(folder.path());
        let defs = [ShaderDefVal::Bool("BRIGHT".into(), true)];

        // Run 1: cold miss composes via WESL and saves to disk.
        let store1 = Arc::new(ComposedShaderStore::new(ShaderCacheBook::default()));
        let mut cache1 = make_cache(store1.clone(), MATHS_V1, LIGHTING_V1);
        let first = cache1.get(0, ROOT, &defs).expect("cold compile");
        assert!(first.contains("* 2.0") && first.contains("+ 0.1"), "{first}");
        assert_eq!((store1.hits(), store1.misses(), store1.puts()), (0, 1, 1));

        let (mut to_save, evicted) = store1.prepare_save();
        assert_eq!((to_save.len(), evicted), (1, 0));
        // Stamp a sentinel comment into the persisted WGSL to prove Run 2 bypasses wesl::compile.
        to_save[0].1.wgsl.push_str("\n// disk-cache-sentinel\n");
        file.write(&to_save, 16 << 20).expect("save");

        // Run 2: warm hit loads from disk, returns sentinel WGSL without running WESL, and keeps
        // dependency tracking intact for both imported and package-qualified modules.
        let Read::Stored(loaded) = file.read(16 << 20) else {
            panic!("expected stored file");
        };
        let store2 = Arc::new(ComposedShaderStore::new(ShaderCacheBook::from_entries(loaded)));
        let mut cache2 = make_cache(store2.clone(), MATHS_V1, LIGHTING_V1);
        let second = cache2.get(0, ROOT, &defs).expect("warm compile");
        assert!(
            second.contains("// disk-cache-sentinel"),
            "expected disk-cached WGSL bypassing WESL, got: {second}"
        );
        assert_eq!((store2.hits(), store2.misses(), store2.puts()), (1, 0, 0));

        // Dependency links were populated from Composed::modules on hit: replacing either module
        // marks pipeline 0 dirty.
        assert!(cache2
            .set_shader(
                LIGHTING,
                Shader::from_wesl(LIGHTING_V1, "embedded://bevy_pbr/render/lighting.wesl"),
            )
            .contains(&0));
        let _ = cache2.get(0, ROOT, &defs).expect("re-hit");
        assert!(cache2
            .set_shader(
                MATHS,
                Shader::from_wesl(MATHS_V1, "embedded://bevy_render/maths.wesl"),
            )
            .contains(&0));
    }

    #[test]
    fn shader_cache_invalidates_when_imported_or_qualified_shader_changes() {
        let defs = [ShaderDefVal::Bool("BRIGHT".into(), true)];
        let store = Arc::new(ComposedShaderStore::new(ShaderCacheBook::default()));

        // Populate cache with V1 of both modules.
        let mut cache1 = make_cache(store.clone(), MATHS_V1, LIGHTING_V1);
        let v1 = cache1.get(0, ROOT, &defs).expect("v1 compile");
        assert!(v1.contains("* 2.0") && v1.contains("+ 0.1"));
        assert_eq!(store.puts(), 1);

        // Hot-reload / next run with changed explicit import (`lighting.wesl`): key changes -> miss.
        let mut cache2 = make_cache(store.clone(), MATHS_V1, LIGHTING_V2);
        let v2 = cache2.get(0, ROOT, &defs).expect("v2 compile");
        assert!(v2.contains("+ 0.9") && !v2.contains("+ 0.1"), "{v2}");
        assert_eq!(store.puts(), 2);

        // Next run with changed package-qualified module (`maths.wesl`, NOT in `imports`): key
        // matches V1, so module-hash verification MUST reject the stale hit and recompose.
        let mut cache3 = make_cache(store.clone(), MATHS_V2, LIGHTING_V1);
        let v3 = cache3.get(0, ROOT, &defs).expect("v3 compile");
        assert!(v3.contains("* 3.0") && !v3.contains("* 2.0"), "{v3}");
        assert_eq!(store.puts(), 3);
    }

    #[test]
    fn shader_cache_tunables_override_settings() {
        let folder = tempfile::tempdir().expect("temp folder");
        let mut app = App::new();
        app.add_plugins((
            ol_tunables_bevy::TunablesPlugin,
            ComposedShaderCachePlugin {
                folder: folder.path().to_path_buf(),
            },
        ));
        {
            let mut tunables = app.world_mut().resource_mut::<Tunables>();
            let on = tunables.id("stream.warmup.shader_cache").expect("registered");
            let max = tunables
                .id("stream.warmup.shader_cache_max_mib")
                .expect("registered");
            tunables.set_text(on, "false").expect("bool");
            tunables.set_text(max, "64").expect("u32");
        }
        app.finish();
        app.cleanup();
        let settings = *app.world().resource::<ShaderCacheSettings>();
        assert_eq!(settings, ShaderCacheSettings { on: false, max_mib: 64 });
    }

    #[test]
    fn shader_cache_when_to_write_covers_warmup_exit_and_aging() {
        let mut when = WhenToWrite::default();
        assert_eq!(when.due(false, 0, 5, false, false), None);
        assert_eq!(when.due(true, 10, 5, false, false), None);
        assert_eq!(when.due(false, 0, 12, false, false), Some("after the warm-up"));
        assert_eq!(when.due(false, 0, 12, true, true), None, "already saved once and no new puts");
        assert_eq!(when.due(false, 0, 15, false, true), Some("at exit"));

        // A 100%-hit warm run with untouched stale entries writes once at exit to age them.
        let mut aging_only = WhenToWrite::default();
        assert_eq!(aging_only.due(false, 0, 0, false, true), None);
        assert_eq!(aging_only.due(false, 0, 0, true, true), Some("at exit"));
        assert_eq!(aging_only.due(false, 0, 0, true, true), None);
    }
}
