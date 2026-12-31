//! openlands patch (own, W5: driver cache), pipeline-warmup.md section 5.7: one `wgpu::PipelineCache` per device, given
//! to every pipeline made through [`RenderDevice`] whose descriptor names none. Not opened, or switched off = stock
//! (`cache: None`). It is shared by every clone of the device, so the render world, the compile tasks and the main world
//! see the same one. wgpu passes it to Vulkan as an internally synchronised cache, so tasks may use it at once.

use std::sync::{Arc, PoisonError, RwLock};

use bevy_platform::sync::atomic::{AtomicU64, Ordering};

use super::{wgpu_wrapper, RenderAdapterInfo, RenderDevice};

wgpu_wrapper! {
    #[derive(Clone)]
    struct WgpuPipelineCache(wgpu::PipelineCache);
}

/// The cache of one device (see the module docs).
#[derive(Clone, Default)]
pub(super) struct DriverCache(Arc<Shared>);

#[derive(Default)]
struct Shared {
    slot: RwLock<Slot>,
    made: AtomicU64,
}

#[derive(Default)]
struct Slot {
    cache: Option<WgpuPipelineCache>,
    on: bool,
}

impl DriverCache {
    /// The cache a new pipeline gets now.
    fn current(&self) -> Option<wgpu::PipelineCache> {
        let slot = self.0.slot.read().unwrap_or_else(PoisonError::into_inner);
        slot.cache.as_ref().filter(|_| slot.on).map(|c| (**c).clone())
    }

    /// Makes a pipeline with `own`, else with the cache in use.
    pub(super) fn make<T>(&self, own: Option<&wgpu::PipelineCache>, make: impl FnOnce(Option<&wgpu::PipelineCache>) -> T) -> T {
        if own.is_some() {
            return make(own);
        }
        // The lock is not held while the driver compiles.
        let Some(cache) = self.current() else { return make(None) };
        let made = make(Some(&cache));
        self.0.made.fetch_add(1, Ordering::Relaxed);
        made
    }
}

/// The folder name of `adapter`'s cache; `None` where wgpu has no pipeline cache (all but Vulkan).
pub fn driver_cache_key(adapter: &RenderAdapterInfo) -> Option<String> {
    wgpu::util::pipeline_cache_key(adapter)
}

impl RenderDevice {
    /// Opens the device's cache and switches it on; `Ok(true)`: `data` was taken, `Ok(false)`: it starts empty (no data,
    /// or data of another driver or wgpu). An earlier cache is let go.
    ///
    /// `data` must be what [`RenderDevice::driver_cache_data`] gave, whole: wgpu checks its header (adapter, driver), not
    /// its contents, and a driver may do anything with damaged ones. The caller keeps a checksum.
    pub fn open_driver_cache(&self, data: Option<&[u8]>) -> Result<bool, &'static str> {
        if !self.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return Err("the device has no pipeline cache");
        }
        let open = |data: Option<&[u8]>| {
            let scope = self.wgpu_device().push_error_scope(wgpu::ErrorFilter::Validation);
            // SAFETY: `data` comes from `get_data` (the caller's part, above).
            #[expect(unsafe_code, reason = "wgpu's only way to a pipeline cache")]
            let cache = unsafe {
                self.wgpu_device().create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("driver cache"),
                    data,
                    // Refused data is an error here, so it can be told from data that was taken.
                    fallback: false,
                })
            };
            bevy_tasks::block_on(scope.pop()).is_none().then_some(cache)
        };
        let taken = data.and_then(|data| open(Some(data)));
        let loaded = taken.is_some();
        let cache = taken.or_else(|| open(None)).ok_or("the driver refused a pipeline cache")?;
        *self.driver_cache.0.slot.write().unwrap_or_else(PoisonError::into_inner) =
            Slot { cache: Some(WgpuPipelineCache::new(cache)), on: true };
        Ok(loaded)
    }

    /// Whether pipelines made from now on use the opened cache.
    pub fn use_driver_cache(&self, on: bool) {
        self.driver_cache.0.slot.write().unwrap_or_else(PoisonError::into_inner).on = on;
    }

    /// The cache in use, for a pipeline that is about to be made with the bare wgpu device (counted as one made).
    pub fn lend_driver_cache(&self) -> Option<wgpu::PipelineCache> {
        let cache = self.driver_cache.current()?;
        self.driver_cache.0.made.fetch_add(1, Ordering::Relaxed);
        Some(cache)
    }

    /// Pipelines made with the cache so far.
    pub fn driver_cache_made(&self) -> u64 {
        self.driver_cache.0.made.load(Ordering::Relaxed)
    }

    /// What to store for the next start; `None` without a cache in use. Copies all of it: not on the frame.
    pub fn driver_cache_data(&self) -> Option<Vec<u8>> {
        self.driver_cache.current()?.get_data()
    }
}
