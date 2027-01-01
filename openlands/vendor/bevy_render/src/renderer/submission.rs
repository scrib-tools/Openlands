//! openlands patch (own, oxide: async submission)
//! Ported from Oxide (`third_party/bevy_render/src/renderer/submission.rs`, commit `0f3f098`,
//! MIT OR Apache-2.0): moves frame `queue.submit` and `surface.present` onto a dedicated
//! `"Submission"` thread and finishes encoders on a private 3-thread `"Encoding"` pool so the
//! render thread can start extracting and preparing the next frame immediately.
//!
//! Synchronization barriers:
//! - [`super::RenderQueue`] waits via [`wait_for_the_driver`] (unblocked as soon as Vulkan's
//!   `vkQueueSubmit` returns via `wgpu::hal::vulkan::AFTER_SUBMIT`, before wgpu-core invokes
//!   buffer-map callbacks that might take locks held by a system).
//! - Buffer mapping (`RenderDevice::map_buffer`, `BufferSlice::map_async`, `DiagnosticsRecorder`)
//!   and swapchain lifecycle (`extract_windows`, `prepare_windows`, `create_surfaces`) wait via
//!   [`wait`] until all queued submissions and presents finish.

use core::sync::atomic::{AtomicBool, Ordering};

static ASYNC_SUBMIT: AtomicBool = AtomicBool::new(false);
static SHARED_ENCODERS: AtomicBool = AtomicBool::new(false);

/// Live toggle: submit Vulkan frames on the dedicated `"Submission"` thread.
/// Default `false` = stock synchronous submit.
pub fn set_async_submit(on: bool) {
    ASYNC_SUBMIT.store(on, Ordering::Relaxed);
}

/// Whether dedicated-thread async submission is enabled.
#[inline]
pub fn async_submit_enabled() -> bool {
    ASYNC_SUBMIT.load(Ordering::Relaxed)
}

/// Restart-only toggle: share command encoders across `RenderContext` systems running in order
/// under a `SingleThreadedExecutor`. Default `false` = stock per-system encoders.
pub fn set_shared_encoders(on: bool) {
    SHARED_ENCODERS.store(on, Ordering::Relaxed);
}

/// Whether shared command encoders are enabled.
#[inline]
pub fn shared_encoders_enabled() -> bool {
    SHARED_ENCODERS.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use bevy_tasks::{TaskPool, TaskPoolBuilder};
    use core::cell::Cell;
    use std::any::Any;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{channel, Sender};
    use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

    type Job = Box<dyn FnOnce() + Send>;

    /// Jobs queued on the submission thread and not yet finished.
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    /// Frames queued on the submission thread that the driver has not received yet.
    static NOT_SUBMITTED: AtomicUsize = AtomicUsize::new(0);
    /// Panic payload captured on the submission thread, rethrown to the next waiter.
    static PANIC: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(None);
    static DONE: Condvar = Condvar::new();

    std::thread_local! {
        static HERE: Cell<bool> = const { Cell::new(false) };
        /// `true` while the current job on the submission thread has a pending driver submission.
        static SUBMITTING: Cell<bool> = const { Cell::new(false) };
    }

    /// Runs `job` on the dedicated `"Submission"` thread in FIFO order.
    pub fn aside(job: impl FnOnce() + Send + 'static) {
        static JOBS: OnceLock<Sender<Job>> = OnceLock::new();
        let jobs = JOBS.get_or_init(|| {
            let (sender, jobs) = channel::<Job>();
            std::thread::Builder::new()
                .name("Submission".into())
                .spawn(move || {
                    HERE.set(true);
                    for job in jobs {
                        let outcome = catch_unwind(AssertUnwindSafe(job));
                        let mut panic = PANIC.lock().unwrap_or_else(PoisonError::into_inner);
                        if let Err(payload) = outcome {
                            *panic = Some(payload);
                        }
                        PENDING.fetch_sub(1, Ordering::AcqRel);
                        DONE.notify_all();
                    }
                })
                .expect("failed to spawn the Submission thread");
            sender
        });
        PENDING.fetch_add(1, Ordering::AcqRel);
        let _ = jobs.send(Box::new(job));
    }

    /// Runs `job` on the `"Submission"` thread, tracking its driver submission so
    /// [`wait_for_the_driver`] unblocks as soon as `vkQueueSubmit` completes (or when `job` ends
    /// on non-Vulkan / error / panic).
    pub fn submit(job: impl FnOnce() + Send + 'static) {
        static HOOK: std::sync::Once = std::sync::Once::new();
        HOOK.call_once(|| {
            #[cfg(not(target_vendor = "apple"))]
            let _ = wgpu::hal::vulkan::AFTER_SUBMIT.set(submitted);
        });
        NOT_SUBMITTED.fetch_add(1, Ordering::AcqRel);
        aside(move || {
            // Guarantees `submitted()` runs even on non-Vulkan backends, early return, or panic.
            struct End;
            impl Drop for End {
                fn drop(&mut self) {
                    submitted();
                }
            }
            SUBMITTING.set(true);
            let _end = End;
            job();
        });
    }

    /// Signals that the driver has accepted the commands submitted by the current job.
    fn submitted() {
        if SUBMITTING.replace(false) {
            let _panic = PANIC.lock().unwrap_or_else(PoisonError::into_inner);
            NOT_SUBMITTED.fetch_sub(1, Ordering::AcqRel);
            DONE.notify_all();
        }
    }

    /// Test helper: simulates the Vulkan `AFTER_SUBMIT` hook firing on the submission thread.
    #[doc(hidden)]
    pub fn notify_driver_submitted() {
        submitted();
    }

    /// Whether a submission or present job is still pending on the `"Submission"` thread.
    pub fn is_pending() -> bool {
        PENDING.load(Ordering::Acquire) > 0
    }

    /// Waits until all queued submission and present jobs have completed.
    #[inline]
    pub fn wait() {
        if is_pending() && !HERE.get() {
            wait_for(&PENDING);
        }
    }

    /// Waits until the driver has received all queued submissions (does not wait for map callbacks
    /// or `present()`).
    #[inline]
    pub fn wait_for_the_driver() {
        if NOT_SUBMITTED.load(Ordering::Acquire) > 0 && !HERE.get() {
            wait_for(&NOT_SUBMITTED);
        }
    }

    #[cold]
    fn wait_for(jobs: &AtomicUsize) {
        let mut panic = PANIC.lock().unwrap_or_else(PoisonError::into_inner);
        while jobs.load(Ordering::Acquire) > 0 {
            panic = DONE.wait(panic).unwrap_or_else(PoisonError::into_inner);
        }
        if let Some(payload) = panic.take() {
            drop(panic);
            resume_unwind(payload);
        }
    }

    /// Private 3-thread pool for `CommandEncoder::finish()`. Kept separate from `ComputeTaskPool`
    /// so ECS systems waiting on [`wait`] cannot starve encoder finishing.
    pub(crate) fn encoding() -> &'static TaskPool {
        static ENCODING: OnceLock<TaskPool> = OnceLock::new();
        ENCODING.get_or_init(|| {
            TaskPoolBuilder::new()
                .num_threads(3)
                .thread_name("Encoding".into())
                .build()
        })
    }
}

#[cfg(target_arch = "wasm32")]
mod native {
    pub fn aside(job: impl FnOnce() + Send + 'static) {
        job();
    }
    pub fn submit(job: impl FnOnce() + Send + 'static) {
        job();
    }
    #[doc(hidden)]
    pub fn notify_driver_submitted() {}
    pub fn is_pending() -> bool {
        false
    }
    #[inline]
    pub fn wait() {}
    #[inline]
    pub fn wait_for_the_driver() {}
}

pub use native::*;
