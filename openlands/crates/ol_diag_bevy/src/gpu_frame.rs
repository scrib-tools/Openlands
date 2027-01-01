//! Whole-frame GPU timestamp gauge (`openlands/docs/specs/diag.md` "Frame pacing").
//!
//! Ported from Oxide (`crates/oxide_render/src/gpu_frame.rs`, commit `0f3f098`, MIT OR Apache-2.0):
//! the sum of individual Bevy render-pass timers (`gpu/timed/ms`) omits untimed passes and gaps
//! between passes. Here two timestamps bracket the entire `RenderGraph` frame — `gpu_frame_begin`
//! before the first render pass and `gpu_frame_end` before submission — using a 4-slot ring of
//! query sets and `map_buffer_on_submit` for zero-stall asynchronous readback.
//!
//! Differences from Oxide: emits only the GPU duration (`f64` ms) into [`GpuFrameShared`] for
//! [`crate::FramePhasePlugin`] to report as `gpu/frame/ms`, and gates both encoders on
//! [`crate::gauges_live`].

use std::sync::{Arc, Mutex, PoisonError};

use bevy_app::App;
use bevy_ecs::prelude::*;
use bevy_render::render_resource::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, QuerySet,
    QuerySetDescriptor, QueryType, WgpuFeatures,
};
use bevy_render::renderer::{
    PendingCommandBuffers, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue,
};
use bevy_render::{RenderApp, RenderStartup};

/// Ring buffer slots for GPU frame timestamps in flight concurrently.
const SLOTS: usize = 4;

/// Latest completed whole-frame GPU duration (ms), written asynchronously from wgpu's
/// `map_buffer_on_submit` callback and read by `phases::render::frame_end`.
#[derive(Resource, Clone, Default)]
pub(crate) struct GpuFrameShared(Arc<Mutex<Option<f64>>>);

impl GpuFrameShared {
    pub(crate) fn read(&self) -> Option<f64> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn write(&self, ms: f64) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(ms);
    }
}

struct Slot {
    queries: QuerySet,
    resolved: Buffer,
    back: Buffer,
    /// `true` while the readback buffer is submitted/mapped and not yet unmapped.
    busy: Arc<Mutex<bool>>,
}

#[derive(Resource)]
struct Timestamps {
    slots: Vec<Slot>,
    /// Slot opened by [`begin`] for the current frame.
    open: Option<usize>,
    /// Nanoseconds per GPU timestamp tick.
    period: f64,
}

/// Wires the whole-frame GPU timestamp systems into `RenderApp`.
pub(crate) fn add(app: &mut App) {
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .init_resource::<GpuFrameShared>()
        .add_systems(RenderStartup, create)
        .add_systems(
            RenderGraph,
            (
                begin
                    .in_set(RenderGraphSystems::Begin)
                    .run_if(crate::gauges_live),
                end.after(RenderGraphSystems::Render)
                    .before(RenderGraphSystems::Submit)
                    .run_if(crate::gauges_live),
            ),
        );
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn create(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>) {
    if !device
        .features()
        .contains(WgpuFeatures::TIMESTAMP_QUERY | WgpuFeatures::TIMESTAMP_QUERY_INSIDE_ENCODERS)
    {
        return;
    }
    let slots = (0..SLOTS)
        .map(|_| Slot {
            queries: device.wgpu_device().create_query_set(&QuerySetDescriptor {
                label: Some("gpu_frame"),
                ty: QueryType::Timestamp,
                count: 2,
            }),
            resolved: device.create_buffer(&BufferDescriptor {
                label: Some("gpu_frame_resolved"),
                size: 256,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            back: device.create_buffer(&BufferDescriptor {
                label: Some("gpu_frame_back"),
                size: 16,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            busy: Arc::default(),
        })
        .collect();
    commands.insert_resource(Timestamps {
        slots,
        open: None,
        period: f64::from(queue.get_timestamp_period()),
    });
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn begin(
    timestamps: Option<ResMut<Timestamps>>,
    device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let Some(mut timestamps) = timestamps else {
        return;
    };
    timestamps.open = timestamps
        .slots
        .iter()
        .position(|slot| slot.busy.lock().is_ok_and(|busy| !*busy));
    let Some(slot) = timestamps.open.map(|open| &timestamps.slots[open]) else {
        return;
    };
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("gpu_frame_begin"),
    });
    encoder.write_timestamp(&slot.queries, 0);
    pending.push_encoder(encoder, "gpu_frame_begin");
}

#[allow(clippy::needless_pass_by_value, reason = "Bevy system parameters")]
fn end(
    timestamps: Option<ResMut<Timestamps>>,
    device: Res<RenderDevice>,
    shared: Res<GpuFrameShared>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let Some(mut timestamps) = timestamps else {
        return;
    };
    let period = timestamps.period;
    let Some(slot) = timestamps.open.take().map(|open| &timestamps.slots[open]) else {
        return;
    };
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("gpu_frame_end"),
    });
    encoder.write_timestamp(&slot.queries, 1);
    encoder.resolve_query_set(&slot.queries, 0..2, &slot.resolved, 0);
    encoder.copy_buffer_to_buffer(&slot.resolved, 0, &slot.back, 0, 16);
    if let Ok(mut busy) = slot.busy.lock() {
        *busy = true;
    }
    let (busy, back, shared) = (slot.busy.clone(), slot.back.clone(), shared.clone());
    encoder.map_buffer_on_submit(&slot.back, MapMode::Read, .., move |result| {
        if result.is_ok() {
            let ms = back
                .slice(..)
                .get_mapped_range()
                .ok()
                .and_then(|bytes| decode_ms(&bytes, period));
            back.unmap();
            if let (Some(ms), Ok(mut out)) = (ms, shared.0.lock()) {
                *out = Some(ms);
            }
        }
        if let Ok(mut busy) = busy.lock() {
            *busy = false;
        }
    });
    pending.push_encoder(encoder, "gpu_frame_end");
}

/// Decodes two little-endian `u64` GPU timestamps into elapsed milliseconds.
fn decode_ms(bytes: &[u8], period_ns: f64) -> Option<f64> {
    let start: [u8; 8] = bytes.get(0..8)?.try_into().ok()?;
    let end: [u8; 8] = bytes.get(8..16)?.try_into().ok()?;
    let ticks = u64::from_le_bytes(end).saturating_sub(u64::from_le_bytes(start));
    #[allow(
        clippy::cast_precision_loss,
        reason = "single-frame GPU tick delta fits well within f64 mantissa"
    )]
    Some(ticks as f64 * period_ns * 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_frame_systems_have_no_access_conflicts() {
        let mut world = World::new();
        IntoSystem::into_system(create).initialize(&mut world);
        IntoSystem::into_system(begin).initialize(&mut world);
        IntoSystem::into_system(end).initialize(&mut world);
    }

    #[test]
    fn gpu_frame_decode_ms_computes_duration_and_rejects_short_buffers() {
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&1_000u64.to_le_bytes());
        bytes[8..16].copy_from_slice(&2_501_000u64.to_le_bytes());
        let ms = decode_ms(&bytes, 2.0).expect("valid 16-byte buffer");
        assert!((ms - 5.0).abs() < 1e-9, "expected 5.0 ms, got {ms}");

        // Reversed timestamps saturate to 0 rather than underflowing.
        bytes[0..8].copy_from_slice(&9_000u64.to_le_bytes());
        bytes[8..16].copy_from_slice(&1_000u64.to_le_bytes());
        assert_eq!(decode_ms(&bytes, 1.0), Some(0.0));

        assert_eq!(decode_ms(&bytes[..15], 1.0), None);
        assert_eq!(decode_ms(&[], 1.0), None);
    }

    #[test]
    fn gpu_frame_shared_round_trips_latest_ms() {
        let shared = GpuFrameShared::default();
        assert_eq!(shared.read(), None);
        shared.write(6.25);
        assert_eq!(shared.read(), Some(6.25));
        shared.write(7.5);
        assert_eq!(shared.read(), Some(7.5));
    }

    #[test]
    fn submission_thread_fifo_wait_for_driver_panic_and_toggles() {
        use bevy_render::renderer::submission;
        use std::panic::catch_unwind;

        // Toggle atomics default false and flip cleanly.
        assert!(!submission::async_submit_enabled());
        assert!(!submission::shared_encoders_enabled());
        submission::set_async_submit(true);
        assert!(submission::async_submit_enabled());
        submission::set_async_submit(false);
        assert!(!submission::async_submit_enabled());
        submission::set_shared_encoders(true);
        assert!(submission::shared_encoders_enabled());
        submission::set_shared_encoders(false);
        assert!(!submission::shared_encoders_enabled());

        // FIFO execution on the `"Submission"` thread; nested `wait()` from inside does not deadlock.
        let done = Arc::new(Mutex::new(Vec::new()));
        for n in 0..50u32 {
            let done = done.clone();
            submission::aside(move || {
                submission::wait();
                done.lock().unwrap().push(n);
            });
        }
        submission::wait();
        assert_eq!(*done.lock().unwrap(), (0..50u32).collect::<Vec<_>>());

        // `wait_for_the_driver` unblocks as soon as `AFTER_SUBMIT` fires, even while a callback
        // waits on a lock held by the calling thread.
        let lock = Arc::new(Mutex::new(()));
        let held = lock.lock().unwrap();
        let wanted = lock.clone();
        submission::submit(move || {
            submission::notify_driver_submitted();
            drop(wanted.lock().unwrap());
        });
        submission::wait_for_the_driver();
        assert!(submission::is_pending());
        drop(held);
        submission::wait();
        assert!(!submission::is_pending());

        // Without explicit `AFTER_SUBMIT`, RAII Drop still unblocks `wait_for_the_driver`.
        submission::submit(|| {});
        submission::wait_for_the_driver();
        submission::wait();

        // A panic on the submission thread propagates once to `wait()` and does not stick.
        submission::aside(|| panic!("simulated submission failure"));
        assert!(catch_unwind(submission::wait).is_err());
        submission::wait();
    }
}
