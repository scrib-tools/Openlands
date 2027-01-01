//! Zero-stall async GPU feedback readback ring for terrain RVT page requests.
//!
//! Uses `encoder.map_buffer_on_submit` across a 3-slot staging ring (zero GPU stalls even under
//! async submission, matching `ol_diag_bevy::gpu_frame`).

use std::sync::{Arc, Mutex};

use bevy_render::render_resource::{Buffer, BufferDescriptor, BufferUsages, MapMode};
use bevy_render::renderer::{RenderContext, RenderDevice};
use ol_terrain::rvt::{REQUEST_CAPACITY, TABLE_WORDS};

// tunables: const (readback ring depth; 3 covers GPU frames in flight)
const RING_SLOTS: usize = 3;
const LIST_WORDS: u64 = REQUEST_CAPACITY as u64 + 1;
const COPY_BYTES: u64 = LIST_WORDS * 4;

struct ReadbackSlot {
    back: Buffer,
    busy: Arc<Mutex<bool>>,
    ready: Arc<Mutex<Vec<u32>>>,
}

pub(super) struct Requests {
    pub(super) buffer: Buffer,
    ring: Vec<ReadbackSlot>,
}

impl Requests {
    pub(super) fn new(device: &RenderDevice) -> Self {
        let bitset_words = u64::from(TABLE_WORDS.div_ceil(32).max(1));
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("terrain_rvt_requests"),
            size: (LIST_WORDS + bitset_words) * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ring = (0..RING_SLOTS)
            .map(|_| ReadbackSlot {
                back: device.create_buffer(&BufferDescriptor {
                    label: Some("terrain_rvt_requests_readback"),
                    size: COPY_BYTES,
                    usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                busy: Arc::new(Mutex::new(false)),
                ready: Arc::new(Mutex::new(Vec::new())),
            })
            .collect();
        Self { buffer, ring }
    }

    pub(super) fn clear(&self, ctx: &mut RenderContext) {
        ctx.command_encoder().clear_buffer(&self.buffer, 0, None);
    }

    pub(super) fn copy(&self, ctx: &mut RenderContext) {
        let Some(slot) = self
            .ring
            .iter()
            .find(|s| s.busy.lock().is_ok_and(|b| !*b))
        else {
            return;
        };
        let encoder = ctx.command_encoder();
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &slot.back, 0, Some(COPY_BYTES));
        if let Ok(mut b) = slot.busy.lock() {
            *b = true;
        }
        let back = slot.back.clone();
        let busy = slot.busy.clone();
        let ready = slot.ready.clone();
        encoder.map_buffer_on_submit(&slot.back, MapMode::Read, .., move |res| {
            if res.is_ok() {
                let slice = back.slice(..);
                if let Ok(data) = slice.get_mapped_range() {
                    let words = parse_request_bytes(&data);
                    drop(data);
                    if let Ok(mut out) = ready.lock() {
                        out.extend(words);
                    }
                }
                back.unmap();
            }
            if let Ok(mut b) = busy.lock() {
                *b = false;
            }
        });
    }

    pub(super) fn drain(&self) -> Vec<u32> {
        let mut all = Vec::new();
        for slot in &self.ring {
            if let Ok(mut ready) = slot.ready.lock()
                && !ready.is_empty()
            {
                all.append(&mut ready);
            }
        }
        all
    }
}

pub(super) fn parse_request_bytes(bytes: &[u8]) -> Vec<u32> {
    if bytes.len() < 4 {
        return Vec::new();
    }
    let count = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let avail = (bytes.len() / 4).saturating_sub(1);
    let take = (count as usize).min(REQUEST_CAPACITY as usize).min(avail);
    let mut out = Vec::with_capacity(take);
    for i in 0..take {
        let off = (i + 1) * 4;
        out.push(u32::from_ne_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    out
}
