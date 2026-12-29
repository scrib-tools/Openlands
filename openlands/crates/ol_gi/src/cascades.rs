//! Camera-following toroidal multi-cascade DDGI probe grids (`openlands/docs/specs/lighting-v2.md` Stage 3).
//!
//! Each cascade is a regular 3D probe grid (`dims` at `spacing` m) that snaps to integer multiples
//! of `spacing` around the camera in double-precision world coordinates (`DVec3`). Moving by one
//! cell shifts the cascade's toroidal scroll offset rather than copying textures: already-converged
//! probes stay in the exact same atlas tile and history slot, and only the newly entered boundary
//! slice is flagged for priority reset + re-trace.
//!
//! Floating-origin rebases (`big_space`) shift the render-space origin (`world_origin`) and the
//! camera's render position by equal and opposite amounts, leaving `camera_world` invariant — zero
//! spurious scrolls and zero history resets.

use std::collections::VecDeque;

use glam::{DVec3, IVec3, UVec2, UVec3, Vec3};

use crate::{AtlasLayout, GridDesc, IRRADIANCE_TEXELS, VISIBILITY_TEXELS};

/// Maximum simultaneous DDGI cascades supported by the uniform block and shader.
// tunables: const (fixed uniform array length in GiProbeVolumeUniform / WGSL)
pub const MAX_CASCADES: usize = 4;

/// Default per-cascade probe dimensions (3,200 probes/cascade; 12,800 across 4 cascades).
// tunables: const (fixed stacked atlas layout matching GiCascades::default dims)
pub const DEFAULT_CASCADE_DIMS: UVec3 = UVec3::new(20, 8, 20);

/// Default cascade probe spacings in metres:
/// - Cascade 0: 1.0 m  (20 x 8 x 20 m — rooms, doorways, thin walls, ±10 m around camera)
/// - Cascade 1: 2.0 m  (40 x 16 x 40 m — street / neighboring houses, ±20 m)
/// - Cascade 2: 5.0 m  (100 x 40 x 100 m — town quarter, ±50 m)
/// - Cascade 3: 14.0 m (280 x 112 x 280 m — valley / hills, ±140 m)
pub const DEFAULT_CASCADE_SPACINGS: [f32; MAX_CASCADES] = [1.0, 2.0, 5.0, 14.0];

/// Relative steady-state update weights per cascade (finest gets half the budget).
pub const CASCADE_WEIGHTS: [u32; MAX_CASCADES] = [4, 2, 1, 1];

/// Bit mask for local storage slot index inside a packed dispatch word (`0..2^23`).
pub const DISPATCH_SLOT_MASK: u32 = 0x007F_FFFF;
/// Bit set on a packed dispatch word when the slot was freshly scrolled in and must drop old history.
pub const DISPATCH_RESET_BIT: u32 = 1 << 23;
/// Shift of the cascade index (`0..MAX_CASCADES`) inside a packed dispatch word.
// tunables: const (u32 bitfield layout shared with probe_update.wesl)
pub const DISPATCH_CASCADE_SHIFT: u32 = 24;

/// Packs `(cascade_idx, local_slot, reset)` into one `u32` consumed by `probe_update.wesl`.
#[must_use]
pub fn pack_dispatch(cascade_idx: u8, local_slot: u32, reset: bool) -> u32 {
    debug_assert!(usize::from(cascade_idx) < MAX_CASCADES);
    debug_assert!(local_slot <= DISPATCH_SLOT_MASK);
    (u32::from(cascade_idx) << DISPATCH_CASCADE_SHIFT)
        | if reset { DISPATCH_RESET_BIT } else { 0 }
        | (local_slot & DISPATCH_SLOT_MASK)
}

/// Inverse of [`pack_dispatch`].
#[must_use]
pub fn unpack_dispatch(word: u32) -> (u8, u32, bool) {
    let cascade = ((word >> DISPATCH_CASCADE_SHIFT) & 0xFF) as u8;
    let reset = (word & DISPATCH_RESET_BIT) != 0;
    let slot = word & DISPATCH_SLOT_MASK;
    (cascade, slot, reset)
}

/// Description of one cascade's size and probe spacing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeDesc {
    pub dims: UVec3,
    pub spacing: f32,
}

impl CascadeDesc {
    #[must_use]
    pub fn grid(&self) -> GridDesc {
        GridDesc { dims: self.dims, spacing: self.spacing }
    }

    #[must_use]
    pub fn probe_count(&self) -> u32 {
        self.grid().probe_count()
    }
}

/// Outcome of snapping a cascade to a new camera world position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrollResult {
    /// True when the cascade jumped by at least one full extent (init or teleport).
    pub full_reset: bool,
    /// Number of newly entered probe slots queued for priority reset + trace.
    pub invalidated: u32,
}

/// CPU tracking state for one toroidal probe cascade.
#[derive(Clone, Debug)]
pub struct CascadeState {
    pub dims: UVec3,
    pub spacing: f32,
    /// World-space integer cell coordinate of logical probe `(0, 0, 0)`.
    origin_cell: IVec3,
    /// Fixed render-space origin for static (non-toroidal) single-volume interiors.
    static_origin: Option<Vec3>,
    initialized: bool,
    cursor: u32,
    refresh_remaining: u32,
    dirty: VecDeque<u32>,
    dirty_flags: Vec<bool>,
}

impl CascadeState {
    /// Creates a camera-following toroidal cascade.
    #[must_use]
    pub fn new(dims: UVec3, spacing: f32) -> Self {
        let total = usize::try_from(dims.x * dims.y * dims.z).unwrap_or(0);
        Self {
            dims,
            spacing,
            origin_cell: IVec3::ZERO,
            static_origin: None,
            initialized: false,
            cursor: 0,
            refresh_remaining: 0,
            dirty: VecDeque::new(),
            dirty_flags: vec![false; total],
        }
    }

    /// Creates a fixed (non-scrolling) volume at render-space min corner `origin` (single interiors).
    #[must_use]
    pub fn fixed(dims: UVec3, spacing: f32, origin: Vec3) -> Self {
        let total = usize::try_from(dims.x * dims.y * dims.z).unwrap_or(0);
        Self {
            dims,
            spacing,
            origin_cell: IVec3::ZERO,
            static_origin: Some(origin),
            initialized: true,
            cursor: 0,
            refresh_remaining: 0,
            dirty: VecDeque::new(),
            dirty_flags: vec![false; total],
        }
    }

    #[must_use]
    pub fn probe_count(&self) -> u32 {
        self.dims.x * self.dims.y * self.dims.z
    }

    #[must_use]
    pub fn origin_cell(&self) -> IVec3 {
        self.origin_cell
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Toroidal scroll offset in `0..dims` (`origin_cell.rem_euclid(dims)`).
    /// Always `UVec3::ZERO` for fixed interior volumes.
    #[must_use]
    pub fn scroll(&self) -> UVec3 {
        if self.static_origin.is_some() {
            return UVec3::ZERO;
        }
        let d = self.dims.as_ivec3();
        UVec3::new(
            self.origin_cell.x.rem_euclid(d.x).cast_unsigned(),
            self.origin_cell.y.rem_euclid(d.y).cast_unsigned(),
            self.origin_cell.z.rem_euclid(d.z).cast_unsigned(),
        )
    }

    /// Render-space min corner of the cascade given the world-space origin of render `(0, 0, 0)`.
    #[must_use]
    pub fn origin_render(&self, world_origin: DVec3) -> Vec3 {
        if let Some(origin) = self.static_origin {
            return origin;
        }
        let world_min = self.origin_cell.as_dvec3() * f64::from(self.spacing);
        (world_min - world_origin).as_vec3()
    }

    /// Maps logical grid coordinate `logical` (`0..dims`) to its persistent toroidal storage slot.
    #[must_use]
    pub fn storage_slot(&self, logical: UVec3) -> UVec3 {
        (logical + self.scroll()) % self.dims
    }

    /// Inverse of [`Self::storage_slot`]: maps a storage slot back to its current logical coord.
    #[must_use]
    pub fn logical_coord(&self, storage: UVec3) -> UVec3 {
        (storage + self.dims - self.scroll()) % self.dims
    }

    /// Linear storage index for storage coordinate `storage`.
    #[must_use]
    pub fn slot_index(&self, storage: UVec3) -> u32 {
        storage.x + self.dims.x * (storage.y + self.dims.y * storage.z)
    }

    /// Pending newly scrolled slots waiting for priority reset + trace.
    #[must_use]
    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    /// Schedules a full steady-state refresh pass (`reset = false`) over an initialized cascade
    /// so irradiance re-converges after a global lighting jump without wiping probe relocation
    /// offsets or inactive-wall classifications.
    pub fn schedule_lighting_refresh(&mut self) {
        if !self.initialized {
            return;
        }
        self.refresh_remaining = self.probe_count();
    }

    /// Remaining probe slots queued for a lighting-jump refresh pass.
    #[must_use]
    pub fn refresh_remaining(&self) -> u32 {
        self.refresh_remaining
    }

    /// Target `origin_cell` that centres this cascade on `camera_world`.
    #[must_use]
    pub fn target_origin_cell(&self, camera_world: DVec3) -> IVec3 {
        let cell = (camera_world / f64::from(self.spacing)).floor().as_ivec3();
        cell - (self.dims / 2).as_ivec3()
    }

    fn mark_dirty(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx < self.dirty_flags.len() && !self.dirty_flags[idx] {
            self.dirty_flags[idx] = true;
            self.dirty.push_back(slot);
        }
    }

    /// Snaps the cascade to `camera_world` with ±0.25-cell hysteresis so small camera jitter or
    /// head-bob across a cell boundary never thrashes probes, preserving existing probes and
    /// queuing only newly entered boundary slices for priority reset + trace.
    pub fn update_camera(&mut self, camera_world: DVec3) -> ScrollResult {
        if self.static_origin.is_some() {
            return ScrollResult::default();
        }
        let total = self.probe_count();
        if !self.initialized {
            let target = self.target_origin_cell(camera_world);
            self.origin_cell = target;
            self.initialized = true;
            self.dirty.clear();
            self.dirty_flags.fill(false);
            self.refresh_remaining = 0;
            for slot in 0..total {
                self.mark_dirty(slot);
            }
            return ScrollResult { full_reset: true, invalidated: total };
        }
        // Hysteresis deadband: stay on the current snapped cell until the camera moves more than
        // 0.25 cells past the half-cell boundary in either direction.
        let half = (self.dims / 2).as_ivec3();
        let current_centre = self.origin_cell + half;
        let cam_cells = camera_world / f64::from(self.spacing);
        let mut target_centre = current_centre;
        for axis in 0..3 {
            let cur = f64::from(current_centre[axis]) + 0.5;
            let diff = cam_cells[axis] - cur;
            #[allow(clippy::cast_possible_truncation)]
            if diff > 0.75 {
                target_centre[axis] = (cam_cells[axis] - 0.25).floor() as i32;
            } else if diff < -0.75 {
                target_centre[axis] = (cam_cells[axis] + 0.25).floor() as i32;
            }
        }
        let target = target_centre - half;
        let delta = target - self.origin_cell;
        if delta == IVec3::ZERO {
            return ScrollResult::default();
        }
        self.origin_cell = target;
        let d = self.dims.as_ivec3();
        if delta.x.abs() >= d.x || delta.y.abs() >= d.y || delta.z.abs() >= d.z {
            self.dirty.clear();
            self.dirty_flags.fill(false);
            self.refresh_remaining = 0;
            for slot in 0..total {
                self.mark_dirty(slot);
            }
            return ScrollResult { full_reset: true, invalidated: total };
        }
        let mut invalidated = 0u32;
        let is_new_axis = |coord: u32, dim: u32, step: i32| -> bool {
            match step.cmp(&0) {
                std::cmp::Ordering::Greater => coord >= dim.saturating_sub(step.cast_unsigned()),
                std::cmp::Ordering::Less => coord < (-step).cast_unsigned(),
                std::cmp::Ordering::Equal => false,
            }
        };
        for z in 0..self.dims.z {
            let new_z = is_new_axis(z, self.dims.z, delta.z);
            for y in 0..self.dims.y {
                let new_y = new_z || is_new_axis(y, self.dims.y, delta.y);
                for x in 0..self.dims.x {
                    if new_y || is_new_axis(x, self.dims.x, delta.x) {
                        let slot = self.slot_index(self.storage_slot(UVec3::new(x, y, z)));
                        self.mark_dirty(slot);
                        invalidated += 1;
                    }
                }
            }
        }
        ScrollResult { full_reset: false, invalidated }
    }

    /// Pops up to `budget` dirty slots (with `reset = true`) into `out`, recording popped slots
    /// in `taken_slots` while leaving `dirty_flags` set until [`Self::clear_taken_dirty`] runs
    /// after steady-state selection (prevents double-dispatching a freshly scrolled slot).
    pub fn take_dirty(&mut self, cascade_idx: u8, budget: u32, out: &mut Vec<u32>, taken_slots: &mut Vec<u32>) -> u32 {
        let mut emitted = 0u32;
        while emitted < budget {
            let Some(slot) = self.dirty.pop_front() else { break };
            taken_slots.push(slot);
            out.push(pack_dispatch(cascade_idx, slot, true));
            emitted += 1;
        }
        emitted
    }

    /// Clears `dirty_flags` for slots popped during Pass 1 of a dispatch.
    pub fn clear_taken_dirty(&mut self, taken_slots: &[u32]) {
        for &slot in taken_slots {
            if let Some(flag) = self.dirty_flags.get_mut(slot as usize) {
                *flag = false;
            }
        }
    }

    /// Drains up to `budget` lighting-refresh slots with `reset = false`, skipping any slot
    /// already queued/taken as dirty this frame and marking taken slots in `dirty_flags` until
    /// [`Self::clear_taken_dirty`] runs so Pass 2 steady updates never duplicate them.
    pub fn take_refresh(&mut self, cascade_idx: u8, budget: u32, out: &mut Vec<u32>, taken_slots: &mut Vec<u32>) -> u32 {
        let total = self.probe_count();
        let want = budget.min(self.refresh_remaining).min(total);
        if total == 0 || want == 0 {
            return 0;
        }
        let mut emitted = 0u32;
        let mut scanned = 0u32;
        while emitted < want && scanned < total {
            let slot = self.cursor % total;
            self.cursor = (self.cursor + 1) % total;
            scanned += 1;
            let idx = slot as usize;
            if self.dirty_flags.get(idx).copied().unwrap_or(false) {
                continue;
            }
            if let Some(flag) = self.dirty_flags.get_mut(idx) {
                *flag = true;
            }
            taken_slots.push(slot);
            out.push(pack_dispatch(cascade_idx, slot, false));
            emitted += 1;
        }
        if scanned >= total && emitted < want {
            self.refresh_remaining = 0;
        } else {
            self.refresh_remaining = self.refresh_remaining.saturating_sub(emitted);
        }
        emitted
    }

    /// Emits up to `budget` round-robin steady-state updates (with `reset = false`) into `out`.
    pub fn take_steady(&mut self, cascade_idx: u8, budget: u32, out: &mut Vec<u32>) -> u32 {
        let total = self.probe_count();
        if total == 0 || budget == 0 {
            return 0;
        }
        let count = budget.min(total);
        let mut emitted = 0u32;
        let mut scanned = 0u32;
        while emitted < count && scanned < total {
            let slot = self.cursor % total;
            self.cursor = (self.cursor + 1) % total;
            scanned += 1;
            // Skip slots currently queued as dirty so they aren't traced twice in one frame.
            if self.dirty_flags.get(slot as usize).copied().unwrap_or(false) {
                continue;
            }
            out.push(pack_dispatch(cascade_idx, slot, false));
            emitted += 1;
        }
        emitted
    }
}

/// Manages 1..=[`MAX_CASCADES`] stacked DDGI cascades sharing one irradiance atlas, one visibility
/// atlas, and one linear probe-state buffer.
#[derive(Clone, Debug)]
pub struct CascadeRig {
    cascades: Vec<CascadeState>,
}

impl CascadeRig {
    /// Builds a camera-following cascade rig from `descs` (ordered finest to coarsest).
    #[must_use]
    pub fn new(descs: &[CascadeDesc]) -> Self {
        let cascades = descs.iter().take(MAX_CASCADES).map(|d| CascadeState::new(d.dims, d.spacing)).collect();
        Self { cascades }
    }

    /// Builds a single fixed-origin interior volume rig (unifies interiors and exteriors).
    #[must_use]
    pub fn single_fixed(dims: UVec3, spacing: f32, origin: Vec3) -> Self {
        Self { cascades: vec![CascadeState::fixed(dims, spacing, origin)] }
    }

    /// Default 4-cascade open-world rig (`20x8x20` at `[1.0, 2.0, 5.0, 14.0]` m).
    #[must_use]
    pub fn default_open_world() -> Self {
        let descs: Vec<CascadeDesc> = DEFAULT_CASCADE_SPACINGS
            .iter()
            .map(|&spacing| CascadeDesc { dims: DEFAULT_CASCADE_DIMS, spacing })
            .collect();
        Self::new(&descs)
    }

    #[must_use]
    pub fn cascades(&self) -> &[CascadeState] {
        &self.cascades
    }

    #[must_use]
    pub fn cascades_mut(&mut self) -> &mut [CascadeState] {
        &mut self.cascades
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.cascades.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cascades.is_empty()
    }

    /// Total probe count across all cascades.
    #[must_use]
    pub fn total_probes(&self) -> u32 {
        self.cascades.iter().map(CascadeState::probe_count).sum()
    }

    /// Base linear probe index of cascade `idx` inside history and state buffers.
    #[must_use]
    pub fn state_base(&self, idx: usize) -> u32 {
        self.cascades.iter().take(idx).map(CascadeState::probe_count).sum()
    }

    /// Atlas tile row offset (`y` in tiles) of cascade `idx` in the vertically stacked 2D atlases.
    #[must_use]
    pub fn row_offset(&self, idx: usize) -> u32 {
        self.cascades.iter().take(idx).map(|c| c.dims.z).sum()
    }

    /// Total `(columns, rows)` in tiles across all stacked cascades.
    #[must_use]
    pub fn atlas_tiles(&self) -> UVec2 {
        let cols = self.cascades.iter().map(|c| c.dims.x * c.dims.y).max().unwrap_or(0);
        let rows = self.cascades.iter().map(|c| c.dims.z).sum();
        UVec2::new(cols, rows)
    }

    /// Stacked `(irradiance_atlas_size, visibility_atlas_size)` in texels.
    #[must_use]
    pub fn atlas_sizes(&self) -> (UVec2, UVec2) {
        let tiles = self.atlas_tiles();
        let irr_tile = AtlasLayout { dims: UVec3::ONE, inner: IRRADIANCE_TEXELS }.tile_size();
        let vis_tile = AtlasLayout { dims: UVec3::ONE, inner: VISIBILITY_TEXELS }.tile_size();
        (tiles * irr_tile, tiles * vis_tile)
    }

    /// Snaps all cascades to `camera_world`. Returns per-cascade full-reset flags.
    pub fn update_camera(&mut self, camera_world: DVec3) -> [bool; MAX_CASCADES] {
        let mut resets = [false; MAX_CASCADES];
        for (i, c) in self.cascades.iter_mut().enumerate().take(MAX_CASCADES) {
            resets[i] = c.update_camera(camera_world).full_reset;
        }
        resets
    }

    /// Schedules a steady-state lighting-jump refresh (`reset = false`) across all initialized
    /// cascades so relocation offsets and inactive-wall states stay intact.
    pub fn schedule_lighting_refresh(&mut self) {
        for c in &mut self.cascades {
            c.schedule_lighting_refresh();
        }
    }

    /// Total pending dirty probe slots across all cascades.
    #[must_use]
    pub fn dirty_count(&self) -> u32 {
        self.cascades
            .iter()
            .map(|c| u32::try_from(c.dirty_count()).unwrap_or(u32::MAX))
            .fold(0u32, u32::saturating_add)
    }

    /// Total remaining probe slots queued for a lighting-jump refresh across all cascades.
    #[must_use]
    pub fn refresh_remaining(&self) -> u32 {
        self.cascades.iter().map(CascadeState::refresh_remaining).fold(0u32, u32::saturating_add)
    }

    /// Builds this frame's packed dispatch list within `total_budget` probes.
    /// Priority goes to newly scrolled dirty probes (finest cascade first, `reset = true`),
    /// then any scheduled lighting-jump refresh probes (finest cascade first, `reset = false`),
    /// then remaining budget is distributed across cascades by [`CASCADE_WEIGHTS`] round-robin.
    /// Guarantees every `(cascade, slot)` pair appears at most once per dispatch.
    #[must_use]
    pub fn build_dispatch(&mut self, total_budget: u32) -> Vec<u32> {
        let total = self.total_probes();
        if total == 0 || total_budget == 0 {
            return Vec::new();
        }
        let budget = total_budget.min(total);
        let mut out = Vec::with_capacity(budget as usize);
        let mut remaining = budget;
        let mut taken_per_cascade: [Vec<u32>; MAX_CASCADES] = Default::default();

        // Pass 1: priority-drain dirty probes, finest cascade first. Leave `dirty_flags` set
        // until after Pass 2 so refresh/steady updates never race on a freshly reset slot.
        for (i, c) in self.cascades.iter_mut().enumerate().take(MAX_CASCADES) {
            if remaining == 0 {
                break;
            }
            let idx = u8::try_from(i).unwrap_or(0);
            let taken = c.take_dirty(idx, remaining, &mut out, &mut taken_per_cascade[i]);
            remaining -= taken;
        }

        // Pass 1.5: drain lighting-jump refresh probes (`reset = false`) finest cascade first.
        for (i, c) in self.cascades.iter_mut().enumerate().take(MAX_CASCADES) {
            if remaining == 0 {
                break;
            }
            let idx = u8::try_from(i).unwrap_or(0);
            let taken = c.take_refresh(idx, remaining, &mut out, &mut taken_per_cascade[i]);
            remaining -= taken;
        }

        // Pass 2: distribute remaining budget by CASCADE_WEIGHTS.
        if remaining > 0 {
            let n = self.cascades.len();
            let weight_sum: u32 = (0..n).map(|i| CASCADE_WEIGHTS[i]).sum();
            let mut shares = [0u32; MAX_CASCADES];
            let mut assigned = 0u32;
            for (i, share) in shares.iter_mut().enumerate().take(n) {
                let s = (remaining * CASCADE_WEIGHTS[i]) / weight_sum.max(1);
                *share = s;
                assigned += s;
            }
            // Give rounding remainder to finest cascade first.
            let mut extra = remaining - assigned;
            for share in shares.iter_mut().take(n) {
                if extra == 0 {
                    break;
                }
                *share += 1;
                extra -= 1;
            }
            let mut unused = 0u32;
            for (i, c) in self.cascades.iter_mut().enumerate() {
                let want = shares[i] + unused;
                let idx = u8::try_from(i).unwrap_or(0);
                let taken = c.take_steady(idx, want, &mut out);
                unused = want - taken;
            }
        }
        for (i, c) in self.cascades.iter_mut().enumerate().take(MAX_CASCADES) {
            c.clear_taken_dirty(&taken_per_cascade[i]);
        }
        out
    }
}
