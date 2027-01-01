//! Terrain Runtime Virtual Texture (RVT) core: toroidal page table, LRU physical page pool,
//! feedback request decoding, region invalidation, and `DVec2` floating-origin math. Bevy-free.
//!
//! Ported from `OxideEngine` (`crates/oxide_render/src/virtual_texture/cache.rs`,
//! `virtual_texture/compress.rs`, `ground_pages.rs`, commit `0f3f098`, MIT OR Apache-2.0) and
//! adapted to Openlands' Y-up XZ coordinates and `big_space` floating-origin rebase:
//! - Page coordinates `(level, x, z)` are anchored in **absolute double-precision world XZ**
//!   (`DVec2`), never render space.
//! - Each frame, the GPU receives `origin_render_xz[l] = (origin_l * page_side_l -
//!   world_origin_abs_xz) as Vec2`, so a `big_space` origin rebase evicts **zero** pages and
//!   keeps every in-page UV bit-exact.
//!
//! Spec: `openlands/docs/specs/terrain.md`.

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use glam::{DVec2, IVec2, UVec2, Vec2};
use ol_tunables::{AnyDef, Category, Cost, Def, Effect, FeatureSwitch, Group, Lifetime, Scope, Source, Unit, def};

/// Usable texels per side of one virtual-texture page.
// tunables: const (RVT page inner size; matches shaders/rvt.wesl)
pub const PAGE: u32 = 128;
/// Filter/anisotropy border texels on each side of a page.
// tunables: const (RVT page border; supports 4x anisotropy)
pub const BORDER: u32 = 4;
/// Total texels per side of one physical atlas slot (`PAGE + 2 * BORDER`).
// tunables: const (RVT slot size; 136 = 34 * 4 BC blocks)
pub const SLOT: u32 = PAGE + 2 * BORDER;

/// Pages per side of each level's toroidal window (power of two).
// tunables: const (RVT page table toroidal window side)
pub const WINDOW: u32 = 128;
/// Number of mip levels in the RVT pyramid (`0.005 m/texel` at level 0 up to `10.24 m/texel` at
/// level 11 -> level-11 page = `1310.72 m`).
// tunables: const (RVT mip pyramid depth; matches GpuRvtHeader fixed arrays)
pub const MAX_LEVELS: u32 = 12;
/// Total `u32` words in the page table (`WINDOW * WINDOW * MAX_LEVELS`).
// tunables: const (RVT page table word count)
pub const TABLE_WORDS: u32 = WINDOW * WINDOW * MAX_LEVELS;
/// World meters per texel at level 0 (`5 mm` -> `0.64 m` per level-0 page).
// tunables: const (RVT finest texel spacing in meters)
pub const FINEST_TEXEL_M: f32 = 0.005;

/// Pages per side of the scratch render target (`8 x 8 = 64` max cells).
// tunables: const (RVT scratch target grid side)
pub const SCRATCH_PAGES: u32 = 8;
/// Maximum pages that fit in the scratch render target in one frame.
// tunables: const (RVT scratch target cell capacity)
pub const MAX_SCRATCH_PAGES: usize = (SCRATCH_PAGES * SCRATCH_PAGES) as usize;
/// Texels per side of the scratch render target (`8 * 136 = 1088`).
// tunables: const (RVT scratch target texel side)
pub const SCRATCH_SIDE: u32 = SCRATCH_PAGES * SLOT;
/// BC blocks (4x4) per side of the scratch target (`272`; `272 * 16 = 4352`, multiple of 256).
// tunables: const (RVT scratch target block side; matches compress.wesl SIDE)
pub const SCRATCH_BLOCKS: u32 = SCRATCH_SIDE / 4;
/// Bytes per row of BC7/BC5 blocks in the scratch staging buffer (multiple of 256).
// tunables: const (wgpu COPY_BYTES_PER_ROW_ALIGNMENT = 256)
pub const ROW_BYTES: u32 = SCRATCH_BLOCKS * 16;
/// Bytes per atlas part in the scratch BC block buffer.
// tunables: const (size of one compressed scratch texture in bytes)
pub const PART_BYTES: u64 = ROW_BYTES as u64 * SCRATCH_BLOCKS as u64;

/// Texels per side of one physical atlas array layer (`2048`).
// tunables: const (RVT physical atlas layer width/height)
pub const ATLAS_SIDE: u32 = 2048;
/// Slots per side of one physical atlas layer (`2048 / 136 = 15`).
// tunables: const (RVT slots per atlas edge)
pub const ATLAS_SLOTS: u32 = ATLAS_SIDE / SLOT;
/// Slots per physical atlas layer (`15 * 15 = 225`).
// tunables: const (RVT slots per atlas array layer)
pub const LAYER_SLOTS: u32 = ATLAS_SLOTS * ATLAS_SLOTS;
/// Default physical atlas budget in MiB (`48 MiB` = 4 layers BC7+2xBC5 = 900 slots).
// tunables: const (RVT atlas VRAM budget in MiB)
pub const ATLAS_BUDGET_MIB: u32 = 48;

/// Maximum deduplicated page requests collected per feedback pass.
// tunables: const (matches feedback.wesl REQUEST_CAPACITY)
pub const REQUEST_CAPACITY: u32 = 8191;

/// Page-table entry bit: page is resident in the physical atlas.
pub const RESIDENT: u32 = 1 << 31;
/// Page-table entry bit: page is outdated (queued for redraw in place).
pub const OLD: u32 = 1 << 30;
/// Fade-in steps for newly installed pages (5 bits at bit 16..=20).
// tunables: const (bit-field max value of 5-bit fade counter in page-table entry)
pub const FADE_STEPS: u32 = 31;
// tunables: const (bit shift of fade counter in page-table word)
const FADE_SHIFT: u32 = 16;
/// Maximum physical slots addressable by the 16-bit slot index.
pub const MAX_SLOTS: u32 = 1 << FADE_SHIFT;

// tunables: const (frames a page stays pinned when pool has free room)
const HOLD: u32 = 70;
// tunables: const (frames a page stays pinned when pool is full)
const HOLD_FULL: u32 = 24;
// tunables: const (mip-bias increment when pool starves)
const BIAS_STEP: f32 = 0.25;
// tunables: const (maximum automatic mip bias)
const MAX_BIAS: f32 = 6.0;
// tunables: const (frames between mip-bias adjustments)
const BIAS_PERIOD: u32 = 16;
// tunables: const (headroom factor before relaxing mip bias)
const BIAS_ROOM: f32 = 1.5;
// tunables: const (quiet frames before relaxing mip bias)
const BIAS_REST: u32 = 60;
// tunables: const (fade increment per frame: reaches 31 in 8 frames)
const FADE_PER_FRAME: u32 = 4;
// tunables: const (sentinel for unlinked LRU entry)
const NONE: u32 = u32::MAX;
// tunables: const (coalesce page-table uploads across small gaps)
const UPLOAD_GAP_WORDS: usize = 64;
// tunables: const (half-radius of always-resident coarsest fallback ring)
const FALLBACK_RING_HALF: i32 = 2;

/// `terrain.rvt.enabled`: runtime virtual texture cache for terrain splatting (`openlands/docs/specs/terrain.md`).
// spec: openlands/docs/specs/terrain.md
pub const TERRAIN_RVT_ENABLED: Def<bool> = def!(bool "terrain.rvt.enabled" = false)
    .help("Cache terrain splatting in a BC7/BC5 Runtime Virtual Texture (cliffs, weather and shore sand stay live; live A/B toggle)")
    .source(Source::Industry("UE5 Runtime Virtual Texturing; OxideEngine 0f3f098 GPU BC7/BC5 ground pages"))
    .scope(Scope::Player)
    .group(Group::ViewDistance)
    .lifetime(Lifetime::Live);

/// Feature switch for [`TERRAIN_RVT_ENABLED`].
pub const TERRAIN_RVT_SWITCH: FeatureSwitch = FeatureSwitch::new(&TERRAIN_RVT_ENABLED)
    .label("Terrain virtual texture (RVT)")
    .category(Category::Effects)
    .effect(Effect::Skips)
    .cost(&[
        Cost::Gpu("terrain/rvt_pages"),
        Cost::Gpu("terrain/rvt_compress"),
        Cost::Gpu("terrain/rvt_feedback"),
    ])
    .at(file!(), line!());

/// `terrain.rvt.pages_per_frame`: maximum RVT pages rendered and BC7/BC5-compressed per frame.
pub const TERRAIN_RVT_PAGES_PER_FRAME: Def<u32> = def!(count "terrain.rvt.pages_per_frame" = 8)
    .range(1, 32)
    .unit(Unit::Count)
    .help("Maximum terrain RVT pages rendered and BC7/BC5-compressed per frame")
    .source(Source::Guess)
    .lifetime(Lifetime::Live);

/// Tunables declared by this module (re-exported in `ol_terrain_bevy::TUNABLES`).
pub const TUNABLES: &[&dyn AnyDef] = &[&TERRAIN_RVT_ENABLED, &TERRAIN_RVT_PAGES_PER_FRAME];

/// Runtime settings for the terrain RVT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RvtSettings {
    pub enabled: bool,
    pub pages_per_frame: u32,
}

impl Default for RvtSettings {
    fn default() -> Self {
        Self {
            enabled: TERRAIN_RVT_ENABLED.default_value(),
            pages_per_frame: TERRAIN_RVT_PAGES_PER_FRAME.default_value(),
        }
    }
}

/// Physical atlas dimensions sized to a VRAM budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AtlasSize {
    pub layers: u32,
    pub compressed: bool,
}

impl AtlasSize {
    /// Largest layer count fitting inside `mib` MiB (at least 1 layer).
    #[must_use]
    pub fn for_budget(mib: u32, compressed: bool) -> Self {
        let per_layer = layer_bytes(compressed);
        let layers = (u64::from(mib) << 20) / per_layer;
        #[allow(clippy::cast_possible_truncation)]
        let layers = (layers as u32).clamp(1, MAX_SLOTS / LAYER_SLOTS);
        Self { layers, compressed }
    }

    #[must_use]
    pub const fn slots(self) -> u32 {
        self.layers * LAYER_SLOTS
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.layers as u64 * layer_bytes(self.compressed)
    }
}

/// Bytes of one `2048²` layer across all three atlas textures (BC7 + 2×BC5 = 3 B/texel;
/// uncompressed RGBA8 + 2×RG8 = 8 B/texel).
#[must_use]
pub const fn layer_bytes(compressed: bool) -> u64 {
    let texels = ATLAS_SIDE as u64 * ATLAS_SIDE as u64;
    texels * if compressed { 3 } else { 8 }
}

/// Physical `(x, y, layer)` texel origin of `slot` in the `2048² × layers` atlas.
#[must_use]
pub const fn slot_origin(slot: u32) -> [u32; 3] {
    let at = slot % LAYER_SLOTS;
    [(at % ATLAS_SLOTS) * SLOT, (at / ATLAS_SLOTS) * SLOT, slot / LAYER_SLOTS]
}

/// Scratch-target texel corner of `cell` (`0..MAX_SCRATCH_PAGES`).
#[must_use]
pub const fn scratch_origin(cell: u32) -> UVec2 {
    UVec2::new((cell % SCRATCH_PAGES) * SLOT, (cell / SCRATCH_PAGES) * SLOT)
}

/// Encodes a resident page-table word (`slot` in `0..MAX_SLOTS`, `fade` in `0..=FADE_STEPS`).
#[must_use]
pub const fn entry(slot: u32, fade: u32) -> u32 {
    let clamped = if fade > FADE_STEPS { FADE_STEPS } else { fade };
    RESIDENT | (clamped << FADE_SHIFT) | (slot & (MAX_SLOTS - 1))
}

/// Extracts the physical slot from a page-table word if resident.
#[must_use]
pub const fn slot_of(word: u32) -> Option<u32> {
    if word & RESIDENT != 0 {
        Some(word & (MAX_SLOTS - 1))
    } else {
        None
    }
}

/// World meters per texel of mip `level`.
#[must_use]
pub fn texel_size_m(finest_texel: f32, level: u32) -> f64 {
    f64::from(finest_texel) * f64::from(1u32 << level)
}

/// World meters per usable page edge of mip `level`.
#[must_use]
pub fn page_side_m(finest_texel: f32, level: u32) -> f64 {
    texel_size_m(finest_texel, level) * f64::from(PAGE)
}

/// An absolute world-space RVT page (Y-up horizontal XZ). Level 0 is finest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Page {
    pub level: u32,
    pub x: i32,
    pub z: i32,
}

impl Page {
    #[must_use]
    pub const fn new(level: u32, at: IVec2) -> Self {
        Self { level, x: at.x, z: at.y }
    }

    #[must_use]
    pub const fn at(self) -> IVec2 {
        IVec2::new(self.x, self.z)
    }

    /// World-space XZ bounding rectangle (border included) of this page in absolute meters.
    #[must_use]
    pub fn world_rect(self, finest_texel: f32) -> (DVec2, DVec2) {
        let side = page_side_m(finest_texel, self.level);
        let border = texel_size_m(finest_texel, self.level) * f64::from(BORDER);
        let min = DVec2::new(f64::from(self.x) * side - border, f64::from(self.z) * side - border);
        let max = DVec2::new(f64::from(self.x + 1) * side + border, f64::from(self.z + 1) * side + border);
        (min, max)
    }
}

/// One page scheduled to be rendered into cell `cell` of the scratch target and copied to `slot`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedPage {
    pub page: Page,
    pub slot: u32,
    pub cell: u32,
    pub scratch_corner: UVec2,
    /// Render-space XZ of texel `(0, 0)` of the bordered `136 x 136` page.
    pub origin_render_xz: Vec2,
    /// World meters per texel of this page.
    pub texel_m: f32,
}

/// Per-frame pool counters for diagnostics and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoolStats {
    pub slots: u32,
    pub resident: u32,
    pub wanted: u32,
    pub missing: u32,
    pub installed: u32,
    pub evicted: u32,
    pub starved: u32,
    pub drawn: u32,
    pub stale: u32,
    pub bias: f32,
}

#[derive(Debug)]
struct Pool {
    pages: Vec<u32>,
    before: Vec<u32>,
    after: Vec<u32>,
    oldest: u32,
    newest: u32,
    free: Vec<u32>,
    stats: PoolStats,
    bias: f32,
    bias_at: u32,
}

impl Pool {
    fn new(slots: u32) -> Self {
        let slots = slots.clamp(1, MAX_SLOTS);
        Self {
            pages: vec![NONE; slots as usize],
            before: vec![NONE; slots as usize],
            after: vec![NONE; slots as usize],
            oldest: NONE,
            newest: NONE,
            free: (0..slots).rev().collect(),
            stats: PoolStats { slots, ..Default::default() },
            bias: 0.0,
            bias_at: 0,
        }
    }

    fn unlink(&mut self, slot: u32) {
        let (before, after) = (self.before[slot as usize], self.after[slot as usize]);
        match before {
            NONE => self.oldest = after,
            _ => self.after[before as usize] = after,
        }
        match after {
            NONE => self.newest = before,
            _ => self.before[after as usize] = before,
        }
    }

    fn push(&mut self, slot: u32) {
        (self.before[slot as usize], self.after[slot as usize]) = (self.newest, NONE);
        match self.newest {
            NONE => self.oldest = slot,
            newest => self.after[newest as usize] = slot,
        }
        self.newest = slot;
    }

    fn touch(&mut self, slot: u32) {
        if self.newest != slot {
            self.unlink(slot);
            self.push(slot);
        }
    }

    fn release(&mut self, slot: u32) {
        self.unlink(slot);
        self.pages[slot as usize] = NONE;
        self.free.push(slot);
        self.stats.resident -= 1;
    }
}

/// Toroidal window + LRU physical page allocator for the terrain RVT.
#[derive(Debug)]
pub struct RvtCache {
    finest_texel: f32,
    origins: [IVec2; MAX_LEVELS as usize],
    has_origins: bool,
    table: Vec<u32>,
    asked: Vec<u32>,
    changed: Vec<u32>,
    pool: Pool,
    appearing: Vec<(u32, u32)>,
    missing: HashMap<u32, u32>,
    stale: Vec<Page>,
    frame: u32,
    whole_upload: bool,
}

impl RvtCache {
    #[must_use]
    pub fn new(slots: u32, finest_texel: f32) -> Self {
        Self {
            finest_texel,
            origins: [IVec2::ZERO; MAX_LEVELS as usize],
            has_origins: false,
            table: vec![0; TABLE_WORDS as usize],
            asked: vec![0; TABLE_WORDS as usize],
            changed: Vec::new(),
            pool: Pool::new(slots),
            appearing: Vec::new(),
            missing: HashMap::new(),
            stale: Vec::new(),
            frame: 0,
            whole_upload: true,
        }
    }

    /// Resets all pages (e.g. atlas recreated or new terrain world).
    pub fn clear(&mut self, slots: u32) {
        let finest = self.finest_texel;
        *self = Self::new(slots, finest);
    }

    #[must_use]
    pub const fn finest_texel(&self) -> f32 {
        self.finest_texel
    }

    #[must_use]
    pub fn origins(&self) -> &[IVec2; MAX_LEVELS as usize] {
        &self.origins
    }

    #[must_use]
    pub fn table(&self) -> &[u32] {
        &self.table
    }

    #[must_use]
    pub fn stats(&self) -> PoolStats {
        self.pool.stats
    }

    #[must_use]
    pub fn holds(&self, page: Page) -> bool {
        let Some(&origin) = self.origins.get(page.level as usize) else {
            return false;
        };
        let from = page.at() - origin;
        #[allow(clippy::cast_possible_wrap)]
        let side = WINDOW as i32;
        from.x >= 0 && from.y >= 0 && from.x < side && from.y < side
    }

    #[must_use]
    pub fn index_of(&self, page: Page) -> Option<u32> {
        self.holds(page).then(|| {
            #[allow(clippy::cast_possible_wrap)]
            let side = WINDOW as i32;
            let cx = page.x.rem_euclid(side).cast_unsigned();
            let cz = page.z.rem_euclid(side).cast_unsigned();
            (page.level * WINDOW + cz) * WINDOW + cx
        })
    }

    #[must_use]
    pub fn page_of(&self, index: u32) -> Option<Page> {
        let per_level = WINDOW * WINDOW;
        let level = index / per_level;
        let origin = *self.origins.get(level as usize)?;
        #[allow(clippy::cast_possible_wrap)]
        let side = WINDOW as i32;
        let cell = IVec2::new((index % WINDOW).cast_signed(), ((index / WINDOW) % WINDOW).cast_signed());
        Some(Page::new(
            level,
            origin + IVec2::new((cell.x - origin.x).rem_euclid(side), (cell.y - origin.y).rem_euclid(side)),
        ))
    }

    #[must_use]
    pub fn parent(&self, page: Page) -> Option<Page> {
        if page.level + 1 >= MAX_LEVELS {
            return None;
        }
        let parent = Page {
            level: page.level + 1,
            x: page.x >> 1,
            z: page.z >> 1,
        };
        self.holds(parent).then_some(parent)
    }

    #[must_use]
    pub fn is_resident(&self, page: Page) -> bool {
        self.index_of(page)
            .is_some_and(|i| self.table[i as usize] & RESIDENT != 0)
    }

    #[must_use]
    pub fn slot(&self, page: Page) -> Option<u32> {
        self.index_of(page).and_then(|i| slot_of(self.table[i as usize]))
    }

    /// Walks up the mip chain from `page` to find the finest resident page (CPU twin of
    /// `rvt.wesl`'s mip fallback loop).
    #[must_use]
    pub fn lookup_fallback(&self, mut page: Page) -> Option<(Page, u32)> {
        loop {
            if let Some(slot) = self.slot(page) {
                return Some((page, slot));
            }
            page = self.parent(page)?;
        }
    }

    /// Centers each level's toroidal window on the camera's **absolute world XZ** (`DVec2`).
    /// When `big_space` rebases the floating origin without moving the camera in world space,
    /// `eye_abs_xz` is unchanged -> **zero pages are evicted**.
    pub fn follow(&mut self, eye_abs_xz: DVec2) {
        #[allow(clippy::cast_possible_wrap)]
        let half = (WINDOW / 2) as i32;
        let mut new_origins = [IVec2::ZERO; MAX_LEVELS as usize];
        for (l, origin) in new_origins.iter_mut().enumerate() {
            let side = page_side_m(self.finest_texel, u32::try_from(l).unwrap_or(0));
            #[allow(clippy::cast_possible_truncation)]
            let center = IVec2::new((eye_abs_xz.x / side).floor() as i32, (eye_abs_xz.y / side).floor() as i32);
            *origin = center - IVec2::splat(half);
        }
        if !self.has_origins {
            self.origins = new_origins;
            self.has_origins = true;
            return;
        }
        if self.origins == new_origins {
            return;
        }
        let old_origins = self.origins;
        self.origins = new_origins;
        let per_level = WINDOW * WINDOW;
        #[allow(clippy::cast_possible_wrap)]
        let side = WINDOW as i32;
        for l in 0..MAX_LEVELS {
            if old_origins[l as usize] == new_origins[l as usize] {
                continue;
            }
            let old_origin = old_origins[l as usize];
            for local in 0..per_level {
                let index = l * per_level + local;
                if self.table[index as usize] == 0 {
                    continue;
                }
                let cell = IVec2::new((local % WINDOW).cast_signed(), (local / WINDOW).cast_signed());
                let page = Page::new(
                    l,
                    old_origin
                        + IVec2::new(
                            (cell.x - old_origin.x).rem_euclid(side),
                            (cell.y - old_origin.y).rem_euclid(side),
                        ),
                );
                if !self.holds(page) {
                    self.evict(index);
                }
            }
        }
    }

    /// Computes each mip level's window origin in **render space** (`origin_l * page_side_l -
    /// world_origin_abs_xz`). Passed to the GPU header every frame so floating-origin shifts keep
    /// every cached page UV bit-exact with zero rebakes.
    #[must_use]
    pub fn origin_render_xz(&self, world_origin_abs_xz: DVec2) -> [Vec2; MAX_LEVELS as usize] {
        let mut out = [Vec2::ZERO; MAX_LEVELS as usize];
        for (l, slot) in out.iter_mut().enumerate() {
            let side = page_side_m(self.finest_texel, u32::try_from(l).unwrap_or(0));
            let abs = self.origins[l].as_dvec2() * side;
            *slot = (abs - world_origin_abs_xz).as_vec2();
        }
        out
    }

    /// Begins a new frame: advances fade-in steps and resets per-frame request stats.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1).max(1);
        self.missing.clear();
        self.pool.stats = PoolStats {
            slots: self.pool.stats.slots,
            resident: self.pool.stats.resident,
            bias: self.pool.bias,
            ..Default::default()
        };
        let mut appearing = std::mem::take(&mut self.appearing);
        appearing.retain(|&(index, since)| {
            let now = self.table[index as usize];
            let Some(slot) = slot_of(now) else {
                return false;
            };
            let fade = self.frame.wrapping_sub(since) * FADE_PER_FRAME;
            self.set(index, entry(slot, fade) | (now & OLD));
            fade < FADE_STEPS
        });
        self.appearing = appearing;
    }

    /// Requests a page and all of its coarser ancestors (preventing coarse eviction under fine).
    pub fn ask_page(&mut self, mut page: Page) {
        let Some(mut index) = self.index_of(page) else {
            return;
        };
        let wanted = page.level;
        loop {
            let asked = &mut self.asked[index as usize];
            let already = *asked == self.frame;
            *asked = self.frame;
            match slot_of(self.table[index as usize]) {
                Some(_) if already => return,
                Some(slot) => self.pool.touch(slot),
                None => {
                    let above = page.level - wanted;
                    match self.missing.entry(index) {
                        Entry::Occupied(e) if *e.get() >= above => return,
                        Entry::Occupied(mut e) => *e.get_mut() = above,
                        Entry::Vacant(e) => {
                            e.insert(above);
                            self.pool.stats.missing += 1;
                        }
                    }
                }
            }
            let Some(parent) = self.parent(page) else {
                return;
            };
            page = parent;
            let Some(next) = self.index_of(page) else {
                return;
            };
            index = next;
        }
    }

    /// Decodes a packed GPU feedback word (`level << 28 | (z & 0x3fff) << 14 | (x & 0x3fff)`)
    /// relative to the current window origins and requests it.
    pub fn ask_request_word(&mut self, word: u32) {
        if let Some(page) = decode_request_word(word, &self.origins) {
            self.ask_page(page);
        }
    }

    /// Requests the always-resident coarsest fallback ring around `eye_abs_xz` (and optionally a
    /// modest camera-centered pyramid when depth feedback is unavailable).
    pub fn ask_fallback_ring(&mut self, eye_abs_xz: DVec2, include_near_pyramid: bool) {
        let coarse = MAX_LEVELS - 1;
        let side = page_side_m(self.finest_texel, coarse);
        #[allow(clippy::cast_possible_truncation)]
        let center = IVec2::new((eye_abs_xz.x / side).floor() as i32, (eye_abs_xz.y / side).floor() as i32);
        for dz in -FALLBACK_RING_HALF..=FALLBACK_RING_HALF {
            for dx in -FALLBACK_RING_HALF..=FALLBACK_RING_HALF {
                self.ask_page(Page::new(coarse, center + IVec2::new(dx, dz)));
            }
        }
        if include_near_pyramid {
            for level in 2..coarse {
                let lside = page_side_m(self.finest_texel, level);
                #[allow(clippy::cast_possible_truncation)]
                let c = IVec2::new((eye_abs_xz.x / lside).floor() as i32, (eye_abs_xz.y / lside).floor() as i32);
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        self.ask_page(Page::new(level, c + IVec2::new(dx, dz)));
                    }
                }
            }
        }
    }

    /// Invalidates resident pages overlapping `[min_abs_xz, max_abs_xz]` (e.g. a newly uploaded
    /// clipmap strip or terrain edit): recently seen pages are marked `OLD` and queued for
    /// in-place redraw; unseen pages are evicted immediately.
    pub fn invalidate_rect(&mut self, min_abs_xz: DVec2, max_abs_xz: DVec2) {
        if !self.has_origins || min_abs_xz.x >= max_abs_xz.x || min_abs_xz.y >= max_abs_xz.y {
            return;
        }
        let known: BTreeSet<Page> = self.stale.iter().copied().collect();
        let mut to_forget = Vec::new();
        let mut to_mark = Vec::new();
        for index in 0..TABLE_WORDS {
            if self.table[index as usize] & RESIDENT == 0 {
                continue;
            }
            let Some(page) = self.page_of(index) else {
                continue;
            };
            let (pmin, pmax) = page.world_rect(self.finest_texel);
            let overlaps = pmin.x < max_abs_xz.x
                && pmax.x > min_abs_xz.x
                && pmin.y < max_abs_xz.y
                && pmax.y > min_abs_xz.y;
            if !overlaps {
                continue;
            }
            let seen = self.frame.wrapping_sub(self.asked[index as usize]) <= HOLD;
            if seen {
                to_mark.push((index, page));
            } else {
                to_forget.push(index);
            }
        }
        for index in to_forget {
            self.evict(index);
        }
        for (index, page) in to_mark {
            let now = self.table[index as usize];
            if now & RESIDENT != 0 {
                self.set(index, now | OLD);
                if !known.contains(&page) {
                    self.stale.push(page);
                }
            }
        }
        self.stale.sort_by_key(|p| std::cmp::Reverse(p.level));
    }

    /// Marks every resident page outdated (e.g. `TerrainSettings` or `TerrainLayerShading` edit).
    pub fn invalidate_all(&mut self) {
        let known: BTreeSet<Page> = self.stale.iter().copied().collect();
        let mut to_forget = Vec::new();
        let mut to_mark = Vec::new();
        for index in 0..TABLE_WORDS {
            if self.table[index as usize] & RESIDENT == 0 {
                continue;
            }
            let Some(page) = self.page_of(index) else {
                continue;
            };
            let seen = self.frame.wrapping_sub(self.asked[index as usize]) <= HOLD;
            if seen {
                to_mark.push((index, page));
            } else {
                to_forget.push(index);
            }
        }
        for index in to_forget {
            self.evict(index);
        }
        for (index, page) in to_mark {
            let now = self.table[index as usize];
            if now & RESIDENT != 0 {
                self.set(index, now | OLD);
                if !known.contains(&page) {
                    self.stale.push(page);
                }
            }
        }
        self.stale.sort_by_key(|p| std::cmp::Reverse(p.level));
    }

    /// Allocates and returns up to `budget` pages to render this frame (coarse missing pages
    /// first, then stale pages redrawn in place) and updates the adaptive mip bias.
    pub fn plan(&mut self, budget: usize, world_origin_abs_xz: DVec2) -> Vec<PlannedPage> {
        let budget = budget.clamp(1, MAX_SCRATCH_PAGES);
        let missing = self.ranked_missing();
        let mut chosen: Vec<(Page, u32)> = Vec::with_capacity(budget);
        for page in missing {
            if chosen.len() == budget {
                break;
            }
            if let Some(slot) = self.place(page) {
                chosen.push((page, slot));
            }
        }

        let mut remaining_stale = Vec::with_capacity(self.stale.len());
        let stale = std::mem::take(&mut self.stale);
        for page in stale {
            let Some(slot) = self.slot(page) else {
                continue;
            };
            if chosen.iter().any(|&(p, _)| p == page) {
                continue;
            }
            if chosen.len() == budget {
                remaining_stale.push(page);
                continue;
            }
            chosen.push((page, slot));
            if let Some(idx) = self.index_of(page) {
                let now = self.table[idx as usize];
                self.set(idx, now & !OLD);
            }
        }
        self.stale = remaining_stale;

        self.balance();
        self.pool.stats.drawn = u32::try_from(chosen.len()).unwrap_or(u32::MAX);
        self.pool.stats.stale = u32::try_from(self.stale.len()).unwrap_or(u32::MAX);

        chosen
            .into_iter()
            .enumerate()
            .map(|(cell, (page, slot))| {
                let cell_u32 = u32::try_from(cell).unwrap_or(0);
                let texel = texel_size_m(self.finest_texel, page.level);
                let first_texel = page.at() * PAGE.cast_signed() - IVec2::splat(BORDER.cast_signed());
                let abs_corner = first_texel.as_dvec2() * texel;
                #[allow(clippy::cast_possible_truncation)]
                let texel_m = texel as f32;
                PlannedPage {
                    page,
                    slot,
                    cell: cell_u32,
                    scratch_corner: scratch_origin(cell_u32),
                    origin_render_xz: (abs_corner - world_origin_abs_xz).as_vec2(),
                    texel_m,
                }
            })
            .collect()
    }

    /// Returns contiguous changed ranges of `self.table()` (or `None` if a full upload is needed).
    pub fn take_changes(&mut self) -> TableChanges {
        if std::mem::take(&mut self.whole_upload) {
            self.changed.clear();
            return TableChanges::Whole;
        }
        let mut changed = std::mem::take(&mut self.changed);
        if changed.is_empty() {
            return TableChanges::Ranges(Vec::new());
        }
        changed.sort_unstable();
        changed.dedup();
        let mut runs: Vec<Range<usize>> = Vec::new();
        for index in changed.into_iter().map(|i| i as usize) {
            match runs.last_mut() {
                Some(run) if index < run.end + UPLOAD_GAP_WORDS => run.end = index + 1,
                _ => runs.push(index..index + 1),
            }
        }
        TableChanges::Ranges(runs)
    }

    /// Marks the entire page table for upload on the next `take_changes` (e.g. after buffer resize).
    pub fn force_whole_upload(&mut self) {
        self.whole_upload = true;
    }

    fn ranked_missing(&self) -> Vec<Page> {
        let mut pages: Vec<_> = self
            .missing
            .iter()
            .filter_map(|(&index, &above)| {
                let page = self.page_of(index)?;
                Some((std::cmp::Reverse((above, page.level)), index, page))
            })
            .collect();
        pages.sort_unstable_by_key(|&(order, index, _)| (order, index));
        pages.into_iter().map(|(.., page)| page).collect()
    }

    fn place(&mut self, page: Page) -> Option<u32> {
        let index = self.index_of(page)?;
        if self.table[index as usize] & RESIDENT != 0 {
            return None;
        }
        if let Some(parent) = self.parent(page)
            && !self.is_resident(parent)
        {
            return None;
        }
        let slot = if let Some(slot) = self.pool.free.pop() {
            slot
        } else {
            let oldest = self.pool.oldest;
            if oldest == NONE {
                self.pool.stats.starved += 1;
                return None;
            }
            let owner = self.pool.pages[oldest as usize];
            if self.frame.wrapping_sub(self.asked[owner as usize]) <= HOLD_FULL {
                self.pool.stats.starved += 1;
                return None;
            }
            self.evict(owner);
            self.pool.free.pop()?
        };
        self.pool.pages[slot as usize] = index;
        self.pool.push(slot);
        self.pool.stats.resident += 1;
        self.pool.stats.installed += 1;
        self.asked[index as usize] = self.frame;
        self.set(index, entry(slot, 0));
        self.appearing.push((index, self.frame));
        Some(slot)
    }

    fn evict(&mut self, index: u32) {
        let Some(slot) = slot_of(self.table[index as usize]) else {
            return;
        };
        let page = self.page_of(index);
        self.pool.release(slot);
        self.pool.stats.evicted += 1;
        self.set(index, 0);
        let Some(page) = page.filter(|p| p.level > 0) else {
            return;
        };
        for k in 0..4 {
            let child = Page {
                level: page.level - 1,
                x: page.x * 2 + (k & 1),
                z: page.z * 2 + (k >> 1),
            };
            if let Some(child_idx) = self.index_of(child) {
                self.evict(child_idx);
            }
        }
    }

    fn balance(&mut self) {
        let frame = self.frame;
        let seen = self
            .pool
            .pages
            .iter()
            .filter(|&&p| p != NONE && frame.wrapping_sub(self.asked[p as usize]) <= HOLD_FULL)
            .count();
        self.pool.stats.wanted = u32::try_from(seen).unwrap_or(u32::MAX) + self.pool.stats.missing;
        if frame.wrapping_sub(self.pool.bias_at) >= BIAS_PERIOD {
            if self.pool.stats.starved > 0 {
                self.pool.bias = (self.pool.bias + BIAS_STEP).min(MAX_BIAS);
                self.pool.bias_at = frame;
            } else if self.pool.bias > 0.0 && frame.wrapping_sub(self.pool.bias_at) >= BIAS_REST {
                #[allow(clippy::cast_precision_loss)]
                if (seen as f32) * BIAS_ROOM < self.pool.pages.len() as f32 {
                    self.pool.bias = (self.pool.bias - BIAS_STEP).max(0.0);
                    self.pool.bias_at = frame;
                }
            }
        }
        self.pool.stats.bias = self.pool.bias;
    }

    fn set(&mut self, index: u32, value: u32) {
        let word = &mut self.table[index as usize];
        if *word != value {
            *word = value;
            self.changed.push(index);
        }
    }
}

/// Dirty upload description produced by [`RvtCache::take_changes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TableChanges {
    Whole,
    Ranges(Vec<Range<usize>>),
}

/// Encodes a page into the 32-bit GPU feedback request format.
#[must_use]
pub const fn encode_request_word(page: Page) -> u32 {
    (page.level << 28) | ((page.z.cast_unsigned() & 0x3fff) << 14) | (page.x.cast_unsigned() & 0x3fff)
}

/// Decodes a 32-bit GPU feedback request word relative to the window origins.
#[must_use]
pub fn decode_request_word(word: u32, origins: &[IVec2; MAX_LEVELS as usize]) -> Option<Page> {
    let level = word >> 28;
    let origin = *origins.get(level as usize)?;
    let low = IVec2::new((word & 0x3fff).cast_signed(), ((word >> 14) & 0x3fff).cast_signed());
    let span = 1 << 14;
    Some(Page::new(
        level,
        origin + IVec2::new((low.x - origin.x).rem_euclid(span), (low.y - origin.y).rem_euclid(span)),
    ))
}

/// Size in bytes of the fixed GPU RVT header before `page_table: array<u32>`:
/// - 8 `u32` scalars (32 bytes): `enabled`, `levels`, `window`, `atlas_slots`, `texel_m`, `bias`,
///   `atlas_side`, `_pad`
/// - `MAX_LEVELS / 2` `vec4<i32>` (`6 * 16 = 96` bytes): `page_origins` (2 levels per `vec4`)
/// - `MAX_LEVELS / 2` `vec4<f32>` (`6 * 16 = 96` bytes): `origin_render_xz` (2 levels per `vec4`)
///
/// Total = `224` bytes (56 `u32`s, 16-byte aligned).
pub const HEADER_WORDS: usize = 56;
pub const HEADER_BYTES: usize = HEADER_WORDS * 4;

/// Packs the GPU RVT header into 56 `u32` words matching `RvtGpuParams` in `shaders/rvt.wesl`.
#[must_use]
pub fn pack_header(
    enabled: bool,
    cache: &RvtCache,
    world_origin_abs_xz: DVec2,
) -> [u32; HEADER_WORDS] {
    let mut w = [0u32; HEADER_WORDS];
    w[0] = u32::from(enabled);
    w[1] = MAX_LEVELS;
    w[2] = WINDOW;
    w[3] = ATLAS_SLOTS;
    w[4] = cache.finest_texel().to_bits();
    w[5] = cache.stats().bias.to_bits();
    #[allow(clippy::cast_precision_loss)]
    {
        w[6] = (ATLAS_SIDE as f32).to_bits();
    }
    w[7] = 0;

    let origins = cache.origins();
    for pair in 0..(MAX_LEVELS as usize / 2) {
        let base = 8 + pair * 4;
        let a = origins[pair * 2];
        let b = origins[pair * 2 + 1];
        w[base] = a.x.cast_unsigned();
        w[base + 1] = a.y.cast_unsigned();
        w[base + 2] = b.x.cast_unsigned();
        w[base + 3] = b.y.cast_unsigned();
    }

    let render_origins = cache.origin_render_xz(world_origin_abs_xz);
    for pair in 0..(MAX_LEVELS as usize / 2) {
        let base = 32 + pair * 4;
        let a = render_origins[pair * 2];
        let b = render_origins[pair * 2 + 1];
        w[base] = a.x.to_bits();
        w[base + 1] = a.y.to_bits();
        w[base + 2] = b.x.to_bits();
        w[base + 3] = b.y.to_bits();
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_and_atlas_geometry_satisfies_wgpu_alignment() {
        assert_eq!((ATLAS_SLOTS, LAYER_SLOTS), (15, 225));
        assert_eq!(ROW_BYTES % 256, 0, "COPY_BYTES_PER_ROW_ALIGNMENT");
        assert_eq!(SCRATCH_BLOCKS, 272, "matches compress.wesl SIDE");
        assert_eq!(slot_origin(0), [0, 0, 0]);
        assert_eq!(slot_origin(16), [136, 136, 0]);
        assert_eq!(slot_origin(LAYER_SLOTS), [0, 0, 1]);
        assert!((0..900).all(|s| {
            let [x, y, _] = slot_origin(s);
            x + SLOT <= ATLAS_SIDE && y + SLOT <= ATLAS_SIDE
        }));
        let compressed = AtlasSize::for_budget(ATLAS_BUDGET_MIB, true);
        let raw = AtlasSize::for_budget(ATLAS_BUDGET_MIB, false);
        assert!(compressed.slots() > raw.slots());
        assert!(compressed.bytes() <= u64::from(ATLAS_BUDGET_MIB) << 20);
    }

    #[test]
    fn lru_allocation_eviction_and_mip_fallback_chain() {
        // 13 slots: enough for one full 12-level ancestor chain plus 1 extra leaf.
        let mut cache = RvtCache::new(13, FINEST_TEXEL_M);
        cache.follow(DVec2::ZERO);

        let a = Page::new(0, IVec2::new(1, 2));
        cache.begin_frame();
        cache.ask_page(a);
        let planned = cache.plan(16, DVec2::ZERO);
        assert_eq!(planned.len(), MAX_LEVELS as usize, "all 12 ancestors placed coarse-first");
        assert_eq!(planned.first().unwrap().page.level, MAX_LEVELS - 1);
        assert_eq!(planned.last().unwrap().page, a);
        assert!(cache.is_resident(a));

        // Asking for `b` while `a` was just seen pins `a` until HOLD_FULL frames elapse.
        // Wait: b shares coarse ancestors with a! So b only needs a few fine pages.
        let mut cache2 = RvtCache::new(MAX_LEVELS + 1, FINEST_TEXEL_M);
        cache2.follow(DVec2::ZERO);
        let p0 = Page::new(0, IVec2::new(0, 0));
        let p1 = Page::new(0, IVec2::new(1, 0)); // same parent (level 1, 0, 0)
        let p2 = Page::new(0, IVec2::new(0, 1)); // same parent (level 1, 0, 0)
        cache2.begin_frame();
        cache2.ask_page(p0);
        cache2.ask_page(p1);
        let drawn = cache2.plan(32, DVec2::ZERO);
        assert_eq!(drawn.len(), (MAX_LEVELS + 1) as usize);
        assert!(cache2.is_resident(p0) && cache2.is_resident(p1));
        // Lookup fallback on non-resident `p2` resolves cleanly to its parent at level 1!
        let (fb_page, _) = cache2.lookup_fallback(p2).expect("fallback to level 1");
        assert_eq!(fb_page, Page::new(1, IVec2::ZERO));

        // Hold `p1` and ask for `p2` for HOLD_FULL + 1 frames so `p0` becomes evictable.
        for _ in 0..=HOLD_FULL {
            cache2.begin_frame();
            cache2.ask_page(p1);
            cache2.ask_page(p2);
            let _ = cache2.plan(4, DVec2::ZERO);
        }
        assert!(cache2.is_resident(p2), "evicted LRU p0 to install p2");
        assert!(!cache2.is_resident(p0), "p0 was evicted");
        assert!(cache2.is_resident(Page::new(1, IVec2::ZERO)), "parent stays pinned");
    }

    #[test]
    fn region_invalidation_only_marks_overlapping_pages_stale() {
        let mut cache = RvtCache::new(256, FINEST_TEXEL_M);
        cache.follow(DVec2::ZERO);
        let near = Page::new(0, IVec2::new(0, 0)); // [0..0.64 m]
        let far = Page::new(0, IVec2::new(20, 20)); // [12.8..13.44 m]
        cache.begin_frame();
        cache.ask_page(near);
        cache.ask_page(far);
        let _ = cache.plan(64, DVec2::ZERO);
        assert!(cache.is_resident(near) && cache.is_resident(far));

        // Invalidate a box overlapping only `near` (not `far`).
        cache.begin_frame();
        cache.ask_page(near);
        cache.ask_page(far);
        cache.invalidate_rect(DVec2::new(0.1, 0.1), DVec2::new(0.3, 0.3));
        let near_idx = cache.index_of(near).unwrap() as usize;
        let far_idx = cache.index_of(far).unwrap() as usize;
        assert_ne!(cache.table()[near_idx] & OLD, 0, "near marked OLD");
        assert_eq!(cache.table()[far_idx] & OLD, 0, "far untouched");

        // Next plan redraws `near` (and its overlapping ancestors) in place and clears OLD.
        let redrawn = cache.plan(64, DVec2::ZERO);
        assert!(redrawn.iter().any(|p| p.page == near));
        assert!(!redrawn.iter().any(|p| p.page == far));
        assert_eq!(cache.table()[near_idx] & OLD, 0, "OLD cleared after redraw");
    }

    #[test]
    fn floating_origin_shift_evicts_zero_pages_and_keeps_uvs_exact() {
        let mut cache = RvtCache::new(256, FINEST_TEXEL_M);
        let origin_before = DVec2::new(1024.0, -512.0);
        let eye_render_before = DVec2::new(15.5, -22.25);
        let eye_abs = origin_before + eye_render_before;

        cache.follow(eye_abs);
        cache.begin_frame();
        cache.ask_fallback_ring(eye_abs, true);
        let initial = cache.plan(64, origin_before);
        assert!(!initial.is_empty());
        let resident_before = cache.stats().resident;
        let _ = cache.take_changes();
        let render_before = cache.origin_render_xz(origin_before);

        // Simulate a 256 m big_space floating-origin rebase: world origin shifts (+256, -256),
        // render-space positions shift (-256, +256), absolute world position is unchanged!
        let shift = DVec2::new(256.0, -256.0);
        let origin_after = origin_before + shift;
        let eye_render_after = eye_render_before - shift;
        assert_eq!(origin_after + eye_render_after, eye_abs);

        cache.follow(origin_after + eye_render_after);
        assert_eq!(cache.stats().evicted, 0, "zero pages evicted on floating-origin shift");
        assert_eq!(cache.stats().resident, resident_before);
        assert_eq!(
            cache.take_changes(),
            TableChanges::Ranges(Vec::new()),
            "zero page-table writes needed on floating-origin shift"
        );

        // Check shader UV invariance for a sample point at every mip level:
        // `(xz_after - render_after[l]) == (xz_before - render_before[l])`.
        let render_after = cache.origin_render_xz(origin_after);
        let pt_render_before = Vec2::new(42.3, -17.8);
        let pt_render_after = pt_render_before - shift.as_vec2();
        for l in 0..MAX_LEVELS as usize {
            let rel_before = pt_render_before - render_before[l];
            let rel_after = pt_render_after - render_after[l];
            assert!(
                (rel_before - rel_after).length() < 1e-4,
                "level {l}: rel_before={rel_before:?}, rel_after={rel_after:?}"
            );
        }
    }

    #[test]
    fn request_word_round_trips_around_any_origin() {
        let mut cache = RvtCache::new(64, FINEST_TEXEL_M);
        for eye in [DVec2::ZERO, DVec2::new(-50_000.0, 32_100.0), DVec2::new(12_345.6, -98_765.4)] {
            cache.follow(eye);
            for l in 0..MAX_LEVELS {
                let origin = cache.origins()[l as usize];
                for offset in [IVec2::ZERO, IVec2::new(64, 64), IVec2::new(127, 13)] {
                    let page = Page::new(l, origin + offset);
                    let word = encode_request_word(page);
                    assert_eq!(decode_request_word(word, cache.origins()), Some(page));
                }
            }
            assert_eq!(decode_request_word(15 << 28, cache.origins()), None);
        }
    }
}
