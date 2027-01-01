//! Spatial-hash world-space radiance cache for `gi.gather`'s second-bounce hits
//! (`docs/specs/gi-final-gather.md`), adapted from vendored Bevy Solari's world cache
//! (`bevy_solari/src/realtime/world_cache_*.wesl`, MIT/Apache-2.0).

use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_math::{DVec3, IVec3, Vec3};
use bevy_render::diagnostic::{DiagnosticsRecorder, RecordDiagnostics};
use bevy_render::render_resource::binding_types::{storage_buffer_sized, uniform_buffer_sized};
use bevy_render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor, BufferUsages,
    CachedComputePipelineId, CommandEncoder, ComputePassDescriptor, ComputePipelineDescriptor, PipelineCache, ShaderStages,
};
use bevy_render::renderer::{RenderDevice, RenderQueue};
use bevy_solari::scene::RaytracingSceneBindings;

use crate::render::GiPipeline;

/// Prefix-sum compaction workgroups (`WORLD_CACHE_SIZE / 1024`).
// tunables: const (compaction workgroup count)
pub(crate) const WORLD_CACHE_BLOCKS: u32 = 256;
/// Entries in the spatial hash table (`2^18`).
// tunables: const (hash table capacity)
pub(crate) const WORLD_CACHE_SIZE: u64 = (WORLD_CACHE_BLOCKS as u64) * 1024;
/// Per-cell storage bytes in `WorldCache` (checksum 4 + life 4 + radiance 16 + geom 32 + delta 4 + `new_rad` 16 + a 4 + idx 4).
// tunables: const (struct layout)
const WORLD_CACHE_ENTRY_SIZE: u64 = 84;
/// Size of `WorldCache::b` (`WORLD_CACHE_BLOCKS * 4`).
// tunables: const (struct layout)
const WORLD_CACHE_B_SIZE: u64 = (WORLD_CACHE_BLOCKS as u64) * 4;
/// Total GPU buffer size for `WorldCache` (~21.0 MiB, 16-byte aligned).
// tunables: const (struct layout)
pub(crate) const WORLD_CACHE_BUFFER_SIZE: u64 = (WORLD_CACHE_SIZE * WORLD_CACHE_ENTRY_SIZE + WORLD_CACHE_B_SIZE + 4).next_multiple_of(16);
/// `WorldCacheUniforms` in `world_cache_types.wesl` (5 x vec4 = 80 bytes).
// tunables: const (uniform layout)
const WC_UNIFORM_BYTES: u64 = 80;
/// `ol_coords::GRID_CELL` (256 m floating-origin cell edge, exact `0.25 * 2^10`).
// tunables: const (world coordinate grid edge, mirrors ol_coords::GRID_CELL)
const GRID_CELL_M: f64 = 256.0;
/// Base spatial-hash cell size at LOD 0 (`2^-2` m, so `GRID_CELL_M / BASE_CELL_SIZE = 1024`).
// tunables: const (power-of-two cell size for exact big_space rebase invariance)
const BASE_CELL_SIZE_M: f32 = 0.25;
/// Distance scale at which world-cache LOD doubles (Solari default).
// tunables: const (Solari world cache LOD scale)
const LOD_SCALE_M: f32 = 15.0;
/// Maximum temporal samples blended per active cell (raised from 32 to 64 for calmer white bounce).
// tunables: const (world cache temporal ceiling)
const MAX_TEMPORAL_SAMPLES: f32 = 64.0;
/// Maximum multi-bounce ray distance traced by `sample_gi` (Solari default).
// tunables: const (Solari world cache GI ray reach)
const MAX_GI_RAY_DISTANCE_M: f32 = 50.0;
/// Soft upper limit on active cells shaded per frame (Solari default).
// tunables: const (Solari world cache update budget)
const CELL_UPDATES_SOFT_TARGET: f32 = 40000.0;

pub(crate) struct WorldCachePipelines {
    pub(crate) query_layout: BindGroupLayoutDescriptor,
    compact_layout: BindGroupLayoutDescriptor,
    decay: CachedComputePipelineId,
    compact_single_block: CachedComputePipelineId,
    compact_blocks: CachedComputePipelineId,
    compact_write: CachedComputePipelineId,
    sample_gi: CachedComputePipelineId,
    blend: CachedComputePipelineId,
}

impl WorldCachePipelines {
    pub(crate) fn new(
        cache: &PipelineCache,
        scene: &RaytracingSceneBindings,
        probes: &GiPipeline,
        assets: &AssetServer,
    ) -> Self {
        let compute = ShaderStages::COMPUTE;
        let query_layout = BindGroupLayoutDescriptor::new(
            "gi_world_cache_query",
            &BindGroupLayoutEntries::sequential(
                compute,
                (
                    storage_buffer_sized(false, None),
                    uniform_buffer_sized(false, std::num::NonZeroU64::new(WC_UNIFORM_BYTES)),
                ),
            ),
        );
        let compact_layout = BindGroupLayoutDescriptor::new(
            "gi_world_cache_compact",
            &BindGroupLayoutEntries::sequential(
                compute,
                (
                    storage_buffer_sized(false, None),
                    uniform_buffer_sized(false, std::num::NonZeroU64::new(WC_UNIFORM_BYTES)),
                    storage_buffer_sized(false, None),
                ),
            ),
        );
        let compact_shader = load_embedded_asset!(assets, "world_cache_compact.wesl");
        let update_shader = load_embedded_asset!(assets, "world_cache_update.wesl");
        let compact_pipe = |label: &'static str, entry: &'static str| {
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(label.into()),
                layout: vec![compact_layout.clone()],
                shader: compact_shader.clone(),
                entry_point: Some(entry.into()),
                ..ComputePipelineDescriptor::default()
            })
        };
        let update_pipe = |label: &'static str, entry: &'static str| {
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(label.into()),
                layout: vec![scene.bind_group_layout.clone(), probes.layout.clone(), query_layout.clone()],
                shader: update_shader.clone(),
                entry_point: Some(entry.into()),
                ..ComputePipelineDescriptor::default()
            })
        };
        Self {
            decay: compact_pipe("gi_wc_decay", "decay_world_cache"),
            compact_single_block: compact_pipe("gi_wc_compact_single_block", "compact_world_cache_single_block"),
            compact_blocks: compact_pipe("gi_wc_compact_blocks", "compact_world_cache_blocks"),
            compact_write: compact_pipe("gi_wc_compact_write", "compact_world_cache_write_active_cells"),
            sample_gi: update_pipe("gi_wc_sample_gi", "sample_gi"),
            blend: update_pipe("gi_wc_blend", "blend_new_samples"),
            query_layout,
            compact_layout,
        }
    }

    pub(crate) fn ready(&self, cache: &PipelineCache) -> bool {
        [
            self.decay,
            self.compact_single_block,
            self.compact_blocks,
            self.compact_write,
            self.sample_gi,
            self.blend,
        ]
        .iter()
        .all(|p| cache.get_compute_pipeline(*p).is_some())
    }
}

/// Per-view GPU storage for the spatial-hash world cache (allocated only while gather is active).
pub(crate) struct WorldCacheBuffers {
    pub(crate) buffer: Buffer,
    pub(crate) dispatch: Buffer,
    pub(crate) uniform: Buffer,
    pub(crate) was_enabled: bool,
}

impl WorldCacheBuffers {
    pub(crate) fn new(device: &RenderDevice) -> Self {
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("gi_world_cache"),
            size: WORLD_CACHE_BUFFER_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dispatch = device.create_buffer(&BufferDescriptor {
            label: Some("gi_world_cache_dispatch"),
            size: 12,
            usage: BufferUsages::INDIRECT | BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("gi_world_cache_uniform"),
            size: WC_UNIFORM_BYTES,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buffer, dispatch, uniform, was_enabled: false }
    }

    pub(crate) fn write_uniform(
        &self,
        queue: &RenderQueue,
        camera_render: Vec3,
        origin_shift: Vec3,
        world_origin: DVec3,
        frame: u32,
        reset: bool,
    ) {
        #[allow(clippy::cast_possible_truncation)]
        let cell_i32 = |v: f64| (v / GRID_CELL_M).round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let origin_cell = IVec3::new(cell_i32(world_origin.x), cell_i32(world_origin.y), cell_i32(world_origin.z));
        let bytes = pack_uniforms(camera_render, origin_shift, origin_cell, frame, reset);
        queue.write_buffer(&self.uniform, 0, &bytes);
    }

    pub(crate) fn query_bind_group(
        &self,
        device: &RenderDevice,
        cache: &PipelineCache,
        pipelines: &WorldCachePipelines,
    ) -> BindGroup {
        device.create_bind_group(
            "gi_world_cache_query",
            &cache.get_bind_group_layout(&pipelines.query_layout),
            &BindGroupEntries::sequential((self.buffer.as_entire_binding(), self.uniform.as_entire_binding())),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_update(
        &self,
        encoder: &mut CommandEncoder,
        diagnostics: Option<&DiagnosticsRecorder>,
        pipelines: &WorldCachePipelines,
        cache: &PipelineCache,
        device: &RenderDevice,
        scene_group: &BindGroup,
        probe_group: &BindGroup,
        query_group: &BindGroup,
        clear: bool,
    ) {
        if clear {
            encoder.clear_buffer(&self.buffer, 0, None);
            encoder.clear_buffer(&self.dispatch, 0, None);
            return;
        }
        let (
            Some(decay),
            Some(compact_single),
            Some(compact_blocks),
            Some(compact_write),
            Some(sample_indirect),
            Some(blend),
        ) = (
            cache.get_compute_pipeline(pipelines.decay),
            cache.get_compute_pipeline(pipelines.compact_single_block),
            cache.get_compute_pipeline(pipelines.compact_blocks),
            cache.get_compute_pipeline(pipelines.compact_write),
            cache.get_compute_pipeline(pipelines.sample_gi),
            cache.get_compute_pipeline(pipelines.blend),
        )
        else {
            return;
        };
        let compact_group = device.create_bind_group(
            "gi_world_cache_compact",
            &cache.get_bind_group_layout(&pipelines.compact_layout),
            &BindGroupEntries::sequential((
                self.buffer.as_entire_binding(),
                self.uniform.as_entire_binding(),
                self.dispatch.as_entire_binding(),
            )),
        );
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("gi/world_cache"),
            timestamp_writes: None,
        });
        let span = diagnostics.pass_span(&mut pass, "gi/world_cache");
        pass.set_bind_group(0, &compact_group, &[]);
        pass.set_pipeline(decay);
        pass.dispatch_workgroups(WORLD_CACHE_BLOCKS, 1, 1);
        pass.set_pipeline(compact_single);
        pass.dispatch_workgroups(WORLD_CACHE_BLOCKS, 1, 1);
        pass.set_pipeline(compact_blocks);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(compact_write);
        pass.dispatch_workgroups(WORLD_CACHE_BLOCKS, 1, 1);

        pass.set_bind_group(0, scene_group, &[]);
        pass.set_bind_group(1, probe_group, &[]);
        pass.set_bind_group(2, query_group, &[]);
        pass.set_pipeline(sample_indirect);
        pass.dispatch_workgroups_indirect(&self.dispatch, 0);
        pass.set_pipeline(blend);
        pass.dispatch_workgroups_indirect(&self.dispatch, 0);
        span.end(&mut pass);
    }
}

fn pack_uniforms(camera_render: Vec3, origin_shift: Vec3, origin_cell: IVec3, frame: u32, reset: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(usize::try_from(WC_UNIFORM_BYTES).unwrap_or(80));
    for v in [camera_render.x, camera_render.y, camera_render.z, LOD_SCALE_M] {
        bytes.extend(v.to_le_bytes());
    }
    for v in [origin_shift.x, origin_shift.y, origin_shift.z, BASE_CELL_SIZE_M] {
        bytes.extend(v.to_le_bytes());
    }
    for v in [origin_cell.x, origin_cell.y, origin_cell.z, 0] {
        bytes.extend(v.to_le_bytes());
    }
    for v in [MAX_TEMPORAL_SAMPLES, MAX_GI_RAY_DISTANCE_M, CELL_UPDATES_SOFT_TARGET, 0.0] {
        bytes.extend(v.to_le_bytes());
    }
    for v in [frame.wrapping_mul(5_782_582), u32::from(reset), 0, 0] {
        bytes.extend(v.to_le_bytes());
    }
    debug_assert_eq!(bytes.len() as u64, WC_UNIFORM_BYTES);
    bytes
}
