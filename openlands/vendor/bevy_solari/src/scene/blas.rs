use super::{extract::StandardMaterialAssets, RaytracingMesh3d};
use alloc::collections::VecDeque;
use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Query, Res, ResMut},
};
use bevy_material::AlphaMode;
use bevy_mesh::{Indices, Mesh};
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    diagnostic::{DiagnosticsRecorder, RecordDiagnostics},
    mesh::{
        allocator::{MeshAllocator, MeshBufferSlice},
        RenderMesh,
    },
    render_asset::ExtractedAssets,
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
};

/// Whether a mesh's BLAS triangles are flagged opaque or non-opaque (for alpha-masked materials).
///
/// openlands patch (Renzora 0568699 / Bevy #25996): separate opaque and non-opaque BLAS builds per
/// mesh so opaque meshes keep hardware-opaque fast trace while alpha-masked foliage/lattices enter
/// the shader candidate alpha-test loop without forking `bevy_mesh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlasOpacity {
    /// `AccelerationStructureGeometryFlags::OPAQUE`: hardware commits hits without candidate tests.
    Opaque,
    /// `AccelerationStructureGeometryFlags::empty()`: hardware invokes shader alpha testing.
    NonOpaque,
}

impl BlasOpacity {
    pub(crate) fn from_material(material: &StandardMaterial) -> Self {
        match material.alpha_mode {
            AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage => Self::NonOpaque,
            _ => Self::Opaque,
        }
    }

    fn geometry_flags(self) -> AccelerationStructureGeometryFlags {
        match self {
            Self::Opaque => AccelerationStructureGeometryFlags::OPAQUE,
            Self::NonOpaque => AccelerationStructureGeometryFlags::empty(),
        }
    }
}

/// Cache key for [`BlasManager`]: one mesh can hold both an opaque and a non-opaque BLAS when
/// shared across opaque and alpha-masked materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlasKey {
    /// The mesh asset id.
    pub mesh: AssetId<Mesh>,
    /// Whether this BLAS was built with `OPAQUE` or non-opaque geometry flags.
    pub opacity: BlasOpacity,
}

/// After compacting this many vertices worth of meshes per frame, no further BLAS will be compacted.
/// Lower this number to distribute the work across more frames.
const MAX_COMPACTION_VERTICES_PER_FRAME: u32 = 400_000;

/// Under the `wgpu_hal` build path, we need to manage BLAS lifetimes ourselves.
/// Since solari keeps both current and previous frame TLAS's around, only after
/// two TLAS builds since we marked it for deletion is it safe to delete a BLAS.
const TLAS_BUILDS_BEFORE_DELETION_ALLOWED: usize = 2;

/// openlands patch (own, lighting-v2 Stage 3b): per-frame BLAS build budget so streaming
/// exterior cells never hitch the frame by building hundreds of BLASes at once.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlasBuildBudget {
    /// Maximum number of BLAS builds submitted per frame (always builds at least 1 if queued).
    pub max_meshes_per_frame: usize,
    /// Soft vertex cap per frame after the first mesh in the batch.
    pub max_vertices_per_frame: u32,
}

impl Default for BlasBuildBudget {
    fn default() -> Self {
        Self {
            max_meshes_per_frame: 16,
            max_vertices_per_frame: 120_000,
        }
    }
}

#[derive(Resource, Default)]
pub struct BlasManager {
    blas: HashMap<BlasKey, Blas>,
    /// Raytracing-compatible meshes currently resident so non-opaque BLASes can be queued on demand.
    compatible_meshes: HashSet<AssetId<Mesh>>,
    compaction_queue: VecDeque<(BlasKey, u32, bool)>,
    /// openlands patch (own, lighting-v2 Stage 3b): FIFO queue of compatible meshes awaiting BLAS build.
    pending_builds: VecDeque<BlasKey>,
    pending_set: HashSet<BlasKey>,
    changed: Vec<BlasKey>,
    /// BLAS that are pending deletion, one batch per TLAS build. The back batch collects
    /// retirements since the last build, and every batch ahead of it has one more build to wait
    /// out.
    pending_deletions: VecDeque<Vec<Blas>>,
}

impl BlasManager {
    pub fn get(&self, key: &BlasKey) -> Option<&Blas> {
        self.blas.get(key)
    }

    pub fn device_address(&self, key: &BlasKey) -> Option<u64> {
        self.blas.get(key)?.handle()
    }

    pub fn changed_meshes(&self) -> &[BlasKey] {
        &self.changed
    }

    /// Number of ray-tracing compatible meshes queued for budgeted BLAS builds.
    pub fn pending_build_count(&self) -> usize {
        self.pending_set.len()
    }

    pub fn note_tlas_build(&mut self) {
        if !self.pending_deletions.is_empty() {
            self.pending_deletions.push_back(Vec::new());
        }
    }

    fn enqueue_build(&mut self, key: BlasKey) {
        if self.pending_set.insert(key) {
            self.pending_builds.push_back(key);
        }
    }

    fn cancel_build(&mut self, key: &BlasKey) {
        self.pending_set.remove(key);
    }

    /// Pops up to `budget` queued BLAS keys whose vertex counts are provided by `vertex_count`.
    /// Always pops at least one available mesh so a single large mesh never stalls the queue.
    fn take_budgeted_builds<F>(
        &mut self,
        budget: BlasBuildBudget,
        mut vertex_count: F,
    ) -> Vec<BlasKey>
    where
        F: FnMut(&AssetId<Mesh>) -> Option<u32>,
    {
        let max_meshes = budget.max_meshes_per_frame.max(1);
        let mut selected = Vec::new();
        let mut vertices = 0u32;
        while selected.len() < max_meshes {
            let Some(key) = self.pending_builds.front().copied() else {
                break;
            };
            if !self.pending_set.contains(&key) {
                self.pending_builds.pop_front();
                continue;
            }
            let Some(verts) = vertex_count(&key.mesh) else {
                // Mesh was unloaded or is no longer allocated in `MeshAllocator`: drop it.
                self.pending_builds.pop_front();
                self.pending_set.remove(&key);
                continue;
            };
            if !selected.is_empty()
                && vertices.saturating_add(verts) > budget.max_vertices_per_frame
            {
                break;
            }
            self.pending_builds.pop_front();
            self.pending_set.remove(&key);
            selected.push(key);
            vertices = vertices.saturating_add(verts);
        }
        selected
    }

    fn insert(&mut self, key: BlasKey, blas: Blas) {
        if let Some(old) = self.blas.insert(key, blas) {
            self.retire(old);
        }

        self.changed.push(key);
    }

    fn remove_key(&mut self, key: BlasKey) {
        self.cancel_build(&key);
        if let Some(removed) = self.blas.remove(&key) {
            self.retire(removed);
            self.changed.push(key);
        }
    }

    fn remove_mesh(&mut self, mesh: AssetId<Mesh>) {
        self.compatible_meshes.remove(&mesh);
        self.remove_key(BlasKey {
            mesh,
            opacity: BlasOpacity::Opaque,
        });
        self.remove_key(BlasKey {
            mesh,
            opacity: BlasOpacity::NonOpaque,
        });
    }

    fn retire(&mut self, blas: Blas) {
        match self.pending_deletions.back_mut() {
            Some(batch) => batch.push(blas),
            None => self.pending_deletions.push_back(vec![blas]),
        }
    }
}

pub fn prepare_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    budget: Res<BlasBuildBudget>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    instances: Query<(&RaytracingMesh3d, &MeshMaterial3d<StandardMaterial>)>,
    material_assets: Res<StandardMaterialAssets>,
    mesh_allocator: Res<MeshAllocator>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut diagnostics: Option<ResMut<DiagnosticsRecorder>>,
) {
    blas_manager.changed.clear();

    // Delete BLAS for deleted or modified meshes
    for asset_id in extracted_meshes
        .removed
        .iter()
        .chain(extracted_meshes.modified.iter())
    {
        blas_manager.remove_mesh(*asset_id);
    }

    // Queue newly extracted raytracing-compatible meshes instead of building all in one frame.
    for (asset_id, mesh) in &extracted_meshes.extracted {
        if is_mesh_raytracing_compatible(mesh) {
            blas_manager.compatible_meshes.insert(*asset_id);
            blas_manager.enqueue_build(BlasKey {
                mesh: *asset_id,
                opacity: BlasOpacity::Opaque,
            });
        }
    }

    // Queue non-opaque BLAS builds on demand for any instance using an alpha-masked material.
    for (mesh, material) in &instances {
        let mesh_id = mesh.id();
        if !blas_manager.compatible_meshes.contains(&mesh_id) {
            continue;
        }
        let Some(mat) = material_assets.get(&material.id()) else {
            continue;
        };
        let opacity = BlasOpacity::from_material(mat);
        if opacity == BlasOpacity::NonOpaque {
            let key = BlasKey {
                mesh: mesh_id,
                opacity,
            };
            if blas_manager.get(&key).is_none() {
                blas_manager.enqueue_build(key);
            }
        }
    }

    let selected = blas_manager.take_budgeted_builds(*budget, |asset_id| {
        let v = mesh_allocator.mesh_vertex_slice(asset_id)?;
        let _i = mesh_allocator.mesh_index_slice(asset_id)?;
        Some(v.range.len() as u32)
    });

    if selected.is_empty() {
        return;
    }

    // Allocate new BLAS for the budgeted batch
    let blas_resources = selected
        .into_iter()
        .filter_map(|key| {
            let vertex_slice = mesh_allocator.mesh_vertex_slice(&key.mesh)?;
            let index_slice = mesh_allocator.mesh_index_slice(&key.mesh)?;

            let (blas, blas_size) =
                allocate_blas(&vertex_slice, &index_slice, &key, &render_device);

            blas_manager.insert(key, blas);
            blas_manager
                .compaction_queue
                .push_back((key, blas_size.vertex_count, false));

            Some((key, vertex_slice, index_slice, blas_size))
        })
        .collect::<Vec<_>>();

    if blas_resources.is_empty() {
        return;
    }

    // Build geometry into each BLAS
    let build_entries = blas_resources
        .iter()
        .map(|(key, vertex_slice, index_slice, blas_size)| {
            let geometry = BlasTriangleGeometry {
                size: blas_size,
                vertex_buffer: vertex_slice.buffer,
                first_vertex: vertex_slice.range.start,
                vertex_stride: 48,
                index_buffer: Some(index_slice.buffer),
                first_index: Some(index_slice.range.start),
                transform_buffer: None,
                transform_buffer_offset: None,
            };
            BlasBuildEntry {
                blas: &blas_manager.blas[key],
                geometry: BlasGeometries::TriangleGeometries(vec![geometry]),
            }
        })
        .collect::<Vec<_>>();

    let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("blas_build_command_encoder"),
    });
    let time_span = diagnostics
        .as_mut()
        .map(|diagnostics| diagnostics.time_span(&mut command_encoder, "blas_build"));
    command_encoder.build_acceleration_structures(&build_entries, &[]);
    if let Some(time_span) = time_span {
        time_span.end(&mut command_encoder);
    }
    render_queue.submit([command_encoder.finish()]);
}

pub fn compact_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    let queue_size = blas_manager.compaction_queue.len();
    let mut meshes_processed = 0;
    let mut vertices_compacted = 0;

    while !blas_manager.compaction_queue.is_empty()
        && vertices_compacted < MAX_COMPACTION_VERTICES_PER_FRAME
        && meshes_processed < queue_size
    {
        meshes_processed += 1;

        let (key, vertex_count, compaction_started) =
            blas_manager.compaction_queue.pop_front().unwrap();

        let Some(blas) = blas_manager.get(&key) else {
            continue;
        };

        if !compaction_started {
            blas.prepare_compaction_async(|_| {});
        }

        if blas.ready_for_compaction() {
            let compacted_blas = render_queue.compact_blas(blas);
            blas_manager.insert(key, compacted_blas);

            vertices_compacted += vertex_count;
            continue;
        }

        // BLAS not ready for compaction, put back in queue
        blas_manager
            .compaction_queue
            .push_back((key, vertex_count, true));
    }
}

pub fn delete_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    if blas_manager.pending_deletions.len() <= TLAS_BUILDS_BEFORE_DELETION_ALLOWED {
        return;
    }

    if let Some(deletable) = blas_manager
        .pending_deletions
        .pop_front()
        .filter(|b| !b.is_empty())
    {
        render_queue.on_submitted_work_done(move || drop(deletable));
    }
}

fn allocate_blas(
    vertex_slice: &MeshBufferSlice,
    index_slice: &MeshBufferSlice,
    key: &BlasKey,
    render_device: &RenderDevice,
) -> (Blas, BlasTriangleGeometrySizeDescriptor) {
    let blas_size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: Mesh::ATTRIBUTE_POSITION.format,
        vertex_count: vertex_slice.range.len() as u32,
        index_format: Some(IndexFormat::Uint32),
        index_count: Some(index_slice.range.len() as u32),
        flags: key.opacity.geometry_flags(),
    };

    // TODO: If we ever introduce BLAS refits, we need to be aware of the TLAS double-buffer
    // to avoid invalidating the previous frame TLAS
    let blas = render_device.wgpu_device().create_blas(
        &CreateBlasDescriptor {
            label: Some(&key.mesh.to_string()),
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE
                | AccelerationStructureFlags::ALLOW_COMPACTION,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![blas_size.clone()],
        },
    );

    (blas, blas_size)
}

fn is_mesh_raytracing_compatible(mesh: &Mesh) -> bool {
    let triangle_list = mesh.primitive_topology() == PrimitiveTopology::TriangleList;
    let vertex_attributes = mesh
        .attributes()
        .map(|(attribute, _)| (attribute.id, attribute.format))
        .eq([
            (Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_POSITION.format),
            (Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_NORMAL.format),
            (Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_UV_0.format),
            (Mesh::ATTRIBUTE_TANGENT.id, Mesh::ATTRIBUTE_TANGENT.format),
        ]);
    let indexed_32 = matches!(mesh.indices(), Some(Indices::U32(..)));
    mesh.enable_raytracing && triangle_list && vertex_attributes && indexed_32
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::uuid::Uuid;

    fn id(n: u128) -> AssetId<Mesh> {
        AssetId::Uuid {
            uuid: Uuid::from_u128(n + 1),
        }
    }

    fn opaque(n: u128) -> BlasKey {
        BlasKey {
            mesh: id(n),
            opacity: BlasOpacity::Opaque,
        }
    }

    fn non_opaque(n: u128) -> BlasKey {
        BlasKey {
            mesh: id(n),
            opacity: BlasOpacity::NonOpaque,
        }
    }

    #[test]
    fn blas_budget_caps_meshes_and_vertices_per_frame() {
        let mut mgr = BlasManager::default();
        for i in 0..10 {
            mgr.enqueue_build(opaque(i));
        }
        // Deduping an already queued mesh does not duplicate it.
        mgr.enqueue_build(opaque(0));
        assert_eq!(mgr.pending_build_count(), 10);

        // Cancel mesh 1 (including both opaque and non-opaque entries) before its turn.
        mgr.enqueue_build(non_opaque(1));
        assert_eq!(mgr.pending_build_count(), 11);
        mgr.remove_mesh(id(1));
        assert_eq!(mgr.pending_build_count(), 9);

        let budget = BlasBuildBudget {
            max_meshes_per_frame: 3,
            max_vertices_per_frame: 2_500,
        };
        // Frame 1: 1000 + 1000 = 2000 <= 2500, 3rd would exceed 2500 -> takes 2 (id 0, id 2).
        let b1 = mgr.take_budgeted_builds(budget, |_| Some(1_000));
        assert_eq!(b1, vec![opaque(0), opaque(2)]);
        assert_eq!(mgr.pending_build_count(), 7);

        // Giant mesh (5000 > 2500) still makes forward progress as the first mesh of its batch.
        let b2 = mgr.take_budgeted_builds(budget, |m| {
            if *m == id(3) {
                Some(5_000)
            } else {
                Some(1_000)
            }
        });
        assert_eq!(b2, vec![opaque(3)]);
        assert_eq!(mgr.pending_build_count(), 6);

        // Unloaded mesh (None) is dropped cleanly without counting against the budget.
        let b3 = mgr.take_budgeted_builds(budget, |m| if *m == id(4) { None } else { Some(500) });
        assert_eq!(b3, vec![opaque(5), opaque(6), opaque(7)]);
        assert_eq!(mgr.pending_build_count(), 2);
    }
}
