//! A disk that refuses a tile of the finest ground once.

use glam::{DVec3, UVec2};
use ol_bake::{Inputs, Store};
use ol_coords::WorldPos;
use ol_terrain::{Diagonal, SourceTile, SourceTileId, SourceTileInfo, Triangulation};
use ol_world::Fingerprint;

use super::*;

const SIDE_M: f32 = 128.0;

/// One flat square of land.
struct Flat;

impl TerrainSource for Flat {
    fn tiles(&self, _: &WorldspaceId, out: &mut dyn FnMut(SourceTileInfo)) {
        let min = WorldPos::from_f64(DVec3::ZERO);
        out(SourceTileInfo { id: SourceTileId(0), fingerprint: Fingerprint([1; 32]), min, max: min.offset(Vec3::new(SIDE_M, 0.0, SIDE_M)) });
    }

    fn read(&self, _: &WorldspaceId, _: SourceTileId) -> Option<SourceTile> {
        let origin = WorldPos::from_f64(DVec3::ZERO);
        let surface = Triangulation::Fixed(Diagonal::Main);
        Some(SourceTile { origin, spacing: SIDE_M / 4.0, size: UVec2::splat(5), heights: vec![7.0; 25], surface, layers: None, tint: None })
    }
}

/// Every record is there, no file is.
struct Records;

impl Inputs for Records {
    fn file_fingerprint(&self, _: &str) -> Result<Option<Digest>, BakeError> {
        Ok(None)
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, BakeError> {
        Err(BakeError::Other(path.to_owned()))
    }
    fn record_fingerprint(&self, _: &str, id: &str) -> Result<Option<Digest>, BakeError> {
        Ok(Some(Digest::of(id.as_bytes())))
    }
}

#[test]
fn a_tile_the_disk_refused_at_first_is_told_though_it_is_there_in_the_end() {
    let (dir, sound) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let db = RecordDb::default();
    let bake = |store: &Store, between: &dyn Fn()| {
        let mut baker = Baker::new(store.clone(), Arc::new(Records));
        let land = Land::bake(&mut baker, &db, Arc::new(Flat), Arc::new(MwLayers::new(&db, &ol_vfs::VfsBuilder::default().build())), &[]);
        between();
        let mut report = ExteriorReport::default();
        land.bake_ground(&baker, &LayerCap::preset(None), &mut report);
        land.told(&mut report);
        let tiles: Vec<_> = report.failures.into_iter().filter(|(k, _)| k.step == ol_terrain::bake::TILE_STEP).collect();
        (baker.manifest(), tiles)
    };
    let (good, failed) = bake(&Store::open(sound.path()).unwrap(), &|| ());
    assert!(failed.is_empty(), "{failed:?}");
    let (key, digest) = good.products.iter().find(|(k, _)| k.step == ol_terrain::bake::TILE_STEP).unwrap();

    // Where the folder of its object belongs lies a file, until the finest ground is made.
    let store = Store::open(dir.path()).unwrap();
    let folder = dir.path().join("objects").join(&digest.hex()[..2]);
    std::fs::create_dir_all(folder.parent().unwrap()).unwrap();
    let _ = std::fs::remove_dir(&folder);
    std::fs::write(&folder, "in the way").unwrap();
    let (made, failed) = bake(&store, &|| std::fs::remove_file(&folder).unwrap());
    assert_eq!(made.products.get(key), Some(digest), "the second try made it");
    assert!(failed.iter().any(|(k, e)| k == key && e.is_io()), "{failed:?}");
}
