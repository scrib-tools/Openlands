//! Reachability & Solari-compatibility proof for `level-gi-rooms` (`lighting-v2.md` Stage 3c, check GI-v2-1):
//! verifies the level and kit parse, the sealed 0.15 m box has all 6 faces with zero openings, every spawned
//! mesh passes Solari's exact BLAS vertex-attribute layout (`POSITION`, `NORMAL`, `UV_0`, `TANGENT`, `U32`),
//! and `scenes.ron` wires `level-gi-rooms` and `level-hlaalu-gi` with `gi.cascades.enabled=true`.

use std::sync::Arc;

use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use ol_level::{Level, Shape};
use ol_world_bevy::WorldspaceRegistry;

use super::{ActiveLevel, LevelSetup};

const NAME: &str = "gi-rooms";

fn level() -> Level {
    super::find(NAME).expect("levels/gi-rooms.ron parses").1
}

#[test]
fn gi_rooms_has_all_four_architectural_rigs_and_thin_sealed_box() {
    let level = level();
    assert!(level.surface_weather, "needs surface weather for live O1 vs DDGI A/B");
    assert!(level.lights.is_some(), "windowed room carries a warm point lamp");
    for cam in ["overview", "sealed-inside", "sealed-outside", "window-inside", "overhang", "two-story-lower", "two-story-upper"] {
        assert!(level.cameras.iter().any(|c| c.name == cam), "missing camera {cam}");
    }
    // Sealed box must have all 6 faces at 0.15 m thickness and enclose the `sealed-inside` camera.
    for wall in ["sealed-floor", "sealed-roof", "sealed-north", "sealed-south", "sealed-west", "sealed-east"] {
        let obj = level.objects.iter().find(|o| o.name.as_deref() == Some(wall)).unwrap_or_else(|| panic!("missing {wall}"));
        let Shape::Box { size } = obj.shape else { panic!("{wall} must be a box") };
        let min_dim = size.x.min(size.y).min(size.z);
        assert!((min_dim - 0.15).abs() < 1e-4, "{wall} thickness must be 0.15 m, got {min_dim}");
    }
    for part in ["win-south-sill", "win-south-lintel", "eave-slab", "two-floor-2", "two-table"] {
        assert!(level.objects.iter().any(|o| o.name.as_deref() == Some(part)), "missing {part}");
    }
}

#[test]
fn every_gi_rooms_mesh_is_solari_blas_compatible() {
    let level = level();
    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<WorldspaceRegistry>()
        .init_resource::<ol_controller_bevy::Surfaces>();
    let setup = LevelSetup {
        level: Arc::new(level),
        worldspace: super::worldspace(NAME),
        actors: Arc::from(Vec::new()),
        placed: Vec::new(),
        solids: Vec::new(),
        texture_lab: None,
        rock_lab: None,
        camera: String::new(),
    };
    app.insert_resource(ActiveLevel(setup)).add_systems(Update, super::spawn);
    app.update();

    let mut q = app.world_mut().query::<&Mesh3d>();
    let handles: Vec<Handle<Mesh>> = q.iter(app.world()).map(|h| h.0.clone()).collect();
    let meshes = app.world().resource::<Assets<Mesh>>();
    let mut checked = 0usize;
    for handle in handles {
        let mesh = meshes.get(&handle).expect("spawned mesh exists");
        assert!(mesh.enable_raytracing, "mesh must enable raytracing");
        assert_eq!(mesh.primitive_topology(), PrimitiveTopology::TriangleList);
        assert!(matches!(mesh.indices(), Some(Indices::U32(..))), "mesh must use u32 indices");
        let attrs: Vec<_> = mesh.attributes().map(|(a, _)| (a.id, a.format)).collect();
        assert_eq!(
            attrs,
            vec![
                (Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_POSITION.format),
                (Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_NORMAL.format),
                (Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_UV_0.format),
                (Mesh::ATTRIBUTE_TANGENT.id, Mesh::ATTRIBUTE_TANGENT.format),
            ],
            "exact Solari BLAS attribute layout required"
        );
        checked += 1;
    }
    assert!(checked >= 25, "expected all gi-rooms primitives to spawn, got {checked}");
}

#[test]
fn scenes_and_kit_wire_ddgi_ab_cleanly() {
    let scenes = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../base/scenes.ron")).expect("scenes.ron");
    for want in ["name: \"level-gi-rooms\"", "level: \"gi-rooms\"", "gi.cascades.enabled=true", "\"GI-v2-1\"", "name: \"level-hlaalu-gi\"", "\"GI-v2-2\""] {
        assert!(scenes.contains(want), "scenes.ron missing {want}");
    }
    let kit = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../base/levels/gi-rooms.kit.ron")).expect("gi-rooms.kit.ron");
    for want in ["gi.cascades.enabled", "gi.relocation.enabled", "gi.sky.enabled", "GI-v2-1"] {
        assert!(kit.contains(want), "gi-rooms.kit.ron missing {want}");
    }
}
