//! A made-up scene file in a level: what it draws, what holds a body up, its lamps, and what the renderer is given of each.

use bevy_mesh::{Indices, PrimitiveTopology};
use bevy_ecs::system::RunSystemOnce;
use bevy_light::NotShadowCaster;
use ol_controller::ProbeQuery;
use ol_physics_bevy::Physics;

use super::*;

/// A floor with a picture (JPEG, no normals), and a flat lamp and a ball over it, 3 m up.
fn made_up() -> Vec<u8> {
    let tile = include_bytes!("scene_file_tile.jpg");
    let mut bin: Vec<u8> = Vec::new();
    // A square of 2 m facing up, its picture places, and two triangle lists: facing up, facing down.
    let square = [-1.0f32, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    bin.extend(square.iter().chain(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]).flat_map(|v| v.to_le_bytes()));
    bin.extend([0u16, 2, 1, 0, 3, 2, 0, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()));
    bin.extend(tile);
    bin.resize(bin.len().next_multiple_of(4), 0);
    let mut json = r#"{
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
        "extensionsUsed": ["KHR_lights_punctual"], "extensions": {"KHR_lights_punctual": {"lights": [{"type": "directional", "intensity": 1}]}},
        "nodes": [
            {"name": "floor", "mesh": 0, "scale": [5, 1, 5]},
            {"name": "flat", "mesh": 1, "translation": [2, 3, 0], "scale": [0.5, 1, 0.5], "extras": {"light": "rect"}},
            {"name": "ball", "mesh": 1, "translation": [-2, 3, 0], "scale": [0.1, 1, 0.1], "extras": {"light": "sphere"}},
            {"name": "eye", "camera": 0, "translation": [0, 1.7, 4]},
            {"name": "far", "extensions": {"KHR_lights_punctual": {"light": 0}}}
        ],
        "cameras": [{"type": "perspective", "perspective": {"yfov": 1, "znear": 0.1}}],
        "meshes": [
            {"name": "ground", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]},
            {"name": "glass", "primitives": [{"attributes": {"POSITION": 0}, "indices": 3, "material": 1}]}
        ],
        "materials": [
            {"name": "tiles", "doubleSided": true, "normalTexture": {"index": 0}, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.3}},
            {"name": "glow", "emissiveFactor": [1, 0.5, 0.25], "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1]}}
        ],
        "textures": [{"source": 0}], "images": [{"bufferView": 3, "mimeType": "image/jpeg"}],
        "buffers": [{"byteLength": BYTES}],
        "bufferViews": [{"buffer": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 32}, {"buffer": 0, "byteOffset": 80, "byteLength": 24}, {"buffer": 0, "byteOffset": 104, "byteLength": TILE}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, 0, -1], "max": [1, 0, 1]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": 2, "byteOffset": 12, "componentType": 5123, "count": 6, "type": "SCALAR"}
        ]
    }"#
    .replace("BYTES", &bin.len().to_string())
    .replace("TILE", &tile.len().to_string())
    .into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');
    let len = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
    [b"glTF".as_slice(), &2u32.to_le_bytes(), &len(28 + json.len() + bin.len()), &len(json.len()), b"JSON", &json, &len(bin.len()), b"BIN\0", &bin].concat()
}

const LEVEL: &str = r#"(name: "made-up", cameras: [(name: "all", eye: (5.0, 5.0, 5.0), target: (0.0, 0.0, 0.0))],
    scene_files: [(name: "room", file: "rooms/one.glb", at: (100.0, 0.0, 0.0), yaw: 90.0, units: Radiometric, get: Some("sh fetch-it.sh"))])"#;

fn level() -> Level {
    Level::parse(LEVEL).expect("a level of a scene file alone")
}

/// The level's scene standing in a world with everything drawing takes.
fn stood() -> (World, PlacedScene, WorldspaceId) {
    let mut app = App::new();
    crate::place::add(&mut app);
    app.init_resource::<Physics>().init_resource::<Assets<Mesh>>().init_resource::<Assets<StandardMaterial>>().init_resource::<Assets<Image>>();
    let loaded = load(&mut level(), &|_| Some(made_up())).expect("reads");
    let ws = WorldspaceId::new("made/up");
    let at = ws.clone();
    let mut world = std::mem::take(app.world_mut());
    let placed = world.run_system_once(move |mut host: LevelHost| host.place_scene(&loaded[0], &at)).expect("stands");
    (world, placed, ws)
}

#[test]
fn a_missing_file_is_one_line_that_says_how_to_get_it() {
    let error = load(&mut level(), &|_| None).unwrap_err();
    assert!(!error.contains('\n') && error.contains("rooms/one.glb") && error.contains("sh fetch-it.sh"), "{error}");
}

#[test]
fn the_files_cameras_join_the_levels_turned_with_it() {
    let mut level = level();
    load(&mut level, &|path| (path == "rooms/one.glb").then(made_up)).expect("reads");
    let eye = &level.cameras[1];
    assert_eq!((level.cameras.len(), eye.name.as_str()), (2, "eye"));
    assert!(eye.eye.distance(Vec3::new(104.0, 1.7, 0.0)) < 1e-4 && (eye.target - eye.eye).distance(Vec3::NEG_X) < 1e-4, "{eye:?}");
}

/// Every mesh has the one layout the ray tracer builds from, and casts; only a lamp's own glass is no light of the probes.
#[test]
fn every_mesh_is_in_the_ray_tracing_scene_and_casts_shadows() {
    let (mut world, placed, _) = stood();
    assert_eq!((placed.meshes.len(), placed.lamps.len(), placed.bodies, placed.triangles), (3, 2, 3, 6));
    let mut drawn = world.query_filtered::<(&Name, &Mesh3d, &MeshMaterial3d<StandardMaterial>, Has<NotShadowCaster>, Has<GiSkipEmissive>), With<LevelObject>>();
    let (meshes, materials) = (world.resource::<Assets<Mesh>>(), world.resource::<Assets<StandardMaterial>>());
    for (name, mesh, material, silent, skipped) in drawn.iter(&world) {
        let mesh = meshes.get(&mesh.0).expect("made");
        let layout: Vec<_> = mesh.attributes().map(|(a, _)| a.id).collect();
        assert_eq!(layout, [Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_TANGENT.id], "{name}");
        assert!(mesh.enable_raytracing && mesh.primitive_topology() == PrimitiveTopology::TriangleList && matches!(mesh.indices(), Some(Indices::U32(_))), "{name}");
        assert!(!silent, "{name} casts");
        let glows = materials.get(&material.0).expect("made").emissive != LinearRgba::BLACK;
        assert_eq!(skipped, glows, "{name}: only the lamps glow here, and both are lamps");
    }
}

#[test]
fn a_surface_brings_its_maps_and_its_picture_its_mips() {
    let (mut world, _, _) = stood();
    let floor = world.query::<(&Name, &MeshMaterial3d<StandardMaterial>)>().iter(&world).find(|(n, _)| n.as_str() == "ground#0").expect("the floor").1.0.clone();
    let floor = world.resource::<Assets<StandardMaterial>>().get(&floor).expect("made").clone();
    assert!(floor.double_sided && floor.cull_mode.is_none() && floor.perceptual_roughness.to_bits() == 0.3f32.to_bits());
    let picture = |h: &Option<Handle<Image>>| world.resource::<Assets<Image>>().get(h.as_ref().expect("a map")).expect("made").clone();
    let (colour, bumps) = (picture(&floor.base_color_texture), picture(&floor.normal_map_texture));
    assert_eq!((colour.texture_descriptor.format, bumps.texture_descriptor.format), (TextureFormat::Rgba8UnormSrgb, TextureFormat::Rgba8Unorm));
    assert_eq!((colour.width(), colour.height(), colour.texture_descriptor.mip_level_count), (8, 4, 4));
    let data = colour.data.expect("texels");
    assert_eq!(data.len(), (8 * 4 + 4 * 2 + 2 + 1) * 4);
    assert!(data.as_chunks::<4>().0.iter().all(|t| t[0].abs_diff(200) < 6 && t[1].abs_diff(100) < 6 && t[3] == 255), "one colour all the way down");
}

/// A flat lamp of 1 m2 and radiance 1 W: 683 cd straight down; the ball by its disc. Both from where they hang.
#[test]
fn lamps_shine_as_strong_as_what_is_drawn() {
    let (mut world, _, _) = stood();
    let (spot, at) = world.query::<(&SpotLight, &bevy_transform::components::Transform)>().single(&world).expect("one flat lamp");
    let candela = spot.intensity / (4.0 * std::f32::consts::PI);
    assert!((candela - 683.0).abs() < 0.1 && spot.shadow_maps_enabled && at.forward().distance(Vec3::NEG_Y) < 1e-5, "{candela}");
    // In all: the cone's light over the hemisphere is the pi of a cosine's.
    let (inner, outer) = (spot.inner_angle.cos(), spot.outer_angle.cos());
    assert!(((1.0 - inner) + (inner - outer) / 3.0 - 0.5).abs() < 0.002);
    let (ball, fixture) = world.query::<(&PointLight, &LampFixture)>().single(&world).expect("one ball");
    let candela = ball.intensity / (4.0 * std::f32::consts::PI);
    assert!((candela - 683.0 * std::f32::consts::PI * 0.01).abs() < 0.1 && (ball.radius - 0.1).abs() < 1e-6, "{candela}");
    assert!(world.get::<GiSkipEmissive>(fixture.0).is_some(), "its own glass is out of its shadow");
}

#[test]
fn the_floor_holds_a_foot() {
    let (mut world, _, ws) = stood();
    let mut physics = world.resource_mut::<Physics>();
    let floor = physics.world_mut(&ws).expect("bodies");
    floor.refresh_queries();
    let from = WorldPos::from_f64(glam::DVec3::new(100.0, 1.0, 4.0));
    let down = floor.probe(Layer::STATIC).cast(&ProbeQuery::ray(from, Vec3::NEG_Y, 5.0)).map(|(_, hit)| hit.distance);
    assert!(down.is_some_and(|d| (d - 1.0).abs() < 1e-3), "{down:?}");
}

/// The file's directional light is what the level says, and no lamp of ours either way: the sky is the host's.
#[test]
fn a_moon_in_the_file_never_aims_the_sun() {
    let far = |text: &str| {
        let loaded = load(&mut Level::parse(text).expect("parses"), &|_| Some(made_up())).expect("reads").remove(0);
        (loaded.to_sun(), loaded.to_moon())
    };
    // Shining along -z, turned with the scene by a quarter to the left: from +x.
    let (sun, moon) = far(LEVEL);
    assert!(sun.is_some_and(|v| v.distance(Vec3::X) < 1e-5) && moon.is_none(), "{sun:?} {moon:?}");
    let (sun, moon) = far(&LEVEL.replace("units: Radiometric", "units: Radiometric, far_light: Moon"));
    assert!(sun.is_none() && moon.is_some_and(|v| v.distance(Vec3::X) < 1e-5), "{sun:?} {moon:?}");
    let (mut world, _, _) = stood();
    assert_eq!(world.query::<&bevy_light::DirectionalLight>().iter(&world).count(), 0);
}

#[test]
fn a_sky_turns_its_sun_over_the_files() {
    // Ours due south, theirs due east: a quarter turn back.
    assert!((turn_of_sky(Vec3::new(0.0, 0.5, 1.0), Vec3::new(1.0, 0.5, 0.0)) - 270.0).abs() < 1e-3);
}
