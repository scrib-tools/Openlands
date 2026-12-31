//! A made-up file with one of each: two scenes, a flat lamp with a dull back, a ball lamp, a sun, a camera, maps.

use glam::Vec3;

use super::*;

/// A GLB of `json` and `bin`.
fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut json = json.as_bytes().to_vec();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut bin = bin.to_vec();
    bin.resize(bin.len().next_multiple_of(4), 0);
    let len = |n: usize| u32::try_from(n).unwrap().to_le_bytes();
    [b"glTF".as_slice(), &2u32.to_le_bytes(), &len(12 + 8 + json.len() + 8 + bin.len()), &len(json.len()), b"JSON", &json, &len(bin.len()), b"BIN\0", &bin].concat()
}

/// A square of 2 m facing down (accessors 0, 1) and four bytes of "picture" (view 2). `turned`: the half turn that lays a
/// node's -z along +x, for the camera and the sun.
fn made_up() -> Vec<u8> {
    let mut bin = Vec::new();
    for v in [-1.0f32, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0] {
        bin.extend(v.to_le_bytes());
    }
    for i in [0u16, 1, 2, 0, 2, 3] {
        bin.extend(i.to_le_bytes());
    }
    bin.extend([1, 2, 3, 4]);
    let json = r#"{
        "asset": {"version": "2.0", "copyright": "nobody"},
        "extensionsUsed": ["KHR_lights_punctual", "KHR_materials_emissive_strength", "KHR_materials_specular"],
        "extensionsRequired": ["KHR_lights_punctual"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"type": "directional", "color": [1, 0.5, 0.25], "intensity": 8}]}},
        "scene": 0,
        "scenes": [{"name": "day", "nodes": [0, 1, 2, 3, 4]}, {"name": "night", "nodes": [0]}],
        "nodes": [
            {"name": "lamp", "mesh": 0, "translation": [5, 3, 0], "scale": [0.5, 1, 0.5], "extras": {"light": "rect"}},
            {"name": "bulb", "mesh": 1, "translation": [0, 2, 0], "extras": {"light": "sphere"}},
            {"name": "sun", "rotation": [0, -0.70710678, 0, 0.70710678], "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"name": "eye", "camera": 0, "translation": [1, 1.7, 0], "rotation": [0, -0.70710678, 0, 0.70710678]},
            {"name": "mirrored", "mesh": 2, "translation": [0, 0, 9], "scale": [-2, 1, 1]}
        ],
        "cameras": [{"type": "perspective", "perspective": {"yfov": 1, "znear": 0.1}}],
        "meshes": [
            {"name": "plate", "primitives": [
                {"attributes": {"POSITION": 0}, "indices": 1, "material": 1},
                {"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
            {"name": "ball", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
            {"name": "floor", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 1}]}
        ],
        "materials": [
            {"name": "glow", "emissiveFactor": [1, 0.5, 0], "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 10}}},
            {"name": "brick", "normalTexture": {"index": 0}, "emissiveTexture": {"index": 0},
             "extensions": {"KHR_materials_specular": {"specularFactor": 0}},
             "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 0}, "roughnessFactor": 0.4, "metallicFactor": 0}}
        ],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 2, "mimeType": "image/png"}],
        "buffers": [{"byteLength": 64}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 12}, {"buffer": 0, "byteOffset": 60, "byteLength": 4}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, 0, -1], "max": [1, 0, 1]},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}
        ]
    }"#;
    glb(json, &bin)
}

#[test]
fn a_scene_brings_its_lamps_sun_cameras_and_maps() {
    let scene = read("made-up.glb", &made_up(), None).expect("reads");
    let light = |name: &str| scene.lights.iter().find(|l| l.name == name).unwrap_or_else(|| panic!("no light {name}"));
    assert_eq!(scene.lights.len(), 3);
    // 1 m2 of radiance (10, 5, 0), facing down; its dull half is no body of it.
    let lamp = light("lamp");
    assert_eq!((lamp.form, lamp.at, lamp.toward, lamp.strength), (LightForm::Panel { area: 1.0 }, Vec3::new(5.0, 3.0, 0.0), Vec3::NEG_Y, Vec3::new(10.0, 5.0, 0.0)));
    assert_eq!(lamp.bodies.len(), 1);
    let bulb = light("bulb");
    assert_eq!((bulb.form, bulb.at), (LightForm::Ball { radius: 1.0 }, Vec3::new(0.0, 2.0, 0.0)));
    assert!((bulb.strength.x - 10.0 * std::f32::consts::PI).abs() < 1e-3, "a disc of 1 m: {}", bulb.strength);
    let sun = light("sun");
    assert!(sun.form == LightForm::Sun && sun.toward.distance(Vec3::X) < 1e-5 && sun.strength == Vec3::new(8.0, 4.0, 2.0), "{sun:?}");
    assert_eq!(scene.cameras.len(), 1);
    assert!(scene.cameras[0].name == "eye" && scene.cameras[0].toward.distance(Vec3::X) < 1e-5);
    let brick = &scene.surfaces[1];
    assert_eq!([brick.base_color_map, brick.normal_map, brick.metallic_roughness_map, brick.emissive_map], [Some(0); 4]);
    assert_eq!((brick.roughness, brick.metallic, brick.specular), (0.4, 0.0, 0.0));
    assert_eq!(scene.images, [SceneImage::Packed(vec![1, 2, 3, 4])]);
    assert_eq!((scene.copyright.as_deref(), scene.surfaces.len()), (Some("nobody"), scene.model.materials.len()));
}

#[test]
fn another_scene_of_the_file_is_picked_by_its_name() {
    let night = read("made-up.glb", &made_up(), Some("night")).expect("reads");
    assert_eq!((night.lights.len(), night.cameras.len(), night.standing().len()), (1, 0, 2));
    let error = read("made-up.glb", &made_up(), Some("dusk")).unwrap_err().to_string();
    assert!(error.contains("dusk") && error.contains("day, night"), "{error}");
}

/// Where a mesh stands holds no scale (a body and a drawn mesh both take it as it is), and a mirrored one keeps its outside.
#[test]
fn a_scaled_and_a_mirrored_mesh_keep_their_place_and_their_outside() {
    let scene = read("made-up.glb", &made_up(), None).expect("reads");
    for s in scene.standing() {
        let mesh = scene.shape(&s.shape);
        let name = &scene.model.nodes[s.node].name;
        let half = mesh.positions.iter().map(|p| p[0].abs()).fold(0.0, f32::max);
        assert!((half - if name.starts_with("plate") { 0.5 } else if name.starts_with("floor") { 2.0 } else { 1.0 }).abs() < 1e-5, "{name}: {half}");
        let [a, b, c] = [0, 1, 2].map(|i| s.at.transform_point3(mesh.positions[mesh.indices[i] as usize].into()));
        assert!((b - a).cross(c - a).y < 0.0, "{name} still faces down");
        assert!((s.at.matrix3.determinant() - 1.0).abs() < 1e-5, "{name}: turned and moved, no more");
    }
}
