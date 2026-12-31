//! A level's scene files (`docs/specs/test-levels.md` "Scene files"): each glTF scene's meshes with their surfaces and
//! colliders, and its lamps, under the root of the level's worldspace; its cameras for the level's list, its sun for the
//! host's sky. Every mesh is a still object of the level like any other: the same vertex layout, so the ray tracer takes it.
//!
//! What moves in the file stands at its rest, a skinned body in its skin's first pose.
//!
//! Lamps. A ball is a point light of its size, with the shadow budget's shadow; its body is left out of that shadow. A flat
//! lamp is a spot light just before its glass, since only that casts shadows, shines to one side and is seen by the probes
//! (Bevy's `RectLight` casts none, so it would light the next room): [`FLAT_INNER_DEG`] and [`FLAT_OUTER_DEG`] give the
//! light of the real one straight ahead and in all. A lamp's glowing body keeps its look and gives the probes nothing, so
//! that it does not light twice; every other glowing surface is light for the probes alone.

use std::collections::HashMap;

use bevy_app::{App, Update};
use bevy_asset::{Assets, Handle, RenderAssetUsages};
use bevy_camera::visibility::{RenderLayers, Visibility};
use bevy_color::{Color, LinearRgba};
use bevy_ecs::prelude::*;
use bevy_image::{CompressedImageFormats, Image, ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor, ImageType};
use bevy_light::{PointLight, SpotLight};
use bevy_material::AlphaMode;
use bevy_math::Affine3A;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_render::render_resource::{Extent3d, Face, TextureDimension, TextureFormat};
use glam::{Quat, Vec3};
use ol_controller::{CollisionMesh, SurfaceId};
use ol_coords::{WorldPos, WorldTransform};
use ol_level::{CameraDef, FarLight, Level, SceneFile};
use ol_model::gltf_scene::{self, GltfScene, LightForm, SceneImage, SceneLight, ShapeKey, Surface};
use ol_model::MeshData;
use ol_physics::{BodyDesc, Layer, MeshShape, ShapeRef};
use ol_sky_bevy::{BudgetedShadow, GiSkipEmissive, LampFixture, LampShadowMobility, PointShadowBudget, ShadowReach};
use ol_tunables_bevy::Tunables;
use ol_world::WorldspaceId;
use ol_world_bevy::to_grid;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::place::{LevelHost, LevelObject};

/// A flat lamp's spot: full within this half angle, nothing past [`FLAT_OUTER_DEG`]. A flat surface shines with the cosine;
/// this cone has its intensity straight ahead and, by `(1 - cos inner) + (cos inner - cos outer) / 3 = 1/2`, all its light.
const FLAT_INNER_DEG: f32 = 48.5; // tunables: const (derived: the flux of a cosine emitter, see above)
/// As wide as one shadow map can look.
const FLAT_OUTER_DEG: f32 = 80.0; // tunables: const (derived, see `FLAT_INNER_DEG`)
/// A flat lamp's light stands this far before its glass, so that the glass is behind it.
const BEFORE_GLASS_M: f32 = 0.01; // tunables: const (geometry: clear of the lamp's own face)
/// A ball's own body ends within this many times its radius.
const PAST_BALL: f32 = 1.05; // tunables: const (geometry: clear of the lamp's own body)

/// A scene file, read.
#[derive(Clone, Debug)]
pub struct LoadedScene {
    pub def: SceneFile,
    pub scene: GltfScene,
    /// The pictures beside the file, by number, that were there.
    beside: HashMap<usize, Vec<u8>>,
}

/// Marks every mesh and lamp of a scene file.
#[derive(Component, Clone, Copy, Debug)]
pub struct SceneFilePart;

/// A flat lamp of a scene file: its shadow follows the lamp shadows' switch.
#[derive(Component, Clone, Copy, Debug)]
pub struct FlatLamp;

/// What a scene became.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlacedScene {
    pub meshes: Vec<Entity>,
    pub lamps: Vec<Entity>,
    pub bodies: usize,
    pub triangles: usize,
}

/// Reads the level's scene files with `read` (a path of the host's to its bytes) and adds their cameras to the level's. A
/// file that is not there, or does not read, is one line.
pub fn load(level: &mut Level, read: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Vec<LoadedScene>, String> {
    let mut loaded = Vec::new();
    for def in level.scene_files.clone() {
        let Some(bytes) = read(&def.file) else {
            let get = def.get.as_deref().map(|g| format!("; get it with: {g}")).unwrap_or_default();
            return Err(format!("level {}: the scene file {} is not there{get}", level.name, def.file));
        };
        let scene = gltf_scene::read(&def.file, &bytes, def.scene.as_deref()).map_err(|e| format!("level {}: {e}", level.name))?;
        let folder = def.file.rsplit_once('/').map_or("", |(d, _)| d);
        let beside = |(i, image): (usize, &SceneImage)| match image {
            SceneImage::Beside(path) => Some((i, read(&format!("{folder}/{path}"))?)),
            SceneImage::Packed(_) => None,
        };
        let beside = scene.images.iter().enumerate().filter_map(beside).collect();
        loaded.push(LoadedScene { def, scene, beside });
    }
    for scene in &loaded {
        for camera in scene.cameras() {
            // The level's own word on a name stands.
            if !level.cameras.iter().any(|c| c.name.eq_ignore_ascii_case(&camera.name)) {
                level.cameras.push(camera);
            }
        }
    }
    Ok(loaded)
}

impl LoadedScene {
    /// From the file's frame to the level's.
    fn frame(&self) -> Affine3A {
        Affine3A::from_rotation_translation(Quat::from_rotation_y(self.def.yaw.to_radians()), self.def.at)
    }

    /// The file's cameras in the level.
    pub fn cameras(&self) -> Vec<CameraDef> {
        let frame = self.frame();
        let of = |c: &gltf_scene::SceneCamera| {
            let eye = frame.transform_point3(c.eye);
            CameraDef { name: c.name.clone(), eye, target: eye + frame.transform_vector3(c.toward) }
        };
        self.scene.cameras.iter().map(of).collect()
    }

    /// The way to the file's sun (unit), none without one.
    pub fn to_sun(&self) -> Option<Vec3> {
        self.to_far(FarLight::Sun)
    }

    /// The way to the file's moon (unit), none without one.
    pub fn to_moon(&self) -> Option<Vec3> {
        self.to_far(FarLight::Moon)
    }

    fn to_far(&self, which: FarLight) -> Option<Vec3> {
        let light = self.scene.lights.iter().find(|l| l.form == LightForm::Sun && self.def.far_light == which)?;
        Some(-self.frame().transform_vector3(light.toward))
    }

    /// The picture `index`, unpacked, with its smaller copies; none (and a line) when it does not unpack.
    fn picture(&self, index: usize, colour: bool) -> Option<Image> {
        let bytes = match self.scene.images.get(index)? {
            SceneImage::Packed(bytes) => bytes,
            SceneImage::Beside(path) => self.beside.get(&index).or_else(|| {
                log::warn!("scene file {}: the picture {path} is not there", self.def.file);
                None
            })?,
        };
        unpack(bytes, colour).map_err(|e| log::warn!("scene file {}: picture {index}: {e}", self.def.file)).ok()
    }
}

/// Degrees clockwise seen from above from the way `ours` to the way `theirs`, on the ground: how far a sky turns to bring
/// its sun (or its moon) over the file's.
#[must_use]
pub fn turn_of_sky(ours: Vec3, theirs: Vec3) -> f32 {
    let heading = |v: Vec3| v.x.atan2(-v.z).to_degrees();
    (heading(theirs) - heading(ours)).rem_euclid(360.0)
}

/// `bytes` (JPEG, PNG) as a picture that repeats, with its mip chain.
fn unpack(bytes: &[u8], colour: bool) -> Result<Image, String> {
    let (width, height, rgba) = if bytes.starts_with(&[0xff, 0xd8]) {
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
        let mut jpeg = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        let rgba = jpeg.decode().map_err(|e| e.to_string())?;
        let (w, h) = jpeg.dimensions().ok_or("no size")?;
        (u32::try_from(w).map_err(|e| e.to_string())?, u32::try_from(h).map_err(|e| e.to_string())?, rgba)
    } else {
        let kind = ImageType::MimeType("image/png");
        let image = Image::from_buffer(bytes, kind, CompressedImageFormats::NONE, colour, ImageSampler::Default, RenderAssetUsages::all()).map_err(|e| e.to_string())?;
        let image = image.try_into_dynamic().map_err(|e| e.to_string())?.into_rgba8();
        (image.width(), image.height(), image.into_raw())
    };
    let (data, mips) = with_mips(width, height, rgba);
    let format = if colour { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm };
    // `Image::new` asserts one level's worth of data: fill the chain after.
    let size = Extent3d { width, height, depth_or_array_layers: 1 };
    let mut image = Image::new_uninit(size, TextureDimension::D2, format, RenderAssetUsages::RENDER_WORLD);
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = mips;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..ImageSamplerDescriptor::default()
    });
    Ok(image)
}

/// `rgba` and every half of it down to one texel, and how many that makes.
fn with_mips(mut width: u32, mut height: u32, rgba: Vec<u8>) -> (Vec<u8>, u32) {
    let (mut data, mut level, mut mips) = (rgba.clone(), rgba, 1);
    while width > 1 || height > 1 {
        let (w, h) = ((width / 2).max(1), (height / 2).max(1));
        let texel = |x: u32, y: u32, c: usize| u32::from(level[(y.min(height - 1) * width + x.min(width - 1)) as usize * 4 + c]);
        let mut next = Vec::with_capacity((w * h * 4) as usize);
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y * 2, x * 2))) {
            for c in 0..4 {
                let sum = texel(x, y, c) + texel(x + 1, y, c) + texel(x, y + 1, c) + texel(x + 1, y + 1, c);
                next.push(u8::try_from((sum + 2) / 4).unwrap_or(u8::MAX));
            }
        }
        data.extend(&next);
        (level, width, height) = (next, w, h);
        mips += 1;
    }
    (data, mips)
}

/// The surface as our renderer's, `nits` for each unit of its glow.
fn material(from: &ol_model::Material, surface: &Surface, nits: f32, mut map: impl FnMut(Option<usize>, bool) -> Option<Handle<Image>>) -> StandardMaterial {
    let [r, g, b, a] = from.base_color;
    let [er, eg, eb] = surface.radiance.map(|c| c * nits);
    StandardMaterial {
        base_color: Color::linear_rgba(r, g, b, a),
        base_color_texture: map(surface.base_color_map, true),
        normal_map_texture: map(surface.normal_map, false),
        metallic_roughness_texture: map(surface.metallic_roughness_map, false),
        metallic: surface.metallic,
        perceptual_roughness: surface.roughness,
        // Bevy's half is the 4 % of `KHR_materials_specular`'s whole.
        reflectance: 0.5 * surface.specular,
        emissive: LinearRgba::rgb(er, eg, eb),
        emissive_texture: map(surface.emissive_map, true),
        // Nits, through the camera's exposure like everything that is lit.
        emissive_exposure_weight: 1.0,
        double_sided: from.double_sided,
        cull_mode: (!from.double_sided).then_some(Face::Back),
        unlit: from.unlit,
        alpha_mode: match from.alpha {
            ol_model::AlphaMode::Opaque => AlphaMode::Opaque,
            ol_model::AlphaMode::Mask(cut) => AlphaMode::Mask(cut),
            ol_model::AlphaMode::Blend | ol_model::AlphaMode::Multiply => AlphaMode::Blend,
        },
        ..StandardMaterial::default()
    }
}

/// The mesh in the layout of a level's own objects; its own tangents where a normal map needs them.
fn drawn(data: &MeshData, bumpy: bool) -> Mesh {
    let count = data.positions.len();
    let mut data = data.clone();
    if data.normals.is_none() {
        // glTF: a mesh without normals is flat, each triangle its own.
        let split = |i: &u32| *i as usize;
        data.uvs = data.uvs.map(|uv| data.indices.iter().map(|i| uv[split(i)]).collect());
        data.positions = data.indices.iter().map(|i| data.positions[split(i)]).collect();
        data.indices = (0..u32::try_from(data.positions.len()).unwrap_or(u32::MAX)).collect();
        let flat = data.positions.as_chunks::<3>().0.iter().flat_map(|t| {
            let [a, b, c] = t.map(Vec3::from);
            [(b - a).cross(c - a).normalize_or(Vec3::Y).to_array(); 3]
        });
        data.normals = Some(flat.collect());
    }
    let mapped = data.uvs.is_some();
    let level = ol_level::MeshData {
        uvs: data.uvs.unwrap_or_else(|| vec![[0.0; 2]; data.positions.len().max(count)]),
        normals: data.normals.unwrap_or_default(),
        positions: data.positions,
        indices: data.indices,
    };
    let mesh = crate::place::render_mesh(&level);
    if bumpy && mapped {
        return mesh.clone().with_generated_tangents().unwrap_or(mesh);
    }
    mesh
}

impl LevelHost<'_, '_> {
    /// Stands `loaded` in the worldspace `ws`: meshes, colliders and lamps.
    pub fn place_scene(&mut self, loaded: &LoadedScene, ws: &WorldspaceId) -> PlacedScene {
        let entry = self.registry.ensure(&mut self.commands, ws);
        let (scene, frame, nits) = (&loaded.scene, loaded.frame(), loaded.def.units.scale());
        let mut out = PlacedScene::default();
        let mut paint = match (self.meshes.as_deref_mut(), self.materials.as_deref_mut(), self.images.as_deref_mut()) {
            (Some(meshes), Some(materials), Some(images)) => {
                let handles = surfaces(loaded, nits, materials, images);
                Some((meshes, handles, HashMap::<ShapeKey, Handle<Mesh>>::new()))
            }
            _ => None,
        };
        let mut shapes: HashMap<ShapeKey, (usize, Option<std::sync::Arc<MeshShape>>)> = HashMap::new();
        let glowing = scene.bodies();
        let mut fixtures: HashMap<usize, Entity> = HashMap::new();
        let mut fixed = Vec::new();
        for stands in scene.standing() {
            let node = &scene.model.nodes[stands.node];
            let (_, turn, place) = (frame * stands.at).to_scale_rotation_translation();
            let at = WorldPos::from_f64(place.as_dvec3());
            let (cell, transform) = to_grid(at);
            let mesh = node.mesh.map(|m| &scene.model.meshes[m as usize]);
            let surface = mesh.map_or(0, |m| m.material as usize);
            let lamp = glowing.get(&stands.node);
            let mut spawned = self.commands.spawn((
                Name::new(node.name.clone()),
                (LevelObject, SceneFilePart),
                cell,
                transform.with_rotation(turn),
                RenderLayers::layer(entry.layer),
                // It never moves: in the lamps' still shadows at once.
                LampShadowMobility::Static,
                ChildOf(entry.root),
            ));
            if lamp.is_some() {
                spawned.insert(GiSkipEmissive);
            }
            let (triangles, body) = shapes.entry(stands.shape).or_insert_with(|| {
                let data = scene.shape(&stands.shape);
                if let Some((meshes, _, made)) = &mut paint {
                    made.insert(stands.shape, meshes.add(drawn(&data, scene.surfaces[surface].normal_map.is_some())));
                }
                let triangles = data.indices.as_chunks::<3>().0.to_vec();
                let count = triangles.len();
                let solid = CollisionMesh { positions: data.positions, surfaces: vec![SurfaceId::DEFAULT; count], triangles };
                (count, self.physics.is_some().then(|| MeshShape::new(&solid)).flatten())
            });
            out.triangles += *triangles;
            if let Some((_, materials, made)) = &paint {
                spawned.insert((Mesh3d(made[&stands.shape].clone()), MeshMaterial3d(materials[surface].clone())));
            }
            let entity = spawned.id();
            if let (Some(physics), Some(shape)) = (self.physics.as_deref_mut(), body) {
                let pose = WorldTransform { pos: at, rotation: turn, scale: Vec3::ONE };
                fixed.push((ws.clone(), physics.insert(ws, &BodyDesc::fixed(pose, ShapeRef::Mesh(shape.clone()), Layer::STATIC))));
                out.bodies += 1;
            }
            if let Some(lamp) = lamp {
                fixtures.insert(*lamp, entity);
            }
            out.meshes.push(entity);
        }
        self.keep(fixed);
        for (i, light) in scene.lights.iter().enumerate().filter(|(_, l)| l.form != LightForm::Sun) {
            let place = frame.transform_point3(light.at);
            let toward = frame.transform_vector3(light.toward);
            let mut spawned = self.commands.spawn((Name::new(light.name.clone()), SceneFilePart, Visibility::Inherited, entry.layers().light(), ChildOf(entry.root)));
            stand_lamp(&mut spawned, light, (place, toward), nits, loaded.def.reach, fixtures.get(&i).copied());
            out.lamps.push(spawned.id());
        }
        out
    }
}

/// One material for each of the scene's surfaces; a picture is unpacked once for each way it is read.
fn surfaces(loaded: &LoadedScene, nits: f32, materials: &mut Assets<StandardMaterial>, images: &mut Assets<Image>) -> Vec<Handle<StandardMaterial>> {
    let mut pictures: HashMap<(usize, bool), Option<Handle<Image>>> = HashMap::new();
    let mut map = |index: Option<usize>, colour: bool| {
        let index = index?;
        pictures.entry((index, colour)).or_insert_with(|| loaded.picture(index, colour).map(|i| images.add(i))).clone()
    };
    let scene = &loaded.scene;
    scene.model.materials.iter().zip(&scene.surfaces).map(|(m, s)| materials.add(material(m, s, nits, &mut map))).collect()
}

/// The light of `light` at `place`, shining `toward`, on `lamp` (module docs, "Lamps").
fn stand_lamp(lamp: &mut EntityCommands, light: &SceneLight, (place, toward): (Vec3, Vec3), units: f32, reach: f32, body: Option<Entity>) {
    let candela = light.strength.max_element() * units;
    let tint = light.strength / light.strength.max_element().max(f32::MIN_POSITIVE);
    let color = Color::linear_rgb(tint.x, tint.y, tint.z);
    // Bevy takes the lumens of a light that shines all round, for a spot too.
    let intensity = candela * 4.0 * std::f32::consts::PI;
    let spot = |inner: f32, outer: f32| SpotLight { color, intensity, range: reach, inner_angle: inner, outer_angle: outer, shadow_maps_enabled: true, ..SpotLight::default() };
    let (place, turn) = if let LightForm::Panel { .. } = light.form { (place + toward * BEFORE_GLASS_M, toward) } else { (place, toward) };
    let (cell, transform) = to_grid(WorldPos::from_f64(place.as_dvec3()));
    let up = if turn.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
    lamp.insert((cell, transform.looking_to(turn, up)));
    match light.form {
        LightForm::Panel { .. } => {
            lamp.insert((spot(FLAT_INNER_DEG.to_radians(), FLAT_OUTER_DEG.to_radians()), FlatLamp));
        }
        LightForm::Spot { inner, outer } => {
            lamp.insert((spot(inner, outer), FlatLamp));
        }
        LightForm::Point | LightForm::Ball { .. } | LightForm::Sun => {
            let radius = if let LightForm::Ball { radius } = light.form { radius } else { 0.0 };
            let near = PointLight::default().shadow_map_near_z.max(radius * PAST_BALL);
            lamp.insert((
                PointLight { color, intensity, range: reach, radius, shadow_maps_enabled: false, shadow_map_near_z: near, ..PointLight::default() },
                BudgetedShadow::default(),
                ShadowReach { unshadowed: reach, shadowed: reach },
            ));
            if let Some(body) = body {
                lamp.insert(LampFixture(body));
            }
        }
    }
}

/// The flat lamps' shadows go on and off with the lamp shadows (`shadow.lamp.enabled`, `shadow.lamp.count`), which count
/// only the lights that shine all round.
fn flat_lamp_shadows(tunables: Option<Res<Tunables>>, budget: Option<Res<PointShadowBudget>>, mut lamps: Query<&mut SpotLight, With<FlatLamp>>) {
    let on = tunables.is_none_or(|t| t.0.id_of(&ol_sky_bevy::lamp_shadow_switch::ENABLED).map_or(true, |id| t.0.read(id)));
    let on = on && budget.is_none_or(|b| b.max > 0);
    for mut lamp in &mut lamps {
        if lamp.shadow_maps_enabled != on {
            lamp.shadow_maps_enabled = on;
        }
    }
}

/// What a level with scene files needs beside [`LevelHost::place_scene`].
pub fn add(app: &mut App) {
    app.add_systems(Update, flat_lamp_shadows);
}

#[cfg(test)]
#[path = "scene_file_tests.rs"]
mod tests;
