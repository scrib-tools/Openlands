//! A glTF file read as a whole scene (`docs/specs/test-levels.md` "Scene files"): what [`GltfImporter`](crate::GltfImporter)
//! reads of it, a [`Model`], and what stands in the file beside the geometry: every map of its surfaces with the pictures
//! packed in the file, its lamps, its sun and its cameras.
//!
//! Lamps. `KHR_lights_punctual` knows no lamp with a size, so authors draw one: a node whose extras say
//! `{"light": "rect"}` (a flat lamp: its glowing triangles) or `{"light": "sphere"}` is a [`LightForm::Panel`] or a
//! [`LightForm::Ball`] whose strength follows from its surface's radiance and size. (The convention of
//! `surface-cascades`, `tools/scenes/scene_lib.py` at 73a3cf1.)
//!
//! Every strength is in the file's own units ([`SceneLight::strength`]); the host knows whether they are photometric.

use std::collections::HashMap;

use glam::{Affine3A, Mat3A, Mat4, Vec3};
use gltf::image::Source as ImageSource;
use gltf::khr_lights_punctual::Kind;

use crate::gltf_import::{buffers, parse_gltf, read_scene};
use crate::{ImportError, MeshData, Model};

/// Everything a scene of a file holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfScene {
    pub model: Model,
    /// Beside each of the model's materials.
    pub surfaces: Vec<Surface>,
    pub images: Vec<SceneImage>,
    pub lights: Vec<SceneLight>,
    pub cameras: Vec<SceneCamera>,
    /// The file's own words on who made it (`asset.copyright`).
    pub copyright: Option<String>,
}

/// What a surface is beside its [`crate::Material`]. The maps are numbers of [`GltfScene::images`].
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    pub base_color_map: Option<usize>,
    pub normal_map: Option<usize>,
    /// Roughness in green, metal in blue.
    pub metallic_roughness_map: Option<usize>,
    pub emissive_map: Option<usize>,
    pub metallic: f32,
    pub roughness: f32,
    /// How much of the usual shine of what is no metal it has, 0 to 1 (`KHR_materials_specular`).
    pub specular: f32,
    /// What it gives off, linear RGB radiance.
    pub radiance: [f32; 3],
}

impl Default for Surface {
    fn default() -> Self {
        Self { base_color_map: None, normal_map: None, metallic_roughness_map: None, emissive_map: None, metallic: 1.0, roughness: 1.0, specular: 1.0, radiance: [0.0; 3] }
    }
}

/// A picture as the file has it, still packed (JPEG, PNG).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneImage {
    Packed(Vec<u8>),
    /// Beside the file: the path from the file's folder.
    Beside(String),
}

/// A lamp or a sun.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLight {
    pub name: String,
    pub form: LightForm,
    pub at: Vec3,
    /// The way it shines (unit); a point's or a ball's says nothing.
    pub toward: Vec3,
    /// Linear RGB. A sun: what a face square to it gets (lux). The rest: the intensity along [`Self::toward`] (candela).
    pub strength: Vec3,
    /// The model's mesh nodes that are its glowing body.
    pub bodies: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightForm {
    Sun,
    Point,
    /// Half angles, radians.
    Spot { inner: f32, outer: f32 },
    Ball { radius: f32 },
    /// Flat, shining to one side, as bright from every angle.
    Panel { area: f32 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneCamera {
    pub name: String,
    pub eye: Vec3,
    /// The way it looks (unit).
    pub toward: Vec3,
}

/// Reads the scene named `scene` of a `.glb` (none: the file's default scene).
pub fn read(path: &str, bytes: &[u8], scene: Option<&str>) -> Result<GltfScene, ImportError> {
    read_named(path, bytes, scene).map_err(|message| ImportError { path: path.to_owned(), message })
}

fn read_named(path: &str, bytes: &[u8], scene: Option<&str>) -> Result<GltfScene, String> {
    let file = parse_gltf(bytes, ol_gltf::Part::Scenes)?;
    let picked = match scene {
        None => ol_gltf::first_scene(&file),
        Some(name) => Some(file.scenes().find(|s| s.name() == Some(name)).ok_or_else(|| {
            let there: Vec<_> = file.scenes().filter_map(|s| s.name().map(str::to_owned)).collect();
            format!("no scene {name:?} (there: {})", there.join(", "))
        })?),
    };
    let data = buffers(&file)?;
    let (model, nodes) = read_scene(path, &file, &data, picked)?;
    let mut surfaces: Vec<Surface> = file.materials().map(|m| surface(&m)).collect();
    surfaces.push(Surface::default()); // the model's trailing default material
    let images = file.images().map(|i| image(&i, &data)).collect::<Result<_, _>>()?;
    let mut out = GltfScene { model, surfaces, images, copyright: file.document.as_json().asset.copyright.clone(), ..GltfScene::default() };
    let world = out.model.node_transforms();
    for node in file.nodes() {
        let Some(&index) = nodes.get(&node.index()) else { continue };
        let index = index as usize;
        let (name, at) = (node.name().unwrap_or_default().to_owned(), &world[index]);
        let toward = at.transform_vector3(Vec3::NEG_Z).normalize_or(Vec3::NEG_Y);
        if node.camera().is_some() {
            out.cameras.push(SceneCamera { name: name.clone(), eye: at.translation.into(), toward });
        }
        if let Some(light) = node.light() {
            let form = match light.kind() {
                Kind::Directional => LightForm::Sun,
                Kind::Point => LightForm::Point,
                Kind::Spot { inner_cone_angle: inner, outer_cone_angle: outer } => LightForm::Spot { inner, outer },
            };
            let strength = Vec3::from(light.color()) * light.intensity();
            out.lights.push(SceneLight { name: name.clone(), form, at: at.translation.into(), toward, strength, bodies: Vec::new() });
        }
        if let Some(lamp) = drawn_lamp(&node) {
            let light = lamp_light(name, lamp, index, &out, &world);
            out.lights.extend(light);
        }
    }
    Ok(out)
}

fn surface(m: &gltf::Material<'_>) -> Surface {
    let pbr = m.pbr_metallic_roughness();
    let map = |t: gltf::Texture<'_>| t.source().index();
    let strength = m.emissive_strength().unwrap_or(1.0);
    Surface {
        base_color_map: pbr.base_color_texture().map(|t| map(t.texture())),
        normal_map: m.normal_texture().map(|t| map(t.texture())),
        metallic_roughness_map: pbr.metallic_roughness_texture().map(|t| map(t.texture())),
        emissive_map: m.emissive_texture().map(|t| map(t.texture())),
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        specular: m.specular().map_or(1.0, |s| s.specular_factor()),
        radiance: m.emissive_factor().map(|c| c * strength),
    }
}

fn image(image: &gltf::Image<'_>, data: &[&[u8]]) -> Result<SceneImage, String> {
    match image.source() {
        ImageSource::View { view, .. } => {
            let bytes = data.get(view.buffer().index()).and_then(|b| b.get(view.offset()..view.offset().checked_add(view.length())?));
            bytes.map(|b| SceneImage::Packed(b.to_vec())).ok_or_else(|| format!("image {} reaches past the end of its data", image.index()))
        }
        ImageSource::Uri { uri, .. } if uri.starts_with("data:") => Err(format!("image {} is written into the text: ship a .glb instead", image.index())),
        ImageSource::Uri { uri, .. } => Ok(SceneImage::Beside(uri.replace("%20", " "))),
    }
}

/// A lamp that is drawn as geometry (module docs).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Drawn {
    Flat,
    Ball,
}

fn drawn_lamp(node: &gltf::Node<'_>) -> Option<Drawn> {
    let extras: gltf::json::Value = gltf::json::deserialize::from_str(node.extras().as_ref()?.get()).ok()?;
    match extras.get("light")?.as_str()? {
        "rect" => Some(Drawn::Flat),
        "sphere" => Some(Drawn::Ball),
        _ => None,
    }
}

/// The light of the lamp drawn at the model's node `index`; none for one that does not glow.
fn lamp_light(name: String, drawn: Drawn, index: usize, scene: &GltfScene, world: &[Affine3A]) -> Option<SceneLight> {
    let radiance = |mesh: &MeshData| Vec3::from(scene.surfaces[mesh.material as usize].radiance);
    let mut bodies = Vec::new();
    // Over its glowing triangles: the area, the area as seen from each axis, the middle and what it gives off, both by area.
    let (mut area, mut faces, mut middle, mut gives) = (0.0f32, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for (i, node) in scene.model.nodes.iter().enumerate().filter(|(_, n)| n.parent.is_some_and(|p| p as usize == index)) {
        let Some(mesh) = node.mesh.map(|m| &scene.model.meshes[m as usize]).filter(|m| radiance(m).max_element() > 0.0) else { continue };
        bodies.push(i);
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|v| world[i].transform_point3(Vec3::from(mesh.positions[v as usize])));
            let face = (b - a).cross(c - a) * 0.5;
            let size = face.length();
            area += size;
            faces += face;
            middle += (a + b + c) / 3.0 * size;
            gives += radiance(mesh) * size;
            low = low.min(a).min(b).min(c);
            high = high.max(a).max(b).max(c);
        }
    }
    if area <= 0.0 {
        return None;
    }
    let shine = gives / area;
    let (form, at, toward, seen) = match drawn {
        Drawn::Flat => (LightForm::Panel { area: faces.length() }, middle / area, faces.normalize_or_zero(), faces.length()),
        Drawn::Ball => {
            let radius = (high - low).max_element() * 0.5;
            (LightForm::Ball { radius }, (low + high) * 0.5, Vec3::NEG_Y, std::f32::consts::PI * radius * radius)
        }
    };
    // A flat lamp that glows on both sides has no side to shine to.
    (seen > 1e-3 * area).then(|| SceneLight { name, form, at, toward, strength: shine * seen, bodies })
}

/// A mesh of the scene as it stands, in the frame of its own: `at` puts it in the scene (no scale left in it).
#[derive(Clone, Debug, PartialEq)]
pub struct Standing {
    /// The model's node.
    pub node: usize,
    pub at: Affine3A,
    /// The same for every mesh that stands with the same shape: draw and collide with one copy.
    pub shape: ShapeKey,
}

/// A mesh of the model and the scale (and shear) it stands with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShapeKey {
    mesh: u32,
    turned: [u32; 9],
}

impl GltfScene {
    /// Every mesh where it stands; one that moves in the file, at its rest.
    pub fn standing(&self) -> Vec<Standing> {
        let world = self.model.node_transforms();
        let of = |(node, n): (usize, &crate::Node)| {
            let mesh = n.mesh?;
            // A skin's joints alone place it.
            let whole = if self.model.meshes[mesh as usize].skin.is_some() { Affine3A::IDENTITY } else { world[node] };
            let (_, turn, _) = whole.to_scale_rotation_translation();
            let left = Mat3A::from_quat(turn).transpose() * whole.matrix3;
            // Rounded to a millionth: the same mesh turned another way is the same shape.
            let turned = left.to_cols_array().map(|v| ((v * 1e6).round() / 1e6 + 0.0).to_bits());
            Some(Standing { node, at: Affine3A::from_rotation_translation(turn, whole.translation.into()), shape: ShapeKey { mesh, turned } })
        };
        self.model.nodes.iter().enumerate().filter_map(of).collect()
    }

    /// The triangles of a shape, a skin at rest.
    pub fn shape(&self, key: &ShapeKey) -> MeshData {
        let source = &self.model.meshes[key.mesh as usize];
        let mut out = MeshData { skin: None, skinned: false, morph_targets: Vec::new(), ..source.clone() };
        if let Some(skin) = &source.skin {
            let world = self.model.node_transforms();
            let joints: Vec<Mat4> = skin.joints.iter().map(|j| Mat4::from(world[j.node as usize]) * Mat4::from_cols_array(&j.inverse_bind)).collect();
            for (v, held) in skin.influences.iter().enumerate() {
                let whole: f32 = held.iter().map(|(_, w)| w).sum();
                if whole <= 0.0 {
                    continue;
                }
                let m = held.iter().fold(Mat4::ZERO, |m, (j, w)| m + joints[*j as usize] * (w / whole));
                out.positions[v] = m.transform_point3(out.positions[v].into()).into();
                if let Some(n) = out.normals.as_mut().and_then(|n| n.get_mut(v)) {
                    *n = m.transform_vector3((*n).into()).normalize_or(Vec3::Y).into();
                }
            }
        }
        let left = Mat3A::from_cols_array(&key.turned.map(f32::from_bits));
        if left != Mat3A::IDENTITY {
            let normal = left.inverse().transpose();
            out.positions.iter_mut().for_each(|p| *p = (left * Vec3::from(*p)).into());
            out.normals.iter_mut().flatten().for_each(|n| *n = (normal * Vec3::from(*n)).normalize_or(Vec3::Y).into());
            if left.determinant() < 0.0 {
                out.indices.as_chunks_mut::<3>().0.iter_mut().for_each(|t| t.swap(1, 2));
            }
        }
        out
    }

    /// The lamp (of [`Self::lights`]) that each glowing body belongs to, by node.
    pub fn bodies(&self) -> HashMap<usize, usize> {
        self.lights.iter().enumerate().flat_map(|(i, l)| l.bodies.iter().map(move |b| (*b, i))).collect()
    }
}

#[cfg(test)]
#[path = "gltf_scene_tests.rs"]
mod tests;
