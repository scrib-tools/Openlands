//! Local reflection probes: box-projected cubemaps for Forward+ clustered reflections
//! (`openlands/docs/specs/lighting-v2.md`).
//!
//! Ported from Oxide `crates/oxide_render/src/probes.rs` @ 0f3f098 (MIT/Apache-2.0), adapted to
//! Openlands's standard Bevy right-handed **Y-up, `-Z` forward** coordinate frame (no Z-up swizzle)
//! and `big_space` floating-origin render-space positions (`GlobalTransform`).
//!
//! Placing [`ReflectionProbe`] on an entity attaches Bevy's Forward+ clustered
//! `(LightProbe, ParallaxCorrection::Auto, GeneratedEnvironmentMapLight)` once a cubemap is loaded
//! or baked via [`BakeProbe`]. Inside interiors where `effective_sky_vis == 0`, vendored
//! `environment_map.wesl` tracks `view_sky_share` so local `LightProbe` reflections stay at full
//! intensity while the view's fallback outdoor sky map stays occluded.

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::path::PathBuf;

use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::{AssetServer, Assets, Handle, RenderAssetUsages};
use bevy_camera::{Camera, Camera3d, ClearColorConfig, Exposure, Hdr, ImageRenderTarget, PerspectiveProjection, Projection, RenderTarget};
use bevy_core_pipeline::tonemapping::Tonemapping;
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_light::{GeneratedEnvironmentMapLight, LightProbe, ParallaxCorrection};
use bevy_math::{Quat, Vec3};
use bevy_reflect::prelude::*;
use bevy_render::gpu_readback::{Readback, ReadbackComplete};
use bevy_render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor, TextureViewDimension,
};
use bevy_render::view::Msaa;
use bevy_transform::components::{GlobalTransform, Transform};
use ol_view_bevy::Offscreen;

/// Local box-projected reflection probe component.
///
/// The probe volume is a `1x1x1` unit cube scaled by [`Self::box_size`] (when non-zero, applied to
/// `Transform::scale`) or by the entity's `Transform::scale`.
#[derive(Component, Reflect, Clone, PartialEq, Debug)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(Transform)]
pub struct ReflectionProbe {
    /// Asset path or baked logical key of an `Rgba16Float` cubemap (`.ktx2`); empty disables the probe.
    pub cubemap: String,
    /// Optional box extents in metres (applied to `Transform::scale` when all components > 0).
    pub box_size: Vec3,
    /// Axis-wise interior falloff ratio in `[0, 1]` passed to [`LightProbe::falloff`].
    pub falloff: Vec3,
    /// Luminance scale in cd/m² (matches [`GeneratedEnvironmentMapLight::intensity`]).
    pub intensity: f32,
    /// Resolution per cubemap face during [`BakeProbe`] (clamped to power of two in `32..=2048`).
    pub bake_resolution: u32,
}

impl Default for ReflectionProbe {
    fn default() -> Self {
        Self {
            cubemap: String::new(),
            box_size: Vec3::ZERO,
            falloff: Vec3::splat(0.15),
            // tunables: const (per-entity ReflectionProbe component default, authored per placed probe)
            intensity: 1.0,
            // tunables: const (per-entity ReflectionProbe bake resolution default, overridden per BakeProbe)
            bake_resolution: 256,
        }
    }
}

/// Requests a 6-face HDR cubemap capture for the [`ReflectionProbe`] entity it is attached to.
/// Removed automatically once the bake starts.
#[derive(Component, Clone, Debug)]
pub struct BakeProbe {
    /// Optional file path where an uncompressed RGBA16F KTX2 cubemap will be written.
    pub output: Option<PathBuf>,
    /// Logical key stored into [`ReflectionProbe::cubemap`] once baked.
    pub logical: String,
}

/// Outcome of the most recent probe bake.
#[derive(Resource, Default, Clone, Debug)]
pub struct LastProbeBake {
    pub entity: Option<Entity>,
    pub logical: String,
    pub error: Option<String>,
    pub finished: bool,
}

/// In-memory baked cubemaps keyed by logical name until imported from disk.
#[derive(Resource, Default)]
struct BakedCubemaps(HashMap<String, Handle<Image>>);

/// Frames to wait for streaming and GI convergence before GPU readback.
// tunables: const (bake settle frames)
const BAKE_FRAMES: u32 = 16;

struct ActiveBake {
    probe: Entity,
    size: u32,
    origin: Vec3,
    rotation: Quat,
    output: Option<PathBuf>,
    logical: String,
    cameras: Vec<Entity>,
    images: Vec<Handle<Image>>,
    frames: u32,
    faces: Vec<Option<Vec<u8>>>,
    readers: Vec<Entity>,
}

#[derive(Resource, Default)]
struct ActiveBakes(Vec<ActiveBake>);

#[derive(Component)]
struct BakeFaceOf(Entity, usize);

/// Registers [`ReflectionProbe`] and its 6-face HDR cubemap baker.
#[derive(Default)]
pub struct ReflectionProbePlugin;

impl Plugin for ReflectionProbePlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<ReflectionProbe>()
            .init_resource::<BakedCubemaps>()
            .init_resource::<ActiveBakes>()
            .init_resource::<LastProbeBake>()
            .add_observer(collect_face)
            .add_systems(PostUpdate, (start_bakes, advance_bakes, apply_probes).chain());
    }
}

/// Standard Bevy Y-up, `-Z` forward cubemap camera orientations `(forward, up)` matching
/// `bevy_pbr::light_probe::environment_map::compute_cubemap_sample_dir` (which negates Z for
/// left-handed Vulkan/WGSL cubemap lookup):
/// - Face 0 (`+X`): forward `+X`, up `+Y` (right `+Z`)
/// - Face 1 (`-X`): forward `-X`, up `+Y` (right `-Z`)
/// - Face 2 (`+Y`): forward `+Y`, up `+Z` (right `+X`)
/// - Face 3 (`-Y`): forward `-Y`, up `-Z` (right `+X`)
/// - Face 4 (`+Z` cubemap = `-Z` world): forward `-Z`, up `+Y` (right `+X`)
/// - Face 5 (`-Z` cubemap = `+Z` world): forward `+Z`, up `+Y` (right `-X`)
pub const CUBEMAP_CAMERA_AXES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::NEG_Z, Vec3::Y),
    (Vec3::Z, Vec3::Y),
];

fn start_bakes(
    mut commands: Commands,
    requests: Query<(Entity, &BakeProbe, &GlobalTransform, Option<&ReflectionProbe>)>,
    images: Option<ResMut<Assets<Image>>>,
    mut bakes: ResMut<ActiveBakes>,
) {
    let Some(mut images) = images else { return };
    for (probe, request, global_tf, settings) in &requests {
        commands.entity(probe).remove::<BakeProbe>();
        if bakes.0.iter().any(|b| b.probe == probe) {
            continue;
        }
        let size = settings.map_or(256, |s| s.bake_resolution).clamp(32, 2048).next_power_of_two();
        // `GlobalTransform` is already in render space (floating-origin safe under `big_space`).
        let (_, rotation, origin) = global_tf.to_scale_rotation_translation();
        let mut cameras = Vec::with_capacity(6);
        let mut face_images = Vec::with_capacity(6);
        // Unit exposure (1.0) so captured faces hold physical HDR radiance in cd/m².
        let unit_exposure = Exposure { ev100: (1.0_f32 / 1.2).log2() };
        for (forward, up) in CUBEMAP_CAMERA_AXES {
            let mut image = Image::new_fill(
                Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                TextureDimension::D2,
                &[0; 8],
                TextureFormat::Rgba16Float,
                RenderAssetUsages::default(),
            );
            image.texture_descriptor.usage =
                TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING;
            let handle = images.add(image);
            let camera = commands
                .spawn((
                    Name::new("Reflection Probe Bake Camera"),
                    Offscreen,
                    Camera3d::default(),
                    Camera { order: -100, clear_color: ClearColorConfig::Default, ..Default::default() },
                    RenderTarget::Image(ImageRenderTarget::from(handle.clone())),
                    Hdr,
                    unit_exposure,
                    Msaa::Off,
                    Tonemapping::None,
                    Projection::Perspective(PerspectiveProjection {
                        fov: FRAC_PI_2,
                        aspect_ratio: 1.0,
                        near: 0.05,
                        ..Default::default()
                    }),
                    Transform::from_translation(origin).looking_to(forward, up),
                ))
                .id();
            cameras.push(camera);
            face_images.push(handle);
        }
        bakes.0.push(ActiveBake {
            probe,
            size,
            origin,
            rotation,
            output: request.output.clone(),
            logical: request.logical.clone(),
            cameras,
            images: face_images,
            frames: 0,
            faces: vec![None; 6],
            readers: Vec::new(),
        });
        log::info!("reflection_probe: baking {probe} ({size}x{size} per face)");
    }
}

fn advance_bakes(
    mut commands: Commands,
    mut active_bakes: ResMut<ActiveBakes>,
    images: Option<ResMut<Assets<Image>>>,
    mut cubemaps: ResMut<BakedCubemaps>,
    mut probes: Query<&mut ReflectionProbe>,
    mut last: ResMut<LastProbeBake>,
) {
    let Some(mut images) = images else { return };
    let mut finished = Vec::new();
    for (index, bake) in active_bakes.0.iter_mut().enumerate() {
        bake.frames += 1;
        if bake.frames == BAKE_FRAMES {
            for (face, image) in bake.images.iter().enumerate() {
                let reader = commands
                    .spawn((
                        Name::new("Reflection Probe Readback"),
                        Offscreen,
                        Readback::texture(image.clone()),
                        BakeFaceOf(bake.probe, face),
                    ))
                    .id();
                bake.readers.push(reader);
            }
        }
        if bake.faces.iter().all(Option::is_some) || bake.frames > BAKE_FRAMES + 600 {
            finished.push(index);
        }
    }
    for index in finished.into_iter().rev() {
        let bake = active_bakes.0.remove(index);
        for entity in bake.cameras.iter().chain(&bake.readers) {
            if let Ok(mut e) = commands.get_entity(*entity) {
                e.despawn();
            }
        }
        *last = LastProbeBake { entity: Some(bake.probe), logical: bake.logical.clone(), error: None, finished: true };
        let Some(faces) = bake.faces.iter().map(|f| f.as_deref()).collect::<Option<Vec<&[u8]>>>() else {
            last.error = Some("cubemap faces did not complete GPU readback".into());
            log::warn!("reflection_probe: baking {} failed, missing faces", bake.probe);
            continue;
        };
        let cube = assemble_cubemap(bake.size, bake.rotation, &faces);
        if let Some(output) = &bake.output {
            let ktx2 = ktx2_cubemap_rgba16f(bake.size, &cube);
            let written = output
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| std::fs::write(output, &ktx2));
            if let Err(err) = written {
                last.error = Some(format!("cannot write {}: {err}", output.display()));
                log::warn!("reflection_probe: cannot write {}: {err}", output.display());
            }
        }
        let mut image = Image::new(
            Extent3d { width: bake.size, height: bake.size, depth_or_array_layers: 6 },
            TextureDimension::D2,
            cube,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_view_descriptor =
            Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), ..Default::default() });
        cubemaps.0.insert(bake.logical.clone(), images.add(image));
        if let Ok(mut probe) = probes.get_mut(bake.probe)
            && probe.cubemap != bake.logical
        {
            probe.cubemap.clone_from(&bake.logical);
        }
        log::info!(
            "reflection_probe: baked {} into {} ({:.1} m from render origin)",
            bake.probe,
            bake.logical,
            bake.origin.length()
        );
    }
}

fn collect_face(
    event: On<ReadbackComplete>,
    mut commands: Commands,
    faces: Query<&BakeFaceOf>,
    mut bakes: ResMut<ActiveBakes>,
) {
    let Ok(&BakeFaceOf(probe, face)) = faces.get(event.entity) else { return };
    if let Some(bake) = bakes.0.iter_mut().find(|b| b.probe == probe)
        && bake.faces[face].is_none()
    {
        bake.faces[face] = Some(event.data.clone());
    }
    commands.entity(event.entity).remove::<Readback>();
}

/// Maps a Vulkan/WGSL cubemap direction `d` (left-handed, matching `sample_cube_dir`) to the
/// right-handed Bevy local direction (`z` negated, inverse of `environment_map.wesl:98`).
#[must_use]
pub fn cubemap_to_bevy_local(d: Vec3) -> Vec3 {
    Vec3::new(d.x, d.y, -d.z)
}

/// Projects a world-space direction `d` onto the dominant camera in [`CUBEMAP_CAMERA_AXES`],
/// returning `(camera_index, ndc_x, ndc_y)` in `[-1, 1]`.
#[must_use]
pub fn project_to_bake_camera(d: Vec3) -> (usize, f32, f32) {
    let a = d.abs();
    let camera = if a.x >= a.y && a.x >= a.z {
        usize::from(d.x < 0.0)
    } else if a.y >= a.z {
        if d.y >= 0.0 { 2 } else { 3 }
    } else if d.z < 0.0 {
        4
    } else {
        5
    };
    let (forward, up) = CUBEMAP_CAMERA_AXES[camera];
    let right = forward.cross(up);
    let depth = d.dot(forward).max(1e-6);
    (camera, (d.dot(right) / depth).clamp(-1.0, 1.0), (d.dot(up) / depth).clamp(-1.0, 1.0))
}

/// Reprojects six 256-byte-row-aligned `Rgba16Float` camera face readbacks into a packed 6-face
/// `Rgba16Float` cubemap aligned to the probe's `rotation`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn assemble_cubemap(size: u32, rotation: Quat, faces: &[&[u8]]) -> Vec<u8> {
    let n = size as usize;
    let row = (n * 8).div_ceil(256) * 256;
    let mut out = vec![0u8; n * n * 8 * 6];
    for face in 0..6 {
        for j in 0..n {
            for i in 0..n {
                let uc = 2.0 * (i as f32 + 0.5) / n as f32 - 1.0;
                let vc = 2.0 * (j as f32 + 0.5) / n as f32 - 1.0;
                let d = match face {
                    0 => Vec3::new(1.0, -vc, -uc),
                    1 => Vec3::new(-1.0, -vc, uc),
                    2 => Vec3::new(uc, 1.0, vc),
                    3 => Vec3::new(uc, -1.0, -vc),
                    4 => Vec3::new(uc, -vc, 1.0),
                    _ => Vec3::new(-uc, -vc, -1.0),
                };
                let world = rotation * cubemap_to_bevy_local(d);
                let (camera, x, y) = project_to_bake_camera(world);
                let px = ((f32::midpoint(x, 1.0) * n as f32) as usize).min(n - 1);
                let py = (((1.0 - y) * 0.5 * n as f32) as usize).min(n - 1);
                let src = &faces[camera][py * row + px * 8..py * row + px * 8 + 8];
                let dst = ((face * n + j) * n + i) * 8;
                out[dst..dst + 8].copy_from_slice(src);
            }
        }
    }
    out
}

/// Serializes a packed 6-face `Rgba16Float` cubemap into an uncompressed single-level KTX2 container.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn ktx2_cubemap_rgba16f(size: u32, faces: &[u8]) -> Vec<u8> {
    const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
    let mut dfd_block = Vec::new();
    let samples = 4u32;
    let block_size = 24 + 16 * samples;
    dfd_block.extend_from_slice(&0u32.to_le_bytes());
    dfd_block.extend_from_slice(&2u16.to_le_bytes());
    dfd_block.extend_from_slice(&(block_size as u16).to_le_bytes());
    dfd_block.extend_from_slice(&[1, 1, 1, 0]);
    dfd_block.extend_from_slice(&[0, 0, 0, 0]);
    dfd_block.extend_from_slice(&[8, 0, 0, 0, 0, 0, 0, 0]);
    for (index, channel) in [0u8, 1, 2, 15].into_iter().enumerate() {
        dfd_block.extend_from_slice(&((index as u16) * 16).to_le_bytes());
        dfd_block.push(15);
        dfd_block.push(channel | 0x80 | 0x40);
        dfd_block.extend_from_slice(&[0, 0, 0, 0]);
        dfd_block.extend_from_slice(&(-1.0f32).to_bits().to_le_bytes());
        dfd_block.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
    }
    let dfd_total = 4 + dfd_block.len() as u32;

    let header_len: u32 = 12 + 9 * 4 + 4 * 4 + 2 * 8;
    let level_index_len: u32 = 3 * 8;
    let dfd_offset = header_len + level_index_len;
    let data_offset = (dfd_offset + dfd_total).div_ceil(8) * 8;

    let mut out = Vec::with_capacity(data_offset as usize + faces.len());
    out.extend_from_slice(&[0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A]);
    for value in [VK_FORMAT_R16G16B16A16_SFLOAT, 2, size, size, 0, 0, 6, 1, 0] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in [dfd_offset, dfd_total, 0, 0] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    for value in [u64::from(data_offset), faces.len() as u64, faces.len() as u64] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&dfd_total.to_le_bytes());
    out.extend_from_slice(&dfd_block);
    out.resize(data_offset as usize, 0);
    out.extend_from_slice(faces);
    out
}

/// Keeps Bevy's Forward+ clustered `(LightProbe, ParallaxCorrection::Auto, GeneratedEnvironmentMapLight)`
/// synchronized with every [`ReflectionProbe`] entity.
#[allow(clippy::type_complexity)]
fn apply_probes(
    mut commands: Commands,
    mut probes: Query<(Entity, &ReflectionProbe, &mut Transform, Option<&GeneratedEnvironmentMapLight>)>,
    baked: Res<BakedCubemaps>,
    assets: Option<Res<AssetServer>>,
    mut built: Local<HashMap<Entity, ReflectionProbe>>,
) {
    let mut seen = Vec::new();
    for (entity, probe, mut tf, current) in &mut probes {
        seen.push(entity);
        let baked_now = baked.0.get(&probe.cubemap);
        let stale = current.is_some_and(|c| baked_now.is_some_and(|b| &c.environment_map != b));
        if built.get(&entity) == Some(probe) && !stale {
            continue;
        }
        if probe.box_size.x > 0.0 && probe.box_size.y > 0.0 && probe.box_size.z > 0.0 {
            tf.scale = probe.box_size;
        }
        let mut e = commands.entity(entity);
        if probe.cubemap.trim().is_empty() {
            e.remove::<(LightProbe, ParallaxCorrection, GeneratedEnvironmentMapLight)>();
        } else if let Some(map) = baked_now
            .cloned()
            .or_else(|| assets.as_ref().map(|a| a.load(probe.cubemap.trim().to_owned())))
        {
            e.insert((
                LightProbe { falloff: probe.falloff },
                ParallaxCorrection::Auto,
                GeneratedEnvironmentMapLight {
                    environment_map: map,
                    intensity: probe.intensity,
                    ..Default::default()
                },
            ));
        }
        built.insert(entity, probe.clone());
    }
    built.retain(|entity, _| seen.contains(entity));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Identity rotation maps each cubemap face `0..6` 1:1 onto its corresponding Y-up bake camera
    /// with zero mirroring, and a 90° Y rotation shifts +X to -Z (face 4).
    #[test]
    fn reflection_probe_cubemap_faces_match_bevy_y_up_convention() {
        let n_u32 = 16u32;
        let n = n_u32 as usize;
        let row = (n * 8).div_ceil(256) * 256;
        let faces: Vec<Vec<u8>> = (0..6u8).map(|c| vec![c + 1; row * n]).collect();
        let refs: Vec<&[u8]> = faces.iter().map(Vec::as_slice).collect();
        let cube = assemble_cubemap(n_u32, Quat::IDENTITY, &refs);
        let center = |face: usize| cube[((face * n + n / 2) * n + n / 2) * 8];
        assert_eq!([0, 1, 2, 3, 4, 5].map(center), [1, 2, 3, 4, 5, 6]);

        // Verify right-handed camera projection agrees with Bevy's `Transform::looking_to` on all 6 faces.
        for (index, (forward, up)) in CUBEMAP_CAMERA_AXES.into_iter().enumerate() {
            let view = Transform::IDENTITY.looking_to(forward, up).rotation.inverse();
            let world = (forward + forward.cross(up) * 0.3 + up * 0.2).normalize();
            let (camera, x, y) = project_to_bake_camera(world);
            let v = view * world;
            assert_eq!(camera, index);
            assert!((x - v.x / -v.z).abs() < 1e-4 && (y - v.y / -v.z).abs() < 1e-4);
        }

        // Rotating the probe +90° around Y moves local +X (face 0) to world -Z (camera 4).
        let turned = assemble_cubemap(n_u32, Quat::from_rotation_y(FRAC_PI_2), &refs);
        assert_eq!(turned[(n / 2 * n + n / 2) * 8], 5);
    }

    #[test]
    fn reflection_probe_attaches_light_probe_and_parallax_correction() {
        let mut app = App::new();
        app.add_plugins(ReflectionProbePlugin);
        let handle = Handle::<Image>::default();
        app.world_mut().resource_mut::<BakedCubemaps>().0.insert("room_a".into(), handle);
        let entity = app
            .world_mut()
            .spawn(ReflectionProbe {
                cubemap: "room_a".into(),
                box_size: Vec3::new(6.0, 3.0, 8.0),
                falloff: Vec3::splat(0.2),
                intensity: 2.5,
                bake_resolution: 128,
            })
            .id();
        app.update();
        let w = app.world();
        assert_eq!(w.get::<Transform>(entity).map(|t| t.scale), Some(Vec3::new(6.0, 3.0, 8.0)));
        assert_eq!(w.get::<LightProbe>(entity).map(|p| p.falloff), Some(Vec3::splat(0.2)));
        assert!(matches!(w.get::<ParallaxCorrection>(entity), Some(ParallaxCorrection::Auto)));
        assert_eq!(w.get::<GeneratedEnvironmentMapLight>(entity).map(|g| g.intensity), Some(2.5));
    }

    #[test]
    fn ktx2_cubemap_header_is_valid() {
        let data = vec![7u8; 4 * 4 * 8 * 6];
        let ktx = ktx2_cubemap_rgba16f(4, &data);
        assert_eq!(&ktx[..12], &[0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A]);
        assert_eq!(u32::from_le_bytes(ktx[12..16].try_into().unwrap()), 97);
        assert_eq!(u32::from_le_bytes(ktx[36..40].try_into().unwrap()), 6);
        assert!(ktx.ends_with(&data));
    }
}
