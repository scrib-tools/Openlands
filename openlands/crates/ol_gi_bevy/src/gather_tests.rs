//! Old (surfaces read the probes) against new (final gather), through the real forward pass without a window: `gi.debug = irradiance`
//! into a float target, read back. Numbers only; the look is the owner's. Without a ray tracing GPU they print so and pass.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy::asset::RenderAssetUsages;
use bevy::camera::{Exposure, Hdr, RenderTarget};
use bevy::core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass, NormalPrepass};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::render_resource::{Extent3d, PipelineCache, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::RenderApp;
use bevy::window::ExitCondition;
use ol_sky_bevy::RenderPathCamera;
use ol_tunables_bevy::{SetBy, SetTunable, TunablesPlugin};

use crate::{GiCascades, GiPlugin, GiRuntimeConfig, GiSupport, GiTraced, GiWorldOrigin, RaytracingMesh3d};

const SIZE: UVec2 = UVec2::new(192, 128);
const WALL: f32 = 0.16;
/// The room inside: x and z from the middle, y from the floor.
const ROOM: Vec3 = Vec3::new(4.0, 3.0, 5.0);
/// Settles the probes (four cascades, 1024 a frame) and the gather.
const SETTLE: usize = 900;

#[derive(Clone, Copy)]
enum Front {
    Sealed,
    Door,
    Open,
    /// Sealed but for a hole in the roof, 0.4 m wide: one small sunlit spot on the floor.
    Hole,
}

type Picture = Vec<[f32; 3]>;

fn half(bits: u16) -> f32 {
    let (sign, exponent, rest) = (if bits >> 15 == 1 { -1.0 } else { 1.0 }, i32::from(bits >> 10 & 31), f32::from(bits & 1023));
    match exponent {
        0 => sign * rest * 2.0_f32.powi(-24),
        31 => f32::NAN,
        e => sign * (1.0 + rest / 1024.0) * 2.0_f32.powi(e - 15),
    }
}

fn decode(bytes: &[u8]) -> Picture {
    // `gi.debug` shows the light on neutral 0.5 grey.
    let value = |lo: u8, hi: u8| 2.0 * half(u16::from_le_bytes([lo, hi]));
    bytes.as_chunks::<8>().0.iter().map(|p| [value(p[0], p[1]), value(p[2], p[3]), value(p[4], p[5])]).collect()
}

struct Stage {
    app: App,
    camera: Entity,
    target: Handle<Image>,
}

impl Stage {
    /// A white room with 0.16 m walls on sunlit ground, `front` to its +z side. None without ray queries.
    fn new(front: Front) -> Option<Self> {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
                .disable::<bevy::winit::WinitPlugin>()
                .disable::<bevy::audio::AudioPlugin>()
                .disable::<bevy::log::LogPlugin>()
                .disable::<PipelinedRenderingPlugin>(),
        )
        .add_plugins((TunablesPlugin, GiPlugin))
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight { brightness: 0.0, ..default() });
        let mut image = Image::new_target_texture(SIZE.x, SIZE.y, TextureFormat::Rgba16Float, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let world = app.world_mut();
        let target = world.resource_mut::<Assets<Image>>().add(image);
        let white = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.8, 0.8, 0.8),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        });
        let (r, w) = (ROOM, WALL);
        let mut slabs = vec![
            (Vec3::new(0.0, -w * 0.5, 0.0), Vec3::new(r.x + 2.0 * w, w, r.z + 2.0 * w)),
            (Vec3::new(-f32::midpoint(r.x, w), r.y * 0.5, 0.0), Vec3::new(w, r.y, r.z + 2.0 * w)),
            (Vec3::new(f32::midpoint(r.x, w), r.y * 0.5, 0.0), Vec3::new(w, r.y, r.z + 2.0 * w)),
            (Vec3::new(0.0, r.y * 0.5, -f32::midpoint(r.z, w)), Vec3::new(r.x, r.y, w)),
            (Vec3::new(0.0, -0.5 - w, 0.0), Vec3::new(60.0, 1.0, 60.0)),
        ];
        let z = f32::midpoint(r.z, w);
        match front {
            Front::Open => {}
            Front::Sealed | Front::Hole => slabs.push((Vec3::new(0.0, r.y * 0.5, z), Vec3::new(r.x, r.y, w))),
            // A metre wide, 2.1 m high, in the middle.
            Front::Door => slabs.extend([
                (Vec3::new(-1.25, r.y * 0.5, z), Vec3::new(1.5, r.y, w)),
                (Vec3::new(1.25, r.y * 0.5, z), Vec3::new(1.5, r.y, w)),
                (Vec3::new(0.0, 2.55, z), Vec3::new(1.0, 0.9, w)),
            ]),
        }
        let (roof, wide, deep) = (r.y + w * 0.5, r.x + 2.0 * w, r.z + 2.0 * w);
        if matches!(front, Front::Hole) {
            // Round x 0.7 to 1.1, z 1.4 to 1.8.
            let (left, right, back, before) = (0.7 + wide * 0.5, wide * 0.5 - 1.1, 1.4 + deep * 0.5, deep * 0.5 - 1.8);
            slabs.extend([
                (Vec3::new(0.7 - left * 0.5, roof, 0.0), Vec3::new(left, w, deep)),
                (Vec3::new(1.1 + right * 0.5, roof, 0.0), Vec3::new(right, w, deep)),
                (Vec3::new(0.9, roof, 1.4 - back * 0.5), Vec3::new(0.4, w, back)),
                (Vec3::new(0.9, roof, 1.8 + before * 0.5), Vec3::new(0.4, w, before)),
            ]);
        } else {
            slabs.push((Vec3::new(0.0, roof, 0.0), Vec3::new(wide, w, deep)));
        }
        for (at, size) in slabs {
            let mut mesh = Mesh::from(Cuboid::from_size(size));
            let count = mesh.count_vertices();
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; count]);
            mesh.asset_usage = RenderAssetUsages::default();
            let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
            world.spawn((Mesh3d(mesh.clone()), RaytracingMesh3d(mesh), MeshMaterial3d(white.clone()), Transform::from_translation(at)));
        }
        // From above the open side, so its light reaches the ground before it and some of the floor.
        world.spawn((
            DirectionalLight { illuminance: 80_000.0, ..default() },
            Transform::from_xyz(2.0, 5.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        let camera = world
            .spawn((
                (Camera3d::default(), Hdr, RenderPathCamera, RenderTarget::Image(target.clone().into())),
                // Exposure 1: the picture holds the light itself.
                Exposure { ev100: (1.0_f32 / 1.2).log2() },
                (Tonemapping::None, DebandDither::Disabled, Msaa::Off),
                (DepthPrepass, NormalPrepass, MotionVectorPrepass),
            ))
            .id();
        world.spawn(GiCascades::default());
        app.finish();
        app.cleanup();
        let mut stage = Self { app, camera, target };
        if !stage.app.world().resource::<GiSupport>().0 {
            eprintln!("gi gather: no ray queries on this adapter, nothing checked");
            return None;
        }
        stage.set("gi.debug", "irradiance");
        stage.ready();
        Some(stage)
    }

    /// Runs until every probe is traced and no pipeline is waiting: before that the picture is the sun, not the bounced light.
    fn ready(&mut self) {
        let start = Instant::now();
        let mut calm = 0;
        while calm < 60 {
            assert!(start.elapsed() < Duration::from_secs(120), "the probes and the pipelines never got ready");
            self.app.update();
            let traced = self.app.world().resource::<GiTraced>().0.load(Ordering::Relaxed);
            let waiting = self.app.sub_app(RenderApp).world().resource::<PipelineCache>().waiting_pipelines().count();
            calm = if traced && waiting == 0 { calm + 1 } else { 0 };
            if calm == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }

    /// `gi.gather.enabled`, with an empty history and settled probes.
    fn method(&mut self, gather: bool) {
        self.set("gi.gather.enabled", "false");
        self.run(3);
        self.set("gi.gather.enabled", if gather { "true" } else { "false" });
        self.ready();
        self.run(SETTLE);
    }

    /// With the probes' and the gather's strength at 0 the picture must be black, or it does not show the bounced light.
    fn control(&mut self, name: &str) {
        self.set("gi.cascades.intensity", "0");
        self.run(5);
        let dark = self.picture();
        self.set("gi.cascades.intensity", "1");
        self.run(5);
        println!("control, {name}: mean {:.4} at strength 0", mean(&dark));
        assert!(worst(&dark) == 0.0, "{name}: the picture shows something else than bounced light");
    }

    fn set(&mut self, name: &str, value: &str) {
        self.app.world_mut().write_message(SetTunable::new(name, value, SetBy::Console));
    }

    fn set_exposure(&mut self, ev100: f32) -> f32 {
        let exp = Exposure { ev100 };
        *self.app.world_mut().get_mut::<Exposure>(self.camera).expect("the camera") = exp;
        exp.exposure()
    }

    fn set_sun_illuminance(&mut self, illuminance: f32) {
        let world = self.app.world_mut();
        let mut q = world.query::<&mut DirectionalLight>();
        for mut light in q.iter_mut(world) {
            light.illuminance = illuminance;
        }
    }

    fn look(&mut self, eye: Vec3, at: Vec3) {
        *self.app.world_mut().get_mut::<Transform>(self.camera).expect("the camera") = Transform::from_translation(eye).looking_at(at, Vec3::Y);
    }

    fn run(&mut self, frames: usize) {
        for _ in 0..frames {
            self.app.update();
        }
    }

    /// The light on the middle 26 by 26 pixels (half a metre at 3 m), frame after frame.
    fn watch(&mut self, frames: usize) -> Vec<f32> {
        let got: Arc<Mutex<Vec<f32>>> = Arc::default();
        let sink = got.clone();
        let reader = self
            .app
            .world_mut()
            .spawn(Readback::texture(self.target.clone()))
            .observe(move |done: On<ReadbackComplete>| {
                let p = decode(&done.data);
                let spot = (0..26 * 26).map(|i| p[((SIZE.y / 2 - 13 + i / 26) * SIZE.x + SIZE.x / 2 - 13 + i % 26) as usize]).collect();
                sink.lock().expect("the light").push(mean(&spot));
            })
            .id();
        for _ in 0..frames * 10 {
            self.app.update();
            if got.lock().expect("the light").len() >= frames {
                break;
            }
        }
        self.app.world_mut().despawn(reader);
        let v = std::mem::take(&mut *got.lock().expect("the light"));
        assert!(v.len() >= frames, "a picture a frame came back");
        v
    }

    /// Every picture of the next `frames`, in order; `turn` happens before the first of them that shows it.
    fn film(&mut self, frames: usize, turn: impl FnOnce(&mut Self)) -> Vec<Picture> {
        let got: Arc<Mutex<Vec<Picture>>> = Arc::default();
        let sink = got.clone();
        let reader = self
            .app
            .world_mut()
            .spawn(Readback::texture(self.target.clone()))
            .observe(move |done: On<ReadbackComplete>| sink.lock().expect("the film").push(decode(&done.data)))
            .id();
        self.run(5);
        turn(self);
        self.run(frames);
        self.app.world_mut().despawn(reader);
        let mut film = got.lock().expect("the film");
        std::mem::take(&mut *film)
    }

    /// Irradiance / pi over the picture.
    fn picture(&mut self) -> Picture {
        let got: Arc<Mutex<Option<Vec<u8>>>> = Arc::default();
        let sink = got.clone();
        let reader = self
            .app
            .world_mut()
            .spawn(Readback::texture(self.target.clone()))
            .observe(move |done: On<ReadbackComplete>| *sink.lock().expect("the picture") = Some(done.data.clone()))
            .id();
        for _ in 0..200 {
            self.app.update();
            if got.lock().expect("the picture").is_some() {
                break;
            }
        }
        self.app.world_mut().despawn(reader);
        let bytes = got.lock().expect("the picture").take().expect("a picture came back");
        decode(&bytes)
    }
}

#[allow(clippy::cast_precision_loss)]
fn mean(p: &Picture) -> f32 {
    p.iter().map(|c| (c[0] + c[1] + c[2]) / 3.0).sum::<f32>() / p.len() as f32
}

/// The middle nine by nine pixels.
fn middle(p: &Picture) -> f32 {
    let at = |x: u32, y: u32| p[(y * SIZE.x + x) as usize];
    let spot = (0..81).map(|i| at(SIZE.x / 2 - 4 + i % 9, SIZE.y / 2 - 4 + i / 9)).collect();
    mean(&spot)
}

fn worst(p: &Picture) -> f32 {
    p.iter().flatten().copied().fold(0.0, f32::max)
}

fn sound(p: &Picture) -> bool {
    p.len() == (SIZE.x * SIZE.y) as usize && p.iter().flatten().all(|v| v.is_finite())
}

#[test]
fn a_sealed_box_in_the_sun_stays_dark() {
    let Some(mut stage) = Stage::new(Front::Sealed) else { return };
    // Up into a corner of wall and roof.
    stage.look(Vec3::new(0.8, 1.5, 1.2), Vec3::new(-2.0, 2.6, -2.5));
    stage.set("gi.gather.world_cache", "false");
    stage.set("gi.gather.probe_rays", "false");
    stage.method(false);
    stage.control("old");
    let old = stage.picture();
    stage.method(true);
    stage.control("new");
    let new = stage.picture();
    stage.set("gi.gather.probe_rays", "true");
    stage.method(true);
    stage.control("new, probes asked by a ray");
    let asked = stage.picture();
    stage.set("gi.gather.probe_rays", "false");
    stage.set("gi.gather.world_cache", "true");
    stage.method(true);
    stage.control("new, world cache");
    let wc = stage.picture();
    stage.set("gi.gather.cache_bounce", "false");
    stage.method(true);
    let first = stage.picture();
    // Outside, to know the picture is lit at all.
    stage.look(Vec3::new(0.0, 2.0, 12.0), Vec3::new(0.0, 1.0, 2.6));
    stage.run(SETTLE);
    let outside = stage.picture();
    for (name, p) in [
        ("old", &old),
        ("new, bounces from the probes", &new),
        ("new, probes asked by a ray", &asked),
        ("new, world cache", &wc),
        ("new, first bounce only", &first),
        ("outside, new", &outside),
    ] {
        println!("sealed box, {name}: mean {:.4}, worst {:.4}", mean(p), worst(p));
        assert!(sound(p), "{name}: every pixel is a number");
    }
    assert!(mean(&outside) > 100.0, "the gather lights what the sun reaches");
    assert!(mean(&new) < mean(&old), "less than the probes let in; what is left comes from them, at the ray's hit");
    assert!(mean(&asked) < mean(&old) * 0.01, "asked by a ray, no probe lights through a wall");
    assert!(mean(&wc) < 1e-4, "world cache has zero interior leak through 0.16 m walls (got {:.4})", mean(&wc));
    assert!(mean(&first) < mean(&outside) * 1e-4, "no light through the walls on the first bounce");
}

#[test]
fn a_wall_keeps_its_light_when_the_camera_walks() {
    let Some(mut stage) = Stage::new(Front::Open) else { return };
    let spot = Vec3::new(0.4, 1.3, -ROOM.z * 0.5);
    let (a, b) = (Vec3::new(-1.0, 1.6, 1.0), Vec3::new(1.0, 1.6, 1.0));
    let mut change = Vec::new();
    for (name, gather, wc, asks) in [
        ("old", false, "false", "false"),
        ("new", true, "false", "false"),
        ("new, probes asked by a ray", true, "false", "true"),
        ("new, world cache", true, "true", "false"),
    ] {
        stage.set("gi.gather.world_cache", wc);
        stage.set("gi.gather.probe_rays", asks);
        stage.look(a, spot);
        stage.method(gather);
        stage.control(name);
        stage.run(SETTLE);
        let first = stage.picture();
        stage.run(SETTLE);
        let again = middle(&stage.picture());
        stage.look(b, spot);
        stage.run(SETTLE);
        let second = stage.picture();
        assert!(sound(&first) && sound(&second), "{name}: every pixel is a number");
        let (x, y) = (middle(&first), middle(&second));
        let share = (x - y).abs() / x.max(y).max(1e-6);
        let noise = (x - again).abs() / x.max(again).max(1e-6);
        println!("wall point, {name}: {x:.2}, standing still {again:.2} ({:.2} %), {y:.2} from 2 m aside, change {:.2} %", noise * 100.0, share * 100.0);
        assert!(x > 1.0 && y > 1.0, "{name}: the point is lit");
        change.push(share);
    }
    println!(
        "wall point: old changes {:.2} %, new {:.2} %, new asking by a ray {:.2} %, world cache {:.2} %",
        change[0] * 100.0,
        change[1] * 100.0,
        change[2] * 100.0,
        change[3] * 100.0
    );
    assert!(change[3] < 0.05, "world cache holds light steady across camera walk ({:.2} %)", change[3] * 100.0);
}

/// Light that really comes in keeps its further bounces: a room lit by one door, seen away from it.
#[test]
fn a_room_behind_a_door_keeps_its_bounces() {
    let Some(mut stage) = Stage::new(Front::Door) else { return };
    stage.look(Vec3::new(0.8, 1.5, 1.2), Vec3::new(-2.0, 1.4, -2.5));
    let mut light = Vec::new();
    for (name, gather, wc, asks, bounces) in [
        ("old", false, "false", "false", "true"),
        ("new", true, "false", "false", "true"),
        ("new, probes asked by a ray", true, "false", "true", "true"),
        ("new, world cache", true, "true", "false", "true"),
        ("new, first bounce only", true, "false", "true", "false"),
    ] {
        stage.set("gi.gather.world_cache", wc);
        stage.set("gi.gather.probe_rays", asks);
        stage.set("gi.gather.cache_bounce", bounces);
        stage.method(gather);
        let p = stage.picture();
        assert!(sound(&p), "{name}: every pixel is a number");
        println!("room with a door, {name}: mean {:.4}, worst {:.4}", mean(&p), worst(&p));
        light.push(mean(&p));
    }
    assert!(light[2] > light[4], "asked by a ray, the probes still add light to the first bounce");
    assert!(
        light[3] > light[2],
        "world cache ({:.1}) recovers multi-bounce energy above probe_rays ({:.1})",
        light[3],
        light[2]
    );
}

/// Nobody moves and no light changes: how far the light on half a metre of shaded wall wanders, across from a small sunlit spot.
#[test]
fn a_wall_across_from_a_small_spot_holds_still() {
    let Some(mut stage) = Stage::new(Front::Hole) else { return };
    let wall = Vec3::new(-ROOM.x * 0.5, 1.0, -0.8);
    stage.look(wall + Vec3::X * 3.0, wall);
    for (name, gather, wc, asks, bounces, relocation) in [
        ("old", false, "false", "false", "true", "true"),
        ("old, probes never relocated", false, "false", "false", "true", "false"),
        ("new, further bounces", true, "false", "false", "true", "true"),
        ("new, further bounces asked by a ray", true, "false", "true", "true", "true"),
        ("new, world cache", true, "true", "false", "true", "true"),
        ("new, first bounce only", true, "false", "true", "false", "true"),
    ] {
        stage.set("gi.relocation.enabled", relocation);
        stage.set("gi.gather.world_cache", wc);
        stage.set("gi.gather.probe_rays", asks);
        stage.set("gi.gather.cache_bounce", bounces);
        stage.method(gather);
        let v = stage.watch(120);
        #[allow(clippy::cast_precision_loss)]
        let n = v.len() as f32;
        let mean = v.iter().sum::<f32>() / n;
        let (low, high) = v.iter().fold((f32::MAX, 0.0_f32), |(l, h), x| (l.min(*x), h.max(*x)));
        let step = v.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / (n - 1.0);
        let off = (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt();
        println!(
            "still wall, {name}: mean {mean:.2}, lowest to highest {:.2} %, typical distance from the mean {:.2} %, frame to frame {:.3} %",
            (high - low) / mean * 100.0,
            off / mean * 100.0,
            step / mean * 100.0
        );
        assert!(v.iter().all(|x| x.is_finite()) && mean > 0.0, "{name}: the wall is lit");
    }
}

/// The cells of the right half, at three pixels a cell.
struct Grains {
    /// Over three times the mean of the ring round it (within three cells, without its direct neighbours: a grain smears over those).
    over_ring: usize,
    /// Over three times the same cell in the settled picture.
    over_settled: usize,
    all: usize,
    mean: f32,
    /// Largest cell as a multiple of the settled one.
    worst: f32,
}

fn grains(p: &Picture, settled: &Picture) -> Grains {
    let cell = |p: &Picture, x: u32, y: u32| {
        let c = p[((y * 3 + 1) * SIZE.x + x * 3 + 1) as usize];
        (c[0] + c[1] + c[2]) / 3.0
    };
    let mut g = Grains { over_ring: 0, over_settled: 0, all: 0, mean: 0.0, worst: 0.0 };
    for y in 3..39 {
        for x in 37..60 {
            let ring: Vec<f32> = (0..49)
                .map(|i| (i % 7, i / 7))
                .filter(|(a, b)| !((2..5).contains(a) && (2..5).contains(b)))
                .map(|(a, b)| cell(p, x + a - 3, y + b - 3))
                .collect();
            #[allow(clippy::cast_precision_loss)]
            let around = ring.iter().sum::<f32>() / ring.len() as f32;
            let (here, rest) = (cell(p, x, y), cell(settled, x, y).max(1e-3));
            g.all += 1;
            g.mean += here;
            g.over_ring += usize::from(here > around * 3.0);
            g.over_settled += usize::from(here > rest * 3.0);
            g.worst = g.worst.max(here / rest);
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let all = g.all as f32;
    g.mean /= all;
    g
}

/// The camera turns to a wall that a small lamp behind it lights: bright grains on what just came into view, and the light kept.
#[test]
fn a_newly_seen_wall_has_no_bright_grains() {
    let Some(mut stage) = Stage::new(Front::Sealed) else { return };
    let world = stage.app.world_mut();
    let glow = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial { emissive: LinearRgba::rgb(50_000.0, 30_000.0, 10_000.0), ..default() });
    let mut mesh = Mesh::from(Cuboid::from_length(0.1));
    let count = mesh.count_vertices();
    mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; count]);
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    world.spawn((Mesh3d(mesh.clone()), RaytracingMesh3d(mesh), MeshMaterial3d(glow), Transform::from_xyz(0.5, 2.2, 2.0)));
    let eye = Vec3::new(0.0, 1.5, 1.0);
    // 30 degrees to the right: the right half of the picture was out of view.
    let toward = |degrees: f32| eye + Quat::from_rotation_y(degrees.to_radians()) * Vec3::NEG_Z;
    let (before, after) = (toward(15.0), toward(-15.0));
    for (name, guard) in [("without the guard", "false"), ("with it", "true")] {
        stage.set("gi.gather.speck_guard", guard);
        stage.look(eye, after);
        stage.method(true);
        let settled = stage.picture();
        let mut lines = [(0, 0, 0, 0.0, 0.0_f32); 5];
        for _ in 0..10 {
            stage.look(eye, before);
            stage.run(120);
            let film = stage.film(40, |s| s.look(eye, after));
            // The turn is the first great change between two pictures.
            let change: Vec<f32> = film.windows(2).map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| (a[0] - b[0]).abs()).sum()).collect();
            let most = change.iter().copied().fold(0.0, f32::max);
            let first = change.iter().position(|c| *c > most * 0.3).expect("the turn shows") + 1;
            for (line, frame) in lines.iter_mut().zip([1, 2, 4, 8, 16]) {
                let p = &film[first + frame - 1];
                assert!(sound(p), "{name}: every pixel is a number");
                let g = grains(p, &settled);
                *line = (line.0 + g.over_ring, line.1 + g.over_settled, line.2 + g.all, line.3 + g.mean / 10.0, line.4.max(g.worst));
            }
        }
        let rest = grains(&settled, &settled);
        println!("grains, {name}, settled: {} of {} over the ring, mean light {:.1}", rest.over_ring, rest.all, rest.mean);
        for ((ring, over, all, mean, worst), frame) in lines.iter().zip([1, 2, 4, 8, 16]) {
            println!("grains, {name}, frame {frame}: {ring} over the ring, {over} over the settled light, of {all}; worst {worst:.1} x; mean light {mean:.1}");
            assert!(guard == "false" || *ring == 0, "{name}, frame {frame}: a lone bright cell");
        }
    }
}

/// Bright sunlit surfaces (> 65,000 nits) stay finite, scale monotonically with sun intensity,
/// never snap to zero/black, hold low flicker, and keep physical light invariant across exposure shifts.
#[test]
fn a_bright_sunlit_wall_does_not_snap_to_black() {
    let Some(mut stage) = Stage::new(Front::Open) else { return };
    stage.look(Vec3::new(0.0, 1.5, 1.0), Vec3::new(0.0, 1.2, -ROOM.z * 0.5));
    let exposure = stage.set_exposure(10.0);
    stage.set("gi.gather.cache_bounce", "false");
    stage.set("gi.gather.probe_rays", "true");
    stage.method(true);

    let mut means = Vec::new();
    for lux in [100_000.0_f32, 400_000.0, 800_000.0] {
        stage.set_sun_illuminance(lux);
        stage.run(60);
        let p = stage.picture();
        assert!(sound(&p), "bright sun {lux}: every pixel is finite");
        // Convert exposed readback back to physical irradiance / pi.
        let m = middle(&p) / exposure;
        let center_min = (0..81)
            .map(|i| {
                let c = p[((SIZE.y / 2 - 4 + i / 9) * SIZE.x + SIZE.x / 2 - 4 + i % 9) as usize];
                (c[0] + c[1] + c[2]) / (3.0 * exposure)
            })
            .fold(f32::MAX, f32::min);
        println!("bright sun {lux:.0} lux (1st bounce): middle mean {m:.1}, center min {center_min:.1}");
        assert!(center_min > m * 0.1, "bright sun {lux}: no pixel snapped to black (min {center_min:.1}, mean {m:.1})");
        means.push(m);
    }
    assert!(means[1] > means[0] * 3.0, "400k lux ({:.1}) scales with 100k lux ({:.1})", means[1], means[0]);
    assert!(means[2] > means[1] * 1.6, "800k lux ({:.1}) scales with 400k lux ({:.1})", means[2], means[1]);

    // Low frame-to-frame flicker at 800,000 lux (> 150k-nit sunlit hits).
    let frames = stage.watch(30);
    let phys: Vec<f32> = frames.into_iter().map(|v| v / exposure).collect();
    #[allow(clippy::cast_precision_loss)]
    let n = phys.len() as f32;
    let avg = phys.iter().sum::<f32>() / n;
    let step = phys.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / (n - 1.0);
    println!("bright sun 800000 lux flicker: mean {avg:.1}, frame-to-frame {:.3} %", step / avg * 100.0);
    assert!(phys.iter().all(|v| v.is_finite() && *v > 0.0) && step / avg < 0.05, "bright sun stays calm");

    // 8x auto-exposure shift (EV100 10 -> 13): rescaled history preserves physical irradiance immediately.
    let shifted_exp = stage.set_exposure(13.0);
    stage.run(3);
    let after_shift = stage.picture();
    assert!(sound(&after_shift), "exposure shift: every pixel is finite");
    let shifted_mean = middle(&after_shift) / shifted_exp;
    let drift = (shifted_mean - means[2]).abs() / means[2].max(1.0);
    println!("bright sun exposure shift (EV10 -> EV13): {shifted_mean:.1} vs {:.1} (drift {:.2} %)", means[2], drift * 100.0);
    assert!(drift < 0.15, "exposure shift rescaled history cleanly (drift {:.2} %)", drift * 100.0);

    // Multi-bounce with probes also stays finite and brighter than first bounce alone at 400k lux.
    let exp2 = stage.set_exposure(10.0);
    stage.set_sun_illuminance(400_000.0);
    stage.set("gi.gather.cache_bounce", "true");
    stage.run(120);
    let multi = stage.picture();
    assert!(sound(&multi), "bright sun multi-bounce: finite");
    let multi_mean = middle(&multi) / exp2;
    println!("bright sun 400000 lux (multi-bounce): middle mean {multi_mean:.1}");
    assert!(multi_mean > means[1], "multi-bounce ({multi_mean:.1}) adds to first bounce ({:.1})", means[1]);
}

/// An instant sun jump triggers `FLAG_RESET` on the gather so irradiance drops/recovers within 1-2
/// frames instead of lagging across the 32-frame temporal history.
#[test]
fn a_sun_jump_resets_gather_immediately() {
    let Some(mut stage) = Stage::new(Front::Open) else { return };
    stage.look(Vec3::new(0.0, 1.5, 1.0), Vec3::new(0.0, 1.2, -ROOM.z * 0.5));
    stage.set("gi.gather.history_frames", "32");
    stage.set("gi.gather.cache_bounce", "true");
    stage.set("gi.gather.probe_rays", "true");
    stage.method(true);

    let bright = middle(&stage.picture());
    assert!(bright > 100.0, "room is brightly lit before the jump ({bright:.1})");

    // Noon -> night snap: drop sun from 80,000 lux to 0.
    let off_film = stage.film(10, |s| s.set_sun_illuminance(0.0));
    let off_vals: Vec<f32> = off_film.iter().map(middle).collect();
    let drop_at = off_vals
        .iter()
        .position(|&v| v < bright * 0.9)
        .expect("the sun-off jump appears in the recorded frames");
    let after_off_1 = off_vals[drop_at];
    let after_off_2 = off_vals[(drop_at + 1).min(off_vals.len() - 1)];
    println!(
        "sun jump off (history=32): settled {bright:.1}, jump frame {drop_at}: {after_off_1:.2}, +1: {after_off_2:.2} (all: {:?})",
        off_vals.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
    );
    assert!(
        after_off_2 < bright * 0.05,
        "FLAG_RESET drops gather irradiance within 1-2 frames (got {after_off_2:.2} vs bright {bright:.1})"
    );

    // Night -> noon snap: restore sun from 0 to 80,000 lux.
    stage.run(30);
    let on_film = stage.film(10, |s| s.set_sun_illuminance(80_000.0));
    let on_vals: Vec<f32> = on_film.iter().map(middle).collect();
    let rise_at = on_vals
        .iter()
        .position(|&v| v > bright * 0.05)
        .expect("the sun-on jump appears in the recorded frames");
    let after_on_1 = on_vals[rise_at];
    let after_on_2 = on_vals[(rise_at + 1).min(on_vals.len() - 1)];
    println!(
        "sun jump on (history=32): jump frame {rise_at}: {after_on_1:.1}, +1: {after_on_2:.1} vs settled {bright:.1} (all: {:?})",
        on_vals.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
    );
    assert!(
        after_on_2 > bright * 0.35,
        "FLAG_RESET recovers gather irradiance within 1-2 frames instead of 1/32 lag (got {after_on_2:.1} vs bright {bright:.1})"
    );
}

/// A 256 m `big_space` floating-origin rebase keeps `world_cache` hash keys and stored render-space
/// cell positions invariant: multi-bounce irradiance holds steady without dropping to 1st-bounce darkness.
#[test]
fn a_floating_origin_shift_keeps_world_cache_intact() {
    let Some(mut stage) = Stage::new(Front::Door) else { return };
    stage.look(Vec3::new(0.8, 1.5, 1.2), Vec3::new(-2.0, 1.4, -2.5));
    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.probe_rays", "false");
    stage.set("gi.gather.cache_bounce", "true");
    stage.method(true);
    let before = mean(&stage.picture());
    assert!(before > 500.0, "room is brightly multi-bounce lit before rebase ({before:.1})");

    // Rebase world origin by +256 m (+X) and shift all render-space transforms by -256 m (-X).
    let rebase = Vec3::new(256.0, 0.0, 0.0);
    {
        let world = stage.app.world_mut();
        world.resource_mut::<GiWorldOrigin>().0 += rebase.as_dvec3();
        let mut q = world.query::<&mut Transform>();
        for mut tf in q.iter_mut(world) {
            tf.translation -= rebase;
        }
    }
    stage.run(3);
    let immediate = stage.picture();
    stage.run(40);
    let after = stage.picture();
    assert!(sound(&immediate) && sound(&after), "floating-origin rebase: every pixel finite");
    let (m_imm, m_after) = (mean(&immediate), mean(&after));
    let drift_imm = (m_imm - before).abs() / before;
    let drift_after = (m_after - before).abs() / before;
    println!(
        "floating-origin 256m rebase (world_cache): before {before:.1}, +3 frames {m_imm:.1} ({:.2} %), +43 frames {m_after:.1} ({:.2} %)",
        drift_imm * 100.0,
        drift_after * 100.0
    );
    assert!(drift_imm < 0.15, "world_cache stayed intact immediately after 256 m rebase (drift {:.2} %)", drift_imm * 100.0);
    assert!(drift_after < 0.15, "world_cache stayed accurate after 43 frames post-rebase (drift {:.2} %)", drift_after * 100.0);
}

fn make_normal_map(w: u32, h: u32, striped: bool) -> Image {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            if striped {
                // Tangent +X on +Z-facing quad: even columns tilted +45 deg (+X), odd -45 deg (-X).
                let nx: u8 = if x % 2 == 0 { 218 } else { 38 };
                data.extend_from_slice(&[nx, 128, 218, 255]);
            } else {
                data.extend_from_slice(&[128, 128, 255, 255]);
            }
        }
    }
    let mut img = Image::new(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..default()
    });
    img
}

fn stripe_contrast(p: &Picture) -> (f32, f32) {
    let (mut hi_sum, mut lo_sum, mut count) = (0.0_f32, 0.0_f32, 0.0_f32);
    for y in (SIZE.y / 2 - 16)..(SIZE.y / 2 + 16) {
        for x in ((SIZE.x / 2 - 16)..(SIZE.x / 2 + 16)).step_by(2) {
            let a = p[(y * SIZE.x + x) as usize];
            let b = p[(y * SIZE.x + x + 1) as usize];
            let la = (a[0] + a[1] + a[2]) / 3.0;
            let lb = (b[0] + b[1] + b[2]) / 3.0;
            hi_sum += la.max(lb);
            lo_sum += la.min(lb);
            count += 1.0;
        }
    }
    (hi_sum / count, lo_sum / count)
}

/// Under strongly directional side indirect light, L1 Zonal Harmonics brightens normal-mapped facets
/// tilted toward the light over facets tilted away, while flat `N == N_geo` matches L0 exactly.
#[test]
fn a_normal_mapped_wall_receives_directional_l1_zh_relief() {
    let Some(mut stage) = Stage::new(Front::Sealed) else { return };
    let (panel_mat, stripe_tex);
    {
        let world = stage.app.world_mut();
        stripe_tex = world.resource_mut::<Assets<Image>>().add(make_normal_map(128, 128, true));
        let flat_tex = world.resource_mut::<Assets<Image>>().add(make_normal_map(4, 4, false));
        panel_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.8, 0.8, 0.8),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            normal_map_texture: Some(flat_tex),
            ..default()
        });
        let emitter = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            emissive: LinearRgba::rgb(2000.0, 2000.0, 2000.0),
            ..default()
        });
        let mut em_mesh = Mesh::from(Cuboid::from_size(Vec3::new(0.05, 2.0, 2.0)));
        em_mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[0.0_f32, 0.0, 1.0, 1.0]; em_mesh.count_vertices()]);
        em_mesh.asset_usage = RenderAssetUsages::default();
        let em_mesh = world.resource_mut::<Assets<Mesh>>().add(em_mesh);
        world.spawn((
            Mesh3d(em_mesh.clone()),
            RaytracingMesh3d(em_mesh),
            MeshMaterial3d(emitter),
            Transform::from_xyz(ROOM.x * 0.5 - 0.06, 1.5, -1.2),
        ));
        let mut wall_mesh = Mesh::from(Rectangle::new(2.0, 2.0));
        wall_mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; wall_mesh.count_vertices()]);
        wall_mesh.asset_usage = RenderAssetUsages::default();
        let wall_mesh = world.resource_mut::<Assets<Mesh>>().add(wall_mesh);
        world.spawn((
            Mesh3d(wall_mesh.clone()),
            RaytracingMesh3d(wall_mesh),
            MeshMaterial3d(panel_mat.clone()),
            Transform::from_xyz(0.0, 1.5, -ROOM.z * 0.5 + 0.02),
        ));
    }

    stage.look(Vec3::new(0.0, 1.5, -ROOM.z * 0.5 + 1.8), Vec3::new(0.0, 1.5, -ROOM.z * 0.5 + 0.02));
    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.directional", "false");
    stage.method(true);
    let flat_off = middle(&stage.picture());

    stage.set("gi.gather.directional", "true");
    stage.run(10);
    let flat_on = middle(&stage.picture());
    let flat_diff = (flat_on - flat_off).abs() / flat_off.max(1e-3);
    println!("L1 ZH flat wall (N == N_geo): dir=false {flat_off:.2}, dir=true {flat_on:.2} (diff {:.2} %)", flat_diff * 100.0);
    assert!(flat_off > 5.0 && flat_diff < 0.05, "flat N == N_geo matches L0 ({flat_on:.2} vs {flat_off:.2})");

    stage.app.world_mut().resource_mut::<Assets<StandardMaterial>>().get_mut(&panel_mat).expect("panel mat").normal_map_texture =
        Some(stripe_tex);
    stage.run(20);

    stage.set("gi.gather.directional", "false");
    stage.run(10);
    let p_off = stage.picture();
    let (hi_off, lo_off) = stripe_contrast(&p_off);
    let ratio_off = hi_off / lo_off.max(1e-4);

    stage.set("gi.gather.directional", "true");
    stage.run(10);
    let p_on = stage.picture();
    assert!(sound(&p_off) && sound(&p_on), "L1 ZH striped wall: finite");
    let (hi_on, lo_on) = stripe_contrast(&p_on);
    let ratio_on = hi_on / lo_on.max(1e-4);
    println!(
        "L1 ZH normal-mapped stripes: dir=false hi={hi_off:.2} lo={lo_off:.2} ({ratio_off:.2}x), dir=true hi={hi_on:.2} lo={lo_on:.2} ({ratio_on:.2}x)"
    );
    assert!(
        ratio_on > ratio_off * 1.25 && ratio_on > 1.35,
        "L1 ZH produces strong directional relief on normal-mapped facets ({ratio_on:.2}x vs L0 {ratio_off:.2}x)"
    );
}

/// An alpha-masked cutout (`AlphaMode::Mask(0.5)`) across a sunlit doorway lets light pass through
/// transparent texels while opaque texels still cast shadow (non-opaque BLAS + candidate alpha test).
#[test]
fn an_alpha_masked_cutout_lets_light_through() {
    let Some(mut stage) = Stage::new(Front::Door) else { return };
    stage.look(Vec3::new(0.8, 1.5, 1.2), Vec3::new(-2.0, 1.4, -2.5));
    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.probe_rays", "false");
    stage.set("gi.gather.cache_bounce", "true");

    // Build an 8x8 checkerboard texture: 50% opaque (alpha=255), 50% transparent (alpha=0).
    let (w, h) = (8u32, 8u32);
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
            data.extend_from_slice(&[200, 200, 200, a]);
        }
    }
    let mut cutout_img = Image::new(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    cutout_img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..default()
    });

    let (door_entity, mask_mat);
    {
        let world = stage.app.world_mut();
        let tex = world.resource_mut::<Assets<Image>>().add(cutout_img);
        let opaque_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.8, 0.8, 0.8),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            double_sided: true,
            cull_mode: None,
            alpha_mode: AlphaMode::Opaque,
            ..default()
        });
        mask_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(tex),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            double_sided: true,
            cull_mode: None,
            alpha_mode: AlphaMode::Mask(0.5),
            ..default()
        });
        let mut quad = Mesh::from(Rectangle::new(1.1, 2.2));
        quad.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; quad.count_vertices()]);
        quad.asset_usage = RenderAssetUsages::default();
        let quad = world.resource_mut::<Assets<Mesh>>().add(quad);
        door_entity = world
            .spawn((
                Mesh3d(quad.clone()),
                RaytracingMesh3d(quad),
                MeshMaterial3d(opaque_mat),
                Transform::from_xyz(0.0, 1.05, f32::midpoint(ROOM.z, WALL)),
            ))
            .id();
    }

    // 1) Opaque panel completely seals the doorway from a clean state.
    stage.method(true);
    let blocked_pic = stage.picture();
    assert!(sound(&blocked_pic), "opaque doorway panel: finite");
    let blocked = mean(&blocked_pic);

    // 2) Switch the same mesh instance to AlphaMode::Mask(0.5) (non-opaque BLAS + candidate alpha test).
    stage
        .app
        .world_mut()
        .entity_mut(door_entity)
        .insert(MeshMaterial3d(mask_mat));
    stage.run(300);
    let masked_pic = stage.picture();
    assert!(sound(&masked_pic), "alpha-masked doorway panel: finite");
    let masked = mean(&masked_pic);

    // 3) Remove the panel completely to measure the unobstructed open doorway.
    stage.app.world_mut().entity_mut(door_entity).despawn();
    stage.run(300);
    let open_pic = stage.picture();
    assert!(sound(&open_pic), "open doorway: finite");
    let open = mean(&open_pic);

    println!(
        "alpha-masked doorway (50% cutout): opaque blocker {blocked:.4}, masked {masked:.1} ({:.1}%), open {open:.1}",
        masked / open.max(1.0) * 100.0
    );
    // Zero-thickness quad slices across the sunlit floor/jambs within RAY_T_MIN (0.001 m), so
    // allow up to 0.5% seam bounce here; solid-wall sealing (< 1e-4 = 0.0000) is enforced in
    // `a_sealed_box_in_the_sun_stays_dark`.
    assert!(blocked < open * 0.005, "opaque doorway panel seals >99.5% of light ({blocked:.4} vs open {open:.1})");
    assert!(masked > 150.0 && masked > open * 0.15, "alpha-masked cutout lets light through ({masked:.1} vs opaque {blocked:.4})");
    assert!(masked < open * 0.85, "opaque texels of cutout still cast shadow ({masked:.1} vs open {open:.1})");
}

/// Progressive `gi.debug = reference` path-traced ground truth agrees with settled `gi.debug = irradiance`
/// in the doorway room, and `history` / `traced_mismatch` debug views run cleanly with finite output.
#[test]
fn reference_debug_view_matches_gather_in_doorway_room() {
    let Some(mut stage) = Stage::new(Front::Door) else { return };
    stage.look(Vec3::new(0.8, 1.5, 1.2), Vec3::new(-2.0, 1.4, -2.5));
    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.probe_rays", "false");
    stage.set("gi.gather.cache_bounce", "true");
    stage.method(true);
    let gather_pic = stage.picture();
    assert!(sound(&gather_pic), "gather irradiance: finite");
    let gather_mean = mean(&gather_pic);

    // Smoke-test `history` and `traced_mismatch` debug overlays on the live GPU.
    stage.set("gi.debug", "history");
    stage.run(10);
    let hist_pic = stage.picture();
    assert!(sound(&hist_pic), "gi.debug = history: every pixel finite");

    stage.set("gi.debug", "traced_mismatch");
    stage.run(5);
    let mismatch_pic = stage.picture();
    assert!(sound(&mismatch_pic), "gi.debug = traced_mismatch: every pixel finite");

    // Accumulate unbiased 8-bounce Lambertian path-traced ground truth (`gi.debug = reference`).
    stage.set("gi.debug", "reference");
    stage.run(200);
    let ref_pic = stage.picture();
    assert!(sound(&ref_pic), "gi.debug = reference: every pixel finite");
    let ref_mean = mean(&ref_pic);
    let ratio = gather_mean / ref_mean.max(1e-3);
    println!(
        "reference parity (doorway room): gather {gather_mean:.1}, reference (200 spp, 8 bounces) {ref_mean:.1}, ratio {ratio:.3}"
    );
    assert!(ref_mean > 400.0, "reference path tracer captures multi-bounce room light ({ref_mean:.1})");
    assert!(
        (0.70..=1.40).contains(&ratio),
        "gather ({gather_mean:.1}) agrees with unbiased reference ({ref_mean:.1}), ratio {ratio:.3}"
    );
}

/// The normal prepass comes with the gather and goes with it, and a view that had its own keeps it.
#[test]
fn the_gather_asks_for_normals_while_it_runs() {
    let mut app = App::new();
    app.insert_resource(GiSupport(true)).init_resource::<GiRuntimeConfig>().add_systems(Update, crate::gather_normals);
    app.world_mut().spawn(GiCascades::default());
    let base = |normal| ol_sky_bevy::ViewPrepassBase { normal, ..default() };
    let plain = app.world_mut().spawn((RenderPathCamera, base(false))).id();
    let own = app.world_mut().spawn((RenderPathCamera, base(true))).id();
    let normals = |app: &App| [plain, own].map(|e| app.world().get::<ol_sky_bevy::ViewPrepassBase>(e).expect("the view").normal);
    for on in [false, true, false] {
        app.world_mut().resource_mut::<GiRuntimeConfig>().gather.enabled = on;
        app.update();
        assert_eq!(normals(&app), [on, true], "gather {on}");
    }
    for on in [false, true, false] {
        app.world_mut().resource_mut::<GiRuntimeConfig>().reflections_enabled = on;
        app.update();
        assert_eq!(normals(&app), [on, true], "reflections {on}");
    }
}

/// Forward+ glossy reflections (`gi.reflections.enabled`): a smooth glossy floor (`roughness = 0.08`)
/// indoors facing a bright red emissive wall reflects visibly red specular radiance when enabled vs
/// dark when disabled, with zero NaNs/Infs across the whole frame.
#[test]
fn glossy_floor_reflects_bright_red_wall_indoors() {
    let Some(mut stage) = Stage::new(Front::Sealed) else { return };
    {
        let world = stage.app.world_mut();
        // Smooth dark dielectric/metallic glossy floor (`perceptual_roughness = 0.08`) so diffuse is negligible
        // and any bright red signal on the floor comes purely from glossy reflections.
        let floor_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.02, 0.02, 0.02),
            metallic: 0.9,
            perceptual_roughness: 0.08,
            ..default()
        });
        let red_wall_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.8, 0.05, 0.05),
            emissive: LinearRgba::rgb(400.0, 10.0, 10.0),
            perceptual_roughness: 0.9,
            ..default()
        });
        let mut floor_mesh = Mesh::from(Cuboid::from_size(Vec3::new(3.8, 0.04, 4.6)));
        floor_mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; floor_mesh.count_vertices()]);
        floor_mesh.asset_usage = RenderAssetUsages::default();
        let floor_mesh = world.resource_mut::<Assets<Mesh>>().add(floor_mesh);
        world.spawn((
            Mesh3d(floor_mesh.clone()),
            RaytracingMesh3d(floor_mesh),
            MeshMaterial3d(floor_mat),
            Transform::from_xyz(0.0, 0.02, 0.0),
        ));
        let mut wall_mesh = Mesh::from(Cuboid::from_size(Vec3::new(3.6, 2.6, 0.08)));
        wall_mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; wall_mesh.count_vertices()]);
        wall_mesh.asset_usage = RenderAssetUsages::default();
        let wall_mesh = world.resource_mut::<Assets<Mesh>>().add(wall_mesh);
        world.spawn((
            Mesh3d(wall_mesh.clone()),
            RaytracingMesh3d(wall_mesh),
            MeshMaterial3d(red_wall_mat),
            Transform::from_xyz(0.0, 1.4, -2.35),
        ));
    }

    // Normal PBR shading (`gi.debug = off`) looking down at the glossy floor toward the red wall.
    stage.set("gi.debug", "off");
    stage.set("gi.gather.enabled", "true");
    stage.set("gi.gather.world_cache", "true");
    stage.look(Vec3::new(0.0, 1.2, 1.8), Vec3::new(0.0, 0.04, -0.4));

    stage.set("gi.reflections.enabled", "false");
    stage.ready();
    stage.run(40);
    let pic_off = stage.picture();
    assert!(sound(&pic_off), "reflections off: every pixel finite");

    stage.set("gi.reflections.enabled", "true");
    stage.ready();
    stage.run(60);
    let pic_on = stage.picture();
    assert!(sound(&pic_on), "reflections on: every pixel finite");

    // Sample the center 16x16 patch of the glossy floor.
    let floor_rgb = |p: &Picture| -> [f32; 3] {
        let mut sum = [0.0_f32; 3];
        let mut n = 0.0_f32;
        for y in (SIZE.y / 2 - 8)..(SIZE.y / 2 + 8) {
            for x in (SIZE.x / 2 - 8)..(SIZE.x / 2 + 8) {
                let c = p[(y * SIZE.x + x) as usize];
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
                n += 1.0;
            }
        }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    };
    let off = floor_rgb(&pic_off);
    let on = floor_rgb(&pic_on);
    println!("glossy floor indoor reflection: off={off:?}, on={on:?}");
    assert!(on[0] > off[0] + 1.0, "glossy reflections add strong red reflection on floor (on={on:?}, off={off:?})");
    assert!(on[0] > on[1] * 2.0 && on[0] > on[2] * 2.0, "reflected color is visibly red (on={on:?})");
}

/// Fast 45-degree camera turn onto an indirect-lit wall leaves neither bright grains nor dark
/// blotchy islands on frames 1-2 (SVGF `history_fix` + symmetric `sigma` + age-ramped `lum_w`).
#[test]
fn a_fast_camera_turn_has_no_dark_blotch_islands() {
    let Some(mut stage) = Stage::new(Front::Door) else { return };
    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.speck_guard", "true");
    let eye = Vec3::new(0.0, 1.4, 0.8);
    let toward = |degrees: f32| eye + Quat::from_rotation_y(degrees.to_radians()) * Vec3::NEG_Z;
    let (before, after) = (toward(45.0), toward(0.0));

    stage.look(eye, after);
    stage.method(true);
    let settled = stage.picture();
    assert!(sound(&settled), "fast turn settled: finite");

    stage.look(eye, before);
    stage.run(60);
    let film = stage.film(16, |s| s.look(eye, after));
    let change: Vec<f32> = film
        .windows(2)
        .map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| (a[0] - b[0]).abs()).sum())
        .collect();
    let most = change.iter().copied().fold(0.0, f32::max);
    let first = change.iter().position(|c| *c > most * 0.3).expect("the 45 deg turn shows") + 1;

    let cell = |p: &Picture, x: u32, y: u32| {
        let c = p[((y * 3 + 1) * SIZE.x + x * 3 + 1) as usize];
        (c[0] + c[1] + c[2]) / 3.0
    };
    for frame in [1usize, 2, 4] {
        let p = &film[first + frame - 1];
        assert!(sound(p), "fast 45 deg turn frame {frame}: finite");
        let g = grains(p, &settled);
        let mut ratios = Vec::new();
        let mut dark = 0usize;
        for y in 4..38 {
            for x in 37..60 {
                let s = cell(&settled, x, y);
                if s < 1.0 {
                    continue;
                }
                let r = cell(p, x, y) / s;
                if r < 0.40 {
                    dark += 1;
                }
                ratios.push(r);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let n = ratios.len().max(1) as f32;
        let avg = ratios.iter().sum::<f32>() / n;
        let std = (ratios.iter().map(|r| (r - avg).powi(2)).sum::<f32>() / n).sqrt();
        let cv = std / avg.max(1e-4);
        #[allow(clippy::cast_precision_loss)]
        let dark_pct = dark as f32 / n * 100.0;
        println!(
            "fast 45 deg turn, frame {frame}: over_ring={}, dark(<40%)={dark}/{} ({dark_pct:.2}%), ratio mean={avg:.3}, blotch CV={cv:.3}",
            g.over_ring,
            ratios.len()
        );
        assert_eq!(g.over_ring, 0, "fast 45 deg turn frame {frame}: zero bright grains");
        assert!(dark_pct < 2.0, "fast 45 deg turn frame {frame}: no dark blotch islands ({dark_pct:.2}%)");
        assert!(cv < 0.22, "fast 45 deg turn frame {frame}: smooth spatial uniformity (CV={cv:.3})");
    }
}

/// Stationary camera looking at an indirect-lit white wall 8 m away holds steady with minimal
/// per-pixel shimmer (deterministic cell center + calmer 64-sample `world_cache`).
#[test]
fn a_distant_still_wall_does_not_shimmer() {
    let Some(mut stage) = Stage::new(Front::Open) else { return };
    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.speck_guard", "true");
    // Back wall is at z = -2.5; eye at z = 5.5 places the shaded white wall 8.0 m from the camera.
    stage.look(Vec3::new(0.0, 1.4, 5.5), Vec3::new(0.0, 1.4, -ROOM.z * 0.5));
    stage.method(true);

    let frames = stage.film(45, |_| {});
    let start = frames.len().saturating_sub(40);
    let seq = &frames[start..];
    assert!(seq.len() >= 30, "captured enough still frames");

    let mut patch_means: Vec<f64> = Vec::with_capacity(seq.len());
    let mut pixel_step_sum = 0.0_f64;
    let mut pixel_lum_sum = 0.0_f64;
    let mut pixel_pairs = 0_u64;
    let lum = |c: [f32; 3]| (c[0] + c[1] + c[2]) / 3.0;

    for (idx, p) in seq.iter().enumerate() {
        assert!(sound(p), "still 8 m wall frame {idx}: finite");
        let mut s = 0.0_f64;
        let mut c = 0_u64;
        for y in (SIZE.y / 2 - 12)..(SIZE.y / 2 + 12) {
            for x in (SIZE.x / 2 - 12)..(SIZE.x / 2 + 12) {
                let l = f64::from(lum(p[(y * SIZE.x + x) as usize]));
                s += l;
                c += 1;
                if idx > 0 {
                    let prev = f64::from(lum(seq[idx - 1][(y * SIZE.x + x) as usize]));
                    pixel_step_sum += (l - prev).abs();
                    pixel_lum_sum += l;
                    pixel_pairs += 1;
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        patch_means.push(s / c as f64);
    }

    #[allow(clippy::cast_precision_loss)]
    let mean_patch = patch_means.iter().sum::<f64>() / patch_means.len() as f64;
    #[allow(clippy::cast_precision_loss)]
    let patch_step = patch_means.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f64>() / (patch_means.len() - 1) as f64;
    let pixel_shimmer = (pixel_step_sum / pixel_lum_sum.max(1e-6)) * 100.0;
    let patch_shimmer = (patch_step / mean_patch.max(1e-6)) * 100.0;
    println!(
        "still 8 m white wall ({} frames, {} px pairs): mean={mean_patch:.1}, per-pixel frame-to-frame={pixel_shimmer:.3}%, patch frame-to-frame={patch_shimmer:.3}%",
        seq.len(),
        pixel_pairs
    );
    assert!(mean_patch > 50.0, "8 m white wall is lit by indirect bounce ({mean_patch:.1})");
    assert!(pixel_shimmer < 2.5, "8 m white wall per-pixel shimmer is low ({pixel_shimmer:.3}%)");
    assert!(patch_shimmer < 0.8, "8 m white wall patch shimmer is calm ({patch_shimmer:.3}%)");
}

fn halton(mut index: u16, base: u16) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let b = f32::from(base);
    while index > 0 {
        f /= b;
        r += f * f32::from(index % base);
        index /= base;
    }
    r
}

fn step_temporal_jitter(stage: &mut Stage, phase: u32) {
    use bevy::render::camera::TemporalJitter;
    let idx = u16::try_from((phase % 16) + 1).unwrap_or(1);
    let offset = Vec2::new(halton(idx, 2) - 0.5, halton(idx, 3) - 0.5);
    stage.app.world_mut().entity_mut(stage.camera).insert(TemporalJitter { offset });
}

fn spawn_emissive_corridor(stage: &mut Stage, hi_size: UVec2) {
    let world = stage.app.world_mut();
    let mut hi_img = Image::new_target_texture(hi_size.x, hi_size.y, TextureFormat::Rgba16Float, None);
    hi_img.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let hi_target = world.resource_mut::<Assets<Image>>().add(hi_img);
    world.entity_mut(stage.camera).insert(RenderTarget::Image(hi_target.clone().into()));
    stage.target = hi_target;

    let wall_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::linear_rgb(0.25, 0.22, 0.18),
        perceptual_roughness: 1.0,
        reflectance: 0.0,
        ..default()
    });
    let panel_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::rgb(320.0, 270.0, 210.0),
        ..default()
    });
    let add_box = |world: &mut World, size: Vec3, at: Vec3, mat: Handle<StandardMaterial>| {
        let mut m = Mesh::from(Cuboid::from_size(size));
        m.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; m.count_vertices()]);
        m.asset_usage = RenderAssetUsages::default();
        let h = world.resource_mut::<Assets<Mesh>>().add(m);
        world.spawn((Mesh3d(h.clone()), RaytracingMesh3d(h), MeshMaterial3d(mat), Transform::from_translation(at)));
    };
    for (size, at) in [
        (Vec3::new(3.6, 0.2, 30.4), Vec3::new(0.0, 9.9, -15.0)),
        (Vec3::new(3.6, 0.2, 30.4), Vec3::new(0.0, 13.6, -15.0)),
        (Vec3::new(0.2, 3.5, 30.4), Vec3::new(-1.7, 11.75, -15.0)),
        (Vec3::new(0.2, 3.5, 30.4), Vec3::new(1.7, 11.75, -15.0)),
        (Vec3::new(3.6, 3.9, 0.2), Vec3::new(0.0, 11.75, -30.1)),
        (Vec3::new(3.6, 3.9, 0.2), Vec3::new(0.0, 11.75, 0.1)),
    ] {
        add_box(world, size, at, wall_mat.clone());
    }
    for i in 0_u16..4 {
        let z = -3.5 - f32::from(i) * 7.5;
        add_box(world, Vec3::new(0.75, 0.04, 1.1), Vec3::new(0.0, 13.47, z), panel_mat.clone());
    }
}

fn decode_hi_picture(bytes: &[u8]) -> Picture {
    let value = |lo: u8, hi: u8| 2.0 * half(u16::from_le_bytes([lo, hi]));
    bytes.as_chunks::<8>().0.iter().map(|p| [value(p[0], p[1]), value(p[2], p[3]), value(p[4], p[5])]).collect()
}

fn take_hi_picture(stage: &mut Stage) -> Picture {
    let got: Arc<Mutex<Option<Vec<u8>>>> = Arc::default();
    let sink = got.clone();
    let reader = stage
        .app
        .world_mut()
        .spawn(Readback::texture(stage.target.clone()))
        .observe(move |done: On<ReadbackComplete>| *sink.lock().expect("hi pic") = Some(done.data.clone()))
        .id();
    for _ in 0..200 {
        stage.app.update();
        if got.lock().expect("hi pic").is_some() {
            break;
        }
    }
    stage.app.world_mut().despawn(reader);
    let bytes = got.lock().expect("hi pic").take().expect("hi picture came back");
    decode_hi_picture(&bytes)
}

/// Long 28 m x 3.2 m corridor lit by untagged ceiling emissive panels (directly matching `0-hall`
/// in `level-light-hall`: grazing corridor walls/floor/ceiling out to 28 m, 480x270 -> 160x90 cells)
/// under TAA/DLSS `TemporalJitter` and continuous camera movement: moving/panning down the hall must
/// not produce dark blotchy clouds or distant grazing wall shimmer (BG-693).
#[test]
fn bg693_sparse_bounce_camera_move_has_no_dark_blotches() {
    let hi_size = UVec2::new(480, 270);
    let Some(mut stage) = Stage::new(Front::Sealed) else { return };
    stage.set_sun_illuminance(0.0);
    spawn_emissive_corridor(&mut stage, hi_size);

    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.speck_guard", "true");
    let eye_end = Vec3::new(0.35, 11.6, -2.5);
    let target_end = Vec3::new(-0.2, 11.4, -28.0);

    // Build ground-truth smooth reference at `eye_end -> target_end` by averaging 16 settled frames.
    stage.look(eye_end, target_end);
    stage.method(true);
    let mut ref_avg = vec![[0.0_f32; 3]; (hi_size.x * hi_size.y) as usize];
    for _ in 0..16 {
        let pic = take_hi_picture(&mut stage);
        for (acc, px) in ref_avg.iter_mut().zip(&pic) {
            acc[0] += px[0] / 16.0;
            acc[1] += px[1] / 16.0;
            acc[2] += px[2] / 16.0;
        }
    }

    // Now start turned toward the left wall (`yaw +50 deg`, so most of the deep corridor is off-screen),
    // wait 70 frames with TemporalJitter so corridor world_cache cells expire, then pan + walk into `eye_end -> target_end`!
    let eye_start = Vec3::new(-0.45, 11.6, -1.2);
    let target_start = eye_start + Quat::from_rotation_y(52.0_f32.to_radians()) * Vec3::NEG_Z;
    stage.look(eye_start, target_start);
    for i in 0..70 {
        step_temporal_jitter(&mut stage, i);
        stage.app.update();
    }

    // Smooth 6-frame camera pan + translation onto `eye_end -> target_end` (just like mouse+WASD movement in 0-hall),
    // followed by 8 frames holding `eye_end -> target_end` with TemporalJitter!
    for i in 1..=6 {
        #[allow(clippy::cast_precision_loss)]
        let t = i as f32 / 6.0;
        stage.look(eye_start.lerp(eye_end, t), target_start.lerp(target_end, t));
        step_temporal_jitter(&mut stage, 150 + i);
        stage.app.update();
    }

    let got: Arc<Mutex<Vec<Picture>>> = Arc::default();
    let sink = got.clone();
    let reader = stage
        .app
        .world_mut()
        .spawn(Readback::texture(stage.target.clone()))
        .observe(move |done: On<ReadbackComplete>| sink.lock().expect("film").push(decode_hi_picture(&done.data)))
        .id();
    for i in 0..10 {
        stage.look(eye_end, target_end);
        step_temporal_jitter(&mut stage, 200 + i);
        stage.app.update();
    }
    stage.app.world_mut().despawn(reader);
    let film = std::mem::take(&mut *got.lock().expect("film"));
    assert!(film.len() >= 6, "captured post-move corridor frames");

    let cell = |p: &Picture, x: u32, y: u32| {
        let c = p[((y * 3 + 1) * hi_size.x + x * 3 + 1) as usize];
        (c[0] + c[1] + c[2]) / 3.0
    };
    for &frame in &[0usize, 1, 3, 5] {
        let p = &film[frame];
        assert!(p.iter().flatten().all(|v| v.is_finite()), "corridor post-move frame {frame}: finite");
        let mut ratios = Vec::new();
        let mut dark = 0usize;
        for y in 12..78 {
            for x in 16..144 {
                let s = cell(&ref_avg, x, y);
                if s >= 0.5 {
                    let r = cell(p, x, y) / s;
                    dark += usize::from(r < 0.50);
                    ratios.push(r);
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let n = ratios.len().max(1) as f32;
        let avg = ratios.iter().sum::<f32>() / n;
        let std = (ratios.iter().map(|r| (r - avg).powi(2)).sum::<f32>() / n).sqrt();
        let cv = std / avg.max(1e-4);
        #[allow(clippy::cast_precision_loss)]
        let dark_pct = dark as f32 / n * 100.0;
        println!(
            "30m corridor move + jitter, post-move+{frame}: count={}, dark(<50%)={dark} ({dark_pct:.2}%), ratio mean={avg:.3}, blotch CV={cv:.3}",
            ratios.len()
        );
        assert!(dark_pct < 3.0, "30m corridor post-move+{frame}: dark blotchy clouds ({dark_pct:.2}%)");
        assert!(cv < 0.18, "30m corridor post-move+{frame}: blotchy spatial variance (CV={cv:.3})");
    }
}

/// Distant narrow bright indirect-lit feature (~3.8 px = 1..2 gather cells wide at 14 m) under
/// stationary camera + DLSS/TAA `TemporalJitter` must not strobe-flicker as subpixel jitter toggles
/// 1 vs 2 cell centers across the feature (BG-693 "far flickering of bright places").
#[test]
fn bg693_distant_bright_feature_under_temporal_jitter_does_not_flicker() {
    let Some(mut stage) = Stage::new(Front::Sealed) else { return };
    {
        let world = stage.app.world_mut();
        // Expand sealed chamber backwards to z = -16 m with dark walls so background GI is dim (~1),
        // and place a narrow white pillar at z = -11.5 m lit by a shielded nearby bounce emitter.
        let dark_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.03, 0.03, 0.03),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        });
        let white_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.9, 0.9, 0.9),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        });
        let glow_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(8_000.0, 8_000.0, 8_000.0),
            ..default()
        });
        let add_box = |world: &mut World, size: Vec3, at: Vec3, mat: Handle<StandardMaterial>| {
            let mut m = Mesh::from(Cuboid::from_size(size));
            m.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; m.count_vertices()]);
            m.asset_usage = RenderAssetUsages::default();
            let h = world.resource_mut::<Assets<Mesh>>().add(m);
            world.spawn((Mesh3d(h.clone()), RaytracingMesh3d(h), MeshMaterial3d(mat), Transform::from_translation(at)));
        };
        // Dark tunnel extension from z = -2.4 to z = -16.0 (placed just inside the sealed room's -z opening;
        // build an enclosed dark hall around z in [-16, 2]).
        add_box(world, Vec3::new(8.0, 0.2, 20.0), Vec3::new(0.0, 5.0, -7.0), dark_mat.clone());
        add_box(world, Vec3::new(8.0, 0.2, 20.0), Vec3::new(0.0, 20.0, -7.0), dark_mat.clone());
        add_box(world, Vec3::new(0.2, 15.2, 20.0), Vec3::new(-4.0, 12.5, -7.0), dark_mat.clone());
        add_box(world, Vec3::new(0.2, 15.2, 20.0), Vec3::new(4.0, 12.5, -7.0), dark_mat.clone());
        add_box(world, Vec3::new(8.0, 15.2, 0.2), Vec3::new(0.0, 12.5, -16.9), dark_mat.clone());
        add_box(world, Vec3::new(8.0, 15.2, 0.2), Vec3::new(0.0, 12.5, 2.9), dark_mat.clone());
        // Narrow white vertical pillar at 14 m distance (~3.8 px wide at 192x128), slightly offset so
        // Halton jitter alternates 1 vs 2 gather cell centers (94.5 and 97.5) landing on the pillar.
        add_box(world, Vec3::new(0.36, 4.0, 0.30), Vec3::new(0.02, 13.2, -11.5), white_mat);
        // Symmetric pair of shielded lamps above and below y = 13.2 so vertical gradient dI/dy == 0 at y = 13.2
        // while leaving the sightline to (0, 13.2, -11.5) completely unobstructed.
        for dy in [-0.85_f32, 0.85] {
            add_box(world, Vec3::new(0.30, 0.30, 0.06), Vec3::new(0.02, 13.2 + dy, -10.9), glow_mat.clone());
            add_box(world, Vec3::new(0.36, 0.36, 0.06), Vec3::new(0.02, 13.2 + dy, -10.82), dark_mat.clone());
        }
    }

    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.speck_guard", "true");
    stage.look(Vec3::new(0.0, 13.2, 2.5), Vec3::new(0.0, 13.2, -11.5));
    stage.method(true);
    for i in 0..90 {
        step_temporal_jitter(&mut stage, i);
        stage.app.update();
    }

    let got: Arc<Mutex<Vec<Picture>>> = Arc::default();
    let sink = got.clone();
    let reader = stage
        .app
        .world_mut()
        .spawn(Readback::texture(stage.target.clone()))
        .observe(move |done: On<ReadbackComplete>| sink.lock().expect("film").push(decode(&done.data)))
        .id();
    for i in 0..36 {
        step_temporal_jitter(&mut stage, 200 + i);
        stage.app.update();
    }
    stage.app.world_mut().despawn(reader);
    let film = std::mem::take(&mut *got.lock().expect("film"));
    let seq = &film[film.len().saturating_sub(32)..];
    assert!(seq.len() >= 24, "captured jittered sequence");

    // Measure the dead-center column of the distant bright pillar (`x = SIZE.x / 2 = 96`, `y in 60..68`),
    // which stays strictly inside the 3.8-px pillar across all [-0.5, 0.5] jitter phases.
    let mut vals = Vec::with_capacity(seq.len());
    for (idx, p) in seq.iter().enumerate() {
        assert!(sound(p), "distant bright feature frame {idx}: finite");
        let mut s = 0.0_f32;
        let mut count = 0.0_f32;
        for y in 58..66 {
            let c = p[(y * SIZE.x + SIZE.x / 2) as usize];
            s += (c[0] + c[1] + c[2]) / 3.0;
            count += 1.0;
        }
        vals.push(s / count);
    }
    #[allow(clippy::cast_precision_loss)]
    let avg = vals.iter().sum::<f32>() / vals.len() as f32;
    let low = vals.iter().copied().fold(f32::MAX, f32::min);
    let high = vals.iter().copied().fold(0.0_f32, f32::max);
    #[allow(clippy::cast_precision_loss)]
    let step = vals.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / (vals.len() - 1) as f32;
    let range_pct = (high - low) / avg.max(1e-4) * 100.0;
    let step_pct = step / avg.max(1e-4) * 100.0;
    println!(
        "distant bright pillar under TemporalJitter: mean={avg:.2}, min={low:.2}, max={high:.2}, range={range_pct:.1}%, frame-to-frame={step_pct:.2}%"
    );
    assert!(avg > 10.0, "distant bright pillar receives strong bounce ({avg:.2})");
    assert!(
        range_pct < 35.0 && step_pct < 12.0,
        "distant bright feature flickers under TemporalJitter (range={range_pct:.1}%, step={step_pct:.2}%)"
    );
}

/// Corner shadow near an open sky gap (`GATHER_SKY_DISTANCE = 60,000 m` on sky rays vs `0.2 m` on
/// corner hits) during a continuous smooth camera walk under `TemporalJitter` must not swim or
/// breathe as occasional sky rays mix into `moments.w` and `world_cache` LOD shifts (BG-693).
#[test]
fn bg693_corner_shadow_near_open_sky_does_not_swim() {
    let Some(mut stage) = Stage::new(Front::Open) else { return };
    {
        let world = stage.app.world_mut();
        // Dark occluding fin right beside the back-left corner (`x = -0.9`) creating a sharp indirect
        // contact-shadow gradient right next to rays escaping out `Front::Open` to the sky (`60,000 m`).
        let dark_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
            base_color: Color::linear_rgb(0.02, 0.02, 0.02),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        });
        let mut fin = Mesh::from(Cuboid::from_size(Vec3::new(0.14, 2.8, 1.4)));
        fin.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0_f32, 0.0, 0.0, 1.0]; fin.count_vertices()]);
        fin.asset_usage = RenderAssetUsages::default();
        let fin = world.resource_mut::<Assets<Mesh>>().add(fin);
        world.spawn((
            Mesh3d(fin.clone()),
            RaytracingMesh3d(fin),
            MeshMaterial3d(dark_mat),
            Transform::from_xyz(-0.9, 1.4, -1.8),
        ));
    }

    stage.set("gi.gather.world_cache", "true");
    stage.set("gi.gather.speck_guard", "true");
    // Fixed 3D world point on the back wall inside the corner contact-shadow penumbra, kept at screen
    // center by `looking_at(spot)` throughout a continuous 36-frame lateral/forward camera walk + jitter!
    let spot = Vec3::new(-0.74, 1.4, -ROOM.z * 0.5);
    let eye_at = |t: f32| Vec3::new(-0.55 + 1.10 * t, 1.4 + 0.15 * t, 2.2 - 1.4 * t);
    stage.look(eye_at(0.0), spot);
    step_temporal_jitter(&mut stage, 0);
    stage.method(true);
    for i in 1..=30 {
        step_temporal_jitter(&mut stage, i);
        stage.app.update();
    }

    let got: Arc<Mutex<Vec<Picture>>> = Arc::default();
    let sink = got.clone();
    let reader = stage
        .app
        .world_mut()
        .spawn(Readback::texture(stage.target.clone()))
        .observe(move |done: On<ReadbackComplete>| sink.lock().expect("walk film").push(decode(&done.data)))
        .id();
    let walk_frames = 36_u16;
    for i in 0..walk_frames {
        let t = f32::from(i) / f32::from(walk_frames - 1);
        stage.look(eye_at(t), spot);
        step_temporal_jitter(&mut stage, 100 + u32::from(i));
        stage.app.update();
    }
    stage.app.world_mut().despawn(reader);
    let seq = std::mem::take(&mut *got.lock().expect("walk film"));
    assert!(seq.len() >= 28, "captured walking sequence");

    // Because every frame looks directly at `spot`, the center 5x5 px patch tracks the exact same 3D
    // corner penumbra point while moving across screen motion vectors, `world_cache` LODs, and jitter!
    let patch_lum = |p: &Picture| -> f32 {
        let mut s = 0.0_f32;
        for y in (SIZE.y / 2 - 2)..=(SIZE.y / 2 + 2) {
            for x in (SIZE.x / 2 - 2)..=(SIZE.x / 2 + 2) {
                let c = p[(y * SIZE.x + x) as usize];
                s += (c[0] + c[1] + c[2]) / 3.0;
            }
        }
        s / 25.0
    };
    let series: Vec<f32> = seq.iter().map(|p| {
        assert!(sound(p), "walking corner frame: finite");
        patch_lum(p)
    }).collect();
    #[allow(clippy::cast_precision_loss)]
    let avg = series.iter().sum::<f32>() / series.len() as f32;
    let lo = series.iter().copied().fold(f32::MAX, f32::min);
    let hi = series.iter().copied().fold(0.0_f32, f32::max);
    #[allow(clippy::cast_precision_loss)]
    let step = series.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / (series.len() - 1) as f32;
    let range_pct = (hi - lo) / avg.max(1e-4) * 100.0;
    let step_pct = step / avg.max(1e-4) * 100.0;
    println!(
        "walking corner shadow near open sky + jitter: mean={avg:.2}, min={lo:.2}, max={hi:.2}, swim range={range_pct:.2}%, frame-to-frame={step_pct:.2}%"
    );
    assert!(avg > 10.0, "corner penumbra is indirect-lit ({avg:.2})");
    assert!(
        range_pct < 12.0 && step_pct < 2.5,
        "corner GI swims while walking (range={range_pct:.2}%, step={step_pct:.2}%)"
    );
}
