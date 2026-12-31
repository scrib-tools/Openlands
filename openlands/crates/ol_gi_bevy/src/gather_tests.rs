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
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::render_resource::{PipelineCache, TextureFormat, TextureUsages};
use bevy::render::RenderApp;
use bevy::window::ExitCondition;
use ol_sky_bevy::RenderPathCamera;
use ol_tunables_bevy::{SetBy, SetTunable, TunablesPlugin};

use crate::{GiCascades, GiPlugin, GiRuntimeConfig, GiSupport, GiTraced, RaytracingMesh3d};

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
    stage.set("gi.gather.cache_bounce", "false");
    stage.method(true);
    let first = stage.picture();
    // Outside, to know the picture is lit at all.
    stage.look(Vec3::new(0.0, 2.0, 12.0), Vec3::new(0.0, 1.0, 2.6));
    stage.run(SETTLE);
    let outside = stage.picture();
    for (name, p) in [("old", &old), ("new, bounces from the probes", &new), ("new, probes asked by a ray", &asked), ("new, first bounce only", &first), ("outside, new", &outside)] {
        println!("sealed box, {name}: mean {:.4}, worst {:.4}", mean(p), worst(p));
        assert!(sound(p), "{name}: every pixel is a number");
    }
    assert!(mean(&outside) > 100.0, "the gather lights what the sun reaches");
    assert!(mean(&new) < mean(&old), "less than the probes let in; what is left comes from them, at the ray's hit");
    assert!(mean(&asked) < mean(&old) * 0.01, "asked by a ray, no probe lights through a wall");
    assert!(mean(&first) < mean(&outside) * 1e-4, "no light through the walls on the first bounce");
}

#[test]
fn a_wall_keeps_its_light_when_the_camera_walks() {
    let Some(mut stage) = Stage::new(Front::Open) else { return };
    let spot = Vec3::new(0.4, 1.3, -ROOM.z * 0.5);
    let (a, b) = (Vec3::new(-1.0, 1.6, 1.0), Vec3::new(1.0, 1.6, 1.0));
    let mut change = Vec::new();
    for (name, gather, asks) in [("old", false, "false"), ("new", true, "false"), ("new, probes asked by a ray", true, "true")] {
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
    println!("wall point: old changes {:.2} %, new {:.2} %, new asking by a ray {:.2} %", change[0] * 100.0, change[1] * 100.0, change[2] * 100.0);
}

/// Light that really comes in keeps its further bounces: a room lit by one door, seen away from it.
#[test]
fn a_room_behind_a_door_keeps_its_bounces() {
    let Some(mut stage) = Stage::new(Front::Door) else { return };
    stage.look(Vec3::new(0.8, 1.5, 1.2), Vec3::new(-2.0, 1.4, -2.5));
    let mut light = Vec::new();
    for (name, gather, asks, bounces) in [
        ("old", false, "false", "true"),
        ("new", true, "false", "true"),
        ("new, probes asked by a ray", true, "true", "true"),
        ("new, first bounce only", true, "true", "false"),
    ] {
        stage.set("gi.gather.probe_rays", asks);
        stage.set("gi.gather.cache_bounce", bounces);
        stage.method(gather);
        let p = stage.picture();
        assert!(sound(&p), "{name}: every pixel is a number");
        println!("room with a door, {name}: mean {:.4}, worst {:.4}", mean(&p), worst(&p));
        light.push(mean(&p));
    }
    assert!(light[2] > light[3], "asked by a ray, the probes still add light to the first bounce");
}

/// Nobody moves and no light changes: how far the light on half a metre of shaded wall wanders, across from a small sunlit spot.
#[test]
fn a_wall_across_from_a_small_spot_holds_still() {
    let Some(mut stage) = Stage::new(Front::Hole) else { return };
    let wall = Vec3::new(-ROOM.x * 0.5, 1.0, -0.8);
    stage.look(wall + Vec3::X * 3.0, wall);
    for (name, gather, asks, bounces, relocation) in [
        ("old", false, "false", "true", "true"),
        ("old, probes never relocated", false, "false", "true", "false"),
        ("new, further bounces", true, "false", "true", "true"),
        ("new, further bounces asked by a ray", true, "true", "true", "true"),
        ("new, first bounce only", true, "true", "false", "true"),
    ] {
        stage.set("gi.relocation.enabled", relocation);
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
}
