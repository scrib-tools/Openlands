//! BG-679 on a GPU: a multiplying pane in front of a bright street, seen from a room without any light.

use std::sync::{Arc, Mutex};

use bevy::camera::{Hdr, RenderTarget};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;

use crate::nif_surface;

/// Three strips of an unlit background (0.8 linear): bare, behind the NIF's pane, behind the same pane lit as Bevy
/// would by itself. The pane passes its tint's share of each channel; the lit one is black, no light being on it.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_pane_in_a_dark_room_colours_the_street_and_does_not_black_it_out() {
    const SIZE: u32 = 96;
    const STREET: f32 = 0.8;
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .insert_resource(GlobalAmbientLight::NONE);
    let nif = mw_nif::Material {
        alpha_mode: mw_nif::AlphaMode::Multiply { doubled: false },
        diffuse: [0.5, 1.0, 0.25],
        alpha: 0.4,
        ..mw_nif::Material::default()
    };
    let tint = Vec3::from_array(nif.tint().unwrap());
    let pane = nif_surface(&nif, &ol_vfs::Vfs::builder().build()).to_material(|_, _, _| None);
    let world = app.world_mut();
    let mut image = Image::new_target_texture(SIZE, SIZE, TextureFormat::Rgba32Float, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = world.resource_mut::<Assets<Image>>().add(image);
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let (street, strip) = (meshes.add(Rectangle::new(6.0, 6.0)), meshes.add(Rectangle::new(1.0, 3.0)));
    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
    let bright = materials.add(StandardMaterial { base_color: Color::linear_rgb(STREET, STREET, STREET), unlit: true, ..default() });
    let (unlit, lit) = (materials.add(pane.clone()), materials.add(StandardMaterial { unlit: false, ..pane }));
    world.spawn((Mesh3d(street), MeshMaterial3d(bright), Transform::from_xyz(0.0, 0.0, -1.0)));
    world.spawn((Mesh3d(strip.clone()), MeshMaterial3d(unlit), Transform::default()));
    world.spawn((Mesh3d(strip), MeshMaterial3d(lit), Transform::from_xyz(1.0, 0.0, 0.0)));
    // 3 x 3 m of the scene: 32 pixels a metre, the strips' middles at pixels 16, 48 and 80.
    let view = OrthographicProjection { scaling_mode: bevy::camera::ScalingMode::Fixed { width: 3.0, height: 3.0 }, ..OrthographicProjection::default_3d() };
    world.spawn((
        Camera3d::default(),
        Hdr,
        RenderTarget::Image(target.clone().into()),
        Projection::Orthographic(view),
        Transform::from_xyz(0.0, 0.0, 5.0),
        (Msaa::Off, Tonemapping::None),
    ));
    let pixels = Arc::new(Mutex::new(Vec::<u8>::new()));
    let out = pixels.clone();
    world.spawn(Readback::texture(target)).observe(move |read: On<ReadbackComplete>| out.lock().unwrap().clone_from(&read.data));
    app.finish();
    app.cleanup();
    for _ in 0..200 {
        app.update();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let data = pixels.lock().unwrap();
    assert!(!data.is_empty(), "the picture was never read back");
    let at = |x: u32| {
        let i = ((SIZE / 2 * SIZE + x) * 16) as usize;
        Vec3::from_array([0, 4, 8].map(|c| f32::from_le_bytes(data[i + c..i + c + 4].try_into().unwrap())))
    };
    let (bare, through, black) = (at(16), at(48), at(80));
    println!("street {bare}, through the pane {through}, through the pane lit {black}");
    assert!((bare - Vec3::splat(STREET)).abs().max_element() < 0.01);
    assert!((through - STREET * tint).abs().max_element() < 0.01, "the street times the tint {tint}");
    assert!(black.max_element() < 0.05 * STREET, "what a lit multiply would do");
}
