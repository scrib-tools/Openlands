//! Ground with joints and bumps finer than a step: the drawn body rides over it, and the feet lose no speed on it (BG-529: a
//! floor of flagstones, 1 to 2.5 cm above their joints, shook the first-person eye).

use super::*;

/// Flagstones `high` over their bed from x = 1 on, their sides `steep` radians: joints 6 cm wide at the bottom, every 0.45 m.
fn flagstones(high: f32, steep: f32) -> World {
    let mut world = World::new();
    let (run, bed) = (high / steep.tan(), 0.06);
    let (mut at, mut verts, mut tris) = (1.0f32, Vec::new(), Vec::new());
    while at < 12.0 {
        let xs = [(at, 0.0), (at + run, high), (at + 0.45 - bed - run, high), (at + 0.45 - bed, 0.0)];
        let first = u32::try_from(verts.len()).unwrap();
        for (x, y) in xs {
            verts.extend([[x, y, -2.0], [x, y, 2.0]]);
        }
        for k in 0..3 {
            let i = first + 2 * k;
            tris.extend([i, i + 1, i + 2, i + 1, i + 3, i + 2]);
        }
        at += 0.45;
    }
    let mut mesh = CollisionBuilder::new(1e-4);
    mesh.add(&verts, &tris, Affine3A::IDENTITY, SurfaceId(5));
    world.statics.insert(&shape(&mesh.finish()), WorldTransform::from_pos(WorldPos::ORIGIN));
    world
}

/// Over `world` along x at `speed` for `secs` once up to speed: most the drawn height moved in a tick, the feet's own, and
/// the least speed, metres and seconds.
fn over(world: &World, speed: f32, secs: f32) -> (f32, f32, f32) {
    let mut loco = Locomotion::new(p(0.0, 0.0, 0.0), FRAC_PI_2);
    // Already at speed: what slows it is the ground, not its own start.
    loco.motion.velocity = Vec3::X * speed;
    let (mut last, mut drawn, mut feet, mut slowest) = (None::<(Vec3, f32)>, 0.0f32, 0.0f32, f32::MAX);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    walk(world, &mut loco, toward(Vec3::X * speed), &MoverParams::default(), (secs / DT) as usize, |l| {
        let (at, y) = (xyz(l.position), xyz(l.render_position()).y);
        if let Some((was, was_y)) = last.replace((at, y)).filter(|(was, _)| was.x > 1.5) {
            assert!(l.grounded.is_some(), "it stays on the ground at {at}");
            (drawn, feet) = (drawn.max((y - was_y).abs()), feet.max((at.y - was.y).abs()));
            slowest = slowest.min((at.x - was.x) / DT);
        }
    });
    (drawn, feet, slowest)
}

#[test]
fn joints_between_flagstones_do_not_shake_the_drawn_body() {
    for high in [0.005, 0.01, 0.018, 0.025] {
        for steep in [45.0f32, 60.0, 85.0] {
            for speed in [1.6, 4.5] {
                let (drawn, feet, slowest) = over(&flagstones(high, steep.to_radians()), speed, 2.0);
                println!("{:.0} mm, sides {steep} deg, {speed} m/s: feet {:.1} mm a tick, drawn {:.2}, slowest {slowest:.2} m/s", high * 1e3, feet * 1e3, drawn * 1e3);
                assert!(drawn < 0.004, "{high} m, {steep} deg, {speed} m/s: the drawn body jumps {drawn} m in a tick");
                assert!(slowest > speed * 0.95, "{high} m, {steep} deg, {speed} m/s: slowed to {slowest}");
            }
        }
    }
}

/// A ramp is no unevenness: the drawn body goes with the feet.
#[test]
fn a_ramp_is_followed_without_a_lag() {
    let mut world = World::new();
    world.add_ramp(1.0, 0.4);
    let mut loco = Locomotion::new(p(0.0, 0.0, 0.0), FRAC_PI_2);
    let mut lag = 0.0f32;
    walk(&world, &mut loco, toward(Vec3::X * 3.0), &MoverParams::default(), 130, |l| {
        if xyz(l.position).x > 3.0 {
            lag = lag.max(l.height_offset.abs());
        }
    });
    assert!(xyz(loco.position).x > 5.0 && lag < 0.002, "{lag} m behind the feet at {}", xyz(loco.position));
}
