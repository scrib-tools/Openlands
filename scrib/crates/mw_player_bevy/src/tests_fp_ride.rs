//! The first-person eye on a real ride: the game's player, rules, fixed ticks and camera rig, the last bake's body (skipped
//! without one), at an uneven frame rate round 130 fps. What the view does besides travelling must be one even motion.

use std::time::Duration;

use bevy_math::Affine3A;
use mw_combat::ol_tunables::Def;
use bevy_camera::{PerspectiveProjection, Projection};
use bevy_time::TimeUpdateStrategy;
use mw_graphs::first_person::builtin_first_person;
use ol_anim_bevy::{AnimLod, AnimTier, Animator, OlAnimPlugin};
use ol_camera::ViewChoice;
use ol_camera_bevy::{EyeAnchor, EyeBody, PlayerCamera, OlCameraPlugin};
use ol_console_bevy::ol_tunables_bevy::{Tunables, TunablesPlugin, Value};
use ol_level::Level;

use super::*;
use crate::avatar::PlayerFeed;
use crate::tests::{Statics, action, app_on, boxes, hold_key, mock, root, unmock};

/// An open floor, and what `objects` puts on it.
pub(crate) fn floor(objects: &str) -> Level {
    Level::parse(&format!(
        "(name: \"ride\", description: \"a floor\", cameras: [(name: \"start\", eye: (0.0, 2.0, 8.0), target: (0.0, 1.0, 0.0))], spawns: [(name: \"start\", at: (0.0, 0.0, 0.0))], objects: [(name: \"floor\", shape: Ground(size: (400.0, 400.0)), at: (0.0, 0.0, 0.0)), {objects}])"
    ))
    .expect("the floor parses")
}

/// The shipped hand poses, as the game loads them.
fn hand_poses(app: &mut App) {
    use ol_interaction_bevy::ol_interaction::data::{Vocabulary, register_kinds};
    use ol_records::RecordDb;
    let mut db = RecordDb::new();
    register_kinds(&mut db).expect("kinds");
    let mw = db.add_source("mw", &[]);
    ol_records::apply_record_file(&mut db, mw, &mw_base::GAME.text("records/object_use.ron"), ol_records::RecordFormat::Ron).expect("object_use.ron");
    app.add_message::<ol_interaction_bevy::ObjectUseChanged>();
    ol_interaction_bevy::rebuild_object_use_data(app.world_mut(), &db, &Vocabulary::default());
}

/// The player in first person on their drawn body.
pub(crate) struct Ride {
    pub app: App,
    pub player: Entity,
    pub cam: Entity,
    pub animator: Entity,
    frame: u16,
    at: f32,
    yaw: f32,
}

/// A frame of it, metres and radians.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seen {
    pub t: f32,
    pub root: Vec3,
    /// The eye from the root in the look's own frame: to the right, up, ahead.
    pub eye: Vec3,
    /// The same in world axes.
    pub eye_at: Vec3,
    pub yaw: f32,
    /// These eyes leave their own body out.
    pub in_body: bool,
    /// From the eye to its own drawn chest, metres.
    pub clear: f32,
    /// The near plane, and half its height and width, metres.
    pub near: Vec3,
    /// Over the look's own.
    pub pitch: f32,
    pub roll: f32,
    /// The drawn stride: phase, and the planted foot.
    pub stride: Option<(f32, f32)>,
}

impl Ride {
    pub fn new(level: &Level, set: &[(&str, f64)]) -> Option<Self> {
        Self::with_hands(level, set, &[])
    }

    /// `walls` (centre, half extents): what free hands lean on, as in the game.
    pub fn with_hands(level: &Level, set: &[(&str, f64)], walls: &[(Vec3, Vec3)]) -> Option<Self> {
        let asset = mw_testkit::last_humanoid()?;
        let (mut app, player) = app_on(level, 130, &mw_controls_bevy::keymap(), |app| {
            app.add_plugins((TunablesPlugin, OlAnimPlugin, AssetPlugin::default(), OlCameraPlugin::<Statics>::default()));
            mw_walkers_bevy::walkers::add_body_tunables(app);
            app.init_resource::<combat::PlayerView>();
            app.add_systems(RunFixedMainLoop, combat::face_view.in_set(ActionSystems::Gather));
            app.add_systems(PostUpdate, avatar::feed::<Statics>.in_set(ol_anim_bevy::AnimSystems::Probe));
            fp_eye::add(app, &builtin_first_person());
            fp_feel::add(app);
            if !walls.is_empty() {
                let ws = WorldspaceId::new("test");
                let mut physics = boxes(&walls.iter().map(|w| (w.0, w.1, Layer::STATIC)).collect::<Vec<_>>()).0;
                physics.worlds.set_active(Some(ws));
                app.insert_resource(physics);
                hand_poses(app);
                app.add_systems(PostUpdate, grip::feed.after(avatar::feed::<Statics>).in_set(ol_anim_bevy::AnimSystems::Probe));
            }
        });
        let mut t = app.world_mut().resource_mut::<Tunables>();
        for (name, v) in set {
            let id = t.0.id(name).unwrap_or_else(|| panic!("{name} is registered"));
            if t.0.set(id, Value::Float(*v)).is_err() {
                t.0.set(id, Value::Bool(*v > 0.0)).expect("a number or a switch");
            }
        }
        let animator = app.world_mut().spawn((Animator::new(asset), AnimLod::forced(AnimTier::A0), Transform::default(), ChildOf(player))).id();
        let mut feed = PlayerFeed::default();
        feed.animator = Some(animator);
        app.world_mut().entity_mut(player).insert((PlayerBody, feed, EyeAnchor::default(), EyeBody::default(), ol_interaction_bevy::ObjectUser { skeleton: "humanoid".into(), right_handed: true, tags: std::iter::empty().collect() }));
        let cam = app.world_mut().spawn((PlayerCamera::new(player), Transform::default(), Projection::Perspective(PerspectiveProjection { fov: 75f32.to_radians(), aspect_ratio: 16.0 / 9.0, ..Default::default() }))).id();
        app.world_mut().get_mut::<PlayerCamera>(cam).expect("the camera").set_view(ViewChoice::FirstPerson);
        let mut ride = Self { app, player, cam, animator, frame: 0, at: 0.0, yaw: 0.0 };
        ride.go(Vec2::ZERO, false, 0.5);
        Some(ride)
    }

    /// The mover the game spawns its player with (`crate::spawn_body`); the harness's own has the NPCs' springs, which take 1.7 m to
    /// stop from a run.
    fn on_the_players_springs(&mut self) {
        let params = feel::mover_params();
        // The speed of its jump goes by the same gravity, as `spawn_body` has it.
        self.app.world_mut().get_mut::<ActionCharacter>(self.player).expect("a character").params.gravity = params.gravity;
        self.app.world_mut().get_mut::<ActionBody>(self.player).expect("a body").params = params;
    }

    pub fn look(&mut self, yaw: f32, pitch_deg: f32) {
        self.yaw = yaw;
        self.app.world_mut().get_mut::<PlayerCamera>(self.cam).expect("the camera").set_look(Look::new(yaw, pitch_deg.to_radians()));
    }

    /// `secs` with the stick (x right, y along the look) held.
    pub fn go(&mut self, stick: Vec2, sprint: bool, secs: f32) -> Vec<Seen> {
        self.turn(stick, sprint, secs, 0.0)
    }

    /// The same, the look turning by `rate` rad/s.
    pub fn turn(&mut self, stick: Vec2, sprint: bool, secs: f32, rate: f32) -> Vec<Seen> {
        let mut seen = Vec::new();
        self.drive(secs, |ride, _, dt| {
            if rate != 0.0 {
                let yaw = ride.yaw + rate * dt;
                ride.look(yaw, 0.0);
            }
            (stick, sprint)
        }, |ride| seen.push(ride.seen()));
        seen
    }

    /// `secs` of frames: before each `ask` turns the look and gives the stick and the sprint (from the seconds gone and the frame's
    /// own), after it `see` reads what came of it.
    pub fn drive(&mut self, secs: f32, mut ask: impl FnMut(&mut Self, f32, f32) -> (Vec2, bool), mut see: impl FnMut(&mut Self)) {
        let pad = action(&mut self.app, PlayerAction::Stick);
        let from = self.at;
        while self.at < from + secs {
            // 5.9 to 9.5 ms, no pattern that beats with the ticks.
            self.frame += 1;
            let dt = 0.0077 + 0.0018 * ((f32::from(self.frame) * 2.399).sin());
            self.at += dt;
            let gone = self.at - from;
            let (stick, sprint) = ask(self, gone, dt);
            hold_key(&mut self.app, KeyCode::ShiftLeft, sprint);
            self.app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(dt)));
            mock(&mut self.app, pad, stick);
            self.app.update();
            see(self);
        }
    }

    /// The drawn chest, from the root.
    pub fn chest(&self) -> Vec<ol_camera::BodyPart> {
        self.app.world().get::<EyeBody>(self.player).expect("a drawn body").parts.iter().take(2).copied().collect()
    }

    pub fn seen(&self) -> Seen {
        let w = self.app.world();
        let root = root(&self.app, self.player);
        let pose = *w.get::<PlayerCamera>(self.cam).and_then(PlayerCamera::pose).expect("a pose");
        let (_, pitch, roll) = (pose.look.rotation().inverse() * pose.rotation).to_euler(EulerRot::YXZ);
        let a = w.get::<Animator>(self.animator).expect("the body");
        let stride = fp_feel::drawn_stride(a).map(|s| (s.phase, s.side));
        let eye_at = WorldPos::ORIGIN.delta_f32(pose.eye) - root;
        let (yaw, right) = (pose.look.yaw, pose.look.right());
        let eye = Vec3::new(eye_at.dot(right), eye_at.y, eye_at.dot(Vec3::new(yaw.sin(), 0.0, yaw.cos())));
        let clear = self.chest().iter().map(|part| part.distance(eye_at)).fold(f32::MAX, f32::min);
        let Some(Projection::Perspective(p)) = w.get::<Projection>(self.cam) else { panic!("a projection") };
        let high = p.near * (p.fov * 0.5).tan();
        Seen { t: self.at, root, clear, eye, eye_at, yaw, in_body: pose.in_body, near: Vec3::new(p.near, high, high * p.aspect_ratio), pitch, roll, stride }
    }
}

/// What a curve does between frames: its range, and the change of its rate per second (an even sway of
/// size a and rate w peaks at a w^2; a corner shows as a spike whose size follows the frame rate).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shape {
    pub range: f32,
    /// Most change of rate from a frame to the next.
    pub kink: f32,
    /// Most and mean square change of rate, per second.
    pub peak: f32,
    pub rms: f32,
}

pub(crate) fn shape(seen: &[Seen], of: impl Fn(&Seen) -> f32) -> Shape {
    let rates: Vec<(f32, f32)> = seen.windows(2).map(|w| (f32::midpoint(w[0].t, w[1].t), (of(&w[1]) - of(&w[0])) / (w[1].t - w[0].t))).collect();
    let turns: Vec<(f32, f32)> = rates.windows(2).map(|w| (w[1].1 - w[0].1, (w[1].1 - w[0].1) / (w[1].0 - w[0].0))).collect();
    let (low, high) = seen.iter().map(of).fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
    #[allow(clippy::cast_precision_loss)]
    let rms = (turns.iter().map(|t| t.1 * t.1).sum::<f32>() / turns.len().max(1) as f32).sqrt();
    Shape { range: high - low, kink: turns.iter().map(|t| t.0.abs()).fold(0.0, f32::max), peak: turns.iter().map(|t| t.1.abs()).fold(0.0, f32::max), rms }
}

const GAITS: [(&str, f32, bool); 3] = [("walk", 0.4, false), ("run", 1.0, false), ("sprint", 1.0, true)];

/// Most the step's own curve changes the height's speed from a frame to the next, m/s: half a lift, at its beat, over the longest frame.
fn curve(lift: f32, steps_per_s: f32) -> f32 {
    let beat = std::f32::consts::TAU * steps_per_s;
    0.5 * lift * beat * beat * 0.0095
}

/// Every change of pace and a few turns, from standing to standing: what it is, and what was seen.
fn changes(ride: &mut Ride) -> Vec<(&'static str, Vec<Seen>)> {
    let on = Vec2::Y;
    vec![
        ("start walking", ride.go(on * 0.4, false, 1.5)),
        ("walk to run", ride.go(on, false, 1.5)),
        ("run to sprint", ride.go(on, true, 1.5)),
        ("sprint to run", ride.go(on, false, 1.5)),
        ("run, turning", ride.turn(on, false, 1.5, 2.0)),
        ("turn back", ride.turn(on, false, 1.5, -3.0)),
        ("run to strafe", ride.go(Vec2::X, false, 1.5)),
        ("strafe to run", ride.go(on, false, 1.5)),
        ("run to walk", ride.go(on * 0.4, false, 1.5)),
        ("stop walking", ride.go(Vec2::ZERO, false, 1.2)),
        ("start running", ride.go(on, false, 1.5)),
        ("stop running", ride.go(Vec2::ZERO, false, 1.2)),
        ("start sprint", ride.go(on, true, 2.0)),
        ("stop sprint", ride.go(Vec2::ZERO, false, 1.2)),
        ("turn in place", ride.turn(Vec2::ZERO, false, 1.5, 2.5)),
    ]
}

#[test]
#[ignore = "measurement: the eye's path per gait and through every change of pace, at strength 1 and 2"]
fn measure_the_ride() {
    let cm = 100.0;
    for strength in [1.0, 2.0] {
        let set = [("camera.fp.feel.strength", strength)];
        let line = |seen: &[Seen]| {
            let p = |unit: f32, s: Shape| format!("{:5.1} {:6.2} {:4.1}", s.range * unit, s.kink * unit, s.peak / s.rms.max(1e-9));
            format!("chest {:.2} | up {} | side {} | ahead {} | pitch {} | roll {}", seen.iter().map(|s| s.clear).fold(f32::MAX, f32::min), p(cm, shape(seen, |s| s.eye.y)), p(cm, shape(seen, |s| s.eye.x)), p(cm, shape(seen, |s| s.eye.z)), p(1.0, shape(seen, |s| s.pitch.to_degrees())), p(1.0, shape(seen, |s| s.roll.to_degrees())))
        };
        println!("== strength {strength}; each: range, kink per s, peak/rms (an even sway: 1.4)");
        for (gait, stick, sprint) in GAITS {
            let Some(mut ride) = Ride::new(&floor(""), &set) else { return };
            ride.go(Vec2::Y * stick, sprint, 2.5);
            let seen = ride.go(Vec2::Y * stick, sprint, 4.0);
            println!("{gait:14} {}", line(&seen));
        }
        let Some(mut ride) = Ride::new(&floor(""), &set) else { return };
        for (name, seen) in changes(&mut ride) {
            println!("{name:14} {}", line(&seen));
        }
    }
}

/// The owner's "uneven" camera: whatever the body does, the view does no more than the step's own curve in one frame.
#[test]
fn the_view_rides_one_even_curve_through_every_change_of_pace() {
    for strength in [1.0f32, 2.0] {
        let Some(mut ride) = Ride::new(&floor(""), &[("camera.fp.feel.strength", f64::from(strength))]) else { return };
        // The sprint's: the fastest beat and the highest lift there is.
        let most = curve(0.028 * 7.0 / 5.6 * strength, 4.5);
        for (name, seen) in changes(&mut ride) {
            for (axis, of) in [("up", (|s: &Seen| s.eye.y) as fn(&Seen) -> f32), ("side", |s| s.eye.x), ("ahead", |s| s.eye.z)] {
                let kink = shape(&seen, of).kink;
                // A body that leans into a run takes the eye along, or its chest would come into view.
                let most = if axis == "ahead" { most.max(0.17) } else { most };
                assert!(kink <= most * 1.25, "strength {strength}, {name}, {axis}: {kink} m/s in one frame, the curve itself {most}");
            }
            let clear = seen.iter().map(|s| s.clear).fold(f32::MAX, f32::min);
            assert!(clear > 0.0, "strength {strength}, {name}: the eye is in its own chest, {clear}");
        }
    }
}

#[test]
fn the_view_is_lowest_on_the_footsteps_on_average() {
    for (gait, stick, sprint) in GAITS {
        let Some(mut ride) = Ride::new(&floor(""), &[]) else { return };
        ride.go(Vec2::Y * stick, sprint, 3.0);
        let seen = ride.go(Vec2::Y * stick, sprint, 5.5);
        let plants: Vec<f32> = seen.windows(2).filter(|w| matches!((w[0].stride, w[1].stride), (Some(a), Some(b)) if a.1.to_bits() != b.1.to_bits())).map(|w| w[1].t).collect();
        let lows: Vec<f32> = seen.windows(3).filter(|w| w[1].eye.y < w[0].eye.y && w[1].eye.y <= w[2].eye.y).map(|w| w[1].t).collect();
        let step = (plants[plants.len() - 1] - plants[0]) / f32::from(u16::try_from(plants.len() - 1).expect("a few"));
        let off: Vec<f32> = plants[1..plants.len() - 1].iter().map(|t| lows.iter().map(|l| (l - t) / step).min_by(|a, b| a.abs().total_cmp(&b.abs())).expect("a low")).collect();
        // Both feet count the same.
        let off = &off[..off.len() / 2 * 2];
        let mean = off.iter().sum::<f32>() / f32::from(u16::try_from(off.len()).expect("a few"));
        println!("{gait}: {} plants, {} lows, off by {mean:.3} of a step", plants.len(), lows.len());
        assert!(lows.len().abs_diff(plants.len()) <= 1, "{gait}: one low per step");
        assert!(mean.abs() < 0.08, "{gait}: {mean}");
    }
}

/// Corners of the near plane, from the root.
fn corners(s: &Seen) -> [Vec3; 4] {
    let (ahead, right) = (Vec3::new(s.yaw.sin(), 0.0, s.yaw.cos()), Vec3::new(s.yaw.cos(), 0.0, -s.yaw.sin()));
    [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)].map(|(x, y)| s.eye_at + ahead * s.near.x + right * x * s.near.z + Vec3::Y * y * s.near.y)
}

/// Into a wall every way the owner can: these eyes never see their own chest before them, nor through the wall.
#[test]
fn against_a_wall_the_view_is_never_behind_its_own_chest() {
    // The wall's face at 4 m ahead.
    let wall = floor("(name: \"wall\", shape: Box(size: (60.0, 4.0, 0.4)), at: (0.0, 0.0, 4.2))");
    let eighth = std::f32::consts::FRAC_PI_4;
    for (name, yaw, stick, sprint) in [
        ("running", 0.0, Vec2::Y, false),
        ("sprinting", 0.0, Vec2::Y, true),
        ("walking", 0.0, Vec2::Y * 0.4, false),
        ("at 45 degrees", eighth, Vec2::Y, false),
        ("sprinting at 45", eighth, Vec2::Y, true),
        ("backing", 4.0 * eighth, Vec2::NEG_Y, false),
        ("sideways", 2.0 * eighth, Vec2::X, false),
    ] {
        let Some(mut ride) = Ride::new(&wall, &[]) else { return };
        ride.look(yaw, 0.0);
        ride.go(Vec2::ZERO, false, 0.5);
        let (mut hidden, mut behind, mut gap, mut closest) = (0, f32::MIN, f32::MAX, f32::MAX);
        let frames = if stick.length() < 0.5 { 650 } else { 390 };
        for _ in 0..frames {
            let seen = ride.go(stick, sprint, 0.001);
            let s = seen.last().expect("a frame");
            let ahead = Vec3::new(s.yaw.sin(), 0.0, s.yaw.cos());
            if s.in_body {
                hidden += 1;
            } else {
                behind = ride.chest().iter().flat_map(|p| [p.a, p.b]).map(|p| (p - s.eye_at).dot(ahead)).fold(behind, f32::max);
            }
            for c in corners(s) {
                gap = gap.min(4.0 - (s.root + c).z);
            }
            closest = closest.min(s.near.x);
        }
        println!("{name}: chest at most {behind:.2} m ahead of the eye while drawn, left out for {hidden} frames; near plane {closest:.3} m, its corners {gap:.3} m off the wall");
        assert!(behind < 0.0, "{name}: the chest is before the eye, {behind}");
        assert!(gap > 0.0, "{name}: the near plane is in the wall, {gap}");
        if name == "backing" {
            assert!(hidden == 0 && closest > 0.09, "nothing to hide");
        }
    }
}

/// Sneaking under a beam that leaves room for a low body only.
#[test]
fn a_low_eye_stays_under_a_beam() {
    let beam = floor("(name: \"beam\", shape: Box(size: (20.0, 1.0, 1.0)), at: (0.0, 1.3, 3.0)), (name: \"end\", shape: Box(size: (20.0, 4.0, 0.4)), at: (0.0, 0.0, 3.7))");
    for pitch in [0.0, -60.0] {
        let Some(mut ride) = Ride::new(&beam, &[]) else { return };
        hold_key(&mut ride.app, KeyCode::ControlLeft, true);
        ride.look(0.0, pitch);
        ride.go(Vec2::ZERO, false, 0.8);
        let (mut under, mut high) = (0, f32::MIN);
        for s in ride.go(Vec2::Y, false, 5.0) {
            let at = s.root + s.eye_at;
            if (2.5..3.5).contains(&at.z) {
                under += 1;
                high = high.max(at.y);
            }
        }
        println!("pitch {pitch}: {under} frames under it, eye at most {high:.2} m up");
        assert!(under > 100 && high < 1.3 - 0.05, "{pitch}: {under} {high}");
    }
}

/// What the player asks for by the seconds gone.
#[derive(Clone, Copy, Debug, Default)]
struct Ask {
    /// Degrees.
    yaw: f32,
    pitch: f32,
    stick: Vec2,
    sprint: bool,
}

impl Ask {
    fn look(yaw: f32, pitch: f32) -> Self {
        Self { yaw, pitch, ..Self::default() }
    }

    fn go(stick: Vec2) -> Self {
        Self { stick, ..Self::default() }
    }
}

/// 0 to 1, begun after half a second and over in `secs`, soft at both ends.
fn begun(t: f32, secs: f32) -> f32 {
    ol_camera::smoothstep((t - 0.5) / secs)
}

/// `stick` until `end`.
fn until(t: f32, end: f32, stick: Vec2) -> Ask {
    Ask::go(if t < end { stick } else { Vec2::ZERO })
}

/// A movement: its name, how long, and what is asked at each second.
type Case = (&'static str, f32, fn(f32) -> Ask);
const ASKS: [Case; 13] = [
    ("stand", 10.0, |_| Ask::default()),
    ("look 20", 3.5, |t| Ask::look(20.0 * begun(t, 0.15), 0.0)),
    ("look 50", 3.5, |t| Ask::look(50.0 * begun(t, 0.2), 0.0)),
    ("look 90", 3.5, |t| Ask::look(90.0 * begun(t, 0.3), 0.0)),
    ("look to and fro", 6.5, |t| Ask::look(if (0.5..4.5).contains(&t) { 25.0 * (std::f32::consts::PI * (t - 0.5)).sin() } else { 0.0 }, 0.0)),
    ("look down 60", 3.5, |t| Ask::look(0.0, -60.0 * begun(t, 0.3))),
    ("walk stop", 5.0, |t| until(t, 2.0, Vec2::Y * 0.4)),
    ("run stop", 5.0, |t| until(t, 2.0, Vec2::Y)),
    ("sprint stop", 5.0, |t| Ask { sprint: t < 2.0, ..until(t, 2.0, Vec2::Y) }),
    ("run look 90", 4.0, |t| Ask { yaw: 90.0 * begun(t - 1.5, 0.3), ..Ask::go(Vec2::Y) }),
    ("right left right", 4.0, |t| until(t, 2.0, if (1.0..1.5).contains(&t) { Vec2::NEG_X } else { Vec2::X })),
    ("ahead back", 4.0, |t| until(t, 2.0, if t < 1.0 { Vec2::Y } else { Vec2::NEG_Y })),
    ("back stop", 4.0, |t| until(t, 1.5, Vec2::NEG_Y)),
];

/// The game's own values (`scrib/base/records/tunables.ron`); the harness has the framework's.
const GAME: [(&str, f64); 2] = [("camera.fp.ahead_least_m", 0.25), ("camera.fp.feel.travel", 0.35)];

/// One source of motion off at a time: numbers, then switches turned off.
type Arm = (&'static str, &'static [(&'static str, f64)], &'static [&'static str]);
const SOURCES: [Arm; 8] = [
    ("game", &[], &[]),
    ("own eye", &[("camera.fp.own_eye", 1.0)], &[]),
    ("no body lean", &[], &["anim.body.lean"]),
    ("no feel layers", &[("camera.fp.feel.strength", 0.0)], &[]),
    ("body never turns", &[("move.view.turn_limit_deg", 180.0)], &[]),
    ("eye on the head", &[("camera.fp.ahead_least_m", 0.0), ("camera.fp.forward_m", 0.0)], &[]),
    ("no steadying", &[("camera.fp.follow", 1.0)], &[]),
    ("no lean layers or turn", &[("camera.fp.feel.strength", 0.0), ("move.view.turn_limit_deg", 180.0)], &["anim.body.lean"]),
];

/// The eye of its own (first-person-steady-eye.md): whatever is asked, it stays over the feet at one height and turns as the look
/// does, and the feet keep to the line asked for.
#[test]
fn an_eye_of_its_own_adds_nothing() {
    let set: Vec<(&str, f64)> = GAME.iter().copied().chain([("camera.fp.own_eye", 1.0), ("camera.fp.motion", 0.0)]).collect();
    for (case, secs, asked) in ASKS {
        let Some(mut ride) = Ride::new(&floor(""), &set) else { return };
        ride.on_the_players_springs();
        ride.go(Vec2::ZERO, false, 0.5);
        let at_start = ride.seen();
        let (mut moved, mut turned, mut off_line) = (0.0f32, 0.0f32, 0.0f32);
        let mut last = Ask::default();
        ride.drive(
            secs,
            |ride, t, _| {
                last = asked(t);
                ride.look(last.yaw.to_radians(), last.pitch);
                (last.stick, last.sprint)
            },
            |ride| {
                let s = ride.seen();
                moved = moved.max(s.eye_at.distance(at_start.eye_at));
                turned = turned.max(s.pitch.abs()).max(s.roll.abs());
                assert!(s.in_body, "{case}: it does not draw the body it stands in");
                let gone = s.root - at_start.root;
                off_line = off_line.max(match case {
                    "right left right" => gone.z.abs(),
                    "ahead back" => gone.x.abs(),
                    _ => 0.0,
                });
            },
        );
        println!("{case:19} eye {:.3} cm, view {:.4} deg, off the line {:.3} cm", moved * 100.0, turned.to_degrees(), off_line * 100.0);
        assert!(moved < 0.001, "{case}: the eye moves over the feet by {moved} m");
        assert!(turned < 1e-4, "{case}: the view turns by itself, {turned} rad");
        assert!(off_line < 0.01, "{case}: the feet leave the line by {off_line} m");
    }
}

/// A jump on the spot, by the player's slider: nothing in the view at 0, a landing one feels in the middle (owner 2026-12-26: "No
/// feedback when I land from a jump"), a deeper one at the end.
#[test]
fn a_landing_is_felt_as_the_slider_says() {
    let mut dips = Vec::new();
    for motion in [0.0, 0.5, 1.0] {
        let set: Vec<(&str, f64)> = GAME.iter().copied().chain([("camera.fp.own_eye", 1.0), ("camera.fp.motion", motion)]).collect();
        let Some(mut ride) = Ride::new(&floor(""), &set) else { return };
        ride.on_the_players_springs();
        ride.go(Vec2::ZERO, false, 0.5);
        let before = ride.seen();
        let jump = action(&mut ride.app, PlayerAction::Button(ActionClass::Jump));
        let (mut dip, mut high) = (0.0f32, 0.0f32);
        ride.drive(
            2.0,
            |ride, t, _| {
                if t < 0.1 { mock(&mut ride.app, jump, true) } else { unmock(&mut ride.app, jump) }
                (Vec2::ZERO, false)
            },
            |ride| {
                let s = ride.seen();
                dip = dip.max(before.eye_at.y - s.eye_at.y);
                high = high.max(s.root.y - before.root.y);
            },
        );
        let after = (ride.seen().eye_at.y - before.eye_at.y).abs();
        println!("slider {motion}: jumped {:.1} cm, the eye dips {:.2} cm, {:.3} cm off after", high * 100.0, dip * 100.0, after * 100.0);
        assert!(high > 0.8, "the player's own jump: {high}");
        assert!(after < 0.001, "and comes back: {after}");
        dips.push(dip);
    }
    assert!(dips[0] < 0.001 && dips[1] > 0.03 && dips[2] > dips[1], "{dips:?}");
}

/// Every movement the view has that nobody asked for (BG-529): the drawn feet and the look are what the player asked for, all else
/// is on top. The whole of it per frame goes to the CSV that `SCRIB_FP_CSV` names (metres, degrees).
#[test]
#[ignore = "measurement: what the first-person view adds to the feet and the look, one source off at a time"]
fn measure_what_the_view_adds() {
    use mw_graphs::names::{LOCOMOTION, Stance as Hold, params as gp};
    use std::fmt::Write as _;
    let mut csv = String::from("arm,hold,case,t,look,look_down,stick_x,stick_y,body,root_x,root_y,root_z,eye_x,eye_y,eye_z,head_x,head_y,head_z,chest_x,chest_y,chest_z,add_yaw,add_pitch,add_roll,fov,arms,state\n");
    println!("most the eye goes from where it stood over the feet (world axes), and most the view turns over the look");
    for (hold_name, hold) in [("empty", Hold::None), ("sword", Hold::OneHand)] {
        for (arm, numbers, off) in SOURCES {
            for (case, secs, asked) in ASKS {
                let set: Vec<(&str, f64)> = GAME.iter().chain(numbers).copied().collect();
                let Some(mut ride) = Ride::new(&floor(""), &set) else { return };
                {
                    let mut t = ride.app.world_mut().resource_mut::<Tunables>();
                    for name in off {
                        let id = t.0.id(name).unwrap_or_else(|| panic!("{name} is registered"));
                        t.0.set(id, Value::Bool(false)).expect("a switch");
                    }
                }
                // The arms of their own, whose trail is theirs alone.
                let trail = ride.app.world_mut().spawn(ol_character_bevy::ArmsTrail::default()).id();
                let animator = ride.animator;
                ride.app.world_mut().get_mut::<Animator>(animator).expect("the body").set_float(gp::STANCE, hold.value());
                ride.on_the_players_springs();
                ride.go(Vec2::ZERO, false, 1.5);
                let asks = std::cell::Cell::new(Ask::default());
                let start = ride.at;
                let mut most = (Vec3::ZERO, 0.0f32);
                let mut first = None;
                ride.drive(
                    secs,
                    |ride, t, _| {
                        let ask = asked(t);
                        ride.look(ask.yaw.to_radians(), ask.pitch);
                        asks.set(ask);
                        (ask.stick, ask.sprint)
                    },
                    |ride| {
                        let s = ride.seen();
                        let Ask { yaw: look, pitch: look_down, stick, .. } = asks.get();
                        let w = ride.app.world();
                        let head = w.get::<EyeAnchor>(ride.player).and_then(|a| a.0).expect("a head");
                        let chest = ride.chest().first().map_or(Vec3::ZERO, |p| p.b);
                        let body = w.get::<Transform>(ride.player).expect("the body").rotation.to_euler(EulerRot::YXZ).0;
                        let pose = *w.get::<PlayerCamera>(ride.cam).and_then(PlayerCamera::pose).expect("a pose");
                        let (yaw, pitch, roll) = (Look::new(look.to_radians(), look_down.to_radians()).rotation().inverse() * pose.rotation).to_euler(EulerRot::YXZ);
                        let Some(Projection::Perspective(p)) = w.get::<Projection>(ride.cam) else { panic!("a projection") };
                        let arms = w.get::<ol_character_bevy::ArmsTrail>(trail).expect("the arms").turn.to_scaled_axis().length();
                        let a = w.get::<Animator>(ride.animator).expect("the body");
                        let state = a.asset.graph.node(LOCOMOTION).and_then(|n| Some(a.asset.graph.state_names(n)[a.instance.current_state(n)?].to_owned())).unwrap_or_default();
                        let from = *first.get_or_insert(s.eye_at);
                        let off = (s.eye_at - from).abs();
                        most = (most.0.max(off), most.1.max(yaw.abs().max(pitch.abs()).max(roll.abs())));
                        let deg = f32::to_degrees;
                        write!(csv, "{arm},{hold_name},{case},{:.4},{look:.3},{look_down:.3},{},{},{:.3}", s.t - start, stick.x, stick.y, deg(body)).expect("text");
                        for v in [s.root, s.eye_at, head, chest] {
                            write!(csv, ",{:.5},{:.5},{:.5}", v.x, v.y, v.z).expect("text");
                        }
                        writeln!(csv, ",{:.3},{:.3},{:.3},{:.3},{:.3},{state}", deg(yaw), deg(pitch), deg(roll), deg(p.fov), deg(arms)).expect("text");
                    },
                );
                println!("{hold_name:6} {arm:22} {case:19} x {:5.1} y {:5.1} z {:5.1} cm, {:5.2} deg", most.0.x * 100.0, most.0.y * 100.0, most.0.z * 100.0, most.1.to_degrees());
            }
        }
    }
    if let Some(path) = std::env::var_os("SCRIB_FP_CSV") {
        std::fs::write(path, csv).expect("the CSV is written");
    }
}

/// What the own body looks like from the eye: how far neck and upper arms are ahead of it, and what is on a wall.
#[derive(Clone, Copy, Debug)]
struct Own {
    /// How far neck or an upper arm, their flesh in it, is into the picture: past the near plane and above the lower edge, metres.
    shows: f32,
    neck: f32,
    /// Most a pinned hand is off its place, times how much it is pinned, and the most one is pinned.
    off: f32,
    pinned: f32,
}

/// What the game writes for the own body this frame, a stride's lift whole at once.
fn own_of(ride: &Ride, on_head: f32) -> ol_character_bevy::OwnBody {
    let w = ride.app.world();
    let a = w.get::<Animator>(ride.animator).expect("the body");
    let joints = w.resource::<fp_eye::BodyJoints>();
    let now = fp_arms::stride_of(&joints.0.motion, a, w.get::<ActionCharacter>(ride.player).expect("a character"));
    let stride = fp_arms::own_stride(now, None, a, 0.0, 0.0);
    ol_character_bevy::OwnBody { stride, ..fp_arms::own_body(joints, a, on_head, false, Def::default_value) }
}

/// The own body of this frame, set back as the game does it (`ol_character_bevy` `pose_arms`).
fn own_body(ride: &Ride) -> Own {
    let w = ride.app.world();
    let seen = ride.seen();
    let a = w.get::<Animator>(ride.animator).expect("the body");
    let skeleton = &a.asset.skeleton;
    let joint = |name: &str| skeleton.find(name).unwrap_or_else(|| panic!("no {name}"));
    let mut drawn: Vec<Affine3A> = a.output.model.mats.clone();
    let real = drawn.clone();
    let pose = *w.get::<PlayerCamera>(ride.cam).and_then(PlayerCamera::pose).expect("a pose");
    let turn = w.get::<Transform>(ride.player).expect("the body").rotation;
    let on_head = w.get::<PlayerCamera>(ride.cam).expect("the camera").eye_on_head();
    let body = own_of(ride, on_head);
    let eye = (turn.inverse() * seen.eye_at, turn.inverse() * pose.rotation);
    body.set_back(&mut drawn, skeleton, eye, &Transform::IDENTITY);
    let ahead = turn.inverse() * Vec3::new(seen.yaw.sin(), 0.0, seen.yaw.cos());
    let lead = |name: &str| (Vec3::from(drawn[joint(name)].translation) - eye.0).dot(ahead);
    let neck = lead("Bip01 Neck");
    // Ahead at least as far as the near plane, and as where the picture's lower edge comes down to it.
    let edge = |name: &str| (eye.0.y - drawn[joint(name)].translation.y - 0.06) * seen.near.x / seen.near.y;
    let shows = ["Bip01 Neck", "Bip01 L UpperArm", "Bip01 R UpperArm"].map(|n| lead(n) + 0.06 - edge(n).max(seen.near.x)).into_iter().fold(f32::MIN, f32::max);
    let off = body.pins.iter().map(|p| drawn[p.arm[2]].translation.distance(real[p.arm[2]].translation) * p.weight).fold(0.0, f32::max);
    let pinned = body.pins.iter().map(|p| p.weight).fold(0.0, f32::max);
    Own { shows, neck, off, pinned }
}

/// The own body never comes before its own eyes at a level look, whatever is asked (BG-644).
#[test]
fn the_own_body_stays_behind_the_eye() {
    let set: Vec<(&str, f64)> = GAME.iter().copied().chain([("camera.fp.own_eye", 1.0)]).collect();
    for (case, secs, asked) in ASKS {
        let Some(mut ride) = Ride::new(&floor(""), &set) else { return };
        ride.on_the_players_springs();
        // Apart: with and without a stride's lift, which has the neck nearer.
        let (mut most, mut neck) = (f32::MIN, [(f32::MAX, f32::MIN); 2]);
        ride.drive(
            secs,
            |ride, t, _| {
                let ask = asked(t);
                ride.look(ask.yaw.to_radians(), ask.pitch);
                (ask.stick, ask.sprint)
            },
            |ride| {
                let own = own_body(ride);
                most = most.max(own.shows);
                let neck = &mut neck[usize::from(own_of(ride, 0.0).stride.is_some())];
                *neck = (neck.0.min(own.neck), neck.1.max(own.neck));
            },
        );
        println!("{case:19} at most {:.1} cm into the picture, neck {neck:.3?} m ahead", most * 100.0);
        assert!(most < 0.0, "{case}: {most}");
        assert!(neck.iter().all(|n| n.1 - n.0 < 1e-3), "{case}: the neck moves before the eye, {neck:?}");
    }
}

/// `walls` as a level has them.
fn boxed(walls: &[(Vec3, Vec3)]) -> String {
    let one = |(i, (c, h)): (usize, &(Vec3, Vec3))| format!("(name: \"wall-{i}\", shape: Box(size: ({:?}, {:?}, {:?})), at: ({:?}, {:?}, {:?})),", h.x * 2.0, h.y * 2.0, h.z * 2.0, c.x, c.y - h.y, c.z);
    walls.iter().enumerate().map(one).collect::<Vec<_>>().concat()
}

/// A hand on a wall stays on it while the body behind the eye does not come into view.
#[test]
fn a_bracing_hand_stays_on_the_wall_and_no_shoulder_shows() {
    let set: Vec<(&str, f64)> = GAME.iter().copied().chain([("camera.fp.own_eye", 1.0)]).collect();
    // An alley 1.2 m wide along +Z, and a wall across 4 m ahead.
    let alley: &[(Vec3, Vec3)] = &[(Vec3::new(0.8, 1.5, 0.0), Vec3::new(0.2, 1.5, 30.0)), (Vec3::new(-0.8, 1.5, 0.0), Vec3::new(0.2, 1.5, 30.0))];
    let across: &[(Vec3, Vec3)] = &[(Vec3::new(0.0, 2.0, 4.2), Vec3::new(30.0, 2.0, 0.2))];
    for (name, level, stick, sprint, yaw) in [
        ("alley, standing", alley, Vec2::ZERO, false, 0.0),
        ("alley, walking", alley, Vec2::Y * 0.4, false, 0.0),
        ("alley, running", alley, Vec2::Y, false, 0.0),
        ("alley, sprinting", alley, Vec2::Y, true, 0.0),
        ("alley, looking at the wall", alley, Vec2::ZERO, false, 60.0),
        ("against a wall", across, Vec2::Y, false, 0.0),
        ("against a wall aslant", across, Vec2::Y, false, 45.0),
    ] {
        let Some(mut ride) = Ride::with_hands(&floor(&boxed(level)), &set, level) else { return };
        ride.on_the_players_springs();
        let (mut most, mut off, mut pinned, mut neck, mut on, mut short) = (f32::MIN, 0.0f32, 0.0f32, f32::MIN, 0, 0);
        let mut last = own_body(&ride);
        ride.drive(
            4.0,
            |ride, _, _| {
                ride.look(f32::to_radians(yaw), 0.0);
                (stick, sprint)
            },
            |ride| {
                let own = own_body(ride);
                most = most.max(own.shows);
                off = off.max(own.off);
                pinned = pinned.max(own.pinned);
                neck = neck.max(own.neck);
                on += usize::from(own.pinned > 0.9);
                short += usize::from(own.pinned > 0.9 && own.off > 0.01);
                last = own;
            },
        );
        println!("{name:27} a hand on it {on} frames (most {pinned:.2}), short of it {short}, off by {:.1} cm at most, shoulder {:.1} cm into the picture, neck {:.1} cm ahead; at the end {last:.3?}", off * 100.0, most * 100.0, neck * 100.0);
        assert!(most < 0.0, "{name}: a shoulder shows, {most}");
        if name.starts_with("against") {
            assert!(last.pinned > 0.9 && last.off < 0.01, "{name}: the hand is on the wall, {last:?}");
        }
    }
}

/// Where the own body's hands are for its eyes, and how wrist and fingers stand (BG-685).
#[test]
fn the_own_hands_show_in_a_sprint_and_lie_on_a_wall_unbroken() {
    for seen in own_hands() {
        match seen.name {
            // Each hand comes into the picture and leaves it again with the stride (owner: hands in a sprint only).
            "open, sprinting" => assert!(seen.shown.iter().all(|s| (0.15..0.85).contains(s)), "{seen:?}"),
            "open, running" => assert!(seen.shown.iter().all(|s| *s < 1e-6), "{seen:?}"),
            "against a wall" => {
                assert!(seen.wrist.iter().all(|w| *w < 85.0), "a wrist gives no more: {seen:?}");
                assert!(seen.curl.iter().all(|c| *c < 3.0), "straight fingers: {seen:?}");
            }
            _ => {}
        }
    }
}

#[derive(Debug)]
struct Hands {
    name: &'static str,
    /// Share of the frames each hand's joint is in the picture.
    shown: [f32; 2],
    /// Most the hand is bent against the forearm, and a finger joint from straight, degrees, at the end.
    wrist: [f32; 2],
    curl: [f32; 2],
}

#[test]
#[ignore = "measurement: the own body's hands in a sprint and on walls, in the picture and against the wrist's and fingers' rest"]
fn measure_the_own_hands() {
    for seen in own_hands() {
        println!("{seen:.2?}");
    }
}

#[allow(clippy::many_single_char_names, clippy::similar_names, clippy::too_many_lines, clippy::format_push_string)] // a measurement
fn own_hands() -> Vec<Hands> {
    let mut out = Vec::new();
    let set: Vec<(&str, f64)> = GAME.iter().copied().chain([("camera.fp.own_eye", 1.0)]).collect();
    let alley: &[(Vec3, Vec3)] = &[(Vec3::new(0.8, 1.5, 0.0), Vec3::new(0.2, 1.5, 30.0)), (Vec3::new(-0.8, 1.5, 0.0), Vec3::new(0.2, 1.5, 30.0))];
    let across: &[(Vec3, Vec3)] = &[(Vec3::new(0.0, 2.0, 4.2), Vec3::new(30.0, 2.0, 0.2))];
    for (name, level, stick, sprint, yaw) in [
        ("open, running", &[][..], Vec2::Y, false, 0.0f32),
        ("open, sprinting", &[], Vec2::Y, true, 0.0),
        ("alley, walking", alley, Vec2::Y * 0.4, false, 0.0),
        ("alley, running", alley, Vec2::Y, false, 0.0),
        ("against a wall", across, Vec2::Y, false, 0.0),
        ("against a wall aslant", across, Vec2::Y, false, 45.0),
    ] {
        let Some(mut ride) = Ride::with_hands(&floor(&boxed(level)), &set, level) else { return out };
        ride.on_the_players_springs();
        ride.look(yaw.to_radians(), 0.0);
        ride.go(stick, sprint, 2.5);
        println!("== {name}");
        let (mut worst, mut curled) = ([0.0f32; 2], [0.0f32; 2]);
        let (mut seen, mut frames, mut highest) = ([0; 2], 0, [f32::MIN; 2]);
        ride.drive(1.5, |_, _, _| (stick, sprint), |ride| {
            let w = ride.app.world();
            let s = ride.seen();
            let a = w.get::<Animator>(ride.animator).expect("the body");
            let sk = &a.asset.skeleton;
            let real = a.output.model.mats.clone();
            let mut drawn = real.clone();
            let pose = *w.get::<PlayerCamera>(ride.cam).and_then(PlayerCamera::pose).expect("a pose");
            let turn = w.get::<Transform>(ride.player).expect("the body").rotation;
            let on_head = w.get::<PlayerCamera>(ride.cam).expect("the camera").eye_on_head();
            let body = own_of(ride, on_head);
            let eye = (turn.inverse() * s.eye_at, turn.inverse() * pose.rotation);
            body.set_back(&mut drawn, sk, eye, &Transform::IDENTITY);
            let j = |n: String| sk.find(&n).expect("a joint");
            let rest = sk.rest_model();
            let mut line = String::new();
            for (i, side) in ["L", "R"].into_iter().enumerate() {
                let (fore, hand) = (j(format!("Bip01 {side} Forearm")), j(format!("Bip01 {side} Hand")));
                let v = eye.1.inverse() * (Vec3::from(drawn[hand].translation) - eye.0);
                // In the picture: half its height is 1.
                let up = v.y / (-v.z).max(0.01) * s.near.x / s.near.y;
                let across = v.x / (-v.z).max(0.01) * s.near.x / s.near.z;
                highest[i] = highest[i].max(if v.z < 0.0 { up } else { f32::MIN });
                seen[i] += usize::from(v.z < 0.0 && up > -1.0 && across.abs() < 1.0);
                // The hand's turn against the forearm, away from the rest's.
                let bend = |m: &[Affine3A]| (m[fore].inverse() * m[hand]).to_scale_rotation_translation().1;
                let wrist = bend(&rest).angle_between(bend(&drawn)).to_degrees();
                let before = bend(&rest).angle_between(bend(&real)).to_degrees();
                let along = |m: &[Affine3A], from: usize, to: usize| Vec3::from(m[to].translation - m[from].translation).normalize();
                let f1 = j(format!("Bip01 {side} Finger1"));
                let bent = along(&drawn, fore, hand).angle_between(along(&drawn, hand, f1)).to_degrees();
                #[allow(clippy::cast_possible_truncation)]
                let curl: Vec<i32> = ["Finger0", "Finger01", "Finger1", "Finger11", "Finger2", "Finger21"].iter().map(|n| {
                    let k = j(format!("Bip01 {side} {n}"));
                    let d = a.output.pose.get(k).rotation.angle_between(sk.rest()[k].rotation).to_degrees();
                    d.round() as i32
                }).collect();
                #[allow(clippy::cast_precision_loss)]
                let most = curl.iter().copied().max().unwrap_or(0) as f32;
                (worst[i], curled[i]) = (bent, most);
                let weight = body.pins.iter().find(|p| p.arm[2] == hand).map_or(0.0, |p| p.weight);
                line += &format!("  {side} r {:5.1} u {:5.1} a {:5.1} cm pic {across:5.2} {up:5.2} w {weight:.2} wrist {wrist:3.0} ({before:3.0} real) hand/forearm {bent:3.0} fingers {curl:?}", v.x * 100.0, v.y * 100.0, -v.z * 100.0);
            }
            if frames % 24 == 0 {
                println!("{line}");
            }
            frames += 1;
        });
        println!("in the picture: left {} right {} of {frames} frames, highest {highest:.2?} (-1: the lower edge)", seen[0], seen[1]);
        #[allow(clippy::cast_precision_loss)]
        let shown = seen.map(|n| n as f32 / frames as f32);
        out.push(Hands { name, shown, wrist: worst, curl: curled });
    }
    out
}
