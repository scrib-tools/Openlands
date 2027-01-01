//! Unified `Core3d` frame-pass ordering contract (`openlands/docs/specs/render-order.md` H3).
//!
//! Every custom `Core3d` render pass in Openlands declares its slot in [`FrameStage`], eliminating
//! unordered sibling races between passes that share depth, motion-vector, or `ViewTarget`
//! attachments. All stage-to-stage edges and Bevy anchor bindings are configured once in
//! [`configure_frame_stages`] (called by [`crate::RenderOrderPlugin`] and idempotently by
//! [`add_pass`]).
//!
//! `render_sky` is private to `bevy_pbr`, so its system set cannot be named directly.
//! [`anchor_night_after_render_sky`] inspects direct incoming systems to `main_transparent_pass_3d`
//! that do not belong to `FrameStage` and anchors [`FrameStage::Night`] after them; every later
//! stage (`DepthCopy` .. `Medium`) follows through the `FrameStage` chain regardless of plugin
//! registration order. Scaffold `SkyOrderScaffold`; removal path: a public `render_sky` set
//! upstream.

use std::collections::{HashMap, HashSet, VecDeque};

use bevy_app::{App, SubApp};
use bevy_core_pipeline::core_3d::{main_opaque_pass_3d, main_transparent_pass_3d};
use bevy_core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy_core_pipeline::upscaling::upscaling;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::graph::Direction;
use bevy_ecs::schedule::{InternedSystemSet, IntoScheduleConfigs, NodeId, Schedules};
use bevy_ecs::system::ScheduleSystem;
use bevy_pbr::{RenderSkyInputs, main_transmissive_pass_3d};
use bevy_render::RenderApp;

/// Unified ordered stages of the `Core3d` render schedule across the entire frame.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FrameStage {
    /// Before `Core3dSystems::Prepass` (`ol_surface_bevy::exposure_pass`).
    PrePrepass,
    /// After `Core3dSystems::Prepass`, before `Core3dSystems::MainPass` (`ol_gi_bevy`,
    /// `ol_atmos_bevy` weather/shadow, `ol_surface_bevy::sky_visibility`, `ol_water_bevy`
    /// `FFT`/`level_map`/`reactive`/`foam`/`caustics`).
    PreMain,
    /// Refraction snapshot (`ol_water_bevy::snapshot_pass`): after opaque, before water.
    Snapshot,
    /// Local planar reflections (`ol_water_bevy::sspr_pass`): after snapshot, before water.
    Reflection,
    /// After water (`main_transmissive_pass_3d`), inside `bevy_pbr::RenderSkyInputs` before
    /// `render_sky` (`ol_atmos_bevy` `valley_pass -> sun_visibility_pass`).
    PostWaterInputs,
    /// Night sky: stars and moons (`ol_sky_bevy::night_pass`), after `render_sky` — sole
    /// depth-attachment user in this band.
    Night,
    /// Sampled depth copies (`ol_render_order_bevy::{scene_depth::copy, landing::copy}`),
    /// strictly after `Night` so depth attachment vs sampled depth never collide.
    DepthCopy,
    /// Cloud/fog raymarch + froxels (`ol_atmos_bevy::trace_pass`), after `DepthCopy`.
    AtmosMarch,
    /// Cloud + fog composite (`ol_atmos_bevy::composite_pass`), after `AtmosMarch`.
    Clouds,
    /// Translucent media volume (`ol_atmos_bevy::media_pass`), after `Clouds`.
    TranslucentMedia,
    /// Underwater shafts & post (`ol_water_bevy::{shafts_pass -> underwater_pass}`), after
    /// `TranslucentMedia`, before `main_transparent_pass_3d`.
    Medium,
    /// Post-transparent draws before motion-vector passes (`ol_shore_bevy::spray_draw`).
    PostTransparent,
    /// Water motion vectors (`ol_water_bevy::velocity_pass`), after `PostTransparent`.
    WaterMotion,
    /// Sky rotational motion vectors (`ol_render_order_bevy::sky_motion_pass`), strictly after
    /// `WaterMotion` to avoid `motion_vectors` write-write collisions.
    SkyMotion,
    /// Reserved for translucent motion/reactive mask passes before `Core3dSystems::EarlyPostProcess`.
    TranslucentMotion,
    /// Screen-space heat haze (`ol_heat_bevy::heat_pass`), after `EarlyPostProcess`.
    HeatHaze,
    /// Screen-space sun glare (`ol_sky_bevy::sun_glare::glare_pass`), after `HeatHaze`.
    SunGlare,
    /// Water lens droplets / soft waterline (`ol_water_bevy::lens::lens_pass`), after `SunGlare`,
    /// before `Core3dSystems::PostProcess`.
    Lens,
    /// Tonemapped picture capture (`ol_view_picture_bevy::view_picture`), after `PostProcess`,
    /// before `upscaling` (keeps local `.before(ui_pass)`).
    Capture,
}

/// Backwards-compatible alias for [`FrameStage`].
pub type PassStage = FrameStage;

const ALL_STAGES: [FrameStage; 19] = [
    FrameStage::PrePrepass,
    FrameStage::PreMain,
    FrameStage::Snapshot,
    FrameStage::Reflection,
    FrameStage::PostWaterInputs,
    FrameStage::Night,
    FrameStage::DepthCopy,
    FrameStage::AtmosMarch,
    FrameStage::Clouds,
    FrameStage::TranslucentMedia,
    FrameStage::Medium,
    FrameStage::PostTransparent,
    FrameStage::WaterMotion,
    FrameStage::SkyMotion,
    FrameStage::TranslucentMotion,
    FrameStage::HeatHaze,
    FrameStage::SunGlare,
    FrameStage::Lens,
    FrameStage::Capture,
];

/// The passes added through [`add_pass`] (their own function sets).
#[derive(Resource, Default)]
struct Registered(Vec<InternedSystemSet>);

/// Configures every [`FrameStage`] chain and its Bevy `Core3d` anchors. Idempotent: safe to call
/// from [`crate::RenderOrderPlugin`], [`add_pass`], and individual plugins.
pub fn configure_frame_stages(render_app: &mut SubApp) {
    render_app.configure_sets(
        Core3d,
        (
            FrameStage::PrePrepass.before(Core3dSystems::Prepass),
            FrameStage::PreMain
                .after(Core3dSystems::Prepass)
                .before(Core3dSystems::MainPass)
                .before(FrameStage::Snapshot),
            (FrameStage::Snapshot, FrameStage::Reflection)
                .chain()
                .after(main_opaque_pass_3d)
                .before(main_transmissive_pass_3d),
            FrameStage::PostWaterInputs
                .after(main_opaque_pass_3d)
                .after(main_transmissive_pass_3d)
                .in_set(RenderSkyInputs)
                .before(main_transparent_pass_3d),
            (
                FrameStage::Night,
                FrameStage::DepthCopy,
                FrameStage::AtmosMarch,
                FrameStage::Clouds,
                FrameStage::TranslucentMedia,
                FrameStage::Medium,
            )
                .chain()
                .after(FrameStage::PostWaterInputs)
                .after(main_transmissive_pass_3d)
                .before(main_transparent_pass_3d),
            (
                FrameStage::PostTransparent,
                FrameStage::WaterMotion,
                FrameStage::SkyMotion,
                FrameStage::TranslucentMotion,
            )
                .chain()
                .after(main_transparent_pass_3d)
                .before(Core3dSystems::EarlyPostProcess),
            (FrameStage::HeatHaze, FrameStage::SunGlare, FrameStage::Lens)
                .chain()
                .after(Core3dSystems::EarlyPostProcess)
                .before(Core3dSystems::PostProcess),
            FrameStage::Capture.after(Core3dSystems::PostProcess).before(upscaling),
        ),
    );
}

/// Anchors [`FrameStage::Night`] after any foreign system ordered directly before
/// `main_transparent_pass_3d` (such as Bevy's private `render_sky`), excluding all systems inside
/// `FrameStage` and `skip`.
pub(crate) fn anchor_night_after_render_sky(render_app: &mut SubApp, skip: &[InternedSystemSet]) {
    configure_frame_stages(render_app);
    let found = sets_before_transparent(render_app, skip);
    for set in found {
        render_app.configure_sets(Core3d, FrameStage::Night.after(set));
    }
}

/// Adds `pass` to the render app's `Core3d` schedule in `stage`. Configures all [`FrameStage`]
/// chains and, for post-sky stages (`Night..=Medium`), anchors [`FrameStage::Night`] after Bevy's
/// private `render_sky`. `own` is the pass's own system set (`pass.into_system_set().intern()`),
/// `ignore` any other sets of the caller crate that must not be waited for.
pub fn add_pass<M>(
    app: &mut App,
    stage: FrameStage,
    own: InternedSystemSet,
    ignore: &[InternedSystemSet],
    pass: impl IntoScheduleConfigs<ScheduleSystem, M>,
) {
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
    add_pass_to(render_app, stage, own, ignore, pass);
}

fn add_pass_to<M>(
    render_app: &mut SubApp,
    stage: FrameStage,
    own: InternedSystemSet,
    ignore: &[InternedSystemSet],
    pass: impl IntoScheduleConfigs<ScheduleSystem, M>,
) {
    configure_frame_stages(render_app);
    let mut skip: Vec<InternedSystemSet> = ignore.to_vec();
    skip.push(own);
    skip.extend(render_app.world().get_resource::<Registered>().map(|r| r.0.clone()).unwrap_or_default());
    render_app.init_resource::<Registered>().world_mut().resource_mut::<Registered>().0.push(own);
    if stage >= FrameStage::Night && stage <= FrameStage::Medium {
        anchor_night_after_render_sky(render_app, &skip);
    }
    render_app.add_systems(Core3d, pass.in_set(stage));
}

/// The system sets of foreign systems ordered directly before `main_transparent_pass_3d` (i.e.
/// Bevy's private `render_sky`), excluding `skip` and any system already placed in a [`FrameStage`].
fn sets_before_transparent(render_app: &mut SubApp, skip: &[InternedSystemSet]) -> Vec<InternedSystemSet> {
    let transparent = main_transparent_pass_3d.into_system_set().intern();
    let world = render_app.world_mut();
    let schedules = world.resource::<Schedules>();
    let Some(schedule) = schedules.get(Core3d) else { return Vec::new() };
    let graph = schedule.graph();
    let Some(key) = graph.system_sets.get_key(transparent) else { return Vec::new() };
    let frame_stage_keys: HashSet<_> = ALL_STAGES
        .iter()
        .filter_map(|s| graph.system_sets.get_key(s.intern()))
        .collect();
    let systems: HashMap<_, _> = graph.systems.iter().map(|(k, system, _)| (k, system)).collect();
    let mut out = Vec::new();
    for node in graph.dependency().graph().neighbors_directed(NodeId::Set(key), Direction::Incoming) {
        if let NodeId::System(k) = node {
            let in_frame_stage = graph
                .hierarchy()
                .graph()
                .neighbors_directed(NodeId::System(k), Direction::Incoming)
                .any(|parent| matches!(parent, NodeId::Set(set_key) if frame_stage_keys.contains(&set_key)));
            if in_frame_stage {
                continue;
            }
            if let Some(system) = systems.get(&k) {
                out.extend(system.default_system_sets().into_iter().filter(|set| *set != transparent && !skip.contains(set)));
            }
        }
    }
    out
}

/// Asserts that `Core3d` in `render_world` satisfies every strict transitive ordering edge of the
/// unified [`FrameStage`] contract across all stages and Bevy anchors.
///
/// # Panics
/// Panics with the first missing ordering edge if `Core3d` is absent or any required transitive
/// reachability edge is missing.
pub fn assert_frame_order(render_world: &World) {
    let schedules = render_world.resource::<Schedules>();
    let schedule = schedules.get(Core3d).expect("Core3d schedule missing");
    let graph = schedule.graph();
    let dep = graph.dependency().graph();

    let key_of = |set: InternedSystemSet, label: &str| -> NodeId {
        let key = graph.system_sets.get_key(set).unwrap_or_else(|| panic!("Core3d missing set {label}"));
        NodeId::Set(key)
    };

    let reaches = |from: NodeId, to: NodeId| -> bool {
        let mut seen = HashSet::new();
        let mut queue = VecDeque::from([from]);
        while let Some(curr) = queue.pop_front() {
            if curr == to {
                return true;
            }
            if !seen.insert(curr) {
                continue;
            }
            for next in dep.neighbors_directed(curr, Direction::Outgoing) {
                if !seen.contains(&next) {
                    queue.push_back(next);
                }
            }
        }
        false
    };

    let pairs: [(InternedSystemSet, &str, InternedSystemSet, &str); 21] = [
        (FrameStage::PrePrepass.intern(), "PrePrepass", Core3dSystems::Prepass.intern(), "Core3dSystems::Prepass"),
        (Core3dSystems::Prepass.intern(), "Core3dSystems::Prepass", FrameStage::PreMain.intern(), "PreMain"),
        (FrameStage::PreMain.intern(), "PreMain", Core3dSystems::MainPass.intern(), "Core3dSystems::MainPass"),
        (main_opaque_pass_3d.into_system_set().intern(), "main_opaque_pass_3d", FrameStage::Snapshot.intern(), "Snapshot"),
        (FrameStage::Snapshot.intern(), "Snapshot", FrameStage::Reflection.intern(), "Reflection"),
        (FrameStage::Reflection.intern(), "Reflection", main_transmissive_pass_3d.into_system_set().intern(), "main_transmissive_pass_3d"),
        (main_transmissive_pass_3d.into_system_set().intern(), "main_transmissive_pass_3d", FrameStage::PostWaterInputs.intern(), "PostWaterInputs"),
        (FrameStage::PostWaterInputs.intern(), "PostWaterInputs", FrameStage::Night.intern(), "Night"),
        (FrameStage::Night.intern(), "Night", FrameStage::DepthCopy.intern(), "DepthCopy"),
        (FrameStage::DepthCopy.intern(), "DepthCopy", FrameStage::AtmosMarch.intern(), "AtmosMarch"),
        (FrameStage::AtmosMarch.intern(), "AtmosMarch", FrameStage::Clouds.intern(), "Clouds"),
        (FrameStage::Clouds.intern(), "Clouds", FrameStage::TranslucentMedia.intern(), "TranslucentMedia"),
        (FrameStage::TranslucentMedia.intern(), "TranslucentMedia", FrameStage::Medium.intern(), "Medium"),
        (FrameStage::Medium.intern(), "Medium", main_transparent_pass_3d.into_system_set().intern(), "main_transparent_pass_3d"),
        (main_transparent_pass_3d.into_system_set().intern(), "main_transparent_pass_3d", FrameStage::PostTransparent.intern(), "PostTransparent"),
        (FrameStage::PostTransparent.intern(), "PostTransparent", FrameStage::WaterMotion.intern(), "WaterMotion"),
        (FrameStage::WaterMotion.intern(), "WaterMotion", FrameStage::SkyMotion.intern(), "SkyMotion"),
        (FrameStage::SkyMotion.intern(), "SkyMotion", FrameStage::TranslucentMotion.intern(), "TranslucentMotion"),
        (FrameStage::TranslucentMotion.intern(), "TranslucentMotion", Core3dSystems::EarlyPostProcess.intern(), "Core3dSystems::EarlyPostProcess"),
        (Core3dSystems::EarlyPostProcess.intern(), "Core3dSystems::EarlyPostProcess", FrameStage::HeatHaze.intern(), "HeatHaze"),
        (FrameStage::HeatHaze.intern(), "HeatHaze", FrameStage::SunGlare.intern(), "SunGlare"),
    ];
    for (a, a_name, b, b_name) in pairs {
        let from = key_of(a, a_name);
        let to = key_of(b, b_name);
        assert!(reaches(from, to), "Core3d missing ordering edge {a_name} -> {b_name}");
    }
    let tail: [(InternedSystemSet, &str, InternedSystemSet, &str); 4] = [
        (FrameStage::SunGlare.intern(), "SunGlare", FrameStage::Lens.intern(), "Lens"),
        (FrameStage::Lens.intern(), "Lens", Core3dSystems::PostProcess.intern(), "Core3dSystems::PostProcess"),
        (Core3dSystems::PostProcess.intern(), "Core3dSystems::PostProcess", FrameStage::Capture.intern(), "Capture"),
        (FrameStage::Capture.intern(), "Capture", upscaling.into_system_set().intern(), "upscaling"),
    ];
    for (a, a_name, b, b_name) in tail {
        let from = key_of(a, a_name);
        let to = key_of(b, b_name);
        assert!(reaches(from, to), "Core3d missing ordering edge {a_name} -> {b_name}");
    }
    // Verify PostWaterInputs is a child of RenderSkyInputs so render_sky always runs after it.
    let pwi = key_of(FrameStage::PostWaterInputs.intern(), "PostWaterInputs");
    let rsi = key_of(RenderSkyInputs.intern(), "RenderSkyInputs");
    assert!(
        graph.hierarchy().graph().contains_edge(rsi, pwi),
        "FrameStage::PostWaterInputs must belong to bevy_pbr::RenderSkyInputs"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Resource, Default)]
    struct Log(Vec<&'static str>);

    fn pre_prepass(mut l: ResMut<Log>) { l.0.push("pre_prepass"); }
    fn pre_main(mut l: ResMut<Log>) { l.0.push("pre_main"); }
    fn snapshot(mut l: ResMut<Log>) { l.0.push("snapshot"); }
    fn reflection(mut l: ResMut<Log>) { l.0.push("reflection"); }
    fn post_water_inputs(mut l: ResMut<Log>) { l.0.push("post_water_inputs"); }
    fn night(mut l: ResMut<Log>) { l.0.push("night"); }
    fn depth_copy(mut l: ResMut<Log>) { l.0.push("depth_copy"); }
    fn atmos_march(mut l: ResMut<Log>) { l.0.push("atmos_march"); }
    fn clouds(mut l: ResMut<Log>) { l.0.push("clouds"); }
    fn translucent_media(mut l: ResMut<Log>) { l.0.push("translucent_media"); }
    fn medium(mut l: ResMut<Log>) { l.0.push("medium"); }
    fn post_transparent(mut l: ResMut<Log>) { l.0.push("post_transparent"); }
    fn water_motion(mut l: ResMut<Log>) { l.0.push("water_motion"); }
    fn sky_motion(mut l: ResMut<Log>) { l.0.push("sky_motion"); }
    fn translucent_motion(mut l: ResMut<Log>) { l.0.push("translucent_motion"); }
    fn heat_haze(mut l: ResMut<Log>) { l.0.push("heat_haze"); }
    fn sun_glare(mut l: ResMut<Log>) { l.0.push("sun_glare"); }
    fn lens(mut l: ResMut<Log>) { l.0.push("lens"); }
    fn capture(mut l: ResMut<Log>) { l.0.push("capture"); }

    /// Stands in for Bevy's private `render_sky` (after `RenderSkyInputs` & water, before transparent).
    fn sky(mut l: ResMut<Log>) {
        l.0.push("sky");
    }

    fn setup(order: &[usize]) -> SubApp {
        let mut sub = SubApp::new();
        sub.init_resource::<Log>();
        sub.configure_sets(
            Core3d,
            (
                Core3dSystems::Prepass,
                Core3dSystems::MainPass,
                Core3dSystems::EarlyPostProcess,
                Core3dSystems::PostProcess,
            )
                .chain(),
        );
        sub.add_systems(
            Core3d,
            sky.after(RenderSkyInputs)
                .after(main_opaque_pass_3d)
                .after(main_transmissive_pass_3d)
                .before(main_transparent_pass_3d),
        );
        for &i in order {
            match i {
                0 => add_pass_to(&mut sub, FrameStage::Night, night.into_system_set().intern(), &[], night),
                1 => add_pass_to(&mut sub, FrameStage::Clouds, clouds.into_system_set().intern(), &[], clouds),
                2 => add_pass_to(&mut sub, FrameStage::Snapshot, snapshot.into_system_set().intern(), &[], snapshot),
                3 => add_pass_to(&mut sub, FrameStage::Reflection, reflection.into_system_set().intern(), &[], reflection),
                4 => add_pass_to(&mut sub, FrameStage::Medium, medium.into_system_set().intern(), &[], medium),
                5 => add_pass_to(&mut sub, FrameStage::DepthCopy, depth_copy.into_system_set().intern(), &[], depth_copy),
                6 => add_pass_to(&mut sub, FrameStage::AtmosMarch, atmos_march.into_system_set().intern(), &[], atmos_march),
                7 => add_pass_to(&mut sub, FrameStage::TranslucentMedia, translucent_media.into_system_set().intern(), &[], translucent_media),
                8 => add_pass_to(&mut sub, FrameStage::PostWaterInputs, post_water_inputs.into_system_set().intern(), &[], post_water_inputs),
                9 => add_pass_to(&mut sub, FrameStage::PostTransparent, post_transparent.into_system_set().intern(), &[], post_transparent),
                10 => add_pass_to(&mut sub, FrameStage::WaterMotion, water_motion.into_system_set().intern(), &[], water_motion),
                11 => add_pass_to(&mut sub, FrameStage::SkyMotion, sky_motion.into_system_set().intern(), &[], sky_motion),
                12 => add_pass_to(&mut sub, FrameStage::TranslucentMotion, translucent_motion.into_system_set().intern(), &[], translucent_motion),
                13 => add_pass_to(&mut sub, FrameStage::HeatHaze, heat_haze.into_system_set().intern(), &[], heat_haze),
                14 => add_pass_to(&mut sub, FrameStage::SunGlare, sun_glare.into_system_set().intern(), &[], sun_glare),
                15 => add_pass_to(&mut sub, FrameStage::Lens, lens.into_system_set().intern(), &[], lens),
                16 => add_pass_to(&mut sub, FrameStage::PrePrepass, pre_prepass.into_system_set().intern(), &[], pre_prepass),
                17 => add_pass_to(&mut sub, FrameStage::PreMain, pre_main.into_system_set().intern(), &[], pre_main),
                _ => add_pass_to(&mut sub, FrameStage::Capture, capture.into_system_set().intern(), &[], capture),
            }
        }
        anchor_night_after_render_sky(&mut sub, &[]);
        sub
    }

    fn run(order: &[usize]) -> Vec<&'static str> {
        let mut sub = setup(order);
        assert_frame_order(sub.world());
        sub.world_mut().run_schedule(Core3d);
        sub.world().resource::<Log>().0.clone()
    }

    /// The declared `FrameStage` order holds across forward, reversed, and scrambled plugin add orders,
    /// and `assert_frame_order` verifies every transitive edge in the `Core3d` dependency graph.
    #[test]
    fn order_is_the_enums_for_any_add_order() {
        let forward: Vec<usize> = (0..19).collect();
        let reversed: Vec<usize> = (0..19).rev().collect();
        let scrambled = vec![18, 7, 15, 0, 11, 2, 13, 5, 8, 16, 10, 4, 14, 1, 17, 6, 9, 3, 12];
        let want = [
            "pre_prepass",
            "pre_main",
            "snapshot",
            "reflection",
            "post_water_inputs",
            "sky",
            "night",
            "depth_copy",
            "atmos_march",
            "clouds",
            "translucent_media",
            "medium",
            "post_transparent",
            "water_motion",
            "sky_motion",
            "translucent_motion",
            "heat_haze",
            "sun_glare",
            "lens",
            "capture",
        ];
        for order in [forward, reversed, scrambled] {
            let log = run(&order);
            assert_eq!(log, want, "added in order {order:?}");
        }
    }

    /// Snapshot and SSPR run before the transmissive (water) pass; `PostWaterInputs`, `Night`,
    /// `DepthCopy`, `AtmosMarch`, `Clouds`, `TranslucentMedia`, and `Medium` all run strictly after it.
    #[test]
    fn water_draws_between_snapshot_and_weather() {
        let sub = setup(&[15, 13, 11, 9, 7, 5, 3, 2, 0, 1, 4, 6, 8]);
        assert_frame_order(sub.world());
    }
}
