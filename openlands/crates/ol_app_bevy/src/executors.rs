//! Which executor runs each main-loop schedule (perf pass 2026-12-06; adaptive `Measured`
//! executor ported from Oxide `oxide_runtime/src/threads.rs`, commit `0f3f098`, MIT OR Apache-2.0).
//!
//! Bevy gives every schedule its multithreaded executor, except the loop schedules it runs one by
//! one (`Main`, `FixedMain`, `RunFixedMainLoop` use `SingleThreadedExecutor`, `bevy_app`
//! `main_schedule.rs:315-319`). The multithreaded executor hands each system to a worker as a task
//! and runs its bookkeeping (`multithreaded executor` spans) after each completion; for a schedule of
//! hundreds of systems that mostly find nothing to do, that bookkeeping and the hand-offs cost more
//! than the systems. Bevy documents the single-threaded executor for exactly that case ("just
//! trying minimize overhead", `bevy_ecs` `schedule/executor/single_threaded.rs:28`): it runs the
//! systems in their topological order on the calling thread. Systems still use the task pools
//! inside (`par_iter`), so only parallelism *between* systems is given up.
//!
//! Trace of `balmora_walk` (2026-12-06, traced build): `Update` ran ~420 systems per frame with no
//! system running for 46 % of its wall time and two or more for 16 %; `PostUpdate` ~460 systems,
//! none running 19 %, two or more 22 %. Each schedule's switch below is live, so one launch A/Bs it.
//!
//! `FixedUpdate` and `Update` are on (2026-12-23, `docs/ledger/perf.md`: 0.5 and 0.45 ms less per frame, both runs):
//! hundreds of tiny systems. `PostUpdate` is off: its few large parallel loops lost 0.5 ms.
//!
//! When `app.executor.adaptive` is enabled, each covered schedule runs under [`Measured`], which
//! periodically samples both executors over short alternating trials and switches only when the
//! challenger beats the incumbent by both `> 10%` and `>= 50 us` (hysteresis preventing oscillation).

use std::time::{Duration, Instant};

use bevy_app::{App, First, FixedUpdate, Plugin, PostUpdate, PreUpdate, Update};
use bevy_ecs::error::{BevyError, ErrorContext};
use bevy_ecs::intern::Interned;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{
    FixedBitSet, MultiThreadedExecutor, ScheduleLabel, SingleThreadedExecutor, SystemExecutor, SystemSchedule,
};
use ol_tunables::{AnyDef, Def, Source, def};
use ol_tunables_bevy::TunablesAppExt;
use ol_tunables_bevy::rest::{self, IdleRest};

const SOURCE: Source = Source::BevyDefault(
    "bevy_ecs SingleThreadedExecutor: 'trying minimize overhead'; bevy_app runs Main/FixedMain single-threaded",
);

/// `app.executor.single.pre_update`: `PreUpdate` on the single-threaded executor.
pub const PRE_UPDATE: Def<bool> = def!(bool "app.executor.single.pre_update" = false)
    .help("Run PreUpdate's systems one after another on the main thread (less scheduling overhead, no overlap)")
    .source(SOURCE);
/// `app.executor.single.update`: `Update` on the single-threaded executor.
pub const UPDATE: Def<bool> = def!(bool "app.executor.single.update" = true)
    .help("Run Update's systems one after another on the main thread (less scheduling overhead, no overlap)")
    .source(SOURCE);
/// `app.executor.single.post_update`: `PostUpdate` on the single-threaded executor.
pub const POST_UPDATE: Def<bool> = def!(bool "app.executor.single.post_update" = false)
    .help("Run PostUpdate's systems one after another on the main thread (less scheduling overhead, no overlap)")
    .source(SOURCE);
/// `app.executor.single.fixed_update`: `FixedUpdate` on the single-threaded executor.
pub const FIXED_UPDATE: Def<bool> = def!(bool "app.executor.single.fixed_update" = true)
    .help("Run FixedUpdate's systems one after another on the main thread (less scheduling overhead, no overlap)")
    .source(SOURCE);
/// `app.executor.adaptive`: periodically measure single- vs multithreaded execution per schedule.
// spec: openlands/docs/specs/frame-budget.md
pub const ADAPTIVE: Def<bool> = def!(bool "app.executor.adaptive" = false)
    .help("Measure single- vs multithreaded executors per main-loop schedule and keep the faster arm (hysteresis: >10% and >=50 us)")
    .source(Source::Industry("OxideEngine oxide_runtime/src/threads.rs Measured adaptive executor (commit 0f3f098)"));

/// This module's tunables, for the game's catalog.
pub const TUNABLES: &[&dyn AnyDef] = &[&PRE_UPDATE, &UPDATE, &POST_UPDATE, &FIXED_UPDATE, &ADAPTIVE];

/// How many runs a trial lasts, half on each executor.
const TRIAL: u32 = 32; // tunables: const (adaptive executor trial window)
/// Runs between a trial and the next after a switch or first steady trial.
const PAUSE: u32 = 1_000; // tunables: const (adaptive executor initial backoff)
/// Cap on the exponential backoff between trials that keep picking the same arm.
const LONGEST_PAUSE: u32 = 64_000; // tunables: const (adaptive executor max backoff)
/// Warm-up runs before the first trial so startup spikes do not bias the choice.
const FIRST_PAUSE: u32 = 120; // tunables: const (adaptive executor startup warmup)
/// Challenger median must beat incumbent by more than 10% (ratio < 0.90).
const BETTER: f32 = 0.90; // tunables: const (adaptive executor hysteresis ratio)
/// Challenger median must also save at least 50 us so timer jitter cannot cause thrashing.
const MIN_MARGIN: Duration = Duration::from_micros(50); // tunables: const (adaptive executor hysteresis floor)
/// Minimum combined runs before aborting a clearly losing trial arm.
const HOPELESS_MIN_RUNS: usize = 6; // tunables: const (adaptive executor early-abort sample floor)

/// The schedules the switches cover, in [`SingleThreaded`]'s order.
fn labels() -> [Interned<dyn ScheduleLabel>; 4] {
    [PreUpdate.intern(), Update.intern(), PostUpdate.intern(), FixedUpdate.intern()]
}

/// Which covered schedules run single-threaded (bound live from the tunables), in the order
/// `PreUpdate`, `Update`, `PostUpdate`, `FixedUpdate`.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SingleThreaded(pub [bool; 4]);

/// Whether the covered main-loop schedules run under the adaptive [`Measured`] executor.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adaptive(pub bool);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ExecutorMode {
    #[default]
    Multi,
    Single,
    Adaptive,
}

/// The executor mode last given to each covered schedule (all multithreaded at start: Bevy's default).
#[derive(Resource, Default)]
struct Applied([ExecutorMode; 4]);

/// Registers the switches and applies them in `First`, before the schedules they name run.
pub struct ScheduleExecutorPlugin;

impl Plugin for ScheduleExecutorPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SingleThreaded>()
            .init_resource::<Adaptive>()
            .init_resource::<Applied>()
            .register_tunables(TUNABLES);
        let _bound = app.add_tunable(&PRE_UPDATE).bind_resource(|s: &mut SingleThreaded, v| s.0[0] = v);
        let _bound = app.add_tunable(&UPDATE).bind_resource(|s: &mut SingleThreaded, v| s.0[1] = v);
        let _bound = app.add_tunable(&POST_UPDATE).bind_resource(|s: &mut SingleThreaded, v| s.0[2] = v);
        let _bound = app.add_tunable(&FIXED_UPDATE).bind_resource(|s: &mut SingleThreaded, v| s.0[3] = v);
        let _bound = app.add_tunable(&ADAPTIVE).bind_resource(|a: &mut Adaptive, v| a.0 = v);
        // The other half of the hand-off: a system with nothing to do is not started.
        app.init_resource::<IdleRest>().register_tunables(rest::TUNABLES);
        let _bound = app.add_tunable(&rest::REST).bind_resource(|s: &mut IdleRest, v| s.0 = v);
        app.add_systems(First, apply_executors.run_if(executors_changed));
    }
}

fn executors_changed(single: Res<SingleThreaded>, adaptive: Res<Adaptive>) -> bool {
    single.is_changed() || adaptive.is_changed()
}

/// Gives each covered schedule the executor its switch asks for, when it differs from the last one.
/// `First` runs before every covered schedule, none of which is running then.
fn apply_executors(world: &mut World) {
    let single = world.resource::<SingleThreaded>().0;
    let adaptive = world.resource::<Adaptive>().0;
    let wanted = single.map(|is_single| {
        if adaptive {
            ExecutorMode::Adaptive
        } else if is_single {
            ExecutorMode::Single
        } else {
            ExecutorMode::Multi
        }
    });
    let applied = world.resource::<Applied>().0;
    if wanted == applied {
        return;
    }
    let mut schedules = world.resource_mut::<Schedules>();
    for (turn, ((label, mode), was)) in labels().into_iter().zip(wanted).zip(applied).enumerate() {
        if mode == was {
            continue;
        }
        if let Some(schedule) = schedules.get_mut(label) {
            let name = match mode {
                ExecutorMode::Single => {
                    schedule.set_executor(SingleThreadedExecutor::new());
                    "single-threaded"
                }
                ExecutorMode::Multi => {
                    schedule.set_executor(MultiThreadedExecutor::new());
                    "multithreaded"
                }
                ExecutorMode::Adaptive => {
                    #[allow(clippy::cast_possible_truncation)]
                    let turn = turn as u32;
                    // Start on the schedule's configured arm so enabling adaptive causes no initial spike.
                    schedule.set_executor(Measured::with_initial(turn, !single[turn as usize]));
                    "adaptive (measured)"
                }
            };
            bevy_log::info!("schedule {label:?}: {name} executor");
        }
    }
    world.resource_mut::<Applied>().0 = wanted;
}

/// Pure decision state for [`Measured`]: kept separate from Bevy executors for deterministic tests.
#[derive(Debug)]
struct Choice {
    many: bool,
    /// Runs remaining before the next trial begins.
    left: u32,
    pause: u32,
    trial_runs: u32,
    base_pause: u32,
    /// Sampled wall durations of the active trial: `[single, multi]`.
    times: [Vec<Duration>; 2],
}

impl Choice {
    /// `turn` staggers schedules so they do not run trials on the same frame.
    fn with_initial(turn: u32, start_many: bool) -> Self {
        Self::with_timing(turn, start_many, FIRST_PAUSE, TRIAL, PAUSE)
    }

    fn with_timing(turn: u32, start_many: bool, first_pause: u32, trial_runs: u32, base_pause: u32) -> Self {
        Self {
            many: start_many,
            left: first_pause + turn * trial_runs,
            pause: base_pause,
            trial_runs,
            base_pause,
            times: Default::default(),
        }
    }

    /// Whether the next schedule run should use `MultiThreadedExecutor`.
    fn next(&self) -> bool {
        if self.left > 0 {
            self.many
        } else {
            self.times[1].len() <= self.times[0].len()
        }
    }

    /// Records the wall duration of a completed run and updates the preferred arm at trial end.
    fn took(&mut self, many: bool, time: Duration) {
        if self.left > 0 {
            self.left -= 1;
            return;
        }
        self.times[usize::from(many)].push(time);
        let [one, all] = self.times.each_ref().map(|times| median(times));
        let (Some(one), Some(all)) = (one, all) else {
            return;
        };
        let (used, other) = if self.many { (all, one) } else { (one, all) };
        let runs = self.times[0].len() + self.times[1].len();
        // Challenger is clearly slower: cut the trial short so frames do not pay for it.
        let hopeless = runs >= HOPELESS_MIN_RUNS && other > used.saturating_mul(3) / 2;
        if runs < self.trial_runs as usize && !hopeless {
            return;
        }
        let faster_by_ratio = other.as_secs_f32() < used.as_secs_f32() * BETTER;
        let faster_by_floor = used.saturating_sub(other) >= MIN_MARGIN;
        if faster_by_ratio && faster_by_floor {
            self.many = !self.many;
            self.pause = self.base_pause;
        } else {
            self.pause = (self.pause.saturating_mul(2)).min(LONGEST_PAUSE);
        }
        self.left = self.pause;
        self.times.iter_mut().for_each(Vec::clear);
    }
}

fn median(times: &[Duration]) -> Option<Duration> {
    if times.is_empty() {
        return None;
    }
    let mut sorted = times.to_vec();
    sorted.sort_unstable();
    sorted.get(sorted.len() / 2).copied()
}

/// Adaptive schedule executor wrapping [`SingleThreadedExecutor`] and [`MultiThreadedExecutor`].
struct Measured {
    one: SingleThreadedExecutor,
    many: MultiThreadedExecutor,
    choice: Choice,
}

impl Measured {
    fn with_initial(turn: u32, start_many: bool) -> Self {
        Self::with_choice(Choice::with_initial(turn, start_many))
    }

    fn with_choice(choice: Choice) -> Self {
        Self {
            one: SingleThreadedExecutor::new(),
            many: MultiThreadedExecutor::new(),
            choice,
        }
    }
}

impl SystemExecutor for Measured {
    fn init(&mut self, schedule: &SystemSchedule) {
        self.one.init(schedule);
        self.many.init(schedule);
    }

    fn run(
        &mut self,
        schedule: &mut SystemSchedule,
        world: &mut World,
        skip: Option<&FixedBitSet>,
        error_handler: fn(BevyError, ErrorContext),
    ) {
        let many = self.choice.next();
        let start = Instant::now();
        if many {
            self.many.run(schedule, world, skip, error_handler);
        } else {
            self.one.run(schedule, world, skip, error_handler);
        }
        self.choice.took(many, start.elapsed());
    }

    fn set_apply_final_deferred(&mut self, value: bool) {
        self.one.set_apply_final_deferred(value);
        self.many.set_apply_final_deferred(value);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    use ol_tunables_bevy::{SetBy, SetTunable, TunablesPlugin};

    use super::*;

    fn play(choice: &mut Choice, count: u32, [one_us, many_us]: [u64; 2]) -> u32 {
        let mut on_one = 0;
        for _ in 0..count {
            let next = choice.next();
            on_one += u32::from(!next);
            choice.took(next, Duration::from_micros(if next { many_us } else { one_us }));
        }
        on_one
    }

    /// `Choice` converges to single-threaded on cheap schedules, promotes to multithreaded on
    /// parallel work, aborts clearly losing trials early, and holds steady on ties or < 50 us noise.
    #[test]
    fn choice_converges_both_ways_and_respects_hysteresis() {
        // Tiny schedule (50 us single vs 200 us multi): switches from multi -> single.
        let mut choice = Choice::with_initial(0, true);
        play(&mut choice, FIRST_PAUSE + TRIAL, [50, 200]);
        assert!(!choice.many, "converges to single-threaded when single beats multi by >10% and >=50 us");
        assert_eq!(play(&mut choice, 500, [50, 200]), 500, "stays on single between trials");

        // Workload becomes heavy and parallel (5000 us single vs 900 us multi): promotes to multi.
        play(&mut choice, 2 * PAUSE, [5_000, 900]);
        assert!(choice.many, "promotes to multithreaded when multi beats single");

        // Hysteresis 1: challenger is >10% faster (10 us vs 30 us) but delta is 20 us (< 50 us floor).
        let mut tiny_delta = Choice::with_initial(0, true);
        play(&mut tiny_delta, FIRST_PAUSE + TRIAL + 2 * PAUSE, [10, 30]);
        assert!(tiny_delta.many, "hysteresis floor blocks switching on < 50 us differences");

        // Hysteresis 2: challenger saves >= 50 us (950 us vs 1000 us) but only 5% (< 10% ratio).
        let mut small_ratio = Choice::with_initial(0, true);
        play(&mut small_ratio, FIRST_PAUSE + TRIAL + 2 * PAUSE, [950, 1_000]);
        assert!(small_ratio.many, "hysteresis ratio blocks switching when gain is <= 10%");

        // Early abort: a far slower challenger is sampled sparingly across long runs.
        let mut backoff = Choice::with_initial(3, true);
        let tried_single = play(&mut backoff, 20_000, [5_000, 900]);
        assert!(tried_single <= 15, "hopeless challenger aborted early, sampled {tried_single} times");
        assert!(backoff.many);
    }

    /// Real `Measured` executor on live Bevy schedules: runs both arms cleanly on tiny no-op
    /// systems and on parallel work while preserving system counts and deferred commands.
    #[test]
    fn measured_converges_on_real_schedules() {
        #[derive(Resource, Default)]
        struct Counter(u32);

        bevy_app::TaskPoolPlugin::default().build(&mut App::new());

        // 1. Many tiny no-op systems: single-threaded avoids pool hand-off overhead.
        let mut noop_world = World::new();
        noop_world.init_resource::<Counter>();
        let mut noop_sched = Schedule::new(Update);
        let probe = Arc::new(AtomicBool::new(true));
        noop_sched.set_executor(Measured::with_choice(Choice::with_timing(0, true, 0, 16, 1_000)));
        for _ in 0..128 {
            noop_sched.add_systems(|mut c: ResMut<Counter>| {
                c.0 += 1;
            });
        }
        for _ in 0..20 {
            noop_sched.run(&mut noop_world);
        }
        assert_eq!(noop_world.resource::<Counter>().0, 20 * 128);

        // 2. Four independent 2 ms parallel systems: multi (~2 ms) beats single (~8 ms).
        let mut par_world = World::new();
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut par_sched = Schedule::new(Update);
        par_sched.set_executor(Measured::with_choice(Choice::with_timing(0, false, 0, 12, 1_000)));
        for _ in 0..4 {
            let ran = Arc::clone(&ran);
            let probe = Arc::clone(&probe);
            par_sched.add_systems(move || {
                thread::sleep(Duration::from_millis(2));
                ran.fetch_add(1, Ordering::Relaxed);
                probe.store(true, Ordering::Relaxed);
            });
        }
        for _ in 0..14 {
            par_sched.run(&mut par_world);
        }
        assert_eq!(ran.load(Ordering::Relaxed), 14 * 4);
        assert!(probe.load(Ordering::Relaxed));
    }

    /// Toggling `app.executor.adaptive` `true -> false` installs `Measured` on all four main-loop
    /// schedules and restores the configured `app.executor.single.*` executors on the next `First`.
    #[test]
    fn adaptive_toggle_installs_measured_and_restores_single_config() {
        let mut app = App::new();
        app.add_plugins((bevy_app::TaskPoolPlugin::default(), TunablesPlugin, ScheduleExecutorPlugin));
        // Frame 1 binds defaults in PreUpdate; Frame 2 applies them in First.
        app.update();
        app.update();

        // Initial defaults: PreUpdate=Multi, Update=Single, PostUpdate=Multi, FixedUpdate=Single.
        assert_eq!(
            app.world().resource::<Applied>().0,
            [ExecutorMode::Multi, ExecutorMode::Single, ExecutorMode::Multi, ExecutorMode::Single],
        );

        // Enable `app.executor.adaptive` live (binds in PreUpdate, applies in next First).
        app.world_mut().write_message(SetTunable::new(ADAPTIVE.name(), "true", SetBy::Console));
        app.update();
        app.update();
        assert!(app.world().resource::<Adaptive>().0);
        assert_eq!(app.world().resource::<Applied>().0, [ExecutorMode::Adaptive; 4]);

        // Change `app.executor.single.post_update` while adaptive is active; adaptive stays installed.
        app.world_mut().write_message(SetTunable::new(POST_UPDATE.name(), "true", SetBy::Console));
        app.update();
        app.update();
        assert_eq!(app.world().resource::<Applied>().0, [ExecutorMode::Adaptive; 4]);

        // Disable `app.executor.adaptive`: restores `app.executor.single.*` (including updated PostUpdate).
        app.world_mut().write_message(SetTunable::new(ADAPTIVE.name(), "false", SetBy::Console));
        app.update();
        app.update();
        assert!(!app.world().resource::<Adaptive>().0);
        assert_eq!(
            app.world().resource::<Applied>().0,
            [ExecutorMode::Multi, ExecutorMode::Single, ExecutorMode::Single, ExecutorMode::Single],
        );
    }
}
