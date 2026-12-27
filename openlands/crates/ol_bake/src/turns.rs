//! How the products of one [`Baker::bake`] call get to the rayon pool: a few short jobs at a time, not all at once.
//!
//! Chains side by side ([`crate::run_chains`]) share the pool, whose queue is first come, first served. A call that puts a
//! hundred thousand products there makes every other chain wait until the last of them has begun, and a chain that is
//! mostly one thread's work then starts it late, with the other threads idle. So the calling thread keeps [`JOBS_A_THREAD`]
//! jobs a thread in the queue; each makes products for [`TURN`] and goes to the end of the queue again. It takes [`RUN`]
//! neighbours at once: they read the same things, which threads side by side on them would each read and decode.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Long against queueing a job (some µs), short against a chain's own work.
const TURN: Duration = Duration::from_millis(50); // tunables: const (a scheduler's grain: products and their order of use don't depend on it)
/// What one thread takes of the list at a time; what it has no time for goes back.
const RUN: usize = 32; // tunables: const (as above)
/// Two, so that a thread that ends its turn finds the next job there.
const JOBS_A_THREAD: usize = 2; // tunables: const (as above)

struct State {
    ready: VecDeque<usize>,
    jobs: usize,
}

/// The nodes of a graph that may start now, and the jobs that take them.
pub(crate) struct Turns {
    state: Mutex<State>,
    changed: Condvar,
}

impl Turns {
    pub(crate) fn new(ready: Vec<usize>) -> Self {
        Self { state: Mutex::new(State { ready: ready.into(), jobs: 0 }), changed: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `node` on the pool for every ready node and those it says are ready after it, which go first (they read what was
    /// just made). Blocks this thread, so call it outside the pool only.
    pub(crate) fn run(&self, node: impl Fn(usize) -> Vec<usize> + Sync) {
        let most = rayon::current_num_threads() * JOBS_A_THREAD;
        rayon::in_place_scope(|s| {
            loop {
                let mut state = self.lock();
                while state.jobs > 0 && (state.ready.is_empty() || state.jobs >= most) {
                    state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
                if state.ready.is_empty() {
                    return;
                }
                state.jobs += 1;
                drop(state);
                s.spawn(|_| self.turn(&node));
            }
        });
    }

    fn turn(&self, node: &impl Fn(usize) -> Vec<usize>) {
        /// Counted off even when a node panics, or [`Turns::run`] would wait forever.
        struct Ends<'a>(&'a Turns);
        impl Drop for Ends<'_> {
            fn drop(&mut self) {
                self.0.lock().jobs -= 1;
                self.0.changed.notify_one();
            }
        }
        let _ends = Ends(self);
        let started = Instant::now();
        while started.elapsed() < TURN {
            let mut run: VecDeque<usize> = {
                let mut state = self.lock();
                let n = state.ready.len().min(RUN);
                state.ready.drain(..n).collect()
            };
            if run.is_empty() {
                return;
            }
            let mut freed = Vec::new();
            while let Some(i) = run.pop_front() {
                freed.extend(node(i));
                if started.elapsed() >= TURN {
                    break;
                }
            }
            if !(freed.is_empty() && run.is_empty()) {
                let mut state = self.lock();
                freed.into_iter().chain(run).rev().for_each(|i| state.ready.push_front(i));
                drop(state);
                self.changed.notify_one();
            }
        }
    }
}
