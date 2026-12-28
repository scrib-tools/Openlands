//! A solve that is given up on the way.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec2;

use super::*;
use crate::network::save::is_kept;

/// A brook of 60 m down a trough; `up`: metres its ground lies higher.
fn job(up: f64) -> NetworkJob {
    let line = |x: f64, half_width: f64| Area::Band { from: DVec2::new(x, -5.0), to: DVec2::new(x, 5.0), half_width };
    NetworkJob {
        ground: Arc::new(move |p: DVec2| (p.x > 0.0 && p.x < 60.0).then(|| up - 0.003 * p.x + (p.y.abs() - 4.0).max(0.0))),
        inflows: vec![Inflow { area: line(4.0, 3.0), discharge: 3.0 }],
        outlets: vec![Outlet { area: line(58.0, 2.5), level: None }],
        pools: Vec::new(),
        settings: NetworkSettings::default(),
    }
}

#[test]
fn a_solve_given_up_on_the_way_leaves_the_water_that_was_kept() {
    let dir = tempfile::tempdir().unwrap();
    let asked = Arc::new(AtomicU64::new(0));
    let after = |most: u64| {
        let asked = asked.clone();
        asked.store(0, Ordering::Relaxed);
        move || asked.fetch_add(1, Ordering::Relaxed) >= most
    };
    let (old, new) = (job(0.0), job(0.5));
    assert!(solve_unless(&old, dir.path(), after(u64::MAX)).is_some_and(|a| a.network.is_ok() && !a.loaded));
    let all = asked.load(Ordering::Relaxed);
    for most in [0, 1, all / 2] {
        assert!(solve_unless(&new, dir.path(), after(most)).is_none(), "{most} of {all}");
        assert!(is_kept(&old, dir.path()) && !is_kept(&new, dir.path()));
    }
    // Not given up: the same water as ever.
    let answer = solve_unless(&new, dir.path(), after(u64::MAX)).unwrap();
    assert!(!answer.loaded && is_kept(&new, dir.path()));
    let same = answer.network.unwrap() == solve_or_load(&new, &dir.path().join("other")).network.unwrap();
    assert!(same);
}
