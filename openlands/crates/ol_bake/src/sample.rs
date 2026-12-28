//! `<game> bake --verify N` (bake.md "Execution", "CLI"): every Nth product of each step made again and held against the
//! stored one, one step after another, so that each step's wall time is its own.

use std::collections::BTreeMap;
use std::fmt;
use std::time::{Duration, Instant};

use crate::{BakeError, Baker, ProductKey};

/// What making every Nth product of one step again showed.
#[derive(Debug)]
pub struct StepCheck {
    pub step: String,
    /// Products the session has of it.
    pub products: usize,
    pub checked: usize,
    /// Came out with other bytes than the stored ones.
    pub differ: Vec<ProductKey>,
    pub failed: Vec<(ProductKey, BakeError)>,
    /// Nothing else ran meanwhile; no store write is in it.
    pub wall: Duration,
}

impl StepCheck {
    pub fn is_good(&self) -> bool {
        self.differ.is_empty() && self.failed.is_empty()
    }
}

impl fmt::Display for StepCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { step, products, checked, differ, failed, wall } = self;
        write!(f, "{step:20} {checked:6} of {products:6}: {} differ, {} failed, {:8.3} s", differ.len(), failed.len(), wall.as_secs_f64())
    }
}

impl Baker {
    /// Makes every `every`th product (in key order) of the session's steps again, `only` these if any are named.
    pub fn verify_sample(&self, every: usize, only: &[String]) -> Vec<StepCheck> {
        let mut steps: BTreeMap<String, Vec<ProductKey>> = BTreeMap::new();
        for key in self.manifest().products.into_keys() {
            if self.pinned(&key).is_none() && (only.is_empty() || only.contains(&key.step)) {
                steps.entry(key.step.clone()).or_default().push(key);
            }
        }
        steps
            .into_iter()
            .map(|(step, keys)| {
                let products = keys.len();
                let sample: Vec<ProductKey> = keys.into_iter().step_by(every.max(1)).collect();
                let started = Instant::now();
                let results = self.verify(&sample);
                let wall = started.elapsed();
                let (mut differ, mut failed) = (Vec::new(), Vec::new());
                for (key, result) in results {
                    match result {
                        Ok(true) => {}
                        Ok(false) => differ.push(key),
                        Err(e) => failed.push((key, e)),
                    }
                }
                StepCheck { step, products, checked: sample.len(), differ, failed, wall }
            })
            .collect()
    }
}
