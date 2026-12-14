//! Golden fixtures, digests and cross-crate invariants for the shared engine.
//!
//! The tests live in `tests/`. This library holds the helpers they share: loading the split
//! fixture with overrides, running it with a named rule policy, and a policy made from a closure.

pub mod embed;

use oal_contract::{Choice, LocalRecord, Policy};
use oal_core::{Capture, Engine, Scenario};
use std::path::PathBuf;

/// The split fixture manifest.
pub fn split24_path() -> PathBuf {
    oal_scenario::scenarios_dir().join("split24.toml")
}

/// The split fixture with `key=value` overrides applied.
pub fn split24(sets: &[String]) -> Scenario {
    oal_scenario::load(&split24_path(), sets)
        .expect("split24 resolves")
        .scenario
}

/// The split fixture with return window `w` seconds, E at `e_secs` per job, and the return
/// link opening at `open` seconds.
pub fn split24_with(w: i64, e_secs: i64, open: i64) -> Scenario {
    split24(&[
        format!("scenario.params.return_window_s={w}"),
        format!("scenario.params.e_seconds_per_job={e_secs}"),
        format!("scenario.params.return_open_s={open}"),
    ])
}

/// Runs a scenario to the end with one named rule policy on every node and checks invariants.
pub fn run(sc: &Scenario, policy: &str) -> Engine {
    let mut e = Engine::new(sc, 7, Capture::Off).expect("valid scenario");
    e.run(|_| oal_policy::by_name(policy).expect("known policy"))
        .expect("run completes");
    e.check_invariants().expect("invariants hold");
    e
}

/// A policy from a closure, for tests.
pub struct FnPolicy<F>(pub F);

impl<F: FnMut(&LocalRecord) -> Choice + Send> Policy for FnPolicy<F> {
    fn name(&self) -> &str {
        "fn"
    }
    fn decide(&mut self, record: &LocalRecord) -> Choice {
        (self.0)(record)
    }
}

/// Answers every pending request with the named policy (fresh stateless instances).
pub fn answer(e: &mut Engine, policy: &str) {
    let reqs = e.pending().to_vec();
    let mut p = oal_policy::by_name(policy).expect("known policy");
    let out: Vec<_> = reqs.iter().map(|r| (r.key, p.decide(&r.record))).collect();
    e.submit(&out).expect("responses accepted");
}

/// Advances with the named policy until a decision barrier at or after `t`, leaving that
/// barrier's requests unanswered. Returns false if the episode ended first.
pub fn drive_until(e: &mut Engine, policy: &str, t: oal_contract::Time) -> bool {
    loop {
        if !e.pending().is_empty() {
            if e.now() >= t {
                return true;
            }
            answer(e, policy);
        }
        match e.advance().expect("advance") {
            oal_core::Boundary::Terminal => return false,
            oal_core::Boundary::Decisions(_) => {}
        }
    }
}

/// Runs to the end with the named policy, answering any pending requests first.
pub fn finish(e: &mut Engine, policy: &str) {
    drive_until(e, policy, oal_contract::Time::MAX);
}
