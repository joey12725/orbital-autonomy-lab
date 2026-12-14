//! Replay equivalence: two runs, capture off and full, snapshot then continue, forks.

use oal_conformance::{answer, drive_until, finish, run, split24_with};
use oal_contract::{Choice, Time};
use oal_core::{Capture, DecisionTrace, Engine, Record, Sink};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Seen {
    records: usize,
    decisions: usize,
}

struct Collect(Arc<Mutex<Seen>>);

impl Sink for Collect {
    fn record(&mut self, _r: &Record) {
        self.0.lock().unwrap().records += 1;
    }
    fn decision(&mut self, _d: &DecisionTrace) {
        self.0.lock().unwrap().decisions += 1;
    }
}

#[test]
fn two_runs_have_one_digest() {
    for p in ["local_only", "static_split", "greedy_pull"] {
        let sc = split24_with(30, 95, 600);
        let a = run(&sc, p);
        let b = run(&sc, p);
        assert_eq!(a.digest(), b.digest(), "{p}");
        assert!(a.ledger().verify());
    }
}

#[test]
fn capture_has_no_physical_effect() {
    let sc = split24_with(30, 95, 600);
    let off = run(&sc, "greedy_pull");
    let seen = Arc::new(Mutex::new(Seen::default()));
    let mut full = Engine::new(&sc, 7, Capture::Full).unwrap();
    full.set_sink(Box::new(Collect(seen.clone())));
    full.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    assert_eq!(off.digest(), full.digest());
    let s = seen.lock().unwrap();
    assert_eq!(s.records, full.ledger().len());
    assert_eq!(s.decisions as u64, full.stats().decisions);
}

#[test]
fn snapshot_then_continue_matches_one_run() {
    let sc = split24_with(30, 95, 600);
    let whole = run(&sc, "greedy_pull");
    let mut e = Engine::new(&sc, 7, Capture::Off).unwrap();
    assert!(drive_until(&mut e, "greedy_pull", Time::secs(185)));
    let snap = e.snapshot();
    let mut restored = Engine::restore(&snap).unwrap();
    assert_eq!(restored.snapshot(), snap);
    finish(&mut e, "greedy_pull");
    finish(&mut restored, "greedy_pull");
    assert_eq!(e.digest(), whole.digest());
    assert_eq!(restored.digest(), whole.digest());
}

#[test]
fn a_fork_diverges_only_after_the_fork() {
    let sc = split24_with(30, 95, 600);
    let mut e = Engine::new(&sc, 7, Capture::Off).unwrap();
    assert!(drive_until(&mut e, "greedy_pull", Time::secs(65)));
    let at = e.ledger().len();
    let mut fork = e.clone();
    answer(&mut e, "greedy_pull");
    // The fork abstains on this barrier; the fallback defers.
    let reqs = fork.pending().to_vec();
    fork.submit(
        &reqs
            .iter()
            .map(|r| (r.key, Choice::abstain()))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    finish(&mut e, "greedy_pull");
    finish(&mut fork, "greedy_pull");
    assert_eq!(e.ledger().records()[..at], fork.ledger().records()[..at]);
    assert_ne!(e.digest(), fork.digest());
    assert!(fork.stats().abstained > 0);
}
