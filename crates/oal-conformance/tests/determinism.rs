//! Replay equivalence: two runs, capture off and full, snapshot then continue, forks, and link
//! identity independent of how the scenario lists its links.

use oal_conformance::{answer, drive_until, finish, run, split24_with, FnPolicy};
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::{Capture, DecisionTrace, Digest, Engine, Record, RecordKind, Sink};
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
    assert_eq!(
        e.ledger().records().slice(..at),
        fork.ledger().records().slice(..at)
    );
    assert_ne!(e.digest(), fork.digest());
    assert!(fork.stats().abstained > 0);
}

/// E has one terminal and two neighbours whose windows open at the same instant; the policy
/// offers to the first peer it may. Returns who got E's terminal when, who committed the input,
/// and the digest.
fn contended_terminal(
    links: &[(u32, u32)],
) -> (Vec<(Time, oal_core::Subject)>, Vec<Option<AssetId>>, Digest) {
    let (e, d, x) = (42, 999, 1000);
    let h = Time::secs(700);
    let mut b = Builder::new("contended", h);
    b.compute(e, "E", 95, 1, 1)
        .compute(d, "D", 60, 1, 4)
        .compute(x, "X", 60, 1, 4);
    for (a, z) in links {
        b.link(*a, *z, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    }
    b.job(1, e, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    let mut eng = Engine::new(&b.build(), 1, Capture::Off).unwrap();
    eng.run(|_| {
        Box::new(FnPolicy(|r: &LocalRecord| {
            r.candidates
                .iter()
                .find(|c| matches!(c.action, Action::Offer { .. }))
                .map_or_else(Choice::abstain, |c| Choice::pick(c.id))
        }))
    })
    .unwrap();
    let alloc = eng
        .ledger()
        .of_kind(RecordKind::TerminalsAllocated)
        .map(|r| (r.time, r.subject))
        .collect();
    let committed = eng
        .ledger()
        .of_kind(RecordKind::InputCommitted)
        .map(|r| r.actor)
        .collect();
    (alloc, committed, eng.digest())
}

#[test]
fn link_orientation_and_declaration_order_do_not_change_physics() {
    let (e, d, x) = (42, 999, 1000);
    let base = contended_terminal(&[(e, d), (e, x)]);
    // E-D, the lower canonical pair, wins the terminal; E-X waits for it.
    assert_eq!(
        base.0[0],
        (Time::ZERO, oal_core::Subject::Link(AssetId(e), AssetId(d)))
    );
    assert_eq!(base.1, vec![Some(AssetId(d))]);
    for links in [
        [(d, e), (e, x)],
        [(e, d), (x, e)],
        [(e, x), (e, d)],
        [(x, e), (d, e)],
    ] {
        assert_eq!(contended_terminal(&links), base, "{links:?}");
    }
}

#[test]
fn a_shuffled_and_reoriented_link_list_gives_the_same_digest() {
    let base = split24_with(30, 95, 600);
    let mut shuffled = base.clone();
    shuffled.links.reverse();
    shuffled.links.swap(1, 5);
    for l in shuffled.links.iter_mut().step_by(2) {
        std::mem::swap(&mut l.a, &mut l.b);
        std::mem::swap(&mut l.ab, &mut l.ba);
    }
    assert_ne!(base.links, shuffled.links);
    for p in ["local_only", "static_split", "greedy_pull"] {
        let a = run(&base, p);
        let b = run(&shuffled, p);
        assert_eq!(a.digest(), b.digest(), "{p}");
        // Link subjects name the pair lower asset first.
        for r in a.ledger().records() {
            if let oal_core::Subject::Link(x, y) = r.subject {
                assert!(x < y, "{p}: {r:?}");
            }
        }
    }
}
