//! The 24-job network split, earned through real messages and real policy decisions.

use oal_conformance::{run, split24_with};
use oal_contract::{AssetId, Time};
use oal_core::{RecordKind, Subject};
use oal_eval::summarize;

const D: AssetId = AssetId(999);
const E: AssetId = AssetId(42);
const F: AssetId = AssetId(1);
const POLICIES: [&str; 3] = ["local_only", "static_split", "greedy_pull"];

fn finishes(e: &oal_core::Engine, who: AssetId) -> Vec<i64> {
    e.ledger()
        .of_kind(RecordKind::WorkFinished)
        .filter(|r| r.actor == Some(who))
        .filter(|r| matches!(r.subject, Subject::Attempt(a) if a.job.0 <= 24))
        .map(|r| r.time.0 / 1_000_000)
        .collect()
}

#[test]
fn on_time_counts_for_every_window() {
    for w in 0..=30i64 {
        for (p, cap) in POLICIES.iter().zip([6, 22, 24]) {
            let e = run(&split24_with(w, 95, 600), p);
            let s = summarize(&e);
            let want = cap.min(w as usize);
            assert_eq!(s.on_time_cohort, want, "{p} W={w}");
            assert_eq!(s.split_delivered, want, "{p} W={w}");
            assert_eq!(s.cohort_jobs, 24);
        }
    }
}

#[test]
fn local_only_completes_every_95_s() {
    let e = run(&split24_with(30, 95, 600), "local_only");
    let f: Vec<i64> = finishes(&e, E).into_iter().filter(|t| *t <= 600).collect();
    assert_eq!(f, (1..=6).map(|k| 95 * k).collect::<Vec<_>>());
    assert!(finishes(&e, D).is_empty() && finishes(&e, F).is_empty());
}

#[test]
fn greedy_pull_allocates_9_6_9() {
    let e = run(&split24_with(30, 95, 600), "greedy_pull");
    let peers: Vec<i64> = (1..=9).map(|k| 5 + 60 * k).collect();
    assert_eq!(finishes(&e, D), peers);
    assert_eq!(finishes(&e, F), peers);
    assert_eq!(finishes(&e, E), (1..=6).map(|k| 95 * k).collect::<Vec<_>>());
    // The last peer result reaches E, which holds the return contact, at 546 s.
    let staged: Vec<Time> = e
        .ledger()
        .of_kind(RecordKind::ResultStaged)
        .filter(|r| r.actor == Some(E))
        .map(|r| r.time)
        .collect();
    assert_eq!(staged.len(), 24);
    assert_eq!(
        staged.iter().filter(|t| **t != Time::secs(570)).max(),
        Some(&Time::secs(546))
    );
    let s = summarize(&e);
    assert_eq!(s.finished_by_role.get("D"), Some(&9));
    assert_eq!(s.finished_by_role.get("E"), Some(&6));
    assert_eq!(s.finished_by_role.get("F"), Some(&9));
    assert_eq!(s.value_staged, 24);
}

#[test]
fn static_split_assigns_8_8_8() {
    let e = run(&split24_with(30, 95, 600), "static_split");
    let mut by_peer = std::collections::BTreeMap::new();
    for r in e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .filter(|r| r.actor == Some(E))
    {
        *by_peer.entry(r.peer).or_insert(0) += 1;
    }
    assert_eq!(by_peer.get(&None), Some(&8));
    assert_eq!(by_peer.get(&Some(D)), Some(&8));
    assert_eq!(by_peer.get(&Some(F)), Some(&8));
    let s = summarize(&e);
    assert_eq!(s.finished_by_role.get("E"), Some(&6));
    assert_eq!(s.value_finished, 22);
}

#[test]
fn sweep_of_e_service_time_matches_the_calculator() {
    for s in (60..=150).step_by(5) {
        let local = 600 / s;
        let want = [local, 16 + local.min(8), (local + 18).min(24)];
        for (p, w) in POLICIES.iter().zip(want) {
            let e = run(&split24_with(30, s, 600), p);
            assert_eq!(summarize(&e).split_delivered as i64, w, "{p} s={s}");
        }
    }
}

#[test]
fn uncut_control_and_closed_window() {
    for w in [0i64, 7, 30] {
        for (p, want) in POLICIES.iter().zip([6, 22, 24]) {
            let e = run(&split24_with(w, 95, 0), p);
            assert_eq!(summarize(&e).on_time_cohort, want, "uncut {p} W={w}");
        }
    }
    for p in POLICIES {
        let s = summarize(&run(&split24_with(0, 95, 600), p));
        assert_eq!(
            (s.on_time_cohort, s.split_delivered, s.split_share),
            (0, 0, 0.0),
            "{p} W=0"
        );
        assert!(!s.invalid);
    }
}
