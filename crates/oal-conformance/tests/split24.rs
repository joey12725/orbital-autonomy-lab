//! The 24-job network split, earned through real messages and real policy decisions, and each
//! scoring rule of docs/network-split.md checked on a fixture where only that rule decides.

use oal_conformance::{run, split24_with, FnPolicy};
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Engine, Injection, InjectionEffect, JobId, MsgIdent, RecordKind, Scenario, Subject,
};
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

// ----- Each scoring rule of docs/network-split.md, checked on its own ---------------------------

/// On-time credit times of the cohort, in seconds as `(job, at_us)`.
fn credits(e: &oal_core::Engine) -> Vec<(u64, i64)> {
    let mut v: Vec<(u64, i64)> = e.credits().map(|c| (c.job.0, c.at.0)).collect();
    v.sort_by_key(|(_, t)| *t);
    v
}

#[test]
fn the_deadline_is_inclusive_to_the_microsecond() {
    // LocalOnly returns E's six results at 601..=606 s. A deadline on the sixth result's arrival
    // credits it; a deadline one microsecond earlier makes it late.
    let base = split24_with(30, 95, 600);
    let landed = credits(&run(&base, "local_only"));
    let island: Vec<&(u64, i64)> = landed.iter().filter(|(j, _)| *j <= 24).collect();
    assert_eq!(island.len(), 6);
    let last = island[5].1;
    assert_eq!(last, Time::secs(606).0);
    for (deadline, want) in [(last, 6), (last - 1, 5)] {
        let mut sc = base.clone();
        for j in sc.jobs.iter_mut().filter(|j| j.id.0 <= 24) {
            j.deadline = Time(deadline);
        }
        let e = run(&sc, "local_only");
        let s = summarize(&e);
        assert_eq!(s.on_time_cohort, want, "deadline {deadline} us");
        assert_eq!(s.split_delivered, want, "deadline {deadline} us");
        assert_eq!(s.late_all, 6 - want, "deadline {deadline} us");
    }
}

#[test]
fn an_attempt_started_before_the_cut_does_not_qualify() {
    // The cut starts at 50 s: E's first job, started at 0 s and finished at 95 s inside the cut,
    // is in J and on time, but its attempt began before the cut.
    let mut sc = split24_with(30, 95, 600);
    sc.scoring.cut_start = Time::secs(50);
    let s = summarize(&run(&sc, "local_only"));
    assert_eq!(s.cohort_jobs, 24);
    assert_eq!(s.on_time_cohort, 6);
    assert_eq!(s.split_delivered, 5);
}

#[test]
fn an_attempt_completed_after_the_cut_does_not_qualify() {
    // The cut ends at 560 s: E's sixth job finishes at 570 s, after it, and is credited on time.
    let mut sc = split24_with(30, 95, 600);
    sc.scoring.cut_end = Time::secs(560);
    let s = summarize(&run(&sc, "local_only"));
    assert_eq!(s.cohort_jobs, 24);
    assert_eq!(s.on_time_cohort, 6);
    assert_eq!(s.split_delivered, 5);
    assert_eq!(s.value_finished, 5);
}

const A: u32 = 7;
const D1: u32 = 999;
const G: u32 = 0xF000_0000;

/// Offer while a job has no attempt and an offer is on the menu; otherwise run locally on
/// `run_local` nodes and defer elsewhere.
fn offer_first(run_local: bool) -> Box<dyn oal_contract::Policy> {
    Box::new(FnPolicy(move |r: &LocalRecord| {
        let pick = |f: &dyn Fn(&Action) -> bool| {
            r.candidates
                .iter()
                .find(|c| f(&c.action))
                .map(|c| Choice::pick(c.id))
        };
        if r.attempts.is_empty() {
            if let Some(c) = pick(&|a| matches!(a, Action::Offer { .. })) {
                return c;
            }
        }
        if run_local {
            if let Some(c) = pick(&|a| *a == Action::RunLocal) {
                return c;
            }
        }
        pick(&|a| *a == Action::Defer).unwrap_or_else(Choice::abstain)
    }))
}

fn run_with(sc: &Scenario, local: &[u32]) -> oal_core::Engine {
    let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
    e.run(|info| {
        if local.contains(&info.asset.0) {
            Box::new(FnPolicy(|r: &LocalRecord| {
                r.candidates
                    .iter()
                    .find(|c| c.action == Action::RunLocal)
                    .map_or_else(Choice::abstain, |c| Choice::pick(c.id))
            }))
        } else {
            offer_first(false)
        }
    })
    .unwrap();
    e.check_invariants().unwrap();
    e
}

/// Island job 1 at D; A is off the island and busy with its own job 9 until 60 s. D offers job
/// 1 to A over a link that closes at 40 s, before the cut starts at 50 s; A runs it from 60 s
/// and returns it through its own ground contact.
fn executed_off_island(receipt_lost: bool) -> Scenario {
    let h = Time::secs(700);
    let mut b = Builder::new("off-island", h);
    b.compute(A, "A", 60, 4, 4)
        .compute(D1, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(D1, A, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(40))]);
    b.link(A, G, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.forecast(A, G, Time::ZERO, h, 1_000_000);
    b.job(1, D1, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    b.job(9, A, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    let mut sc = b.build();
    sc.scoring = oal_core::Scoring {
        cut_start: Time::secs(50),
        cut_end: Time::secs(600),
        island: vec![AssetId(D1)],
    };
    if receipt_lost {
        sc.private.injections.push(Injection {
            sender: AssetId(A),
            ident: MsgIdent {
                kind: MsgKind::Receipt,
                to: AssetId(D1),
                job: Some(JobId(1)),
                attempt: Some((AssetId(D1), 1)),
                nth: 0,
                custody: None,
            },
            effect: InjectionEffect::Drop,
            probability_ppm: 1_000_000,
        });
    }
    sc
}

#[test]
fn work_done_off_the_island_does_not_qualify() {
    // The receipt is lost, so D keeps its recoverable copy across the cut start: job 1 is in J.
    // A's attempt starts and finishes inside the cut and is credited on time, but off the
    // island.
    let e = run_with(&executed_off_island(true), &[A]);
    let ran: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WorkStarted)
        .filter(|r| matches!(r.subject, Subject::Attempt(a) if a.job == JobId(1)))
        .map(|r| (r.actor, r.time))
        .collect();
    assert_eq!(ran, vec![(Some(AssetId(A)), Time::secs(60))]);
    let s = summarize(&e);
    assert_eq!(s.cohort, vec![JobId(1)]);
    assert_eq!(s.on_time_cohort, 1);
    assert_eq!(s.split_delivered, 0);
    assert_eq!(s.value_finished, 0);
}

#[test]
fn an_input_moved_off_the_island_before_the_cut_leaves_the_cohort() {
    // With the receipt delivered, D gives up its copy before the cut: no island node holds job
    // 1's input at the cut start, so J is empty and the trial is invalid.
    let e = run_with(&executed_off_island(false), &[A]);
    assert!(e
        .ledger()
        .of_kind(RecordKind::CustodyReleased)
        .any(|r| r.actor == Some(AssetId(D1)) && r.time < Time::secs(50)));
    let s = summarize(&e);
    assert!(s.cohort.is_empty());
    assert!(s.invalid);
}

#[test]
fn inputs_staged_onto_the_island_before_the_cut_join_the_cohort() {
    // A, off the island, holds jobs 1 and 2 and offers both to D before the cut at 100 s. D
    // commits both inputs; job 2 starts inside the cut and is returned on time.
    let (a, d) = (A, D1);
    let h = Time::secs(700);
    let mut b = Builder::new("staged", h);
    b.compute(a, "A", 1000, 1, 4)
        .compute(d, "D", 120, 1, 4)
        .ground(G, "G", 4);
    b.link(a, d, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(50))]);
    b.link(
        d,
        G,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(500), Time::secs(600))],
    );
    b.forecast(d, G, Time::secs(500), Time::secs(600), 1_000_000);
    b.job(1, a, Time::ZERO, Time::secs(600), 1_000_000, 1_000_000);
    b.job(2, a, Time::ZERO, Time::secs(600), 1_000_000, 1_000_000);
    let mut sc = b.build();
    sc.scoring = oal_core::Scoring {
        cut_start: Time::secs(100),
        cut_end: Time::secs(600),
        island: vec![AssetId(d)],
    };
    let e = run_with(&sc, &[]);
    let s = summarize(&e);
    assert_eq!(s.cohort, vec![JobId(1), JobId(2)]);
    assert_eq!(s.on_time_cohort, 2);
    // Job 1 started at D before the cut; job 2 inside it.
    assert_eq!(s.split_delivered, 1);
    assert_eq!(s.split_share, 0.5);
    assert!(!s.invalid);
}

#[test]
fn recovery_and_cost_count_only_on_time_cohort_credits() {
    // W = 0: no island result reaches ground. The far side's jobs, released late, are credited
    // after the cut end, late; they are not a recovery of J.
    let mut sc = split24_with(0, 95, 600);
    for j in sc.jobs.iter_mut().filter(|j| j.id.0 > 100) {
        j.release = Time::secs(590);
    }
    for p in POLICIES {
        let e = run(&sc, p);
        let s = summarize(&e);
        assert!(e.credits().any(|c| c.at >= Time::secs(600)), "{p}");
        assert_eq!(s.on_time_cohort, 0, "{p}");
        assert_eq!(s.time_to_first_receipt_s, None, "{p}");
        assert_eq!(s.cohort_receipts_after_cut, 0, "{p}");
        assert_eq!(s.control_bytes_per_useful_result, None, "{p}");
    }
    // W = 30: the first of J's results lands 1 s after the cut end; control bytes are divided
    // by J's on-time credits, not by the far side's.
    let e = run(&split24_with(30, 95, 600), "local_only");
    let s = summarize(&e);
    assert!(s.on_time_all > s.on_time_cohort);
    assert_eq!(s.time_to_first_receipt_s, Some(1.0));
    assert_eq!(s.cohort_receipts_after_cut, 6);
    assert_eq!(
        s.control_bytes_per_useful_result,
        Some(s.control_bytes as f64 / 6.0)
    );
}
