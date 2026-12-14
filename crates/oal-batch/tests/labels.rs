//! The per-decision labels agree with the episode score they are derived beside.

use oal_batch::{load_manifest, BatchEnv, Controlled, EpisodeOutcome};
use oal_conformance::{run, split24_path, split24_with, FnPolicy};
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::{Capture, Engine, JobId, RecordKind};
use oal_eval::labels::{decision_labels, qualifying_jobs, reserve_crossed};
use oal_eval::summarize;
use std::collections::BTreeSet;

#[test]
fn qualifying_jobs_match_the_split_score() {
    for w in [0i64, 5, 12, 22, 30] {
        for p in ["local_only", "static_split", "greedy_pull"] {
            for open in [600, 0] {
                let e = run(&split24_with(w, 95, open), p);
                let s = summarize(&e);
                assert_eq!(
                    qualifying_jobs(&e, &s.cohort).len(),
                    s.split_delivered,
                    "{p} W={w} open={open}"
                );
            }
        }
    }
}

#[test]
fn every_decision_is_labelled_once() {
    let e = run(&split24_with(30, 95, 600), "static_split");
    let labels = decision_labels(&e, &summarize(&e).cohort);
    assert_eq!(labels.len() as u64, e.stats().decisions);
    let keys: BTreeSet<_> = labels.iter().map(|d| (d.node, d.seq)).collect();
    assert_eq!(keys.len(), labels.len());
    assert!(
        reserve_crossed(&e).is_empty(),
        "power is unconstrained in split24"
    );
}

/// A, off the island, holds jobs 1 and 2 and offers both to D before the cut at 100 s. D
/// commits both inputs, so both are in the frozen cohort although their manifest holder is not
/// on the island. Job 2 starts inside the cut and is returned on time; job 1 started before it.
/// (The fixture of `split24.rs::inputs_staged_onto_the_island_before_the_cut_join_the_cohort`.)
#[test]
fn labels_use_the_frozen_cohort_not_the_manifest_holder() {
    let (a, d, g) = (7u32, 999u32, 0xF000_0000u32);
    let h = Time::secs(700);
    let mut b = Builder::new("staged", h);
    b.compute(a, "A", 1000, 1, 4)
        .compute(d, "D", 120, 1, 4)
        .ground(g, "G", 4);
    b.link(a, d, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(50))]);
    b.link(
        d,
        g,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(500), Time::secs(600))],
    );
    b.forecast(d, g, Time::secs(500), Time::secs(600), 1_000_000);
    b.job(1, a, Time::ZERO, Time::secs(600), 1_000_000, 1_000_000);
    b.job(2, a, Time::ZERO, Time::secs(600), 1_000_000, 1_000_000);
    let mut sc = b.build();
    sc.scoring = oal_core::Scoring {
        cut_start: Time::secs(100),
        cut_end: Time::secs(600),
        island: vec![AssetId(d)],
    };
    let mut e = Engine::new(&sc, 7, Capture::Off).unwrap();
    e.run(|_| {
        Box::new(FnPolicy(|r: &LocalRecord| {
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
            pick(&|a| *a == Action::Defer).unwrap_or_else(Choice::abstain)
        }))
    })
    .unwrap();
    let s = summarize(&e);
    assert_eq!(s.cohort, vec![JobId(1), JobId(2)]);
    assert_eq!(s.split_delivered, 1);
    let q = qualifying_jobs(&e, &s.cohort);
    assert_eq!(q, BTreeSet::from([JobId(2)]));
    let labels = decision_labels(&e, &s.cohort);
    assert!(labels.iter().any(|l| l.job == JobId(2)));
    for l in &labels {
        assert_eq!(l.qualifying, l.job == JobId(2), "{l:?}");
    }
    // The batch outcome carries the same labels.
    let o = EpisodeOutcome::of(0, &e);
    assert_eq!(o.decision_outcomes, labels);
}

/// Under modelled power a node crosses its reserve exactly when the ledger shows a reserve latch
/// engaging; the batch outcome labels decisions executed there.
#[test]
fn reserve_crossings_are_the_reserve_latch_records() {
    let path = split24_path()
        .parent()
        .unwrap()
        .join("eclipse-reserve.toml");
    let loaded = load_manifest(path.to_str().unwrap(), &[] as &[String]).unwrap();
    let mut env = BatchEnv::new(loaded, 1, Controlled::Roles(BTreeSet::new()), 1).unwrap();
    env.reset(&[7]).unwrap();
    let o = env.outcomes().remove(0);
    let e = env.engine(0).unwrap();
    let latched: BTreeSet<AssetId> = e
        .ledger()
        .records()
        .iter()
        .filter(|r| matches!(r.kind, RecordKind::PayloadShed | RecordKind::BusSafeEntered))
        .filter_map(|r| r.actor)
        .collect();
    assert!(!latched.is_empty(), "the eclipse sheds the payload");
    assert_eq!(reserve_crossed(e), latched);
    for d in &o.decision_outcomes {
        assert_eq!(
            d.executor_crossed_reserve,
            latched.contains(&d.executor),
            "{d:?}"
        );
    }
}
