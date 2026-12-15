//! The lean arm ledger keeps every record kind the scorers read.
//!
//! `oal_eval::mission::SCORED_KINDS` is the retention of an Experiment E arm
//! (`ArmLedger::Lean`). A kind a scorer reads but the list leaves out is dropped silently: the
//! digest and the record count stay the same, and only the scored numbers move. Two kinds were
//! once missing (`ResultRetransmitted` and `ResultReceived`, which `summarize` takes as
//! evidence that a result was staged under amendment 5 of docs/amendments.md). The lean
//! ledger is performance work, held to exact equivalence by deviation entry 2.
//!
//! This file runs a set of fixtures that together produce every kind in the list, each under
//! the full and the lean ledger, and requires `summarize`, `frozen_split` and `diagnose` to
//! agree. A fixture set that stopped producing a kind would make the comparison vacuous for it,
//! so that is checked too. The unit test `every_kind_a_scorer_names_is_kept_by_the_lean_ledger`
//! in `oal-eval` checks the other direction: every kind named in the scorers' source is listed.

mod power_common;

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Policy, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Engine, Injection, InjectionEffect, JobId, MsgIdent, RecordKind, Retention, Scenario,
    Scoring,
};
use oal_eval::mission::{frozen_split, SCORED_KINDS};
use std::collections::BTreeSet;

const G: u32 = 0xF000_0000;
const P: u32 = 10;
const Q: u32 = 20;
const Z: u32 = 30;
const W: u32 = 40;

fn run_local() -> Box<dyn Policy> {
    Box::new(FnPolicy(|r: &LocalRecord| {
        r.candidates
            .iter()
            .find(|c| c.action == Action::RunLocal)
            .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer))
            .map(|c| Choice::pick(c.id))
            .unwrap_or_else(Choice::abstain)
    }))
}

fn offer_first() -> Box<dyn Policy> {
    Box::new(FnPolicy(|r: &LocalRecord| {
        r.candidates
            .iter()
            .find(|c| matches!(c.action, Action::Offer { .. }))
            .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer))
            .map(|c| Choice::pick(c.id))
            .unwrap_or_else(Choice::abstain)
    }))
}

type Factory = fn() -> Box<dyn Policy>;

fn named(rule: &'static str) -> Factory {
    match rule {
        "greedy_pull" => || oal_policy::by_name("greedy_pull").unwrap(),
        "local_only" => || oal_policy::by_name("local_only").unwrap(),
        "query_deadline" => || oal_policy::by_name("query_deadline").unwrap(),
        "retry_immediately" => || oal_policy::by_name("retry_immediately").unwrap(),
        _ => panic!("no factory for {rule}"),
    }
}

/// The island case: P finishes its result and forwards it to Q, a non-egress island node; the
/// route via Z appears, Q sends the result back, and P later retransmits it to Z, which stages
/// it. Q's receipt to P is delayed 100 s. Scoring island {P, Q, Z, W}, cut 0 to 80 s. The full
/// ledger shows the result staged (ResultRetransmitted to an egress node) at 70 s, inside the
/// cut; a ledger without ResultRetransmitted sees it staged only at 100 s.
fn island_bounce() -> Scenario {
    let h = Time::secs(1000);
    let mut b = Builder::new("island-bounce", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 10, 1, 4)
        .compute(Z, "Z", 10, 1, 4)
        .compute(W, "W", 10, 1, 4)
        .ground(G, "G", 4);
    b.link(P, Q, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(P, Z, 1_000_000, Dur::ZERO, &[(Time::secs(20), h)]);
    b.link(Q, W, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(W, G, 1_000_000, Dur::ZERO, &[(Time::secs(100), h)]);
    b.link(Z, G, 1_000_000, Dur::ZERO, &[(Time::secs(50), h)]);
    b.forecast(W, G, Time::secs(100), h, 1_000_000)
        .forecast(Z, G, Time::secs(50), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 30_000_000);
    let mut sc = b.build();
    sc.private.injections.push(Injection {
        sender: AssetId(Q),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(P),
            job: Some(JobId(1)),
            attempt: Some((AssetId(P), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Delay(Dur::secs(100)),
        probability_ppm: 1_000_000,
    });
    sc.scoring = Scoring {
        cut_start: Time::ZERO,
        cut_end: Time::secs(80),
        island: vec![AssetId(P), AssetId(Q), AssetId(Z), AssetId(W)],
    };
    sc
}

/// A result message from D to E is lost, D retransmits it when the receipt is overdue, and E
/// stages it (MsgLost, ResultRetransmitted, ResultReceived).
fn lost_result() -> Scenario {
    let (e_id, d_id) = (42u32, 999u32);
    let h = Time::secs(1000);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("lost-result", h);
    b.compute(e_id, "E", 1000, 1, 4)
        .compute(d_id, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(e_id, d_id, 1_000_000, Dur::ZERO, &all);
    b.link(e_id, G, 1_000_000, Dur::ZERO, &[(Time::secs(300), h)]);
    b.forecast(e_id, G, Time::secs(300), h, 1_000_000);
    b.job(1, e_id, Time::ZERO, Time::secs(900), 5_000_000, 1_000_000);
    let mut sc = b.build();
    sc.private.injections.push(Injection {
        sender: AssetId(d_id),
        ident: MsgIdent {
            kind: MsgKind::Result,
            to: AssetId(e_id),
            job: Some(JobId(1)),
            attempt: Some((AssetId(e_id), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    });
    sc.scoring = Scoring {
        cut_start: Time::ZERO,
        cut_end: Time::secs(400),
        island: vec![AssetId(e_id), AssetId(d_id)],
    };
    sc
}

/// A partly sent result moves to a different next hop (TxInterrupted, MsgWithdrawn,
/// ResultDiscarded).
fn withdrawn_partial() -> Scenario {
    let h = Time::secs(1000);
    let mut b = Builder::new("withdrawn-partial", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 10, 1, 4)
        .compute(Z, "Z", 10, 1, 4)
        .ground(G, "G", 4);
    b.link(
        P,
        Q,
        1_000_000,
        Dur::ZERO,
        &[(Time::ZERO, Time::secs(16)), (Time::secs(300), h)],
    );
    b.link(P, Z, 1_000_000, Dur::ZERO, &[(Time::secs(20), h)]);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::secs(100), h)]);
    b.link(Z, G, 1_000_000, Dur::ZERO, &[(Time::secs(50), h)]);
    b.forecast(Q, G, Time::secs(100), h, 1_000_000)
        .forecast(Z, G, Time::secs(50), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 10_000_000);
    let mut sc = b.build();
    sc.scoring = Scoring {
        cut_start: Time::ZERO,
        cut_end: Time::secs(60),
        island: vec![AssetId(P), AssetId(Q), AssetId(Z)],
    };
    sc
}

/// Two jobs released at a node whose storage holds only one input (StorageOverflow).
fn storage_overflow() -> Scenario {
    let h = Time::secs(1000);
    let mut b = Builder::new("storage-overflow", h);
    b.compute(P, "P", 10, 1, 4).ground(G, "G", 4);
    b.link(P, G, 1_000_000, Dur::ZERO, &[(Time::secs(30), h)]);
    b.forecast(P, G, Time::secs(30), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 1_000_000);
    b.job(2, P, Time::secs(5), Time::secs(900), 1_000_000, 1_000_000);
    let mut sc = b.build();
    sc.nodes
        .iter_mut()
        .find(|n| n.asset == AssetId(P))
        .unwrap()
        .storage_bytes = 1_500_000;
    sc.scoring = Scoring {
        cut_start: Time::ZERO,
        cut_end: Time::secs(60),
        island: vec![AssetId(P)],
    };
    sc
}

/// Kinds no public run can produce, so no fixture can: `ThermalTripCleared` is written only by
/// the crate-private procedure hook `thermal_trip_reset`, which nothing outside oal-core's own
/// tests calls. `no_engine_path_clears_a_thermal_trip` fails the day something does, so a
/// fixture must then be added here.
const UNREACHABLE: [RecordKind; 1] = [RecordKind::ThermalTripCleared];

/// A manifest from `scenarios/` with overrides.
fn manifest(name: &str, sets: &[&str]) -> Scenario {
    let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
    power_common::manifest(name, &sets)
}

/// A random energy case scored over its compute nodes and the first half of its horizon.
fn energy(seed: u64) -> Scenario {
    let (mut sc, assets) = power_common::random_scenario(seed, true);
    sc.scoring = Scoring {
        cut_start: Time::ZERO,
        cut_end: Time(sc.horizon.0 / 2),
        island: assets,
    };
    sc
}

/// Every fixture with the policy it runs under.
fn fixtures() -> Vec<(String, Scenario, Factory)> {
    let mut v: Vec<(String, Scenario, Factory)> = vec![
        ("island-bounce".into(), island_bounce(), run_local),
        ("lost-result".into(), lost_result(), offer_first),
        ("withdrawn-partial".into(), withdrawn_partial(), run_local),
        ("storage-overflow".into(), storage_overflow(), run_local),
    ];
    for hidden in ["receipt", "lost", "late"] {
        for rule in ["query_deadline", "retry_immediately"] {
            v.push((
                format!("job42 hidden={hidden} {rule}"),
                manifest("job42.toml", &[&format!("hidden={hidden}")]),
                named(rule),
            ));
        }
    }
    for file in [
        "eclipse-orbit.toml",
        "eclipse-reserve.toml",
        "eclipse-thermal.toml",
    ] {
        v.push((file.into(), manifest(file, &[]), named("greedy_pull")));
    }
    v.push((
        "eclipse-thermal cooling 0.85".into(),
        manifest(
            "eclipse-thermal.toml",
            &["scenario.energy.cooling_factor=0.85"],
        ),
        named("greedy_pull"),
    ));
    v.push((
        "split24".into(),
        manifest("split24.toml", &[]),
        named("greedy_pull"),
    ));
    for seed in 0..40 {
        v.push((format!("energy {seed}"), energy(seed), named("greedy_pull")));
        v.push((
            format!("energy {seed} local"),
            energy(seed),
            named("local_only"),
        ));
    }
    v
}

fn run(sc: &Scenario, lean: bool, mk: Factory) -> (Engine, oal_eval::Observed) {
    let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
    if lean {
        e.set_retention(Retention::Kinds(SCORED_KINDS.into()));
    }
    let obs = oal_eval::run_observed(&mut e, |_| mk()).unwrap();
    (e, obs)
}

/// What every scorer of an arm reads from the ledger, as one comparable string.
fn scored(e: &Engine, obs: &oal_eval::Observed) -> String {
    let s = oal_eval::summarize(e);
    let split = frozen_split(e, &oal_eval::frozen_cohort(e));
    let d = oal_eval::diagnose(e, obs);
    serde_json::to_string(&(s, split, d)).unwrap()
}

/// Every fixture scores identically under the lean and the full ledger, and together they
/// produce every kind the lean ledger keeps for the scorers.
#[test]
fn every_scored_kind_is_read_the_same_from_a_lean_ledger() {
    let mut produced: BTreeSet<RecordKind> = BTreeSet::new();
    for (what, sc, mk) in fixtures() {
        let (full, fo) = run(&sc, false, mk);
        let (lean, lo) = run(&sc, true, mk);
        assert_eq!(full.digest(), lean.digest(), "{what}");
        assert_eq!(scored(&full, &fo), scored(&lean, &lo), "{what}");
        produced.extend(full.ledger().records().iter().map(|r| r.kind));
    }
    let missing: Vec<RecordKind> = SCORED_KINDS
        .into_iter()
        .filter(|k| !produced.contains(k) && !UNREACHABLE.contains(k))
        .collect();
    assert!(
        missing.is_empty(),
        "no fixture produces {missing:?}, so the comparison says nothing about them"
    );
}

/// The case that the two missing kinds broke, pinned: the full ledger stages the result by
/// retransmission to Z at 70 s, inside the cut, and the lean ledger must agree.
#[test]
fn a_result_retransmitted_to_an_egress_node_is_staged_when_it_is_sent() {
    let sc = island_bounce();
    let (full, _) = run(&sc, false, run_local);
    let resent: Vec<_> = full
        .ledger()
        .of_kind(RecordKind::ResultRetransmitted)
        .map(|r| (r.time, r.actor, r.peer))
        .collect();
    assert_eq!(
        resent,
        vec![(Time::secs(70), Some(AssetId(P)), Some(AssetId(Z)))]
    );
    let (lean, _) = run(&sc, true, run_local);
    for e in [&full, &lean] {
        let s = oal_eval::summarize(e);
        assert_eq!(s.value_staged, 1);
        assert_eq!(s.value_staged_by_deadline, 1);
        assert_eq!(s.value_accepted_staged_after_cut, 0);
    }
}

/// The one listed kind the fixtures cannot produce stays unreachable: no code in oal-core,
/// outside its tests, calls the hook that writes it.
#[test]
fn no_engine_path_clears_a_thermal_trip() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../oal-core/src");
    let mut calls = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                let code = text.split("#[cfg(test)]").next().unwrap();
                let n = code.matches("thermal_trip_reset(").count()
                    - code.matches("fn thermal_trip_reset(").count();
                if n > 0 {
                    calls.push(p.display().to_string());
                }
            }
        }
    }
    assert!(
        calls.is_empty(),
        "ThermalTripCleared is now reachable from {calls:?}: add a fixture that produces it \
         to every_scored_kind_is_read_the_same_from_a_lean_ledger and drop it from UNREACHABLE"
    );
    assert!(UNREACHABLE.iter().all(|k| SCORED_KINDS.contains(k)));
}
