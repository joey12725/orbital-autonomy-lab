//! `oal sweep` keeps only `oal_eval::diagnostics::DIAGNOSTIC_KINDS` (plus the kernel's kinds).
//! Its rows come from `diagnose`, which reads `summarize` (the frozen cohort, the work table
//! and the funnel), the waste, loss, throttle, overflow and derating tables, the invariant
//! checks and the ledger check. These tests compare the lean and the full ledger on fixtures
//! where the kinds those readers use actually occur, so the comparison is not vacuous: a
//! digest that matches says nothing about what a scorer reads back.

mod power_common;

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Policy, Time};
use oal_core::fixture::Builder;
use oal_core::ledger::RecordKind;
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Constraint, Engine, Injection, InjectionEffect, JobId, MsgIdent, NodeEnergy,
    PowerParams, Retention, Scenario, Scoring, ScriptedEclipses, ThermalParams, Treatments,
};
use oal_eval::diagnostics::{diagnostic_retention, DIAGNOSTIC_KINDS};
use oal_eval::{diagnose, run_observed, summarize, Diagnostics};
use oal_policy::Spec;
use oal_scenario::families::{families_dir, seeds, Family, Split};
use std::collections::{BTreeMap, BTreeSet};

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

/// P finishes job 1 and forwards the result to Q, a non-egress island node (Q reaches ground
/// only through W). Q's receipt is delayed past P's custody timer and a route through Z, an
/// egress node, opens, so P retransmits the result to Z: the retransmission is the first
/// evidence that the result was staged for return, and W's `ResultReceived` is evidence too.
fn retransmitted_to_egress() -> Scenario {
    let h = Time::secs(1000);
    let mut b = Builder::new("retransmitted-to-egress", h);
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

/// One node, E, on the island for the whole run: a 100 Wh store, 136 kW payload, 10 kW bus,
/// 200 kW of sun, as in `power_labels.rs`.
fn one_node() -> Scenario {
    let h = Time::secs(400);
    let mut b = Builder::new("latches", h);
    b.compute(1, "E", 60, 1, 4);
    b.job(1, 1, Time::ZERO, h, 1_000_000, 1_000_000);
    let mut sc = b.build();
    let hw = &mut sc.nodes[0].hardware;
    hw.bus_mw = 10_000_000;
    hw.payload_mw = 136_000_000;
    hw.cooling_mw = 80_000_000;
    hw.hot_limit_mk = 330_000;
    hw.solar_mw = 200_000_000;
    hw.battery_uj = 360_000_000_000;
    hw.reserve_ppm = 200_000;
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    sc.scoring = Scoring {
        cut_start: Time::ZERO,
        cut_end: h,
        island: vec![AssetId(1)],
    };
    sc
}

/// Fixtures for the latch and storage records no family episode raises: a thermal trip, a
/// discharge cap, bus safe from the start, and a holder whose input overflows its storage.
fn latch_fixtures() -> Vec<(&'static str, Scenario)> {
    let mut trip = one_node();
    trip.treatments.thermal = Constraint::Modelled;
    trip.energy.nodes.push(NodeEnergy {
        asset: AssetId(1),
        power: None,
        thermal: Some(ThermalParams {
            heat_capacity_j_per_k: 100_000,
            sink_mk: 250_000,
            hot_mk: 330_000,
            recover_mk: 320_000,
            crit_mk: 345_000,
            initial_mk: 325_000,
            external_mw: 0,
            throttle_ppm: 900_000,
        }),
    });
    let mut capped = one_node();
    let mut p = PowerParams::from_hardware(&capped.nodes[0].hardware);
    p.discharge_cap_mw = 50_000_000;
    capped.energy.nodes.push(NodeEnergy {
        asset: AssetId(1),
        power: Some(p),
        thermal: None,
    });
    let mut ecl = ScriptedEclipses::default();
    ecl.add(&[AssetId(1)], Time::ZERO, Time::secs(20));
    capped.energy.illumination = oal_core::energy::schedule(&ecl, &[AssetId(1)], capped.horizon);
    let mut safe = one_node();
    safe.nodes[0].hardware.solar_mw = 400_000_000;
    let mut p = PowerParams::from_hardware(&safe.nodes[0].hardware);
    p.initial_uj = 18_000_000_000;
    p.bus_reserve_ppm = 100_000;
    p.bus_margin_ppm = 50_000;
    p.payload_margin_ppm = 10_000;
    p.dwell = Dur::secs(2);
    safe.energy.nodes.push(NodeEnergy {
        asset: AssetId(1),
        power: Some(p),
        thermal: None,
    });
    let mut full = one_node();
    full.nodes[0].storage_bytes = 1_000;
    vec![
        ("thermal trip", trip),
        ("discharge cap", capped),
        ("bus safe", safe),
        ("storage overflow", full),
    ]
}

/// One run as `oal sweep` makes it, under `retention` (`None`: the full ledger), with its
/// diagnostics, digest, chained-record count and the kinds that occurred.
fn run<F>(
    sc: &Scenario,
    seed: u64,
    retention: Option<Retention>,
    factory: F,
) -> (Diagnostics, Engine)
where
    F: FnMut(&oal_core::NodeInfo) -> Box<dyn Policy>,
{
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    if let Some(r) = retention {
        e.set_retention(r);
    }
    let obs = run_observed(&mut e, factory).expect("episode runs");
    (diagnose(&e, &obs), e)
}

fn compare<F>(at: &str, sc: &Scenario, seed: u64, factory: F, seen: &mut BTreeMap<RecordKind, u64>)
where
    F: Fn() -> Box<dyn Policy>,
{
    let (full, ef) = run(sc, seed, None, |_| factory());
    let (lean, el) = run(sc, seed, Some(diagnostic_retention()), |_| factory());
    assert_eq!(ef.digest(), el.digest(), "{at}");
    assert_eq!(ef.ledger().appended(), el.ledger().appended(), "{at}");
    assert_eq!(
        serde_json::to_string(&full).unwrap(),
        serde_json::to_string(&lean).unwrap(),
        "{at}: diagnostics differ"
    );
    assert_eq!(
        serde_json::to_string(&summarize(&ef)).unwrap(),
        serde_json::to_string(&summarize(&el)).unwrap(),
        "{at}: summary differs"
    );
    // The lean ledger holds exactly the full ledger's records of the retained kinds.
    let keep: BTreeSet<RecordKind> = DIAGNOSTIC_KINDS
        .iter()
        .chain(oal_core::KERNEL_KINDS.iter())
        .copied()
        .collect();
    let kept: Vec<_> = ef
        .ledger()
        .records()
        .iter()
        .filter(|r| keep.contains(&r.kind))
        .cloned()
        .collect();
    assert_eq!(el.ledger().records(), kept, "{at}");
    for r in ef.ledger().records().iter() {
        *seen.entry(r.kind).or_default() += 1;
    }
}

/// The retransmission fixture: lean and full agree, and the comparison is not vacuous, since a
/// ledger without `ResultRetransmitted` stages the result later.
#[test]
fn diagnostic_retention_scores_a_retransmitted_result_as_the_full_ledger_does() {
    let sc = retransmitted_to_egress();
    let (full, ef) = run(&sc, 7, None, |_| run_local());
    let (lean, el) = run(&sc, 7, Some(diagnostic_retention()), |_| run_local());
    assert_eq!(ef.digest(), el.digest());
    assert!(ef.ledger().of_kind(RecordKind::ResultRetransmitted).count() > 0);
    assert_eq!(
        serde_json::to_string(&full).unwrap(),
        serde_json::to_string(&lean).unwrap()
    );
    assert!(full.value_staged > 0, "{full:?}");
    for dropped in [RecordKind::ResultRetransmitted] {
        let kinds: BTreeSet<RecordKind> = DIAGNOSTIC_KINDS
            .iter()
            .copied()
            .filter(|k| *k != dropped)
            .collect();
        let (short, _) = run(&sc, 7, Some(Retention::Kinds(kinds)), |_| run_local());
        assert_ne!(
            serde_json::to_string(&full).unwrap(),
            serde_json::to_string(&short).unwrap(),
            "without {dropped:?} the fixture would not show the kind is read"
        );
    }
}

/// Every split family and regime, under every rule, on development parents, plus the
/// scenarios whose runs raise power, thermal and storage records: lean and full diagnostics,
/// summaries, digests and record counts agree, and every kind the sweep keeps for its readers
/// occurred in at least one compared run.
#[test]
fn diagnostic_retention_matches_the_full_ledger_where_every_read_kind_occurs() {
    let dir = families_dir();
    let mut fams = Family::load_dir(&dir).expect("families load");
    for sub in ["prereg-a", "explore-forecast", "prereg-f"] {
        fams.extend(Family::load_dir(&dir.join(sub)).expect("families load"));
    }
    let rules = [
        "local_only",
        "static_split",
        "greedy_pull",
        "edf_pull",
        "earliest_delivery",
        "resource_aware[soc_guard=0.1,soc_pen=60,temp_guard=5000,temp_pen=60]",
    ];
    let dev = seeds(Split::Dev, 3);
    let mut seen: BTreeMap<RecordKind, u64> = BTreeMap::new();
    let mut runs = 0;
    for (i, f) in fams.iter().enumerate() {
        for (j, r) in f.regimes.iter().enumerate() {
            for (k, &seed) in dev.iter().enumerate() {
                let Ok(ep) = f.episode(&r.label, seed) else {
                    continue;
                };
                let rule = rules[(i + j + k) % rules.len()];
                let spec = Spec::parse(rule).unwrap();
                let at = format!("{}/{}/{seed} {rule}", f.name, r.label);
                compare(&at, &ep.loaded.scenario, seed, || spec.build(), &mut seen);
                runs += 1;
            }
        }
    }
    let base = oal_scenario::scenarios_dir();
    for name in [
        "eclipse-reserve",
        "eclipse-thermal",
        "eclipse-orbit",
        "job42",
        "split24",
        "geo-shell24-split",
    ] {
        let loaded = oal_scenario::load::<&str>(&base.join(format!("{name}.toml")), &[]).unwrap();
        for rule in [
            "greedy_pull",
            "resource_aware[soc_guard=0.1,soc_pen=60,temp_guard=5000,temp_pen=60]",
        ] {
            let spec = Spec::parse(rule).unwrap();
            compare(
                &format!("{name} {rule}"),
                &loaded.scenario,
                3,
                || spec.build(),
                &mut seen,
            );
            runs += 1;
        }
    }
    // Random modelled power and heat on every node of the island.
    for seed in 0..24 {
        let (mut sc, assets) = power_common::random_scenario(seed, seed % 2 == 0);
        sc.scoring = Scoring {
            cut_start: Time::ZERO,
            cut_end: sc.horizon,
            island: assets,
        };
        let rule = ["greedy_pull", "local_only", "edf_pull"][seed as usize % 3];
        let spec = Spec::parse(rule).unwrap();
        compare(
            &format!("random energy {seed}"),
            &sc,
            7,
            || spec.build(),
            &mut seen,
        );
        runs += 1;
    }
    for (name, sc) in latch_fixtures() {
        compare(name, &sc, 7, run_local, &mut seen);
        runs += 1;
    }
    compare(
        "retransmitted",
        &retransmitted_to_egress(),
        7,
        run_local,
        &mut seen,
    );
    // Only `Kernel::thermal_trip_reset`, a procedure hook no engine path calls yet, writes a
    // `ThermalTripCleared`; no run can raise one.
    let missing: Vec<_> = DIAGNOSTIC_KINDS
        .iter()
        .filter(|k| !seen.contains_key(k) && **k != RecordKind::ThermalTripCleared)
        .collect();
    assert!(runs > 100, "{runs}");
    assert!(
        missing.is_empty(),
        "never exercised: {missing:?}; seen {seen:?}"
    );
}
