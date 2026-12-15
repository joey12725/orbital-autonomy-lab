//! Experiment E's mission world (protocol OAL-CPU-01, section 6): pairing, hardware identity,
//! energy closure, a hand-checked shed, the thermal family, the periodic detector, the phase
//! clock and determinism. Every world here is labelled "scripted periodic illumination"; the
//! numbers asserted are engine arithmetic on synthetic constants, not results.
//!
//! Fast tests use the two-plane hand-checkable parent of `scenarios/mission-small.toml` over the
//! constant fleet of `scenarios/mission-small-fleet.toml`. One smoke test builds and runs an E2
//! arm of the 96-node parent of `scenarios/mission-e.toml`.

use oal_contract::{AssetId, Time};
use oal_core::{Boundary, Capture, Credit, Engine, NodeKind, RecordKind, Scenario};
use oal_eval::mission::{assess, run_arm, ArmRun, BoundaryInput, Plan, Tolerances};
use oal_scenario::mission_gen::{
    arms, dev_seeds, frozen_rule, generate, Arm, Config, Cooling, MissionEpisode, Parent, Start,
    CLOCK, GATEWAY, RETURN_STATION,
};
use std::collections::{BTreeMap, BTreeSet};

fn small() -> Config {
    Config::from_path(&oal_scenario::scenarios_dir().join("mission-small.toml")).unwrap()
}

fn plan_of(ep: &MissionEpisode) -> Plan {
    serde_json::from_value(serde_json::to_value(&ep.layout).unwrap()).unwrap()
}

fn arm(label: &str) -> Arm {
    Arm::parse(label).unwrap()
}

fn run(ep: &MissionEpisode, rule: &str) -> ArmRun {
    run_arm(&ep.scenario, &plan_of(ep), ep.parent.seed, |_| {
        oal_policy::by_name(rule).unwrap()
    })
    .unwrap()
}

/// Drives a scenario to the end with one policy per node and returns the engine.
fn drive(sc: &Scenario, seed: u64, rule: &str) -> Engine {
    let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
    let mut pol: BTreeMap<AssetId, Box<dyn oal_contract::Policy>> = BTreeMap::new();
    loop {
        match e.advance().unwrap() {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                let out: Vec<_> = reqs
                    .iter()
                    .map(|r| {
                        let p = pol
                            .entry(r.key.node)
                            .or_insert_with(|| oal_policy::by_name(rule).unwrap());
                        (r.key, p.decide(&r.record))
                    })
                    .collect();
                e.submit(&out).unwrap();
            }
        }
    }
    e
}

/// The frozen strongest rule R* the experiment runs under.
fn rstar() -> String {
    frozen_rule(&oal_scenario::scenarios_dir().join("../experiments/program/frozen/rstar.json"))
        .unwrap()
        .spec
}

fn records_of(e: &Engine, kind: RecordKind) -> Vec<(Time, AssetId, u64)> {
    e.ledger()
        .of_kind(kind)
        .map(|r| (r.time, r.actor.unwrap(), r.bytes))
        .collect()
}

// ----- the 96-node parent ----------------------------------------------------------------

#[test]
fn the_parent_is_eight_planes_of_twelve_with_at_most_four_peers() {
    let cfg = Config::experiment_e().unwrap();
    let parent = Parent::resolve(&cfg, dev_seeds().start).unwrap();
    assert_eq!(parent.slots.len(), 96);
    let relays = parent
        .slots
        .iter()
        .filter(|s| s.kind == NodeKind::Relay)
        .count();
    assert_eq!(
        (96 - relays, relays),
        (67, 29),
        "the 7:3 mixture by slot rule"
    );
    let ids: BTreeSet<u32> = parent.slots.iter().map(|s| s.asset).collect();
    assert_eq!(ids.len(), 96, "stable, distinct asset IDs");
    // Same seed, same parent.
    assert_eq!(Parent::resolve(&cfg, dev_seeds().start).unwrap(), parent);
    let ep = generate(&cfg, &parent, arm("E2-nominal-1.00")).unwrap();
    let mut peers: BTreeMap<AssetId, usize> = BTreeMap::new();
    let sats: BTreeSet<AssetId> = ids.iter().map(|a| AssetId(*a)).collect();
    for l in &ep.scenario.links {
        if sats.contains(&l.a) && sats.contains(&l.b) {
            *peers.entry(l.a).or_default() += 1;
            *peers.entry(l.b).or_default() += 1;
        }
    }
    assert_eq!(peers.len(), 96);
    assert!(peers.values().all(|n| (3..=4).contains(n)), "{peers:?}");
    // Edge planes have three peers (no wrap), inner planes four.
    assert_eq!(peers.values().filter(|n| **n == 3).count(), 24);
    // The affected arc holds four consecutive slots, at least one relay and one compute node.
    let l = &ep.layout;
    assert_eq!(l.island.len(), 4);
    assert!(!l.island_compute.is_empty() && l.island.contains(&l.returner));
    assert_eq!(l.illumination, "scripted periodic illumination");
}

#[test]
fn every_arm_of_a_parent_sees_the_same_exogenous_inputs_and_hardware() {
    let cfg = Config::experiment_e().unwrap();
    let parent = Parent::resolve(&cfg, dev_seeds().start + 3).unwrap();
    let eps: Vec<MissionEpisode> = arms(&cfg.mission.battery_factors)
        .into_iter()
        .map(|a| generate(&cfg, &parent, a).unwrap())
        .collect();
    assert_eq!(eps.len(), 12);
    let by = |s: Start, c: Cooling| -> Vec<&MissionEpisode> {
        eps.iter()
            .filter(|e| e.arm.start == s && e.arm.cooling == c)
            .collect()
    };
    for (s, c) in [
        (Start::E1, Cooling::Nominal),
        (Start::E1, Cooling::Tight),
        (Start::E2, Cooling::Nominal),
        (Start::E3, Cooling::Nominal),
    ] {
        let g = by(s, c);
        assert_eq!(g.len(), 3);
        for e in &g[1..] {
            // Pairing: identical exogenous digests and illumination across battery factors.
            assert_eq!(e.exo, g[0].exo, "{} vs {}", e.arm.label(), g[0].arm.label());
            assert_eq!(e.illumination_digest, g[0].illumination_digest);
            assert_eq!(e.layout, g[0].layout);
            assert_eq!(e.scenario.nodes, g[0].scenario.nodes, "hardware identical");
            assert_eq!(e.scenario.links, g[0].scenario.links);
            assert_eq!(e.scenario.jobs, g[0].scenario.jobs);
            // Power parameters differ only in the scaled capacity and the initial charge.
            for (a, b) in e
                .scenario
                .energy
                .nodes
                .iter()
                .zip(&g[0].scenario.energy.nodes)
            {
                assert_eq!(a.asset, b.asset);
                assert_eq!(a.thermal, b.thermal);
                let (mut pa, mut pb) = (a.power.clone(), b.power.clone());
                if let (Some(x), Some(y)) = (pa.as_mut(), pb.as_mut()) {
                    let hw = &e.scenario.node(a.asset).unwrap().hardware;
                    let want = |f: f64| (hw.battery_uj as f64 * f).round() as u64;
                    assert!(x.capacity_uj.abs_diff(want(e.arm.factor)) <= 1);
                    assert!(y.capacity_uj.abs_diff(want(g[0].arm.factor)) <= 1);
                    (x.capacity_uj, x.initial_uj, y.capacity_uj, y.initial_uj) = (0, 0, 0, 0);
                }
                assert_eq!(pa, pb, "node {}", a.asset);
            }
        }
    }
    // Nominal and tight E1 differ only in compute cooling: schedule, arrivals and placement match.
    let (n, t) = (
        by(Start::E1, Cooling::Nominal)[1],
        by(Start::E1, Cooling::Tight)[1],
    );
    assert_eq!(n.exo.schedule, t.exo.schedule);
    assert_eq!(n.exo.arrivals, t.exo.arrivals);
    assert_eq!(n.exo.placement, t.exo.placement);
    assert_ne!(n.exo.capacity, t.exo.capacity);
    for (a, b) in n.scenario.nodes.iter().zip(&t.scenario.nodes) {
        let (ha, hb) = (&a.hardware, &b.hardware);
        match a.kind {
            NodeKind::Compute if ha.cooling_mw > 0 => {
                assert_eq!(ha.cooling_mw, 160_000_000);
                assert_eq!(
                    hb.cooling_mw, 110_000_000,
                    "tight compute cooling is 110 kW"
                );
            }
            _ => assert_eq!(ha.cooling_mw, hb.cooling_mw, "relay cooling unchanged"),
        }
        let (mut ha, mut hb) = (ha.clone(), hb.clone());
        (ha.cooling_mw, hb.cooling_mw) = (0, 0);
        assert_eq!(ha, hb);
    }
    // Deviation entry 49: the tight family's cooling factor is bound per kind, so every relay's
    // thermal and power parameters are identical across the two families.
    let relays: BTreeSet<AssetId> = n.layout.relays.iter().copied().collect();
    assert!(!relays.is_empty());
    for (a, b) in n.scenario.energy.nodes.iter().zip(&t.scenario.energy.nodes) {
        assert_eq!(a.asset, b.asset);
        if relays.contains(&a.asset) {
            assert!(a.thermal.is_some(), "relays are thermally modelled");
            assert_eq!(a, b, "relay {} unchanged by tight cooling", a.asset);
        }
    }
    // E2 and E3 share the incident cycle; E3 starts every node at the same absolute energy.
    let (e2, e3) = (
        by(Start::E2, Cooling::Nominal)[1],
        by(Start::E3, Cooling::Nominal)[1],
    );
    assert_eq!(e2.exo, e3.exo);
    for ne in &e3.scenario.energy.nodes {
        if let Some(p) = &ne.power {
            let hw = &e3.scenario.node(ne.asset).unwrap().hardware;
            let want = (hw.battery_uj as f64 * 0.675).round() as u64;
            assert!(p.initial_uj.abs_diff(want) <= 1, "node {}", ne.asset);
        }
    }
}

#[test]
fn an_e2_arm_of_the_full_parent_runs_and_closes_its_energy_accounts() {
    let cfg = Config::experiment_e().unwrap();
    let parent = Parent::resolve(&cfg, dev_seeds().start).unwrap();
    let ep = generate(&cfg, &parent, arm("E2-nominal-1.00")).unwrap();
    let r = run(&ep, "greedy_pull");
    assert_eq!(r.mission.energy_residual_max, 0);
    assert_eq!(r.score.cohort_jobs as usize, ep.layout.cohort.len());
    assert!((0.0..=1.0).contains(&r.score.split_share));
    assert_eq!(r.mission.thermal_trips, 0);
    // The study's frozen cohort (jobs released to the arc's compute nodes in [cut start, cut
    // end)) is the split scorer's `Summary.cohort`, frozen from the ledger at the cut start,
    // less two kinds of job: island work still pending at the cut start (released before it),
    // and jobs released exactly at the cut end, which `Summary.cohort` admits (its release
    // bound is inclusive) although no attempt on them can start and finish inside the cut.
    let ours: BTreeSet<_> = ep.layout.cohort.iter().copied().collect();
    let theirs: BTreeSet<_> = r.split_scorer.cohort.iter().copied().collect();
    assert!(ours.is_subset(&theirs), "{:?}", ours.difference(&theirs));
    let release: BTreeMap<_, _> = ep.scenario.jobs.iter().map(|j| (j.id, j.release)).collect();
    let (mut pending, mut at_end) = (0, 0);
    for j in theirs.difference(&ours) {
        if release[j] < ep.layout.cut_start {
            pending += 1;
        } else {
            assert_eq!(release[j], ep.layout.cut_end, "{j:?}");
            at_end += 1;
        }
    }
    assert!(pending > 0 && at_end > 0, "{pending} {at_end}");
    // Same qualification rule over a larger cohort: the scorer counts at least the study's
    // qualifying deliveries.
    assert!(r.split_scorer.split_delivered >= r.score.split_delivered);
}

// ----- the hand-checkable small parent ---------------------------------------------------

#[test]
fn the_small_parent_sheds_at_the_hand_computed_instant() {
    let cfg = small();
    let parent = Parent::resolve(&cfg, 7).unwrap();
    let plane0: BTreeSet<AssetId> = parent
        .slots
        .iter()
        .filter(|s| s.plane == 0 && s.kind == NodeKind::Compute)
        .map(|s| AssetId(s.asset))
        .collect();
    assert_eq!(plane0.len(), 2);
    // E1 starts at orbit time zero. Capacity f x 30 kWh; the store is full at plane 0's
    // eclipse entry (3600 s) and the payload sheds when 80% of it has gone at 130 kW (see the
    // hand check in mission-small.toml).
    for (factor, label) in [(0.75, "E1-nominal-0.75"), (1.0, "E1-nominal-1.00")] {
        let ep = generate(&cfg, &parent, arm(label)).unwrap();
        let e = drive(&ep.scenario, parent.seed, "local_only");
        let cap_j = factor * 30.0 * 3.6e6;
        let expect_s = 3600.0 + 0.8 * cap_j / 130_000.0;
        let sheds = records_of(&e, RecordKind::PayloadShed);
        let first = sheds.iter().map(|s| s.0).min().expect("a shed");
        let firsts: BTreeSet<AssetId> =
            sheds.iter().filter(|s| s.0 == first).map(|s| s.1).collect();
        assert_eq!(
            firsts, plane0,
            "{label}: both plane-0 compute nodes shed first"
        );
        let got_s = first.0 as f64 / 1e6;
        assert!(
            (got_s - expect_s).abs() <= 1e-3,
            "{label}: shed at {got_s} s, hand-computed {expect_s} s"
        );
    }
}

#[test]
fn a_cold_start_sheds_at_the_hand_computed_instant() {
    // E3 at factor 1.25: every store starts at 0.675 x 30 = 20.25 kWh of 37.5 kWh, at the
    // affected plane's burst start, 750 s before its eclipse entry. The first burst job holds
    // the payload on (net +60 kW in sunlight, -130 kW in eclipse) until it finishes; the second
    // starts a moment later. The store is not full at entry, so the job start and the gap between
    // the jobs are read from the ledger and the rest is arithmetic.
    let cfg = small();
    let parent = Parent::resolve(&cfg, 7).unwrap();
    let ep = generate(&cfg, &parent, arm("E3-nominal-1.25")).unwrap();
    assert_eq!(ep.layout.cut_start, Time::secs(750));
    let e = drive(&ep.scenario, parent.seed, "local_only");
    let node = ep.layout.island_compute[0];
    let times = |kind: RecordKind| -> Vec<f64> {
        e.ledger()
            .of_kind(kind)
            .filter(|r| r.actor == Some(node))
            .map(|r| r.time.0 as f64 / 1e6)
            .collect()
    };
    let (started, finished) = (
        times(RecordKind::WorkStarted),
        times(RecordKind::WorkFinished),
    );
    let (s1, f1, s2) = (started[0], finished[0], started[1]);
    let cap = 1.25 * 30.0 * 3.6e6;
    let floor = 0.2 * cap;
    // Joules at eclipse entry: idle (bus only) until the job starts, then 60 kW net.
    let at_entry = 0.675 * 30.0 * 3.6e6 + 180_000.0 * s1 + 60_000.0 * (750.0 - s1);
    assert!(at_entry < cap && f1 > 750.0 && s2 >= f1);
    let at_s2 = at_entry - 130_000.0 * (f1 - 750.0) - 10_000.0 * (s2 - f1);
    let expect_s = if at_s2 > floor {
        s2 + (at_s2 - floor) / 130_000.0
    } else {
        750.0 + (at_entry - floor) / 130_000.0
    };
    let first = records_of(&e, RecordKind::PayloadShed)
        .into_iter()
        .filter(|r| r.1 == node)
        .map(|r| r.0 .0 as f64 / 1e6)
        .next()
        .expect("a shed");
    assert!(
        (first - expect_s).abs() <= 1e-3,
        "shed at {first} s, hand-computed {expect_s} s"
    );
    // About 1449 s: 750 s + (20.25 + 12.5 - 7.5) kWh / 130 kW, give or take the job gap.
    assert!((expect_s - 1449.2).abs() < 1.0, "{expect_s}");
}

#[test]
fn tight_cooling_throttles_under_a_burst_and_recovers_once_it_ends() {
    // cooling_kw is rejection at the hot limit: G = cooling / (hot - sink), so a load equal to
    // the cooling holds the store exactly at the hot limit. Tight compute cooling is
    // 160 x 0.6875 = 110 kW: G = 1.375 kW/K and a 130 kW burst relaxes toward
    // 250 + 130 / 1.375 = 344.5 K, above the 330 K limit; nominal cooling relaxes toward 315 K.
    // A throttled node still draws 10 + 0.9 x 120 = 118 kW (T_inf 335.8 K, above the 320 K
    // recovery level), so it recovers only once the burst has finished.
    let mut cfg = small();
    let m = &mut cfg.mission;
    // The whole burst in sunlight (no shed), one 1425 s job just before eclipse entry.
    (m.burst_s, m.burst_lead_s, m.burst_job_s, m.duty_ppm) = (1425, 1425, 1425, 300_000);
    m.post_s = 3000; // room for the later plane's throttled burst to finish and cool
    let k = cfg.energy.kinds.get_mut("compute").unwrap();
    k.heat_capacity_kj_per_k = 200.0; // tau = 145 s tight, 100 s nominal
    k.throttle_factor = 0.9;
    let parent = Parent::resolve(&cfg, 11).unwrap();
    for label in ["E1-nominal-1.25", "E1-tight-1.25"] {
        let a = arm(label);
        let ep = generate(&cfg, &parent, a).unwrap();
        let e = drive(&ep.scenario, parent.seed, "local_only");
        let tight = a.cooling == Cooling::Tight;
        for sl in parent.slots.iter().filter(|s| s.kind == NodeKind::Compute) {
            let id = AssetId(sl.asset);
            let th = e.thermal(id).unwrap();
            let p = th.params.clone().unwrap();
            let want = if tight { 110_000_000 } else { 160_000_000 };
            assert_eq!(th.cooling_mw, want);
            // Rejection at the hot limit equals the configured cooling.
            let at_hot_w = th.conductance() * (p.hot_mk - p.sink_mk) as f64 / 1000.0;
            assert!((at_hot_w - want as f64 / 1000.0).abs() < 1e-6);
            let on = records_of(&e, RecordKind::ThermalThrottled);
            let off = records_of(&e, RecordKind::ThermalRecovered);
            let on: Vec<_> = on.into_iter().filter(|r| r.1 == id).collect();
            let off: Vec<_> = off.into_iter().filter(|r| r.1 == id).collect();
            if !tight {
                assert!(on.is_empty(), "nominal cooling never throttles");
                continue;
            }
            assert!(!on.is_empty(), "{label} {id}: the burst throttles");
            assert!(!off.is_empty(), "{label} {id}: the throttle recovers");
            // The first throttle lies in the cycle-0 burst, at the hot limit.
            let phase_s = cfg.phase(sl.plane).0 as f64 / 1e6;
            let (t_on, _, mk_on) = on[0];
            let t_on_s = t_on.0 as f64 / 1e6;
            assert!(t_on_s > phase_s + 2175.0 && t_on_s < phase_s + 3600.0 + 200.0);
            assert!(
                (329_999..=330_010).contains(&mk_on),
                "throttled at {mk_on} mK"
            );
            // It recovers at the recovery level only after that burst job has finished.
            let (t_off, _, mk_off) = off[0];
            assert!(mk_off <= 320_000, "recovered at {mk_off} mK");
            let finished = e
                .ledger()
                .of_kind(RecordKind::WorkFinished)
                .filter(|r| r.actor == Some(id) && r.time > t_on)
                .map(|r| r.time)
                .min()
                .expect("the burst job finishes");
            assert!(
                t_off > finished,
                "{label} {id}: recovered while still loaded"
            );
        }
    }
}

#[test]
fn energy_closes_exactly_over_warm_up_and_incident() {
    let cfg = small();
    let parent = Parent::resolve(&cfg, 3).unwrap();
    for a in arms(&cfg.mission.battery_factors) {
        let ep = generate(&cfg, &parent, a).unwrap();
        let r = run(&ep, "greedy_pull");
        assert_eq!(r.mission.energy_residual_max, 0, "{}", a.label());
        if a.start == Start::E1 {
            assert_eq!(r.boundaries.len() as u32, cfg.mission.warm_cycles + 1);
        }
    }
}

#[test]
fn the_phase_clock_has_no_physical_effect() {
    // Removing the clock node and its zero-byte jobs leaves every credit, every energy account
    // and every thermal latch unchanged.
    let cfg = small();
    let parent = Parent::resolve(&cfg, 5).unwrap();
    for label in ["E1-nominal-0.75", "E2-tight-1.00"] {
        let ep = generate(&cfg, &parent, arm(label)).unwrap();
        let with = drive(&ep.scenario, parent.seed, "greedy_pull");
        let mut sc = ep.scenario.clone();
        sc.nodes.retain(|n| n.asset != CLOCK);
        sc.jobs.retain(|j| j.holder != CLOCK);
        sc.energy.nodes.retain(|n| n.asset != CLOCK);
        sc.validate().unwrap();
        let without = drive(&sc, parent.seed, "greedy_pull");
        let credits = |e: &Engine| -> Vec<Credit> { e.credits().cloned().collect() };
        assert_eq!(credits(&with), credits(&without), "{label}");
        for s in &parent.slots {
            let id = AssetId(s.asset);
            let (a, b) = (with.power(id).unwrap(), without.power(id).unwrap());
            assert_eq!((a.acc, a.stored), (b.acc, b.stored), "{label} node {id}");
            // The clock's extra stops split the closed-form heat integration into more steps,
            // so temperatures may differ in the last bits of an f64; nothing else may.
            let (a, b) = (with.thermal(id).unwrap(), without.thermal(id).unwrap());
            assert!((a.temp_k.0 - b.temp_k.0).abs() < 1e-9, "{label} node {id}");
            assert_eq!(a.throttle, b.throttle, "{label} node {id}");
        }
    }
}

// ----- the periodic detector -------------------------------------------------------------

fn boundary(soc: &[u32], temp: &[i32], pending: u64, unresolved: u64) -> BoundaryInput {
    BoundaryInput {
        at: Time::ZERO,
        soc_ppm: soc.to_vec(),
        temp_mk: temp.to_vec(),
        pending_work: pending,
        unresolved,
        bus_violations: 0,
    }
}

#[test]
fn the_periodic_detector_reads_a_constructed_trajectory() {
    let tol = Tolerances {
        min_cycles: 8,
        max_cycles: 24,
        consecutive: 3,
        soc_tol: 0.005,
        temp_tol_k: 0.5,
        pending_tol: 0.01,
        backlog_tol: 0.0,
    };
    // Two nodes. Node 0's boundary charge halves its distance to 0.8 each cycle from 0.9 down;
    // node 1's temperature settles from 300 K toward 310 K with ratio 0.6; pending work and
    // unresolved transactions are flat. Cycle c compares boundary c with boundary c - 1:
    //   charge change   100000 x 0.5^c ppm      -> 3125 at c = 5, below the 5000 tolerance
    //   heat change     4000 x 0.6^(c-1) mK     -> 518 at c = 5, 311 at c = 6 (tolerance 500)
    // so cycles 6.. are within tolerance, and with an 8-cycle minimum and three consecutive quiet
    // cycles the first verdict is at 8.
    let mut v = Vec::new();
    let (mut soc, mut temp) = (900_000f64, 300_000f64);
    for _ in 0..=10 {
        v.push(boundary(
            &[soc.round() as u32, 850_000],
            &[300_000, temp.round() as i32],
            5_000_000,
            40,
        ));
        soc = 800_000.0 + (soc - 800_000.0) * 0.5;
        temp = 310_000.0 + (temp - 310_000.0) * 0.6;
    }
    let c = assess(&v, &tol, 100_000_000, 800);
    let quiet: Vec<u32> = c
        .checks
        .iter()
        .filter(|x| x.within)
        .map(|x| x.cycle)
        .collect();
    assert_eq!(quiet, vec![6, 7, 8, 9, 10]);
    assert_eq!(c.first_converged, Some(8));
    assert!(c.at_incident);
    // The same trajectory stopped at seven cycles is too short; a jump in the last cycle breaks
    // the run of quiet cycles.
    let c7 = assess(&v[..=7], &tol, 100_000_000, 800);
    assert!(!c7.at_incident && c7.first_converged.is_none());
    let mut late = v.clone();
    late[10].soc_ppm[0] += 6_000;
    let cl = assess(&late, &tol, 100_000_000, 800);
    assert!(!cl.at_incident);
    assert_eq!(cl.first_converged, Some(8));
    assert_eq!(cl.failing, vec!["charge".to_string()]);
    // One more unresolved transaction at the last boundary (1/800 of a cycle's jobs, inside the
    // former 1% allowance) is growth, and growth fails.
    let mut grew = v.clone();
    grew[10].unresolved += 1;
    let cg = assess(&grew, &tol, 100_000_000, 800);
    assert!(!cg.at_incident);
    assert_eq!(cg.failing, vec!["backlog_growth".to_string()]);
}

/// Amendment 7 of the protocol, as committed: one common 24-cycle warm-up, first eligibility
/// recorded from cycle 8, the verdict judged on cycles 22-24 with the five criteria, and no
/// growth of the unresolved count at all.
#[test]
fn experiment_e_runs_the_amended_periodic_rule() {
    let cfg = Config::experiment_e().unwrap();
    let m = &cfg.mission;
    assert_eq!((m.warm_cycles, m.warm_ladder.clone()), (24, vec![24]));
    let c = &m.convergence;
    assert_eq!((c.min_cycles, c.max_cycles, c.consecutive), (8, 24, 3));
    assert_eq!(
        (c.soc_tol, c.temp_tol_k, c.pending_tol, c.backlog_tol),
        (0.005, 0.5, 0.01, 0.0)
    );
    // The generated plan carries the same rule and 25 boundaries (cycles 0..=24) into the driver.
    let parent = Parent::resolve(&cfg, dev_seeds().start).unwrap();
    let ep = generate(&cfg, &parent, arm("E1-tight-0.75")).unwrap();
    let plan = plan_of(&ep);
    assert_eq!(plan.boundaries.len(), 25);
    assert_eq!(plan.convergence.backlog_tol, 0.0);
    // Every E1 arm of the parent warms for exactly as long, so pairs stay paired.
    for a in arms(&m.battery_factors)
        .into_iter()
        .filter(|a| a.start == Start::E1)
    {
        let other = generate(&cfg, &parent, a).unwrap();
        assert_eq!(other.layout.incident_start, ep.layout.incident_start);
        assert_eq!(other.layout.cut_start, ep.layout.cut_start);
    }
}

// ----- determinism -----------------------------------------------------------------------

#[test]
fn arm_results_do_not_depend_on_how_many_workers_run_them() {
    let cfg = small();
    let seeds = [1u64, 2];
    let units: Vec<(u64, Arm)> = seeds
        .iter()
        .flat_map(|s| {
            arms(&cfg.mission.battery_factors)
                .into_iter()
                .map(move |a| (*s, a))
        })
        .collect();
    let one = |u: &(u64, Arm)| -> String {
        let parent = Parent::resolve(&cfg, u.0).unwrap();
        let ep = generate(&cfg, &parent, u.1).unwrap();
        serde_json::to_string(&run(&ep, "greedy_pull")).unwrap()
    };
    let serial: Vec<String> = units.iter().map(one).collect();
    for workers in [3usize, 5] {
        let mut parallel: Vec<Option<String>> = vec![None; units.len()];
        std::thread::scope(|s| {
            let chunks: Vec<Vec<usize>> = (0..workers)
                .map(|w| (w..units.len()).step_by(workers).collect())
                .collect();
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|ix| {
                    let one = &one;
                    let units = &units;
                    s.spawn(move || {
                        ix.into_iter()
                            .rev()
                            .map(|i| (i, one(&units[i])))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in handles {
                for (i, out) in h.join().unwrap() {
                    parallel[i] = Some(out);
                }
            }
        });
        let parallel: Vec<String> = parallel.into_iter().map(Option::unwrap).collect();
        assert_eq!(serial, parallel, "{workers} workers");
    }
}

/// The lean arm ledger (`ArmLedger::Lean`, what the driver runs) keeps only the scored kinds
/// and folds the returner's transmissions, yet every number of the arm, the digest and the
/// record count included, is what the full ledger gives.
#[test]
fn lean_and_full_arms_score_identically() {
    use oal_eval::mission::{run_arm_with, ArmLedger, SCORED_KINDS};
    let cfg = small();
    for seed in [1u64, 4] {
        let parent = Parent::resolve(&cfg, seed).unwrap();
        for a in arms(&cfg.mission.battery_factors) {
            let ep = generate(&cfg, &parent, a).unwrap();
            for rule in ["greedy_pull", "local_only"] {
                let go = |ledger| {
                    run_arm_with(&ep.scenario, &plan_of(&ep), seed, ledger, |_| {
                        oal_policy::by_name(rule).unwrap()
                    })
                    .unwrap()
                };
                let (lean, le) = go(ArmLedger::Lean);
                let (full, fe) = go(ArmLedger::Full);
                let what = format!("seed {seed} {} {rule}", a.label());
                assert_eq!(
                    serde_json::to_string(&lean).unwrap(),
                    serde_json::to_string(&full).unwrap(),
                    "{what}"
                );
                assert_eq!(full.records, fe.ledger().len() as u64, "{what}");
                assert_eq!(lean.records, full.records, "{what}");
                assert!(
                    le.ledger().len() < fe.ledger().len(),
                    "{what}: nothing dropped"
                );
                let kept: BTreeSet<RecordKind> = SCORED_KINDS
                    .into_iter()
                    .chain(oal_core::KERNEL_KINDS)
                    .collect();
                assert!(
                    le.ledger().records().iter().all(|r| kept.contains(&r.kind)),
                    "{what}"
                );
                let full_scored: Vec<_> = fe
                    .ledger()
                    .records()
                    .iter()
                    .filter(|r| kept.contains(&r.kind))
                    .cloned()
                    .collect();
                assert_eq!(le.ledger().records(), full_scored, "{what}");
            }
        }
    }
}

// ----- kernel defects found by this study, fixed by the kernel fix wave ----------------------

/// Island nodes used to keep routing results to outside neighbours for up to one advert
/// lifetime after the cut closed those links: `Kernel::route` took any unexpired advert,
/// whatever the state of the link to that peer, so the results queued on a down link until it
/// reopened at the deadline. Routing now considers only neighbours whose link the node senses
/// Up (`crates/README.md`, "Links, placement and result custody"); this pins it on the
/// Experiment E parent, under the frozen R* and under `greedy_pull`.
///
/// It also verifies the single constrained exit of deviation entry 45: from the cut until the
/// deadline every alternate path is suppressed, so every island result that reaches ground in
/// that interval does so through the first relay's return window to the second station, and the
/// returner does use it.
#[test]
fn island_results_are_never_forwarded_across_a_suppressed_link() {
    let cfg = Config::experiment_e().unwrap();
    let parent = Parent::resolve(&cfg, dev_seeds().start).unwrap();
    let ep = generate(&cfg, &parent, arm("E2-nominal-1.00")).unwrap();
    let l = &ep.layout;
    let island: BTreeSet<AssetId> = l.island.iter().copied().collect();
    let sats: BTreeSet<AssetId> = l.compute.iter().chain(&l.relays).copied().collect();
    for rule in [rstar(), "greedy_pull".to_string()] {
        let e = drive(&ep.scenario, parent.seed, &rule);
        let in_window = |t: Time| t >= l.cut_start && t < l.deadline;
        let crossings: Vec<_> = e
            .ledger()
            .of_kind(RecordKind::ResultForwarded)
            .filter(|r| in_window(r.time))
            .filter(|r| r.actor.is_some_and(|a| island.contains(&a)))
            .filter(|r| {
                r.peer
                    .is_some_and(|p| sats.contains(&p) && !island.contains(&p))
            })
            .map(|r| (r.time, r.actor, r.peer))
            .collect();
        assert!(crossings.is_empty(), "{rule}: {crossings:?}");
        // Not vacuous: island nodes do forward results inside the island during that interval.
        let inside = e
            .ledger()
            .of_kind(RecordKind::ResultForwarded)
            .filter(|r| in_window(r.time))
            .filter(|r| r.actor.is_some_and(|a| island.contains(&a)))
            .count();
        assert!(inside > 0, "{rule}");
        // No island node transmits anything to a satellite outside the island, or to the
        // routine gateway, while the exit is the only path.
        let out_tx: Vec<_> = e
            .ledger()
            .of_kind(RecordKind::TxFinished)
            .filter(|r| in_window(r.time))
            .filter(|r| r.actor.is_some_and(|a| island.contains(&a)))
            .filter(|r| {
                r.peer
                    .is_some_and(|p| p == GATEWAY || (sats.contains(&p) && !island.contains(&p)))
            })
            .map(|r| (r.time, r.actor, r.peer, r.kind))
            .collect();
        assert!(out_tx.is_empty(), "{rule}: {out_tx:?}");
        // The only bytes reaching the second station come from the returner, and every cohort
        // job credited by the deadline was received there.
        let to_exit: Vec<AssetId> = e
            .ledger()
            .of_kind(RecordKind::TxFinished)
            .filter(|r| r.peer == Some(RETURN_STATION))
            .filter_map(|r| r.actor)
            .collect();
        assert!(
            !to_exit.is_empty(),
            "{rule}: the return window carries results"
        );
        assert!(
            to_exit.iter().all(|a| *a == l.returner),
            "{rule}: {to_exit:?}"
        );
        let cohort: BTreeSet<_> = l.cohort.iter().copied().collect();
        let credited: Vec<&Credit> = e
            .credits()
            .filter(|c| cohort.contains(&c.job) && c.at <= l.deadline)
            .collect();
        assert!(!credited.is_empty(), "{rule}");
        assert!(
            credited.iter().all(|c| c.station == RETURN_STATION),
            "{rule}: a cohort result reached ground by another path"
        );
    }
}

/// A result bounced back to the node that forwarded it used to be discarded there as a
/// duplicate after the bouncing peer had released custody, so the result was lost and its job
/// never credited (about 2% of each cycle's jobs on this development parent at battery factor
/// 1.00, which alone failed the "no growing unresolved backlog" convergence criterion). Custody
/// is now released only by the receipt for the outstanding transfer and a returning copy is
/// taken back into custody; this pins it on the Experiment E warm-up.
#[test]
fn no_finished_result_is_lost_during_warm_up() {
    let mut cfg = Config::experiment_e().unwrap();
    cfg.mission.warm_cycles = 4;
    let seed = dev_seeds().start + 5;
    let parent = Parent::resolve(&cfg, seed).unwrap();
    let ep = generate(&cfg, &parent, arm("E1-nominal-1.00")).unwrap();
    let e = drive(&ep.scenario, seed, "greedy_pull");
    let credited: BTreeSet<_> = e.credits().map(|c| c.job).collect();
    // Jobs released at least two periods before the incident have had time to reach ground.
    let cutoff = Time(ep.layout.incident_start.0 - 2 * ep.layout.period.0);
    let lost: Vec<_> = ep
        .scenario
        .jobs
        .iter()
        .filter(|j| j.holder != CLOCK && j.release < cutoff && !credited.contains(&j.id))
        .map(|j| j.id)
        .collect();
    assert!(
        lost.is_empty(),
        "{} jobs never credited: {lost:?}",
        lost.len()
    );
}
