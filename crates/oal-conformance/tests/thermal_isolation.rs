//! A node's energy and heat stores are settled only at its own events, so nothing another node
//! does can reach them. The heat store's closed-form `f64` update is not exactly additive over
//! a subdivided segment: settled at every event anywhere in the world, as it once was, a
//! node's temperature, and on a shallow crossing its throttle records, moved with an unrelated
//! node's events.
//!
//! Each case runs node A alone and in company and requires A's projected ledger and its whole
//! power, heat and load state to be bit-identical:
//!
//! - an unrelated, unlinked node B with its own modelled stores and a stream of short jobs,
//!   over 48 h of periodic sunlight with A throttling at cooling 0.85;
//! - the same on a crossing 0.5 µK deep (`T_inf - T_hot`), where the last bits of the state
//!   decide the microsecond of the throttle;
//! - Experiment E's unlinked phase clock, on the small mission parent.
//!
//! All values are synthetic; the numbers are engine arithmetic, not results.

mod power_common;

use oal_conformance::embed::{first_difference, projected_view};
use oal_contract::{AssetId, Dur, Time, REFERENCE_JOB_WORK};
use oal_core::ids::JobId;
use oal_core::loads::Loads;
use oal_core::power::Power;
use oal_core::thermal::Thermal;
use oal_core::{Capture, Engine, JobSpec, RecordKind, Scenario};
use oal_scenario::mission_gen::{generate, Arm, Config, Parent, CLOCK};
use power_common::{manifest_edited, Mix};
use std::collections::BTreeSet;

/// Adds node B, a copy of node 0 under asset 5 with its own stores and a 1 kW payload, and a
/// stream of short jobs on B released `1..=spacing_us` apart.
fn add_unrelated(sc: &mut Scenario, seed: u64, spacing_us: u64) {
    let mut b = sc.nodes[0].clone();
    b.asset = AssetId(5);
    b.role = "B".into();
    b.hardware.payload_mw = 1_000_000;
    sc.nodes.push(b);
    let mut eb = sc.energy.nodes[0].clone();
    eb.asset = AssetId(5);
    sc.energy.nodes.push(eb);
    let mut m = Mix(seed);
    let mut id = 10_000;
    let mut t = 0i64;
    while t < sc.horizon.0 {
        t += 1 + m.below(spacing_us) as i64;
        sc.jobs.push(JobSpec {
            id: JobId(id),
            input_bytes: 1_000,
            result_bytes: 1_000,
            work: REFERENCE_JOB_WORK / 1000 + m.below(REFERENCE_JOB_WORK / 100),
            release: Time(t.min(sc.horizon.0)),
            deadline: sc.horizon,
            value: 1,
            holder: AssetId(5),
            model_version: 1,
        });
        id += 1;
    }
    sc.jobs.sort_by_key(|j| (j.release, j.id));
}

fn run(sc: &Scenario) -> Engine {
    let mut e = Engine::new(sc, 7, Capture::Off).expect("valid scenario");
    e.run(|_| power_common::run_local()).expect("run completes");
    e.check_invariants().expect("invariants hold");
    e
}

/// Node `a`'s stores with the ledger positions of their latch records blanked: those count
/// every record of the run, the other node's too. The projected ledger checks the records.
fn stores(e: &Engine, a: AssetId) -> (Power, Thermal, Loads) {
    let mut p = e.power(a).unwrap().clone();
    let mut t = e.thermal(a).unwrap().clone();
    (p.payload.record, p.bus.record, p.bulk_record) = (None, None, None);
    (t.throttle.record, t.trip.record) = (None, None);
    (p, t, e.loads(a).unwrap().clone())
}

/// Node `a`'s projected ledger and its stores are bit-identical in both runs.
fn assert_isolated(alone: &Engine, with: &Engine, a: AssetId, what: &str) {
    let set: BTreeSet<AssetId> = [a].into();
    let (pa, pb) = (projected_view(alone, &set), projected_view(with, &set));
    if pa.digest != pb.digest {
        panic!(
            "{what}: node {a}'s records depend on another node: {}",
            first_difference(&pa, &pb).unwrap_or_default()
        );
    }
    assert_eq!(stores(alone, a), stores(with, a), "{what}: stores");
    assert_eq!(alone.power(a).unwrap().late, 0, "{what}");
    assert_eq!(alone.thermal(a).unwrap().late, 0, "{what}");
}

fn throttles(e: &Engine, a: AssetId) -> Vec<(Time, RecordKind)> {
    e.ledger()
        .records()
        .iter()
        .filter(|r| r.actor == Some(a))
        .filter(|r| {
            matches!(
                r.kind,
                RecordKind::ThermalThrottled | RecordKind::ThermalRecovered
            )
        })
        .map(|r| (r.time, r.kind))
        .collect()
}

/// `eclipse-thermal.toml` on the hottest compute node (asset 938) at cooling 0.85 with power
/// modelled too and periodic sunlight, over `hours`.
fn hot_node(hours: i64) -> Scenario {
    let h = hours * 3600;
    let mut sc = manifest_edited(
        "eclipse-thermal.toml",
        &[
            ("asset = 7", "asset = 938".to_string()),
            (
                "power = \"unconstrained\"",
                "power = \"modelled\"".to_string(),
            ),
            ("horizon_s = 12000", format!("horizon_s = {h}")),
            ("deadline_s = 12000", format!("deadline_s = {h}")),
            ("work = 1000.0", format!("work = {h}.0")),
        ],
        &["scenario.energy.cooling_factor=0.85".to_string()],
    );
    let a = sc.nodes[0].asset;
    let sun = oal_core::PeriodicSunlight {
        nodes: vec![a],
        period: Dur::secs(5700),
        sunlit: Dur::secs(3600),
        phase: Dur::ZERO,
    };
    sc.energy.illumination = oal_core::energy::schedule(&sun, &[a], sc.horizon);
    sc
}

#[test]
fn an_unrelated_nodes_events_leave_a_heat_store_bit_identical() {
    let alone_sc = hot_node(48);
    let mut with_sc = alone_sc.clone();
    add_unrelated(&mut with_sc, 99, 40_000_000);
    let (alone, with) = (run(&alone_sc), run(&with_sc));
    let a = AssetId(938);
    // The case is not vacuous: A throttles and sheds, and B adds many events.
    assert!(throttles(&alone, a).len() >= 4);
    assert!(alone.ledger().of_kind(RecordKind::PayloadShed).count() > 0);
    assert!(with.stats().events > 10 * alone.stats().events);
    assert_isolated(&alone, &with, a, "48 h at cooling 0.85");
}

#[test]
fn a_shallow_thermal_crossing_does_not_move_with_an_unrelated_nodes_events() {
    let mut alone_sc = manifest_edited(
        "eclipse-thermal.toml",
        &[
            ("horizon_s = 12000", "horizon_s = 30000".to_string()),
            ("deadline_s = 12000", "deadline_s = 30000".to_string()),
            ("work = 1000.0", "work = 30000.0".to_string()),
        ],
        &[],
    );
    // Bus plus payload exceeds the cooling at the hot limit by 1 mW: T_inf - T_hot = 0.5 µK.
    let hw = &mut alone_sc.nodes[0].hardware;
    hw.payload_mw = (hw.cooling_mw - hw.bus_mw as u64 + 1) as u32;
    let mut with_sc = alone_sc.clone();
    add_unrelated(&mut with_sc, 7, 20_000_000);
    let (alone, with) = (run(&alone_sc), run(&with_sc));
    let a = alone.scenario().nodes[0].asset;
    let th = alone.thermal(a).unwrap();
    let depth = th.t_inf() - th.params.as_ref().unwrap().hot_mk as f64 / 1000.0;
    assert!(depth > 0.0 && depth < 1e-6, "{depth}");
    assert!(!throttles(&alone, a).is_empty());
    assert_isolated(&alone, &with, a, "shallow crossing");
}

#[test]
fn the_phase_clock_leaves_every_store_bit_identical() {
    let cfg = Config::from_path(&oal_scenario::scenarios_dir().join("mission-small.toml")).unwrap();
    let parent = Parent::resolve(&cfg, 5).unwrap();
    for label in ["E1-tight-1.00", "E1-nominal-0.75"] {
        let ep = generate(&cfg, &parent, Arm::parse(label).unwrap()).unwrap();
        let with = run_rule(&ep.scenario, parent.seed);
        let mut sc = ep.scenario.clone();
        sc.nodes.retain(|n| n.asset != CLOCK);
        sc.jobs.retain(|j| j.holder != CLOCK);
        sc.energy.nodes.retain(|n| n.asset != CLOCK);
        sc.validate().unwrap();
        let without = run_rule(&sc, parent.seed);
        let mut latched = 0;
        for s in &parent.slots {
            let id = AssetId(s.asset);
            assert_eq!(stores(&with, id), stores(&without, id), "{label} node {id}");
            latched += throttles(&with, id).len()
                + power_common::of(&with, RecordKind::PayloadShed, id).len();
        }
        // Not vacuous: the clock adds events, and latches change on the satellites.
        assert!(with.stats().events > without.stats().events, "{label}");
        assert!(latched > 0, "{label}: no latch changed");
    }
}

fn run_rule(sc: &Scenario, seed: u64) -> Engine {
    let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    e
}
