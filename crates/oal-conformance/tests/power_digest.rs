//! Determinism with energy modelled: one digest across reruns, capture levels and a snapshot,
//! and unconstrained treatments that leave the pinned split24 history byte-identical.

mod power_common;

use oal_conformance::{drive_until, finish, run, split24_with};
use oal_contract::Time;
use oal_core::{
    Capture, DecisionTrace, Engine, NodeEnergy, PowerParams, Record, RecordKind, Sink,
    ThermalParams,
};
use power_common::{manifest, manifest_edited, random_scenario, run_with};
use std::sync::{Arc, Mutex};

const PINNED: [(&str, &str); 3] = [
    (
        "local_only",
        "0403c74aab7f66d326f38d36164e8f4523473c51c4a48ff96424cc303af662d9",
    ),
    (
        "static_split",
        "f64a40e4575e4a8c8908f6bdf631a9b234f77a63549c5c88efe212fcd7abe9bf",
    ),
    (
        "greedy_pull",
        "21137d2ee933f255f91021eb2e5f2d4a9bde87feb5a0845edd87ba45098331ca",
    ),
];

fn split24_sets() -> Vec<String> {
    vec![
        "scenario.params.return_window_s=30".into(),
        "scenario.params.e_seconds_per_job=95".into(),
        "scenario.params.return_open_s=600".into(),
    ]
}

/// An energy block with every knob set, inserted into split24 with both treatments left
/// unconstrained.
const ENERGY_BLOCK: &str = r#"[scenario.energy]
battery_factor = 1.25
cooling_factor = 0.5
initial_charge = "equal_energy"
initial_fraction = 0.3

[scenario.energy.kinds.compute]
discharge_cap_kw = 1.0
payload_margin = 0.2
bus_reserve = 0.2
hot_k = 300.0

[[scenario.energy.eclipses]]
nodes = ["E", "D", "F"]
from_s = 0
to_s = 700

[scenario.energy.orbit]
nodes = ["A", "B"]
period_s = 300
sunlit_s = 100

[scenario.treatments]"#;

#[test]
fn unconstrained_treatments_leave_split24_pinned() {
    for (p, want) in PINNED {
        let plain = run(&split24_with(30, 95, 600), p);
        assert_eq!(plain.digest().to_string(), want, "{p}");
        let sc = manifest_edited(
            "split24.toml",
            &[("[scenario.treatments]", ENERGY_BLOCK.to_string())],
            &split24_sets(),
        );
        assert!(sc.energy.nodes.is_empty() && sc.energy.illumination.is_empty());
        let with_block = run(&sc, p);
        assert_eq!(
            with_block.digest().to_string(),
            want,
            "{p} with an energy block"
        );
        // The same block through `--set` overrides on the unedited manifest.
        let mut sets = split24_sets();
        sets.extend([
            "scenario.energy.battery_factor=0.75".to_string(),
            "scenario.energy.cooling_factor=0.85".to_string(),
        ]);
        let set = run(&manifest("split24.toml", &sets), p);
        assert_eq!(set.digest().to_string(), want, "{p} with --set");
        assert_eq!(
            with_block.ledger().records(),
            plain.ledger().records(),
            "{p}"
        );
    }
}

/// Parameters placed directly on the core scenario are inert under unconstrained treatments.
#[test]
fn unconstrained_engine_ignores_energy_parameters() {
    let mut sc = split24_with(30, 95, 600);
    let assets: Vec<_> = sc.nodes.iter().map(|n| n.asset).collect();
    for n in sc
        .nodes
        .iter()
        .filter(|n| n.kind != oal_core::NodeKind::Ground)
    {
        let mut p = PowerParams::from_hardware(&n.hardware);
        p.initial_uj = 0;
        sc.energy.nodes.push(NodeEnergy {
            asset: n.asset,
            power: (p.capacity_uj > 0).then_some(p),
            thermal: (n.hardware.cooling_mw > 0).then_some(ThermalParams {
                heat_capacity_j_per_k: 1,
                sink_mk: 250_000,
                hot_mk: 260_000,
                recover_mk: 255_000,
                crit_mk: 270_000,
                initial_mk: 300_000,
                external_mw: 0,
                throttle_ppm: 500_000,
            }),
        });
    }
    let mut ecl = oal_core::ScriptedEclipses::default();
    ecl.add(&assets, Time::ZERO, sc.horizon);
    sc.energy.illumination = oal_core::energy::schedule(&ecl, &assets, sc.horizon);
    for (p, want) in PINNED {
        assert_eq!(run(&sc, p).digest().to_string(), want, "{p}");
    }
}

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

fn energy_records(e: &Engine) -> usize {
    use RecordKind::*;
    e.ledger()
        .records()
        .iter()
        .filter(|r| {
            matches!(
                r.kind,
                IlluminationChanged
                    | PayloadShed
                    | PayloadRestored
                    | BusSafeEntered
                    | BusSafeCleared
                    | DischargeCapped
                    | ThermalThrottled
                    | ThermalRecovered
                    | ThermalTripped
            )
        })
        .count()
}

/// Reruns, capture off against capture full with a sink, and a snapshot restored at the
/// first decision barrier after a sixth of the horizon all produce one digest, on random scenarios with power and heat.
#[test]
fn modelled_runs_have_one_digest() {
    let mut energy = 0;
    let mut snapshots = 0;
    for seed in 0..12u64 {
        let (sc, _) = random_scenario(3000 + seed, seed % 2 == 0);
        let a = run(&sc, "local_only");
        let b = run(&sc, "local_only");
        assert_eq!(a.digest(), b.digest(), "seed {seed}");
        assert!(a.ledger().verify());
        energy += energy_records(&a);

        let seen = Arc::new(Mutex::new(Seen::default()));
        let mut full = Engine::new(&sc, 7, Capture::Full).unwrap();
        full.set_sink(Box::new(Collect(seen.clone())));
        full.run(|_| oal_policy::by_name("local_only").unwrap())
            .unwrap();
        assert_eq!(full.digest(), a.digest(), "seed {seed} capture");
        assert_eq!(seen.lock().unwrap().records, full.ledger().len());
        assert_eq!(
            seen.lock().unwrap().decisions as u64,
            full.stats().decisions
        );

        let mut e = Engine::new(&sc, 7, Capture::Off).unwrap();
        if drive_until(&mut e, "local_only", Time(sc.horizon.0 / 6)) {
            let snap = e.snapshot();
            let mut restored = Engine::restore(&snap).unwrap();
            assert_eq!(restored.snapshot(), snap);
            finish(&mut e, "local_only");
            finish(&mut restored, "local_only");
            assert_eq!(restored.digest(), a.digest(), "seed {seed} snapshot");
            assert_eq!(
                restored.power(sc.nodes[0].asset),
                a.power(sc.nodes[0].asset)
            );
            assert_eq!(
                restored.thermal(sc.nodes[0].asset),
                a.thermal(sc.nodes[0].asset)
            );
            snapshots += 1;
        } else {
            finish(&mut e, "local_only");
        }
        assert_eq!(e.digest(), a.digest(), "seed {seed} driven");
    }
    assert!(energy > 50, "{energy} energy records");
    assert!(snapshots >= 4, "{snapshots} snapshots");
}

/// The manifest scenario through the same checks, with the policy run by closure.
#[test]
fn eclipse_reserve_is_deterministic() {
    let sc = manifest("eclipse-reserve.toml", &[]);
    let a = run_with(&sc, |_| power_common::run_local());
    let b = run_with(&sc, |_| power_common::run_local());
    assert_eq!(a.digest(), b.digest());
    let mut full = Engine::new(&sc, 7, Capture::Full).unwrap();
    full.run(|_| power_common::run_local()).unwrap();
    assert_eq!(full.digest(), a.digest());
}
