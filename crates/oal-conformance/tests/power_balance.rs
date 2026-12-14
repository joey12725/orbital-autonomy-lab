//! Energy balance closes exactly and does not depend on how an interval is subdivided.

mod power_common;

use oal_contract::{AssetId, Time};
use oal_core::{Engine, IlluminationStep, RecordKind};
use power_common::{random_scenario, Mix};

const POWER_KINDS: [RecordKind; 9] = [
    RecordKind::PayloadShed,
    RecordKind::PayloadRestored,
    RecordKind::BulkPaused,
    RecordKind::BusSafeEntered,
    RecordKind::BusSafeCleared,
    RecordKind::DischargeCapped,
    RecordKind::BatteryEmpty,
    RecordKind::RadioRestricted,
    RecordKind::RadioRestored,
];

fn run(sc: &oal_core::Scenario) -> Engine {
    let mut e = Engine::new(sc, 7, oal_core::Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    e.check_invariants().unwrap();
    e
}

fn latches(e: &Engine, a: AssetId) -> Vec<(Time, RecordKind, u64)> {
    e.ledger()
        .records()
        .iter()
        .filter(|r| r.actor == Some(a) && POWER_KINDS.contains(&r.kind))
        .map(|r| (r.time, r.kind, r.bytes))
        .collect()
}

/// `initial + generated - demanded + unserved - losses - spilled = final`, as integers in store
/// units, for every node of every random case.
#[test]
fn energy_balance_closes_exactly() {
    let mut fired = 0;
    for seed in 0..40 {
        let (sc, assets) = random_scenario(seed, seed % 2 == 0);
        let e = run(&sc);
        for a in assets {
            let p = e.power(a).unwrap();
            assert!(p.active);
            assert_eq!(p.acc.closing(), p.stored, "seed {seed} node {a}");
            assert!((0..=p.cap).contains(&p.stored));
            assert_eq!(p.since, e.scenario().horizon);
            fired += latches(&e, a).len();
        }
    }
    assert!(fired > 0, "the cases exercise the latches");
}

/// Splitting segments with redundant illumination steps (the same value again) changes where
/// the stores are settled, and nothing else: every account, every stored value and every latch
/// time is identical.
#[test]
fn subdivision_by_unrelated_events_changes_nothing() {
    for seed in 100..130 {
        let (sc, assets) = random_scenario(seed, false);
        let base = run(&sc);
        let mut m = Mix(seed ^ 0xABCD);
        let mut split = sc.clone();
        let h = sc.horizon.0;
        for &a in &assets {
            for _ in 0..(1 + m.below(12)) {
                let at = Time(1 + m.below(h as u64 - 1) as i64);
                // The value in force at `at`.
                let ppm = sc
                    .energy
                    .illumination
                    .iter()
                    .rfind(|s| s.node == a && s.at <= at)
                    .map_or(1_000_000, |s| s.sunlit_ppm);
                split.energy.illumination.push(IlluminationStep {
                    at,
                    node: a,
                    sunlit_ppm: ppm,
                });
            }
        }
        split.energy.illumination.sort_by_key(|s| (s.at, s.node));
        let cut = run(&split);
        assert!(cut.ledger().len() > base.ledger().len());
        for a in assets {
            let (p, q) = (base.power(a).unwrap(), cut.power(a).unwrap());
            assert_eq!(p.stored, q.stored, "seed {seed} node {a}");
            assert_eq!(p.acc, q.acc, "seed {seed} node {a}");
            assert_eq!(latches(&base, a), latches(&cut, a), "seed {seed} node {a}");
        }
        assert_eq!(base.credits().count(), cut.credits().count());
    }
}
