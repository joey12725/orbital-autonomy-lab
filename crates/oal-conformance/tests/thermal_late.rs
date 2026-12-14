//! No protective heat edge ever fires late, over random loads, hardware, eclipses and external
//! heat.
//!
//! Throttle and trip predictions are early by construction; when one fires before the
//! threshold is in reach the crossing is predicted again. The engine counts any settle that
//! finds a clear latch with the store more than 1 µK past its threshold in `Thermal::late`.
//! Independently, every throttle or trip after time zero must carry a temperature no higher
//! than its threshold (to the millikelvin of the record), and every recovery one no higher
//! than the recovery temperature.

mod power_common;

use oal_core::{Engine, RecordKind};
use power_common::random_scenario;

#[test]
fn no_protective_heat_edge_is_late() {
    let (mut throttles, mut trips, mut recoveries) = (0, 0, 0);
    for seed in 2000..2200 {
        let (sc, assets) = random_scenario(seed, true);
        let mut e = Engine::new(&sc, seed, oal_core::Capture::Off).unwrap();
        e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
            .unwrap_or_else(|err| panic!("seed {seed}: {err}"));
        e.check_invariants().unwrap();
        for a in assets {
            let t = e.thermal(a).unwrap();
            let p = e.power(a).unwrap();
            assert_eq!(t.late, 0, "seed {seed} node {a}");
            assert_eq!(p.late, 0, "seed {seed} node {a}");
            let tp = t.params.as_ref().unwrap();
            // A store that starts past a threshold latches at time zero.
            let after_start = |r: &&oal_core::Record| r.actor == Some(a) && r.time.0 > 0;
            for r in e.ledger().records().iter().filter(after_start) {
                match r.kind {
                    RecordKind::ThermalThrottled => {
                        throttles += 1;
                        assert!(r.bytes as i32 <= tp.hot_mk, "seed {seed}: {}", r.bytes);
                    }
                    RecordKind::ThermalTripped => {
                        trips += 1;
                        assert!(r.bytes as i32 <= tp.crit_mk, "seed {seed}: {}", r.bytes);
                    }
                    RecordKind::ThermalRecovered => {
                        recoveries += 1;
                        assert!(r.bytes as i32 <= tp.recover_mk, "seed {seed}: {}", r.bytes);
                    }
                    _ => {}
                }
            }
        }
    }
    eprintln!("{throttles} throttles, {trips} trips, {recoveries} recoveries, none late");
    assert!(
        throttles > 30 && trips > 5 && recoveries > 5,
        "{throttles} throttles, {trips} trips, {recoveries} recoveries"
    );
}
