//! No protective power edge ever fires late, over random loads, hardware and eclipses.
//!
//! The engine checks itself: whenever it settles a store it tests whether a reserve whose latch
//! is clear lies strictly above the stored energy, which would mean the crossing passed before
//! its event. It counts such cases in `Power::late`. This test drives many random scenarios and
//! requires the count to be zero everywhere, the latches to have fired, and, independently,
//! that at every shed the stored energy has not passed below the reserve.

mod power_common;

use oal_core::{Engine, RecordKind};
use power_common::random_scenario;

#[test]
fn no_protective_power_edge_is_late() {
    let (mut sheds, mut safes) = (0, 0);
    for seed in 1000..1200 {
        let (sc, assets) = random_scenario(seed, false);
        let mut e = Engine::new(&sc, seed, oal_core::Capture::Off).unwrap();
        e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
            .unwrap_or_else(|err| panic!("seed {seed}: {err}"));
        e.check_invariants().unwrap();
        for a in assets {
            let p = e.power(a).unwrap();
            assert_eq!(p.late, 0, "seed {seed} node {a}");
            let reserve = p.to_uj(p.threshold(p.params.payload_reserve_ppm)) as u64;
            for r in e.ledger().of_kind(RecordKind::PayloadShed) {
                // A store that starts below its reserve sheds at time zero.
                if r.actor == Some(a) && r.time > oal_contract::Time::ZERO {
                    sheds += 1;
                    // Shed at or above the reserve, never after passing it (µJ rounding: 1).
                    assert!(
                        r.bytes + 1 >= reserve,
                        "seed {seed} node {a} at {}: {} < {reserve}",
                        r.time,
                        r.bytes
                    );
                }
            }
            safes += e
                .ledger()
                .of_kind(RecordKind::BusSafeEntered)
                .filter(|r| r.actor == Some(a))
                .count();
        }
    }
    eprintln!("{sheds} sheds, {safes} bus-safe entries, none late");
    assert!(
        sheds > 50 && safes > 10,
        "{sheds} sheds, {safes} bus-safe entries"
    );
}
