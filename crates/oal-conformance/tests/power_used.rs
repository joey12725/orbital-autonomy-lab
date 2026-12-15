//! Energy used accumulates without saturation. A node
//! drawing 145 kW for 40 hours uses about 2.09e10 J, past the 1.8e10 J a `u64` count of
//! nanojoules holds; the reported microjoules still equal the store's demanded energy.
//! Synthetic values.

mod power_common;

use oal_contract::{AssetId, Time};
use oal_core::fixture::Builder;
use oal_core::{Constraint, Treatments};
use power_common::{run_local, run_with};

const X: AssetId = AssetId(1);

#[test]
fn energy_used_does_not_saturate() {
    let h = Time::secs(40 * 3600);
    let mut b = Builder::new("used", h);
    b.compute(1, "X", 60, 1, 1);
    b.job(1, 1, Time::ZERO, h, 1_000, 1_000);
    let mut sc = b.build();
    let hw = &mut sc.nodes[0].hardware;
    hw.solar_mw = 200_000_000;
    hw.bus_mw = 145_000_000;
    hw.payload_mw = 0;
    hw.battery_uj = 1_000_000_000;
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    let e = run_with(&sc, |_| run_local());
    let used = e.energy_used_uj(X).unwrap();
    let p = e.power(X).unwrap();
    let want = 145_000_000u128 * h.0 as u128 / 1000;
    assert_eq!(used as u128, want);
    assert!(used as u128 > u64::MAX as u128 / 1000);
    assert_eq!(used as i128, p.to_uj(p.acc.demanded));
    assert_eq!((p.late, p.acc.closing()), (0, p.stored));
}
