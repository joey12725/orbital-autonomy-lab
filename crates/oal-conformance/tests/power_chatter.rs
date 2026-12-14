//! A latch cannot chatter. Validation refuses a reserve with neither an exit margin nor a
//! dwell, for the payload and for the bus; the fallback for a node without an energy spec takes
//! the manifest defaults; and a latch never leaves and enters again in one instant, however
//! small its margin.
//!
//! One compute node X (asset 1, all values synthetic) runs one long job in full sunlight: 1 kW
//! of solar against a 100 W bus and a 2 kW payload, so it drains with the payload on and
//! charges with it off.

mod power_common;

use oal_contract::{AssetId, Dur, Time};
use oal_core::energy::{DEFAULT_DWELL, DEFAULT_MARGIN_PPM};
use oal_core::fixture::Builder;
use oal_core::{
    Capture, Constraint, Engine, Hardware, NodeEnergy, PowerParams, RecordKind, Scenario,
    Treatments,
};
use power_common::{run_local, run_with, times};

const X: AssetId = AssetId(1);

fn scenario(horizon: Time, battery_uj: u64, params: Option<PowerParams>) -> Scenario {
    let mut b = Builder::new("chatter", horizon);
    b.compute(1, "X", 1_000_000, 1, 1);
    b.job(1, 1, Time::ZERO, horizon, 1_000, 1_000);
    let mut sc = b.build();
    let hw = &mut sc.nodes[0].hardware;
    hw.solar_mw = 1_000_000;
    hw.bus_mw = 100_000;
    hw.payload_mw = 2_000_000;
    hw.radio_mw = 0;
    hw.battery_uj = battery_uj;
    hw.reserve_ppm = 200_000;
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    if let Some(power) = params {
        sc.energy.nodes.push(NodeEnergy {
            asset: X,
            power: Some(power),
            thermal: None,
        });
    }
    sc
}

fn refused(sc: &Scenario) -> String {
    match Engine::new(sc, 7, Capture::Off) {
        Ok(_) => String::new(),
        Err(e) => format!("{e:?} {e}"),
    }
}

fn params(sc: &Scenario) -> PowerParams {
    PowerParams::from_hardware(&sc.nodes[0].hardware)
}

#[test]
fn a_reserve_with_neither_margin_nor_dwell_is_refused() {
    let base = scenario(Time::secs(10), 100_000_000_000, None);
    let mut p = params(&base);
    p.dwell = Dur::ZERO;
    p.payload_margin_ppm = 0;
    let msg = refused(&scenario(Time::secs(10), 100_000_000_000, Some(p.clone())));
    assert!(
        msg.contains("a reserve needs an exit margin or a dwell"),
        "{msg}"
    );
    // The bus latch, with the payload latch well formed.
    p.payload_margin_ppm = 50_000;
    p.bus_reserve_ppm = 100_000;
    p.bus_margin_ppm = 0;
    let msg = refused(&scenario(Time::secs(10), 100_000_000_000, Some(p.clone())));
    assert!(
        msg.contains("a reserve needs an exit margin or a dwell"),
        "{msg}"
    );
    // Either a margin or a dwell is enough; a latch that is off needs neither.
    p.bus_margin_ppm = 1;
    assert_eq!(
        refused(&scenario(Time::secs(10), 100_000_000_000, Some(p.clone()))),
        ""
    );
    p.bus_margin_ppm = 0;
    p.dwell = Dur(1);
    assert_eq!(
        refused(&scenario(Time::secs(10), 100_000_000_000, Some(p.clone()))),
        ""
    );
    p.dwell = Dur::ZERO;
    p.bus_reserve_ppm = 0;
    assert_eq!(
        refused(&scenario(Time::secs(10), 100_000_000_000, Some(p))),
        ""
    );
}

#[test]
fn the_hardware_fallback_takes_the_manifest_defaults() {
    let hw = Hardware {
        battery_uj: 7_000_000,
        reserve_ppm: 250_000,
        ..Hardware::default()
    };
    let p = PowerParams::from_hardware(&hw);
    assert_eq!(p.payload_margin_ppm, DEFAULT_MARGIN_PPM);
    assert_eq!(p.bus_margin_ppm, DEFAULT_MARGIN_PPM);
    assert_eq!(p.dwell, DEFAULT_DWELL);
    assert_eq!(p.dwell, Dur::secs(60));
    assert_eq!(p.payload_reserve_ppm, 250_000);
    assert_eq!(p.bus_reserve_ppm, 0);
    // A hardware reserve near full charge keeps reserve plus margin within capacity.
    let high = PowerParams::from_hardware(&Hardware {
        reserve_ppm: 980_000,
        ..hw
    });
    assert_eq!(high.payload_margin_ppm, 20_000);
}

/// Shed and restored latch records of X, in order.
fn latch(e: &Engine) -> (Vec<Time>, Vec<Time>) {
    (
        times(e, RecordKind::PayloadShed, X),
        times(e, RecordKind::PayloadRestored, X),
    )
}

/// Each restore follows its shed by at least `hold`, and no shed falls in a restore's instant.
fn assert_no_chatter(shed: &[Time], restored: &[Time], hold: Dur) {
    assert!(shed.len() >= 2, "{shed:?}");
    assert!(restored.len() + 1 >= shed.len() && restored.len() <= shed.len());
    for (s, r) in shed.iter().zip(restored) {
        assert!(*r >= *s + hold, "shed {s:?} restored {r:?}");
    }
    for (r, s) in restored.iter().zip(&shed[1..]) {
        assert!(s > r, "re-entered in the instant it left: {r:?}");
    }
}

/// The fallback store (no energy spec) with the old zero margin and dwell would leave its
/// reserve and enter it again every microsecond. With the defaults it cycles at the pace of its
/// dwell: shed at 20 %, back after 60 s of charging, drained again in under a minute.
#[test]
fn the_fallback_store_does_not_chatter() {
    let sc = scenario(Time::secs(600), 100_000_000_000, None);
    let e = run_with(&sc, |_| run_local());
    let (shed, restored) = latch(&e);
    assert_no_chatter(&shed, &restored, DEFAULT_DWELL);
    assert!(shed.len() <= 6, "{shed:?}");
    let p = e.power(X).unwrap();
    assert_eq!((p.late, p.acc.closing()), (0, p.stored));
}

/// No margin, a one-second dwell: the dwell alone holds the latch.
#[test]
fn a_dwell_alone_holds_the_latch() {
    let base = scenario(Time::secs(60), 1_000_000_000, None);
    let mut p = params(&base);
    p.payload_margin_ppm = 0;
    p.dwell = Dur::secs(1);
    let sc = scenario(Time::secs(60), 1_000_000_000, Some(p));
    let e = run_with(&sc, |_| run_local());
    let (shed, restored) = latch(&e);
    assert_no_chatter(&shed, &restored, Dur::secs(1));
    assert!(shed.len() <= 40, "{}", shed.len());
    let p = e.power(X).unwrap();
    assert_eq!((p.late, p.acc.closing()), (0, p.stored));
}

/// A one-ppm margin on a 100 J store is 100 µJ, less than one microsecond of the 1.1 kW drain
/// with the payload restored. The exit level is raised to one microsecond of that drain above
/// the reserve, so the latch cycles every few microseconds but never leaves and re-enters in
/// one instant, and no crossing is found late.
#[test]
fn a_latch_never_leaves_and_reenters_in_one_instant() {
    let base = scenario(Time(3_000), 100_000_000, None);
    let mut p = params(&base);
    p.initial_uj = 21_000_000;
    p.payload_margin_ppm = 1;
    p.dwell = Dur::ZERO;
    let sc = scenario(Time(3_000), 100_000_000, Some(p));
    let e = run_with(&sc, |_| run_local());
    let (shed, restored) = latch(&e);
    assert!(shed.len() > 50, "{}", shed.len());
    assert_no_chatter(&shed, &restored, Dur(1));
    let p = e.power(X).unwrap();
    assert_eq!((p.late, p.acc.closing()), (0, p.stored));
}
