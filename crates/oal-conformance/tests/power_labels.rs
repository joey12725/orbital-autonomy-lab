//! Reserve labels and the derating split (docs/amendments.md
//! entry 9). A node crossed its reserve only when an energy-reserve latch engaged
//! (`PayloadShed`, `BusSafeEntered`); a compute scale of zero from a thermal trip or a throttle
//! fault is not a crossing. The diagnostics split time below nominal speed into time at an
//! energy reserve (`reserve_s`), time thermally throttled (`thermal_throttle_s`) and other
//! derating (`derate_s`), and count bus-safe entries apart from payload sheds.
//!
//! Node E (asset 1, all values synthetic) runs one 60 s job under modelled power: 10 kW bus,
//! 136 kW payload, 200 kW of solar, a 100 Wh store. The three cases are a thermal trip, a
//! zero-throttle fault and a genuine payload shed in eclipse.

mod power_common;

use oal_contract::{AssetId, Dur, Time};
use oal_core::fixture::Builder;
use oal_core::{
    Constraint, Engine, FaultEffect, FaultSpec, NodeEnergy, PowerParams, RecordKind, Scenario,
    ScriptedEclipses, ThermalParams, Treatments,
};
use oal_eval::diagnostics::{diagnose, Diagnostics, Observed};
use oal_eval::labels::reserve_crossed;
use power_common::{run_local, run_with, times};

const E: AssetId = AssetId(1);
const H: i64 = 400;

fn base() -> Scenario {
    let h = Time::secs(H);
    let mut b = Builder::new("labels", h);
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
    sc.scoring = oal_core::Scoring {
        cut_start: Time::ZERO,
        cut_end: h,
        island: vec![E],
    };
    sc
}

fn diag(e: &Engine) -> Diagnostics {
    diagnose(e, &Observed::default())
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

/// Heat at 90 % of the payload during the throttle still drives the store past its 345 K trip
/// limit: the trip zeroes the scale, with a full battery in sunlight.
#[test]
fn a_thermal_trip_is_not_a_reserve_crossing() {
    let mut sc = base();
    sc.treatments.thermal = Constraint::Modelled;
    sc.energy.nodes.push(NodeEnergy {
        asset: E,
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
    let e = run_with(&sc, |_| run_local());
    assert!(!times(&e, RecordKind::ThermalTripped, E).is_empty());
    assert!(times(&e, RecordKind::PayloadShed, E).is_empty());
    assert!(reserve_crossed(&e).is_empty());
    let d = diag(&e);
    assert_eq!((d.reserve_crossings, d.bus_safe_entries), (0, 0));
    assert_eq!(d.reserve_s, 0.0);
    assert!(d.thermal_throttle_s > 0.0);
    // Every span below nominal speed is under a thermal latch: none is other derating.
    assert!(d.throttle_s > 0.0);
    assert_eq!(d.derate_s, 0.0);
}

/// A throttle fault sets the scale to zero at 10 s and nothing restores it.
#[test]
fn a_zero_throttle_fault_is_not_a_reserve_crossing() {
    let mut sc = base();
    sc.private.faults.push(FaultSpec {
        at: Time::secs(10),
        node: E,
        effect: FaultEffect::Throttle { ppm: 0 },
    });
    let e = run_with(&sc, |_| run_local());
    assert!(times(&e, RecordKind::PayloadShed, E).is_empty());
    assert!(reserve_crossed(&e).is_empty());
    let d = diag(&e);
    assert_eq!((d.reserve_crossings, d.bus_safe_entries), (0, 0));
    assert_eq!((d.reserve_s, d.thermal_throttle_s), (0.0, 0.0));
    assert!(close(d.derate_s, (H - 10) as f64), "{}", d.derate_s);
    assert!(close(d.throttle_s, d.derate_s));
}

/// E's store starts at 21 % in eclipse and reaches its 20 % reserve at 24.66 s; sunlight from
/// 150 s lifts it 1 % above the reserve and, with no dwell, the payload returns.
#[test]
fn a_payload_shed_is_a_reserve_crossing_and_its_time_is_reserve_time() {
    let mut sc = base();
    let mut p = PowerParams::from_hardware(&sc.nodes[0].hardware);
    p.initial_uj = 75_600_000_000;
    p.payload_margin_ppm = 10_000;
    p.dwell = Dur::ZERO;
    sc.energy.nodes.push(NodeEnergy {
        asset: E,
        power: Some(p),
        thermal: None,
    });
    let mut ecl = ScriptedEclipses::default();
    ecl.add(&[E], Time::ZERO, Time::secs(150));
    sc.energy.illumination = oal_core::energy::schedule(&ecl, &[E], sc.horizon);
    let e = run_with(&sc, |_| run_local());
    let shed = times(&e, RecordKind::PayloadShed, E);
    let back = times(&e, RecordKind::PayloadRestored, E);
    assert_eq!((shed.len(), back.len()), (1, 1));
    assert!(back[0] > Time::secs(150));
    assert_eq!(reserve_crossed(&e), [E].into());
    let d = diag(&e);
    assert_eq!((d.reserve_crossings, d.bus_safe_entries), (1, 0));
    let held = back[0].saturating_since(shed[0]).0 as f64 / 1e6;
    assert!(close(d.reserve_s, held), "{} {held}", d.reserve_s);
    assert_eq!((d.derate_s, d.thermal_throttle_s), (0.0, 0.0));
    assert!(close(d.throttle_s, d.reserve_s));
}

/// Mission reserve spans over the island node, seconds, to the end of the run.
fn mission_reserve_s(e: &Engine, sc: &Scenario) -> f64 {
    let spans = oal_eval::mission::reserve_spans(e.ledger().records());
    let end = e.now().max(sc.horizon);
    spans
        .get(&E)
        .map_or(0.0, |v| oal_eval::mission::span_seconds(v, Time::ZERO, end, end))
}

/// The mission study's reserve time (`oal_eval::mission::reserve_spans`) is the diagnostics'
/// `reserve_s`. A discharge cap at level 1 holds the payload off without any `PayloadShed`:
/// E's full store is capped at 50 kW of discharge, so in eclipse (0-20 s) the 146 kW demand
/// does not fit and the cap sheds the payload; sunlight lifts it. The 10 kW bus alone drains
/// the 100 Wh store for 20 s without reaching the payload reserve. That is reserve time, which
/// a window from `PayloadShed` to `PayloadRestored` alone would miss.
#[test]
fn mission_reserve_time_counts_the_discharge_cap_as_the_diagnostics_do() {
    let mut sc = base();
    let mut p = PowerParams::from_hardware(&sc.nodes[0].hardware);
    p.discharge_cap_mw = 50_000_000;
    sc.energy.nodes.push(NodeEnergy {
        asset: E,
        power: Some(p),
        thermal: None,
    });
    let mut ecl = ScriptedEclipses::default();
    ecl.add(&[E], Time::ZERO, Time::secs(20));
    sc.energy.illumination = oal_core::energy::schedule(&ecl, &[E], sc.horizon);
    let e = run_with(&sc, |_| run_local());
    assert!(times(&e, RecordKind::PayloadShed, E).is_empty());
    let capped: Vec<(Time, u64)> = e
        .ledger()
        .of_kind(RecordKind::DischargeCapped)
        .map(|r| (r.time, r.bytes))
        .collect();
    assert_eq!(capped.first(), Some(&(Time::ZERO, 1)), "{capped:?}");
    assert_eq!(capped.last().map(|c| c.1), Some(0), "{capped:?}");
    let d = diag(&e);
    assert_eq!((d.reserve_crossings, d.bus_safe_entries), (0, 0));
    assert!(d.reserve_s >= 20.0 - 1e-6, "{}", d.reserve_s);
    let m = mission_reserve_s(&e, &sc);
    assert!(close(m, d.reserve_s), "{m} {}", d.reserve_s);
}

/// Bus safe counts too: a store that starts below its bus reserve is in bus safe (and shed) at
/// time zero; the mission spans start there and agree with `reserve_s`.
#[test]
fn mission_reserve_time_counts_bus_safe_as_the_diagnostics_do() {
    let mut sc = base();
    sc.nodes[0].hardware.solar_mw = 400_000_000;
    let mut p = PowerParams::from_hardware(&sc.nodes[0].hardware);
    p.initial_uj = 18_000_000_000;
    p.bus_reserve_ppm = 100_000;
    p.bus_margin_ppm = 50_000;
    p.payload_margin_ppm = 10_000;
    p.dwell = Dur::secs(2);
    sc.energy.nodes.push(NodeEnergy {
        asset: E,
        power: Some(p),
        thermal: None,
    });
    let e = run_with(&sc, |_| run_local());
    assert_eq!(times(&e, RecordKind::BusSafeEntered, E), vec![Time::ZERO]);
    let cleared = times(&e, RecordKind::BusSafeCleared, E);
    assert_eq!(cleared.len(), 1);
    let d = diag(&e);
    assert_eq!(d.bus_safe_entries, 1);
    let m = mission_reserve_s(&e, &sc);
    assert!(close(m, d.reserve_s), "{m} {}", d.reserve_s);
    assert!(m >= cleared[0].0 as f64 / 1e6);
}
