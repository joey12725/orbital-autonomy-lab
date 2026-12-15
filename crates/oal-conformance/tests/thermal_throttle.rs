//! A thermal throttle slows compute exactly, moves the completion past a contact close and
//! makes the job late; the late receipt traces back to the thermal record. The same lateness
//! caused by a power shed traces back to the power record instead.
//!
//! Node E (asset 1, all values synthetic): one worker at 60 s per job, 10 kW bus, 136 kW
//! payload, 80 kW of cooling against a 250 K sink with the hot limit at 330 K, so
//! `G = 80 kW / 80 K = 1 kW/K`; heat capacity 100 kJ/K, so `τ = 100 s`. It starts at 325 K.
//! At full load `T_inf = 250 + 146 = 396 K`, and the store reaches 330 K after
//! `100 s × ln(71 / 66) = 7.302 s`. Throttled to half speed the load is 78 kW and
//! `T_inf = 328 K`, between the recovery (320 K) and hot limits, so the throttle holds.
//! The 60 s job then has 52.698 s of full-speed work left and takes twice that at half speed.

mod power_common;

use oal_contract::{AssetId, Dur, Time};
use oal_core::fixture::Builder;
use oal_core::{
    Constraint, Engine, NodeEnergy, Outcome, PowerParams, RecordKind, Scenario, ScriptedEclipses,
    ThermalParams, Treatments,
};
use power_common::{run_local, run_with, times};

const E: AssetId = AssetId(1);
const G: AssetId = AssetId(0xF000_0000);

fn base(window_end: i64) -> Scenario {
    let h = Time::secs(400);
    let mut b = Builder::new("thermal-late", h);
    b.compute(1, "E", 60, 1, 4).ground(G.0, "G", 4);
    b.link(
        1,
        0xF000_0000,
        1_000_000,
        Dur::ZERO,
        &[
            (Time::ZERO, Time::secs(window_end)),
            (Time::secs(200), Time::secs(260)),
        ],
    );
    b.forecast(
        1,
        0xF000_0000,
        Time::ZERO,
        Time::secs(window_end),
        1_000_000,
    );
    b.forecast(1, 0xF000_0000, Time::secs(200), Time::secs(260), 1_000_000);
    b.job(1, 1, Time::ZERO, Time::secs(100), 1_000_000, 1_000_000);
    let mut sc = b.build();
    let hw = &mut sc.nodes[0].hardware;
    hw.bus_mw = 10_000_000;
    hw.payload_mw = 136_000_000;
    hw.cooling_mw = 80_000_000;
    hw.hot_limit_mk = 330_000;
    hw.solar_mw = 200_000_000;
    hw.battery_uj = 360_000_000_000;
    hw.reserve_ppm = 200_000;
    sc
}

fn thermal(window_end: i64) -> Scenario {
    let mut sc = base(window_end);
    sc.treatments = Treatments {
        power: Constraint::Unconstrained,
        thermal: Constraint::Modelled,
    };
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
            throttle_ppm: 500_000,
        }),
    });
    sc
}

/// Power instead of heat: E's 100 Wh store starts at 21 % and is in eclipse, so at 146 kW it
/// reaches its 20 % reserve after 1 % × 360 MJ / 146 kW = 24.66 s, sheds the payload and only
/// resumes in sunlight from 150 s.
fn power(window_end: i64) -> Scenario {
    let mut sc = base(window_end);
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    let mut p = PowerParams::from_hardware(&sc.nodes[0].hardware);
    p.initial_uj = 75_600_000_000;
    p.payload_margin_ppm = 10_000;
    // No dwell: the payload returns as soon as sunlight lifts the store 1 % above its reserve.
    p.dwell = Dur::ZERO;
    sc.energy.nodes.push(NodeEnergy {
        asset: E,
        power: Some(p),
        thermal: None,
    });
    let mut ecl = ScriptedEclipses::default();
    ecl.add(&[E], Time::ZERO, Time::secs(150));
    sc.energy.illumination = oal_core::energy::schedule(&ecl, &[E], sc.horizon);
    sc
}

fn run(sc: &Scenario) -> Engine {
    run_with(sc, |_| run_local())
}

fn ground_outcomes(e: &Engine) -> Vec<(Time, Outcome)> {
    e.ledger()
        .of_kind(RecordKind::GroundReceived)
        .map(|r| (r.time, r.outcome))
        .collect()
}

const POWER: [RecordKind; 3] = [
    RecordKind::PayloadShed,
    RecordKind::PayloadRestored,
    RecordKind::BusSafeEntered,
];
const HEAT: [RecordKind; 3] = [
    RecordKind::ThermalThrottled,
    RecordKind::ThermalRecovered,
    RecordKind::ThermalTripped,
];

/// Kinds on the cause chain of the first ground receipt.
fn cause_kinds(e: &Engine) -> Vec<RecordKind> {
    let r = e
        .ledger()
        .of_kind(RecordKind::GroundReceived)
        .next()
        .unwrap();
    e.ledger().causes(r.seq).iter().map(|c| c.kind).collect()
}

#[test]
fn throttle_slows_compute_exactly_and_invalidates_the_old_completion() {
    let e = run(&thermal(65));
    let th = times(&e, RecordKind::ThermalThrottled, E);
    assert_eq!(th.len(), 1);
    let t_h = th[0].0;
    // An oracle with a tolerance; the engine itself uses libm.
    let exact = 100.0 * (71.0f64 / 66.0).ln() * 1e6;
    assert!(
        t_h as f64 <= exact && exact - (t_h as f64) < 3.0,
        "{t_h} vs {exact}"
    );
    // Exact integer progress: 60 s of work, t_h of it at full speed, the rest at half speed.
    let done = times(&e, RecordKind::WorkFinished, E);
    assert_eq!(done, vec![Time(t_h + 2 * (60_000_000 - t_h))]);
    assert!(e.stats().stale >= 1, "the full-speed completion went stale");
    // The throttle holds until the job is done; with only the bus left the store cools.
    assert!(times(&e, RecordKind::ThermalRecovered, E)
        .iter()
        .all(|t| *t > done[0]));
    assert_eq!(times(&e, RecordKind::ThermalTripped, E), vec![]);
    // The scale change is caused by the throttle record.
    let sc = e
        .ledger()
        .of_kind(RecordKind::ScaleChanged)
        .find(|r| r.actor == Some(E))
        .unwrap();
    assert_eq!(
        e.ledger().get(sc.cause.unwrap()).unwrap().kind,
        RecordKind::ThermalThrottled
    );
    assert_eq!(sc.bytes, 500_000);
    assert_eq!(e.thermal(E).unwrap().late, 0);
}

#[test]
fn heat_balance_closes_within_tolerance() {
    let e = run(&thermal(65));
    let t = e.thermal(E).unwrap();
    let c = 100_000.0;
    let stored = c * (t.temp_k.0 - 325.0);
    let net = t.heat_in_j.0 - t.heat_out_j.0;
    // Tolerance: 10^-9 of the heat absorbed (measured difference is far smaller).
    assert!(
        (stored - net).abs() <= 1e-9 * t.heat_in_j.0,
        "{stored} vs {net}"
    );
    assert!(t.heat_in_j.0 > 1e7);
}

#[test]
fn thermal_lateness_is_attributed_to_heat() {
    // Without the throttle the result is on the air at 60 s and on the ground at 61 s.
    let mut cool = thermal(65);
    cool.treatments.thermal = Constraint::Unconstrained;
    assert_eq!(
        ground_outcomes(&run(&cool)),
        vec![(Time::secs(61), Outcome::Credited)]
    );
    // Throttled, the job finishes at 112.7 s, after the window closed at 65 s; the next window
    // opens at 200 s, after the 100 s deadline.
    let e = run(&thermal(65));
    assert_eq!(ground_outcomes(&e), vec![(Time::secs(201), Outcome::Late)]);
    let kinds = cause_kinds(&e);
    assert!(kinds.contains(&RecordKind::ThermalThrottled), "{kinds:?}");
    assert!(!kinds.iter().any(|k| POWER.contains(k)), "{kinds:?}");
}

#[test]
fn power_lateness_is_attributed_to_power() {
    let e = run(&power(65));
    let shed = times(&e, RecordKind::PayloadShed, E);
    // 1 % of 360 MJ over 146 kW, rounded down to the microsecond.
    assert_eq!(shed, vec![Time(3_600_000_000_000_000 / 146_000_000 / 1000)]);
    let outcomes = ground_outcomes(&e);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, Outcome::Late);
    // The completion was last moved by the restore, whose cause is the shed.
    let kinds = cause_kinds(&e);
    assert!(kinds.contains(&RecordKind::PayloadRestored), "{kinds:?}");
    assert!(kinds.contains(&RecordKind::PayloadShed), "{kinds:?}");
    assert!(!kinds.iter().any(|k| HEAT.contains(k)), "{kinds:?}");
    assert_eq!(e.power(E).unwrap().late, 0);
}
