//! The protective latches are engine code: they hold the reserves with the policy worker
//! disabled, and against a policy that insists on running.

mod power_common;

use oal_contract::{AssetId, Dur, Time};
use oal_core::fixture::Builder;
use oal_core::{
    Constraint, Engine, NodeEnergy, Outcome, PowerParams, RecordKind, Subject, Treatments,
};
use power_common::{disabled, manifest, run_local, run_with, times};

const E: AssetId = AssetId(7);

fn latch_records(e: &Engine) -> Vec<(Time, RecordKind, u64)> {
    use RecordKind::*;
    e.ledger()
        .records()
        .iter()
        .filter(|r| {
            matches!(
                r.kind,
                PayloadShed | PayloadRestored | BulkPaused | RadioRestricted | RadioRestored
            )
        })
        .map(|r| (r.time, r.kind, r.bytes))
        .collect()
}

/// `eclipse-reserve.toml`: parent asset 7 sheds at its reserve in a 30-minute eclipse. With
/// the policy disabled every decision falls back to `run_local`; the shed happens at the same
/// microsecond as with a working policy, and the payload draws nothing until the latch clears.
#[test]
fn reserves_hold_with_the_policy_disabled() {
    let sc = manifest("eclipse-reserve.toml", &[]);
    let working = run_with(&sc, |_| run_local());
    let off = run_with(&sc, |_| disabled());
    assert!(off.stats().fallbacks > 0);
    assert!(off
        .ledger()
        .of_kind(RecordKind::DecisionApplied)
        .all(|r| matches!(r.outcome, Outcome::Fallback(..))));
    assert!(working
        .ledger()
        .of_kind(RecordKind::DecisionApplied)
        .all(|r| matches!(r.outcome, Outcome::Applied(..))));
    let l = latch_records(&off);
    assert_eq!(l, latch_records(&working));
    assert!(!l.is_empty());
    // The payload drew power only before the shed and after the restore: the demanded energy
    // is the bus for the whole run plus the payload for exactly those spans.
    let shed = times(&off, RecordKind::PayloadShed, E)[0].0 as i128;
    let back = times(&off, RecordKind::PayloadRestored, E)[0].0 as i128;
    let hw = &sc.node(E).unwrap().hardware;
    let h = sc.horizon.0 as i128;
    let p = off.power(E).unwrap();
    let want_nj = hw.bus_mw as i128 * h + hw.payload_mw as i128 * (shed + (h - back));
    assert_eq!(p.acc.demanded, want_nj * p.bus_unit());
    assert_eq!(p.acc.closing(), p.stored);
    assert_eq!(p.late, 0);
}

/// Against a policy that always runs locally, the latch still sheds: the policy never sees the
/// payload cell and cannot write it.
#[test]
fn a_policy_cannot_override_the_shed() {
    let sc = manifest("eclipse-reserve.toml", &["policy.fallback=defer".into()]);
    let e = run_with(&sc, |_| run_local());
    let shed = times(&e, RecordKind::PayloadShed, E);
    assert_eq!(shed.len(), 1);
    let scale: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ScaleChanged)
        .map(|r| (r.time, r.bytes))
        .collect();
    assert_eq!(scale[0], (shed[0], 0));
}

/// A store that starts below its bus reserve enters bus-safe at time zero. The radio keeps
/// only its command path: the ground link allocates, the inter-satellite link waits. With
/// sunlight the store recovers, bus-safe clears after its dwell and the peer link allocates.
#[test]
fn bus_safe_keeps_only_the_command_path() {
    let (x, p, g) = (1u32, 2u32, 0xF000_0000u32);
    let h = Time::secs(100);
    let mut b = Builder::new("bus-safe", h);
    b.compute(x, "X", 60, 1, 4)
        .compute(p, "P", 60, 1, 4)
        .ground(g, "G", 4);
    b.link(x, p, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(x, g, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.forecast(x, g, Time::ZERO, h, 1_000_000);
    let mut sc = b.build();
    let hw = &mut sc.nodes[0].hardware;
    hw.solar_mw = 1_000_000;
    hw.battery_uj = 10_000_000_000;
    hw.bus_mw = 100_000;
    hw.radio_mw = 20_000;
    hw.reserve_ppm = 200_000;
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    let mut params = PowerParams::from_hardware(&sc.nodes[0].hardware);
    params.initial_uj = 500_000_000;
    params.bus_reserve_ppm = 100_000;
    params.bus_margin_ppm = 50_000;
    params.dwell = Dur::secs(2);
    sc.energy.nodes.push(NodeEnergy {
        asset: AssetId(x),
        power: Some(params),
        thermal: None,
    });
    let e = run_with(&sc, |_| run_local());
    let xa = AssetId(x);
    let t = |k| times(&e, k, xa);
    assert_eq!(t(RecordKind::BusSafeEntered), vec![Time::ZERO]);
    assert_eq!(t(RecordKind::PayloadShed), vec![Time::ZERO]);
    // Net positive with the payload off: bulk is not paused, the radio is restricted by the
    // bus latch alone.
    assert_eq!(t(RecordKind::BulkPaused), vec![]);
    assert_eq!(t(RecordKind::RadioRestricted), vec![Time::ZERO]);
    // 0.5 kJ to the 1.5 kJ exit level at 900 W is 1.111 111 2 s (rounded up), then 2 s dwell.
    let clear = Time(1_111_112 + 2_000_000);
    assert_eq!(t(RecordKind::BusSafeCleared), vec![clear]);
    assert_eq!(t(RecordKind::RadioRestored), vec![clear]);
    let allocated: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::TerminalsAllocated)
        .map(|r| (r.time, r.subject))
        .collect();
    assert_eq!(
        allocated,
        vec![
            (Time::ZERO, Subject::Link(xa, AssetId(g))),
            (clear, Subject::Link(xa, AssetId(p))),
        ]
    );
    assert_eq!(e.power(xa).unwrap().late, 0);
}
