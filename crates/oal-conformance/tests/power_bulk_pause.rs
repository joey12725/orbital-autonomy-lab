//! A payload shed pauses bulk sends only while the node is net-negative with its payload off
//!. The pause keeps every link, its terminals and
//! its control traffic, is re-evaluated at every settle of the node, and ends as soon as supply
//! covers the payload-off load; restricting the radio stays with bus safe and the discharge
//! cap.
//!
//! X (asset 1) and P (asset 2) share a link open for the whole run (all values synthetic). X is
//! in eclipse from 0 to 20 s with a 10 kJ store at 3.2 kJ, a 100 W bus, a 20 W payload and a
//! 20 W radio; it reaches its 20 % reserve at 10 s while running its first job. A second job
//! arrives at 12 s, while X is shed, and X offers it to P: the offer is control traffic, the
//! input bulk. Sunlight returns at 20 s: 1 kW covers X's payload-off load.

mod power_common;

use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::message::Class;
use oal_core::{
    Constraint, Engine, NodeEnergy, PowerParams, RecordKind, Scenario, ScriptedEclipses, Subject,
    Treatments,
};
use power_common::{pick, run_local, run_with, times};

const X: AssetId = AssetId(1);
const P: AssetId = AssetId(2);

fn scenario() -> Scenario {
    let h = Time::secs(40);
    let mut b = Builder::new("bulk-pause", h);
    b.compute(1, "X", 60, 1, 4).compute(2, "P", 5, 4, 4);
    b.link(1, 2, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.job(1, 1, Time::ZERO, h, 1_000_000, 1_000_000);
    b.job(2, 1, Time::secs(12), h, 1_000_000, 1_000_000);
    let mut sc = b.build();
    let x = &mut sc.nodes[0].hardware;
    x.solar_mw = 1_000_000;
    x.battery_uj = 10_000_000_000;
    x.bus_mw = 100_000;
    x.radio_mw = 20_000;
    x.payload_mw = 20_000;
    x.reserve_ppm = 200_000;
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    let mut params = PowerParams::from_hardware(&sc.nodes[0].hardware);
    params.initial_uj = 3_200_000_000;
    params.dwell = Dur::secs(1);
    sc.energy.nodes.push(NodeEnergy {
        asset: X,
        power: Some(params),
        thermal: None,
    });
    let mut ecl = ScriptedEclipses::default();
    ecl.add(&[X], Time::ZERO, Time::secs(20));
    sc.energy.illumination = oal_core::energy::schedule(&ecl, &[X], h);
    sc
}

/// X offers when an offer is on the menu, else runs here; P runs everything here.
fn run(sc: &Scenario) -> Engine {
    run_with(sc, |n| {
        if n.asset == X {
            Box::new(oal_conformance::FnPolicy(|r: &LocalRecord| {
                let o = pick(r, |a| matches!(a, Action::Offer { .. }));
                if o == Choice::abstain() {
                    pick(r, |a| *a == Action::RunLocal)
                } else {
                    o
                }
            }))
        } else {
            run_local()
        }
    })
}

fn sent_by_x(e: &Engine, kind: RecordKind, class: Class) -> Vec<Time> {
    e.ledger()
        .of_kind(kind)
        .filter(|r| {
            matches!(r.subject, Subject::Message { class: c, sender, .. }
                if c == class && sender == X)
        })
        .map(|r| r.time)
        .collect()
}

#[test]
fn a_payload_shed_pauses_bulk_only_and_resumes_when_supply_covers_the_load() {
    let e = run(&scenario());
    let t = |k| times(&e, k, X);
    let shed = t(RecordKind::PayloadShed);
    assert_eq!(shed, vec![Time::secs(10)]);
    let sunrise = Time::secs(20);
    // The pause begins with the shed and ends at sunrise, net-positive with the payload off,
    // well before the payload latch clears.
    assert_eq!(t(RecordKind::BulkPaused), shed);
    assert_eq!(t(RecordKind::BulkResumed), vec![sunrise]);
    let restored = t(RecordKind::PayloadRestored);
    assert_eq!(restored.len(), 1);
    assert!(restored[0] > sunrise);
    // Nothing else changed on the radio: no restriction, no terminal released, the link up.
    for k in [
        RecordKind::BusSafeEntered,
        RecordKind::RadioRestricted,
        RecordKind::RadioRestored,
    ] {
        assert!(t(k).is_empty(), "{k:?}");
    }
    for k in [RecordKind::TerminalsReleased, RecordKind::LinkDown] {
        assert!(
            e.ledger()
                .of_kind(k)
                .all(|r| r.subject != Subject::Link(X, P) || r.time == Time::secs(40)),
            "{k:?} before the window closes"
        );
    }
    // Control traffic flowed during the pause: the offer of the job released at 12 s.
    let paused = |at: &Time| *at >= shed[0] && *at < sunrise;
    assert!(sent_by_x(&e, RecordKind::TxFinished, Class::Control)
        .iter()
        .any(paused));
    // No bulk transmission from X started while paused; the input went at sunrise.
    let bulk = sent_by_x(&e, RecordKind::TxStarted, Class::Bulk);
    assert!(!bulk.iter().any(paused), "{bulk:?}");
    assert!(bulk.contains(&sunrise), "{bulk:?}");
    let p = e.power(X).unwrap();
    assert_eq!((p.late, p.acc.closing()), (0, p.stored));
}

/// Supply between the bus and the bus plus the radio: sending, X is net-negative with its
/// payload off; holding its bulk back, it would be net-positive. While paused the radio counts
/// one transmission for every direction with bulk waiting, so holding the input of job 2 back
/// cannot lift the pause by itself, and the sunrise cannot resume the input only to pause it
/// again in the same instant: one pause, no resume, no bulk from X after the shed.
#[test]
fn holding_bulk_back_cannot_lift_the_pause_by_itself() {
    let mut sc = scenario();
    sc.nodes[0].hardware.solar_mw = 110_000;
    let e = run(&sc);
    let t = |k| times(&e, k, X);
    let shed = t(RecordKind::PayloadShed);
    assert_eq!(shed, vec![Time::secs(10)]);
    assert_eq!(t(RecordKind::BulkPaused), shed);
    assert!(t(RecordKind::BulkResumed).is_empty());
    assert!(t(RecordKind::PayloadRestored).is_empty());
    // The offer went out as control traffic and the input waits in its queue.
    assert!(sent_by_x(&e, RecordKind::TxFinished, Class::Control)
        .iter()
        .any(|at| *at > shed[0]));
    let bulk = sent_by_x(&e, RecordKind::TxStarted, Class::Bulk);
    assert!(bulk.iter().all(|at| *at < shed[0]), "{bulk:?}");
    assert!(sent_by_x(&e, RecordKind::TxInterrupted, Class::Bulk).is_empty());
    for k in [RecordKind::RadioRestricted, RecordKind::BusSafeEntered] {
        assert!(t(k).is_empty(), "{k:?}");
    }
    let p = e.power(X).unwrap();
    assert_eq!((p.late, p.acc.closing()), (0, p.stored));
}
