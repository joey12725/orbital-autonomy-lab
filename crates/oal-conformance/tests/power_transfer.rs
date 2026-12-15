//! A reserve crossing halfway through a transfer, with a hand-computed ledger.
//!
//! X (asset 1) holds one job and offers it to P (asset 2); P has a single terminal and runs a
//! job of its own. G is a ground station. X's input is 20 MB at 1 MB/s. P's own result (1 MB)
//! is ready at 5 s and queued for G, but P's only terminal is held by the X-P link, so the P-G
//! link waits.
//!
//! X is in eclipse from 0 to 20 s with a 10 kJ store (all values synthetic). It starts at
//! 3.2 kJ and draws its 100 W bus plus 20 W of radio while transmitting, so it reaches its
//! 20 % reserve (2 kJ) after 1.2 kJ / 120 W = 10 s exactly, halfway through the transfer:
//!
//! - payload shed at 10 s; with its payload off X still draws 120 W against no sunlight, so
//!   its bulk sends pause. The pause holds bulk only: the radio is not restricted, X keeps the
//!   X-P link and its terminals, and P-G keeps waiting for P's single terminal;
//! - the transfer is interrupted with 10 MB sent and, under `resume = true`, keeps them;
//! - sunlight returns at 20 s with X at 2 kJ - 100 W × 10 s = 1 kJ. 1 kW of array covers the
//!   100 W bus with the payload off, so the pause ends at sunrise and the input resumes with
//!   10 MB left, finishing at 30 s (or restarts with 20 MB and finishes at 40 s under
//!   `resume = false`);
//! - while transmitting the store gains 1 kW - 120 W = 880 W and reaches the 25 % exit level
//!   (2.5 kJ) after 1.5 kJ / 880 W = 1.704 545 45 s, rounded up to 21.704 546 s (480 µJ
//!   above the level); after the 1 s dwell, 880 J later, the payload latch clears at
//!   22.704 546 s with 3 380 000 480 µJ stored;
//! - P-G never gets P's terminal before it closes at 40 s, so P's result does not go.
//! - X then fills to its 10 kJ capacity and spills. Over 70 s it generates 1 kW × 50 s = 50 kJ
//!   and consumes 100 W × 70 s + 20 W × 20 s = 7.4 kJ, so it spills
//!   3.2 + 50 - 7.4 - 10 = 35.8 kJ.

mod power_common;

use oal_contract::{AssetId, Dur, Time};
use oal_core::fixture::Builder;
use oal_core::{Constraint, NodeEnergy};
use oal_core::{
    Outcome, PowerParams, RecordKind, Scenario, ScriptedEclipses, ServiceRate, Subject, Treatments,
};
use power_common::{of, offer, run_local, run_with};

const X: AssetId = AssetId(1);
const P: AssetId = AssetId(2);
const G: AssetId = AssetId(0xF000_0000);

fn scenario(resume: bool) -> Scenario {
    let h = Time::secs(70);
    let mut b = Builder::new("reserve-mid-transfer", h);
    b.compute(1, "X", 60, 1, 4)
        .compute(2, "P", 5, 1, 1)
        .ground(0xF000_0000, "G", 4);
    b.link(1, 2, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(
        2,
        0xF000_0000,
        1_000_000,
        Dur::ZERO,
        &[(Time::ZERO, Time::secs(40))],
    );
    b.forecast(2, 0xF000_0000, Time::ZERO, Time::secs(40), 1_000_000);
    b.job(1, 1, Time::ZERO, h, 20_000_000, 1_000_000);
    b.job(2, 2, Time::ZERO, h, 1_000_000, 1_000_000);
    let mut sc = b.build();
    sc.protocol.resume = resume;
    sc.nodes[1].service = ServiceRate::secs_per_job(5);
    let x = &mut sc.nodes[0].hardware;
    x.solar_mw = 1_000_000;
    x.battery_uj = 10_000_000_000;
    x.bus_mw = 100_000;
    x.radio_mw = 20_000;
    x.payload_mw = 500_000;
    x.reserve_ppm = 200_000;
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Unconstrained,
    };
    let mut params = PowerParams::from_hardware(&sc.nodes[0].hardware);
    params.initial_uj = 3_200_000_000;
    params.payload_margin_ppm = 50_000;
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

fn run(resume: bool) -> oal_core::Engine {
    run_with(&scenario(resume), |n| {
        if n.asset == X {
            offer()
        } else {
            run_local()
        }
    })
}

/// The records this story is about, as `(time µs, kind, actor, peer, bytes, outcome)`.
fn story(e: &oal_core::Engine) -> Vec<(i64, RecordKind, Option<AssetId>, u64, Outcome)> {
    use RecordKind::*;
    e.ledger()
        .records()
        .iter()
        .filter(|r| {
            matches!(
                r.kind,
                PayloadShed
                    | BulkPaused
                    | BulkResumed
                    | RadioRestricted
                    | RadioRestored
                    | PayloadRestored
                    | TxStarted
                    | TxInterrupted
                    | TerminalsReleased
                    | TerminalsAllocated
                    | GroundReceived
                    | IlluminationChanged
            ) || (r.kind == TxFinished
                && matches!(r.subject, Subject::Message { class, .. }
                    if class == oal_core::message::Class::Bulk))
        })
        .map(|r| (r.time.0, r.kind, r.actor, r.bytes, r.outcome))
        .collect()
}

/// A payload shed pauses bulk sends only: the radio stays unrestricted, the link and its
/// terminals stay up, and the pause ends as soon as sunlight covers the payload-off load.
#[test]
fn reserve_crossing_mid_transfer_pauses_bulk_and_keeps_the_link() {
    use RecordKind::*;
    let e = run(true);
    let s = 1_000_000i64;
    let restore = 22_704_546i64;
    let want = vec![
        // Both links open at 0: X-P takes P's terminal, P-G waits.
        (0, TerminalsAllocated, None, 0, Outcome::Ok),
        (0, TxStarted, Some(X), 20_000_000, Outcome::Ok),
        // P's own result is queued for G at 5 s and cannot start.
        (10 * s, PayloadShed, Some(X), 2_000_000_000, Outcome::Ok),
        (10 * s, BulkPaused, Some(X), 2_000_000_000, Outcome::Ok),
        (10 * s, TxInterrupted, Some(X), 10_000_000, Outcome::Kept),
        (20 * s, IlluminationChanged, Some(X), 1_000_000, Outcome::Ok),
        (20 * s, BulkResumed, Some(X), 1_000_000_000, Outcome::Ok),
        (20 * s, TxStarted, Some(X), 10_000_000, Outcome::Ok),
        (
            restore,
            PayloadRestored,
            Some(X),
            3_380_000_480,
            Outcome::Ok,
        ),
        (30 * s, TxFinished, Some(X), 20_000_000, Outcome::Ok),
        // X-P's window closes at the horizon.
        (70 * s, TerminalsReleased, None, 0, Outcome::Ok),
    ];
    let got = story(&e);
    assert_eq!(got, want);
    // The pause names the shed as its cause chain's root, and the resume names the pause.
    let paused = of(&e, BulkPaused, X)[0].seq;
    assert_eq!(of(&e, BulkResumed, X)[0].cause, Some(paused));
    // Bytes: 10 MB went out before the interruption and were kept; 10 MB after.
    let bal = e.byte_balance();
    assert!(bal.holds() && bal.dropped == 0, "{bal:?}");
    // The energy accounts, exact in microjoules.
    let p = e.power(X).unwrap();
    let uj = |x: i128| p.to_uj(x);
    assert_eq!(uj(p.acc.initial), 3_200_000_000);
    assert_eq!(uj(p.acc.generated), 50_000_000_000);
    assert_eq!(uj(p.acc.demanded), 7_400_000_000);
    assert_eq!(uj(p.acc.spilled), 35_800_000_000);
    assert_eq!((p.acc.losses, p.acc.unserved), (0, 0));
    assert_eq!(p.acc.closing(), p.stored);
    assert_eq!(p.stored_uj(), 10_000_000_000);
    assert_eq!(p.late, 0);
    // X's link to P never went down and no terminal was released; bus-safe never engaged.
    for k in [LinkDown, TerminalsReleased, RadioRestricted, BusSafeEntered] {
        assert!(
            e.ledger().of_kind(k).all(|r| r.time >= Time::secs(40)),
            "{k:?} before P-G closes"
        );
    }
    let down: Vec<_> = e
        .ledger()
        .of_kind(LinkDown)
        .filter(|r| r.subject == Subject::Link(X, P))
        .map(|r| r.time)
        .collect();
    assert_eq!(
        down,
        vec![Time::secs(70)],
        "X-P goes down only when its window closes"
    );
    // P's result never got a terminal: no credit for it.
    assert_eq!(of(&e, GroundReceived, G).len(), 0);
    assert!(of(&e, TxStarted, P).is_empty());
}

#[test]
fn without_resume_the_interrupted_input_restarts() {
    use RecordKind::*;
    let e = run(false);
    let s = 1_000_000i64;
    let story = story(&e);
    assert!(story.contains(&(
        10 * s,
        TxInterrupted,
        Some(X),
        10_000_000,
        Outcome::Restarted
    )));
    assert!(story.contains(&(20 * s, TxStarted, Some(X), 20_000_000, Outcome::Ok)));
    assert!(story.contains(&(40 * s, TxFinished, Some(X), 20_000_000, Outcome::Ok)));
    let bal = e.byte_balance();
    assert!(bal.holds());
    assert_eq!(bal.dropped, 10_000_000, "the partial bytes are dropped");
}
