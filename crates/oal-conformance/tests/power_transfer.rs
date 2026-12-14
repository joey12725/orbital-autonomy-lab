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
//!   bulk transmit pauses and the radio is restricted;
//! - the transfer is interrupted with 10 MB sent and, under `resume = true`, keeps them;
//! - X releases the X-P terminals; P-G allocates at once and P's result goes out from 10 s to
//!   11 s and reaches G at 11 s;
//! - sunlight returns at 20 s with X at 2 kJ - 100 W × 10 s = 1 kJ. At 1 kW of array and
//!   100 W of bus the store gains 900 W and reaches the 25 % exit level (2.5 kJ) after
//!   1.5 kJ / 900 W = 1.666 666 67 s, rounded up to 21.666 667 s (0.33 µs late, so 300 µJ
//!   above the level); after the 1 s dwell, 900 J later, the payload latch clears at
//!   22.666 667 s with 3 400 000 300 µJ stored;
//! - X-P waits for P's terminal until the P-G window closes at 40 s, then the input resumes
//!   with 10 MB left and finishes at 50 s (or restarts with 20 MB and finishes at 60 s under
//!   `resume = false`).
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

#[test]
fn reserve_crossing_mid_transfer_keeps_bytes_and_frees_the_terminal() {
    use RecordKind::*;
    let e = run(true);
    let s = 1_000_000i64;
    let restore = 22_666_667i64;
    let want = vec![
        // Both links open at 0: X-P takes P's terminal, P-G waits.
        (0, TerminalsAllocated, None, 0, Outcome::Ok),
        (0, TxStarted, Some(X), 20_000_000, Outcome::Ok),
        // P's own result is queued for G at 5 s and cannot start.
        (10 * s, PayloadShed, Some(X), 2_000_000_000, Outcome::Ok),
        (10 * s, BulkPaused, Some(X), 2_000_000_000, Outcome::Ok),
        (10 * s, RadioRestricted, Some(X), 2_000_000_000, Outcome::Ok),
        (10 * s, TxInterrupted, Some(X), 10_000_000, Outcome::Kept),
        (10 * s, TerminalsReleased, None, 0, Outcome::Ok),
        (10 * s, TerminalsAllocated, None, 0, Outcome::Ok),
        (10 * s, TxStarted, Some(P), 1_000_000, Outcome::Ok),
        (11 * s, TxFinished, Some(P), 1_000_000, Outcome::Ok),
        (
            11 * s,
            GroundReceived,
            Some(G),
            1_000_000,
            Outcome::Credited,
        ),
        (20 * s, IlluminationChanged, Some(X), 1_000_000, Outcome::Ok),
        (
            restore,
            PayloadRestored,
            Some(X),
            3_400_000_300,
            Outcome::Ok,
        ),
        (restore, RadioRestored, Some(X), 3_400_000_300, Outcome::Ok),
        // P-G closes at 40 s and frees P's terminal; X-P allocates and resumes.
        (40 * s, TerminalsReleased, None, 0, Outcome::Ok),
        (40 * s, TerminalsAllocated, None, 0, Outcome::Ok),
        (40 * s, TxStarted, Some(X), 10_000_000, Outcome::Ok),
        (50 * s, TxFinished, Some(X), 20_000_000, Outcome::Ok),
    ];
    let got = story(&e);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "record {i} of the story");
    }
    assert!(got.len() >= want.len(), "{got:#?}");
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
    // X's link to P went down at the crossing, seen by both ends.
    let down: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::LinkDown)
        .map(|r| (r.time, r.subject))
        .collect();
    assert_eq!(down[0], (Time::secs(10), Subject::Link(X, P)));
    assert_eq!(of(&e, RecordKind::BusSafeEntered, X).len(), 0);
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
    assert!(story.contains(&(40 * s, TxStarted, Some(X), 20_000_000, Outcome::Ok)));
    assert!(story.contains(&(60 * s, TxFinished, Some(X), 20_000_000, Outcome::Ok)));
    let bal = e.byte_balance();
    assert!(bal.holds());
    assert_eq!(bal.dropped, 10_000_000, "the partial bytes are dropped");
}
