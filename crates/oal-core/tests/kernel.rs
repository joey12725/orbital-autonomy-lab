//! Kernel mechanisms on small scenarios: timers, injections, queries, leases, retry deadlines,
//! half-duplex slots, link enable, compute scale, and zero-time cycle detection.

use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Policy, Time, Trigger};
use oal_core::fixture::Builder;
use oal_core::message::{Class, MsgKind, ReplyStatus};
use oal_core::{
    Capture, Engine, EngineError, FaultEffect, FaultSpec, Injection, InjectionEffect, JobId,
    MsgIdent, Outcome, RecordKind, Scenario, Slot, SlotDir, Subject,
};
use std::sync::{Arc, Mutex};

const E: u32 = 42;
const D: u32 = 999;
const F: u32 = 1;
const G: u32 = 0xF000_0000;

type Menus = Arc<Mutex<Vec<(Trigger, Vec<Action>)>>>;

struct FnPolicy<P>(P);

impl<P: FnMut(&LocalRecord) -> Choice + Send> Policy for FnPolicy<P> {
    fn name(&self) -> &str {
        "fn"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        (self.0)(r)
    }
}

fn pick(r: &LocalRecord, f: impl Fn(&Action) -> bool) -> Option<Choice> {
    r.candidates
        .iter()
        .find(|c| f(&c.action))
        .map(|c| Choice::pick(c.id))
}

/// Offer to the first peer while no attempt exists, then apply `then`.
fn offer_then(
    then: fn(&LocalRecord) -> Choice,
) -> impl FnMut(&LocalRecord) -> Choice + Send + Clone {
    move |r: &LocalRecord| {
        if r.attempts.is_empty() {
            return pick(r, |a| matches!(a, Action::Offer { .. })).unwrap_or_else(Choice::abstain);
        }
        then(r)
    }
}

/// E holds one job; D (and optionally F) are peers; E has the ground contact `[open, close]`.
fn pair(d_secs: u64, with_f: bool, open: i64, close: i64) -> Builder {
    let h = Time::secs(700);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("pair", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", d_secs, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all);
    if with_f {
        b.compute(F, "F", 60, 1, 4)
            .link(E, F, 1_000_000, Dur::ZERO, &all);
    }
    b.link(
        E,
        G,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(open), Time::secs(close))],
    );
    b.forecast(E, G, Time::secs(open), Time::secs(close), 1_000_000);
    b.job(1, E, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    b
}

fn lose(sc: &mut Scenario, from: u32, to: u32, kind: MsgKind, effect: InjectionEffect) {
    sc.private.injections.push(Injection {
        sender: AssetId(from),
        ident: MsgIdent {
            kind,
            to: AssetId(to),
            job: Some(JobId(1)),
            attempt: Some((AssetId(E), 1)),
            nth: 0,
            custody: None,
        },
        effect,
        probability_ppm: 1_000_000,
    });
}

fn run<P: FnMut(&LocalRecord) -> Choice + Send + Clone + 'static>(
    sc: &Scenario,
    p: P,
) -> Result<Engine, EngineError> {
    let mut e = Engine::new(sc, 3, Capture::Off)?;
    e.run(|_| Box::new(FnPolicy(p.clone())))?;
    e.check_invariants().expect("invariants");
    Ok(e)
}

fn times(e: &Engine, kind: RecordKind) -> Vec<Time> {
    e.ledger().of_kind(kind).map(|r| r.time).collect()
}

#[test]
fn query_reply_confirms_an_unreceipted_attempt() {
    let mut sc = pair(100, false, 0, 700).build();
    lose(&mut sc, D, E, MsgKind::Receipt, InjectionEffect::Drop);
    let e = run(
        &sc,
        offer_then(|r| {
            pick(r, |a| matches!(a, Action::Query { .. })).unwrap_or_else(Choice::abstain)
        }),
    )
    .unwrap();
    assert_eq!(times(&e, RecordKind::ReceiptTimeout), vec![Time::secs(65)]);
    assert_eq!(times(&e, RecordKind::QuerySent), vec![Time::secs(65)]);
    let replies: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ReplyReceived)
        .map(|r| r.outcome)
        .collect();
    assert_eq!(replies, vec![Outcome::Status(ReplyStatus::Running)]);
    // One copy only: the worker's result is credited, nothing ran twice.
    assert_eq!(times(&e, RecordKind::WorkFinished), vec![Time::secs(105)]);
    assert_eq!(e.credits().count(), 1);
}

#[test]
fn the_lease_blocks_a_second_copy() {
    let mut sc = pair(100, false, 0, 700).build();
    sc.protocol.lease = 1;
    lose(&mut sc, D, E, MsgKind::Receipt, InjectionEffect::Drop);
    let menus: Menus = Arc::default();
    let m = menus.clone();
    let mut e = Engine::new(&sc, 3, Capture::Off).unwrap();
    e.run(move |_| {
        let m = m.clone();
        Box::new(FnPolicy(move |r: &LocalRecord| {
            m.lock()
                .unwrap()
                .push((r.trigger, r.candidates.iter().map(|c| c.action).collect()));
            if r.attempts.is_empty() {
                pick(r, |a| matches!(a, Action::Offer { .. })).unwrap_or_else(Choice::abstain)
            } else {
                Choice::abstain()
            }
        }))
    })
    .unwrap();
    let menus = menus.lock().unwrap();
    let after = menus
        .iter()
        .find(|(t, _)| *t == Trigger::ReceiptTimeout)
        .expect("a decision after the timeout");
    assert_eq!(
        after.1,
        vec![
            Action::Query {
                peer: oal_contract::PeerAlias(0)
            },
            Action::Defer
        ]
    );
}

#[test]
fn the_retry_deadline_fires_at_the_last_feasible_time() {
    // D is slow, so its result cannot close the job before the deadline timer.
    let mut sc = pair(1000, true, 600, 630).build();
    lose(&mut sc, D, E, MsgKind::Receipt, InjectionEffect::Drop);
    let triggers: Arc<Mutex<Vec<(Time, Trigger)>>> = Arc::default();
    let t = triggers.clone();
    let mut e = Engine::new(&sc, 3, Capture::Off).unwrap();
    e.run(move |_| {
        let t = t.clone();
        let mut inner = offer_then(|_| Choice::abstain());
        Box::new(FnPolicy(move |r: &LocalRecord| {
            t.lock().unwrap().push((r.now, r.trigger));
            inner(r)
        }))
    })
    .unwrap();
    // F is idle: 5 s input, 60 s service, 1 s back before the 600 s contact: start by 534,
    // and the timer fires the 60 s margin earlier.
    assert_eq!(times(&e, RecordKind::RetryDeadline), vec![Time::secs(474)]);
    assert!(triggers
        .lock()
        .unwrap()
        .contains(&(Time::secs(474), Trigger::RetryDeadline)));
}

#[test]
fn half_duplex_slots_hold_bulk_until_its_slot() {
    let mut sc = pair(60, false, 0, 700).build();
    let w = &mut sc.contacts.pairs[0].windows[0];
    w.slots = vec![
        Slot {
            from: Dur::ZERO,
            to: Dur::secs(700),
            dir: SlotDir::Both,
            class: Some(Class::Control),
        },
        Slot {
            from: Dur::secs(20),
            to: Dur::secs(700),
            dir: SlotDir::Forward,
            class: Some(Class::Bulk),
        },
    ];
    let e = run(&sc, offer_then(|_| Choice::abstain())).unwrap();
    assert_eq!(times(&e, RecordKind::InputCommitted), vec![Time::secs(25)]);
    // The result needs the reverse bulk slot, which never comes.
    assert_eq!(e.credits().count(), 0);
    assert!(e.byte_balance().holds());
}

#[test]
fn link_enable_interrupts_and_resumes_a_transfer() {
    let mut sc = pair(60, false, 0, 700).build();
    sc.private.faults = vec![
        FaultSpec {
            at: Time::secs(2),
            node: AssetId(E),
            effect: FaultEffect::LinkEnable {
                peer: AssetId(D),
                enabled: false,
            },
        },
        FaultSpec {
            at: Time::secs(10),
            node: AssetId(E),
            effect: FaultEffect::LinkEnable {
                peer: AssetId(D),
                enabled: true,
            },
        },
    ];
    let e = run(&sc, offer_then(|_| Choice::abstain())).unwrap();
    let kept: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::TxInterrupted)
        .map(|r| (r.time, r.bytes, r.outcome))
        .collect();
    assert_eq!(kept, vec![(Time::secs(2), 2_000_000, Outcome::Kept)]);
    assert_eq!(times(&e, RecordKind::InputCommitted), vec![Time::secs(13)]);
    assert_eq!(e.credits().count(), 1);
}

#[test]
fn a_scale_change_keeps_exact_progress() {
    let mut sc = pair(60, false, 0, 700).build();
    sc.private.faults = vec![FaultSpec {
        at: Time::secs(35),
        node: AssetId(D),
        effect: FaultEffect::Throttle { ppm: 500_000 },
    }];
    let e = run(&sc, offer_then(|_| Choice::abstain())).unwrap();
    // Started at 5 s; 30 s done at full speed, the other 30 s take 60 s at half speed.
    assert_eq!(times(&e, RecordKind::WorkFinished), vec![Time::secs(95)]);
    assert_eq!(times(&e, RecordKind::ScaleChanged), vec![Time::secs(35)]);
}

#[test]
fn a_delayed_receipt_arrives_late_and_counts() {
    let mut sc = pair(60, false, 0, 700).build();
    lose(
        &mut sc,
        D,
        E,
        MsgKind::Receipt,
        InjectionEffect::Delay(Dur::secs(30)),
    );
    let e = run(&sc, offer_then(|_| Choice::abstain())).unwrap();
    assert_eq!(times(&e, RecordKind::MsgDelayed), vec![Time::secs(5)]);
    assert_eq!(times(&e, RecordKind::InputReceipted), vec![Time::secs(35)]);
    assert!(times(&e, RecordKind::ReceiptTimeout).is_empty());
}

#[test]
fn an_offer_deny_loop_is_a_zero_time_cycle() {
    // D can store job 2's 500-byte input but never job 1's 5 MB one. D takes job 2 at 0 s;
    // with room left for another input as small, it still advertises a spare slot when it
    // denies job 1 at 1 s. A holder backs off from such a worker for `receipt_timeout`, so the
    // loop needs a zero back-off: then E offers job 1 again at the same instant, D denies it
    // again, and the engine stops the episode. (Before the storage-honest advert and the
    // back-off, a worker that could never store any input looped like this on its own.)
    let mut b = pair(60, false, 0, 700);
    b.job(2, E, Time::ZERO, Time::secs(630), 500, 1_000);
    let mut sc = b.build();
    sc.jobs
        .iter_mut()
        .find(|j| j.id == JobId(1))
        .unwrap()
        .release = Time::secs(1);
    sc.protocol.receipt_timeout = Dur::ZERO;
    sc.nodes
        .iter_mut()
        .find(|n| n.asset == AssetId(D))
        .unwrap()
        .storage_bytes = 1_000;
    let always_offer = |r: &LocalRecord| {
        pick(r, |a| matches!(a, Action::Offer { .. })).unwrap_or_else(Choice::abstain)
    };
    match run(&sc, always_offer) {
        Err(EngineError::ZeroTimeCycle { time, round }) => {
            assert_eq!(time, Time::secs(1));
            assert!(round >= sc.limits.cycle_check_after);
        }
        other => panic!(
            "expected a zero-time cycle, got {:?}",
            other.map(|e| e.digest())
        ),
    }
}

#[test]
fn decision_delay_and_timeout_apply_the_fallback() {
    let mut sc = pair(60, false, 0, 700).build();
    sc.decision.delay = Dur::secs(3);
    sc.decision.timeout = Some(Dur::secs(2));
    sc.decision.fallback = oal_contract::Fallback::RunLocal;
    let e = run(&sc, |_r: &LocalRecord| Choice::abstain()).unwrap();
    let applied: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::DecisionApplied)
        .map(|r| (r.time, r.outcome))
        .collect();
    assert_eq!(applied[0].0, Time::secs(2));
    assert!(matches!(
        applied[0].1,
        Outcome::Fallback(Action::RunLocal, oal_core::FallbackReason::TimedOut)
    ));
    assert_eq!(times(&e, RecordKind::WorkFinished), vec![Time::secs(97)]);
    let raised = e
        .ledger()
        .of_kind(RecordKind::DecisionRaised)
        .next()
        .unwrap();
    assert!(matches!(
        raised.subject,
        Subject::Decision {
            seq: 1,
            job: JobId(1)
        }
    ));
}

/// E's ground contacts are [100, 110], [150, 160] and [600, 630], and a record lists only the
/// next two forecasts. While the early contacts are listed no retry fits before them, so no
/// deadline is armed at the receipt timeout. When the 160 s forecast closes, the 600 s contact
/// becomes E's knowledge and the deadline is armed from it: 474 s, as in
/// `the_retry_deadline_fires_at_the_last_feasible_time`. D's link closes at 50 s, so no echo
/// of E's own changed advert comes back: nothing but the forecast changes.
#[test]
fn the_retry_deadline_is_armed_when_a_forecast_closes() {
    let h = Time::secs(700);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("closes", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 1000, 1, 4)
        .compute(F, "F", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(50))]);
    b.link(E, F, 1_000_000, Dur::ZERO, &all);
    let contacts =
        [(100, 110), (150, 160), (600, 630)].map(|(o, c)| (Time::secs(o), Time::secs(c)));
    b.link(E, G, 1_000_000, Dur::ZERO, &contacts);
    for (o, c) in contacts {
        b.forecast(E, G, o, c, 1_000_000);
    }
    b.job(1, E, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    let mut sc = b.build();
    lose(&mut sc, D, E, MsgKind::Receipt, InjectionEffect::Drop);
    let e = run(&sc, offer_then(|_| Choice::abstain())).unwrap();
    assert_eq!(times(&e, RecordKind::ReceiptTimeout), vec![Time::secs(65)]);
    assert_eq!(times(&e, RecordKind::RetryDeadline), vec![Time::secs(474)]);
}

/// The reviewer's case: F's link to E opens at `f_open`, before or after E's 65 s receipt
/// timeout. Whenever F's advert arrives, the deadline is armed from it, at the same 474 s.
#[test]
fn the_retry_deadline_is_armed_whenever_the_spare_peers_advert_arrives() {
    for f_open in [0, 64, 66, 100] {
        let mut b = pair(1000, false, 600, 630);
        b.compute(F, "F", 60, 1, 4).link(
            E,
            F,
            1_000_000,
            Dur::ZERO,
            &[(Time::secs(f_open), Time::secs(700))],
        );
        let mut sc = b.build();
        lose(&mut sc, D, E, MsgKind::Receipt, InjectionEffect::Drop);
        let e = run(&sc, offer_then(|_| Choice::abstain())).unwrap();
        assert_eq!(
            times(&e, RecordKind::RetryDeadline),
            vec![Time::secs(474)],
            "F's link opens at {f_open} s"
        );
    }
}
