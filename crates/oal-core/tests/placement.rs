//! Placement bookkeeping between a holder and a worker: reservation leases, offers that go
//! unanswered, outbox attempts whose peer falls silent, and attempts withdrawn because the job
//! completed. Every run checks the engine invariants at the end.

use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Policy, Time, Trigger};
use oal_core::fixture::Builder;
use oal_core::message::{MsgKind, ReplyStatus};
use oal_core::{
    AttemptId, Capture, Engine, EngineError, Injection, InjectionEffect, JobId, MsgIdent, Outcome,
    RecordKind, Scenario, Subject,
};
use std::sync::{Arc, Mutex};

const E: u32 = 42;
const D: u32 = 999;
const F: u32 = 1;
const G: u32 = 0xF000_0000;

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

fn run_with(sc: &Scenario, mk: impl Fn(AssetId) -> Box<dyn Policy>) -> Result<Engine, EngineError> {
    let mut e = Engine::new(sc, 3, Capture::Off)?;
    e.run(|info| mk(info.asset))?;
    e.check_invariants().expect("invariants");
    Ok(e)
}

fn attempt(job: u64, ordinal: u16) -> AttemptId {
    AttemptId {
        job: JobId(job),
        issuer: AssetId(E),
        ordinal,
    }
}

fn drop_msg(sc: &mut Scenario, from: u32, to: u32, kind: MsgKind, a: AttemptId) {
    sc.private.injections.push(Injection {
        sender: AssetId(from),
        ident: MsgIdent {
            kind,
            to: AssetId(to),
            job: Some(a.job),
            attempt: Some((a.issuer, a.ordinal)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    });
}

/// E (1000 s per job) and D (60 s per job, one worker, no buffer); E holds jobs 1 and 2 and
/// has ground throughout.
fn lossy_input() -> Scenario {
    let h = Time::secs(2000);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("lease", h);
    b.compute(E, "E", 1000, 1, 4)
        .compute(D, "D", 60, 0, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all);
    b.link(E, G, 1_000_000, Dur::ZERO, &all);
    b.forecast(E, G, Time::ZERO, h, 1_000_000);
    b.job(1, E, Time::ZERO, Time::secs(1900), 5_000_000, 1_000_000);
    b.job(2, E, Time::ZERO, Time::secs(1900), 5_000_000, 1_000_000);
    let mut sc = b.build();
    drop_msg(&mut sc, E, D, MsgKind::Input, attempt(1, 1));
    sc
}

fn releases(e: &Engine) -> Vec<(Time, Subject, Outcome, u64)> {
    e.ledger()
        .of_kind(RecordKind::ReservationReleased)
        .map(|r| (r.time, r.subject, r.outcome, r.bytes))
        .collect()
}

/// Regression, a leaked reservation. D accepts E's offer and reserves its only slot, and the input is lost.
/// E queries at its receipt timeout; D answers `InputMissing` and releases the reservation
/// then, so D's slot is free again and it runs E's next job.
#[test]
fn a_worker_releases_a_reservation_when_it_reports_the_input_missing() {
    let pol = |_| -> Box<dyn Policy> {
        Box::new(FnPolicy(|r: &LocalRecord| {
            pick(r, |a| matches!(a, Action::Query { .. }))
                .or_else(|| pick(r, |a| matches!(a, Action::Offer { .. })))
                .or_else(|| pick(r, |a| *a == Action::Defer))
                .unwrap_or_else(Choice::abstain)
        }))
    };
    let e = run_with(&lossy_input(), pol).unwrap();
    assert_eq!(
        releases(&e),
        vec![(
            Time::secs(65),
            Subject::Attempt(attempt(1, 1)),
            Outcome::Status(ReplyStatus::InputMissing),
            5_000_000
        )]
    );
    let replies: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ReplyReceived)
        .map(|r| r.outcome)
        .collect();
    assert_eq!(replies, vec![Outcome::Status(ReplyStatus::InputMissing)]);
    let d_runs: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WorkStarted)
        .filter(|r| r.actor == Some(AssetId(D)))
        .map(|r| r.subject)
        .collect();
    assert!(d_runs.len() >= 2, "{d_runs:?}");
    assert_eq!(e.credits().count(), 2);
}

/// With nobody asking, the reservation runs out on its own: the receipt timeout, the 5 s
/// input, the query timeout and the delay both ways after the offer. Job 2, waiting in D's
/// outbox for a free slot, is then offered and run.
#[test]
fn a_reservation_lease_runs_out_when_the_input_never_arrives() {
    let pol = |_| -> Box<dyn Policy> {
        Box::new(FnPolicy(|r: &LocalRecord| {
            pick(r, |a| matches!(a, Action::Offer { .. }))
                .or_else(|| pick(r, |a| *a == Action::Defer))
                .unwrap_or_else(Choice::abstain)
        }))
    };
    let e = run_with(&lossy_input(), pol).unwrap();
    assert_eq!(
        releases(&e),
        vec![(
            Time::secs(125),
            Subject::Attempt(attempt(1, 1)),
            Outcome::Expired,
            5_000_000
        )]
    );
    let accepted: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::OfferAccepted)
        .map(|r| (r.time, r.subject))
        .collect();
    assert_eq!(accepted[0], (Time::ZERO, Subject::Attempt(attempt(1, 1))));
    assert_eq!(
        accepted[1],
        (Time::secs(125), Subject::Attempt(attempt(2, 1)))
    );
}

/// An offer that gets no answer is withdrawn after the query timeout; the job reopens and E
/// decides again, here running it itself. D's reservation for the attempt runs out later.
#[test]
fn an_unanswered_offer_is_withdrawn_and_the_job_reopens() {
    let mut sc = lossy_input();
    sc.private.injections.clear();
    sc.jobs.truncate(1);
    drop_msg(&mut sc, D, E, MsgKind::Accept, attempt(1, 1));
    let triggers: Arc<Mutex<Vec<(Time, Trigger)>>> = Arc::default();
    let t = triggers.clone();
    let mk = move |_| -> Box<dyn Policy> {
        let t = t.clone();
        Box::new(FnPolicy(move |r: &LocalRecord| {
            t.lock().unwrap().push((r.now, r.trigger));
            if r.attempts.is_empty() {
                return pick(r, |a| matches!(a, Action::Offer { .. }))
                    .unwrap_or_else(Choice::abstain);
            }
            pick(r, |a| *a == Action::RunLocal).unwrap_or_else(Choice::abstain)
        }))
    };
    let e = run_with(&sc, mk).unwrap();
    let withdrawn: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::AttemptWithdrawn)
        .map(|r| (r.time, r.subject, r.outcome, r.peer))
        .collect();
    assert_eq!(
        withdrawn,
        vec![(
            Time::secs(60),
            Subject::Attempt(attempt(1, 1)),
            Outcome::Expired,
            Some(AssetId(D))
        )]
    );
    assert!(triggers
        .lock()
        .unwrap()
        .contains(&(Time::secs(60), Trigger::ReceiptTimeout)));
    let started: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WorkStarted)
        .map(|r| (r.time, r.actor))
        .collect();
    assert_eq!(started, vec![(Time::secs(60), Some(AssetId(E)))]);
    assert_eq!(
        releases(&e),
        vec![(
            Time::secs(125),
            Subject::Attempt(attempt(1, 1)),
            Outcome::Expired,
            5_000_000
        )]
    );
    assert_eq!(e.credits().count(), 1);
}

/// An attempt waiting in a peer's outbox for a free slot is withdrawn when the peer's advert
/// expires, because the peer has fallen silent; the job reopens.
#[test]
fn an_outbox_attempt_reopens_when_the_peers_advert_expires() {
    let h = Time::secs(1500);
    let mut b = Builder::new("silent", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 1000, 0, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(100))]);
    b.link(E, G, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.forecast(E, G, Time::ZERO, h, 1_000_000);
    // D is busy with its own job, so its advert shows no free slot.
    b.job(9, D, Time::ZERO, Time::secs(1400), 1_000_000, 1_000_000);
    b.job(1, E, Time::secs(10), Time::secs(1400), 5_000_000, 1_000_000);
    let sc = b.build();
    let mk = |asset: AssetId| -> Box<dyn Policy> {
        if asset == AssetId(E) {
            Box::new(FnPolicy(|r: &LocalRecord| {
                if r.attempts.is_empty() {
                    return pick(r, |a| matches!(a, Action::Offer { .. }))
                        .unwrap_or_else(Choice::abstain);
                }
                pick(r, |a| *a == Action::RunLocal).unwrap_or_else(Choice::abstain)
            }))
        } else {
            Box::new(FnPolicy(|r: &LocalRecord| {
                pick(r, |a| *a == Action::RunLocal).unwrap_or_else(Choice::abstain)
            }))
        }
    };
    let e = run_with(&sc, mk).unwrap();
    let assigned: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .filter(|r| r.actor == Some(AssetId(E)))
        .map(|r| (r.time, r.peer))
        .collect();
    assert_eq!(assigned[0], (Time::secs(10), Some(AssetId(D))));
    // D's last advert was sampled at 0 s and lives 600 s.
    let withdrawn: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::AttemptWithdrawn)
        .map(|r| (r.time, r.outcome))
        .collect();
    assert_eq!(withdrawn, vec![(Time(600_000_001), Outcome::Expired)]);
    assert_eq!(assigned[1], (Time(600_000_001), None));
    assert!(e.ledger().of_kind(RecordKind::MsgQueued).all(|r| !matches!(
        r.subject,
        Subject::Message {
            kind: MsgKind::Offer,
            ..
        }
    )));
    let credits: Vec<_> = e.credits().map(|c| (c.job, c.on_time)).collect();
    assert!(credits.contains(&(JobId(1), true)), "{credits:?}");
}

/// Regression: E's copy for F waits in F's outbox when D's result reaches E. The job
/// is complete, so E withdraws the copy: F never gets the offer or the input and runs nothing
/// for job 1.
#[test]
fn attempts_for_a_completed_job_are_withdrawn_before_their_input_leaves() {
    let h = Time::secs(1000);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("withdraw", h);
    b.compute(E, "E", 1000, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .compute(F, "F", 60, 0, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all);
    b.link(E, F, 1_000_000, Dur::ZERO, &all);
    b.link(E, G, 1_000_000, Dur::ZERO, &all);
    b.forecast(E, G, Time::ZERO, h, 1_000_000);
    b.job(1, E, Time::ZERO, Time::secs(900), 5_000_000, 1_000_000);
    for j in 2..=4 {
        b.job(j, F, Time::ZERO, Time::secs(900), 5_000_000, 1_000_000);
    }
    let mut sc = b.build();
    drop_msg(&mut sc, D, E, MsgKind::Receipt, attempt(1, 1));
    let mk = |asset: AssetId| -> Box<dyn Policy> {
        if asset == AssetId(E) {
            Box::new(FnPolicy(|r: &LocalRecord| {
                let want = oal_contract::PeerAlias(r.attempts.len().min(1) as u8);
                pick(
                    r,
                    |a| matches!(a, Action::Offer { peer, .. } if *peer == want),
                )
                .or_else(|| pick(r, |a| *a == Action::Defer))
                .unwrap_or_else(Choice::abstain)
            }))
        } else {
            Box::new(FnPolicy(|r: &LocalRecord| {
                pick(r, |a| *a == Action::RunLocal)
                    .or_else(|| pick(r, |a| *a == Action::Defer))
                    .unwrap_or_else(Choice::abstain)
            }))
        }
    };
    let e = run_with(&sc, mk).unwrap();
    let second = attempt(1, 2);
    let assigned = e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .find(|r| r.subject == Subject::Attempt(second))
        .map(|r| (r.time, r.peer));
    assert_eq!(assigned, Some((Time::secs(65), Some(AssetId(F)))));
    let withdrawn: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::AttemptWithdrawn)
        .map(|r| (r.time, r.subject, r.outcome))
        .collect();
    assert_eq!(
        withdrawn,
        vec![(Time::secs(66), Subject::Attempt(second), Outcome::Duplicate)]
    );
    assert!(!e
        .ledger()
        .of_kind(RecordKind::OfferAccepted)
        .any(|r| r.subject == Subject::Attempt(second)));
    assert!(!e
        .ledger()
        .of_kind(RecordKind::WorkStarted)
        .any(|r| r.subject == Subject::Attempt(second)));
    // E released its input copy once the job was complete.
    assert!(e
        .ledger()
        .of_kind(RecordKind::CustodyReleased)
        .any(|r| r.actor == Some(AssetId(E)) && r.subject == Subject::Job(JobId(1))));
    assert_eq!(e.credits().filter(|c| c.job == JobId(1)).count(), 1);
}
