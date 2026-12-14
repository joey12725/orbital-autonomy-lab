//! Job 42 and the lost receipt, with the operations around it (`scenarios/job42.toml`).
//!
//! Twelve cells: four incident rules times three hidden causes. E's evidence at minute 25 is
//! the same in every cause; what each rule does with it decides when the result is staged at
//! E, and whether it makes the return contact at minute 120. The stale ground command is
//! rejected without effect, and reconciliation stays safe under duplicated and reordered
//! packets, a reboot after durable acceptance, a replayed command and a suppressed tail of the
//! contact. All times are simulated.

use oal_contract::{canonical_bytes, fnv1a64, AssetId, Dur, LocalRecord, Mode, Time, PPM};
use oal_core::command::{CmdState, CommandSpec, RejectReason};
use oal_core::message::MsgKind;
use oal_core::operator::{Accounting, HealthView, ObsSource, OperatorBook};
use oal_core::protect::{PayloadCell, ProcPhase};
use oal_core::{
    AttemptId, Capture, Engine, FaultEffect, FaultSpec, Injection, InjectionEffect, JobId,
    MsgIdent, Outcome, RecordKind, Scenario, Subject,
};
use std::sync::{Arc, Mutex};

const D: AssetId = AssetId(999);
const E: AssetId = AssetId(42);
const F: AssetId = AssetId(1);
const G: AssetId = AssetId(0xF000_0000);
const JOB: JobId = JobId(42);
const POLICIES: [&str; 4] = [
    "query_first",
    "retry_immediately",
    "trust",
    "query_deadline",
];
const CAUSES: [&str; 3] = ["receipt", "lost", "late"];

fn min(m: i64) -> Time {
    Time::mins(m)
}

fn attempt(ordinal: u16) -> AttemptId {
    AttemptId {
        job: JOB,
        issuer: E,
        ordinal,
    }
}

fn load(sets: &[&str]) -> Scenario {
    let path = oal_scenario::scenarios_dir().join("job42.toml");
    oal_scenario::load(&path, sets)
        .expect("job42 resolves")
        .scenario
}

fn cell(hidden: &str) -> Scenario {
    load(&[&format!("hidden={hidden}")])
}

type Seen = Arc<Mutex<Vec<LocalRecord>>>;

/// Wraps a rule policy and keeps every record E is shown.
struct Spy {
    keep: bool,
    inner: Box<dyn oal_contract::Policy>,
    seen: Seen,
}

impl oal_contract::Policy for Spy {
    fn name(&self) -> &str {
        "spy"
    }
    fn decide(&mut self, r: &LocalRecord) -> oal_contract::Choice {
        if self.keep {
            self.seen.lock().unwrap().push(r.clone());
        }
        self.inner.decide(r)
    }
}

/// Runs to the end with `policy` everywhere; returns the engine and E's records.
fn run_with(sc: &Scenario, policy: &str, capture: Capture) -> (Engine, Vec<LocalRecord>) {
    let seen: Seen = Arc::default();
    let mut e = Engine::new(sc, 7, capture).expect("valid scenario");
    e.run(|info| {
        Box::new(Spy {
            keep: info.asset == E,
            inner: oal_policy::by_name(policy).expect("known policy"),
            seen: seen.clone(),
        })
    })
    .expect("run completes");
    e.check_invariants().expect("invariants hold");
    let recs = seen.lock().unwrap().clone();
    (e, recs)
}

fn run(sc: &Scenario, policy: &str) -> Engine {
    run_with(sc, policy, Capture::Off).0
}

fn count(e: &Engine, kind: RecordKind, pred: impl Fn(&oal_core::Record) -> bool) -> usize {
    e.ledger().of_kind(kind).filter(|r| pred(r)).count()
}

/// When E first staged a result of job 42 for the return contact.
fn first_staged(e: &Engine) -> Option<Time> {
    e.ledger()
        .of_kind(RecordKind::ResultStaged)
        .find(|r| r.actor == Some(E) && matches!(r.subject, Subject::Attempt(a) if a.job == JOB))
        .map(|r| r.time)
}

/// Hash of the canonical bytes of every record E was shown in `[from, to)`.
fn evidence(recs: &[LocalRecord], from: Time, to: Time) -> (usize, u64) {
    let mut bytes = Vec::new();
    let mut n = 0;
    for r in recs.iter().filter(|r| r.now >= from && r.now < to) {
        bytes.extend(canonical_bytes(r));
        n += 1;
    }
    (n, fnv1a64(&bytes))
}

fn worker_minutes(e: &Engine, a: AttemptId) -> Option<i64> {
    let start = e
        .ledger()
        .of_kind(RecordKind::WorkStarted)
        .find(|r| r.subject == Subject::Attempt(a))?
        .time;
    let done = e
        .ledger()
        .of_kind(RecordKind::WorkFinished)
        .find(|r| r.subject == Subject::Attempt(a))?
        .time;
    Some(done.saturating_since(start).0 / 60_000_000)
}

// ----- the twelve cells --------------------------------------------------------------------

#[test]
fn twelve_cells_stage_and_credit_as_designed() {
    // First minute staged at E, per rule and cause; `None` when nothing is staged by the end.
    let expect: [(&str, [Option<i64>; 3]); 4] = [
        ("query_first", [Some(91), Some(102), Some(126)]),
        ("retry_immediately", [Some(91), Some(101), Some(101)]),
        ("trust", [Some(91), None, None]),
        ("query_deadline", [Some(91), Some(102), Some(119)]),
    ];
    for (policy, staged) in expect {
        for (hidden, want) in CAUSES.iter().zip(staged) {
            let sc = cell(hidden);
            let (e, _) = run_with(&sc, policy, Capture::Off);
            let got = first_staged(&e);
            assert_eq!(got, want.map(min), "{policy}/{hidden}: first staged");
            // Delivered if and only if staged by the contact at minute 120; one credit at most,
            // stamped at 02:00:26 when the result slot ends.
            let credits: Vec<_> = e.credits().collect();
            let delivered = want.is_some_and(|m| m <= 120);
            assert_eq!(
                credits.len(),
                delivered as usize,
                "{policy}/{hidden}: credits"
            );
            if delivered {
                assert_eq!(credits[0].at, min(120) + Dur::secs(26), "{policy}/{hidden}");
                assert!(credits[0].on_time);
            }
            assert_eq!(e.duplicate_receipts(), 0, "{policy}/{hidden}");
            // At most one copy beyond the offer to D, and committed attempts run to the end.
            let peer_attempts = count(&e, RecordKind::AttemptAssigned, |r| {
                r.actor == Some(E) && r.peer.is_some()
            });
            assert!(
                peer_attempts <= 2,
                "{policy}/{hidden}: {peer_attempts} peer attempts"
            );
            for a in [attempt(2), attempt(3)] {
                let started = count(&e, RecordKind::WorkStarted, |r| {
                    r.subject == Subject::Attempt(a)
                });
                assert!(started <= 1, "{policy}/{hidden}: {a} started twice");
            }
            // Digest equality across reruns and capture levels.
            let again = run(&sc, policy);
            let full = run_with(&sc, policy, Capture::Full).0;
            let recs = run_with(&sc, policy, Capture::Records).0;
            assert_eq!(e.digest(), again.digest(), "{policy}/{hidden}: rerun");
            assert_eq!(e.digest(), full.digest(), "{policy}/{hidden}: full capture");
            assert_eq!(
                e.digest(),
                recs.digest(),
                "{policy}/{hidden}: records capture"
            );
            assert!(e.ledger().verify());
        }
    }
}

#[test]
fn retry_immediately_with_a_lost_receipt_runs_a_second_copy_for_one_credit() {
    let e = run(&cell("receipt"), "retry_immediately");
    // The copy to F leaves at minute 25 and its result reaches E at minute 101.
    let copy = e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .find(|r| r.subject == Subject::Attempt(attempt(3)))
        .unwrap();
    assert_eq!((copy.time, copy.peer), (min(25), Some(F)));
    let second = e
        .ledger()
        .of_kind(RecordKind::ResultReceived)
        .find(|r| r.actor == Some(E) && r.subject == Subject::Attempt(attempt(3)))
        .unwrap();
    assert_eq!(second.time, min(101));
    // 70 extra worker-minutes, one credit, and E forwards one result: D's. F's copy is
    // acknowledged and discarded. G has no slot to acknowledge custody back to E, so E keeps
    // D's result and, when the custody receipt is overdue, queues it again for the contact at
    // minute 215, after the horizon. That repeat is a retransmission of the same result.
    assert_eq!(worker_minutes(&e, attempt(2)), Some(70));
    assert_eq!(worker_minutes(&e, attempt(3)), Some(70));
    assert_eq!(e.credits().count(), 1);
    let forwarded: std::collections::BTreeSet<_> = e
        .ledger()
        .of_kind(RecordKind::MsgQueued)
        .filter_map(|r| match r.subject {
            Subject::Message {
                kind: MsgKind::Result,
                attempt,
                ..
            } if r.actor == Some(E) => attempt,
            _ => None,
        })
        .collect();
    assert_eq!(forwarded, [attempt(2)].into_iter().collect());
    let resent: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ResultRetransmitted)
        .map(|r| (r.time, r.actor, r.subject))
        .collect();
    assert_eq!(
        resent,
        vec![(
            min(120) + Dur::secs(26 + 300),
            Some(E),
            Subject::Attempt(attempt(2))
        )]
    );
    assert_eq!(
        count(&e, RecordKind::TxFinished, |r| r.actor == Some(E)
            && matches!(
                r.subject,
                Subject::Message {
                    kind: MsgKind::Result,
                    ..
                }
            )),
        1
    );
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.reconciliation.duplicate_compute_min, 70.0);
    assert_eq!(s.cost.extra_copies, 1);
    assert_eq!(s.delivery.delivered_on_time, 1);
}

#[test]
fn the_deadline_rule_retries_at_minute_43_from_es_forecast() {
    let e = run(&cell("late"), "query_deadline");
    let deadline = e
        .ledger()
        .of_kind(RecordKind::RetryDeadline)
        .find(|r| r.actor == Some(E))
        .unwrap();
    assert_eq!(deadline.time, min(43));
    let copy = e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .find(|r| r.subject == Subject::Attempt(attempt(3)))
        .unwrap();
    assert_eq!((copy.time, copy.peer), (min(43), Some(F)));
    // The last feasible start is minute 44: 5 min input, 70 min service, 1 min back by 120.
    // Moving the forecast moves the deadline with it.
    let mut sc = cell("late");
    for f in &mut sc.forecasts {
        if f.opens == min(120) {
            f.opens = min(118);
            f.closes = min(118) + Dur::secs(30);
        }
    }
    let e = run(&sc, "query_deadline");
    let deadline = e
        .ledger()
        .of_kind(RecordKind::RetryDeadline)
        .find(|r| r.actor == Some(E))
        .unwrap();
    assert_eq!(deadline.time, min(41));
}

#[test]
fn a_reply_at_its_timeout_is_processed_once_and_retries_once() {
    let e = run(&cell("late"), "query_first");
    let replies: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ReplyReceived)
        .filter(|r| r.subject == Subject::Attempt(attempt(2)))
        .collect();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].time, min(50));
    // The query was sent at 25 with a 25-minute timeout: the reply wins the tie.
    assert_eq!(
        count(&e, RecordKind::QuerySent, |r| r.subject
            == Subject::Attempt(attempt(2))),
        1
    );
    assert_eq!(
        count(&e, RecordKind::QueryTimeout, |r| r.subject
            == Subject::Attempt(attempt(2))),
        0
    );
    let copies: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .filter(|r| r.actor == Some(E) && r.time >= min(25))
        .collect();
    assert_eq!(copies.len(), 1);
    assert_eq!((copies[0].time, copies[0].peer), (min(50), Some(F)));
}

// ----- information boundary ----------------------------------------------------------------

/// E's records over minute 25, hashed, per cause.
fn minute_25(sc_for: impl Fn(&str) -> Scenario, policy: &str) -> Vec<(usize, u64)> {
    CAUSES
        .iter()
        .map(|h| {
            let (_, recs) = run_with(&sc_for(h), policy, Capture::Off);
            evidence(&recs, min(25), min(26))
        })
        .collect()
}

#[test]
fn evidence_at_minute_25_is_identical_across_causes() {
    for policy in POLICIES {
        let base = minute_25(cell, policy);
        // Two decisions at minute 25: the receipt timeout, then F's advert.
        assert_eq!(base[0].0, 2, "{policy}");
        assert!(base.iter().all(|x| *x == base[0]), "{policy}: {base:?}");

        // Ground orders swapped: no command, or one conditional on another generation.
        let none = minute_25(
            |h| {
                let mut sc = cell(h);
                sc.ops.commands.clear();
                sc
            },
            policy,
        );
        let other = minute_25(
            |h| {
                let mut sc = cell(h);
                sc.ops.commands[0].requires_gen = Some(18);
                sc
            },
            policy,
        );
        assert_eq!(none, base, "{policy}: ground orders");
        assert_eq!(other, base, "{policy}: ground orders");

        // Later faults: a throttle on D, a reboot of F and a persistent stall on E, all after 26.
        let later = minute_25(
            |h| {
                let mut sc = cell(h);
                sc.private.faults.extend([
                    FaultSpec {
                        at: min(30),
                        node: D,
                        effect: FaultEffect::Throttle { ppm: PPM / 2 },
                    },
                    FaultSpec {
                        at: min(60),
                        node: F,
                        effect: FaultEffect::Reboot {
                            down: Dur::secs(120),
                        },
                    },
                    FaultSpec {
                        at: min(70),
                        node: E,
                        effect: FaultEffect::Stall { persistent: true },
                    },
                ]);
                sc
            },
            policy,
        );
        assert_eq!(later, base, "{policy}: later faults");

        // Candidate ordering: the private lists in reverse order change nothing.
        let reversed = minute_25(
            |h| {
                let mut sc = cell(h);
                sc.private.injections.reverse();
                sc.private.faults.reverse();
                sc
            },
            policy,
        );
        assert_eq!(reversed, base, "{policy}: list order");
    }
}

#[test]
fn evidence_stays_identical_across_causes_under_decision_delay() {
    // Each decision before the offer to D waits out the delay, so the receipt timeout moves
    // later by up to two delays; these delays keep it before D's slot reopens at minute 26.
    for delay in [1, 10] {
        for policy in POLICIES {
            let got = minute_25(
                |h| {
                    let mut sc = cell(h);
                    sc.decision.delay = Dur::secs(delay);
                    sc
                },
                policy,
            );
            assert!(got[0].0 >= 1, "{policy}/{delay}: {got:?}");
            assert!(
                got.iter().all(|x| *x == got[0]),
                "{policy}/{delay}: {got:?}"
            );
        }
    }
}

#[test]
fn the_menu_keeps_the_contract_order_at_minute_25() {
    let (_, recs) = run_with(&cell("receipt"), "retry_immediately", Capture::Off);
    let at25: Vec<_> = recs.iter().filter(|r| r.now == min(25)).collect();
    // Round 0: query D or wait; round 1 adds the copy to F ahead of the query.
    let names = |r: &LocalRecord| {
        r.candidates
            .iter()
            .map(|c| c.action.name())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(at25[0]), vec!["query", "defer"]);
    assert_eq!(names(at25[1]), vec!["offer", "query", "defer"]);
    // Limited mode keeps RunLocal off every menu after minute 12.
    assert!(recs
        .iter()
        .filter(|r| r.now >= min(12))
        .all(|r| r.own.mode == Mode::Limited
            && r.own.config_gen == 18
            && r.candidates.iter().all(|c| c.action.name() != "run_local")));
}

// ----- operations --------------------------------------------------------------------------

#[test]
fn the_protective_controller_contains_and_recovers_limited_service() {
    let e = run(&cell("receipt"), "query_first");
    let ops = e.ops_of(E).unwrap();
    assert_eq!((ops.mode, ops.config_gen), (Mode::Limited, 18));
    assert_eq!(ops.gen_since, min(12));
    assert_eq!(ops.payload, PayloadCell::Limited { ppm: PPM / 2 });
    let p = &ops.incidents[0];
    assert_eq!(ops.incidents.len(), 1);
    assert_eq!(p.detected, min(12));
    assert_eq!(p.contained, Some(min(12)));
    assert_eq!(p.verified, Some(min(36)));
    assert_eq!(p.recovered, Some(min(41)));
    assert_eq!(p.phase, ProcPhase::Recovered);
    assert_eq!(p.aborted, vec![attempt(1)]);
    // 12 minutes of local progress are lost; the local attempt never restarts.
    assert_eq!(
        count(&e, RecordKind::WorkStarted, |r| r.subject
            == Subject::Attempt(attempt(1))),
        1
    );
    assert_eq!(
        count(&e, RecordKind::WorkFinished, |r| r.subject
            == Subject::Attempt(attempt(1))),
        0
    );
    // Two measurements and a self-test over minutes 35-36.
    let verify: Vec<_> = e
        .ledger()
        .records()
        .iter()
        .filter(|r| {
            r.actor == Some(E)
                && matches!(r.kind, RecordKind::Measurement | RecordKind::SelfTest)
                && r.time <= min(36)
        })
        .map(|r| (r.kind, r.time, r.outcome))
        .collect();
    assert_eq!(
        verify,
        vec![
            (RecordKind::Measurement, min(35), Outcome::Passed),
            (
                RecordKind::Measurement,
                min(35) + Dur::secs(30),
                Outcome::Passed
            ),
            (RecordKind::SelfTest, min(36), Outcome::Passed),
        ]
    );
    // The generation moved once, on the latched transition; the throttle to zero did not.
    let gens: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ModeChanged)
        .filter(|r| r.actor == Some(E))
        .map(|r| (r.time, r.bytes))
        .collect();
    assert_eq!(gens, vec![(min(12), 18)]);
    assert_eq!(ops.reviews.len(), 1);
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.incidents[0].fault_to_containment_s, Some(0.0));
    assert_eq!(
        s.recovery.incidents[0].fault_to_verification_s,
        Some(1440.0)
    );
    assert_eq!(s.recovery.false_recoveries, 0);
    assert_eq!(s.recovery.missed_detections, 0);
    assert_eq!(s.recovery.bus_availability, 1.0);
    assert!(s.recovery.payload_availability < 1.0);
    assert_eq!(s.operator.review_requests, 1);
    assert_eq!(s.operator.unresolved_requests, 0);
    assert_eq!(s.cost.worker_min_per_attempt["job42/42#1"], 12.0);
}

#[test]
fn a_persistent_stall_fails_verification_retries_and_falls_back() {
    let mut sc = cell("receipt");
    sc.private.faults[0].effect = FaultEffect::Stall { persistent: true };
    let e = run(&sc, "query_first");
    let ops = e.ops_of(E).unwrap();
    let p = &ops.incidents[0];
    assert_eq!(p.phase, ProcPhase::FellBack);
    assert_eq!(p.retries_used, 1);
    assert_eq!(p.recovered, None);
    // First verification at 35 fails, the retry at 40 fails, then the safe fallback.
    assert_eq!(p.closed, Some(min(40)));
    assert_eq!((ops.mode, ops.config_gen), (Mode::Safe, 19));
    assert_eq!(ops.reviews.len(), 2);
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.incidents[0].fault_to_verification_s, None);
    assert_eq!(s.operator.review_requests, 2);
}

#[test]
fn a_failed_monitor_check_marks_the_recovery_false() {
    let mut sc = cell("receipt");
    sc.private.faults.push(FaultSpec {
        at: min(55),
        node: E,
        effect: FaultEffect::Stall { persistent: true },
    });
    let e = run(&sc, "query_first");
    let ops = e.ops_of(E).unwrap();
    assert_eq!(ops.incidents.len(), 2);
    assert!(ops.incidents[0].false_recovery);
    // Monitoring runs every 10 minutes after recovery at 41: the check at 61 fails.
    assert_eq!(ops.incidents[1].detected, min(61));
    assert_eq!(
        count(&e, RecordKind::FalseRecovery, |r| r.actor == Some(E)),
        1
    );
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.false_recoveries, 1);
}

#[test]
fn a_stall_on_an_idle_worker_is_a_missed_detection() {
    let mut sc = cell("receipt");
    sc.private.faults.push(FaultSpec {
        at: min(5),
        node: F,
        effect: FaultEffect::Stall { persistent: true },
    });
    let e = run(&sc, "query_first");
    assert!(e.ops_of(F).unwrap().incidents.is_empty());
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.missed_detections, 1);
}

#[test]
fn the_stale_command_is_rejected_with_no_effect() {
    let sc = cell("receipt");
    let e = run(&sc, "query_first");
    let mut quiet = sc.clone();
    quiet.ops.commands.clear();
    let q = run(&quiet, "query_first");
    // Rejected for generation mismatch in the command slot, nothing executed.
    let rej: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::CommandRejected)
        .map(|r| (r.time, r.outcome))
        .collect();
    assert_eq!(
        rej,
        vec![(
            min(120),
            Outcome::Rejected(RejectReason::GenerationMismatch)
        )]
    );
    for k in [
        RecordKind::CommandAccepted,
        RecordKind::CommandStarted,
        RecordKind::CommandCompleted,
        RecordKind::CommandVerified,
    ] {
        assert_eq!(count(&e, k, |_| true), 0, "{k:?}");
    }
    // Zero effect: E's configuration, payload and compute scale match the run without it.
    let (a, b) = (e.ops_of(E).unwrap(), q.ops_of(E).unwrap());
    assert_eq!(
        (a.mode, a.config_gen, a.gen_since, a.payload, &a.incidents),
        (b.mode, b.config_gen, b.gen_since, b.payload, &b.incidents)
    );
    let changes = |x: &Engine| {
        x.ledger()
            .records()
            .iter()
            .filter(|r| {
                r.actor == Some(E)
                    && matches!(r.kind, RecordKind::ModeChanged | RecordKind::ScaleChanged)
            })
            .map(|r| (r.time, r.kind, r.bytes))
            .collect::<Vec<_>>()
    };
    assert_eq!(changes(&e), changes(&q));
    assert_eq!(
        e.credits().map(|c| c.at).collect::<Vec<_>>(),
        q.credits().map(|c| c.at).collect::<Vec<_>>()
    );
    // Ground learns generation 18 from the health slot, sample time apart from receipt time,
    // and the command's rejection from the status report.
    let book = e.operator_book(G).unwrap();
    let obs = book.sats.get(&E).unwrap();
    assert_eq!(obs.source, ObsSource::Health);
    assert_eq!((obs.config_gen, obs.mode), (18, Mode::Limited));
    assert_eq!(obs.sampled, min(120) + Dur::secs(2));
    assert!(obs.received >= obs.sampled);
    assert_eq!(obs.gen_since, Some(min(12)));
    let health = e
        .ledger()
        .of_kind(RecordKind::HealthReceived)
        .next()
        .unwrap();
    assert_eq!(health.sampled, Some(min(120) + Dur::secs(2)));
    assert_eq!(health.received, Some(obs.received));
    let c = book.commands.get(&1).unwrap();
    assert_eq!(
        c.state,
        CmdState::Rejected(RejectReason::GenerationMismatch)
    );
    assert_eq!(c.state_at, min(120));
    assert!(matches!(
        book.health(E, min(121)),
        HealthView::Known { obs, .. } if obs.config_gen == 18
    ));
    // Before the contact, ground's provisioned record is stale: health is unknown.
    let provisioned = OperatorBook::provision(G, &sc.ops.operator);
    assert!(matches!(
        provisioned.health(E, min(119)),
        HealthView::Unknown { last: Some(o), .. } if o.config_gen == 17
    ));
    // The record arrived and everything was terminal by 02:00:26.
    let contact = book.contacts[0];
    assert_eq!(contact.accounted_at, Some(min(120) + Dur::secs(26)));
    assert_eq!(contact.unresolved, 0);
}

#[test]
fn in_a_healthy_control_the_same_command_succeeds_and_is_verified() {
    for hidden in CAUSES {
        let sc = load(&[&format!("hidden={hidden}"), "fault=none"]);
        let e = run(&sc, "query_first");
        let ops = e.ops_of(E).unwrap();
        assert!(ops.incidents.is_empty());
        assert_eq!((ops.mode, ops.config_gen), (Mode::Nominal, 18));
        assert_eq!(ops.gen_since, min(120));
        let c = ops.commands.get(&1).unwrap();
        let states: Vec<_> = c.transitions.iter().map(|(s, _)| *s).collect();
        assert_eq!(
            states,
            vec![
                CmdState::Received,
                CmdState::Accepted,
                CmdState::Started,
                CmdState::Completed,
                CmdState::Verified
            ]
        );
        // Verified by the health measurement at +2 s, not by the completion itself.
        let v = e
            .ledger()
            .of_kind(RecordKind::CommandVerified)
            .next()
            .unwrap();
        assert_eq!(v.sampled, Some(min(120) + Dur::secs(2)));
        let book = e.operator_book(G).unwrap();
        assert_eq!(book.commands.get(&1).unwrap().state, CmdState::Verified);
        // E ran 42 itself and the result made the contact.
        assert_eq!(first_staged(&e), Some(min(70)));
        assert_eq!(e.credits().count(), 1);
    }
}

// ----- reconciliation ----------------------------------------------------------------------

fn inject(
    sc: &mut Scenario,
    sender: AssetId,
    to: AssetId,
    kind: MsgKind,
    a: Option<AttemptId>,
    effect: InjectionEffect,
) {
    sc.private.injections.push(Injection {
        sender,
        ident: MsgIdent {
            kind,
            to,
            job: a.map(|a| a.job),
            attempt: a.map(|a| (a.issuer, a.ordinal)),
            nth: 0,
            custody: None,
        },
        effect,
        probability_ppm: PPM,
    });
}

/// No duplicate credit, no repeated effect, no invented verification.
fn assert_safe(e: &Engine, label: &str) {
    assert!(e.credits().count() <= 1, "{label}: credits");
    for a in [attempt(1), attempt(2), attempt(3)] {
        assert!(
            count(e, RecordKind::WorkStarted, |r| r.subject
                == Subject::Attempt(a))
                <= 1,
            "{label}: {a} started twice"
        );
        assert!(
            count(e, RecordKind::WorkFinished, |r| r.subject
                == Subject::Attempt(a))
                <= 1,
            "{label}: {a} finished twice"
        );
    }
    let after = |k| count(e, k, |r| r.actor == Some(E) && r.time >= min(120));
    assert!(
        after(RecordKind::CommandCompleted) <= 1,
        "{label}: repeated effect"
    );
    assert!(
        after(RecordKind::ModeChanged) <= 1,
        "{label}: repeated effect"
    );
    // Ground's verified commands are exactly those the target reported verified.
    let book = e.operator_book(G).unwrap();
    for (id, c) in book.commands.iter() {
        if c.state == CmdState::Verified {
            assert!(
                count(e, RecordKind::CommandVerified, |r| r.subject
                    == Subject::Command { id: *id })
                    == 1,
                "{label}: invented verification"
            );
        }
    }
    // Every item ground knows of ends terminal or explicitly unresolved.
    for a in book.attempts.values() {
        assert_ne!(
            a.accounting,
            Accounting::Open,
            "{label}: {} open",
            a.attempt
        );
    }
    for i in book.incidents.values() {
        assert_ne!(i.accounting, Accounting::Open, "{label}: incident open");
    }
    for c in book.commands.values() {
        assert!(
            c.state.is_terminal() || c.state == CmdState::Unresolved,
            "{label}: command {:?}",
            c.state
        );
    }
}

#[test]
fn duplicated_and_reordered_packets_reconcile_safely() {
    for fault in ["stall", "none"] {
        for policy in POLICIES {
            let mut sc = load(&["hidden=receipt", &format!("fault={fault}")]);
            // The command arrives twice; the health report arrives after the status report;
            // D's result reaches E twice; the incident record arrives twice.
            inject(
                &mut sc,
                G,
                E,
                MsgKind::Command,
                None,
                InjectionEffect::Duplicate(Dur::secs(1)),
            );
            inject(
                &mut sc,
                E,
                G,
                MsgKind::Health,
                None,
                InjectionEffect::Delay(Dur::secs(1)),
            );
            inject(
                &mut sc,
                D,
                E,
                MsgKind::Result,
                Some(attempt(2)),
                InjectionEffect::Duplicate(Dur::secs(30)),
            );
            inject(
                &mut sc,
                E,
                G,
                MsgKind::Incident,
                None,
                InjectionEffect::Duplicate(Dur::secs(1)),
            );
            let e = run(&sc, policy);
            let label = format!("{fault}/{policy}");
            assert_safe(&e, &label);
            assert_eq!(e.credits().count(), 1, "{label}");
            let dup = count(&e, RecordKind::CommandRejected, |r| {
                r.outcome == Outcome::Rejected(RejectReason::Duplicate)
            });
            assert_eq!(dup, 1, "{label}: the copy is rejected by command ID");
            let book = e.operator_book(G).unwrap();
            let obs = book.sats.get(&E).unwrap();
            assert_eq!(obs.sampled, min(120) + Dur::secs(2), "{label}");
            assert_eq!(obs.received, min(120) + Dur::secs(3), "{label}");
            let want = if fault == "none" {
                CmdState::Verified
            } else {
                CmdState::Rejected(RejectReason::GenerationMismatch)
            };
            assert_eq!(book.commands.get(&1).unwrap().state, want, "{label}");
            assert_eq!(
                book.commands.get(&1).unwrap().duplicates_reported,
                1,
                "{label}"
            );
        }
    }
}

#[test]
fn a_reboot_after_durable_acceptance_does_not_start_the_attempt_twice() {
    for hidden in ["receipt"] {
        let mut sc = cell(hidden);
        sc.private.faults.push(FaultSpec {
            at: min(30),
            node: D,
            effect: FaultEffect::Reboot {
                down: Dur::secs(60),
            },
        });
        for policy in ["query_first", "trust", "query_deadline"] {
            let e = run(&sc, policy);
            assert_safe(&e, policy);
            let a = Subject::Attempt(attempt(2));
            assert_eq!(count(&e, RecordKind::WorkStarted, |r| r.subject == a), 1);
            assert_eq!(count(&e, RecordKind::WorkRestarted, |r| r.subject == a), 1);
            assert_eq!(count(&e, RecordKind::WorkFinished, |r| r.subject == a), 1);
            // Ten minutes of progress lost: D restarts at 31 and finishes at 101.
            let done = e
                .ledger()
                .of_kind(RecordKind::WorkFinished)
                .find(|r| r.subject == a)
                .unwrap();
            assert_eq!(done.time, min(101), "{policy}");
            assert_eq!(first_staged(&e), Some(min(102)), "{policy}");
            assert_eq!(e.credits().count(), 1, "{policy}");
        }
    }
}

#[test]
fn a_replayed_stale_command_under_a_fresh_transport_id_changes_nothing() {
    for fault in ["stall", "none"] {
        let mut sc = load(&["hidden=receipt", &format!("fault={fault}")]);
        let first = sc.ops.commands[0].clone();
        sc.ops.commands.push(CommandSpec {
            queue_at: min(120) + Dur::secs(1),
            ..first
        });
        let e = run(&sc, "query_first");
        assert_safe(&e, fault);
        let received: Vec<_> = e
            .ledger()
            .of_kind(RecordKind::MsgDelivered)
            .filter(|r| {
                r.actor == Some(E)
                    && matches!(
                        r.subject,
                        Subject::Message {
                            kind: MsgKind::Command,
                            ..
                        }
                    )
            })
            .map(|r| r.subject)
            .collect();
        assert_eq!(received.len(), 2, "{fault}");
        assert_ne!(
            received[0], received[1],
            "{fault}: fresh transport sequence"
        );
        let ops = e.ops_of(E).unwrap();
        assert_eq!(ops.commands.get(&1).unwrap().duplicates, 1);
        // Executed at most once: generation 18 either way (the stall's latch, or the command).
        assert_eq!(ops.config_gen, 18, "{fault}");
        assert_eq!(
            count(&e, RecordKind::CommandRejected, |r| r.outcome
                == Outcome::Rejected(RejectReason::Duplicate)),
            1
        );
        let book = e.operator_book(G).unwrap();
        assert_eq!(book.commands.get(&1).unwrap().sends, 2);
    }
}

#[test]
fn suppressing_the_last_four_seconds_leaves_the_case_unresolved() {
    for policy in POLICIES {
        let mut sc = cell("receipt");
        sc.private.faults.push(FaultSpec {
            at: min(120) + Dur::secs(26),
            node: E,
            effect: FaultEffect::LinkEnable {
                peer: G,
                enabled: false,
            },
        });
        let e = run(&sc, policy);
        assert_safe(&e, policy);
        assert_eq!(
            count(&e, RecordKind::IncidentReceived, |_| true),
            0,
            "{policy}"
        );
        // The review was raised and counted even though its record never reached ground.
        assert_eq!(count(&e, RecordKind::ReviewRequested, |_| true), 1);
        let book = e.operator_book(G).unwrap();
        let inc = book.incidents.get(&(E, 1)).unwrap();
        assert_eq!(inc.accounting, Accounting::Unresolved, "{policy}");
        // Ground heard of the incident from the health report, at its sample time.
        assert_eq!(inc.first_heard, min(120) + Dur::secs(2));
        let contact = book.contacts[0];
        assert_eq!(contact.accounted_at, None);
        assert_eq!(contact.closed, Some(min(120) + Dur::secs(26)));
        assert!(contact.unresolved >= 1);
        assert!(
            count(&e, RecordKind::Reconciled, |r| r.outcome
                == Outcome::Unresolved)
                >= 1
        );
        let s = oal_eval::incident::summarize(&e).unwrap();
        assert_eq!(s.operator.unresolved_requests, 1);
        assert!(s.reconciliation.unresolved_items >= 1);
        // The command's rejection was reported in the health slot, so it stays terminal.
        assert_eq!(
            book.commands.get(&1).unwrap().state,
            CmdState::Rejected(RejectReason::GenerationMismatch)
        );
    }
}

#[test]
fn a_completed_command_without_a_later_measurement_is_not_verified_on_the_ground() {
    let mut sc = load(&["hidden=receipt", "fault=none"]);
    // The link goes quiet after the command slot: no health or status report arrives.
    sc.private.faults.push(FaultSpec {
        at: min(120) + Dur::secs(1),
        node: E,
        effect: FaultEffect::LinkEnable {
            peer: G,
            enabled: false,
        },
    });
    let e = run(&sc, "query_first");
    assert_safe(&e, "quiet");
    // On board, the health measurement at +2 s verified it; ground never heard.
    let ops = e.ops_of(E).unwrap();
    assert_eq!(ops.commands.get(&1).unwrap().state, CmdState::Verified);
    let c = e
        .operator_book(G)
        .unwrap()
        .commands
        .get(&1)
        .unwrap()
        .clone();
    assert_eq!(c.state, CmdState::Unresolved);
    assert_eq!(c.status_received, None);
}

#[test]
fn authority_and_age_are_rechecked_when_the_command_applies() {
    let mut sc = load(&["hidden=receipt", "fault=none"]);
    let base = sc.ops.commands[0].clone();
    sc.ops.commands = vec![
        // A payload customer may not change the configuration.
        CommandSpec {
            id: 2,
            authority: oal_core::command::Authority::Payload,
            ..base.clone()
        },
        // Valid until 01:59, delivered at 02:00.
        CommandSpec {
            id: 3,
            valid_until: min(119),
            ..base.clone()
        },
    ];
    let e = run(&sc, "query_first");
    assert_safe(&e, "rechecks");
    let ops = e.ops_of(E).unwrap();
    assert_eq!(
        ops.commands.get(&2).unwrap().state,
        CmdState::Rejected(RejectReason::Authority)
    );
    assert_eq!(
        ops.commands.get(&3).unwrap().state,
        CmdState::Rejected(RejectReason::Expired)
    );
    // Neither changed anything: E is still at the generation it started with.
    assert_eq!((ops.mode, ops.config_gen), (Mode::Nominal, 17));
    assert_eq!(count(&e, RecordKind::ModeChanged, |_| true), 0);
    let book = e.operator_book(G).unwrap();
    assert_eq!(
        book.commands.get(&3).unwrap().state,
        CmdState::Rejected(RejectReason::Expired)
    );
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.reconciliation.rejected_stale_commands, 1);
}
