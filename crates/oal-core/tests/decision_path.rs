//! The decision path as a contract: every decision is chained into the ledger's causes, a
//! batch of responses is accepted whole or not at all, durations cannot be negative, a burst of
//! simultaneous releases on one node is cheap, and the capture level survives snapshots and
//! forks.

use oal_contract::{Choice, DecisionKey, Dur, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::{
    Boundary, Capture, Engine, EngineError, FaultEffect, FaultSpec, Injection, InjectionEffect,
    JobId, MsgIdent, Record, RecordKind, Scenario, Sink, Subject,
};
use std::sync::{Arc, Mutex};

const E: u32 = 42;
const D: u32 = 999;
const F: u32 = 1;
const G: u32 = 0xF000_0000;

/// E holds one job; D and F are peers; E has the ground contact from 600 to 630 s.
fn trio() -> Builder {
    let h = Time::secs(700);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("trio", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .compute(F, "F", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all)
        .link(E, F, 1_000_000, Dur::ZERO, &all)
        .link(
            E,
            G,
            1_000_000,
            Dur::ZERO,
            &[(Time::secs(600), Time::secs(630))],
        );
    b.forecast(E, G, Time::secs(600), Time::secs(630), 1_000_000);
    b.job(1, E, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    b
}

fn run(sc: &Scenario, policy: &str) -> Engine {
    let mut e = Engine::new(sc, 1, Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name(policy).unwrap()).unwrap();
    e.check_invariants().unwrap();
    e
}

fn decision_of(r: &Record) -> (u32, JobId) {
    match r.subject {
        Subject::Decision { seq, job } => (seq, job),
        _ => panic!("not a decision record: {r:?}"),
    }
}

#[test]
fn every_decision_is_chained_from_its_trigger_to_its_first_effect() {
    for policy in ["local_only", "greedy_pull", "static_split"] {
        let mut b = trio();
        b.job(2, E, Time::secs(30), Time::secs(630), 5_000_000, 1_000_000);
        let mut sc = b.build();
        // A decision delay puts the application in a later instant than the raise.
        sc.decision.delay = Dur::secs(2);
        let e = run(&sc, policy);
        let l = e.ledger();
        let raised: Vec<&Record> = l.of_kind(RecordKind::DecisionRaised).collect();
        assert!(!raised.is_empty(), "{policy}");
        for r in &raised {
            // The trigger record: a release, a delivered message, a link change, a timeout or
            // an earlier application.
            let c = r
                .cause
                .unwrap_or_else(|| panic!("{policy}: raised without cause {r:?}"));
            assert!(c < r.seq, "{policy}: cause after effect");
        }
        for a in l.of_kind(RecordKind::DecisionApplied) {
            let c = a.cause.expect("an application is caused by its raise");
            let r = l.get(c).unwrap();
            assert_eq!(r.kind, RecordKind::DecisionRaised, "{policy}");
            assert_eq!(decision_of(r), decision_of(a), "{policy}");
            assert_eq!(r.actor, a.actor, "{policy}");
        }
        // Every attempt goes back through its application and raise to the trigger.
        for w in l.of_kind(RecordKind::AttemptAssigned) {
            let kinds: Vec<RecordKind> = l.causes(w.seq).iter().map(|r| r.kind).collect();
            let i = kinds
                .iter()
                .position(|k| *k == RecordKind::DecisionApplied)
                .unwrap_or_else(|| panic!("{policy}: {kinds:?}"));
            assert_eq!(
                kinds[i + 1],
                RecordKind::DecisionRaised,
                "{policy}: {kinds:?}"
            );
            assert!(kinds.len() > i + 2, "{policy}: no trigger in {kinds:?}");
        }
        // Job 2's release, alone at its instant, is the trigger of the decision it causes.
        let r = raised
            .iter()
            .find(|r| r.time == Time::secs(30))
            .expect("a decision at the release");
        let trigger = l.get(r.cause.unwrap()).unwrap();
        assert_eq!(trigger.kind, RecordKind::JobReleased, "{policy}");
        assert_eq!(trigger.subject, Subject::Job(JobId(2)), "{policy}");
    }
}

#[test]
fn submit_accepts_a_batch_whole_or_not_at_all() {
    let mut b = trio();
    b.job(2, D, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    let sc = b.build();
    let mut e = Engine::new(&sc, 1, Capture::Off).unwrap();
    let Boundary::Decisions(reqs) = e.advance().unwrap() else {
        panic!("no barrier")
    };
    assert_eq!(reqs.len(), 2);
    let before = e.snapshot();
    let all: Vec<(DecisionKey, Choice)> = reqs.iter().map(|r| (r.key, Choice::abstain())).collect();

    // An unknown key anywhere in the batch rejects the batch and consumes nothing.
    let mut bogus = reqs[1].key;
    bogus.seq += 100;
    let err = e.submit(&[all[0], (bogus, Choice::abstain())]);
    assert_eq!(err, Err(EngineError::UnknownKey(bogus)));
    assert_eq!(e.pending().len(), 2);
    assert_eq!(e.snapshot(), before, "a rejected batch changes nothing");

    // So does a key answered twice.
    let err = e.submit(&[all[0], all[1], all[0]]);
    assert_eq!(err, Err(EngineError::DuplicateKey(all[0].0)));
    assert_eq!(e.snapshot(), before);

    // The corrected batch then goes through, and the run continues.
    e.submit(&all).unwrap();
    assert!(e.pending().is_empty());
    assert!(e.advance().is_ok());

    // A batch answering only part of the barrier is accepted; the rest stay pending.
    let mut e = Engine::restore(&before).unwrap();
    e.submit(&all[1..]).unwrap();
    assert_eq!(e.pending().len(), 1);
    assert_eq!(e.advance(), Err(EngineError::Unanswered(1)));
}

/// Every duration a manifest can set, made negative one at a time.
fn negative_cases() -> Vec<(&'static str, Scenario)> {
    let base = trio().build();
    let neg = Dur::secs(-1);
    let mut out: Vec<(&'static str, Scenario)> = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut Scenario)| {
        let mut sc = base.clone();
        f(&mut sc);
        out.push((name, sc));
    };
    add("decision.delay", &|sc| sc.decision.delay = neg);
    add("decision.timeout", &|sc| sc.decision.timeout = Some(neg));
    add("link.delay", &|sc| sc.links[0].ab.delay = neg);
    add("link.control_airtime", &|sc| {
        sc.links[0].ba.control_airtime = Some(neg)
    });
    add("link.acquisition", &|sc| sc.links[1].acquisition = neg);
    add("protocol.advert_ttl", &|sc| sc.protocol.advert_ttl = neg);
    add("protocol.advert_refresh", &|sc| {
        sc.protocol.advert_refresh = neg
    });
    add("protocol.receipt_timeout", &|sc| {
        sc.protocol.receipt_timeout = neg
    });
    add("protocol.query_timeout", &|sc| {
        sc.protocol.query_timeout = neg
    });
    add("protocol.retry_margin", &|sc| {
        sc.protocol.retry_margin = neg
    });
    add("injection.delay", &|sc| {
        sc.private.injections.push(Injection {
            sender: oal_contract::AssetId(D),
            ident: MsgIdent {
                kind: MsgKind::Receipt,
                to: oal_contract::AssetId(E),
                job: Some(JobId(1)),
                attempt: None,
                nth: 0,
                custody: None,
            },
            effect: InjectionEffect::Delay(neg),
            probability_ppm: 1_000_000,
        })
    });
    add("injection.duplicate", &|sc| {
        sc.private.injections.push(Injection {
            sender: oal_contract::AssetId(D),
            ident: MsgIdent {
                kind: MsgKind::Receipt,
                to: oal_contract::AssetId(E),
                job: Some(JobId(1)),
                attempt: None,
                nth: 0,
                custody: None,
            },
            effect: InjectionEffect::Duplicate(neg),
            probability_ppm: 1_000_000,
        })
    });
    add("fault.reboot", &|sc| {
        sc.private.faults.push(FaultSpec {
            at: Time::secs(10),
            node: oal_contract::AssetId(D),
            effect: FaultEffect::Reboot { down: neg },
        })
    });
    out
}

#[test]
fn negative_durations_are_rejected_by_name_before_the_run() {
    for (name, sc) in negative_cases() {
        let err = sc.validate().expect_err(name);
        assert!(
            err.contains("negative duration") && err.contains(name),
            "{name}: {err}"
        );
        match Engine::new(&sc, 1, Capture::Off) {
            Err(EngineError::Scenario(e)) => assert_eq!(e, err, "{name}"),
            other => panic!("{name}: engine accepted the scenario: {:?}", other.err()),
        }
    }
    // A zero duration stays valid.
    let mut sc = trio().build();
    sc.decision.delay = Dur::ZERO;
    sc.links[0].ab.delay = Dur::ZERO;
    assert!(sc.validate().is_ok());
}

/// One node with `n` jobs released at the same instant.
fn burst(n: u64) -> Scenario {
    let h = Time::secs(10_000_000);
    let mut b = Builder::new("burst", h);
    b.compute(E, "E", 1, 255, 1);
    for j in 0..n {
        b.job(j + 1, E, Time::ZERO, Time::secs(9_000_000), 1, 1);
    }
    b.build()
}

#[test]
fn a_burst_of_simultaneous_releases_costs_one_round_per_job_and_little_time() {
    for n in [1u64, 64, 2000] {
        let t0 = std::time::Instant::now();
        let e = run(&burst(n), "local_only");
        let wall = t0.elapsed();
        assert_eq!(
            e.ledger().of_kind(RecordKind::WorkFinished).count() as u64,
            n
        );
        assert_eq!(e.stats().decisions, n);
        // One decision per node per barrier, so rounds grow linearly, never faster.
        assert!(
            u64::from(e.stats().max_round) <= n + 2,
            "n={n}: {:?}",
            e.stats()
        );
        // Linear rounds at a small cost each: the whole burst of 2000 well inside a debug build.
        assert!(wall.as_secs() < 20, "n={n}: {wall:?}");
    }
}

#[test]
fn the_round_ceiling_counts_rounds_without_progress_only() {
    // A burst longer than the ceiling completes: every round places one more job.
    let mut sc = burst(300);
    sc.limits.round_ceiling = 100;
    let e = run(&sc, "local_only");
    assert_eq!(e.ledger().of_kind(RecordKind::WorkFinished).count(), 300);
    assert!(e.stats().max_round >= 300);
}

#[derive(Default)]
struct Count {
    records: usize,
    decisions: usize,
}

struct Counter(Arc<Mutex<Count>>);

impl Sink for Counter {
    fn record(&mut self, _r: &Record) {
        self.0.lock().unwrap().records += 1;
    }
    fn decision(&mut self, _d: &oal_core::DecisionTrace) {
        self.0.lock().unwrap().decisions += 1;
    }
}

/// Runs an engine with a counting sink attached at its own capture level; returns what the
/// sink saw and how many records were appended meanwhile.
fn sink_sees(mut e: Engine) -> (usize, usize, usize) {
    let seen = Arc::new(Mutex::new(Count::default()));
    e.set_sink(Box::new(Counter(seen.clone())));
    let before = e.ledger().len();
    let d0 = e.stats().decisions;
    let reqs = e.pending().to_vec();
    e.submit(
        &reqs
            .iter()
            .map(|q| (q.key, Choice::abstain()))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    e.run(|_| oal_policy::by_name("local_only").unwrap())
        .unwrap();
    let s = seen.lock().unwrap();
    (
        e.ledger().len() - before,
        s.records,
        (e.stats().decisions - d0) as usize + reqs.len() - s.decisions,
    )
}

#[test]
fn a_restored_or_forked_engine_keeps_its_capture_level() {
    let sc = trio().build();
    for capture in [Capture::Off, Capture::Records, Capture::Full] {
        let mut e = Engine::new(&sc, 1, capture).unwrap();
        assert!(matches!(e.advance().unwrap(), Boundary::Decisions(_)));
        let restored = Engine::restore(&e.snapshot()).unwrap();
        let fork = e.clone();
        for (what, x) in [("restore", restored), ("fork", fork)] {
            let (appended, seen, unseen_decisions) = sink_sees(x);
            assert!(appended > 0);
            match capture {
                Capture::Off => assert_eq!(seen, 0, "{what}"),
                Capture::Records => assert_eq!(seen, appended, "{what}"),
                Capture::Full => {
                    assert_eq!(seen, appended, "{what}");
                    // Every decision applied after the attach reached the sink.
                    assert_eq!(unseen_decisions, 0, "{what}");
                }
            }
        }
    }
}
