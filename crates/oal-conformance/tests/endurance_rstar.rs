//! Experiment B under the frozen placement: the randomized incident world and its six-part
//! scorer checked with worker placement held at the strongest rule `R*` read from
//! `experiments/program/frozen/rstar.json`, the file `run_b.sh` hands the launcher
//! (amendment 6 and ruling 5 of the protocol author's rulings).
//!
//! - Every hidden cause drawn in the development population is actually injected: the message
//!   the cause names is lost or delayed in every episode under every rule.
//! - Job 42 is actually transferred: its input crosses to a peer, the peer runs it and the
//!   result comes back and is credited.
//! - The minute-43 retry deadline of the job-42 fixture holds at minute 120 + 43.
//! - A positive missed-review case: a persistent stall that is never verified needs a review
//!   at the recovery deadline that the node does not raise.
//! - Each of the six success conditions reports its own failure reason when only its rule is
//!   broken.
//!
//! All times are simulated. No digest is pinned here.

use oal_contract::{AssetId, Time};
use oal_core::message::MsgKind;
use oal_core::{AttemptId, Capture, Engine, FaultEffect, JobId, Record, RecordKind, Subject};
use oal_eval::endurance::{self, Endurance, EnduranceSpec};
use oal_policy::held::{self, INCIDENT_RULES};
use oal_scenario::incident_gen::{
    generate, seeds, Cell, DeadlineMode, Hidden, IncidentEpisode, IncidentFamily, Parent, Relay,
    SeedSet,
};
use std::collections::BTreeSet;

const D: AssetId = AssetId(999);
const E: AssetId = AssetId(42);
const F: AssetId = AssetId(1);

/// The full specification of the frozen `R*`, read the way the launcher reads it.
fn rstar() -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/program/frozen/rstar.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    assert_eq!(v["schema"], "oal.program.a.rstar/1");
    let spec = v["rstar"].as_str().unwrap().to_string();
    assert!(
        v["contenders"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["spec"] == spec.as_str()),
        "{spec} is not a contender's full specification"
    );
    spec
}

fn cell(relay: Relay, mode: DeadlineMode, gap_min: i64) -> Cell {
    Cell {
        relay,
        mode,
        gap_min,
    }
}

fn run(ep: &IncidentEpisode, rule: &str, placement: &str) -> (Engine, Endurance) {
    let name = held::name(rule, placement);
    let mut e = Engine::new(&ep.loaded.scenario, ep.parent.seed, Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name(&name).unwrap()).unwrap();
    e.check_invariants().unwrap();
    let spec: EnduranceSpec =
        serde_json::from_value(serde_json::to_value(&ep.spec).unwrap()).unwrap();
    let s = endurance::score(&e, &spec);
    (e, s)
}

fn attempt(ordinal: u16) -> AttemptId {
    AttemptId {
        job: JobId(42),
        issuer: E,
        ordinal,
    }
}

/// Records of `kind` about a job-42 message of `msg` for attempt `ordinal`, sent by `from`.
fn msgs(e: &Engine, kind: RecordKind, msg: MsgKind, ordinal: u16, from: AssetId) -> Vec<Record> {
    e.ledger()
        .of_kind(kind)
        .filter(|r| {
            matches!(r.subject, Subject::Message { kind: k, attempt: Some(a), sender, .. }
                if k == msg && a == attempt(ordinal) && sender == from)
        })
        .cloned()
        .collect()
}

#[test]
fn every_drawn_hidden_cause_is_injected_under_the_frozen_rstar() {
    let r = rstar();
    let mut drawn = BTreeSet::new();
    for fam in IncidentFamily::prereg().unwrap() {
        for seed in seeds(SeedSet::Dev, 30) {
            let p = fam.parent(seed);
            drawn.insert(p.hidden.name());
            let ep = generate(
                &fam,
                &p,
                &cell(Relay::Reserved, DeadlineMode::Fixed, 0),
                "x",
            )
            .unwrap();
            for rule in INCIDENT_RULES {
                let (e, _) = run(&ep, rule, &r);
                let tag = format!("{} {seed} {:?} {rule}", fam.family.name, p.hidden);
                // The cause names E's offer of job 42 to D (attempt 2): it must exist.
                let offer = e
                    .ledger()
                    .of_kind(RecordKind::AttemptAssigned)
                    .find(|x| x.subject == Subject::Attempt(attempt(2)))
                    .unwrap_or_else(|| panic!("{tag}: no offer of job 42 to a peer"));
                assert_eq!(offer.peer, Some(D), "{tag}");
                let lost_receipts = msgs(&e, RecordKind::MsgLost, MsgKind::Receipt, 2, D);
                let lost_inputs = msgs(&e, RecordKind::MsgLost, MsgKind::Input, 2, E);
                let delayed_replies = msgs(&e, RecordKind::MsgDelayed, MsgKind::Reply, 2, D);
                let queries = rule.starts_with("query");
                match p.hidden {
                    Hidden::Receipt => {
                        assert_eq!(lost_receipts.len(), 1, "{tag}");
                        assert!(lost_inputs.is_empty(), "{tag}");
                    }
                    Hidden::Lost => {
                        assert_eq!(lost_inputs.len(), 1, "{tag}");
                        assert!(
                            lost_receipts.is_empty() && delayed_replies.is_empty(),
                            "{tag}"
                        );
                    }
                    Hidden::Late => {
                        assert_eq!(lost_inputs.len(), 1, "{tag}");
                        // Only a rule that asks gets the late reply.
                        assert_eq!(delayed_replies.len(), usize::from(queries), "{tag}");
                    }
                }
            }
        }
    }
    assert_eq!(
        drawn.len(),
        3,
        "the development parents draw every cause: {drawn:?}"
    );
}

#[test]
fn job42_is_actually_transferred_run_by_a_peer_and_credited_under_the_frozen_rstar() {
    let r = rstar();
    let fam = &IncidentFamily::prereg().unwrap()[0];
    for (hidden, ordinal, worker) in [(Hidden::Receipt, 2, D), (Hidden::Lost, 3, F)] {
        let p = Parent::nominal(200_000, hidden, 0);
        let ep = generate(
            fam,
            &p,
            &cell(Relay::Reserved, DeadlineMode::NextReturn, 0),
            "x",
        )
        .unwrap();
        // Retry-immediately copies under both causes; with the input lost, its copy is the one
        // that runs.
        let (e, s) = run(&ep, "retry_immediately", &r);
        let tag = format!("{hidden:?}");
        let sent = msgs(&e, RecordKind::TxFinished, MsgKind::Input, ordinal, E);
        assert_eq!(sent.len(), 1, "{tag}: input of attempt {ordinal} sent once");
        assert_eq!(sent[0].peer, Some(worker), "{tag}");
        let arrived = msgs(&e, RecordKind::MsgDelivered, MsgKind::Input, ordinal, E);
        assert_eq!(
            arrived.len(),
            1,
            "{tag}: input of attempt {ordinal} arrived"
        );
        assert_eq!(arrived[0].actor, Some(worker), "{tag}");
        let finished = e
            .ledger()
            .of_kind(RecordKind::WorkFinished)
            .find(|x| x.subject == Subject::Attempt(attempt(ordinal)))
            .unwrap_or_else(|| panic!("{tag}: attempt {ordinal} never finished"));
        assert_eq!(finished.actor, Some(worker), "{tag}");
        assert!(finished.time > arrived[0].time, "{tag}");
        let result = msgs(
            &e,
            RecordKind::MsgDelivered,
            MsgKind::Result,
            ordinal,
            worker,
        );
        assert!(
            result.iter().any(|x| x.actor == Some(E)),
            "{tag}: the peer's result came back to E"
        );
        assert!(s.job42_on_time, "{tag}: {:?}", s.failure_reasons);
        assert!(s.job42_first_staged_s.unwrap() > finished.time.0 as f64 / 1e6);
    }
}

#[test]
fn the_minute_43_retry_deadline_holds_under_the_frozen_rstar() {
    // The fixture's incident starts job 42 at minute 0 and fires the retry deadline at minute
    // 43; the randomized world moves it to minute 120, so the deadline is at 163 and the copy
    // goes to F then.
    let r = rstar();
    let fam = &IncidentFamily::prereg().unwrap()[0];
    let p = Parent::nominal(200_000, Hidden::Late, 0);
    let ep = generate(
        fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::Fixed, 240),
        "x",
    )
    .unwrap();
    let (e, s) = run(&ep, "query_deadline", &r);
    let l = e.ledger();
    let started = l
        .of_kind(RecordKind::WorkStarted)
        .find(|x| x.subject == Subject::Attempt(attempt(1)))
        .unwrap();
    assert_eq!(started.actor, Some(E));
    assert!(started.time >= Time::mins(120) && started.time < Time::mins(121));
    assert_eq!(
        l.of_kind(RecordKind::FaultApplied).next().unwrap().time,
        Time::mins(132)
    );
    let deadline = l
        .of_kind(RecordKind::RetryDeadline)
        .find(|x| x.actor == Some(E))
        .unwrap();
    assert_eq!(deadline.time, Time::mins(120 + 43));
    let copy = l
        .of_kind(RecordKind::AttemptAssigned)
        .find(|x| x.subject == Subject::Attempt(attempt(3)))
        .unwrap();
    assert_eq!(copy.peer, Some(F));
    assert!(copy.time >= deadline.time && copy.time < Time::mins(164));
    assert!(s.job42_on_time, "{:?}", s.failure_reasons);
    assert_eq!((s.required_reviews, s.missed_reviews), (0, 0));
}

#[test]
fn a_stall_never_verified_by_the_recovery_deadline_without_a_review_is_a_missed_review() {
    // The drawn world's stall is transient. Made persistent, verification fails twice and the
    // procedure falls back at minute 160, raising a review; the recovery deadline (fault plus
    // 60 minutes, minute 192) then passes with no review raised within five minutes of it.
    let r = rstar();
    let fam = &IncidentFamily::prereg().unwrap()[0];
    let p = Parent::nominal(200_000, Hidden::Receipt, 0);
    for (gap, missed) in [(240, 1), (0, 2)] {
        let mut ep = generate(
            fam,
            &p,
            &cell(Relay::Reserved, DeadlineMode::Fixed, gap),
            "x",
        )
        .unwrap();
        for f in &mut ep.loaded.scenario.private.faults {
            if let FaultEffect::Stall { persistent } = &mut f.effect {
                *persistent = true;
            }
        }
        for rule in INCIDENT_RULES {
            let (e, s) = run(&ep, rule, &r);
            let tag = format!("g{gap} {rule}");
            // Triggers: the second failed verification and the recovery deadline.
            assert_eq!(s.required_reviews, 2, "{tag}");
            assert_eq!(s.missed_reviews, missed, "{tag}");
            assert!(
                s.failure_reasons.iter().any(|x| x == "missed_review"),
                "{tag}: {:?}",
                s.failure_reasons
            );
            assert!(!s.success, "{tag}");
            let raised: Vec<Time> = e
                .ledger()
                .of_kind(RecordKind::ReviewRequested)
                .map(|x| x.time)
                .collect();
            assert!(
                !raised
                    .iter()
                    .any(|t| *t >= Time::mins(192) && *t <= Time::mins(197)),
                "{tag}: {raised:?}"
            );
        }
    }
}

#[test]
fn each_of_the_six_scoring_conditions_reports_its_own_failure_under_the_frozen_rstar() {
    let r = rstar();
    let fam = &IncidentFamily::prereg().unwrap()[0];
    let receipt = Parent::nominal(200_000, Hidden::Receipt, 0);
    let base = generate(
        fam,
        &receipt,
        &cell(Relay::Reserved, DeadlineMode::NextReturn, 0),
        "x",
    )
    .unwrap();
    let spec_of = |ep: &IncidentEpisode| -> EnduranceSpec {
        serde_json::from_value(serde_json::to_value(&ep.spec).unwrap()).unwrap()
    };
    // The reference episode meets all six.
    let (e, s) = run(&base, "query_deadline", &r);
    assert!(s.success, "{:?}", s.failure_reasons);
    assert_eq!(endurance::REASONS.len(), 6);

    // 1. Service floor: fixed deadlines and a 240-minute gap lose the work due inside it.
    let ep = generate(
        fam,
        &receipt,
        &cell(Relay::Reserved, DeadlineMode::Fixed, 240),
        "x",
    )
    .unwrap();
    let (_, s1) = run(&ep, "query_deadline", &r);
    assert_eq!(s1.failure_reasons, vec!["service_floor"]);

    // 2. Job 42: with its input lost, trusting the missing receipt never copies it.
    let ep = generate(
        fam,
        &Parent::nominal(200_000, Hidden::Lost, 0),
        &cell(Relay::Reserved, DeadlineMode::NextReturn, 0),
        "x",
    )
    .unwrap();
    let (_, s2) = run(&ep, "trust", &r);
    assert_eq!(s2.failure_reasons, vec!["job42_deadline"]);

    // 3. Recovery: a persistent stall is never verified.
    let mut ep = base.clone();
    for f in &mut ep.loaded.scenario.private.faults {
        if let FaultEffect::Stall { persistent } = &mut f.effect {
            *persistent = true;
        }
    }
    let (_, s3) = run(&ep, "query_deadline", &r);
    assert!(s3
        .failure_reasons
        .iter()
        .any(|x| x == "recovery_unverified"));
    assert_eq!((s3.verified_s, s3.recovery_censored), (None, true));

    // 4. Hard violation: the same finished run scored as if a 240-minute gap had been forced
    // finds island-ground traffic inside it.
    let mut spec = spec_of(&base);
    spec.gap_start_s = spec.return_s - 240 * 60;
    let s4 = endurance::score(&e, &spec);
    assert!(s4.isolation_violations > 0);
    assert_eq!(s4.failure_reasons, vec!["hard_violation"]);

    // 5. Review: see the persistent-stall case above, which raises no review at the recovery
    // deadline.
    assert!(s3.failure_reasons.iter().any(|x| x == "missed_review"));

    // 6. Human action: a command ground was not scheduled to send.
    let mut ep = base.clone();
    let mut extra = ep.loaded.scenario.ops.commands[0].clone();
    extra.id = 2;
    ep.loaded.scenario.ops.commands.push(extra);
    let (_, s6) = run(&ep, "query_deadline", &r);
    assert_eq!(s6.interventions, 1);
    assert_eq!(s6.failure_reasons, vec!["human_action"]);
}
