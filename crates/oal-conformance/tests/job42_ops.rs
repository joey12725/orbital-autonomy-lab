//! Operations around job 42 beyond the fixture's prescribed path (`scenarios/job42.toml`):
//! what a command's verification means, when the stall watchdog runs, what containment does to
//! the configuration generation, the order of work around a reboot, return plans that follow a
//! forecast issued later, reconciliation of a report that arrives after the contact, and the
//! incident scores that read them. All times are simulated.

use oal_contract::{AssetId, Dur, Mode, Time};
use oal_core::command::{CmdState, RejectReason};
use oal_core::message::MsgKind;
use oal_core::operator::Accounting;
use oal_core::protect::{PayloadCell, ProcPhase, ReviewReason};
use oal_core::{
    AttemptId, Capture, Engine, FaultEffect, FaultSpec, Injection, InjectionEffect, JobId,
    MsgIdent, Outcome, RecordKind, Scenario, Subject,
};

const D: AssetId = AssetId(999);
const E: AssetId = AssetId(42);
const F: AssetId = AssetId(1);
const G: AssetId = AssetId(0xF000_0000);
const POLICIES: [&str; 4] = [
    "query_first",
    "retry_immediately",
    "trust",
    "query_deadline",
];

fn min(m: i64) -> Time {
    Time::mins(m)
}

fn attempt(job: u64, ordinal: u16) -> AttemptId {
    AttemptId {
        job: JobId(job),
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

fn run(sc: &Scenario, policy: &str) -> Engine {
    let mut e = Engine::new(sc, 7, Capture::Off).expect("valid scenario");
    e.run(|_| oal_policy::by_name(policy).expect("known policy"))
        .expect("run completes");
    e.check_invariants().expect("invariants hold");
    e
}

fn count(e: &Engine, kind: RecordKind, pred: impl Fn(&oal_core::Record) -> bool) -> usize {
    e.ledger().of_kind(kind).filter(|r| pred(r)).count()
}

fn inject(sc: &mut Scenario, sender: AssetId, to: AssetId, kind: MsgKind, effect: InjectionEffect) {
    sc.private.injections.push(Injection {
        sender,
        ident: MsgIdent {
            kind,
            to,
            job: None,
            attempt: None,
            custody: None,
            nth: 0,
        },
        effect,
        probability_ppm: 1_000_000,
    });
}

/// A persistent stall on E: the controller falls back to safe (generation 19). Ground's order,
/// conditional on generation 19, returns E to full load at 02:00, and job 43 is released on E
/// at minute 121.
fn full_load_over_a_persistent_stall(sets: &[&str]) -> Scenario {
    let mut sc = load(sets);
    sc.private.faults[0].effect = FaultEffect::Stall { persistent: true };
    sc.ops.commands[0].requires_gen = Some(19);
    let mut j = sc.jobs[0].clone();
    j.id = JobId(43);
    j.release = min(121);
    j.deadline = min(129);
    j.input_bytes = 1;
    j.result_bytes = 1;
    j.work /= 70; // one minute of reference service
    sc.jobs.push(j);
    sc
}

// ----- verification means the measured effect -----------------------------------------------

#[test]
fn a_command_is_verified_only_when_the_measured_effect_matches_it() {
    let e = run(
        &full_load_over_a_persistent_stall(&["hidden=receipt"]),
        "query_first",
    );
    let ops = e.ops_of(E).unwrap();
    let c = ops.commands.get(&1).unwrap();
    // The configuration was installed, but the health measurement at 02:00:02 shows the worker
    // still stalled at scale 0: the command stays completed, never verified.
    let states: Vec<_> = c.transitions.iter().map(|(s, _)| *s).collect();
    assert_eq!(
        states,
        vec![
            CmdState::Received,
            CmdState::Accepted,
            CmdState::Started,
            CmdState::Completed
        ]
    );
    assert_eq!(c.state, CmdState::Completed);
    assert_eq!(c.verify_failed, Some(min(120) + Dur::secs(2)));
    assert_eq!(count(&e, RecordKind::CommandVerified, |_| true), 0);
    // The failed verification is a logged measurement of the command, and it asks for review.
    let failed: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::Measurement)
        .filter(|r| r.subject == Subject::Command { id: 1 })
        .map(|r| (r.time, r.sampled, r.outcome))
        .collect();
    let at = min(120) + Dur::secs(2);
    assert_eq!(failed, vec![(at, Some(at), Outcome::Failed)]);
    assert!(ops
        .reviews
        .iter()
        .any(|r| r.reason == ReviewReason::Unverified && r.raised == at));
    // Ground never holds a verification the spacecraft did not make.
    let book = e.operator_book(G).unwrap();
    let gc = book.commands.get(&1).unwrap();
    assert_ne!(gc.state, CmdState::Verified);
    assert_eq!(gc.state, CmdState::Unresolved);
    assert_eq!(book.sats.get(&E).unwrap().worker_ok, Some(false));
}

#[test]
fn a_command_whose_effect_is_measured_is_verified_as_before() {
    // The healthy control's command is still verified by the measurement at +2 s.
    let e = run(&load(&["hidden=receipt", "fault=none"]), "query_first");
    let c = e.ops_of(E).unwrap().commands.get(&1).unwrap().clone();
    assert_eq!(c.state, CmdState::Verified);
    assert_eq!(c.verify_failed, None);
    assert!(e
        .ops_of(E)
        .unwrap()
        .reviews
        .iter()
        .all(|r| r.reason != ReviewReason::Unverified));
}

#[test]
fn work_started_on_a_worker_that_is_still_stalled_is_detected() {
    let e = run(
        &full_load_over_a_persistent_stall(&["hidden=receipt"]),
        "query_first",
    );
    // Job 43 starts on E at minute 121 while the stall persists: the watchdog, re-armed by the
    // start, detects it at once (detect_after is zero) and contains it as a new incident.
    let start = e
        .ledger()
        .of_kind(RecordKind::WorkStarted)
        .find(|r| r.actor == Some(E) && r.subject == Subject::Attempt(attempt(43, 1)))
        .expect("job 43 starts on E")
        .time;
    assert!(start >= min(121) && start < min(121) + Dur::secs(1));
    let detected: Vec<Time> = e
        .ledger()
        .of_kind(RecordKind::StallDetected)
        .filter(|r| r.actor == Some(E))
        .map(|r| r.time)
        .collect();
    assert_eq!(detected, vec![min(12), start]);
    let ops = e.ops_of(E).unwrap();
    assert_eq!(ops.incidents.len(), 2);
    assert_eq!(ops.incidents[1].aborted, vec![attempt(43, 1)]);
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.missed_detections, 0);
    assert_eq!(s.recovery.stalled_work_starts, 1);
}

#[test]
fn the_scorer_counts_work_black_holed_on_a_stalled_worker() {
    // With a ten-minute watchdog the first stall is detected at 22, but job 43, started on the
    // still-stalled worker at 121, would only be detected at 131, after the horizon. Its run is
    // black-holed and counts as a missed detection.
    let e = run(
        &full_load_over_a_persistent_stall(&[
            "hidden=receipt",
            "scenario.ops.protect.detect_after_s=600",
        ]),
        "query_first",
    );
    let detected = count(&e, RecordKind::StallDetected, |r| r.actor == Some(E));
    assert_eq!(detected, 1);
    assert!(
        count(&e, RecordKind::WorkStarted, |r| r.actor == Some(E)
            && r.subject == Subject::Attempt(attempt(43, 1)))
            == 1
    );
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.stalled_work_starts, 1);
    assert_eq!(s.recovery.missed_detections, 1);
}

#[test]
fn a_stall_on_an_idle_worker_that_never_works_is_one_missed_detection() {
    // The fault itself is the exposure; no work ever starts on F, so it is counted once.
    let mut sc = load(&["hidden=receipt"]);
    sc.private.faults.push(FaultSpec {
        at: min(5),
        node: F,
        effect: FaultEffect::Stall { persistent: true },
    });
    let e = run(&sc, "query_first");
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.recovery.missed_detections, 1);
    assert_eq!(s.recovery.stalled_work_starts, 0);
}

// ----- every containment bumps the generation ---------------------------------------------

#[test]
fn every_containment_bumps_the_configuration_generation() {
    // The fixture's transient stall is recovered at 41 (limited, generation 18). A persistent
    // stall at 105 is caught by the monitor check at 111 and contained again, from limited mode.
    // Ground's order, conditional on generation 18 (the state it last knew), must now fail its
    // generation check instead of closing the open incident and returning a stalled payload to
    // full load.
    let mut sc = load(&["hidden=receipt"]);
    sc.ops.commands[0].requires_gen = Some(18);
    sc.private.faults.push(FaultSpec {
        at: min(105),
        node: E,
        effect: FaultEffect::Stall { persistent: true },
    });
    let e = run(&sc, "query_first");
    let ops = e.ops_of(E).unwrap();
    assert_eq!(ops.incidents.len(), 2);
    assert_eq!(ops.incidents[1].detected, min(111));
    assert!(ops.incidents[1].phase.is_open());
    assert_ne!(ops.incidents[1].phase, ProcPhase::Restored);
    let gens: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ModeChanged)
        .filter(|r| r.actor == Some(E))
        .map(|r| (r.time, r.bytes))
        .collect();
    assert_eq!(gens, vec![(min(12), 18), (min(111), 19)]);
    assert_eq!((ops.mode, ops.config_gen), (Mode::Limited, 19));
    assert_eq!(ops.payload, PayloadCell::Paused);
    let c = ops.commands.get(&1).unwrap();
    assert_eq!(
        c.state,
        CmdState::Rejected(RejectReason::GenerationMismatch)
    );
}

// ----- reboots keep commit order ------------------------------------------------------------

#[test]
fn work_committed_during_a_reboot_waits_behind_the_preserved_task() {
    // D reboots at minute 30 for ten minutes while running E's job 42 (durably committed at
    // 20). F is out of reach, so E places job 43, released at 31, on D during the reboot. No
    // task may start while D is down; at 40 the preserved job 42 restarts first and is logged
    // as a restart, and job 43 starts when it finishes.
    let mut sc = load(&["hidden=receipt"]);
    sc.private.faults.push(FaultSpec {
        at: min(30),
        node: D,
        effect: FaultEffect::Reboot {
            down: Dur::secs(600),
        },
    });
    sc.private.faults.push(FaultSpec {
        at: Time::ZERO,
        node: E,
        effect: FaultEffect::LinkEnable {
            peer: F,
            enabled: false,
        },
    });
    let mut j = sc.jobs[0].clone();
    j.id = JobId(43);
    j.release = min(31);
    j.deadline = min(125);
    j.input_bytes = 1_000_000;
    j.result_bytes = 1_000_000;
    sc.jobs.push(j);
    let e = run(&sc, "query_first");
    let on_d = |kind: RecordKind, job: u64| -> Vec<Time> {
        e.ledger()
            .of_kind(kind)
            .filter(|r| {
                r.actor == Some(D) && matches!(r.subject, Subject::Attempt(a) if a.job.0 == job)
            })
            .map(|r| r.time)
            .collect()
    };
    let started_42 = on_d(RecordKind::WorkStarted, 42);
    let restarted_42 = on_d(RecordKind::WorkRestarted, 42);
    let finished_42 = on_d(RecordKind::WorkFinished, 42);
    let queued_43 = on_d(RecordKind::WorkQueued, 43);
    let started_43 = on_d(RecordKind::WorkStarted, 43);
    assert_eq!(started_42, vec![min(20)]);
    assert_eq!(restarted_42, vec![min(40)]);
    assert_eq!(finished_42, vec![min(110)]);
    assert_eq!(queued_43.len(), 1);
    assert!(queued_43[0] > min(30) && queued_43[0] < min(40));
    // Nothing starts on the rebooting computer.
    assert_eq!(started_43, vec![min(110)]);
    let starts_during_reboot = count(&e, RecordKind::WorkStarted, |r| {
        r.actor == Some(D) && r.time >= min(30) && r.time < min(40)
    });
    assert_eq!(starts_during_reboot, 0);
    // Job 42, committed first, is delivered in the return contact.
    let c42 = e
        .credits()
        .find(|c| c.job == JobId(42))
        .expect("42 credited");
    assert!(c42.on_time);
}

#[test]
fn a_reboot_during_a_reboot_keeps_the_computer_down_until_the_later_end() {
    // A second reboot at 35 for ten minutes extends the first (30 + 10): D's preserved job 42
    // restarts at 45, not at 40.
    let mut sc = load(&["hidden=receipt"]);
    for (at, down) in [(30, 600), (35, 600)] {
        sc.private.faults.push(FaultSpec {
            at: min(at),
            node: D,
            effect: FaultEffect::Reboot {
                down: Dur::secs(down),
            },
        });
    }
    let e = run(&sc, "query_first");
    let restarted: Vec<Time> = e
        .ledger()
        .of_kind(RecordKind::WorkRestarted)
        .filter(|r| r.actor == Some(D))
        .map(|r| r.time)
        .collect();
    assert_eq!(restarted, vec![min(45)]);
    let s = oal_eval::incident::summarize(&e).unwrap();
    let base =
        oal_eval::incident::summarize(&run(&load(&["hidden=receipt"]), "query_first")).unwrap();
    // Fifteen minutes of D's payload time are lost to the overlapping reboots, counted once.
    let compute = compute_nodes(&sc);
    let want = 900.0 / (7800.0 * compute as f64);
    let lost = base.recovery.payload_availability - s.recovery.payload_availability;
    assert!((lost - want).abs() < 1e-9, "{lost} vs {want}");
}

fn compute_nodes(sc: &Scenario) -> usize {
    sc.nodes
        .iter()
        .filter(|n| n.kind == oal_core::NodeKind::Compute)
        .count()
}

// ----- return plans follow the node's current forecasts ------------------------------------

/// Job 42 with the E-G return contact moved from minute 120 to `actual`, and ground issuing E
/// an accurate forecast of it at minute 60.
fn moved_contact(actual: i64, sets: &[&str]) -> Scenario {
    let dir = oal_scenario::scenarios_dir();
    let text = std::fs::read_to_string(dir.join("job42.toml")).unwrap();
    let windows =
        "windows = [[\"120 * $min\", \"120 * $min + 30\"], [\"215 * $min\", \"215 * $min + 30\"]]";
    assert!(
        text.contains(windows),
        "job42.toml changed its return windows"
    );
    let text = text.replace(
        windows,
        &format!(
            "windows = [[\"{actual} * $min\", \"{actual} * $min + 30\"], [\"215 * $min\", \"215 * $min + 30\"]]"
        ),
    );
    let deadline = "deadline_s = \"120 * $min + 30\"";
    assert!(
        text.contains(deadline),
        "job42.toml changed job 42's deadline"
    );
    let text = text.replace(deadline, &format!("deadline_s = \"{actual} * $min + 30\""));
    let extra = format!(
        "\n[[scenario.forecasts]]\nnode = \"E\"\nstation = \"G\"\nissued_s = \"60 * $min\"\n\
         opens_s = \"{actual} * $min\"\ncloses_s = \"{actual} * $min + 30\"\nrate = 3_000_000\n\n\
         [[scenario.forecasts]]\nnode = \"E\"\nstation = \"G\"\nissued_s = \"60 * $min\"\n\
         opens_s = \"215 * $min\"\ncloses_s = \"215 * $min + 30\"\nrate = 3_000_000\n"
    );
    let text = text.replace(
        "[scenario.private]",
        &format!("{extra}\n[scenario.private]"),
    );
    let mut m = oal_scenario::Manifest::parse(&text, &dir).unwrap();
    m.apply_sets(sets).unwrap();
    m.resolve().unwrap().scenario
}

#[test]
fn a_forecast_issued_later_re_arms_the_return_plan() {
    for actual in [125, 118] {
        let sc = moved_contact(actual, &["hidden=receipt", "fault=none"]);
        let e = run(&sc, "query_first");
        let tag = format!("contact at {actual}");
        // E reports in the health and incident slots of the contact it now expects.
        let health: Vec<Time> = e
            .ledger()
            .of_kind(RecordKind::HealthReported)
            .map(|r| r.time)
            .collect();
        assert_eq!(health, vec![min(actual) + Dur::secs(2)], "{tag}");
        // Ground receives a sample taken after the command it reports on, so the
        // healthy-control command is verified on board and on the ground.
        let rx: Vec<(Option<Time>, Option<Time>)> = e
            .ledger()
            .of_kind(RecordKind::HealthReceived)
            .map(|r| (r.sampled, r.received))
            .collect();
        assert_eq!(rx.len(), 1, "{tag}");
        assert_eq!(rx[0].0, Some(min(actual) + Dur::secs(2)), "{tag}");
        let ops = e.ops_of(E).unwrap();
        assert_eq!(
            ops.commands.get(&1).unwrap().state,
            CmdState::Verified,
            "{tag}"
        );
        let book = e.operator_book(G).unwrap();
        assert_eq!(
            book.commands.get(&1).unwrap().state,
            CmdState::Verified,
            "{tag}"
        );
        assert!(book.contacts.iter().all(|c| c.unresolved == 0), "{tag}");
    }
}

#[test]
fn a_return_plan_timer_for_a_forecast_no_longer_held_does_nothing() {
    // The forecast of minute 120 is replaced at minute 60: nothing is measured or sent at the
    // old health and incident times.
    let sc = moved_contact(125, &["hidden=receipt"]);
    let e = run(&sc, "query_first");
    let at_old = |kind| {
        count(&e, kind, |r| {
            r.actor == Some(E) && r.time >= min(120) && r.time < min(121)
        })
    };
    assert_eq!(at_old(RecordKind::HealthReported), 0);
    assert_eq!(at_old(RecordKind::IncidentReported), 0);
    assert_eq!(
        count(&e, RecordKind::IncidentReported, |r| r.time
            == min(125) + Dur::secs(26)),
        1
    );
}

// ----- late reports are reconciled on arrival ---------------------------------------------

#[test]
fn a_report_arriving_after_reconciliation_is_reconciled_on_arrival() {
    for policy in POLICIES {
        // The incident record leaves E at 02:00:26 and, delayed in transit, reaches ground at
        // 02:01:56, after the contact closed at 02:00:30 and ground reconciled.
        let mut sc = load(&["hidden=receipt"]);
        inject(
            &mut sc,
            E,
            G,
            MsgKind::Incident,
            InjectionEffect::Delay(Dur::secs(90)),
        );
        let e = run(&sc, policy);
        let book = e.operator_book(G).unwrap();
        let inc = book.incidents.get(&(E, 1)).unwrap();
        let arrived = inc.record_received.expect("the record arrives");
        assert!(arrived > min(120) + Dur::secs(30), "{policy}");
        assert_eq!(inc.accounting, Accounting::Resolved, "{policy}");
        for a in book.attempts.values() {
            assert_ne!(a.accounting, Accounting::Open, "{policy}: {}", a.attempt);
            if a.is_terminal() {
                assert_eq!(
                    a.accounting,
                    Accounting::Resolved,
                    "{policy}: {}",
                    a.attempt
                );
            }
        }
        let contact = book.contacts[0];
        assert_eq!(contact.closed, Some(min(120) + Dur::secs(30)), "{policy}");
        assert_eq!(contact.accounted_at, Some(arrived), "{policy}");
        let unresolved_now = book
            .attempts
            .values()
            .filter(|a| a.accounting == Accounting::Unresolved)
            .count()
            + book
                .incidents
                .values()
                .filter(|i| i.accounting == Accounting::Unresolved)
                .count()
            + book
                .commands
                .values()
                .filter(|c| c.state == CmdState::Unresolved)
                .count();
        assert_eq!(contact.unresolved as usize, unresolved_now, "{policy}");
        // The late reconciliation is logged at the arrival.
        assert!(
            count(&e, RecordKind::Reconciled, |r| r.time == arrived
                && r.subject
                    == Subject::Incident {
                        node: E,
                        ordinal: 1
                    }
                && r.outcome == Outcome::Resolved)
                == 1,
            "{policy}"
        );
        let s = oal_eval::incident::summarize(&e).unwrap();
        assert_eq!(
            s.reconciliation.unresolved_items, unresolved_now,
            "{policy}"
        );
        assert_eq!(
            s.reconciliation.contacts[0].accounted_after_s,
            Some((arrived.0 - min(120).0) as f64 / 1e6),
            "{policy}"
        );
    }
}

// ----- smaller scoring and validation rules -------------------------------------------------

#[test]
fn a_duplicated_health_report_keeps_its_first_receipt_time() {
    let mut sc = load(&["hidden=receipt"]);
    inject(
        &mut sc,
        E,
        G,
        MsgKind::Health,
        InjectionEffect::Duplicate(Dur::secs(3)),
    );
    let e = run(&sc, "query_first");
    let rx: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::HealthReceived)
        .map(|r| (r.sampled, r.received))
        .collect();
    let sampled = min(120) + Dur::secs(2);
    assert_eq!(
        rx,
        vec![
            (Some(sampled), Some(sampled)),
            (Some(sampled), Some(sampled + Dur::secs(3)))
        ]
    );
    let obs = *e.operator_book(G).unwrap().sats.get(&E).unwrap();
    assert_eq!((obs.sampled, obs.received), (sampled, sampled));
}

#[test]
fn operator_demand_counts_distinct_incidents_that_request_review() {
    // One persistent stall raises a containment review and a fallback review: two requests,
    // one incident requesting review.
    let mut sc = load(&["hidden=receipt"]);
    sc.private.faults[0].effect = FaultEffect::Stall { persistent: true };
    let e = run(&sc, "query_first");
    let s = oal_eval::incident::summarize(&e).unwrap();
    assert_eq!(s.operator.review_requests, 2);
    assert_eq!(s.operator.review_incidents, 1);
    let sats = sc
        .nodes
        .iter()
        .filter(|n| n.kind != oal_core::NodeKind::Ground)
        .count() as f64;
    let rate = 1000.0 / (sats * 7800.0 / 3600.0);
    assert!(
        (s.operator.reviews_per_1000_sat_hours - rate).abs() < 1e-9,
        "{} vs {rate}",
        s.operator.reviews_per_1000_sat_hours
    );
}

#[test]
fn reboot_downtime_counts_against_payload_availability() {
    let base =
        oal_eval::incident::summarize(&run(&load(&["hidden=receipt"]), "query_first")).unwrap();
    let mut sc = load(&["hidden=receipt"]);
    sc.private.faults.push(FaultSpec {
        at: min(30),
        node: D,
        effect: FaultEffect::Reboot {
            down: Dur::secs(3600),
        },
    });
    let s = oal_eval::incident::summarize(&run(&sc, "query_first")).unwrap();
    let want = 3600.0 / (7800.0 * compute_nodes(&sc) as f64);
    let lost = base.recovery.payload_availability - s.recovery.payload_availability;
    assert!((lost - want).abs() < 1e-9, "{lost} vs {want}");
    // A reboot still running at the end counts up to the end only.
    let mut sc = load(&["hidden=receipt"]);
    sc.private.faults.push(FaultSpec {
        at: min(120),
        node: D,
        effect: FaultEffect::Reboot {
            down: Dur::secs(3600),
        },
    });
    let s = oal_eval::incident::summarize(&run(&sc, "query_first")).unwrap();
    let want = 600.0 / (7800.0 * compute_nodes(&sc) as f64);
    let lost = base.recovery.payload_availability - s.recovery.payload_availability;
    assert!((lost - want).abs() < 1e-9, "{lost} vs {want}");
}

#[test]
fn negative_protective_and_operator_durations_are_rejected_by_name() {
    let path = oal_scenario::scenarios_dir().join("job42.toml");
    for field in [
        "detect_after",
        "settle",
        "interval",
        "self_test",
        "dwell",
        "timeout",
        "retry_after",
        "monitor",
    ] {
        let r = oal_scenario::load(&path, &[&format!("scenario.ops.protect.{field}_s=-60")]);
        let err = r.err().unwrap_or_else(|| panic!("{field}: accepted"));
        let err = err.to_string();
        assert!(
            err.contains("negative duration") && err.contains(&format!("ops.protect.{field}")),
            "{field}: {err}"
        );
    }
    let r = oal_scenario::load(&path, &["scenario.ops.operator.stale_after_s=-1"]);
    let err = r
        .err()
        .unwrap_or_else(|| panic!("negative staleness accepted"))
        .to_string();
    assert!(
        err.contains("negative duration") && err.contains("ops.operator.stale_after"),
        "{err}"
    );
    // Zero stays valid.
    assert!(oal_scenario::load(&path, &["scenario.ops.protect.timeout_s=0"]).is_ok());
}
