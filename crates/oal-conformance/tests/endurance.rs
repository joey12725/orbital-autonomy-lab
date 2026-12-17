//! Experiment B: the randomized lost-receipt world (`oal_scenario::incident_gen`) and its
//! success scorer (`oal_eval::endurance`), protocol OAL-CPU-01 section 3.
//!
//! - Pairing: within a parent, the hidden cause, the service and transfer draws and the
//!   forecast error are identical across policies, gaps, deadline modes, workloads and relay
//!   regimes.
//! - A gap of zero suppresses nothing; a positive gap carries no island-ground message in
//!   either direction, and the check is not vacuous.
//! - The job-42 incident sits at minute 120 with the fixture's relative timings.
//! - A hand-built parent (nominal service and transfer times, no forecast error) whose
//!   outcome is worked out by hand for each rule and hidden cause.
//! - Determinism across worker counts.
//!
//! All times are simulated. No digest is pinned here.

use oal_contract::{AssetId, Dur, Time};
use oal_core::message::MsgKind;
use oal_core::{Capture, ContactSource, Engine, RecordKind, Subject};
use oal_eval::endurance::{self, Endurance, EnduranceSpec};
use oal_policy::held::{self, INCIDENT_RULES};
use oal_scenario::incident_gen::{
    generate, seeds, Cell, DeadlineMode, Hidden, IncidentEpisode, IncidentFamily, Parent, Relay,
    SeedSet, GAPS_MIN,
};
use oal_scenario::seed_registry;

const D: AssetId = AssetId(999);
const E: AssetId = AssetId(42);
const F: AssetId = AssetId(1);
const G: AssetId = AssetId(0xF000_0000);
const PLACEMENT: &str = "greedy_pull";

fn fams() -> Vec<IncidentFamily> {
    IncidentFamily::prereg().expect("prereg-b families load")
}

fn light() -> IncidentFamily {
    fams().remove(0)
}

fn spec(ep: &IncidentEpisode) -> EnduranceSpec {
    serde_json::from_value(serde_json::to_value(&ep.spec).unwrap()).unwrap()
}

fn cell(relay: Relay, mode: DeadlineMode, gap_min: i64) -> Cell {
    Cell {
        relay,
        mode,
        gap_min,
    }
}

fn run(ep: &IncidentEpisode, rule: &str) -> (Engine, Endurance) {
    let name = held::name(rule, PLACEMENT);
    let mut e = Engine::new(&ep.loaded.scenario, ep.parent.seed, Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name(&name).unwrap()).unwrap();
    e.check_invariants().unwrap();
    let s = endurance::score(&e, &spec(ep));
    (e, s)
}

fn min_of(t: Time) -> f64 {
    t.0 as f64 / 6e7
}

// ----- pairing ------------------------------------------------------------------------------

#[test]
fn parent_draws_are_shared_by_every_cell_and_policy() {
    for fam in fams() {
        for seed in seeds(SeedSet::Dev, 6) {
            let p = fam.parent(seed);
            // The draws depend on the seed alone: the other family draws the same parent.
            for other in fams() {
                assert_eq!(other.parent(seed), p);
            }
            let mut reference: Option<(String, Vec<String>, Vec<String>, Time)> = None;
            for relay in Relay::ALL {
                for c in Cell::of_relay(relay) {
                    let ep = generate(&fam, &p, &c, "x").unwrap();
                    let sc = &ep.loaded.scenario;
                    // Hidden cause: the private injections and the stall.
                    let private = serde_json::to_string(&sc.private).unwrap();
                    // Service draws: every node's service rate.
                    let service: Vec<String> = sc
                        .nodes
                        .iter()
                        .map(|n| format!("{}:{:?}", n.role, n.service))
                        .collect();
                    // Transfer draws: the island links' rates.
                    let transfer: Vec<String> = sc
                        .links
                        .iter()
                        .filter(|l| l.a != G && l.b != G)
                        .map(|l| format!("{}-{}:{:?}:{:?}", l.a, l.b, l.ab, l.ba))
                        .collect();
                    // Forecast error: where E's return forecast opens.
                    let fc = sc
                        .forecasts
                        .iter()
                        .find(|f| f.node == E)
                        .map(|f| f.opens)
                        .unwrap();
                    assert_eq!(fc, Time::mins(240 + p.forecast_error_min));
                    let now = (private, service, transfer, fc);
                    match &reference {
                        None => reference = Some(now),
                        Some(r) => assert_eq!(r, &now, "seed {seed} {c:?}"),
                    }
                    // Across policies the scenario is the same object; its manifests differ
                    // only in the policy block.
                    let a = ep.manifest_for(&held::name("trust", PLACEMENT)).digests();
                    let b = ep
                        .manifest_for(&held::name("query_deadline", PLACEMENT))
                        .digests();
                    assert_eq!(a.scenario, b.scenario);
                    assert_eq!(a.population, b.population);
                    assert_ne!(a.policy, b.policy);
                }
            }
        }
    }
}

#[test]
fn exogenous_events_match_across_policies() {
    let fam = light();
    for seed in seeds(SeedSet::Dev, 3) {
        let p = fam.parent(seed);
        let ep = generate(
            &fam,
            &p,
            &cell(Relay::Reserved, DeadlineMode::Fixed, 60),
            "x",
        )
        .unwrap();
        let mut reference = None;
        for rule in INCIDENT_RULES {
            let (e, _) = run(&ep, rule);
            let exo: Vec<(Time, RecordKind, Subject)> = e
                .ledger()
                .records()
                .iter()
                .filter(|r| {
                    matches!(
                        r.kind,
                        RecordKind::JobReleased
                            | RecordKind::FaultApplied
                            | RecordKind::WindowOpened
                            | RecordKind::WindowClosed
                    )
                })
                .map(|r| (r.time, r.kind, r.subject))
                .collect();
            match &reference {
                None => reference = Some(exo),
                Some(r) => assert_eq!(r, &exo, "seed {seed} {rule}"),
            }
        }
    }
}

#[test]
fn hidden_causes_are_drawn_with_roughly_equal_frequency() {
    let fam = light();
    let mut n = [0usize; 3];
    // The first 640 integration ids (as many as incident_eval holds), fixed in advance with
    // the bounds below: no held-out parent is drawn here.
    let ids = seed_registry::namespace("integration");
    assert!(!seed_registry::held_out("integration") && ids.end - ids.start >= 640);
    for seed in ids.start..ids.start + 640 {
        let p = fam.parent(seed);
        n[Hidden::ALL.iter().position(|h| *h == p.hidden).unwrap()] += 1;
        assert!([-10, 0, 10].contains(&p.forecast_error_min));
        for v in p.service_ppm.values() {
            assert!((900_000..=1_100_000).contains(v));
        }
        for v in p.transfer_ppm.values() {
            assert!((800_000..=1_200_000).contains(v));
        }
    }
    for k in n {
        assert!((170..=257).contains(&k), "{n:?}");
    }
}

// ----- the gap ------------------------------------------------------------------------------

fn ground_windows(ep: &IncidentEpisode) -> Vec<(AssetId, Time, Time)> {
    let sc = &ep.loaded.scenario;
    let mut out = Vec::new();
    for n in [D, E, F] {
        for w in sc.contacts.windows(n, G) {
            out.push((n, w.start, w.end));
        }
    }
    out
}

fn crossing(e: &Engine, from: Time, to: Time) -> usize {
    let island = [D, E, F];
    e.ledger()
        .records()
        .iter()
        .filter(|r| r.time >= from && r.time < to)
        .filter(|r| {
            let pair = |a: AssetId, b: AssetId| {
                (island.contains(&a) && b == G) || (island.contains(&b) && a == G)
            };
            match r.kind {
                RecordKind::TxStarted | RecordKind::TxFinished | RecordKind::MsgDelivered => {
                    matches!((r.actor, r.peer), (Some(a), Some(b)) if pair(a, b))
                }
                RecordKind::LinkUp => matches!(r.subject, Subject::Link(a, b) if pair(a, b)),
                _ => false,
            }
        })
        .count()
}

#[test]
fn a_zero_gap_suppresses_nothing() {
    let fam = light();
    let p = fam.parent(seeds(SeedSet::Dev, 1)[0]);
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::Fixed, 0),
        "x",
    )
    .unwrap();
    let w = ground_windows(&ep);
    // E: every ten minutes from 0 to 350 (36 passes, the return at 240 among them).
    assert_eq!(w.iter().filter(|x| x.0 == E).count(), 36);
    // D: minute 3, 13, ..., 123; F: minute 6, 16, ..., 136.
    assert_eq!(w.iter().filter(|x| x.0 == D).count(), 13);
    assert_eq!(w.iter().filter(|x| x.0 == F).count(), 14);
    // Every larger gap removes exactly the windows that start inside it.
    for g in GAPS_MIN {
        let eg = generate(
            &fam,
            &p,
            &cell(Relay::Reserved, DeadlineMode::Fixed, g),
            "x",
        )
        .unwrap();
        let kept = ground_windows(&eg);
        let (g0, g1) = (Time::mins(240 - g), Time::mins(240));
        let expect: Vec<_> = w
            .iter()
            .filter(|(_, s, _)| !(*s >= g0 && *s < g1))
            .cloned()
            .collect();
        assert_eq!(kept, expect, "gap {g}");
    }
    // Traffic flows right up to the return at a zero gap: the isolation check below is not
    // vacuous.
    for rule in INCIDENT_RULES {
        let (e, s) = run(&ep, rule);
        assert!(crossing(&e, Time::mins(0), Time::mins(240)) > 0, "{rule}");
        assert!(crossing(&e, Time::mins(230), Time::mins(240)) > 0, "{rule}");
        assert_eq!(s.isolation_violations, 0);
    }
}

#[test]
fn the_suppressed_interval_carries_no_message_in_either_direction() {
    for fam in fams() {
        for seed in seeds(SeedSet::Dev, 2) {
            let p = fam.parent(seed);
            for relay in Relay::ALL {
                for c in Cell::of_relay(relay).into_iter().filter(|c| c.gap_min > 0) {
                    let ep = generate(&fam, &p, &c, "x").unwrap();
                    let (g0, g1) = (Time::mins(240 - c.gap_min), Time::mins(240));
                    for rule in INCIDENT_RULES {
                        let (e, s) = run(&ep, rule);
                        assert_eq!(crossing(&e, g0, g1), 0, "{c:?} {rule}");
                        assert_eq!(s.isolation_violations, 0, "{c:?} {rule}");
                        // Nothing island-ground is even queued for delivery across the gap:
                        // every island-ground delivery lies outside it.
                        let inside = e
                            .ledger()
                            .of_kind(RecordKind::MsgDelivered)
                            .filter(|r| r.time >= g0 && r.time < g1)
                            .filter(|r| r.actor == Some(G) || r.peer == Some(G))
                            .count();
                        assert_eq!(inside, 0, "{c:?} {rule}");
                    }
                }
            }
        }
    }
}

// ----- the incident at minute 120 ---------------------------------------------------------

#[test]
fn the_job42_incident_keeps_the_fixtures_relative_timings() {
    let fam = light();
    let p = Parent::nominal(200_000, Hidden::Late, 0);
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::Fixed, 240),
        "x",
    )
    .unwrap();
    let (e, _) = run(&ep, "query_deadline");
    let l = e.ledger();
    let attempt = |ord: u16| oal_core::AttemptId {
        job: oal_core::JobId(42),
        issuer: E,
        ordinal: ord,
    };
    // Job 42 starts on E at 120; the stall at 132; the offer to D at 135; the retry deadline
    // from E's forecast of the return at 240 fires at 163 and the copy goes to F.
    let started = l
        .of_kind(RecordKind::WorkStarted)
        .find(|r| r.subject == Subject::Attempt(attempt(1)))
        .unwrap();
    assert_eq!(started.actor, Some(E));
    assert!(started.time >= Time::mins(120) && started.time < Time::mins(120) + Dur::secs(1));
    let fault = l.of_kind(RecordKind::FaultApplied).next().unwrap();
    assert_eq!(fault.time, Time::mins(132));
    let offer = l
        .of_kind(RecordKind::AttemptAssigned)
        .find(|r| r.subject == Subject::Attempt(attempt(2)))
        .unwrap();
    assert_eq!(offer.peer, Some(D));
    assert!(offer.time >= Time::mins(135) && offer.time < Time::mins(135) + Dur::secs(1));
    let deadline = l
        .of_kind(RecordKind::RetryDeadline)
        .find(|r| r.actor == Some(E))
        .unwrap();
    assert_eq!(deadline.time, Time::mins(163));
    let copy = l
        .of_kind(RecordKind::AttemptAssigned)
        .find(|r| r.subject == Subject::Attempt(attempt(3)))
        .unwrap();
    assert_eq!(copy.peer, Some(F));
    // The stale command (requires generation 17) is rejected at the return; E holds 18.
    let rejected = l
        .of_kind(RecordKind::CommandRejected)
        .find(|r| r.actor == Some(E))
        .unwrap();
    assert!(rejected.time >= Time::mins(240) && rejected.time < Time::mins(240) + Dur::secs(2));
    // Recovery: verified at 156 (two measurements and a self-test), stable for ten minutes.
    let s = endurance::score(&e, &spec(&ep));
    assert_eq!(s.verified_s, Some(156.0 * 60.0));
    assert_eq!(s.time_to_recovery_s, Some(34.0 * 60.0));
    assert_eq!(s.missed_reviews, 0);
    assert_eq!(s.interventions, 0);
    assert_eq!(s.hard_violations, 0);
}

// ----- a hand-built parent ----------------------------------------------------------------

/// The extra copy of job 42 (attempt 3): when it was assigned, to whom, and when it finished.
fn copy_of(e: &Engine) -> Option<(f64, AssetId, Option<f64>)> {
    let l = e.ledger();
    let third = |r: &&oal_core::Record| matches!(r.subject, Subject::Attempt(a) if a.job.0 == 42 && a.ordinal == 3);
    let assigned = l.of_kind(RecordKind::AttemptAssigned).find(third)?;
    let done = l
        .of_kind(RecordKind::WorkFinished)
        .find(third)
        .map(|r| min_of(r.time));
    Some((min_of(assigned.time), assigned.peer?, done))
}

fn near(x: f64, want: f64) -> bool {
    // Decision delays are 10 ms each; a handful of them stay well inside one second.
    (x - want).abs() < 1.0 / 60.0
}

#[test]
fn a_hand_built_parent_comes_out_as_computed_by_hand() {
    // Nominal service (70 min for job 42 on D or F), nominal transfers (input 300 MB at
    // 1 MB/s: 5 min; result 60 MB: 1 min), no forecast error, light workload, reserved relay,
    // return-aligned deadlines. E offers job 42 to D at 135 (D starts at 140, done at 210); the
    // receipt timeout is at 145. Every background result but one fits the return (25 results
    // against a capacity of 31.25 per contact); the one released at 230 finishes on its holder
    // at 240 and cannot reach E before the return closes at 240.5, so 23 of 24 count and
    // success turns on job 42 alone.
    //
    //   receipt  No rule copies except retry-immediately (to F at 145, input to 150, done 220:
    //            70 duplicate worker-minutes). D's result reaches E by 212 under every rule.
    //   lost     Retry copies at 145 (done 220); the query rules copy on the negative reply at
    //            146 (done 221). Trust never copies and fails.
    //   late     Retry copies at 145 (done 220). Query-first waits for the query timeout at
    //            170 (done 245, after the return: fails). The deadline rule copies at
    //            240 - (70 + 5 + 1 + 1) = 163 (done 238, staged by 240: succeeds).
    //
    // Staging at E follows the copy's finish by the result transfer plus at most one queued
    // background result on the same link (1 to 2 minutes).
    type Want = (Option<(f64, AssetId, f64)>, Option<f64>, bool);
    let none_d: Want = (None, Some(210.0), true);
    let expect: [(Hidden, [Want; 4]); 3] = [
        (
            Hidden::Receipt,
            [
                none_d,
                (Some((145.0, F, 220.0)), Some(210.0), true),
                none_d,
                none_d,
            ],
        ),
        (
            Hidden::Lost,
            [
                (None, None, false),
                (Some((145.0, F, 220.0)), Some(220.0), true),
                (Some((146.0, F, 221.0)), Some(221.0), true),
                (Some((146.0, F, 221.0)), Some(221.0), true),
            ],
        ),
        (
            Hidden::Late,
            [
                (None, None, false),
                (Some((145.0, F, 220.0)), Some(220.0), true),
                (Some((170.0, F, 245.0)), Some(245.0), false),
                (Some((163.0, F, 238.0)), Some(238.0), true),
            ],
        ),
    ];
    let fam = light();
    for (hidden, wants) in expect {
        let p = Parent::nominal(200_000, hidden, 0);
        for gap in [240, 0] {
            let ep = generate(
                &fam,
                &p,
                &cell(Relay::Reserved, DeadlineMode::NextReturn, gap),
                "x",
            )
            .unwrap();
            for (rule, (copy, first_done, ok)) in INCIDENT_RULES.iter().zip(wants) {
                let (e, s) = run(&ep, rule);
                let tag = format!("{hidden:?} g{gap} {rule}");
                match (copy_of(&e), copy) {
                    (None, None) => {}
                    (Some((t, to, done)), Some((wt, wto, wdone))) => {
                        assert!(near(t, wt), "{tag}: copy at {t}");
                        assert_eq!(to, wto, "{tag}");
                        assert!(done.is_some_and(|d| near(d, wdone)), "{tag}: done {done:?}");
                    }
                    (got, _) => panic!("{tag}: copy {got:?}, want {copy:?}"),
                }
                let staged = s.job42_first_staged_s.map(|x| x / 60.0);
                match first_done {
                    Some(d) => {
                        let st = staged.unwrap_or(f64::NAN);
                        assert!(
                            st >= d + 1.0 - 1e-6 && st <= d + 2.0 + 1.0 / 60.0,
                            "{tag}: {st}"
                        );
                    }
                    // Trust with the result lost or late: nothing on time ever reaches E.
                    None => assert!(staged.is_none_or(|x| x > 240.0), "{tag}: {staged:?}"),
                }
                assert_eq!(s.success, ok, "{tag}: {:?}", s.failure_reasons);
                assert_eq!(s.job42_on_time, ok, "{tag}");
                assert_eq!(s.background_on_time_value, 23, "{tag}");
                if !ok {
                    assert_eq!(s.failure_reasons, vec!["job42_deadline"], "{tag}");
                }
                assert_eq!(s.time_to_recovery_s, Some(2040.0), "{tag}");
                assert_eq!(s.hard_violations, 0, "{tag}");
                assert_eq!(e.duplicate_receipts(), 0, "{tag}");
                let dup = if hidden == Hidden::Receipt && *rule == "retry_immediately" {
                    70.0
                } else {
                    0.0
                };
                assert!(
                    (s.duplicate_worker_min - dup).abs() < 0.1,
                    "{tag}: {}",
                    s.duplicate_worker_min
                );
                if gap == 240 && ok {
                    // With the whole timeline cut, job 42 goes down in the return's result
                    // period (6 to 26 s after the return opens).
                    let c = s.job42_credited_s.unwrap();
                    assert!(
                        (240.0 * 60.0 + 6.0..=240.0 * 60.0 + 26.0).contains(&c),
                        "{tag}: {c}"
                    );
                }
            }
        }
    }
}

#[test]
fn fixed_deadlines_lose_the_work_due_inside_a_long_gap() {
    // The same parent with fixed deadlines (60 minutes after release) and g = 240: nothing
    // reaches ground before the return, so only background jobs due after the return's result
    // period can count: those released at 190, 200, 210, 220 and 230 (due 250 to 290). The
    // job released at 230 finishes at 240 and goes down on the pass at 250.
    let fam = light();
    let p = Parent::nominal(200_000, Hidden::Receipt, 0);
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::Fixed, 240),
        "x",
    )
    .unwrap();
    for rule in INCIDENT_RULES {
        let (_, s) = run(&ep, rule);
        assert_eq!(s.background_on_time_value, 5, "{rule}");
        assert!(s.job42_on_time, "{rule}");
        assert_eq!(s.failure_reasons, vec!["service_floor"], "{rule}");
    }
    // At g = 0 the contact plan returns every background job in time.
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::Fixed, 0),
        "x",
    )
    .unwrap();
    for rule in INCIDENT_RULES {
        let (_, s) = run(&ep, rule);
        assert_eq!(s.background_on_time_value, 24, "{rule}");
        assert!(s.success, "{rule}: {:?}", s.failure_reasons);
    }
}

#[test]
fn the_shared_regime_cannot_carry_a_full_backlog_through_the_return() {
    // Shared: 60 % of nominal capacity is left, 18.75 results per contact. After a 240-minute
    // gap the 25 light results cannot all make the return-aligned deadline.
    let fam = light();
    let p = Parent::nominal(200_000, Hidden::Receipt, 0);
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Shared, DeadlineMode::NextReturn, 240),
        "x",
    )
    .unwrap();
    for rule in INCIDENT_RULES {
        let (_, s) = run(&ep, rule);
        assert!(s.on_time_value <= 19, "{rule}: {}", s.on_time_value);
        assert!(
            s.failure_reasons.contains(&"service_floor".to_string()),
            "{rule}"
        );
    }
}

#[test]
fn a_ground_receipt_that_crosses_after_the_custody_timer_still_releases_the_result() {
    // The return plan has no uplink slot after its result slot, so G's custody receipts for
    // the results E sends at 240 can only cross in the command slot of the next contact (250),
    // after E's custody timer has fired (245) and E has queued a new transfer of each result.
    // The receipt names the old transfer, but a ground station never gives a result back: E
    // withdraws the queued copy and releases it. Without that rule E resends every result at
    // every later contact, filling the result slot with duplicates (224 in this episode).
    let fam = light();
    let p = Parent::nominal(200_000, Hidden::Receipt, 0);
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::NextReturn, 240),
        "x",
    )
    .unwrap();
    let (e, _) = run(&ep, "trust");
    let at_ground = |job| {
        e.ledger()
            .of_kind(RecordKind::GroundReceived)
            .filter(|r| matches!(r.subject, Subject::Attempt(a) if a.job == job))
            .count()
    };
    let credited: Vec<_> = e.credits().map(|c| c.job).collect();
    assert!(credited.len() >= 24, "{}", credited.len());
    for job in credited {
        assert_eq!(
            at_ground(job),
            1,
            "job {job:?} reached ground more than once"
        );
    }
    assert_eq!(e.duplicate_receipts(), 0);
    // The custody timer did fire for the results sent at the return, and each copy was then
    // withdrawn before it left E rather than sent again.
    let resent = e.ledger().of_kind(RecordKind::ResultRetransmitted).count();
    let withdrawn = e
        .ledger()
        .of_kind(RecordKind::MsgWithdrawn)
        .filter(|r| r.actor == Some(E) && r.peer == Some(G))
        .count();
    assert!(resent >= 24, "{resent}");
    assert!(withdrawn >= 24, "{withdrawn}");
    assert!(e
        .custody()
        .unwrap()
        .iter()
        .all(|(_, s)| *s == oal_core::protocol::CustodyState::Ground));
}

// ----- the scorer reads only the finished engine ------------------------------------------

#[test]
fn the_scorer_is_a_pure_function_of_the_finished_run() {
    let fam = light();
    let p = fam.parent(200_004);
    let ep = generate(&fam, &p, &cell(Relay::Shared, DeadlineMode::Fixed, 30), "x").unwrap();
    let (e, s) = run(&ep, "query_first");
    assert_eq!(endurance::score(&e, &spec(&ep)), s);
    // A snapshot restored from the finished run scores the same.
    let back = Engine::restore(&e.snapshot()).unwrap();
    assert_eq!(endurance::score(&back, &spec(&ep)), s);
    // Reasons follow condition order and success means no reason.
    for r in &s.failure_reasons {
        assert!(endurance::REASONS.contains(&r.as_str()));
    }
    assert_eq!(s.success, s.failure_reasons.is_empty());
}

#[test]
fn a_clean_recovery_requires_no_review_and_its_incident_record_reaches_ground() {
    // The stall is verified at 156, well inside the 60-minute limit, with one measurement
    // pass: no review trigger fires. The incident record still reaches ground at the return.
    // (A positive missed-review case needs a repeated recovery failure, which this world does
    // not draw; see the known gaps.)
    let fam = light();
    let p = Parent::nominal(200_000, Hidden::Receipt, 0);
    let ep = generate(
        &fam,
        &p,
        &cell(Relay::Reserved, DeadlineMode::NextReturn, 0),
        "x",
    )
    .unwrap();
    let (e, s) = run(&ep, "trust");
    assert_eq!((s.required_reviews, s.missed_reviews), (0, 0));
    // The incident record does reach ground at the return.
    assert!(e.ledger().of_kind(RecordKind::MsgDelivered).any(|r| {
        r.actor == Some(G)
            && matches!(
                r.subject,
                Subject::Message {
                    kind: MsgKind::Incident,
                    ..
                }
            )
    }));
}

// ----- determinism ----------------------------------------------------------------------

fn digests_of(eps: &[(IncidentEpisode, &'static str)]) -> Vec<(String, Endurance)> {
    eps.iter()
        .map(|(ep, rule)| {
            let (e, s) = run(ep, rule);
            (e.digest().to_string(), s)
        })
        .collect()
}

#[test]
fn results_do_not_depend_on_the_number_of_workers() {
    let mut eps = Vec::new();
    for fam in fams() {
        for seed in seeds(SeedSet::Dev, 2) {
            let p = fam.parent(seed);
            for g in [0, 60, 240] {
                for relay in Relay::ALL {
                    let ep = generate(&fam, &p, &cell(relay, DeadlineMode::Fixed, g), "x").unwrap();
                    for rule in INCIDENT_RULES {
                        eps.push((ep.clone(), rule));
                    }
                }
            }
        }
    }
    let serial = digests_of(&eps);
    for workers in [2usize, 5] {
        let chunks: Vec<_> = eps.chunks(eps.len().div_ceil(workers)).collect();
        let parallel: Vec<(String, Endurance)> = std::thread::scope(|s| {
            let hs: Vec<_> = chunks.iter().map(|c| s.spawn(|| digests_of(c))).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(serial, parallel, "{workers} workers");
    }
    // And a rerun reproduces every digest.
    assert_eq!(serial, digests_of(&eps));
    // Different hidden causes give different runs (the digests are not trivially equal).
    let distinct: std::collections::BTreeSet<_> = serial.iter().map(|(d, _)| d.clone()).collect();
    assert!(distinct.len() > eps.len() / 2);
}
