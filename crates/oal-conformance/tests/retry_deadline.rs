//! The last-feasible retry deadline (`TimerKind::RetryDeadline`) on the job-42 fixture.
//!
//! The deadline is computed from E's own record with the queue model of the offer estimate:
//! a spare peer's advertised backlog and reservations push its finish later, exactly as they
//! do in the menu E is shown. When no spare peer could still take the job in time, the armed
//! timer is cancelled rather than left to announce a retry that cannot succeed. All times are
//! simulated.

use oal_contract::{AssetId, Time};
use oal_core::{AttemptId, Capture, Engine, JobId, RecordKind, Scenario, Subject};

const E: AssetId = AssetId(42);
const F: AssetId = AssetId(1);
const JOB: JobId = JobId(42);

fn min(m: i64) -> Time {
    Time::mins(m)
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
    e.check_invariants().unwrap();
    e
}

fn deadlines(e: &Engine) -> Vec<Time> {
    e.ledger()
        .of_kind(RecordKind::RetryDeadline)
        .filter(|r| r.actor == Some(E))
        .map(|r| r.time)
        .collect()
}

/// Copies of job 42 that E assigned to F, with their times.
fn copies_to_f(e: &Engine) -> Vec<(Time, AttemptId)> {
    e.ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .filter(|r| r.actor == Some(E) && r.peer == Some(F))
        .filter_map(|r| match r.subject {
            Subject::Attempt(a) if a.job == JOB => Some((r.time, a)),
            _ => None,
        })
        .collect()
}

/// F with a competing 70-minute job of its own released at `release`. F's adverts carry the
/// backlog from then on.
fn f_busy_from(release: Time) -> Scenario {
    let mut sc = load(&["hidden=late"]);
    let mut j = sc.jobs[0].clone();
    j.id = JobId(50);
    j.holder = F;
    j.release = release;
    j.deadline = min(200);
    j.input_bytes = 1;
    j.result_bytes = 1;
    sc.jobs.push(j);
    sc
}

/// With F idle, E's receipt timeout arms the deadline from its forecast: the last feasible
/// start is minute 44 (5 min input, 70 min service, 1 min back by the minute-120 contact), so
/// the rule retries at minute 43.
#[test]
fn an_idle_spare_peer_keeps_the_retry_deadline_at_minute_43() {
    let e = run(&load(&["hidden=late"]), "query_deadline");
    assert_eq!(deadlines(&e), vec![min(43)]);
    assert_eq!(copies_to_f(&e).first().map(|c| c.0), Some(min(43)));
}

/// F runs its own 70-minute job from minute 0 and advertises the backlog. A copy offered to F
/// at any time from minute 25 would finish there long after the contact (E's own menu shows the
/// offer staged near minute 141), so no retry deadline is armed and the rule sends no copy at
/// minute 43. Before the fix the deadline ignored the backlog and fired at 43 as if F were idle.
#[test]
fn the_retry_deadline_counts_the_spare_peers_advertised_backlog() {
    let e = run(&f_busy_from(Time::ZERO), "query_deadline");
    assert_eq!(deadlines(&e), Vec::<Time>::new());
    assert!(
        copies_to_f(&e).iter().all(|(t, _)| *t != min(43)),
        "{:?}",
        copies_to_f(&e)
    );
}

/// F is idle when E's receipt times out, so the deadline is armed for minute 43. F's own job
/// arrives at minute 30 and its advert shows the backlog: the armed timer is cancelled, because
/// no spare peer could still take job 42 in time. Before the fix the timer stayed armed and
/// fired at minute 43.
#[test]
fn an_armed_retry_deadline_is_cancelled_when_no_spare_peer_remains_feasible() {
    let e = run(&f_busy_from(min(30)), "query_deadline");
    assert_eq!(deadlines(&e), Vec::<Time>::new());
    assert!(
        copies_to_f(&e).iter().all(|(t, _)| *t != min(43)),
        "{:?}",
        copies_to_f(&e)
    );
}
