//! The last-feasible retry deadline (`TimerKind::RetryDeadline`) on the job-42 fixture.
//!
//! The deadline is computed from E's own record with the queue model of the offer estimate:
//! a spare peer's advertised backlog and reservations push its finish later, exactly as they
//! do in the menu E is shown. When no spare peer could still take the job in time, the armed
//! timer is cancelled rather than left to announce a retry that cannot succeed, also after the
//! attempt in doubt has been denied and the job is left open. All times are simulated.

use oal_contract::{
    Action, AssetId, AttemptState, Choice, LocalEventKind, LocalRecord, Policy, Time,
};
use oal_core::{AttemptId, Capture, Engine, JobId, RecordKind, Scenario, Subject};

const D: AssetId = AssetId(999);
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
    run_with(sc, || oal_policy::by_name(policy).expect("known policy"))
}

fn run_with(sc: &Scenario, policy: impl Fn() -> Box<dyn Policy>) -> Engine {
    let mut e = Engine::new(sc, 7, Capture::Off).expect("valid scenario");
    e.run(|_| policy()).expect("run completes");
    e.check_invariants().unwrap();
    e
}

/// `query_deadline`, except that once a peer has denied a copy it defers instead of copying,
/// so the job stays open with no attempt in doubt. A learned or ranking policy may do this; the
/// shipped rules copy as soon as the denial arrives.
struct DeferAfterDenial(Box<dyn Policy>);

impl Policy for DeferAfterDenial {
    fn name(&self) -> &str {
        "defer_after_denial"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let choice = self.0.decide(r);
        let denied = r
            .attempts
            .iter()
            .any(|a| a.peer.is_some() && a.state == AttemptState::Denied);
        if !denied {
            return choice;
        }
        let defer = r.candidates.iter().find(|c| c.action == Action::Defer);
        Choice {
            candidate: defer.map(|c| c.id),
            confidence: None,
        }
    }
}

fn defer_after_denial() -> Box<dyn Policy> {
    Box::new(DeferAfterDenial(
        oal_policy::by_name("query_deadline").expect("known policy"),
    ))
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
    busy_from(load(&["hidden=late"]), release, &[F])
}

/// `sc` with a competing 70-minute job on each of `holders`, released at `release` (ids from
/// 50). Each holder's adverts carry the backlog from then on.
fn busy_from(mut sc: Scenario, release: Time, holders: &[AssetId]) -> Scenario {
    for (i, holder) in holders.iter().enumerate() {
        let mut j = sc.jobs[0].clone();
        j.id = JobId(50 + i as u64);
        j.holder = *holder;
        j.release = release;
        j.deadline = min(200);
        j.input_bytes = 1;
        j.result_bytes = 1;
        sc.jobs.push(j);
    }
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

/// With `hidden=lost`, D answers E's status query at minute 26 with `InputMissing`: the copy on
/// D is denied and, under a policy that defers after the denial, job 42 stays open with no
/// attempt in doubt. D and F are idle, so the deadline armed at the receipt timeout still stands
/// and fires at minute 43: a denial alone neither cancels nor moves it.
#[test]
fn a_denied_attempt_keeps_a_feasible_retry_deadline() {
    let e = run_with(&load(&["hidden=lost"]), defer_after_denial);
    assert_eq!(deadlines(&e), vec![min(43)]);
}

/// As above, but D and F each take a 70-minute job of their own at minute 30, after the denial,
/// and their adverts show the backlog. The armed deadline is re-evaluated as it would be for a
/// job whose receipt is still in doubt, and cancelled because no spare peer could still take
/// job 42 in time. Before the fix only jobs with an attempt in doubt were re-evaluated, so the
/// stale timer kept minute 43 and fired.
#[test]
fn an_armed_retry_deadline_is_cancelled_after_a_denial_when_no_spare_peer_remains_feasible() {
    let sc = busy_from(load(&["hidden=lost"]), min(30), &[D, F]);
    let e = run_with(&sc, defer_after_denial);
    assert_eq!(deadlines(&e), Vec::<Time>::new());
    // The cancellation follows the estimate, not the denial: with only F busy, D (whose copy
    // was denied, so it holds no live attempt) can still take the job by minute 44.
    let sc = busy_from(load(&["hidden=lost"]), min(30), &[F]);
    assert_eq!(deadlines(&run_with(&sc, defer_after_denial)), vec![min(43)]);
}

/// A deadline that lands exactly on the instant it is computed is due, not past. With the
/// margin set so that the last feasible start less the margin is the receipt-timeout instant
/// itself, the deadline fires then, once, and the rule copies to F at that instant. Before the
/// fix a deadline equal to the current time was treated as already past and dropped, and every
/// later re-evaluation found it in the past, so the last chance to retry was never announced.
#[test]
fn a_retry_deadline_that_lands_on_the_current_instant_fires_then() {
    let sc = load(&["hidden=late"]);
    let e = run(&sc, "query_deadline");
    let t0 = e
        .ledger()
        .of_kind(RecordKind::ReceiptTimeout)
        .find(|r| r.actor == Some(E))
        .map(|r| r.time)
        .expect("E's receipt for job 42 times out");
    // The default margin is one minute before the minute-44 last feasible start.
    assert_eq!(deadlines(&e), vec![min(43)]);
    assert!(t0 < min(43), "receipt timeout at {t0:?}");
    let mut sc = sc;
    sc.protocol.retry_margin = min(44).saturating_since(t0);
    let e = run(&sc, "query_deadline");
    assert_eq!(deadlines(&e), vec![t0]);
    assert_eq!(copies_to_f(&e).first().map(|c| c.0), Some(t0));
}

/// `query_deadline`, except that at a decision taken at the instant of its own retry deadline
/// it asks the peer in doubt for status again (or defers) instead of copying, so the job stays
/// open at that instant. It does so at most `left` times, so that a deadline firing again and
/// again would still end.
struct QueryAtDeadline {
    rule: Box<dyn Policy>,
    left: u32,
}

impl Policy for QueryAtDeadline {
    fn name(&self) -> &str {
        "query_at_deadline"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let at_deadline = r
            .history
            .iter()
            .any(|ev| ev.kind == LocalEventKind::RetryDeadline && ev.at == r.now);
        if !at_deadline || self.left == 0 {
            return self.rule.decide(r);
        }
        self.left -= 1;
        let pick = r
            .candidates
            .iter()
            .find(|c| matches!(c.action, Action::Query { .. }))
            .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer));
        Choice {
            candidate: pick.map(|c| c.id),
            confidence: None,
        }
    }
}

/// A deadline that lands on the current instant fires there once (`retry_fired`), however
/// often the job's deadline is re-evaluated at that instant. Here the deadline is minute 40
/// (the minute-44 last feasible start less a 4-minute margin), and D, the peer in doubt,
/// releases a job of its own at minute 40, so its changed advertisement reaches E at that
/// instant, after the deadline has fired, and re-evaluates E's deadline there. E keeps the job
/// open at the deadline (it queries instead of copying), so without the once-only guard the
/// re-evaluation arms the deadline again for the current instant and it fires a second time
/// (review finding: no test held the guard).
#[test]
fn a_retry_deadline_on_the_current_instant_fires_only_once_when_the_job_stays_open() {
    let mut sc = busy_from(load(&["hidden=late"]), min(40), &[D]);
    sc.protocol.retry_margin = min(4).saturating_since(min(0));
    let e = run_with(&sc, || {
        Box::new(QueryAtDeadline {
            rule: oal_policy::by_name("query_deadline").expect("known policy"),
            left: 3,
        })
    });
    // E kept the job open at the deadline instant: its copy to F comes later.
    assert!(
        copies_to_f(&e).iter().all(|c| c.0 > min(40)),
        "{:?}",
        copies_to_f(&e)
    );
    assert_eq!(
        deadlines(&e),
        vec![min(40)],
        "the deadline fires exactly once"
    );
}
