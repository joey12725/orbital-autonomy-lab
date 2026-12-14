//! Incident rules: four answers to a missing receipt.
//!
//! A node gave a job to a peer and the receipt did not come back. The node cannot tell a lost
//! receipt from a lost input. Each rule reads the [`LocalRecord`] and picks a menu entry; none
//! acts outside the menu.
//!
//! | Rule | On a missing receipt |
//! |---|---|
//! | [`QueryFirst`] | Query the worker. Copy elsewhere on a negative reply or a query timeout |
//! | [`RetryImmediately`] | Copy to another peer as soon as one is on the menu |
//! | [`Trust`] | Wait. Never a second copy |
//! | [`QueryWithDeadline`] | Query, and copy on a negative reply or the retry-deadline trigger, whichever comes first |
//!
//! Shared placement: a job with no attempt, or whose only attempts are its own aborted local
//! ones, is fresh. A fresh job runs here when that is on the menu and a worker is idle,
//! otherwise goes to the offer with the earliest estimated staging time, otherwise waits. A
//! copy never goes to a peer that already denied the job, and each rule makes at most one copy:
//! a second peer attempt ends the incident for the rule, so a later reply cannot trigger
//! another.

use oal_contract::{
    Action, AttemptState, Choice, JobAlias, LocalEventKind, LocalRecord, Policy, Time, Trigger,
};
use std::collections::BTreeSet;

fn find(r: &LocalRecord, a: Action) -> Option<u8> {
    r.candidates.iter().find(|c| c.action == a).map(|c| c.id)
}

fn defer(r: &LocalRecord) -> Choice {
    Choice {
        candidate: find(r, Action::Defer),
        confidence: None,
    }
}

/// No peer attempt yet: nothing but the node's own aborted local attempts, if any.
fn is_fresh(r: &LocalRecord) -> bool {
    r.attempts
        .iter()
        .all(|a| a.peer.is_none() && a.state == AttemptState::Denied)
}

fn peer_attempts(r: &LocalRecord) -> usize {
    r.attempts.iter().filter(|a| a.peer.is_some()).count()
}

/// The offer with the earliest estimated staging time, skipping peers that denied the job.
/// Ties go to the lower menu index.
fn earliest_offer(r: &LocalRecord) -> Option<u8> {
    let denied: Vec<_> = r
        .attempts
        .iter()
        .filter(|a| a.state == AttemptState::Denied)
        .filter_map(|a| a.peer)
        .collect();
    let mut best: Option<(Time, u8)> = None;
    for c in &r.candidates {
        let Action::Offer { peer, .. } = c.action else {
            continue;
        };
        if denied.contains(&peer) {
            continue;
        }
        let t = c.estimate.staged.or(c.estimate.finish).unwrap_or(Time::MAX);
        if best.is_none_or(|(bt, _)| t < bt) {
            best = Some((t, c.id));
        }
    }
    best.map(|(_, id)| id)
}

/// Placement of a fresh job.
fn place_fresh(r: &LocalRecord) -> Choice {
    let own = &r.own;
    if own.busy < own.workers && own.queue_len == 0 {
        if let Some(id) = find(r, Action::RunLocal) {
            return Choice::pick(id);
        }
    }
    match earliest_offer(r) {
        Some(id) => Choice::pick(id),
        None => defer(r),
    }
}

/// A copy to another peer when one is on the menu, else wait. At most one copy.
fn copy_or_defer(r: &LocalRecord) -> Choice {
    if peer_attempts(r) >= 2 {
        return defer(r);
    }
    match earliest_offer(r) {
        Some(id) => Choice::pick(id),
        None => defer(r),
    }
}

/// The first unconfirmed peer attempt and its query entry on the menu.
fn query_entry(r: &LocalRecord) -> Option<u8> {
    r.candidates.iter().find_map(|c| match c.action {
        Action::Query { peer } => r
            .attempts
            .iter()
            .any(|a| a.peer == Some(peer) && a.state == AttemptState::Unknown)
            .then_some(c.id),
        _ => None,
    })
}

fn history_has(r: &LocalRecord, kinds: &[LocalEventKind]) -> bool {
    r.history
        .iter()
        .any(|e| e.job == Some(r.job.alias) && kinds.contains(&e.kind))
}

/// The incident needs action: a peer attempt is unconfirmed or denied and none is confirmed
/// or complete.
fn unresolved(r: &LocalRecord) -> bool {
    let peers = || r.attempts.iter().filter(|a| a.peer.is_some());
    let settled =
        peers().any(|a| matches!(a.state, AttemptState::Confirmed | AttemptState::Completed));
    !settled && peers().any(|a| matches!(a.state, AttemptState::Unknown | AttemptState::Denied))
}

fn denied_peer(r: &LocalRecord) -> bool {
    r.attempts
        .iter()
        .any(|a| a.peer.is_some() && a.state == AttemptState::Denied)
}

/// Remembers which jobs this node has queried, in case the history window drops the event.
#[derive(Clone, Debug, Default)]
struct Queried(BTreeSet<JobAlias>);

impl Queried {
    fn before(&self, r: &LocalRecord) -> bool {
        self.0.contains(&r.job.alias)
            || r.attempts.iter().any(|a| a.query_pending)
            || history_has(
                r,
                &[
                    LocalEventKind::QuerySent,
                    LocalEventKind::StatusReply,
                    LocalEventKind::QueryTimeout,
                ],
            )
    }
    fn note(&mut self, r: &LocalRecord) {
        self.0.insert(r.job.alias);
    }
}

/// Query the worker; copy elsewhere on a negative reply or a query timeout.
#[derive(Clone, Debug, Default)]
pub struct QueryFirst {
    queried: Queried,
}

impl Policy for QueryFirst {
    fn name(&self) -> &str {
        "query_first"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        if is_fresh(r) {
            return place_fresh(r);
        }
        if !unresolved(r) {
            return defer(r);
        }
        let timed_out =
            r.trigger == Trigger::QueryTimeout || history_has(r, &[LocalEventKind::QueryTimeout]);
        if denied_peer(r) || timed_out {
            return copy_or_defer(r);
        }
        if !self.queried.before(r) {
            if let Some(id) = query_entry(r) {
                self.queried.note(r);
                return Choice::pick(id);
            }
        }
        defer(r)
    }
}

/// Copy to another peer as soon as one is on the menu.
#[derive(Clone, Debug, Default)]
pub struct RetryImmediately;

impl Policy for RetryImmediately {
    fn name(&self) -> &str {
        "retry_immediately"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        if is_fresh(r) {
            return place_fresh(r);
        }
        if !unresolved(r) {
            return defer(r);
        }
        copy_or_defer(r)
    }
}

/// Trust the first placement: never a second copy.
#[derive(Clone, Debug, Default)]
pub struct Trust;

impl Policy for Trust {
    fn name(&self) -> &str {
        "trust"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        if is_fresh(r) {
            return place_fresh(r);
        }
        defer(r)
    }
}

/// Query; copy on a negative reply or at the retry deadline, whichever comes first.
#[derive(Clone, Debug, Default)]
pub struct QueryWithDeadline {
    queried: Queried,
}

impl Policy for QueryWithDeadline {
    fn name(&self) -> &str {
        "query_deadline"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        if is_fresh(r) {
            return place_fresh(r);
        }
        if !unresolved(r) {
            return defer(r);
        }
        let deadline =
            r.trigger == Trigger::RetryDeadline || history_has(r, &[LocalEventKind::RetryDeadline]);
        if denied_peer(r) || deadline {
            return copy_or_defer(r);
        }
        if !self.queried.before(r) {
            if let Some(id) = query_entry(r) {
                self.queried.note(r);
                return Choice::pick(id);
            }
        }
        defer(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oal_contract::estimate::placement_menu;
    use oal_contract::testutil::{chosen, sample_record};
    use oal_contract::{AttemptView, LocalEvent, PeerAlias};

    const D: PeerAlias = PeerAlias(0);
    const F: PeerAlias = PeerAlias(1);

    /// E at minute 25: the input went to D over 15-20 and no receipt came back.
    fn missing_receipt(trigger: Trigger) -> LocalRecord {
        let mut r = sample_record();
        r.now = Time::mins(25);
        r.trigger = trigger;
        r.own.busy = 0;
        r.own.backlog = oal_contract::Dur::ZERO;
        r.own.mode = oal_contract::Mode::Limited;
        r.attempts = vec![
            AttemptView {
                peer: None,
                sent: Time::ZERO,
                state: AttemptState::Denied,
                evidence_at: Some(Time::mins(12)),
                query_pending: false,
            },
            AttemptView {
                peer: Some(D),
                sent: Time::mins(15),
                state: AttemptState::Unknown,
                evidence_at: None,
                query_pending: false,
            },
        ];
        r.job.copies_outstanding = 1;
        r.candidates = placement_menu(&r).0;
        r
    }

    fn set(r: &mut LocalRecord, peer: PeerAlias, state: AttemptState) {
        r.attempts
            .iter_mut()
            .find(|a| a.peer == Some(peer))
            .unwrap()
            .state = state;
        r.job.copies_outstanding = r
            .attempts
            .iter()
            .filter(|a| matches!(a.state, AttemptState::Unknown | AttemptState::Confirmed))
            .count() as u8;
        r.candidates = placement_menu(r).0;
    }

    fn event(r: &mut LocalRecord, kind: LocalEventKind) {
        r.history.push(LocalEvent {
            at: r.now,
            kind,
            peer: Some(D),
            job: Some(r.job.alias),
        });
    }

    fn copy(peer: PeerAlias, duplicate: bool) -> Option<Action> {
        Some(Action::Offer { peer, duplicate })
    }

    #[test]
    fn fresh_jobs_run_here_when_idle_or_go_to_the_earliest_peer() {
        let mut r = sample_record();
        r.own.busy = 0;
        r.own.backlog = oal_contract::Dur::ZERO;
        r.candidates = placement_menu(&r).0;
        assert_eq!(
            chosen(&r, QueryFirst::default().decide(&r)),
            Some(Action::RunLocal)
        );
        // Limited mode takes RunLocal off the menu; an aborted local attempt keeps the job fresh.
        r.own.mode = oal_contract::Mode::Limited;
        r.attempts.push(AttemptView {
            peer: None,
            sent: Time::ZERO,
            state: AttemptState::Denied,
            evidence_at: None,
            query_pending: false,
        });
        r.candidates = placement_menu(&r).0;
        for mut p in all() {
            assert_eq!(chosen(&r, p.decide(&r)), copy(D, false), "{}", p.name());
        }
    }

    fn all() -> Vec<Box<dyn Policy>> {
        vec![
            Box::new(QueryFirst::default()),
            Box::new(RetryImmediately),
            Box::new(Trust),
            Box::new(QueryWithDeadline::default()),
        ]
    }

    #[test]
    fn the_receipt_timeout_round_queries_or_waits() {
        // Round 0 at minute 25: F is not linked yet, so the menu is Query D and Defer.
        let mut r = missing_receipt(Trigger::ReceiptTimeout);
        r.peers[1].link = oal_contract::LinkState::Down;
        r.candidates = placement_menu(&r).0;
        let q = Some(Action::Query { peer: D });
        assert_eq!(chosen(&r, QueryFirst::default().decide(&r)), q);
        assert_eq!(chosen(&r, QueryWithDeadline::default().decide(&r)), q);
        assert_eq!(chosen(&r, RetryImmediately.decide(&r)), Some(Action::Defer));
        assert_eq!(chosen(&r, Trust.decide(&r)), Some(Action::Defer));
    }

    #[test]
    fn the_advert_round_copies_only_for_retry_immediately() {
        let mut r = missing_receipt(Trigger::Advert);
        r.attempts[1].query_pending = true;
        event(&mut r, LocalEventKind::QuerySent);
        r.candidates = placement_menu(&r).0;
        assert_eq!(chosen(&r, RetryImmediately.decide(&r)), copy(F, true));
        assert_eq!(
            chosen(&r, QueryFirst::default().decide(&r)),
            Some(Action::Defer)
        );
        assert_eq!(
            chosen(&r, QueryWithDeadline::default().decide(&r)),
            Some(Action::Defer)
        );
        assert_eq!(chosen(&r, Trust.decide(&r)), Some(Action::Defer));
    }

    #[test]
    fn a_negative_reply_copies_once_and_never_to_the_denier() {
        let mut r = missing_receipt(Trigger::StatusReply);
        event(&mut r, LocalEventKind::QuerySent);
        event(&mut r, LocalEventKind::StatusReply);
        set(&mut r, D, AttemptState::Denied);
        for mut p in [
            Box::new(QueryFirst::default()) as Box<dyn Policy>,
            Box::new(QueryWithDeadline::default()),
        ] {
            assert_eq!(chosen(&r, p.decide(&r)), copy(F, false), "{}", p.name());
        }
        assert_eq!(chosen(&r, Trust.decide(&r)), Some(Action::Defer));
        // With the copy made, a later reply triggers nothing more.
        r.attempts.push(AttemptView {
            peer: Some(F),
            sent: r.now,
            state: AttemptState::Unknown,
            evidence_at: None,
            query_pending: false,
        });
        r.candidates = placement_menu(&r).0;
        for mut p in all() {
            assert_ne!(
                chosen(&r, p.decide(&r)).map(|a| a.name()),
                Some("offer"),
                "{}",
                p.name()
            );
        }
    }

    #[test]
    fn the_deadline_copies_only_for_query_with_deadline() {
        let mut r = missing_receipt(Trigger::RetryDeadline);
        r.now = Time::mins(43);
        r.attempts[1].query_pending = true;
        event(&mut r, LocalEventKind::QuerySent);
        event(&mut r, LocalEventKind::RetryDeadline);
        r.candidates = placement_menu(&r).0;
        assert_eq!(
            chosen(&r, QueryWithDeadline::default().decide(&r)),
            copy(F, true)
        );
        assert_eq!(
            chosen(&r, QueryFirst::default().decide(&r)),
            Some(Action::Defer)
        );
        // A confirmed attempt makes the deadline moot.
        set(&mut r, D, AttemptState::Confirmed);
        assert_eq!(
            chosen(&r, QueryWithDeadline::default().decide(&r)),
            Some(Action::Defer)
        );
    }

    #[test]
    fn a_query_timeout_copies_for_query_first() {
        let mut r = missing_receipt(Trigger::QueryTimeout);
        event(&mut r, LocalEventKind::QuerySent);
        event(&mut r, LocalEventKind::QueryTimeout);
        assert_eq!(chosen(&r, QueryFirst::default().decide(&r)), copy(F, true));
    }

    #[test]
    fn rules_only_pick_menu_entries() {
        for trigger in [
            Trigger::ReceiptTimeout,
            Trigger::Advert,
            Trigger::StatusReply,
            Trigger::QueryTimeout,
            Trigger::RetryDeadline,
        ] {
            let r = missing_receipt(trigger);
            for mut p in all() {
                let c = p.decide(&r);
                let id = c.candidate.expect("never abstains");
                assert!((id as usize) < r.candidates.len());
            }
        }
    }
}
