//! An incident rule with worker placement held at a fixed placement rule.
//!
//! Experiment B (protocol OAL-CPU-01, section 3) compares the four incident rules while holding
//! worker placement at the frozen strongest rule `R*`. A [`Held`] policy routes each record by
//! the state of its job:
//!
//! - **Fresh** (no peer attempt yet; only the node's own aborted local attempts, if any): the
//!   placement rule decides, exactly as it would alone.
//! - **Otherwise** (a peer attempt exists): the incident rule decides what to do about it.
//!
//! The name is `incident@placement`, for example `query_deadline@greedy_pull`. Each part is
//! built with [`crate::by_name`], so a tuned placement spec such as
//! `resource_aware[stale=0,commit=120]` works on the right.

use oal_contract::{AttemptState, Choice, LocalRecord, Policy};

/// The incident rules, in the protocol's order.
pub const INCIDENT_RULES: [&str; 4] = [
    "trust",
    "retry_immediately",
    "query_first",
    "query_deadline",
];

/// A fresh job has no peer attempt, and every local attempt was aborted.
pub fn is_fresh(r: &LocalRecord) -> bool {
    r.attempts
        .iter()
        .all(|a| a.peer.is_none() && a.state == AttemptState::Denied)
}

/// An incident rule with placement held at another rule.
pub struct Held {
    name: String,
    incident: Box<dyn Policy>,
    placement: Box<dyn Policy>,
}

impl Held {
    pub fn new(incident: Box<dyn Policy>, placement: Box<dyn Policy>, name: String) -> Held {
        Held {
            name,
            incident,
            placement,
        }
    }
}

impl Policy for Held {
    fn name(&self) -> &str {
        &self.name
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        if is_fresh(r) {
            self.placement.decide(r)
        } else {
            self.incident.decide(r)
        }
    }
}

/// The composite name for an incident rule and a placement spec.
pub fn name(incident: &str, placement: &str) -> String {
    format!("{incident}@{placement}")
}

/// Builds `incident@placement`; `None` unless both parts are known and the left one is an
/// incident rule.
pub fn by_name(raw: &str) -> Option<Box<dyn Policy>> {
    let (inc, place) = raw.split_once('@')?;
    let inc_norm = inc.replace('-', "_");
    let inc_norm = if inc_norm == "query_with_deadline" {
        "query_deadline".to_string()
    } else {
        inc_norm
    };
    if !INCIDENT_RULES.contains(&inc_norm.as_str()) || place.contains('@') {
        return None;
    }
    let incident = crate::by_name(&inc_norm)?;
    let placement = crate::by_name(place)?;
    Some(Box::new(Held::new(
        incident,
        placement,
        name(&inc_norm, place),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oal_contract::estimate::placement_menu;
    use oal_contract::testutil::{chosen, sample_record};
    use oal_contract::{Action, AttemptView, PeerAlias, Time};

    #[test]
    fn names_parse_and_unknown_parts_are_refused() {
        for r in INCIDENT_RULES {
            let p = by_name(&name(r, "greedy_pull")).unwrap();
            assert_eq!(p.name(), format!("{r}@greedy_pull"));
        }
        assert!(by_name("query-with-deadline@greedy_pull").is_some());
        assert!(by_name("greedy_pull@trust").is_none());
        assert!(by_name("trust@oracle").is_none());
        assert!(by_name("trust").is_none());
        assert!(crate::by_name("query_deadline@greedy_pull").is_some());
    }

    #[test]
    fn fresh_jobs_follow_placement_and_incidents_follow_the_rule() {
        let mut r = sample_record();
        r.own.busy = 0;
        r.own.backlog = oal_contract::Dur::ZERO;
        r.candidates = placement_menu(&r).0;
        // Fresh: the placement rule (greedy_pull runs it here when idle).
        let mut p = by_name("trust@greedy_pull").unwrap();
        assert_eq!(chosen(&r, p.decide(&r)), Some(Action::RunLocal));
        // A peer attempt with no receipt: trust waits where greedy_pull alone might copy.
        r.own.mode = oal_contract::Mode::Limited;
        r.attempts = vec![AttemptView {
            peer: Some(PeerAlias(0)),
            sent: Time::mins(15),
            state: AttemptState::Unknown,
            evidence_at: None,
            query_pending: false,
        }];
        r.job.copies_outstanding = 1;
        r.candidates = placement_menu(&r).0;
        assert!(!is_fresh(&r));
        assert_eq!(chosen(&r, p.decide(&r)), Some(Action::Defer));
    }
}
