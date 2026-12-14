//! Record ablations: transforms of the local record that any policy can be wrapped with.
//!
//! An ablation removes one kind of information from the record and recomputes every candidate
//! estimate from what is left, keeping the menu's actions and indices. The wrapped policy then
//! decides on the reduced record, and its choice indexes the unchanged engine menu. This tests
//! what a policy actually uses (`docs/network-split.md`, "Which comparisons would be
//! convincing?", and protocol OAL-CPU-01 section 4, "Ablations"):
//!
//! | Ablation | Removed |
//! |---|---|
//! | `no_msgs` | Received neighbour-state evidence: every capacity advertisement (and so every advertised route and every advert-derived estimate), each neighbour's last-heard time, the local history before the decision instant (see below), and the advert trigger. Offer estimates are recomputed with an unknown backlog, so an offer has no finish, staging or slack estimate and no information age; its transfer energy, which uses only provisioned link rates, stays. The menu stays the engine's: an offer still shows that a linked neighbour exists and has workers. Attempt evidence about the node's own jobs stays. |
//! | `no_fresh` | Freshness: every message-derived date is replaced by a fixed nominal age of [`NOMINAL_AGE`] (30 s): advertisement sample and receipt times, last-heard times, attempt evidence times and forecast issue times. The local history keeps only the non-advert events of the decision instant (see below). Advert contents stay. Every candidate estimate is recomputed from the dated-at-30-s record, so the estimator's `advert.sampled + backlog` term cannot carry the real age. |
//!
//! **History.** The record's history is a window of the newest [`oal_contract::MAX_HISTORY`]
//! events. Which earlier events fit in it depends on how many advertisements arrived and when,
//! so removing only the advert events would leave a window whose length and contents still
//! encode message timing (an engine record at advert age 2 s keeps four local events where the
//! same record at 90 s keeps six). Both treatments therefore keep only the local events of the
//! decision instant itself (for example the releases that raised the decision), which no
//! message timing can move into or out of the window.
//!
//! [`Ablated`] wraps a policy. Under `no_msgs` a decision raised by an advert arrival is answered
//! with `Defer` without consulting the inner policy, so the timing of advert-raised decisions
//! cannot reach it either (review finding `families-no-msgs-advert-side-channel`). Experiment C
//! does not rely on that rule: its focal decision is raised by a job release for every policy
//! (ruling 6), and the projection of a release-raised record is the same with or without it.
//!
//! [`project`] is the same transform by treatment name, for learners outside Rust
//! (`full`, `no_fresh`, `no_msgs`), so a learner's input, its fallback rule's input and its
//! training rows are produced by one function.

use oal_contract::estimate::estimate;
use oal_contract::{Action, Choice, Dur, LocalEventKind, LocalRecord, Policy, Trigger};

/// The nominal message age the `no_fresh` treatment dates every message-derived value with
/// (protocol OAL-CPU-01 section 4: "recompute dependent estimates using a fixed nominal age of
/// 30 seconds").
pub const NOMINAL_AGE: Dur = Dur::secs(30);

/// One record transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ablation {
    /// Remove neighbour messages.
    NoNeighbourMessages,
    /// Remove freshness fields.
    NoFreshness,
}

impl Ablation {
    pub fn name(self) -> &'static str {
        match self {
            Ablation::NoNeighbourMessages => "no_msgs",
            Ablation::NoFreshness => "no_fresh",
        }
    }

    pub fn parse(s: &str) -> Result<Ablation, String> {
        match s {
            "no_msgs" => Ok(Ablation::NoNeighbourMessages),
            "no_fresh" => Ok(Ablation::NoFreshness),
            x => Err(format!("unknown ablation `{x}`; known: no_msgs, no_fresh")),
        }
    }

    /// The transformed record, with candidate estimates recomputed from it.
    pub fn apply(self, r: &LocalRecord) -> LocalRecord {
        let mut out = r.clone();
        let now = r.now;
        match self {
            Ablation::NoNeighbourMessages => {
                for p in &mut out.peers {
                    p.advert = None;
                    p.last_heard = None;
                }
                out.history
                    .retain(|e| e.at == now && e.kind != LocalEventKind::Advert);
                // The arrival that raised the decision is itself neighbour evidence.
                if out.trigger == Trigger::Advert {
                    out.trigger = Trigger::Continue;
                }
            }
            Ablation::NoFreshness => {
                let nominal = Dated::new(now);
                for p in &mut out.peers {
                    if let Some(a) = p.advert.as_mut() {
                        a.sampled = nominal.at();
                        a.received = nominal.at();
                    }
                    if p.last_heard.is_some() {
                        p.last_heard = Some(nominal.at());
                    }
                }
                for a in &mut out.attempts {
                    if a.evidence_at.is_some() {
                        a.evidence_at = Some(nominal.at().max(a.sent));
                    }
                }
                for f in &mut out.forecasts {
                    f.issued = nominal.at();
                }
                out.history
                    .retain(|e| e.at == now && e.kind != LocalEventKind::Advert);
            }
        }
        let snapshot = out.clone();
        for c in &mut out.candidates {
            c.estimate = estimate(&snapshot, &c.action);
        }
        out
    }
}

/// The nominal sample time: the decision time less [`NOMINAL_AGE`].
struct Dated(oal_contract::Time);

impl Dated {
    fn new(now: oal_contract::Time) -> Dated {
        Dated(oal_contract::Time(now.0.saturating_sub(NOMINAL_AGE.0)))
    }
    fn at(&self) -> oal_contract::Time {
        self.0
    }
}

/// The record a learner under `treatment` sees: `full` (unchanged), `no_fresh` or `no_msgs`.
pub fn project(r: &LocalRecord, treatment: &str) -> Result<LocalRecord, String> {
    match treatment {
        "full" => Ok(r.clone()),
        x => Ok(Ablation::parse(x)?.apply(r)),
    }
}

/// A policy that decides on an ablated record.
pub struct Ablated {
    inner: Box<dyn Policy>,
    ablations: Vec<Ablation>,
    name: String,
}

impl Ablated {
    pub fn new(inner: Box<dyn Policy>, ablations: Vec<Ablation>) -> Ablated {
        let mut name = inner.name().to_string();
        for a in &ablations {
            name.push('+');
            name.push_str(a.name());
        }
        Ablated {
            inner,
            ablations,
            name,
        }
    }
}

impl Policy for Ablated {
    fn name(&self) -> &str {
        &self.name
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        // Without neighbour messages, a decision an advert raised is not shown to the inner
        // policy: its timing alone would carry the neighbour's advertised state.
        if r.trigger == Trigger::Advert && self.ablations.contains(&Ablation::NoNeighbourMessages) {
            return Choice {
                candidate: r
                    .candidates
                    .iter()
                    .find(|c| c.action == Action::Defer)
                    .map(|c| c.id),
                confidence: None,
            };
        }
        let mut rec = r.clone();
        for a in &self.ablations {
            rec = a.apply(&rec);
        }
        let c = self.inner.decide(&rec);
        // The menu is unchanged, so the index is valid on the engine's record.
        debug_assert!(c
            .candidate
            .is_none_or(|i| (i as usize) < r.candidates.len()));
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oal_contract::estimate::placement_menu;
    use oal_contract::testutil::{chosen, sample_record};
    use oal_contract::{Action, Dur, LocalEvent, PeerAlias, Time};

    #[test]
    fn no_msgs_removes_adverts_and_their_estimates() {
        let r = sample_record();
        let a = Ablation::NoNeighbourMessages.apply(&r);
        assert!(a
            .peers
            .iter()
            .all(|p| p.advert.is_none() && p.last_heard.is_none()));
        assert!(a.history.iter().all(|e| e.kind != LocalEventKind::Advert));
        assert_eq!(a.candidates.len(), r.candidates.len());
        for (x, y) in a.candidates.iter().zip(&r.candidates) {
            assert_eq!((x.id, x.action), (y.id, y.action));
        }
        let o = a
            .candidates
            .iter()
            .find(|c| matches!(c.action, Action::Offer { .. }))
            .unwrap();
        assert_eq!(o.estimate.finish, None);
        assert_eq!(o.estimate.info_age, None);
    }

    /// A record at 100 s whose peer p1's advert says `backlog` and was sampled `age` ago, with
    /// the advert event in the history at its arrival.
    fn dated(age_s: i64, backlog_s: i64, spare: u8) -> LocalRecord {
        let mut r = sample_record();
        r.now = Time::secs(100);
        r.due = Time::secs(100);
        let at = Time::secs(100 - age_s);
        let p = &mut r.peers[1];
        let a = p.advert.as_mut().unwrap();
        a.sampled = at;
        a.received = at;
        a.backlog = Dur::secs(backlog_s);
        a.spare_slots = spare;
        a.queue = u16::from(spare == 0);
        p.last_heard = Some(at);
        r.history.push(LocalEvent {
            at,
            kind: LocalEventKind::Advert,
            peer: Some(PeerAlias(1)),
            job: None,
        });
        r.history.sort_by_key(|e| e.at);
        r.candidates = placement_menu(&r).0;
        r
    }

    #[test]
    fn a_forbidden_age_change_cannot_alter_the_no_fresh_input() {
        // Paired records: the same advert content, sampled 2 s or 90 s before the decision.
        for (backlog, spare) in [(0, 2), (180, 0)] {
            let fresh = dated(2, backlog, spare);
            let stale = dated(90, backlog, spare);
            assert_ne!(fresh, stale);
            assert_ne!(
                fresh.candidates, stale.candidates,
                "the full input sees age"
            );
            let (a, b) = (
                Ablation::NoFreshness.apply(&fresh),
                Ablation::NoFreshness.apply(&stale),
            );
            assert_eq!(a, b);
            assert_eq!(
                oal_contract::tensor::to_tensors(&a),
                oal_contract::tensor::to_tensors(&b)
            );
        }
    }

    #[test]
    fn the_history_window_cannot_carry_message_timing_into_either_treatment() {
        // Two records whose eight-event windows differ only because an advert arrived at a
        // different time, pushing a different earlier local event out of the window.
        let mut a = dated(2, 180, 0);
        let mut b = dated(90, 180, 0);
        for (r, extra) in [(&mut a, 40), (&mut b, 60)] {
            r.history.retain(|e| e.kind == LocalEventKind::Advert);
            r.history.push(LocalEvent {
                at: Time::secs(extra),
                kind: LocalEventKind::Released,
                peer: None,
                job: Some(oal_contract::JobAlias(7)),
            });
            r.history.push(LocalEvent {
                at: r.now,
                kind: LocalEventKind::Released,
                peer: None,
                job: Some(oal_contract::JobAlias(9)),
            });
            r.history.sort_by_key(|e| e.at);
        }
        for t in ["no_fresh", "no_msgs"] {
            let (pa, pb) = (project(&a, t).unwrap(), project(&b, t).unwrap());
            assert_eq!(pa.history, pb.history, "{t}");
            assert_eq!(pa.history.len(), 1);
            assert_eq!(pa.history[0].at, a.now);
        }
    }

    #[test]
    fn no_fresh_dates_every_message_at_the_nominal_age() {
        let r = dated(90, 180, 0);
        let a = Ablation::NoFreshness.apply(&r);
        let nominal = Time::secs(70);
        for p in &a.peers {
            let adv = p.advert.as_ref().unwrap();
            assert_eq!((adv.sampled, adv.received), (nominal, nominal));
            assert!(p.last_heard.is_none_or(|t| t == nominal));
        }
        assert!(a.forecasts.iter().all(|f| f.issued == nominal));
        assert!(a.history.iter().all(|e| e.at == Time::secs(100)));
        assert!(a.history.iter().all(|e| e.kind != LocalEventKind::Advert));
        // The offer estimate is recomputed: 180 s of advertised backlog sampled 30 s before
        // the decision leaves 150 s, not the 90 s a 90-s-old sample leaves.
        let id = |rec: &LocalRecord| {
            rec.candidates
                .iter()
                .find(|c| {
                    c.action
                        == Action::Offer {
                            peer: PeerAlias(1),
                            duplicate: false,
                        }
                })
                .unwrap()
                .estimate
                .clone()
        };
        assert_eq!(id(&a).info_age, Some(NOMINAL_AGE));
        assert!(id(&a).finish.unwrap() > id(&r).finish.unwrap());
    }

    #[test]
    fn a_forbidden_advertised_load_change_cannot_alter_the_no_msgs_input() {
        for age in [2, 90] {
            let idle = dated(age, 0, 2);
            let busy = dated(age, 180, 0);
            assert_ne!(idle, busy);
            let (a, b) = (
                Ablation::NoNeighbourMessages.apply(&idle),
                Ablation::NoNeighbourMessages.apply(&busy),
            );
            assert_eq!(a, b);
            assert_eq!(
                oal_contract::tensor::to_tensors(&a),
                oal_contract::tensor::to_tensors(&b)
            );
        }
    }

    #[test]
    fn no_msgs_hides_the_advert_trigger_and_the_wrapper_defers_it() {
        let mut r = sample_record();
        r.trigger = Trigger::Advert;
        let a = Ablation::NoNeighbourMessages.apply(&r);
        assert_eq!(a.trigger, Trigger::Continue);
        let mut p = Ablated::new(
            Box::new(crate::LocalOnly),
            vec![Ablation::NoNeighbourMessages],
        );
        assert_eq!(chosen(&r, p.decide(&r)), Some(Action::Defer));
        // A release-raised decision reaches the inner policy.
        r.trigger = Trigger::Release;
        assert_eq!(chosen(&r, p.decide(&r)), Some(Action::RunLocal));
    }

    #[test]
    fn project_names_the_three_treatments() {
        let r = dated(90, 180, 0);
        assert_eq!(project(&r, "full").unwrap(), r);
        assert_eq!(
            project(&r, "no_fresh").unwrap(),
            Ablation::NoFreshness.apply(&r)
        );
        assert_eq!(
            project(&r, "no_msgs").unwrap(),
            Ablation::NoNeighbourMessages.apply(&r)
        );
        assert!(project(&r, "oracle").is_err());
    }

    #[test]
    fn a_wrapped_policy_indexes_the_engine_menu() {
        let r = sample_record();
        let mut p = Ablated::new(
            Box::new(crate::GreedyPull),
            vec![Ablation::NoNeighbourMessages],
        );
        assert_eq!(p.name(), "greedy_pull+no_msgs");
        // Without adverts no offer has an estimate, so greedy defers.
        assert_eq!(chosen(&r, p.decide(&r)), Some(Action::Defer));
    }
}
