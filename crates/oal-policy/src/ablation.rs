//! Record ablations: transforms of the local record that any policy can be wrapped with.
//!
//! An ablation removes one kind of information from the record and recomputes every candidate
//! estimate from what is left, keeping the menu's actions and indices. The wrapped policy then
//! decides on the reduced record, and its choice indexes the unchanged engine menu. This tests
//! what a policy actually uses (`docs/network-split.md`, "Which comparisons would be
//! convincing?"):
//!
//! | Ablation | Removed |
//! |---|---|
//! | `no_msgs` | Neighbour messages: every capacity advertisement (and so every advertised route), each neighbour's last-heard time, and advertisement events in the local history. Attempt evidence about the node's own jobs stays. |
//! | `no_fresh` | Freshness fields: advertisement sample and receipt times, last-heard times, attempt evidence times, forecast issue times and local event times are all set to the decision time. Values stay; only their dates go. |

use oal_contract::estimate::estimate;
use oal_contract::{Choice, LocalEventKind, LocalRecord, Policy};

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
                out.history.retain(|e| e.kind != LocalEventKind::Advert);
            }
            Ablation::NoFreshness => {
                for p in &mut out.peers {
                    if let Some(a) = p.advert.as_mut() {
                        a.sampled = now;
                        a.received = now;
                    }
                    if p.last_heard.is_some() {
                        p.last_heard = Some(now);
                    }
                }
                for a in &mut out.attempts {
                    if a.evidence_at.is_some() {
                        a.evidence_at = Some(now);
                    }
                }
                for f in &mut out.forecasts {
                    f.issued = now;
                }
                for e in &mut out.history {
                    e.at = now;
                }
            }
        }
        let snapshot = out.clone();
        for c in &mut out.candidates {
            c.estimate = estimate(&snapshot, &c.action);
        }
        out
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
    use oal_contract::testutil::{chosen, sample_record};
    use oal_contract::{Action, Dur, Time};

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
    }

    #[test]
    fn no_fresh_sets_every_date_to_now_and_changes_the_estimate() {
        let mut r = sample_record();
        r.now = Time::secs(100);
        let adv = r.peers[0].advert.as_mut().unwrap();
        adv.backlog = Dur::secs(60);
        r.candidates = oal_contract::estimate::placement_menu(&r).0;
        let a = Ablation::NoFreshness.apply(&r);
        assert!(a
            .peers
            .iter()
            .all(|p| p.advert.as_ref().unwrap().sampled == Time::secs(100)));
        assert!(a.history.iter().all(|e| e.at == Time::secs(100)));
        // The 60 s backlog sampled at 0 had elapsed; dated now it has not.
        let before = r.candidates[1].estimate.finish.unwrap();
        let after = a.candidates[1].estimate.finish.unwrap();
        assert!(after > before, "{before:?} {after:?}");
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
