//! Rule policies. Depends on the policy contract only, never on the engine.
//!
//! Each policy reads one [`LocalRecord`] and returns a menu index. None of them can name
//! `oal_core`, so none can read world truth. All three own only the placement decision; result
//! routing, job ordering and the peer protocol are fixed engine rules.

use oal_contract::{Action, Choice, LocalRecord, Policy};

pub mod ablation;
pub mod age;
pub mod held;
pub mod incident;
pub mod rules;

pub use rules::{by_spec, EarliestDelivery, EdfPull, Knobs, ResourceAware, Spec};

/// Policy names accepted by [`by_name`].
pub const NAMES: [&str; 3] = ["local_only", "static_split", "greedy_pull"];

/// The incident rules' names, also accepted by [`by_name`].
pub const INCIDENT_NAMES: [&str; 4] = [
    "query_first",
    "retry_immediately",
    "trust",
    "query_deadline",
];

/// A fresh instance of the named policy. Hyphens and underscores are interchangeable in
/// names. Names outside [`NAMES`] and [`INCIDENT_NAMES`] are read as a [`rules::by_spec`] spec,
/// so the full rule field and its ablations resolve here too.
pub fn by_name(raw: &str) -> Option<Box<dyn Policy>> {
    let name = raw.replace('-', "_");
    match name.as_str() {
        "local_only" => Some(Box::new(LocalOnly)),
        "static_split" => Some(Box::new(StaticSplit)),
        "greedy_pull" => Some(Box::new(GreedyPull)),
        "query_first" => Some(Box::new(incident::QueryFirst::default())),
        "retry_immediately" => Some(Box::new(incident::RetryImmediately)),
        "trust" => Some(Box::new(incident::Trust)),
        "query_deadline" | "query_with_deadline" => {
            Some(Box::new(incident::QueryWithDeadline::default()))
        }
        // `incident@placement`: an incident rule with placement held (see [`held`]).
        _ if raw.contains('@') => held::by_name(raw),
        // The age-tuned strongest rule of Experiment C (see [`age`]).
        _ if age::is_spec(&name) => age::by_spec(raw).or_else(|_| age::by_spec(&name)).ok(),
        // The spec is parsed as given first, so a knob value keeps its sign.
        _ => rules::by_spec(raw).or_else(|_| rules::by_spec(&name)).ok(),
    }
}

fn find(r: &LocalRecord, a: Action) -> Option<u8> {
    r.candidates.iter().find(|c| c.action == a).map(|c| c.id)
}

fn run_local_or_defer(r: &LocalRecord) -> Choice {
    Choice {
        candidate: find(r, Action::RunLocal).or_else(|| find(r, Action::Defer)),
        confidence: None,
    }
}

/// Never moves a job: runs it here when that is on the menu, otherwise defers.
#[derive(Clone, Debug, Default)]
pub struct LocalOnly;

impl Policy for LocalOnly {
    fn name(&self) -> &str {
        "local_only"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        run_local_or_defer(r)
    }
}

/// Deterministic round-robin over this node and its provisioned peers by the job's local alias:
/// alias `k` goes to slot `k mod (1 + peers)`, slot 0 being this node and slot `i` the `i`-th
/// peer in alias order. Uses only the peer list the node was provisioned with before the cut,
/// never adverts. When the assigned slot is not on the menu it runs the job here.
#[derive(Clone, Debug, Default)]
pub struct StaticSplit;

impl Policy for StaticSplit {
    fn name(&self) -> &str {
        "static_split"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let slots = 1 + r.peers.len();
        let slot = r.job.alias.0 as usize % slots;
        if slot > 0 {
            let peer = r.peers[slot - 1].alias;
            if let Some(id) = find(
                r,
                Action::Offer {
                    peer,
                    duplicate: false,
                },
            ) {
                return Choice::pick(id);
            }
        }
        run_local_or_defer(r)
    }
}

/// Pull-driven placement. Runs the job here when a local worker is idle. Otherwise gives it to
/// the neighbour whose estimated staging time is earliest among those advertising a free slot,
/// provided that beats keeping it here. Otherwise defers until something changes. Never sends a
/// duplicate copy. Ties keep the job local, then prefer the lower alias.
#[derive(Clone, Debug, Default)]
pub struct GreedyPull;

impl GreedyPull {
    fn key(e: &oal_contract::Estimate) -> Option<oal_contract::Time> {
        e.staged.or(e.finish)
    }
}

impl Policy for GreedyPull {
    fn name(&self) -> &str {
        "greedy_pull"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let own = &r.own;
        let local = r.candidates.iter().find(|c| c.action == Action::RunLocal);
        if own.busy < own.workers && own.queue_len == 0 {
            if let Some(c) = local {
                return Choice::pick(c.id);
            }
        }
        let keep = local.and_then(|c| Self::key(&c.estimate));
        let mut best: Option<(oal_contract::Time, u8)> = None;
        for c in &r.candidates {
            let Action::Offer {
                peer,
                duplicate: false,
            } = c.action
            else {
                continue;
            };
            let Some(p) = r.peer(peer) else { continue };
            let free = p.advert.as_ref().is_some_and(|a| a.spare_slots > p.pending);
            let Some(t) = Self::key(&c.estimate) else {
                continue;
            };
            if free && best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, c.id));
            }
        }
        if let Some((t, id)) = best {
            if keep.is_none_or(|k| t < k) {
                return Choice::pick(id);
            }
        }
        Choice {
            candidate: find(r, Action::Defer),
            confidence: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oal_contract::estimate::placement_menu;
    use oal_contract::testutil::{chosen, sample_record};
    use oal_contract::{Dur, JobAlias, PeerAlias, Time};

    fn remenu(r: &mut LocalRecord) {
        r.candidates = placement_menu(r).0;
    }

    #[test]
    fn local_only_never_moves_jobs() {
        let r = sample_record();
        assert_eq!(chosen(&r, LocalOnly.decide(&r)), Some(Action::RunLocal));
        let mut r2 = r.clone();
        r2.own.workers = 0;
        remenu(&mut r2);
        assert_eq!(chosen(&r2, LocalOnly.decide(&r2)), Some(Action::Defer));
    }

    #[test]
    fn static_split_rotates_by_alias() {
        let mut r = sample_record();
        let mut got = vec![];
        for k in 0..6 {
            r.job.alias = JobAlias(k);
            got.push(chosen(&r, StaticSplit.decide(&r)).unwrap());
        }
        let d = Action::Offer {
            peer: PeerAlias(0),
            duplicate: false,
        };
        let f = Action::Offer {
            peer: PeerAlias(1),
            duplicate: false,
        };
        assert_eq!(got, vec![Action::RunLocal, d, f, Action::RunLocal, d, f]);
    }

    #[test]
    fn greedy_runs_locally_when_idle() {
        let mut r = sample_record();
        r.own.busy = 0;
        r.own.backlog = Dur::ZERO;
        remenu(&mut r);
        assert_eq!(chosen(&r, GreedyPull.decide(&r)), Some(Action::RunLocal));
    }

    #[test]
    fn greedy_offers_to_a_free_peer_when_staging_is_earlier() {
        let r = sample_record();
        // Local staging 190 s; both peers stage at 66 s; tie broken by alias.
        assert_eq!(
            chosen(&r, GreedyPull.decide(&r)),
            Some(Action::Offer {
                peer: PeerAlias(0),
                duplicate: false
            })
        );
        // With an offer to p0 pending, p1 is earlier.
        let mut r2 = r.clone();
        r2.peers[0].pending = 1;
        r2.peers[0].pending_bytes = 5_000_000;
        remenu(&mut r2);
        assert_eq!(
            chosen(&r2, GreedyPull.decide(&r2)),
            Some(Action::Offer {
                peer: PeerAlias(1),
                duplicate: false
            })
        );
    }

    #[test]
    fn greedy_defers_without_free_slots_or_when_local_is_sooner() {
        let mut r = sample_record();
        for p in &mut r.peers {
            p.advert.as_mut().unwrap().spare_slots = 0;
        }
        remenu(&mut r);
        assert_eq!(chosen(&r, GreedyPull.decide(&r)), Some(Action::Defer));
        // At 485 s with 100 s/job locally: local stages at 600 s, the peer at 606 s.
        let mut r = sample_record();
        r.now = Time::secs(485);
        r.own.service = Dur::secs(100);
        r.own.backlog = Dur::secs(15);
        for p in &mut r.peers {
            let a = p.advert.as_mut().unwrap();
            a.sampled = Time::secs(485);
            a.backlog = Dur::secs(60);
            a.spare_slots = 1;
        }
        remenu(&mut r);
        assert_eq!(chosen(&r, GreedyPull.decide(&r)), Some(Action::Defer));
    }

    #[test]
    fn names_resolve() {
        for n in NAMES.into_iter().chain(INCIDENT_NAMES) {
            assert_eq!(by_name(n).unwrap().name(), n);
            assert_eq!(by_name(&n.replace('_', "-")).unwrap().name(), n);
        }
        assert!(by_name("oracle").is_none());
    }

    #[test]
    fn rule_specs_resolve_beside_incident_names() {
        // The rule field and its ablations resolve through `by_name`, hyphenated or not.
        for n in rules::RULES {
            assert_eq!(by_name(n).unwrap().name(), n);
            assert_eq!(by_name(&n.replace('_', "-")).unwrap().name(), n);
        }
        assert!(by_name("greedy_pull+no_msgs").is_some());
        // A negative knob keeps its sign: the spec is parsed as given before hyphens are read
        // as underscores.
        let spec = "earliest_delivery[margin=-10]";
        assert!(rules::by_spec(spec).is_ok());
        assert_eq!(
            by_name(spec).unwrap().name(),
            rules::by_spec(spec).unwrap().name()
        );
        assert!(by_name("earliest_delivery[margin=x]").is_none());
    }
}
