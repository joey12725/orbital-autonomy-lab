//! Per-node knowledge.
//!
//! A node's [`Knowledge`] changes only through [`Knowledge::observe`], and the engine calls it
//! only with provisioned facts, the node's own sensing, its own actions, its own timers and
//! messages actually delivered to it. The record builder in [`crate::record`] reads this store
//! and the node's local sensors, never the world.

use crate::ids::{AttemptId, JobId, LinkIx, NodeIx};
use crate::message::{AdvertMsg, JobMsg};
use oal_contract::{AssetId, AttemptState, Dur, JobAlias, LinkState, LocalEventKind, Time};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// A neighbour under its local alias (its index in [`Knowledge::peers`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerKnown {
    /// Engine-side identity, used to address messages. Never copied into a record.
    pub asset: AssetId,
    pub node: NodeIx,
    pub link: LinkIx,
    pub state: LinkState,
    pub rate_out: u64,
    pub rate_in: u64,
    pub delay: Dur,
    /// Latest advertisement and when it arrived.
    pub advert: Option<(AdvertMsg, Time)>,
    pub last_heard: Option<Time>,
}

/// A ground station this node has a link to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationKnown {
    pub asset: AssetId,
    pub node: NodeIx,
    pub link: LinkIx,
    pub state: LinkState,
}

/// A provisioned forecast of one of this node's own ground contacts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecastKnown {
    pub station: AssetId,
    pub issued: Time,
    pub opens: Time,
    pub closes: Time,
    pub rate: u64,
}

/// A job this node has learned about, under its alias (its index in [`Knowledge::jobs`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobKnown {
    pub job: JobMsg,
    pub learned: Time,
}

/// An attempt this node issued, and the evidence about it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptKnown {
    pub id: AttemptId,
    /// Worker alias, `None` for a local attempt.
    pub peer: Option<u8>,
    pub sent: Time,
    pub state: AttemptState,
    pub evidence_at: Option<Time>,
    pub query_pending: bool,
}

/// One remembered local event, with engine identities resolved to local terms on read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Remembered {
    pub at: Time,
    pub kind: LocalEventKind,
    pub peer: Option<u8>,
    pub job: Option<JobId>,
}

/// An observation: the only way knowledge changes. It serializes so that a capture sink can
/// export each node's observation stream; folding that stream from the provisioned store with
/// [`Knowledge::observe`] rebuilds the node's knowledge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Obs {
    /// Local sensing of the link to a peer.
    PeerLink {
        alias: u8,
        state: LinkState,
    },
    /// Local sensing of the link to a ground station.
    StationLink {
        index: usize,
        state: LinkState,
    },
    /// A delivered advertisement.
    Advert {
        alias: u8,
        advert: AdvertMsg,
    },
    /// Any delivered message from a peer.
    Heard {
        alias: u8,
    },
    /// A job description arrived: a local release, an offer or an input.
    Job {
        job: JobMsg,
    },
    /// Own action: an attempt was issued.
    Issued {
        id: AttemptId,
        peer: Option<u8>,
    },
    /// New evidence about an own attempt. `evidence` is false for state changes inferred from
    /// own timers, which do not count as evidence.
    AttemptState {
        id: AttemptId,
        state: AttemptState,
        evidence: bool,
    },
    QueryPending {
        id: AttemptId,
        pending: bool,
    },
    /// A local event for the history.
    Event {
        kind: LocalEventKind,
        peer: Option<u8>,
        job: Option<JobId>,
    },
}

/// Everything one node knows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Knowledge {
    pub me: AssetId,
    pub peers: Vec<PeerKnown>,
    pub stations: Vec<StationKnown>,
    pub forecasts: Vec<ForecastKnown>,
    pub jobs: Vec<JobKnown>,
    pub attempts: Vec<AttemptKnown>,
    pub history: VecDeque<Remembered>,
    pub history_cap: usize,
}

impl Knowledge {
    /// Provisioned knowledge before the episode starts.
    pub fn provision(
        me: AssetId,
        peers: Vec<PeerKnown>,
        stations: Vec<StationKnown>,
        mut forecasts: Vec<ForecastKnown>,
        history_cap: usize,
    ) -> Knowledge {
        forecasts.sort_by_key(|f| (f.opens, f.closes, f.station));
        Knowledge {
            me,
            peers,
            stations,
            forecasts,
            jobs: Vec::new(),
            attempts: Vec::new(),
            history: VecDeque::new(),
            history_cap: history_cap.max(oal_contract::MAX_HISTORY),
        }
    }

    pub fn alias_of_peer(&self, asset: AssetId) -> Option<u8> {
        self.peers
            .iter()
            .position(|p| p.asset == asset)
            .map(|i| i as u8)
    }

    pub fn alias_of_job(&self, id: JobId) -> Option<JobAlias> {
        self.jobs
            .iter()
            .position(|j| j.job.id == id)
            .map(|i| JobAlias(i as u16))
    }

    pub fn job(&self, id: JobId) -> Option<&JobKnown> {
        self.jobs.iter().find(|j| j.job.id == id)
    }

    pub fn attempt(&self, id: AttemptId) -> Option<&AttemptKnown> {
        self.attempts.iter().find(|a| a.id == id)
    }

    /// The advertisement from `alias`, if still valid at `now`.
    pub fn valid_advert(&self, alias: u8, now: Time) -> Option<&(AdvertMsg, Time)> {
        self.peers
            .get(alias as usize)?
            .advert
            .as_ref()
            .filter(|(a, _)| now <= a.expires)
    }

    /// Folds one observation into the store.
    pub fn observe(&mut self, now: Time, obs: Obs) {
        match obs {
            Obs::PeerLink { alias, state } => {
                if let Some(p) = self.peers.get_mut(alias as usize) {
                    p.state = state;
                }
            }
            Obs::StationLink { index, state } => {
                if let Some(s) = self.stations.get_mut(index) {
                    s.state = state;
                }
            }
            Obs::Advert { alias, advert } => {
                if let Some(p) = self.peers.get_mut(alias as usize) {
                    // Adverts on one link arrive in sampling order; never go backwards.
                    if p.advert
                        .as_ref()
                        .is_none_or(|(a, _)| a.sampled <= advert.sampled)
                    {
                        p.advert = Some((advert, now));
                    }
                    p.last_heard = Some(now);
                }
            }
            Obs::Heard { alias } => {
                if let Some(p) = self.peers.get_mut(alias as usize) {
                    p.last_heard = Some(now);
                }
            }
            Obs::Job { job } => {
                if self.job(job.id).is_none() && self.jobs.len() < u16::MAX as usize {
                    self.jobs.push(JobKnown { job, learned: now });
                }
            }
            Obs::Issued { id, peer } => {
                self.attempts.push(AttemptKnown {
                    id,
                    peer,
                    sent: now,
                    state: if peer.is_none() {
                        AttemptState::Confirmed
                    } else {
                        AttemptState::Unknown
                    },
                    evidence_at: None,
                    query_pending: false,
                });
            }
            Obs::AttemptState {
                id,
                state,
                evidence,
            } => {
                if let Some(a) = self.attempts.iter_mut().find(|a| a.id == id) {
                    a.state = state;
                    if evidence {
                        a.evidence_at = Some(now);
                    }
                }
            }
            Obs::QueryPending { id, pending } => {
                if let Some(a) = self.attempts.iter_mut().find(|a| a.id == id) {
                    a.query_pending = pending;
                }
            }
            Obs::Event { kind, peer, job } => {
                self.history.push_back(Remembered {
                    at: now,
                    kind,
                    peer,
                    job,
                });
                while self.history.len() > self.history_cap {
                    self.history.pop_front();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn advert(sampled: i64) -> AdvertMsg {
        AdvertMsg {
            sampled: Time::secs(sampled),
            expires: Time::secs(sampled + 600),
            workers: 1,
            spare_slots: 1,
            queue: 0,
            reserved: 0,
            backlog: Dur::ZERO,
            service: Dur::secs(60),
            ground_eta: None,
            ground_hops: 0,
        }
    }

    #[test]
    fn adverts_never_go_backwards_and_expire() {
        let peer = PeerKnown {
            asset: AssetId(7),
            node: 1,
            link: 0,
            state: LinkState::Up,
            rate_out: 1,
            rate_in: 1,
            delay: Dur::ZERO,
            advert: None,
            last_heard: None,
        };
        let mut k = Knowledge::provision(AssetId(1), vec![peer], vec![], vec![], 8);
        k.observe(
            Time::secs(10),
            Obs::Advert {
                alias: 0,
                advert: advert(10),
            },
        );
        k.observe(
            Time::secs(11),
            Obs::Advert {
                alias: 0,
                advert: advert(5),
            },
        );
        assert_eq!(
            k.peers[0].advert.as_ref().unwrap().0.sampled,
            Time::secs(10)
        );
        assert!(k.valid_advert(0, Time::secs(610)).is_some());
        assert!(k.valid_advert(0, Time::secs(611)).is_none());
    }

    #[test]
    fn history_is_bounded() {
        let mut k = Knowledge::provision(AssetId(1), vec![], vec![], vec![], 8);
        for i in 0..20 {
            k.observe(
                Time::secs(i),
                Obs::Event {
                    kind: LocalEventKind::Advert,
                    peer: None,
                    job: None,
                },
            );
        }
        assert_eq!(k.history.len(), 8);
        assert_eq!(k.history.front().unwrap().at, Time::secs(12));
    }
}
