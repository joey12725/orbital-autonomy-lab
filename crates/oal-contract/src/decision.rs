//! What crosses the decision boundary: a record in, a choice out.

use crate::ids::{AssetId, PeerAlias};
use crate::record::LocalRecord;
use crate::time::{Dur, Time};
use serde::{Deserialize, Serialize};

/// An action a node can take for the job in hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    /// Commit the job to the local queue.
    RunLocal,
    /// Assign the job to a peer's outbox. `duplicate` is set when another attempt is outstanding.
    Offer { peer: PeerAlias, duplicate: bool },
    /// Ask a peer for the status of an unconfirmed attempt.
    Query { peer: PeerAlias },
    /// Keep the job unplaced until the next local change.
    Defer,
    /// An approved procedure by number. Reserved for the operations wave; never offered yet.
    Procedure(u16),
}

impl Action {
    /// A short stable name.
    pub fn name(&self) -> &'static str {
        match self {
            Action::RunLocal => "run_local",
            Action::Offer { .. } => "offer",
            Action::Query { .. } => "query",
            Action::Defer => "defer",
            Action::Procedure(_) => "procedure",
        }
    }

    /// The peer the action targets, if any.
    pub fn peer(&self) -> Option<PeerAlias> {
        match *self {
            Action::Offer { peer, .. } | Action::Query { peer } => Some(peer),
            _ => None,
        }
    }
}

/// A local estimate of what one candidate would lead to. Computed by
/// [`crate::estimate::estimate`], a pure function of the record.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Estimate {
    /// When the job would finish computing.
    pub finish: Option<Time>,
    /// When its result would be staged at the node that returns it to ground.
    pub staged: Option<Time>,
    /// Deadline minus the estimated ground receipt.
    pub slack: Option<Dur>,
    /// Age of the oldest dated input the estimate used.
    pub info_age: Option<Dur>,
    /// Energy this node spends on the action, microjoules.
    pub energy_uj: u64,
    /// The action occupies a local resource other local work is waiting for.
    pub displaces_local: bool,
}

/// One menu entry. `id` is its index in the menu.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: u8,
    pub action: Action,
    pub estimate: Estimate,
}

/// A policy's answer: a menu index, or `None` to abstain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Choice {
    pub candidate: Option<u8>,
    /// Optional confidence in parts per ten thousand. Logged, never acted on.
    pub confidence: Option<u16>,
}

impl Choice {
    /// Choose menu entry `id`.
    pub fn pick(id: u8) -> Choice {
        Choice {
            candidate: Some(id),
            confidence: None,
        }
    }
    /// Abstain. The engine applies the manifest fallback.
    pub fn abstain() -> Choice {
        Choice {
            candidate: None,
            confidence: None,
        }
    }
}

/// Routing key for one decision. Travels beside the record and is never part of it.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct DecisionKey {
    pub episode: u32,
    pub node: AssetId,
    /// Node-local decision sequence number.
    pub seq: u32,
}

/// One pending decision as the engine exposes it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionRequest {
    pub key: DecisionKey,
    pub record: LocalRecord,
}

/// A decision maker for one node. Each node gets its own instance, so private memory stays local.
pub trait Policy: Send {
    fn name(&self) -> &str;
    fn decide(&mut self, record: &LocalRecord) -> Choice;
}

/// The rule the engine applies when a policy abstains, answers out of range or times out.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Fallback {
    /// Keep the job unplaced.
    #[default]
    Defer,
    /// Run the job here when that is on the menu, otherwise defer.
    RunLocal,
}

impl Fallback {
    /// Parses a manifest name.
    pub fn parse(s: &str) -> Option<Fallback> {
        match s {
            "defer" => Some(Fallback::Defer),
            "run_local" => Some(Fallback::RunLocal),
            _ => None,
        }
    }

    /// The fallback's choice on a record. Always a valid menu index when the menu has a `Defer`.
    pub fn choose(self, record: &LocalRecord) -> Choice {
        let find = |a: Action| {
            record
                .candidates
                .iter()
                .find(|c| c.action == a)
                .map(|c| c.id)
        };
        let id = match self {
            Fallback::Defer => find(Action::Defer),
            Fallback::RunLocal => find(Action::RunLocal).or_else(|| find(Action::Defer)),
        };
        Choice {
            candidate: id,
            confidence: None,
        }
    }
}
