//! The local decision record, schema 1.
//!
//! A record is everything one node may use for one decision: its own state, the job in hand,
//! what it knows about attempts for that job, its neighbours under local aliases, its contact
//! forecasts, its recent local events and the candidate menu. Every value derived from
//! communication is dated. A missing receipt is `Unknown`, never absent.

use crate::decision::Candidate;
use crate::ids::{JobAlias, PeerAlias};
use crate::time::{Dur, Time};
use serde::{Deserialize, Serialize};

/// The record schema this crate writes.
pub const RECORD_SCHEMA: u16 = 1;
/// Peers a record carries. Further neighbours are logged by the engine as overflow.
pub const MAX_PEERS: usize = 4;
/// Contact forecasts a record carries.
pub const MAX_FORECASTS: usize = 2;
/// Recent local events a record carries, newest last.
pub const MAX_HISTORY: usize = 8;
/// Menu entries a record carries.
pub const MAX_CANDIDATES: usize = 8;
/// Known attempts for the job in hand a record carries, oldest first.
pub const MAX_ATTEMPTS: usize = 4;
/// Work units in one reference job. Work is counted in micro-units of reference service.
pub const REFERENCE_JOB_WORK: u64 = 1_000_000;
/// Parts per million in a whole.
pub const PPM: u32 = 1_000_000;

/// Which decision the record asks for. Placement is the only kind in this wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionKind {
    /// Where to run one job: here, at a peer, or later.
    Placement,
}

/// The first local change since the node's previous decision that made this one necessary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    /// A job was released into this node's hands.
    Release,
    /// A neighbour's capacity advertisement arrived.
    Advert,
    /// A local worker became idle.
    WorkerIdle,
    /// A peer declined an offer.
    Deny,
    /// An expected receipt did not arrive in time.
    ReceiptTimeout,
    /// A status reply arrived.
    StatusReply,
    /// A status query went unanswered.
    QueryTimeout,
    /// The last feasible retry time, computed locally, is near.
    RetryDeadline,
    /// A link to a neighbour came up or went down.
    LinkChange,
    /// The previous choice was applied and more jobs await placement.
    Continue,
    /// The previous choice could not be applied to the current state.
    Revalidate,
}

impl Trigger {
    /// Every trigger, in declaration order: the order of the tensor one-hot columns.
    pub const ALL: [Trigger; 11] = [
        Trigger::Release,
        Trigger::Advert,
        Trigger::WorkerIdle,
        Trigger::Deny,
        Trigger::ReceiptTimeout,
        Trigger::StatusReply,
        Trigger::QueryTimeout,
        Trigger::RetryDeadline,
        Trigger::LinkChange,
        Trigger::Continue,
        Trigger::Revalidate,
    ];
}

/// Operating mode of the node as it knows it.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Full service.
    #[default]
    Nominal,
    /// Reduced service under a protective configuration.
    Limited,
    /// Payload stopped.
    Safe,
}

/// The node's own state. Every field is local sensing or a provisioned fact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnState {
    pub mode: Mode,
    /// Configuration generation the node is running.
    pub config_gen: u32,
    pub workers: u8,
    pub busy: u8,
    /// Jobs committed to the local queue and not yet started.
    pub queue_len: u16,
    /// Remaining work on local workers and queue, at current speed.
    pub backlog: Dur,
    /// Own service time for the job in hand at current speed.
    pub service: Dur,
    /// Compute speed relative to nominal, in parts per million.
    pub throttle_ppm: u32,
    /// State of charge, when sensed. `None` under an unconstrained power treatment.
    pub soc_ppm: Option<u32>,
    pub reserve_ppm: u32,
    /// Heat-store temperature, when sensed. `None` under an unconstrained thermal treatment.
    pub temp_mk: Option<i32>,
    pub hot_limit_mk: i32,
    pub storage_free: u64,
    pub terminals_free: u8,
    /// Results in this node's custody awaiting return or forwarding.
    pub staged_results: u16,
    /// Jobs in hand that still await placement, including this one.
    pub unplaced: u16,
    /// Most copies of one job this node may have outstanding (the attempt lease).
    pub lease: u8,
    /// Payload draw of one busy worker, provisioned.
    pub payload_mw: u32,
    /// Radio draw of one active transfer, provisioned.
    pub radio_mw: u32,
}

/// The job this decision is about.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobInHand {
    pub alias: JobAlias,
    /// Value assigned by ground before execution.
    pub value: u32,
    /// Ground receipt deadline, inclusive.
    pub deadline: Time,
    pub input_bytes: u64,
    pub result_bytes: u64,
    /// Work in micro-units of reference service.
    pub work: u64,
    /// When this node took custody of the input.
    pub held_since: Time,
    /// Attempts that are neither denied nor complete, including a local one.
    pub copies_outstanding: u8,
}

/// What a node knows about one attempt it issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptState {
    /// No evidence either way yet. A missing receipt stays here.
    Unknown,
    /// The worker reported the input committed or running.
    Confirmed,
    /// The worker declined, reported the input missing, or the transfer failed.
    Denied,
    /// A result exists.
    Completed,
}

/// One known attempt for the job in hand.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptView {
    /// The worker, or `None` for a local attempt.
    pub peer: Option<PeerAlias>,
    pub sent: Time,
    pub state: AttemptState,
    /// When the last evidence about this attempt arrived.
    pub evidence_at: Option<Time>,
    /// A status query for this attempt is outstanding.
    pub query_pending: bool,
}

/// Link state toward one neighbour, as sensed locally.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkState {
    Down,
    Acquiring,
    Up,
}

/// A neighbour's capacity advertisement, as received. Bounded and expiring: the engine omits
/// adverts past their expiry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Advert {
    pub sampled: Time,
    pub received: Time,
    pub workers: u8,
    /// Free input-buffer positions: idle workers plus buffer slots, less occupied and reserved.
    pub spare_slots: u8,
    /// Committed inputs waiting for a worker.
    pub queue: u16,
    /// Accepted offers whose input has not yet been committed.
    pub reserved: u8,
    /// Remaining committed work at the sample time, at the advertiser's speed.
    pub backlog: Dur,
    /// Service time for one reference job at the advertiser's speed.
    pub service: Dur,
    /// Earliest ground return the advertiser expects, own or through its neighbours.
    pub ground_eta: Option<Time>,
    /// Hops to that return: 0 when the advertiser itself has the contact.
    pub ground_hops: u8,
}

/// One neighbour under its local alias.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerView {
    pub alias: PeerAlias,
    pub link: LinkState,
    /// Provisioned rate from this node to the peer, bytes per second.
    pub rate_out: u64,
    /// Provisioned rate from the peer to this node, bytes per second.
    pub rate_in: u64,
    /// Provisioned one-way propagation delay.
    pub delay: Dur,
    /// Bytes still to send on accepted transfers to this peer.
    pub out_queue_bytes: u64,
    /// Accepted transfers to this peer not yet receipted.
    pub inflight: u8,
    /// Jobs assigned to this peer and not yet accepted.
    pub pending: u8,
    pub pending_bytes: u64,
    pub advert: Option<Advert>,
    pub last_heard: Option<Time>,
}

/// A dated forecast of one of this node's own ground contacts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactForecast {
    pub issued: Time,
    pub opens: Time,
    pub closes: Time,
    /// Expected usable rate, bytes per second.
    pub rate: u64,
}

/// Kinds of local event a node remembers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalEventKind {
    Released,
    Started,
    Finished,
    OfferSent,
    Accepted,
    Denied,
    InputSent,
    InputCommitted,
    Receipt,
    ReceiptTimeout,
    QuerySent,
    StatusReply,
    QueryTimeout,
    RetryDeadline,
    ResultStaged,
    ResultSent,
    ResultReceived,
    LinkUp,
    LinkDown,
    Advert,
    ModeChange,
    Throttle,
    Decided,
}

impl LocalEventKind {
    /// Number of kinds, for scaling ordinal codes.
    pub const COUNT: u8 = 23;

    /// Every kind, in declaration order, so `ALL[k.code()] == k`.
    pub const ALL: [LocalEventKind; LocalEventKind::COUNT as usize] = [
        Self::Released,
        Self::Started,
        Self::Finished,
        Self::OfferSent,
        Self::Accepted,
        Self::Denied,
        Self::InputSent,
        Self::InputCommitted,
        Self::Receipt,
        Self::ReceiptTimeout,
        Self::QuerySent,
        Self::StatusReply,
        Self::QueryTimeout,
        Self::RetryDeadline,
        Self::ResultStaged,
        Self::ResultSent,
        Self::ResultReceived,
        Self::LinkUp,
        Self::LinkDown,
        Self::Advert,
        Self::ModeChange,
        Self::Throttle,
        Self::Decided,
    ];

    /// A stable ordinal code.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// Events about compute.
    pub fn is_compute(self) -> bool {
        matches!(
            self,
            Self::Released | Self::Started | Self::Finished | Self::Throttle | Self::ModeChange
        )
    }

    /// Events about links and messages.
    pub fn is_comms(self) -> bool {
        !self.is_compute() && self != Self::Decided
    }

    /// Events that are negative evidence: a refusal, a timeout, a lost link.
    pub fn is_negative(self) -> bool {
        matches!(
            self,
            Self::Denied
                | Self::ReceiptTimeout
                | Self::QueryTimeout
                | Self::LinkDown
                | Self::RetryDeadline
        )
    }
}

/// One recent local event.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalEvent {
    pub at: Time,
    pub kind: LocalEventKind,
    pub peer: Option<PeerAlias>,
    pub job: Option<JobAlias>,
}

/// Everything one node may use for one decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalRecord {
    pub schema: u16,
    pub kind: DecisionKind,
    pub trigger: Trigger,
    pub now: Time,
    /// Latest time a response can be applied before the fallback takes over.
    pub due: Time,
    pub own: OwnState,
    pub job: JobInHand,
    /// At most [`MAX_ATTEMPTS`], oldest first.
    pub attempts: Vec<AttemptView>,
    /// At most [`MAX_PEERS`], in alias order.
    pub peers: Vec<PeerView>,
    /// At most [`MAX_FORECASTS`], earliest first.
    pub forecasts: Vec<ContactForecast>,
    /// At most [`MAX_HISTORY`], newest last.
    pub history: Vec<LocalEvent>,
    /// At most [`MAX_CANDIDATES`]. Candidate `id` equals its index.
    pub candidates: Vec<Candidate>,
}

impl LocalRecord {
    /// The peer entry for an alias.
    pub fn peer(&self, alias: PeerAlias) -> Option<&PeerView> {
        self.peers.iter().find(|p| p.alias == alias)
    }

    /// Checks the bounds and invariants the codecs rely on.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != RECORD_SCHEMA {
            return Err(format!(
                "record schema {} is not {RECORD_SCHEMA}",
                self.schema
            ));
        }
        if self.peers.len() > MAX_PEERS
            || self.forecasts.len() > MAX_FORECASTS
            || self.history.len() > MAX_HISTORY
            || self.candidates.len() > MAX_CANDIDATES
            || self.attempts.len() > MAX_ATTEMPTS
        {
            return Err("record exceeds a fixed bound".into());
        }
        let outside = |a: Option<PeerAlias>| a.is_some_and(|a| a.0 as usize >= MAX_PEERS);
        if self.peers.iter().any(|p| outside(Some(p.alias)))
            || self.attempts.iter().any(|a| outside(a.peer))
            || self.history.iter().any(|e| outside(e.peer))
            || self.candidates.iter().any(|c| outside(c.action.peer()))
        {
            return Err("peer alias outside the record".into());
        }
        if self.peers.windows(2).any(|w| w[0].alias >= w[1].alias) {
            return Err("peers must be in strictly increasing alias order".into());
        }
        if self
            .candidates
            .iter()
            .enumerate()
            .any(|(i, c)| c.id as usize != i)
        {
            return Err("candidate id must equal its index".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new variant fails to compile here until it is placed in `ALL` and, through `ALL`, in
    /// the tensor one-hot columns.
    fn trigger_index(t: Trigger) -> usize {
        match t {
            Trigger::Release => 0,
            Trigger::Advert => 1,
            Trigger::WorkerIdle => 2,
            Trigger::Deny => 3,
            Trigger::ReceiptTimeout => 4,
            Trigger::StatusReply => 5,
            Trigger::QueryTimeout => 6,
            Trigger::RetryDeadline => 7,
            Trigger::LinkChange => 8,
            Trigger::Continue => 9,
            Trigger::Revalidate => 10,
        }
    }

    fn event_index(k: LocalEventKind) -> usize {
        use LocalEventKind::*;
        match k {
            Released => 0,
            Started => 1,
            Finished => 2,
            OfferSent => 3,
            Accepted => 4,
            Denied => 5,
            InputSent => 6,
            InputCommitted => 7,
            Receipt => 8,
            ReceiptTimeout => 9,
            QuerySent => 10,
            StatusReply => 11,
            QueryTimeout => 12,
            RetryDeadline => 13,
            ResultStaged => 14,
            ResultSent => 15,
            ResultReceived => 16,
            LinkUp => 17,
            LinkDown => 18,
            Advert => 19,
            ModeChange => 20,
            Throttle => 21,
            Decided => 22,
        }
    }

    #[test]
    fn enum_lists_are_complete_and_in_declaration_order() {
        for (i, t) in Trigger::ALL.iter().enumerate() {
            assert_eq!(trigger_index(*t), i);
        }
        for (i, k) in LocalEventKind::ALL.iter().enumerate() {
            assert_eq!(event_index(*k), i);
            assert_eq!(k.code() as usize, i);
        }
    }
}
