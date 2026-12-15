//! Messages between nodes. Every message has an owner-local sequence number and, where it
//! concerns an attempt, the attempt ID. Control messages travel ahead of bulk on each link
//! direction.

use crate::ids::{AttemptId, JobId, NodeIx};
use crate::scenario::MsgIdent;
use oal_contract::{AssetId, Dur, Time};
use serde::{Deserialize, Serialize};

/// Traffic class. Control travels ahead of bulk on each link direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Control,
    Bulk,
}

/// Message kinds, for semantic identity and accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MsgKind {
    Advert,
    Offer,
    Accept,
    Deny,
    Input,
    Receipt,
    Result,
    Query,
    Reply,
    /// A ground command, see [`crate::command`].
    Command,
    /// A satellite's report on the commands it has received.
    CommandStatus,
    /// A satellite's dated health summary for ground.
    Health,
    /// A satellite's compressed incident record for ground.
    Incident,
    /// A node declined custody of a result, so the sender keeps it.
    Refuse,
}

/// A bounded, expiring capacity advertisement as sent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvertMsg {
    pub sampled: Time,
    pub expires: Time,
    pub workers: u8,
    pub spare_slots: u8,
    pub queue: u16,
    pub reserved: u8,
    pub backlog: Dur,
    /// Service time for one reference job at current speed.
    pub service: Dur,
    pub ground_eta: Option<Time>,
    pub ground_hops: u8,
}

impl AdvertMsg {
    /// True when two adverts carry the same capacity, ignoring their dates.
    pub fn same_content(&self, o: &AdvertMsg) -> bool {
        self.workers == o.workers
            && self.spare_slots == o.spare_slots
            && self.queue == o.queue
            && self.reserved == o.reserved
            && self.backlog == o.backlog
            && self.service == o.service
            && self.ground_eta == o.ground_eta
            && self.ground_hops == o.ground_hops
    }
}

/// The job description carried by an offer and an input transfer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobMsg {
    pub id: JobId,
    pub input_bytes: u64,
    pub result_bytes: u64,
    pub work: u64,
    pub deadline: Time,
    pub value: u32,
    pub model_version: u32,
}

/// Which custody a receipt acknowledges: part of a receipt's semantic identity, so an input
/// receipt and a result-custody receipt for the same attempt are different messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CustodyKind {
    Input,
    Result,
}

/// What a custody receipt acknowledges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Custody {
    /// The receiver committed the input of this attempt durably.
    Input(AttemptId),
    /// The receiver took custody of the result of this attempt, or already holds the job's
    /// result, from the sender's transfer with this sender-local number. A receipt for an
    /// older transfer releases nothing.
    Result(AttemptId, u32),
}

impl Custody {
    pub fn kind(&self) -> CustodyKind {
        match self {
            Custody::Input(_) => CustodyKind::Input,
            Custody::Result(..) => CustodyKind::Result,
        }
    }
}

/// A worker's answer to a status query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplyStatus {
    /// The input is committed and waiting for a worker.
    Committed,
    Running,
    Completed,
    /// The worker accepted the offer but never committed the input.
    InputMissing,
    /// The worker has no record of the attempt.
    Unknown,
}

impl ReplyStatus {
    pub fn is_positive(self) -> bool {
        matches!(
            self,
            ReplyStatus::Committed | ReplyStatus::Running | ReplyStatus::Completed
        )
    }
}

/// Message contents.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Payload {
    Advert(AdvertMsg),
    Offer {
        attempt: AttemptId,
        job: JobMsg,
    },
    Accept {
        attempt: AttemptId,
        advert: AdvertMsg,
    },
    Deny {
        attempt: AttemptId,
        advert: AdvertMsg,
    },
    Input {
        attempt: AttemptId,
        job: JobMsg,
    },
    Receipt {
        custody: Custody,
        advert: Option<AdvertMsg>,
    },
    Result {
        attempt: AttemptId,
        model_version: u32,
        checksum: u64,
        created: Time,
        /// The sender's transfer number, echoed by the custody receipt.
        transfer: u32,
    },
    Query {
        attempt: AttemptId,
        query: u32,
    },
    Reply {
        attempt: AttemptId,
        query: u32,
        status: ReplyStatus,
        advert: AdvertMsg,
    },
    Command(crate::command::CommandMsg),
    CommandStatus(crate::command::StatusMsg),
    Health(crate::operator::HealthReport),
    Incident(crate::operator::IncidentReport),
    /// The receiver has no storage for this transfer of a result and did not take custody.
    Refuse {
        attempt: AttemptId,
        transfer: u32,
    },
}

impl Payload {
    pub fn kind(&self) -> MsgKind {
        match self {
            Payload::Advert(_) => MsgKind::Advert,
            Payload::Offer { .. } => MsgKind::Offer,
            Payload::Accept { .. } => MsgKind::Accept,
            Payload::Deny { .. } => MsgKind::Deny,
            Payload::Input { .. } => MsgKind::Input,
            Payload::Receipt { .. } => MsgKind::Receipt,
            Payload::Result { .. } => MsgKind::Result,
            Payload::Query { .. } => MsgKind::Query,
            Payload::Reply { .. } => MsgKind::Reply,
            Payload::Command(_) => MsgKind::Command,
            Payload::CommandStatus(_) => MsgKind::CommandStatus,
            Payload::Health(_) => MsgKind::Health,
            Payload::Incident(_) => MsgKind::Incident,
            Payload::Refuse { .. } => MsgKind::Refuse,
        }
    }

    /// The attempt the message concerns, if any.
    pub fn attempt(&self) -> Option<AttemptId> {
        match *self {
            Payload::Offer { attempt, .. }
            | Payload::Accept { attempt, .. }
            | Payload::Deny { attempt, .. }
            | Payload::Input { attempt, .. }
            | Payload::Result { attempt, .. }
            | Payload::Query { attempt, .. }
            | Payload::Reply { attempt, .. }
            | Payload::Refuse { attempt, .. } => Some(attempt),
            Payload::Receipt {
                custody: Custody::Input(a) | Custody::Result(a, _),
                ..
            } => Some(a),
            Payload::Advert(_)
            | Payload::Command(_)
            | Payload::CommandStatus(_)
            | Payload::Health(_)
            | Payload::Incident(_) => None,
        }
    }

    /// For a receipt, the custody it acknowledges.
    pub fn custody_kind(&self) -> Option<CustodyKind> {
        match self {
            Payload::Receipt { custody, .. } => Some(custody.kind()),
            _ => None,
        }
    }

    /// The job the message concerns, if any.
    pub fn job(&self) -> Option<JobId> {
        self.attempt().map(|a| a.job)
    }

    /// Bulk kinds carry job inputs and results; everything else is control.
    pub fn class(&self) -> Class {
        match self {
            Payload::Input { .. } | Payload::Result { .. } => Class::Bulk,
            _ => Class::Control,
        }
    }
}

/// One message in a queue, on the air or propagating.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// Sender-local sequence number.
    pub seq: u64,
    pub sender: AssetId,
    pub from: NodeIx,
    pub to: NodeIx,
    pub bytes: u64,
    pub payload: Payload,
    pub queued_at: Time,
    /// Bytes already transmitted when a resumable transfer was interrupted.
    pub progress: u64,
    /// Semantic identity, used for injection lookups and the ledger.
    pub ident: MsgIdent,
    /// For a receipt, its occurrence among the receipts of the same custody kind for the same
    /// job from this sender to this recipient, whatever their attempts, counted from 0. An
    /// injection that names a custody kind draws its coin by this occurrence. Counted only for
    /// senders that some injection names, like `ident.nth`.
    #[serde(default)]
    pub nth_any_attempt: u32,
    /// Ledger sequence of the record that queued the message.
    pub cause: Option<u64>,
}

impl Message {
    pub fn class(&self) -> Class {
        self.payload.class()
    }
}
