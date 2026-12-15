//! The append-only ledger, its digest chain, and capture sinks.
//!
//! Every committed change appends one [`Record`]. The run digest is a BLAKE3 chain over the
//! canonical bytes of each record, `head = H(head || bytes)`, computed before any sink sees the
//! record. Capture level, batching and sinks cannot change it. A sink receives `&Record` and
//! returns nothing.

use crate::event::Phase;
use crate::ids::{AttemptId, JobId};
use crate::knowledge::Obs;
use crate::message::{Class, MsgKind, ReplyStatus};
use oal_contract::canonical::Canon;
use oal_contract::{Action, AssetId, Choice, DecisionKey, Dur, LocalRecord, Time};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::BTreeSet;
use std::fmt;
use std::ops::{Bound, Index, RangeBounds};
use std::sync::Arc;

/// A BLAKE3 digest. Displays and serializes as lowercase hex.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest(pub [u8; 32]);

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({self})")
    }
}

impl Serialize for Digest {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        Digest::from_hex(&s).ok_or_else(|| serde::de::Error::custom("bad digest hex"))
    }
}

impl Digest {
    pub fn from_hex(s: &str) -> Option<Digest> {
        if s.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, o) in out.iter_mut().enumerate() {
            *o = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
        }
        Some(Digest(out))
    }
}

/// What a record is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Subject {
    None,
    Job(JobId),
    Attempt(AttemptId),
    /// A link by its canonical pair: endpoint assets, lower first.
    Link(AssetId, AssetId),
    Message {
        sender: AssetId,
        seq: u64,
        kind: MsgKind,
        class: Class,
        attempt: Option<AttemptId>,
    },
    Decision {
        seq: u32,
        job: JobId,
    },
    Timer {
        id: u32,
    },
    Fault {
        index: u32,
    },
    /// A ground command by its command ID.
    Command {
        id: u64,
    },
    /// An incident by the node that declared it and its node-local ordinal.
    Incident {
        node: AssetId,
        ordinal: u32,
    },
}

/// Kinds of committed change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordKind {
    EpisodeStart,
    EpisodeEnd,
    JobReleased,
    DecisionRaised,
    DecisionApplied,
    MenuOverflow,
    PeerOverflow,
    /// A holder created an attempt: `peer` is the worker, absent for a local attempt.
    AttemptAssigned,
    OfferAccepted,
    OfferDenied,
    InputCommitted,
    InputReceipted,
    ReceiptTimeout,
    QuerySent,
    ReplyReceived,
    QueryTimeout,
    RetryDeadline,
    WorkQueued,
    WorkStarted,
    /// Exactly one per completed attempt.
    WorkFinished,
    ResultStaged,
    ResultForwarded,
    ResultReceived,
    ResultDiscarded,
    CustodyReleased,
    GroundReceived,
    WindowOpened,
    WindowClosed,
    TerminalsAllocated,
    TerminalsBusy,
    TerminalsReleased,
    LinkUp,
    LinkDown,
    SlotEdge,
    MsgQueued,
    TxStarted,
    TxSuspended,
    TxFinished,
    TxInterrupted,
    MsgDelivered,
    MsgLost,
    MsgDelayed,
    TimerFired,
    FaultApplied,
    ScaleChanged,
    LinkEnableChanged,
    ModeChanged,
    StorageOverflow,
    /// The protective controller found a payload worker making no progress.
    StallDetected,
    /// Running work was stopped and its progress discarded.
    AttemptAborted,
    /// A recovery procedure changed phase. The outcome is the new phase.
    ProcedureChanged,
    /// A fresh independent measurement. The outcome is `Passed` or `Failed`.
    Measurement,
    /// A self-test finished. The outcome is `Passed` or `Failed`.
    SelfTest,
    /// A declared recovery was contradicted by a later detection.
    FalseRecovery,
    /// A node asked ground for review. Counted when raised, whether or not it can be delivered.
    ReviewRequested,
    /// Ground queued a command for transmission.
    CommandQueued,
    /// A command arrived at its target. One record per transport arrival.
    CommandReceived,
    /// The target rejected a command. The outcome carries the reason.
    CommandRejected,
    CommandAccepted,
    CommandStarted,
    CommandCompleted,
    /// An independent measurement taken after completion confirmed the commanded state.
    CommandVerified,
    /// Ground updated its record of a command from a satellite report.
    CommandStatusReceived,
    /// A satellite sent a health summary.
    HealthReported,
    /// Ground received a health summary. `sampled` is the composition time.
    HealthReceived,
    /// A satellite sent its incident record.
    IncidentReported,
    IncidentReceived,
    /// Ground's account of one item at the end of a contact. Outcome `Resolved` or `Unresolved`.
    Reconciled,
    NodeRebooted,
    /// Work preserved across a reboot started again on a worker.
    WorkRestarted,
    /// A message was delivered twice; the copy carries a fresh transport sequence.
    MsgDuplicated,
    /// A node's illumination changed; `bytes` is the sunlit ppm.
    IlluminationChanged,
    /// The payload-reserve latch engaged; `bytes` is the stored energy in microjoules.
    PayloadShed,
    PayloadRestored,
    /// Bulk sends paused: payload shed and still net-negative with the payload off. Links,
    /// terminals and control traffic stay; `BulkResumed` ends the pause.
    BulkPaused,
    /// The bus-reserve latch engaged.
    BusSafeEntered,
    BusSafeCleared,
    /// The discharge-cap shedding level changed; `bytes` is the new level.
    DischargeCapped,
    BatteryEmpty,
    /// The radio was restricted to the command path, or released from it.
    RadioRestricted,
    RadioRestored,
    /// The thermal throttle engaged; `bytes` is the temperature in millikelvin.
    ThermalThrottled,
    ThermalRecovered,
    ThermalTripped,
    ThermalTripCleared,
    /// A node sent a result it had transmitted before, because the custody receipt did not
    /// arrive in time or the next hop refused custody. `peer` is the new next hop.
    ResultRetransmitted,
    /// A node declined custody of a result because its storage was short. `bytes` is the
    /// result's size; the sender keeps its copy.
    CustodyRefused,
    /// A queued message was taken off its link before it finished. `bytes` counts bytes already
    /// sent, which are dropped.
    MsgWithdrawn,
    /// A holder withdrew an attempt: the job completed (`duplicate`), or the offer went
    /// unanswered, the peer fell silent or the input never left (`expired`).
    AttemptWithdrawn,
    /// A worker released a reservation whose input never arrived: its lease ran out
    /// (`expired`) or it told the holder the input is missing. `bytes` is the reserved input.
    ReservationReleased,
    /// A contact window of zero length, or one lying wholly before the episode start, carried
    /// nothing. `bytes` is the window index.
    WindowSkipped,
    /// A node received a forecast issue for one of its ground stations (`peer`); `bytes` is the
    /// number of contacts in it.
    ForecastReceived,
    /// Neighbours beyond a node's alias space; `bytes` is their number. They get no alias.
    PeerUnaliased,
    /// Bulk sends resumed: supply covers the load with the payload off, or the payload shed
    /// cleared. `bytes` is the stored energy in microjoules; the cause is the `BulkPaused`.
    BulkResumed,
}

/// Why the fallback replaced a response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackReason {
    Abstained,
    OutOfRange,
    TimedOut,
}

/// The result of a committed change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Ok,
    Credited,
    Late,
    Duplicate,
    Invalid,
    /// An interrupted transfer keeps its progress.
    Kept,
    /// An interrupted transfer restarts from its first byte.
    Restarted,
    /// The chosen action was applied.
    Applied(Action),
    /// The fallback's action was applied.
    Fallback(Action, FallbackReason),
    /// The chosen action no longer fitted the state and was rejected.
    Stale(Action),
    Status(ReplyStatus),
    /// A measurement or self-test passed.
    Passed,
    Failed,
    /// A command was rejected.
    Rejected(crate::command::RejectReason),
    /// A recovery procedure entered this phase.
    Phase(crate::protect::ProcPhase),
    /// A command's state as reported or recorded.
    Command(crate::command::CmdState),
    /// Reconciliation found the item terminal.
    Resolved,
    /// Reconciliation found the item unresolved.
    Unresolved,
    /// A lease, an offer or an advert ran out before the expected message arrived.
    Expired,
}

/// Resource changes attributed to the record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Delta {
    /// Work units completed.
    pub work: i64,
    /// Storage bytes taken (positive) or freed (negative).
    pub storage: i64,
    /// Energy in microjoules.
    pub energy_uj: i64,
}

/// One committed change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub seq: u64,
    pub time: Time,
    pub round: u32,
    pub phase: Phase,
    pub kind: RecordKind,
    pub actor: Option<AssetId>,
    /// The counterpart node, when there is one.
    pub peer: Option<AssetId>,
    pub subject: Subject,
    /// Sequence of the record that caused this one.
    pub cause: Option<u64>,
    /// When the information was sampled at its source.
    pub sampled: Option<Time>,
    /// When it was received.
    pub received: Option<Time>,
    pub bytes: u64,
    pub delta: Delta,
    pub outcome: Outcome,
    /// Nodes whose knowledge this change updated, ascending.
    pub observers: Vec<AssetId>,
}

impl Record {
    /// A record with defaults, to fill in.
    pub fn new(kind: RecordKind, subject: Subject) -> Record {
        Record {
            seq: 0,
            time: Time::ZERO,
            round: 0,
            phase: Phase::Finish,
            kind,
            actor: None,
            peer: None,
            subject,
            cause: None,
            sampled: None,
            received: None,
            bytes: 0,
            delta: Delta::default(),
            outcome: Outcome::Ok,
            observers: Vec::new(),
        }
    }

    /// Canonical bytes: fixed little-endian layout in field order.
    pub fn canonical(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(160);
        self.canonical_into(&mut o);
        o
    }

    /// Appends the canonical bytes to `o`.
    pub fn canonical_into(&self, o: &mut Vec<u8>) {
        self.seq.canon(o);
        self.time.canon(o);
        self.round.canon(o);
        o.push(self.phase as u8);
        (self.kind as u16).canon(o);
        self.actor.canon(o);
        self.peer.canon(o);
        canon_subject(&self.subject, o);
        self.cause.canon(o);
        self.sampled.canon(o);
        self.received.canon(o);
        self.bytes.canon(o);
        self.delta.work.canon(o);
        self.delta.storage.canon(o);
        self.delta.energy_uj.canon(o);
        canon_outcome(&self.outcome, o);
        (self.observers.len() as u16).canon(o);
        for a in &self.observers {
            a.canon(o);
        }
    }
}

fn canon_attempt(a: &AttemptId, o: &mut Vec<u8>) {
    a.job.0.canon(o);
    a.issuer.canon(o);
    a.ordinal.canon(o);
}

fn canon_subject(s: &Subject, o: &mut Vec<u8>) {
    match s {
        Subject::None => o.push(0),
        Subject::Job(j) => {
            o.push(1);
            j.0.canon(o);
        }
        Subject::Attempt(a) => {
            o.push(2);
            canon_attempt(a, o);
        }
        Subject::Link(a, b) => {
            o.push(3);
            a.canon(o);
            b.canon(o);
        }
        Subject::Message {
            sender,
            seq,
            kind,
            class,
            attempt,
        } => {
            o.push(4);
            sender.canon(o);
            seq.canon(o);
            o.push(*kind as u8);
            o.push(*class as u8);
            match attempt {
                None => o.push(0),
                Some(a) => {
                    o.push(1);
                    canon_attempt(a, o);
                }
            }
        }
        Subject::Decision { seq, job } => {
            o.push(5);
            seq.canon(o);
            job.0.canon(o);
        }
        Subject::Timer { id } => {
            o.push(6);
            id.canon(o);
        }
        Subject::Fault { index } => {
            o.push(7);
            index.canon(o);
        }
        Subject::Command { id } => {
            o.push(8);
            id.canon(o);
        }
        Subject::Incident { node, ordinal } => {
            o.push(9);
            node.canon(o);
            ordinal.canon(o);
        }
    }
}

fn canon_outcome(x: &Outcome, o: &mut Vec<u8>) {
    match x {
        Outcome::Ok => o.push(0),
        Outcome::Credited => o.push(1),
        Outcome::Late => o.push(2),
        Outcome::Duplicate => o.push(3),
        Outcome::Invalid => o.push(4),
        Outcome::Kept => o.push(5),
        Outcome::Restarted => o.push(6),
        Outcome::Applied(a) => {
            o.push(7);
            a.canon(o);
        }
        Outcome::Fallback(a, r) => {
            o.push(8);
            a.canon(o);
            o.push(*r as u8);
        }
        Outcome::Stale(a) => {
            o.push(9);
            a.canon(o);
        }
        Outcome::Status(s) => {
            o.push(10);
            o.push(*s as u8);
        }
        Outcome::Passed => o.push(11),
        Outcome::Failed => o.push(12),
        Outcome::Rejected(r) => {
            o.push(13);
            o.push(*r as u8);
        }
        Outcome::Phase(p) => {
            o.push(14);
            o.push(*p as u8);
        }
        Outcome::Command(c) => {
            o.push(15);
            c.canon_into(o);
        }
        Outcome::Resolved => o.push(16),
        Outcome::Unresolved => o.push(17),
        Outcome::Expired => o.push(18),
    }
}

/// Stack buffer for hashing `head (32 B) || canonical(Record)` without per-field `Vec`
/// capacity checks or heap indirection. Records with up to 16 observers need at most 228 bytes.
struct StackBuf {
    data: [u8; 256],
    len: usize,
}

impl StackBuf {
    #[inline(always)]
    fn new(head: &[u8; 32]) -> Self {
        let mut data = [0u8; 256];
        data[..32].copy_from_slice(head);
        StackBuf { data, len: 32 }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        &self.data[..self.len]
    }

    #[inline(always)]
    fn u8(&mut self, v: u8) {
        self.data[self.len] = v;
        self.len += 1;
    }

    #[inline(always)]
    fn u16(&mut self, v: u16) {
        let end = self.len + 2;
        self.data[self.len..end].copy_from_slice(&v.to_le_bytes());
        self.len = end;
    }

    #[inline(always)]
    fn u32(&mut self, v: u32) {
        let end = self.len + 4;
        self.data[self.len..end].copy_from_slice(&v.to_le_bytes());
        self.len = end;
    }

    #[inline(always)]
    fn u64(&mut self, v: u64) {
        let end = self.len + 8;
        self.data[self.len..end].copy_from_slice(&v.to_le_bytes());
        self.len = end;
    }

    #[inline(always)]
    fn i64(&mut self, v: i64) {
        let end = self.len + 8;
        self.data[self.len..end].copy_from_slice(&v.to_le_bytes());
        self.len = end;
    }

    #[inline(always)]
    fn opt_asset(&mut self, v: Option<AssetId>) {
        match v {
            None => self.u8(0),
            Some(a) => {
                self.u8(1);
                self.u32(a.0);
            }
        }
    }

    #[inline(always)]
    fn opt_u64(&mut self, v: Option<u64>) {
        match v {
            None => self.u8(0),
            Some(x) => {
                self.u8(1);
                self.u64(x);
            }
        }
    }

    #[inline(always)]
    fn opt_time(&mut self, v: Option<Time>) {
        match v {
            None => self.u8(0),
            Some(t) => {
                self.u8(1);
                self.i64(t.0);
            }
        }
    }

    #[inline(always)]
    fn attempt(&mut self, a: &AttemptId) {
        self.u64(a.job.0);
        self.u32(a.issuer.0);
        self.u16(a.ordinal);
    }

    #[inline(always)]
    fn action(&mut self, a: Action) {
        match a {
            Action::RunLocal => self.u8(0),
            Action::Offer { peer, duplicate } => {
                self.u8(1);
                self.u8(peer.0);
                self.u8(duplicate as u8);
            }
            Action::Query { peer } => {
                self.u8(2);
                self.u8(peer.0);
            }
            Action::Defer => self.u8(3),
            Action::Procedure(n) => {
                self.u8(4);
                self.u16(n);
            }
        }
    }

    #[inline]
    fn write_record(&mut self, r: &Record) {
        self.u64(r.seq);
        self.i64(r.time.0);
        self.u32(r.round);
        self.u8(r.phase as u8);
        self.u16(r.kind as u16);
        self.opt_asset(r.actor);
        self.opt_asset(r.peer);
        match &r.subject {
            Subject::None => self.u8(0),
            Subject::Job(j) => {
                self.u8(1);
                self.u64(j.0);
            }
            Subject::Attempt(a) => {
                self.u8(2);
                self.attempt(a);
            }
            Subject::Link(a, b) => {
                self.u8(3);
                self.u32(a.0);
                self.u32(b.0);
            }
            Subject::Message {
                sender,
                seq,
                kind,
                class,
                attempt,
            } => {
                self.u8(4);
                self.u32(sender.0);
                self.u64(*seq);
                self.u8(*kind as u8);
                self.u8(*class as u8);
                match attempt {
                    None => self.u8(0),
                    Some(a) => {
                        self.u8(1);
                        self.attempt(a);
                    }
                }
            }
            Subject::Decision { seq, job } => {
                self.u8(5);
                self.u32(*seq);
                self.u64(job.0);
            }
            Subject::Timer { id } => {
                self.u8(6);
                self.u32(*id);
            }
            Subject::Fault { index } => {
                self.u8(7);
                self.u32(*index);
            }
            Subject::Command { id } => {
                self.u8(8);
                self.u64(*id);
            }
            Subject::Incident { node, ordinal } => {
                self.u8(9);
                self.u32(node.0);
                self.u32(*ordinal);
            }
        }
        self.opt_u64(r.cause);
        self.opt_time(r.sampled);
        self.opt_time(r.received);
        self.u64(r.bytes);
        self.i64(r.delta.work);
        self.i64(r.delta.storage);
        self.i64(r.delta.energy_uj);
        match r.outcome {
            Outcome::Ok => self.u8(0),
            Outcome::Credited => self.u8(1),
            Outcome::Late => self.u8(2),
            Outcome::Duplicate => self.u8(3),
            Outcome::Invalid => self.u8(4),
            Outcome::Kept => self.u8(5),
            Outcome::Restarted => self.u8(6),
            Outcome::Applied(a) => {
                self.u8(7);
                self.action(a);
            }
            Outcome::Fallback(a, reason) => {
                self.u8(8);
                self.action(a);
                self.u8(reason as u8);
            }
            Outcome::Stale(a) => {
                self.u8(9);
                self.action(a);
            }
            Outcome::Status(s) => {
                self.u8(10);
                self.u8(s as u8);
            }
            Outcome::Passed => self.u8(11),
            Outcome::Failed => self.u8(12),
            Outcome::Rejected(reason) => {
                self.u8(13);
                self.u8(reason as u8);
            }
            Outcome::Phase(p) => {
                self.u8(14);
                self.u8(p as u8);
            }
            Outcome::Command(c) => {
                use crate::command::CmdState;
                self.u8(15);
                match c {
                    CmdState::Queued => self.u8(0),
                    CmdState::InFlight => self.u8(1),
                    CmdState::Received => self.u8(2),
                    CmdState::Rejected(reason) => {
                        self.u8(3);
                        self.u8(reason as u8);
                    }
                    CmdState::Accepted => self.u8(4),
                    CmdState::Started => self.u8(5),
                    CmdState::Completed => self.u8(6),
                    CmdState::Verified => self.u8(7),
                    CmdState::Unresolved => self.u8(8),
                }
            }
            Outcome::Resolved => self.u8(16),
            Outcome::Unresolved => self.u8(17),
            Outcome::Expired => self.u8(18),
        }
        self.u16(r.observers.len() as u16);
        for a in &r.observers {
            self.u32(a.0);
        }
    }
}

/// A decision as captured for `decisions.jsonl`: record, menu, response, delay and what was
/// applied.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionTrace {
    pub key: DecisionKey,
    pub raised: Time,
    pub applied_at: Time,
    pub delay: Dur,
    pub record: LocalRecord,
    pub choice: Option<Choice>,
    pub outcome: Outcome,
}

/// One observation folded into a node's knowledge, as shown to a sink at capture level
/// [`Capture::Full`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservationTrace<'a> {
    /// The node whose knowledge changed.
    pub node: AssetId,
    pub at: Time,
    /// Ledger length when the observation was folded: it follows record `after - 1` and
    /// precedes record `after`.
    pub after: u64,
    pub obs: &'a Obs,
}

/// A passive observer of committed records. It cannot change the run.
pub trait Sink: Send {
    fn record(&mut self, r: &Record);
    fn decision(&mut self, _d: &DecisionTrace) {}
    fn observation(&mut self, _o: &ObservationTrace<'_>) {}
    /// Knowledge a node holds at the epoch as provisioned state (an epoch advert,
    /// `Scenario::epoch_adverts`), folded before the first event. It is part of what the node
    /// starts with, not a change it observed, so it is shown apart from the observation stream.
    fn provisioned(&mut self, _o: &ObservationTrace<'_>) {}
}

/// How much the engine hands to a sink.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capture {
    /// No sink calls.
    #[default]
    Off,
    /// Records only.
    Records,
    /// Records and decision traces.
    Full,
}

/// Which records the ledger keeps once they are chained.
///
/// Retention never changes the chain: every record is hashed into the digest, shown to the
/// sink and to every [`Fold`] before the ledger decides whether to store it. It only decides
/// what [`Ledger::records`] can return afterwards.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Retention {
    /// Every record. What scorers that read the ledger after a run need.
    #[default]
    All,
    /// Only records of these kinds, plus [`KERNEL_KINDS`], which the engine reads back itself
    /// (the custody census and the invariant checks). With an empty set the ledger keeps the
    /// digest, the count and the kernel's own kinds: a long run whose consumers fold what they
    /// need as records go by ([`Fold`]) then holds a few records per job instead of every
    /// message.
    Kinds(BTreeSet<RecordKind>),
}

/// Kinds the engine itself reads from the ledger, kept under every retention.
pub const KERNEL_KINDS: [RecordKind; 3] = [
    RecordKind::WorkFinished,
    RecordKind::GroundReceived,
    RecordKind::ResultDiscarded,
];

impl Retention {
    /// Keeps the digest, the count and [`KERNEL_KINDS`] only.
    pub fn digest_only() -> Retention {
        Retention::Kinds(BTreeSet::new())
    }

    fn keeps(&self, kind: RecordKind) -> bool {
        match self {
            Retention::All => true,
            Retention::Kinds(set) => set.contains(&kind) || KERNEL_KINDS.contains(&kind),
        }
    }

    /// Precomputed bitmask of retained kinds (including [`KERNEL_KINDS`]) for O(1) checks in
    /// [`Ledger::append`].
    fn mask(&self) -> u128 {
        match self {
            Retention::All => u128::MAX,
            Retention::Kinds(set) => {
                let mut m = 0u128;
                for &k in set.iter().chain(&KERNEL_KINDS) {
                    let bit = k as u32;
                    assert!(bit < 128, "RecordKind discriminant {bit} exceeds u128 mask");
                    m |= 1u128 << bit;
                }
                m
            }
        }
    }
}

/// A streaming accumulator over every committed record, part of the engine's state.
///
/// Unlike a [`Sink`], a fold sees every record at every capture level, is cloned into a fork
/// (`Engine::clone`) and is meant to be read back: a scorer registers one with
/// `Engine::add_fold` and reads its result with `Engine::fold`. It cannot change the run. A
/// serialized snapshot does not carry folds (as it does not carry the sink); attach them again
/// after `Engine::restore`.
pub trait Fold: Send + Any {
    /// Called once per record, in sequence order, after the record is chained.
    fn record(&mut self, r: &Record);
    /// A copy of the accumulator's current state, for a fork.
    fn clone_box(&self) -> Box<dyn Fold>;
    /// The accumulator as `Any`, so its owner can read it back by type.
    fn as_any(&self) -> &dyn Any;
}

/// Records per sealed chunk of the ledger.
const CHUNK: usize = 256;

/// The append-only ledger and its digest chain.
///
/// Records are stored in chunks of [`CHUNK`]. A full chunk is sealed behind an `Arc` and never
/// changes again, so a clone (a fork) shares every sealed chunk with its original and copies
/// only the open tail: forking costs what changes after the fork, not the ledger's length. A
/// chunk, once allocated, is never reallocated or copied as the ledger grows.
///
/// The capture level is part of the engine's state: a snapshot carries it and a fork keeps it,
/// so a sink attached to a restored or forked engine receives what one attached to the original
/// would. The sink itself is never part of the state.
pub struct Ledger {
    /// Full chunks of exactly [`CHUNK`] retained records each, oldest first.
    sealed: Vec<Arc<Vec<Record>>>,
    /// Fewer than [`CHUNK`] retained records after the sealed ones.
    tail: Vec<Record>,
    head: Digest,
    /// Records chained so far: the next record's sequence number.
    appended: u64,
    retention: Retention,
    /// Bitmask equivalent of `retention.keeps(kind)` for O(1) filtering in `append`.
    keep_mask: u128,
    /// True when every record was chained by this process's [`Ledger::append`], so the head is
    /// the chain over the records by construction (see [`Ledger::verify`]). False after
    /// deserialization.
    trusted: bool,
    sink: Option<Box<dyn Sink>>,
    capture: Capture,
    folds: Vec<Box<dyn Fold>>,
    /// Scratch for canonical bytes when a record exceeds the stack buffer. Not state.
    scratch: Vec<u8>,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger {
            sealed: Vec::new(),
            tail: Vec::new(),
            head: Digest::default(),
            appended: 0,
            retention: Retention::All,
            keep_mask: u128::MAX,
            trusted: true,
            sink: None,
            capture: Capture::Off,
            folds: Vec::new(),
            scratch: Vec::new(),
        }
    }
}

impl Clone for Ledger {
    /// A clone (a fork) shares the sealed chunks, copies the tail, keeps the capture level,
    /// the retention and the folds' state, and has no sink; attach one explicitly.
    fn clone(&self) -> Self {
        let mut tail = Vec::with_capacity(CHUNK);
        tail.extend_from_slice(&self.tail);
        Ledger {
            sealed: self.sealed.clone(),
            tail,
            head: self.head,
            appended: self.appended,
            retention: self.retention.clone(),
            keep_mask: self.keep_mask,
            trusted: self.trusted,
            sink: None,
            capture: self.capture,
            folds: self.folds.iter().map(|f| f.clone_box()).collect(),
            scratch: Vec::new(),
        }
    }
}

impl fmt::Debug for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ledger")
            .field("records", &self.len())
            .field("appended", &self.appended)
            .field("head", &self.head)
            .field("folds", &self.folds.len())
            .finish()
    }
}

/// The serialized ledger. Under [`Retention::All`] it is exactly the layout of the flat ledger
/// (`records`, `head`, `capture`), so snapshot bytes do not depend on the chunking.
#[derive(Serialize)]
struct LedgerOut<'a> {
    records: Records<'a>,
    head: Digest,
    capture: Capture,
    #[serde(skip_serializing_if = "is_all")]
    retention: &'a Retention,
    #[serde(skip_serializing_if = "Option::is_none")]
    appended: Option<u64>,
}

fn is_all(r: &&Retention) -> bool {
    **r == Retention::All
}

#[derive(Deserialize)]
struct LedgerIn {
    records: Vec<Record>,
    head: Digest,
    #[serde(default)]
    capture: Capture,
    #[serde(default)]
    retention: Retention,
    #[serde(default)]
    appended: Option<u64>,
}

impl Serialize for Ledger {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        LedgerOut {
            records: self.records(),
            head: self.head,
            capture: self.capture,
            retention: &self.retention,
            appended: (self.len() as u64 != self.appended).then_some(self.appended),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Ledger {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let x = LedgerIn::deserialize(d)?;
        let appended = x.appended.unwrap_or(x.records.len() as u64);
        let keep_mask = x.retention.mask();
        let mut l = Ledger {
            head: x.head,
            appended,
            retention: x.retention,
            keep_mask,
            trusted: false,
            capture: x.capture,
            ..Ledger::default()
        };
        let mut it = x.records.into_iter();
        loop {
            let chunk: Vec<Record> = it.by_ref().take(CHUNK).collect();
            if chunk.len() < CHUNK {
                l.tail = chunk;
                l.tail.reserve(CHUNK - l.tail.len());
                break;
            }
            l.sealed.push(Arc::new(chunk));
        }
        Ok(l)
    }
}

impl Ledger {
    /// Appends a record: assigns its sequence, extends the chain, shows it to the sink and the
    /// folds, then stores it if the retention keeps it.
    pub fn append(&mut self, mut r: Record) -> u64 {
        r.seq = self.appended;
        self.appended += 1;
        // The chain step is BLAKE3(head || canonical bytes), batched into a single stack buffer
        // in the common case (<= 16 observers, <= 228 bytes) to avoid per-field Vec checks.
        if r.observers.len() <= 16 {
            let mut buf = StackBuf::new(&self.head.0);
            buf.write_record(&r);
            debug_assert_eq!(&buf.as_slice()[32..], &r.canonical()[..]);
            self.head = Digest(*blake3::hash(buf.as_slice()).as_bytes());
        } else {
            self.scratch.clear();
            self.scratch.extend_from_slice(&self.head.0);
            r.canonical_into(&mut self.scratch);
            self.head = Digest(*blake3::hash(&self.scratch).as_bytes());
        }
        if self.capture != Capture::Off {
            if let Some(s) = self.sink.as_mut() {
                s.record(&r);
            }
        }
        for f in &mut self.folds {
            f.record(&r);
        }
        let seq = r.seq;
        let keep = (self.keep_mask & (1u128 << (r.kind as u32))) != 0;
        debug_assert_eq!(keep, self.retention.keeps(r.kind));
        if keep {
            if self.tail.capacity() == 0 {
                self.tail.reserve_exact(CHUNK);
            }
            self.tail.push(r);
            if self.tail.len() == CHUNK {
                let full = std::mem::replace(&mut self.tail, Vec::with_capacity(CHUNK));
                self.sealed.push(Arc::new(full));
            }
        }
        seq
    }

    pub(crate) fn trace_decision(&mut self, d: &DecisionTrace) {
        if self.capture == Capture::Full {
            if let Some(s) = self.sink.as_mut() {
                s.decision(d);
            }
        }
    }

    /// Shows an observation to the sink at capture level `Full`. The caller folds it either way.
    pub(crate) fn trace_observation(&mut self, node: AssetId, at: Time, obs: &Obs) {
        if self.capture == Capture::Full {
            let after = self.appended;
            if let Some(s) = self.sink.as_mut() {
                s.observation(&ObservationTrace {
                    node,
                    at,
                    after,
                    obs,
                });
            }
        }
    }

    /// Shows provisioned epoch knowledge to the sink at any capture level but `Off`. The
    /// caller folds it either way.
    pub(crate) fn trace_provision(&mut self, node: AssetId, at: Time, obs: &Obs) {
        if self.capture != Capture::Off {
            let after = self.appended;
            if let Some(s) = self.sink.as_mut() {
                s.provisioned(&ObservationTrace {
                    node,
                    at,
                    after,
                    obs,
                });
            }
        }
    }

    pub(crate) fn set_sink(&mut self, sink: Option<Box<dyn Sink>>, capture: Capture) {
        self.sink = sink;
        self.capture = capture;
    }

    pub(crate) fn capture(&self) -> Capture {
        self.capture
    }

    pub(crate) fn set_retention(&mut self, retention: Retention) {
        self.keep_mask = retention.mask();
        self.retention = retention;
    }

    pub(crate) fn add_fold(&mut self, f: Box<dyn Fold>) -> usize {
        self.folds.push(f);
        self.folds.len() - 1
    }

    pub(crate) fn fold(&self, i: usize) -> Option<&dyn Fold> {
        self.folds.get(i).map(|f| &**f)
    }

    /// What the ledger keeps.
    pub fn retention(&self) -> &Retention {
        &self.retention
    }

    /// The chain head over every record so far.
    pub fn digest(&self) -> Digest {
        self.head
    }

    /// Records chained so far, retained or not: the next record's sequence number. Equal to
    /// [`Ledger::len`] under [`Retention::All`].
    pub fn appended(&self) -> u64 {
        self.appended
    }

    /// The retained records, in sequence order.
    pub fn records(&self) -> Records<'_> {
        Records {
            l: self,
            start: 0,
            end: self.len(),
        }
    }

    /// Retained records.
    pub fn len(&self) -> usize {
        self.sealed.len() * CHUNK + self.tail.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The record with sequence number `seq`, if it was retained.
    pub fn get(&self, seq: u64) -> Option<&Record> {
        if self.len() as u64 == self.appended {
            // Every record is retained, so position equals sequence.
            return self.at(usize::try_from(seq).ok()?);
        }
        let chunk = self.sealed.partition_point(|c| c[CHUNK - 1].seq < seq);
        let slice: &[Record] = self.sealed.get(chunk).map_or(&self.tail, |c| &c[..]);
        let i = slice.binary_search_by_key(&seq, |r| r.seq).ok()?;
        Some(&slice[i])
    }

    /// The retained record at position `i`.
    fn at(&self, i: usize) -> Option<&Record> {
        match self.sealed.get(i / CHUNK) {
            Some(c) => c.get(i % CHUNK),
            None => self.tail.get(i - self.sealed.len() * CHUNK),
        }
    }

    /// The contiguous run of stored records from position `i` to the end of its chunk.
    fn run_from(&self, i: usize) -> &[Record] {
        match self.sealed.get(i / CHUNK) {
            Some(c) => &c[i % CHUNK..],
            None => self
                .tail
                .get(i - self.sealed.len() * CHUNK..)
                .unwrap_or(&[]),
        }
    }

    /// Retained records of one kind, in order.
    pub fn of_kind(&self, kind: RecordKind) -> impl Iterator<Item = &Record> {
        self.records().iter().filter(move |r| r.kind == kind)
    }

    /// Follows cause links back from `seq` to a root, newest first. Stops at a record that was
    /// not retained.
    pub fn causes(&self, seq: u64) -> Vec<&Record> {
        let mut out = Vec::new();
        let mut cur = self.get(seq);
        while let Some(r) = cur {
            out.push(r);
            cur = r.cause.filter(|c| *c < r.seq).and_then(|c| self.get(c));
        }
        out
    }

    /// Checks that the head is the chain over the records.
    ///
    /// A ledger built by [`Ledger::append`] in this process satisfies this by construction:
    /// `append` is the only way to add a record, it hashes exactly the record it stores, and a
    /// stored record is never mutable again (the ledger hands out shared references only). Such
    /// a ledger answers at once in release builds. A deserialized ledger, whose records and head
    /// came from outside, is recomputed in full, and so is every ledger in debug builds, which
    /// keeps the construction itself under test. A ledger that did not retain every record
    /// cannot be recomputed and reports whether it was built in this process.
    pub fn verify(&self) -> bool {
        let complete = self.len() as u64 == self.appended;
        if !complete {
            return self.trusted;
        }
        if self.trusted && !cfg!(debug_assertions) {
            return true;
        }
        let mut head = Digest::default();
        let mut buf = Vec::with_capacity(256);
        for r in self.records() {
            buf.clear();
            buf.extend_from_slice(&head.0);
            r.canonical_into(&mut buf);
            head = Digest(*blake3::hash(&buf).as_bytes());
        }
        head == self.head
    }
}

/// The retained records of a ledger, or a range of them, in sequence order. Cheap to copy.
///
/// It reads like a slice: `len`, `iter`, indexing by position, `slice` for a sub-range,
/// `to_vec`, and equality with another view, a slice or a vector.
#[derive(Clone, Copy)]
pub struct Records<'a> {
    l: &'a Ledger,
    start: usize,
    end: usize,
}

impl<'a> Records<'a> {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// The record at position `i` of this view.
    pub fn get(&self, i: usize) -> Option<&'a Record> {
        if i < self.len() {
            self.l.at(self.start + i)
        } else {
            None
        }
    }

    pub fn first(&self) -> Option<&'a Record> {
        self.get(0)
    }

    pub fn last(&self) -> Option<&'a Record> {
        self.len().checked_sub(1).and_then(|i| self.get(i))
    }

    pub fn iter(&self) -> Iter<'a> {
        Iter {
            l: self.l,
            pos: self.start,
            end: self.end,
            run: [].iter(),
        }
    }

    /// The positions `range` of this view, as a view. Panics when out of range, as slicing
    /// does.
    pub fn slice<R: RangeBounds<usize>>(&self, range: R) -> Records<'a> {
        let lo = match range.start_bound() {
            Bound::Included(&x) => x,
            Bound::Excluded(&x) => x + 1,
            Bound::Unbounded => 0,
        };
        let hi = match range.end_bound() {
            Bound::Included(&x) => x + 1,
            Bound::Excluded(&x) => x,
            Bound::Unbounded => self.len(),
        };
        assert!(
            lo <= hi && hi <= self.len(),
            "range {lo}..{hi} out of 0..{}",
            self.len()
        );
        Records {
            l: self.l,
            start: self.start + lo,
            end: self.start + hi,
        }
    }

    pub fn to_vec(&self) -> Vec<Record> {
        self.iter().cloned().collect()
    }
}

impl Index<usize> for Records<'_> {
    type Output = Record;
    fn index(&self, i: usize) -> &Record {
        self.get(i)
            .unwrap_or_else(|| panic!("index {i} out of 0..{}", self.len()))
    }
}

impl<'a> IntoIterator for Records<'a> {
    type Item = &'a Record;
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl<'a> IntoIterator for &Records<'a> {
    type Item = &'a Record;
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl PartialEq for Records<'_> {
    fn eq(&self, o: &Records<'_>) -> bool {
        self.len() == o.len() && self.iter().eq(o.iter())
    }
}

impl PartialEq<[Record]> for Records<'_> {
    fn eq(&self, o: &[Record]) -> bool {
        self.len() == o.len() && self.iter().eq(o.iter())
    }
}

impl PartialEq<Vec<Record>> for Records<'_> {
    fn eq(&self, o: &Vec<Record>) -> bool {
        *self == o[..]
    }
}

impl PartialEq<Records<'_>> for Vec<Record> {
    fn eq(&self, o: &Records<'_>) -> bool {
        *o == self[..]
    }
}

impl PartialEq<Records<'_>> for [Record] {
    fn eq(&self, o: &Records<'_>) -> bool {
        *o == *self
    }
}

impl fmt::Debug for Records<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Serialize for Records<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(self.iter())
    }
}

/// Iterator over a [`Records`] view: one contiguous run of a chunk at a time.
pub struct Iter<'a> {
    l: &'a Ledger,
    /// Position of the first record not yet in `run` or yielded.
    pos: usize,
    end: usize,
    run: std::slice::Iter<'a, Record>,
}

impl<'a> Iterator for Iter<'a> {
    type Item = &'a Record;

    #[inline]
    fn next(&mut self) -> Option<&'a Record> {
        if let Some(r) = self.run.next() {
            return Some(r);
        }
        if self.pos >= self.end {
            return None;
        }
        let run = self.l.run_from(self.pos);
        let n = run.len().min(self.end - self.pos);
        self.pos += n;
        self.run = run[..n].iter();
        self.run.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.run.len() + (self.end - self.pos);
        (n, Some(n))
    }
}

impl ExactSizeIterator for Iter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    struct Collect(Arc<Mutex<Vec<u64>>>);
    impl Sink for Collect {
        fn record(&mut self, r: &Record) {
            self.0.lock().unwrap().push(r.seq);
        }
    }

    #[test]
    fn chain_is_independent_of_sink() {
        let mut a = Ledger::default();
        let mut b = Ledger::default();
        let seen = Arc::new(Mutex::new(Vec::new()));
        b.set_sink(Some(Box::new(Collect(seen.clone()))), Capture::Full);
        for k in [
            RecordKind::EpisodeStart,
            RecordKind::JobReleased,
            RecordKind::EpisodeEnd,
        ] {
            a.append(Record::new(k, Subject::None));
            b.append(Record::new(k, Subject::None));
        }
        assert_eq!(a.digest(), b.digest());
        assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2]);
        assert!(a.verify());
        let hex = a.digest().to_string();
        assert_eq!(Digest::from_hex(&hex), Some(a.digest()));
    }

    /// The chain the flat ledger computed before chunking: `H(head || canonical(record))`.
    fn flat_chain(records: &[Record]) -> Digest {
        let mut head = Digest::default();
        for r in records {
            let mut h = blake3::Hasher::new();
            h.update(&head.0);
            h.update(&r.canonical());
            head = Digest(*h.finalize().as_bytes());
        }
        head
    }

    const KINDS: [RecordKind; 5] = [
        RecordKind::MsgQueued,
        RecordKind::WorkFinished,
        RecordKind::TxFinished,
        RecordKind::JobReleased,
        RecordKind::GroundReceived,
    ];

    /// A record that differs from its neighbours in every field the chain covers.
    fn sample(i: u64) -> Record {
        let mut r = Record::new(KINDS[(i % 5) as usize], Subject::Job(JobId(i / 3)));
        r.time = Time(i as i64 * 7);
        r.bytes = i * 11;
        r.cause = i.checked_sub(1);
        r.observers = vec![AssetId(i as u32 % 4)];
        r
    }

    /// Lengths around the chunk size and its multiples.
    const LENGTHS: [u64; 7] = [0, 1, 255, 256, 257, 512, 1000];

    #[test]
    fn chunked_storage_reads_like_the_flat_ledger() {
        for n in LENGTHS {
            let mut l = Ledger::default();
            let mut flat = Vec::new();
            for i in 0..n {
                let mut r = sample(i);
                assert_eq!(l.append(r.clone()), i);
                r.seq = i;
                flat.push(r);
            }
            assert_eq!(l.digest(), flat_chain(&flat), "n={n}");
            assert_eq!((l.len(), l.appended()), (flat.len(), n));
            assert_eq!(l.records(), flat);
            assert_eq!(l.records().iter().len(), flat.len());
            for (i, r) in flat.iter().enumerate() {
                assert_eq!(l.get(i as u64), Some(r));
                assert_eq!(&l.records()[i], r);
            }
            assert_eq!(l.get(n), None);
            for (lo, hi) in [(0, n), (n / 3, n / 2), (n / 2, n), (n, n)] {
                let (lo, hi) = (lo as usize, hi as usize);
                assert_eq!(l.records().slice(lo..hi), flat[lo..hi], "{lo}..{hi}");
                assert_eq!(l.records().slice(lo..).to_vec(), flat[lo..].to_vec());
            }
            let wf: Vec<&Record> = flat
                .iter()
                .filter(|r| r.kind == RecordKind::WorkFinished)
                .collect();
            assert!(l.of_kind(RecordKind::WorkFinished).eq(wf));
            assert!(l.verify());
            // The serialized form is the flat ledger's, and reads back to the same ledger.
            let json = serde_json::to_string(&l).unwrap();
            let head = serde_json::to_string(&l.digest()).unwrap();
            let flat_json = format!(
                "{{\"records\":{},\"head\":{head},\"capture\":\"off\"}}",
                serde_json::to_string(&flat).unwrap()
            );
            assert_eq!(json, flat_json);
            let back: Ledger = serde_json::from_str(&json).unwrap();
            assert_eq!(back.records(), flat);
            assert!(back.verify());
            assert_eq!(serde_json::to_string(&back).unwrap(), json);
        }
    }

    #[test]
    fn a_fork_shares_sealed_chunks_and_diverges_after_the_fork() {
        let mut a = Ledger::default();
        for i in 0..600 {
            a.append(sample(i));
        }
        let mut b = a.clone();
        assert_eq!(b.records(), a.records());
        assert!(Arc::ptr_eq(&a.sealed[0], &b.sealed[0]));
        assert_eq!(b.tail.len(), 600 - 2 * CHUNK);
        for i in 600..900 {
            a.append(sample(i));
            b.append(sample(i + 1));
        }
        assert_eq!(a.records().slice(..600), b.records().slice(..600));
        assert_ne!(a.records().slice(600..), b.records().slice(600..));
        assert_ne!(a.digest(), b.digest());
        let flat: Vec<Record> = a.records().to_vec();
        assert_eq!(a.digest(), flat_chain(&flat));
        let flat: Vec<Record> = b.records().to_vec();
        assert_eq!(b.digest(), flat_chain(&flat));
    }

    #[test]
    fn a_tampered_snapshot_fails_verification() {
        let mut l = Ledger::default();
        for i in 0..300 {
            l.append(sample(i));
        }
        let json = serde_json::to_string(&l).unwrap();
        let bad = json.replacen("\"bytes\":33", "\"bytes\":34", 1);
        assert_ne!(bad, json);
        let back: Ledger = serde_json::from_str(&bad).unwrap();
        assert!(!back.verify());
    }

    struct CountKinds(BTreeMap<RecordKind, u64>);
    impl Fold for CountKinds {
        fn record(&mut self, r: &Record) {
            *self.0.entry(r.kind).or_default() += 1;
        }
        fn clone_box(&self) -> Box<dyn Fold> {
            Box::new(CountKinds(self.0.clone()))
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn retention_keeps_the_chain_and_the_kernel_kinds() {
        let mut all = Ledger::default();
        let mut few = Ledger::default();
        few.set_retention(Retention::Kinds([RecordKind::TxFinished].into()));
        let i = few.add_fold(Box::new(CountKinds(BTreeMap::new())));
        for n in 0..1000 {
            all.append(sample(n));
            few.append(sample(n));
        }
        assert_eq!(all.digest(), few.digest());
        assert_eq!(few.appended(), 1000);
        let kept: Vec<Record> = all
            .records()
            .iter()
            .filter(|r| {
                matches!(
                    r.kind,
                    RecordKind::TxFinished | RecordKind::WorkFinished | RecordKind::GroundReceived
                )
            })
            .cloned()
            .collect();
        assert_eq!(few.records(), kept);
        for r in all.records() {
            assert_eq!(few.get(r.seq), kept.iter().find(|k| k.seq == r.seq));
        }
        let counts = &few
            .fold(i)
            .unwrap()
            .as_any()
            .downcast_ref::<CountKinds>()
            .unwrap()
            .0;
        let mut expect = BTreeMap::new();
        for r in all.records() {
            *expect.entry(r.kind).or_default() += 1;
        }
        assert_eq!(counts, &expect);
        assert!(few.verify());
        // A fork keeps the retention and the fold's state.
        let fork = few.clone();
        assert_eq!(fork.retention(), few.retention());
        let c = fork
            .fold(i)
            .unwrap()
            .as_any()
            .downcast_ref::<CountKinds>()
            .unwrap();
        assert_eq!(&c.0, counts);
        // A snapshot keeps the retention and the count.
        let back: Ledger = serde_json::from_str(&serde_json::to_string(&few).unwrap()).unwrap();
        assert_eq!((back.appended(), back.records()), (1000, few.records()));
        assert_eq!(back.retention(), few.retention());
    }

    /// The stack encoder in `Ledger::append` writes exactly `Record::canonical()` for every
    /// subject, outcome, action and command state, every option set and unset, extreme field
    /// values and 0 to 16 observers; with 17 or more `append` takes the `canonical_into` path.
    /// The chain head is the BLAKE3 chain over the canonical bytes either way.
    #[test]
    fn the_stack_encoder_writes_the_canonical_bytes_of_every_variant() {
        use crate::command::{CmdState, RejectReason};
        use crate::protect::ProcPhase;
        use oal_contract::PeerAlias;
        let att = AttemptId {
            job: JobId(u64::MAX),
            issuer: AssetId(u32::MAX),
            ordinal: u16::MAX,
        };
        let subjects = [
            Subject::None,
            Subject::Job(JobId(u64::MAX)),
            Subject::Attempt(att),
            Subject::Link(AssetId(1), AssetId(u32::MAX)),
            Subject::Message {
                sender: AssetId(3),
                seq: u64::MAX,
                kind: MsgKind::Offer,
                class: Class::Bulk,
                attempt: None,
            },
            Subject::Message {
                sender: AssetId(u32::MAX),
                seq: 0,
                kind: MsgKind::Advert,
                class: Class::Control,
                attempt: Some(att),
            },
            Subject::Decision {
                seq: u32::MAX,
                job: JobId(1),
            },
            Subject::Timer { id: u32::MAX },
            Subject::Fault { index: 2 },
            Subject::Command { id: u64::MAX },
            Subject::Incident {
                node: AssetId(5),
                ordinal: u32::MAX,
            },
        ];
        let actions = [
            Action::RunLocal,
            Action::Offer {
                peer: PeerAlias(u8::MAX),
                duplicate: true,
            },
            Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
            Action::Query { peer: PeerAlias(3) },
            Action::Defer,
            Action::Procedure(u16::MAX),
        ];
        let mut outcomes = vec![
            Outcome::Ok,
            Outcome::Credited,
            Outcome::Late,
            Outcome::Duplicate,
            Outcome::Invalid,
            Outcome::Kept,
            Outcome::Restarted,
            Outcome::Status(ReplyStatus::Completed),
            Outcome::Passed,
            Outcome::Failed,
            Outcome::Rejected(RejectReason::Margin),
            Outcome::Phase(ProcPhase::Restored),
            Outcome::Resolved,
            Outcome::Unresolved,
            Outcome::Expired,
        ];
        for a in actions {
            outcomes.push(Outcome::Applied(a));
            outcomes.push(Outcome::Fallback(a, FallbackReason::TimedOut));
            outcomes.push(Outcome::Stale(a));
        }
        for c in [
            CmdState::Queued,
            CmdState::InFlight,
            CmdState::Received,
            CmdState::Rejected(RejectReason::GenerationMismatch),
            CmdState::Accepted,
            CmdState::Started,
            CmdState::Completed,
            CmdState::Verified,
            CmdState::Unresolved,
        ] {
            outcomes.push(Outcome::Command(c));
        }
        let mut ledger = Ledger::default();
        let mut head = Digest::default();
        let mut n = 0u64;
        for (i, subject) in subjects.iter().enumerate() {
            for (j, outcome) in outcomes.iter().enumerate() {
                for observers in [0usize, 1, 15, 16, 17, 40] {
                    let set = (i + j + observers) % 2 == 0;
                    let mut r = Record::new(RecordKind::WorkFinished, *subject);
                    r.time = Time(if set { i64::MIN } else { i64::MAX });
                    r.round = u32::MAX;
                    r.phase = Phase::Decide;
                    r.actor = set.then_some(AssetId(u32::MAX));
                    r.peer = (!set).then_some(AssetId(0));
                    r.cause = set.then_some(u64::MAX);
                    r.sampled = set.then_some(Time(i64::MIN));
                    r.received = (!set).then_some(Time(-1));
                    r.bytes = u64::MAX;
                    r.delta = Delta {
                        work: i64::MIN,
                        storage: -1,
                        energy_uj: i64::MAX,
                    };
                    r.outcome = *outcome;
                    r.observers = (0..observers as u32)
                        .map(|k| AssetId(u32::MAX - k))
                        .collect();
                    // `append` numbers the record; encode it as appended.
                    r.seq = n;
                    if observers <= 16 {
                        let mut buf = StackBuf::new(&head.0);
                        buf.write_record(&r);
                        assert_eq!(&buf.as_slice()[..32], &head.0[..]);
                        assert_eq!(&buf.as_slice()[32..], &r.canonical()[..], "{r:?}");
                    }
                    let mut chained = head.0.to_vec();
                    chained.extend_from_slice(&r.canonical());
                    head = Digest(*blake3::hash(&chained).as_bytes());
                    assert_eq!(ledger.append(r), n);
                    assert_eq!(ledger.digest(), head);
                    n += 1;
                }
            }
        }
    }

    /// Every record kind has a bit in the retention mask: the last declared kind is below 128.
    #[test]
    fn every_record_kind_fits_the_retention_mask() {
        assert!((RecordKind::BulkResumed as u32) < 128);
        let all: BTreeSet<RecordKind> = [RecordKind::EpisodeStart, RecordKind::BulkResumed].into();
        let mask = Retention::Kinds(all).mask();
        assert_eq!(mask & 1, 1);
        assert_ne!(mask & (1u128 << (RecordKind::BulkResumed as u32)), 0);
    }
}
