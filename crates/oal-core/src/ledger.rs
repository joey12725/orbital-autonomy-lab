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
use std::fmt;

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
        self.seq.canon(&mut o);
        self.time.canon(&mut o);
        self.round.canon(&mut o);
        o.push(self.phase as u8);
        (self.kind as u16).canon(&mut o);
        self.actor.canon(&mut o);
        self.peer.canon(&mut o);
        canon_subject(&self.subject, &mut o);
        self.cause.canon(&mut o);
        self.sampled.canon(&mut o);
        self.received.canon(&mut o);
        self.bytes.canon(&mut o);
        self.delta.work.canon(&mut o);
        self.delta.storage.canon(&mut o);
        self.delta.energy_uj.canon(&mut o);
        canon_outcome(&self.outcome, &mut o);
        (self.observers.len() as u16).canon(&mut o);
        for a in &self.observers {
            a.canon(&mut o);
        }
        o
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

/// The append-only ledger and its digest chain.
///
/// The capture level is part of the engine's state: a snapshot carries it and a fork keeps it,
/// so a sink attached to a restored or forked engine receives what one attached to the original
/// would. The sink itself is never part of the state.
#[derive(Default, Serialize, Deserialize)]
pub struct Ledger {
    records: Vec<Record>,
    head: Digest,
    #[serde(skip)]
    sink: Option<Box<dyn Sink>>,
    #[serde(default)]
    capture: Capture,
}

impl Clone for Ledger {
    /// A clone (a fork) keeps the capture level and has no sink; attach one explicitly.
    fn clone(&self) -> Self {
        Ledger {
            records: self.records.clone(),
            head: self.head,
            sink: None,
            capture: self.capture,
        }
    }
}

impl fmt::Debug for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ledger")
            .field("records", &self.records.len())
            .field("head", &self.head)
            .finish()
    }
}

impl Ledger {
    /// Appends a record, assigns its sequence, extends the chain, then shows it to the sink.
    pub fn append(&mut self, mut r: Record) -> u64 {
        r.seq = self.records.len() as u64;
        let bytes = r.canonical();
        let mut h = blake3::Hasher::new();
        h.update(&self.head.0);
        h.update(&bytes);
        self.head = Digest(*h.finalize().as_bytes());
        if self.capture != Capture::Off {
            if let Some(s) = self.sink.as_mut() {
                s.record(&r);
            }
        }
        let seq = r.seq;
        self.records.push(r);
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
            let after = self.records.len() as u64;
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
            let after = self.records.len() as u64;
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

    /// The chain head over every record so far.
    pub fn digest(&self) -> Digest {
        self.head
    }
    pub fn records(&self) -> &[Record] {
        &self.records
    }
    pub fn len(&self) -> usize {
        self.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    pub fn get(&self, seq: u64) -> Option<&Record> {
        self.records.get(seq as usize)
    }
    /// Records of one kind, in order.
    pub fn of_kind(&self, kind: RecordKind) -> impl Iterator<Item = &Record> {
        self.records.iter().filter(move |r| r.kind == kind)
    }
    /// Follows cause links back from `seq` to a root, newest first.
    pub fn causes(&self, seq: u64) -> Vec<&Record> {
        let mut out = Vec::new();
        let mut cur = self.get(seq);
        while let Some(r) = cur {
            out.push(r);
            cur = r.cause.filter(|c| *c < r.seq).and_then(|c| self.get(c));
        }
        out
    }
    /// Recomputes the chain from the records and checks it against the head.
    pub fn verify(&self) -> bool {
        let mut head = Digest::default();
        for r in &self.records {
            let mut h = blake3::Hasher::new();
            h.update(&head.0);
            h.update(&r.canonical());
            head = Digest(*h.finalize().as_bytes());
        }
        head == self.head
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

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
}
