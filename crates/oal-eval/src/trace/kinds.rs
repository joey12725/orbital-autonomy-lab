//! `kinds.json`: what each record kind means and what its `bytes` field counts.
//!
//! `bytes` is a general count field. For transfers and storage it is bytes; for some kinds it
//! carries another integer, listed here so a viewer never labels a window index as bytes.

use oal_core::RecordKind;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// One record kind.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KindInfo {
    pub name: String,
    /// The code in the record's canonical bytes.
    pub code: u16,
    /// What `bytes` counts, with its unit; `unused` when it is always zero.
    pub bytes: String,
    /// Which `delta` fields the kind sets.
    pub delta: String,
    pub description: String,
}

/// Every kind this exporter describes, in canonical code order.
const KNOWN: [RecordKind; 48] = [
    RecordKind::EpisodeStart,
    RecordKind::EpisodeEnd,
    RecordKind::JobReleased,
    RecordKind::DecisionRaised,
    RecordKind::DecisionApplied,
    RecordKind::MenuOverflow,
    RecordKind::PeerOverflow,
    RecordKind::AttemptAssigned,
    RecordKind::OfferAccepted,
    RecordKind::OfferDenied,
    RecordKind::InputCommitted,
    RecordKind::InputReceipted,
    RecordKind::ReceiptTimeout,
    RecordKind::QuerySent,
    RecordKind::ReplyReceived,
    RecordKind::QueryTimeout,
    RecordKind::RetryDeadline,
    RecordKind::WorkQueued,
    RecordKind::WorkStarted,
    RecordKind::WorkFinished,
    RecordKind::ResultStaged,
    RecordKind::ResultForwarded,
    RecordKind::ResultReceived,
    RecordKind::ResultDiscarded,
    RecordKind::CustodyReleased,
    RecordKind::GroundReceived,
    RecordKind::WindowOpened,
    RecordKind::WindowClosed,
    RecordKind::TerminalsAllocated,
    RecordKind::TerminalsBusy,
    RecordKind::TerminalsReleased,
    RecordKind::LinkUp,
    RecordKind::LinkDown,
    RecordKind::SlotEdge,
    RecordKind::MsgQueued,
    RecordKind::TxStarted,
    RecordKind::TxSuspended,
    RecordKind::TxFinished,
    RecordKind::TxInterrupted,
    RecordKind::MsgDelivered,
    RecordKind::MsgLost,
    RecordKind::MsgDelayed,
    RecordKind::TimerFired,
    RecordKind::FaultApplied,
    RecordKind::ScaleChanged,
    RecordKind::LinkEnableChanged,
    RecordKind::ModeChanged,
    RecordKind::StorageOverflow,
];

/// The snake-case name of a kind.
pub fn kind_name(k: RecordKind) -> String {
    match serde_json::to_value(k) {
        Ok(serde_json::Value::String(s)) => s,
        _ => format!("{k:?}"),
    }
}

/// The description of one kind.
pub fn kind_info(k: RecordKind) -> KindInfo {
    use RecordKind as K;
    let (bytes, delta, description) = match k {
        K::EpisodeStart => ("node count", "none", "The episode began."),
        K::EpisodeEnd => ("number of jobs credited at ground", "none", "The episode reached its horizon or ran out of events."),
        K::JobReleased => ("input bytes, B", "storage, positive", "A job's input appeared at its holder."),
        K::DecisionRaised => ("menu length, entries", "none", "A node was asked for a placement decision. Its record is in decisions.jsonl."),
        K::DecisionApplied => ("unused", "none", "The response, or the fallback, was revalidated and applied or rejected as stale. sampled is when it was raised, received when it was applied."),
        K::MenuOverflow => ("menu entries that did not fit, entries", "none", "Candidates beyond the menu bound were left off the record."),
        K::PeerOverflow => ("neighbours beyond the record bound, nodes", "none", "A node has more neighbours than a record can show."),
        K::AttemptAssigned => ("unused", "none", "A holder created an attempt: peer is the worker, absent for a local attempt."),
        K::OfferAccepted => ("unused", "none", "A worker accepted an offer."),
        K::OfferDenied => ("unused", "none", "A worker declined an offer."),
        K::InputCommitted => ("input bytes, B", "storage, positive", "A worker committed a received input durably."),
        K::InputReceipted => ("unused", "none", "The holder received a custody receipt for an input."),
        K::ReceiptTimeout => ("unused", "none", "An expected receipt did not arrive in time."),
        K::QuerySent => ("unused", "none", "The holder asked a worker for the status of an attempt."),
        K::ReplyReceived => ("unused", "none", "A status reply arrived; outcome carries the status."),
        K::QueryTimeout => ("unused", "none", "A status query went unanswered."),
        K::RetryDeadline => ("unused", "none", "The last feasible retry time, computed locally, arrived."),
        K::WorkQueued => ("unused", "none", "An attempt joined a node's compute queue."),
        K::WorkStarted => ("unused", "none", "A worker started an attempt."),
        K::WorkFinished => ("unused", "work", "A worker finished an attempt. Exactly one per completed attempt."),
        K::ResultStaged => ("result bytes, B", "none", "A result is held by a node with a ground contact."),
        K::ResultForwarded => ("result bytes, B", "none", "A result was queued toward the next hop."),
        K::ResultReceived => ("result bytes, B", "none", "A node took custody of a result from a peer."),
        K::ResultDiscarded => ("unused", "none", "A result was refused because this node already handled one for the same job; outcome is duplicate."),
        K::CustodyReleased => ("unused", "storage, negative", "A node released custody of an input or result and freed its storage."),
        K::GroundReceived => ("result bytes, B", "none", "A ground station received a result; outcome is credited, late, duplicate or invalid."),
        K::WindowOpened => ("window index", "none", "A scripted or computed contact window opened."),
        K::WindowClosed => ("unused", "none", "A contact window closed."),
        K::TerminalsAllocated => ("unused", "none", "Both endpoints committed a terminal to the link."),
        K::TerminalsBusy => ("unused", "none", "A window opened but an endpoint had no free terminal."),
        K::TerminalsReleased => ("unused", "none", "The endpoints released their terminals."),
        K::LinkUp => ("unused", "none", "The link can carry bytes. Both endpoints observe it."),
        K::LinkDown => ("unused", "none", "The link stopped carrying bytes. Both endpoints observe it."),
        K::SlotEdge => ("unused", "none", "A slot inside a window began or ended."),
        K::MsgQueued => ("message bytes, B", "none", "The sender queued a message on one link direction."),
        K::TxStarted => ("bytes still to send, B", "none", "The first remaining byte went on the air."),
        K::TxSuspended => ("bytes sent before the pause, B", "none", "A bulk transfer paused for control traffic and keeps its progress."),
        K::TxFinished => ("message bytes, B", "none", "The last byte left the sender. The sender observes only this."),
        K::TxInterrupted => ("bytes sent before the stop, B", "none", "The direction became unusable during a transfer; outcome is kept or restarted."),
        K::MsgDelivered => ("message bytes, B", "none", "The message reached the receiver's inbox. sampled is when it was queued, received when it arrived."),
        K::MsgLost => ("message bytes, B", "none", "The message was lost in transit. No node observes a loss."),
        K::MsgDelayed => ("unused", "none", "The message was held in transit beyond the link delay."),
        K::TimerFired => ("unused", "none", "A node-local timer fired."),
        K::FaultApplied => ("unused", "none", "A private fault took effect. It never appears in a local decision record."),
        K::ScaleChanged => ("compute scale, parts per million", "none", "A node's compute speed changed."),
        K::LinkEnableChanged => ("1 when enabled, 0 when disabled", "none", "A link-enable cell changed."),
        K::ModeChanged => ("configuration generation", "none", "A node's operating mode changed."),
        K::StorageOverflow => ("bytes over capacity, B", "none", "A node's stored bytes exceeded its capacity."),
        #[allow(unreachable_patterns)]
        _ => ("not described by this exporter version", "not described", "Not described by this exporter version."),
    };
    KindInfo {
        name: kind_name(k),
        code: k as u16,
        bytes: bytes.into(),
        delta: delta.into(),
        description: description.into(),
    }
}

/// Every known kind plus any other kind the trace contains, in code order.
pub(crate) fn kind_table(seen: &BTreeSet<RecordKind>) -> Vec<KindInfo> {
    let mut all: BTreeSet<RecordKind> = KNOWN.iter().copied().collect();
    all.extend(seen.iter().copied());
    let mut out: Vec<KindInfo> = all.into_iter().map(kind_info).collect();
    out.sort_by_key(|k| k.code);
    out
}
