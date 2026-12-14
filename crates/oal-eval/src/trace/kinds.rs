//! `kinds.json`: what each record kind means and what its `bytes` field counts.
//!
//! `bytes` is a general count field. For transfers and storage it is bytes; for some kinds it
//! carries another integer, listed here so a viewer never labels a window index as bytes.

use oal_core::RecordKind;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// What the ledger's storage deltas cover, for `kinds.json` readers and `header.json` notes.
/// The deltas are exact for what they record but are not a storage balance; deriving occupancy
/// from them needs the result custody the ledger leaves out.
pub const STORAGE_DELTA_NOTE: &str =
    "Storage deltas cover job inputs only, plus custody releases: \
storage taken by an input (job_released, input_committed) is positive and storage freed by \
custody_released (of an input or a result) is negative. A worker freeing the input when its work \
finishes, and a node taking custody of a result (work_finished, result_received), carry no storage \
delta. Summing delta.storage per node therefore does not give occupancy and can go negative.";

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
const KNOWN: [RecordKind; 94] = [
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
    RecordKind::StallDetected,
    RecordKind::AttemptAborted,
    RecordKind::ProcedureChanged,
    RecordKind::Measurement,
    RecordKind::SelfTest,
    RecordKind::FalseRecovery,
    RecordKind::ReviewRequested,
    RecordKind::CommandQueued,
    RecordKind::CommandReceived,
    RecordKind::CommandRejected,
    RecordKind::CommandAccepted,
    RecordKind::CommandStarted,
    RecordKind::CommandCompleted,
    RecordKind::CommandVerified,
    RecordKind::CommandStatusReceived,
    RecordKind::HealthReported,
    RecordKind::HealthReceived,
    RecordKind::IncidentReported,
    RecordKind::IncidentReceived,
    RecordKind::Reconciled,
    RecordKind::NodeRebooted,
    RecordKind::WorkRestarted,
    RecordKind::MsgDuplicated,
    RecordKind::IlluminationChanged,
    RecordKind::PayloadShed,
    RecordKind::PayloadRestored,
    RecordKind::BulkPaused,
    RecordKind::BusSafeEntered,
    RecordKind::BusSafeCleared,
    RecordKind::DischargeCapped,
    RecordKind::BatteryEmpty,
    RecordKind::RadioRestricted,
    RecordKind::RadioRestored,
    RecordKind::ThermalThrottled,
    RecordKind::ThermalRecovered,
    RecordKind::ThermalTripped,
    RecordKind::ThermalTripCleared,
    RecordKind::ResultRetransmitted,
    RecordKind::CustodyRefused,
    RecordKind::MsgWithdrawn,
    RecordKind::AttemptWithdrawn,
    RecordKind::ReservationReleased,
    RecordKind::WindowSkipped,
    RecordKind::ForecastReceived,
    RecordKind::PeerUnaliased,
    RecordKind::BulkResumed,
];

/// The snake-case name of a kind.
pub fn kind_name(k: RecordKind) -> String {
    match serde_json::to_value(k) {
        Ok(serde_json::Value::String(s)) => s,
        _ => format!("{k:?}"),
    }
}

/// The description of one kind. The match is exhaustive: a new [`RecordKind`] does not
/// compile until it is described here and listed in `KNOWN`.
pub fn kind_info(k: RecordKind) -> KindInfo {
    use RecordKind as K;
    let (bytes, delta, description) = match k {
        K::EpisodeStart => ("node count", "none", "The episode began."),
        K::EpisodeEnd => ("number of jobs credited at ground", "none", "The episode reached its horizon or ran out of events."),
        K::JobReleased => ("input bytes, B", "storage, positive: the input (storage deltas cover job inputs only; see custody_released)", "A job's input appeared at its holder."),
        K::DecisionRaised => ("menu length, entries", "none", "A node was asked for a placement decision. Its record is in decisions.jsonl."),
        K::DecisionApplied => ("unused", "none", "The response, or the fallback, was revalidated and applied or rejected as stale. sampled is when it was raised, received when it was applied."),
        K::MenuOverflow => ("menu entries that did not fit, entries", "none", "Candidates beyond the menu bound were left off the record."),
        K::PeerOverflow => ("neighbours beyond the record bound, nodes", "none", "A node has more neighbours than a record can show."),
        K::AttemptAssigned => ("unused", "none", "A holder created an attempt: peer is the worker, absent for a local attempt."),
        K::OfferAccepted => ("unused", "none", "A worker accepted an offer."),
        K::OfferDenied => ("unused", "none", "A worker declined an offer."),
        K::InputCommitted => ("input bytes, B", "storage, positive: the input (storage deltas cover job inputs only; see custody_released)", "A worker committed a received input durably."),
        K::InputReceipted => ("unused", "none", "The holder received a custody receipt for an input."),
        K::ReceiptTimeout => ("unused", "none", "An expected receipt did not arrive in time."),
        K::QuerySent => ("unused", "none", "The holder asked a worker for the status of an attempt."),
        K::ReplyReceived => ("unused", "none", "A status reply arrived; outcome carries the status."),
        K::QueryTimeout => ("unused", "none", "A status query went unanswered."),
        K::RetryDeadline => ("unused", "none", "The last feasible retry time, computed locally, arrived."),
        K::WorkQueued => ("unused", "none", "An attempt joined a node's compute queue."),
        K::WorkStarted => ("unused", "none", "A worker started an attempt."),
        K::WorkFinished => ("unused", "work; no storage delta, although the worker frees the input and takes custody of the result", "A worker finished an attempt. Exactly one per completed attempt."),
        K::ResultStaged => ("result bytes, B", "none", "A result is held by a node with a ground contact."),
        K::ResultForwarded => ("result bytes, B", "none", "A result was queued toward the next hop."),
        K::ResultReceived => ("result bytes, B", "none; the result taken into custody is not recorded as storage", "A node took custody of a result from a peer."),
        K::ResultDiscarded => ("unused", "none", "A node acknowledged a copy of a result it does not keep, because it holds the job's result or a station acknowledged the job to it; outcome is duplicate."),
        K::CustodyReleased => ("unused", "storage, negative: the input or result freed. Storage deltas cover job inputs only: a result's custody is never added, so per-node sums are not occupancy", "A node released custody of an input or result and freed its storage. Ledger storage deltas cover job inputs only: taking custody of a result (work_finished, result_received) records no storage delta, so summing delta.storage per node does not give occupancy and can go negative."),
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
        // Operations: protective controller, recovery procedure, commands, operator records.
        K::StallDetected => ("unused", "none", "The protective controller found a payload worker making no progress; subject is the incident."),
        K::AttemptAborted => ("unused", "none", "Running work was stopped and its progress discarded; outcome kept when the durable input survives a reboot."),
        K::ProcedureChanged => ("unused", "none", "A recovery procedure changed phase; outcome is the new phase."),
        K::Measurement => ("unused", "none", "A fresh independent measurement of the payload; outcome is passed or failed."),
        K::SelfTest => ("unused", "none", "A self-test finished; outcome is passed or failed."),
        K::FalseRecovery => ("unused", "none", "A declared recovery was contradicted by a later detection."),
        K::ReviewRequested => ("unused", "none", "A node asked ground for review, counted when raised whether or not it can be delivered."),
        K::CommandQueued => ("transmissions of this command so far, count", "none", "Ground queued a command for transmission; peer is the target."),
        K::CommandReceived => ("unused", "none", "A command arrived at its target. One record per transport arrival."),
        K::CommandRejected => ("unused", "none", "The target rejected a command; outcome carries the reason."),
        K::CommandAccepted => ("unused", "none", "The target accepted a command."),
        K::CommandStarted => ("unused", "none", "The target started executing a command."),
        K::CommandCompleted => ("unused", "none", "The target completed a command."),
        K::CommandVerified => ("unused", "none", "An independent measurement after completion confirmed the commanded state."),
        K::CommandStatusReceived => ("unused", "none", "Ground updated its record of a command from a satellite report; outcome is the reported state."),
        K::HealthReported => ("configuration generation", "none", "A satellite sent a health summary."),
        K::HealthReceived => ("configuration generation", "none", "Ground received a health summary; sampled is when it was composed."),
        K::IncidentReported => ("unused", "none", "A satellite sent its incident record; outcome is the procedure phase."),
        K::IncidentReceived => ("unused", "none", "Ground received an incident record; outcome is the procedure phase."),
        K::Reconciled => ("unused", "none", "Ground's account of one item at the end of a contact; outcome is resolved or unresolved."),
        K::NodeRebooted => ("time the payload computer is down, us", "none", "A node's payload computer rebooted."),
        K::WorkRestarted => ("unused", "none", "Work preserved across a reboot started again on a worker."),
        K::MsgDuplicated => ("message bytes, B", "none", "A message was delivered twice; the copy carries a fresh transport sequence."),
        // Power and thermal.
        K::IlluminationChanged => ("sunlit fraction, parts per million", "none", "A node's illumination changed."),
        K::PayloadShed => ("stored energy, uJ", "none", "The payload-reserve latch engaged and the payload was shed."),
        K::PayloadRestored => ("stored energy, uJ", "none", "The payload-reserve latch cleared after its dwell."),
        K::BulkPaused => ("stored energy, uJ", "none", "Bulk sends paused: payload shed and still net-negative with the payload off. Links, terminals and control traffic stay."),
        K::BusSafeEntered => ("stored energy, uJ", "none", "The bus-reserve latch engaged."),
        K::BusSafeCleared => ("stored energy, uJ", "none", "The bus-reserve latch cleared after its dwell."),
        K::DischargeCapped => ("shedding level: 0 none, 1 payload, 2 payload and radio", "none", "The discharge-cap shedding level changed."),
        K::BatteryEmpty => ("stored energy, uJ", "none", "The energy store reached empty."),
        K::RadioRestricted => ("stored energy, uJ", "none", "The radio was restricted to the command path."),
        K::RadioRestored => ("stored energy, uJ", "none", "The radio restriction was lifted."),
        K::ThermalThrottled => ("temperature, mK", "none", "The thermal throttle engaged."),
        K::ThermalRecovered => ("temperature, mK", "none", "The thermal throttle released."),
        K::ThermalTripped => ("temperature, mK", "none", "The thermal trip engaged and the payload stopped."),
        K::ThermalTripCleared => ("temperature, mK", "none", "The thermal trip was reset."),
        K::ResultRetransmitted => ("result bytes, B", "none", "A node sent a result again because its custody receipt was overdue or the next hop refused it; peer is the new next hop."),
        K::CustodyRefused => ("result bytes, B", "none", "A node short of storage refused custody of a result; the sender keeps it."),
        K::MsgWithdrawn => ("bytes already sent, B", "none", "A queued message was taken off its link before it finished; bytes already sent are dropped."),
        K::AttemptWithdrawn => ("unused", "none", "A holder withdrew an attempt whose input had not left; outcome duplicate (job complete) or expired (no answer, silent peer, input never left)."),
        K::ReservationReleased => ("input bytes, B", "none", "A worker released a reservation whose input never arrived; outcome expired (lease) or status (input missing)."),
        K::WindowSkipped => ("window index", "none", "A zero-length window, or one wholly before the episode start, carried nothing."),
        K::ForecastReceived => ("contacts in the issue, contacts", "none", "Ground's forecast issue for one station (peer) reached the node at its issue time. It replaces the node's earlier forecasts of that station."),
        K::PeerUnaliased => ("neighbours beyond the alias space, nodes", "none", "A node has more neighbours than peer aliases can name. They get no alias and are never named by another peer's."),
        K::BulkResumed => ("stored energy, uJ", "none", "Bulk sends resumed: supply covers the load with the payload off, or the payload shed cleared."),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_lists_every_kind_in_code_order() {
        // `KNOWN` is the enum in declaration order: kind `i` has code `i`, so every kind the
        // operations and power/thermal subsystems append is listed and described.
        for (i, k) in KNOWN.iter().enumerate() {
            assert_eq!(*k as u16 as usize, i, "{k:?}");
            let info = kind_info(*k);
            assert!(
                !info.description.is_empty() && !info.bytes.is_empty(),
                "{k:?}"
            );
        }
        assert_eq!(
            KNOWN.last().copied(),
            Some(RecordKind::BulkResumed),
            "a kind was appended to RecordKind; describe it here"
        );
        let table = kind_table(&BTreeSet::new());
        assert_eq!(table.len(), KNOWN.len());
        for name in [
            "command_rejected",
            "reconciled",
            "payload_shed",
            "thermal_tripped",
        ] {
            assert!(table.iter().any(|k| k.name == name), "{name}");
        }
    }
}
