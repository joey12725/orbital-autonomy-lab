//! Ground commands: intent, authority, generation checks and their lifecycle.
//!
//! A command carries an immutable command ID, an action, the authority it is issued under, a
//! validity limit and, optionally, the configuration generation it is conditional on. Its life:
//!
//! ```text
//! Queued -> InFlight -> Received -> Rejected{Duplicate | Expired | Authority | GenerationMismatch | Margin}
//!                                 | Accepted -> Started -> Completed -> Verified
//! ```
//!
//! - `Queued` and `InFlight` are ground's states: queued for transmission, last byte sent.
//! - `Received`: the target logged the arrival. An arrival whose command ID the target has seen
//!   before is rejected as a duplicate, whatever its transport sequence, and the earlier outcome
//!   stands: deduplication is by command ID, never by transport ID.
//! - The target rechecks authority, age, generation and margins in the `Apply` phase of the
//!   instant the command arrived, against the state at that phase, and executes only if every
//!   check passes. A rejection changes nothing on the spacecraft.
//! - `Completed` means the effect was applied. `Verified` means a later independent health
//!   measurement ([`crate::protect::HealthSample`]) showed the commanded configuration *and its
//!   effect*: the mode, generation and payload cell the command installed, a worker that passed
//!   the measurement, and the payload running at the compute scale the configuration allows.
//!   Nothing else marks a command verified, on the spacecraft or on the ground.
//! - A measurement that shows the commanded configuration but contradicts its effect (a worker
//!   still stalled, a payload that does not run at the commanded scale) is a failed
//!   verification: the command stays `Completed`, the failure is logged as a failed
//!   `Measurement` of the command, and the node raises a review request
//!   ([`crate::protect::ReviewReason::Unverified`]) once per command. A later measurement that
//!   does show the effect still verifies it. A measurement whose configuration differs (a later
//!   latched transition superseded the command) neither verifies nor fails it.
//!
//! Ground's own record of a command ([`crate::operator::GroundCommand`]) changes only through its
//! own sends and through status reports that actually arrive.

use crate::event::Event;
use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::ledger::{Outcome, Record, RecordKind, Subject};
use crate::message::Payload;
use crate::protect::{HealthSample, PayloadCell, ProcPhase};
use crate::scenario::NodeKind;
use oal_contract::{AssetId, Mode, Time, PPM};
use serde::{Deserialize, Serialize};

/// The immutable, ground-assigned command ID.
pub type CommandId = u64;

/// What a command asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandAction {
    /// Install a full-load configuration: nominal mode, payload serving at full scale.
    ReturnToFullLoad,
    /// Install the limited configuration: payload limited to the controller's limit.
    EnterLimited,
}

/// The authority a command is issued under. Configuration changes need `Operator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Authority {
    /// A spacecraft operator: may change configuration.
    Operator,
    /// A payload customer: may not change a bus or configuration limit.
    Payload,
}

/// Why a target rejected a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    /// The command ID was seen before.
    Duplicate,
    /// The command arrived or was rechecked after its validity limit.
    Expired,
    /// The sender or the authority may not issue this command.
    Authority,
    /// The command was conditional on a configuration generation the target is not running.
    GenerationMismatch,
    /// Executing it would cross a power or thermal margin.
    Margin,
}

/// Where a command stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CmdState {
    Queued,
    InFlight,
    Received,
    Rejected(RejectReason),
    Accepted,
    Started,
    Completed,
    Verified,
    /// Reconciliation could not establish a terminal state.
    Unresolved,
}

impl CmdState {
    /// Rejected and verified commands are finished; nothing further can happen to them.
    pub fn is_terminal(self) -> bool {
        matches!(self, CmdState::Rejected(_) | CmdState::Verified)
    }

    /// Progress order, for keeping the furthest state reported.
    pub fn rank(self) -> u8 {
        match self {
            CmdState::Queued => 0,
            CmdState::InFlight => 1,
            CmdState::Unresolved => 1,
            CmdState::Received => 2,
            CmdState::Accepted => 3,
            CmdState::Started => 4,
            CmdState::Completed => 5,
            CmdState::Rejected(_) | CmdState::Verified => 6,
        }
    }

    /// Canonical bytes, for the ledger.
    pub fn canon_into(self, o: &mut Vec<u8>) {
        let (code, extra) = match self {
            CmdState::Queued => (0, None),
            CmdState::InFlight => (1, None),
            CmdState::Received => (2, None),
            CmdState::Rejected(r) => (3, Some(r as u8)),
            CmdState::Accepted => (4, None),
            CmdState::Started => (5, None),
            CmdState::Completed => (6, None),
            CmdState::Verified => (7, None),
            CmdState::Unresolved => (8, None),
        };
        o.push(code);
        if let Some(e) = extra {
            o.push(e);
        }
    }
}

/// A command as transmitted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandMsg {
    pub id: CommandId,
    /// When ground queued the command.
    pub issued: Time,
    /// Inclusive validity limit.
    pub valid_until: Time,
    /// The configuration generation the command is conditional on, if any.
    pub requires_gen: Option<u32>,
    pub action: CommandAction,
    pub authority: Authority,
}

/// A ground order in the scenario: `station` queues the command for `target` at `queue_at`.
/// Listing the same command ID twice makes the station transmit it again under a fresh
/// transport sequence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandSpec {
    pub id: CommandId,
    pub station: AssetId,
    pub target: AssetId,
    pub queue_at: Time,
    pub valid_until: Time,
    pub requires_gen: Option<u32>,
    pub action: CommandAction,
    pub authority: Authority,
}

/// The configuration a completed command should have produced, and its measurable effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expected {
    pub mode: Mode,
    pub config_gen: u32,
    pub payload: PayloadCell,
    /// The compute scale the commanded configuration allows, parts per million: full scale
    /// for a return to full load, the controller's limit for the limited configuration.
    #[serde(default)]
    pub scale_ppm: u32,
}

impl Expected {
    /// The sample shows the configuration the command installed.
    pub fn configured(&self, s: &HealthSample) -> bool {
        self.mode == s.mode && self.config_gen == s.config_gen && self.payload == s.payload
    }

    /// The sample shows the command's effect: a healthy worker running at the commanded scale.
    pub fn effective(&self, s: &HealthSample) -> bool {
        s.worker_ok && s.payload_scale_ppm == self.scale_ppm
    }
}

/// A command as its target recorded it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SatCommand {
    pub msg: CommandMsg,
    /// The sender of the first arrival.
    pub from: AssetId,
    pub received: Time,
    pub state: CmdState,
    /// When the current state was reached.
    pub at: Time,
    /// Every state reached, in order, with its time.
    pub transitions: Vec<(CmdState, Time)>,
    /// Later arrivals of the same command ID.
    pub duplicates: u32,
    pub expected: Option<Expected>,
    /// When a measurement first showed the commanded configuration without its effect.
    #[serde(default)]
    pub verify_failed: Option<Time>,
}

/// One command's state in a status report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusEntry {
    pub id: CommandId,
    pub state: CmdState,
    /// When the target reached that state.
    pub at: Time,
    pub duplicates: u32,
}

/// A satellite's report on the commands it has received.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusMsg {
    pub node: AssetId,
    pub composed: Time,
    pub entries: Vec<StatusEntry>,
}

impl Kernel {
    fn command_record(&self, n: NodeIx, kind: RecordKind, id: CommandId) -> Record {
        let mut rec = Record::new(kind, Subject::Command { id });
        rec.actor = Some(self.asset(n));
        rec.observers = vec![self.asset(n)];
        rec
    }

    fn command_transition(&mut self, n: NodeIx, id: CommandId, state: CmdState) {
        self.command_transition_sampled(n, id, state, None);
    }

    /// Moves a command to `state`. `sampled` dates the evidence, for a verification.
    fn command_transition_sampled(
        &mut self,
        n: NodeIx,
        id: CommandId,
        state: CmdState,
        sampled: Option<Time>,
    ) {
        let now = self.now();
        if let Some(c) = self.w.nodes[n].ops.commands.get_mut(&id) {
            c.state = state;
            c.at = now;
            c.transitions.push((state, now));
        }
        let kind = match state {
            CmdState::Rejected(_) => RecordKind::CommandRejected,
            CmdState::Accepted => RecordKind::CommandAccepted,
            CmdState::Started => RecordKind::CommandStarted,
            CmdState::Completed => RecordKind::CommandCompleted,
            CmdState::Verified => RecordKind::CommandVerified,
            _ => RecordKind::CommandReceived,
        };
        let mut rec = self.command_record(n, kind, id);
        if let CmdState::Rejected(r) = state {
            rec.outcome = Outcome::Rejected(r);
        }
        rec.sampled = sampled;
        self.log(rec);
    }

    /// A command arrived at node `n` from `from`. Deliver phase.
    pub(crate) fn ops_on_command(
        &mut self,
        n: NodeIx,
        from: NodeIx,
        cmd: crate::command::CommandMsg,
    ) {
        let now = self.now();
        let id = cmd.id;
        let mut rec = self.command_record(n, RecordKind::CommandReceived, id);
        rec.peer = Some(self.asset(from));
        rec.sampled = Some(cmd.issued);
        rec.received = Some(now);
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        if let Some(c) = self.w.nodes[n].ops.commands.get_mut(&id) {
            // Seen before: the earlier outcome stands and nothing executes again.
            c.duplicates += 1;
            let mut rec = self.command_record(n, RecordKind::CommandRejected, id);
            rec.outcome = Outcome::Rejected(RejectReason::Duplicate);
            self.log(rec);
            self.cause = prev;
            return;
        }
        let from_asset = self.asset(from);
        let ops = &mut self.w.nodes[n].ops;
        ops.commands.insert(
            id,
            SatCommand {
                msg: cmd,
                from: from_asset,
                received: now,
                state: CmdState::Received,
                at: now,
                transitions: vec![(CmdState::Received, now)],
                duplicates: 0,
                expected: None,
                verify_failed: None,
            },
        );
        ops.next_apply += 1;
        let aid = ops.next_apply;
        ops.applying.insert(aid, id);
        self.schedule(now, Event::OpsApply { node: n, id: aid });
        self.cause = prev;
    }

    /// The reason node `n` must reject the command, against its state now.
    fn command_check(&self, n: NodeIx, c: &SatCommand) -> Option<RejectReason> {
        let node = &self.w.nodes[n];
        let from_ground = self
            .ix_of(c.from)
            .is_some_and(|x| self.kind(x) == NodeKind::Ground);
        if !from_ground || c.msg.authority != Authority::Operator {
            return Some(RejectReason::Authority);
        }
        if self.now() > c.msg.valid_until {
            return Some(RejectReason::Expired);
        }
        if c.msg.requires_gen.is_some_and(|g| g != node.ops.config_gen) {
            return Some(RejectReason::GenerationMismatch);
        }
        if c.msg.action == CommandAction::ReturnToFullLoad {
            let spec = &self.sc.ops.protect;
            if let Some(soc) = node.power.soc_ppm_at(self.now()) {
                if soc
                    < node
                        .hardware
                        .reserve_ppm
                        .saturating_add(spec.reserve_margin_ppm)
                {
                    return Some(RejectReason::Margin);
                }
            }
            if let Some(t) = node.thermal.temp_mk_at(self.now()) {
                let limit = node.hardware.hot_limit_mk;
                if limit > 0 && t >= limit.saturating_sub(spec.thermal_margin_mk) {
                    return Some(RejectReason::Margin);
                }
            }
        }
        None
    }

    /// Rechecks and, if it passes, executes a received command. Apply phase.
    pub(crate) fn on_ops_apply(&mut self, n: NodeIx, aid: u32) {
        let Some(id) = self.w.nodes[n].ops.applying.remove(&aid) else {
            return self.stale();
        };
        let Some(c) = self.w.nodes[n].ops.commands.get(&id).cloned() else {
            return self.stale();
        };
        if let Some(r) = self.command_check(n, &c) {
            self.command_transition(n, id, CmdState::Rejected(r));
            return;
        }
        self.command_transition(n, id, CmdState::Accepted);
        self.command_transition(n, id, CmdState::Started);
        let expected = match c.msg.action {
            CommandAction::ReturnToFullLoad => {
                self.w.nodes[n].ops.payload = PayloadCell::Serving;
                self.close_incident(n, ProcPhase::Restored);
                self.latch_config(n, Mode::Nominal);
                Expected {
                    mode: Mode::Nominal,
                    config_gen: self.w.nodes[n].ops.config_gen,
                    payload: PayloadCell::Serving,
                    scale_ppm: PPM,
                }
            }
            CommandAction::EnterLimited => {
                let ppm = self.sc.ops.protect.limited_ppm;
                self.w.nodes[n].ops.payload = PayloadCell::Limited { ppm };
                self.latch_config(n, Mode::Limited);
                Expected {
                    mode: Mode::Limited,
                    config_gen: self.w.nodes[n].ops.config_gen,
                    payload: PayloadCell::Limited { ppm },
                    scale_ppm: ppm.min(PPM),
                }
            }
        };
        if let Some(c) = self.w.nodes[n].ops.commands.get_mut(&id) {
            c.expected = Some(expected);
        }
        self.command_transition(n, id, CmdState::Completed);
        self.change_dirty = true;
        // Work already on the worker is now expected to progress: if the worker is still
        // stalled, the watchdog must see it.
        self.stall_watch(n);
    }

    /// Checks completed commands against an independent sample taken at or after their
    /// completion. A sample that shows the commanded configuration and its effect verifies the
    /// command. One that shows the configuration but contradicts the effect is a failed
    /// verification: the command stays completed, a failed measurement of it is logged and,
    /// the first time, a review is requested.
    pub(crate) fn verify_commands(&mut self, n: NodeIx, s: &HealthSample) {
        let mut verified = Vec::new();
        let mut failed = Vec::new();
        for (id, c) in self.w.nodes[n].ops.commands.iter() {
            let Some(e) = c.expected else { continue };
            if c.state != CmdState::Completed || c.at > s.at || !e.configured(s) {
                continue;
            }
            if e.effective(s) {
                verified.push(*id);
            } else {
                failed.push((*id, c.verify_failed.is_none()));
            }
        }
        for id in verified {
            self.command_transition_sampled(n, id, CmdState::Verified, Some(s.at));
        }
        for (id, first) in failed {
            if let Some(c) = self.w.nodes[n].ops.commands.get_mut(&id) {
                c.verify_failed.get_or_insert(s.at);
            }
            let mut rec = self.command_record(n, RecordKind::Measurement, id);
            rec.sampled = Some(s.at);
            rec.outcome = Outcome::Failed;
            let seq = self.log(rec);
            if first {
                let prev = self.cause.replace(seq);
                self.raise_unverified_review(n);
                self.cause = prev;
            }
        }
    }

    /// The node's command states, by command ID.
    pub(crate) fn command_status(&self, n: NodeIx) -> Vec<StatusEntry> {
        self.w.nodes[n]
            .ops
            .commands
            .iter()
            .map(|(id, c)| StatusEntry {
                id: *id,
                state: c.state,
                at: c.at,
                duplicates: c.duplicates,
            })
            .collect()
    }

    // ----- ground side ------------------------------------------------------------------------

    /// Ground station `g` queues the scheduled command `index`.
    pub(crate) fn ground_queue_command(&mut self, g: NodeIx, index: usize) {
        let Some(spec) = self.sc.ops.commands.get(index).cloned() else {
            return;
        };
        let Some(target) = self.ix_of(spec.target) else {
            return;
        };
        let now = self.now();
        let Some(book) = self.w.nodes[g].ops.book.as_mut() else {
            return;
        };
        let entry =
            book.commands
                .entry_or_insert_with(spec.id, || crate::operator::GroundCommand {
                    msg: CommandMsg {
                        id: spec.id,
                        issued: now,
                        valid_until: spec.valid_until,
                        requires_gen: spec.requires_gen,
                        action: spec.action,
                        authority: spec.authority,
                    },
                    target: spec.target,
                    state: CmdState::Queued,
                    state_at: now,
                    status_received: None,
                    sends: 0,
                    duplicates_reported: 0,
                    accounting: crate::operator::Accounting::Open,
                });
        entry.sends += 1;
        let msg = entry.msg.clone();
        let sends = entry.sends;
        let mut rec = self.command_record(g, RecordKind::CommandQueued, spec.id);
        rec.peer = Some(spec.target);
        rec.bytes = sends as u64;
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.send(g, target, Payload::Command(msg), 0);
        self.cause = prev;
    }

    /// The last byte of a command left node `n`.
    pub(crate) fn ground_command_sent(&mut self, n: NodeIx, id: CommandId) {
        let now = self.now();
        if let Some(c) = self.w.nodes[n]
            .ops
            .book
            .as_mut()
            .and_then(|b| b.commands.get_mut(&id))
        {
            if c.state == CmdState::Queued {
                c.state = CmdState::InFlight;
                c.state_at = now;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_and_verified_are_the_terminal_states() {
        let all = [
            CmdState::Queued,
            CmdState::InFlight,
            CmdState::Received,
            CmdState::Rejected(RejectReason::GenerationMismatch),
            CmdState::Accepted,
            CmdState::Started,
            CmdState::Completed,
            CmdState::Verified,
            CmdState::Unresolved,
        ];
        let terminal: Vec<_> = all.iter().filter(|s| s.is_terminal()).collect();
        assert_eq!(
            terminal,
            vec![
                &CmdState::Rejected(RejectReason::GenerationMismatch),
                &CmdState::Verified
            ]
        );
        // Progress order: a later report never moves ground backwards.
        assert!(CmdState::Completed.rank() > CmdState::Started.rank());
        assert!(CmdState::Verified.rank() > CmdState::Completed.rank());
        assert!(CmdState::Unresolved.rank() < CmdState::Received.rank());
    }

    #[test]
    fn canonical_bytes_distinguish_reasons() {
        let bytes = |s: CmdState| {
            let mut o = Vec::new();
            s.canon_into(&mut o);
            o
        };
        assert_ne!(
            bytes(CmdState::Rejected(RejectReason::Duplicate)),
            bytes(CmdState::Rejected(RejectReason::Expired))
        );
        assert_eq!(bytes(CmdState::Verified), vec![7]);
    }
}
