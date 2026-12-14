//! The operator's records on a ground station, and reconciliation at contact.
//!
//! Ground knows only what it was provisioned with and what actually reached it: its own command
//! sends, results, health reports, command status reports and incident records. Every
//! observation keeps two times, when the spacecraft took it (`sampled`) and when ground received
//! it (`received`). A satellite whose last observation is older than `stale_after` has unknown
//! health; unknown is a legitimate status, not an error.
//!
//! Reconciliation: when a contact with a satellite ends, ground walks every command it sent to
//! the satellite, every attempt by the satellite it knows of and every incident the satellite
//! reported. Each one is either terminal on the evidence that arrived or explicitly
//! `Unresolved`. Nothing is inferred: a command that completed but was never shown by a later
//! health measurement stays unverified, and an incident whose record did not arrive stays open.
//!
//! A report or result that arrives after its contact was reconciled (a packet delayed or
//! duplicated across the end of the contact) is reconciled on arrival: every item about the
//! satellite is accounted again on the evidence now held, each change is logged as
//! `Reconciled`, the last contact's unresolved count is updated, and the contact is accounted
//! at that arrival once every item is terminal.

use crate::command::{CmdState, CommandId, CommandMsg, StatusEntry};
use crate::ids::{AttemptId, NodeIx, SortedMap};
use crate::kernel::Kernel;
use crate::ledger::{Outcome, Record, RecordKind, Subject};
use crate::message::{Message, Payload};
use crate::ops::OpsTimer;
use crate::protect::{HealthSample, PayloadCell, ProcPhase, Procedure, Review};
use crate::protocol::Stage;
use crate::scenario::NodeKind;
use crate::timers::TimerKind;
use oal_contract::{AssetId, Dur, Mode, Time};
use serde::{Deserialize, Serialize};

/// The operator block of a scenario.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorSpec {
    /// An observation older than this leaves the satellite's health unknown.
    pub stale_after: Dur,
    /// The last report each station holds for a satellite at episode start.
    #[serde(default)]
    pub last_reports: Vec<ProvisionedReport>,
}

impl Default for OperatorSpec {
    fn default() -> Self {
        OperatorSpec {
            stale_after: Dur::secs(3600),
            last_reports: Vec::new(),
        }
    }
}

/// A health observation a station holds at episode start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvisionedReport {
    pub node: AssetId,
    pub station: AssetId,
    /// When the satellite took the measurement.
    pub sampled: Time,
    pub config_gen: u32,
    pub mode: Mode,
}

/// The incident a health report mentions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncidentBrief {
    pub ordinal: u32,
    pub phase: ProcPhase,
    pub detected: Time,
}

/// A health report, sent in the health slot of a return contact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthReport {
    pub node: AssetId,
    pub sample: HealthSample,
    pub incident: Option<IncidentBrief>,
    /// Review requests raised so far.
    pub reviews_raised: u32,
}

/// One attempt in an incident record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptLine {
    pub attempt: AttemptId,
    /// The worker, `None` for a local attempt.
    pub peer: Option<AssetId>,
    pub stage: Stage,
    /// The protective controller stopped it.
    pub aborted: bool,
}

/// The incident record, sent in the incident slot of a return contact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncidentReport {
    pub node: AssetId,
    pub composed: Time,
    pub procedure: Procedure,
    pub reviews: Vec<Review>,
    /// Every attempt the node issued for the jobs the incident touched.
    pub attempts: Vec<AttemptLine>,
    pub commands: Vec<StatusEntry>,
}

/// Where the source of an observation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObsSource {
    Provisioned,
    Health,
}

/// One dated observation of a satellite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    pub source: ObsSource,
    /// When the satellite took it.
    pub sampled: Time,
    /// When ground received it. Provisioned records were received at or before episode start.
    pub received: Time,
    pub mode: Mode,
    pub config_gen: u32,
    pub gen_since: Option<Time>,
    pub payload: Option<PayloadCell>,
    pub worker_ok: Option<bool>,
    pub bus_ok: Option<bool>,
}

/// What the operator can say about a satellite's health now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthView {
    /// The last observation is recent enough to stand.
    Known { obs: Observation, age: Dur },
    /// No observation, or the last one is older than the staleness limit.
    Unknown {
        last: Option<Observation>,
        age: Option<Dur>,
    },
}

/// Ground's account of an item at reconciliation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accounting {
    #[default]
    Open,
    Resolved,
    Unresolved,
}

/// A command as ground knows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundCommand {
    pub msg: CommandMsg,
    pub target: AssetId,
    /// The furthest state ground has evidence for.
    pub state: CmdState,
    /// When the target reached that state, or when ground set it.
    pub state_at: Time,
    /// When the last status report about it arrived.
    pub status_received: Option<Time>,
    /// Transmissions queued.
    pub sends: u32,
    /// Duplicate arrivals the target reported.
    pub duplicates_reported: u32,
    /// Ground's account of the command at its last reconciliation.
    #[serde(default)]
    pub accounting: Accounting,
}

/// An attempt as ground knows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundAttempt {
    pub attempt: AttemptId,
    /// The stage in the last incident record, with the record's composition time.
    pub reported: Option<(Stage, Time)>,
    /// A result for the attempt reached ground: its outcome and arrival.
    pub result: Option<(Outcome, Time)>,
    pub aborted: bool,
    pub accounting: Accounting,
}

impl GroundAttempt {
    /// Terminal on the evidence ground holds.
    pub fn is_terminal(&self) -> bool {
        self.result.is_some()
            || self
                .reported
                .is_some_and(|(s, _)| matches!(s, Stage::Denied | Stage::Completed))
    }
}

/// An incident as ground knows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundIncident {
    pub node: AssetId,
    pub ordinal: u32,
    /// The last phase reported, with the measurement time it was reported at.
    pub phase: ProcPhase,
    pub phase_sampled: Time,
    pub detected: Time,
    /// When ground first heard of it.
    pub first_heard: Time,
    pub record: Option<Procedure>,
    pub record_received: Option<Time>,
    pub accounting: Accounting,
}

/// One contact with a satellite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contact {
    pub node: AssetId,
    pub opened: Time,
    pub closed: Option<Time>,
    /// When every item about the satellite became terminal during this contact.
    pub accounted_at: Option<Time>,
    /// Items left unresolved at reconciliation.
    pub unresolved: u32,
}

/// The operator's records on one station.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorBook {
    pub station: AssetId,
    pub stale_after: Dur,
    /// The last observation per satellite.
    pub sats: SortedMap<AssetId, Observation>,
    pub commands: SortedMap<CommandId, GroundCommand>,
    pub attempts: SortedMap<AttemptId, GroundAttempt>,
    pub incidents: SortedMap<(AssetId, u32), GroundIncident>,
    /// Review requests reported per satellite.
    pub reviews: SortedMap<AssetId, Vec<Review>>,
    pub contacts: Vec<Contact>,
}

impl OperatorBook {
    /// The records `station` holds at episode start.
    pub fn provision(station: AssetId, spec: &OperatorSpec) -> OperatorBook {
        let mut sats = SortedMap::new();
        for r in spec.last_reports.iter().filter(|r| r.station == station) {
            let obs = Observation {
                source: ObsSource::Provisioned,
                sampled: r.sampled,
                received: r.sampled.min(Time::ZERO),
                mode: r.mode,
                config_gen: r.config_gen,
                gen_since: None,
                payload: None,
                worker_ok: None,
                bus_ok: None,
            };
            let keep = sats
                .get(&r.node)
                .is_none_or(|o: &Observation| o.sampled <= r.sampled);
            if keep {
                sats.insert(r.node, obs);
            }
        }
        OperatorBook {
            station,
            stale_after: spec.stale_after,
            sats,
            commands: SortedMap::new(),
            attempts: SortedMap::new(),
            incidents: SortedMap::new(),
            reviews: SortedMap::new(),
            contacts: Vec::new(),
        }
    }

    /// The operator's view of `node`'s health at `now`.
    pub fn health(&self, node: AssetId, now: Time) -> HealthView {
        match self.sats.get(&node) {
            Some(o) => {
                let age = now.saturating_since(o.sampled);
                if age <= self.stale_after {
                    HealthView::Known { obs: *o, age }
                } else {
                    HealthView::Unknown {
                        last: Some(*o),
                        age: Some(age),
                    }
                }
            }
            None => HealthView::Unknown {
                last: None,
                age: None,
            },
        }
    }

    /// Every item about `node` is terminal on the evidence held.
    fn accounted(&self, node: AssetId) -> bool {
        self.commands
            .values()
            .filter(|c| c.target == node)
            .all(|c| c.state.is_terminal())
            && self
                .attempts
                .values()
                .filter(|a| a.attempt.issuer == node)
                .all(|a| a.is_terminal())
            && self
                .incidents
                .values()
                .filter(|i| i.node == node)
                .all(|i| i.record_received.is_some())
    }

    /// The open contact with `node`.
    fn open_contact(&mut self, node: AssetId) -> Option<&mut Contact> {
        self.contacts
            .iter_mut()
            .rev()
            .find(|c| c.node == node && c.closed.is_none())
    }
}

impl Kernel {
    fn book_mut(&mut self, g: NodeIx) -> Option<&mut OperatorBook> {
        self.w.nodes[g].ops.book.as_mut()
    }

    fn ground_record(&self, g: NodeIx, kind: RecordKind, subject: Subject) -> Record {
        let mut rec = Record::new(kind, subject);
        rec.actor = Some(self.asset(g));
        rec.observers = vec![self.asset(g)];
        rec
    }

    /// Marks the open contact with `node` accounted if every item is terminal. When the last
    /// contact with `node` was already reconciled, reconciles the evidence that just arrived.
    fn check_accounted(&mut self, g: NodeIx, node: AssetId) {
        let now = self.now();
        let Some(book) = self.book_mut(g) else { return };
        let accounted = book.accounted(node);
        if let Some(c) = book.open_contact(node) {
            if accounted {
                c.accounted_at.get_or_insert(now);
            }
            return;
        }
        if book.contacts.iter().any(|c| c.node == node) {
            self.reconcile_items(g, node, false);
        }
    }

    /// A report from a satellite reached ground station `g`.
    pub(crate) fn operator_on_report(&mut self, g: NodeIx, msg: Message) {
        let now = self.now();
        let sender = msg.sender;
        match msg.payload {
            Payload::Health(h) => {
                let s = h.sample;
                let mut rec = self.ground_record(g, RecordKind::HealthReceived, Subject::None);
                rec.peer = Some(sender);
                rec.sampled = Some(s.at);
                rec.received = Some(now);
                rec.bytes = s.config_gen as u64;
                self.log(rec);
                let Some(book) = self.book_mut(g) else { return };
                // Only a strictly newer sample replaces the observation: a duplicate of the same
                // sample keeps the time ground first received it.
                let newer = book.sats.get(&h.node).is_none_or(|o| o.sampled < s.at);
                if newer {
                    book.sats.insert(
                        h.node,
                        Observation {
                            source: ObsSource::Health,
                            sampled: s.at,
                            received: now,
                            mode: s.mode,
                            config_gen: s.config_gen,
                            gen_since: Some(s.gen_since),
                            payload: Some(s.payload),
                            worker_ok: Some(s.worker_ok),
                            bus_ok: Some(s.bus_ok),
                        },
                    );
                }
                if let Some(b) = h.incident {
                    let inc = book
                        .incidents
                        .entry_or_insert_with((h.node, b.ordinal), || GroundIncident {
                            node: h.node,
                            ordinal: b.ordinal,
                            phase: b.phase,
                            phase_sampled: s.at,
                            detected: b.detected,
                            first_heard: now,
                            record: None,
                            record_received: None,
                            accounting: Accounting::Open,
                        });
                    if inc.phase_sampled <= s.at {
                        inc.phase = b.phase;
                        inc.phase_sampled = s.at;
                    }
                }
                self.check_accounted(g, h.node);
            }
            Payload::CommandStatus(st) => {
                for e in &st.entries {
                    self.ground_apply_status(g, st.node, e, now);
                }
                self.check_accounted(g, st.node);
            }
            Payload::Incident(r) => {
                let mut rec = self.ground_record(
                    g,
                    RecordKind::IncidentReceived,
                    Subject::Incident {
                        node: r.node,
                        ordinal: r.procedure.ordinal,
                    },
                );
                rec.peer = Some(sender);
                rec.sampled = Some(r.composed);
                rec.received = Some(now);
                rec.outcome = Outcome::Phase(r.procedure.phase);
                self.log(rec);
                for e in &r.commands {
                    self.ground_apply_status(g, r.node, e, now);
                }
                let Some(book) = self.book_mut(g) else { return };
                let p = r.procedure.clone();
                let inc = book
                    .incidents
                    .entry_or_insert_with((r.node, p.ordinal), || GroundIncident {
                        node: r.node,
                        ordinal: p.ordinal,
                        phase: p.phase,
                        phase_sampled: r.composed,
                        detected: p.detected,
                        first_heard: now,
                        record: None,
                        record_received: None,
                        accounting: Accounting::Open,
                    });
                if inc.phase_sampled <= r.composed {
                    inc.phase = p.phase;
                    inc.phase_sampled = r.composed;
                }
                inc.record = Some(p);
                inc.record_received.get_or_insert(now);
                for line in &r.attempts {
                    let a = book
                        .attempts
                        .entry_or_insert_with(line.attempt, || GroundAttempt {
                            attempt: line.attempt,
                            reported: None,
                            result: None,
                            aborted: false,
                            accounting: Accounting::Open,
                        });
                    if a.reported.is_none_or(|(_, t)| t <= r.composed) {
                        a.reported = Some((line.stage, r.composed));
                    }
                    a.aborted |= line.aborted;
                }
                book.reviews.insert(r.node, r.reviews.clone());
                self.check_accounted(g, r.node);
            }
            _ => {}
        }
    }

    /// Folds one reported command state into ground's record: the furthest state stands.
    fn ground_apply_status(&mut self, g: NodeIx, node: AssetId, e: &StatusEntry, now: Time) {
        let mut rec = self.ground_record(
            g,
            RecordKind::CommandStatusReceived,
            Subject::Command { id: e.id },
        );
        rec.peer = Some(node);
        rec.sampled = Some(e.at);
        rec.received = Some(now);
        rec.outcome = Outcome::Command(e.state);
        self.log(rec);
        let Some(book) = self.book_mut(g) else { return };
        let Some(c) = book.commands.get_mut(&e.id) else {
            return;
        };
        if c.target != node {
            return;
        }
        c.status_received = Some(now);
        c.duplicates_reported = c.duplicates_reported.max(e.duplicates);
        if e.state.rank() >= c.state.rank() && !c.state.is_terminal() {
            c.state = e.state;
            c.state_at = e.at;
        }
    }

    /// A result reached ground station `g`.
    pub(crate) fn operator_on_result(&mut self, g: NodeIx, attempt: AttemptId, outcome: Outcome) {
        let now = self.now();
        let Some(book) = self.book_mut(g) else { return };
        let a = book
            .attempts
            .entry_or_insert_with(attempt, || GroundAttempt {
                attempt,
                reported: None,
                result: None,
                aborted: false,
                accounting: Accounting::Open,
            });
        a.result.get_or_insert((outcome, now));
        self.check_accounted(g, attempt.issuer);
    }

    /// The link between ground station `g` and `other` came up or went down.
    pub(crate) fn operator_on_link(&mut self, g: NodeIx, other: NodeIx, up: bool) {
        if self.kind(other) == NodeKind::Ground {
            return;
        }
        let node = self.asset(other);
        let now = self.now();
        if up {
            let Some(book) = self.book_mut(g) else { return };
            book.contacts.push(Contact {
                node,
                opened: now,
                closed: None,
                accounted_at: None,
                unresolved: 0,
            });
            self.check_accounted(g, node);
        } else if self
            .book_mut(g)
            .is_some_and(|b| b.open_contact(node).is_some())
        {
            // Same-instant deliveries settle first: reconciliation runs in the Timeout phase.
            self.set_timer(g, now, TimerKind::Ops(OpsTimer::Reconcile { node }));
        }
    }

    /// Closes the contact with `node` and accounts for every known item.
    pub(crate) fn ground_reconcile(&mut self, g: NodeIx, node: AssetId) {
        let now = self.now();
        let unresolved = self.reconcile_items(g, node, true);
        let Some(book) = self.book_mut(g) else { return };
        if let Some(c) = book.open_contact(node) {
            c.closed = Some(now);
            c.unresolved = unresolved;
        }
    }

    /// Accounts for every item about `node` on the evidence held now: terminal items are
    /// `Resolved`, the rest `Unresolved` (a command's state becomes `Unresolved`). At the end of
    /// a contact (`every`) each item is logged; afterwards only items whose account changes
    /// are, and the last contact with `node` takes the new unresolved count and, once nothing
    /// is unresolved, its accounting time. Returns the number of unresolved items.
    fn reconcile_items(&mut self, g: NodeIx, node: AssetId, every: bool) -> u32 {
        let now = self.now();
        let Some(book) = self.w.nodes[g].ops.book.as_ref() else {
            return 0;
        };
        let account = |done: bool| {
            if done {
                Accounting::Resolved
            } else {
                Accounting::Unresolved
            }
        };
        let commands: Vec<(CommandId, Accounting, Accounting)> = book
            .commands
            .iter()
            .filter(|(_, c)| c.target == node)
            .map(|(id, c)| (*id, c.accounting, account(c.state.is_terminal())))
            .collect();
        let attempts: Vec<(AttemptId, Accounting, Accounting)> = book
            .attempts
            .iter()
            .filter(|(a, _)| a.issuer == node)
            .map(|(a, x)| (*a, x.accounting, account(x.is_terminal())))
            .collect();
        let incidents: Vec<(u32, Accounting, Accounting)> = book
            .incidents
            .values()
            .filter(|i| i.node == node)
            .map(|i| {
                (
                    i.ordinal,
                    i.accounting,
                    account(i.record_received.is_some()),
                )
            })
            .collect();
        let mut unresolved = 0u32;
        let mut note = |k: &mut Kernel, subject: Subject, was: Accounting, now: Accounting| {
            if now == Accounting::Unresolved {
                unresolved += 1;
            }
            if !every && was == now {
                return;
            }
            let mut rec = k.ground_record(g, RecordKind::Reconciled, subject);
            rec.peer = Some(node);
            rec.outcome = if now == Accounting::Resolved {
                Outcome::Resolved
            } else {
                Outcome::Unresolved
            };
            k.log(rec);
        };
        for (id, was, to) in &commands {
            note(self, Subject::Command { id: *id }, *was, *to);
        }
        for (a, was, to) in &attempts {
            note(self, Subject::Attempt(*a), *was, *to);
        }
        for (ordinal, was, to) in &incidents {
            note(
                self,
                Subject::Incident {
                    node,
                    ordinal: *ordinal,
                },
                *was,
                *to,
            );
        }
        let Some(book) = self.book_mut(g) else {
            return unresolved;
        };
        for (id, _, to) in commands {
            if let Some(c) = book.commands.get_mut(&id) {
                c.accounting = to;
                if to == Accounting::Unresolved && c.state != CmdState::Unresolved {
                    c.state = CmdState::Unresolved;
                    c.state_at = now;
                }
            }
        }
        for (a, _, to) in attempts {
            if let Some(x) = book.attempts.get_mut(&a) {
                x.accounting = to;
            }
        }
        for (ordinal, _, to) in incidents {
            if let Some(i) = book.incidents.get_mut(&(node, ordinal)) {
                i.accounting = to;
            }
        }
        if !every {
            if let Some(c) = book.contacts.iter_mut().rev().find(|c| c.node == node) {
                c.unresolved = unresolved;
                if unresolved == 0 {
                    c.accounted_at.get_or_insert(now);
                }
            }
        }
        unresolved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> OperatorSpec {
        OperatorSpec {
            stale_after: Dur::secs(600),
            last_reports: vec![ProvisionedReport {
                node: AssetId(42),
                station: AssetId(7),
                sampled: Time::secs(-300),
                config_gen: 17,
                mode: Mode::Nominal,
            }],
        }
    }

    #[test]
    fn provisioned_health_goes_unknown_when_stale() {
        let book = OperatorBook::provision(AssetId(7), &spec());
        match book.health(AssetId(42), Time::secs(200)) {
            HealthView::Known { obs, age } => {
                assert_eq!(obs.config_gen, 17);
                assert_eq!(age, Dur::secs(500));
            }
            v => panic!("expected known health, got {v:?}"),
        }
        match book.health(AssetId(42), Time::secs(400)) {
            HealthView::Unknown { last, age } => {
                assert_eq!(last.map(|o| o.sampled), Some(Time::secs(-300)));
                assert_eq!(age, Some(Dur::secs(700)));
            }
            v => panic!("expected unknown health, got {v:?}"),
        }
        assert_eq!(
            book.health(AssetId(43), Time::ZERO),
            HealthView::Unknown {
                last: None,
                age: None
            }
        );
        // Another station holds nothing.
        assert!(OperatorBook::provision(AssetId(8), &spec()).sats.is_empty());
    }

    #[test]
    fn attempt_terminality_needs_evidence() {
        let mut a = GroundAttempt {
            attempt: AttemptId::default(),
            reported: Some((Stage::Unknown, Time::ZERO)),
            result: None,
            aborted: false,
            accounting: Accounting::Open,
        };
        assert!(!a.is_terminal());
        a.reported = Some((Stage::Denied, Time::ZERO));
        assert!(a.is_terminal());
        a.reported = Some((Stage::Confirmed, Time::ZERO));
        assert!(!a.is_terminal());
        a.result = Some((Outcome::Duplicate, Time::ZERO));
        assert!(a.is_terminal());
    }
}
