//! Reserved-slot plans for return contacts.
//!
//! A plan splits each contact between a satellite and a station into purposes, as offsets from
//! the window start:
//!
//! | purpose    | direction          | class   |
//! |------------|--------------------|---------|
//! | `command`  | station to node    | control |
//! | `health`   | node to station    | control |
//! | `result`   | node to station    | bulk    |
//! | `incident` | node to station    | control |
//!
//! [`ReturnPlan::link_slots`] turns a plan into the half-duplex slots of the link's windows, so
//! the link enforces the plan. The satellite times its own sends from its own current forecasts
//! of the contact: it measures health and sends the health report and its command status when
//! the health slot opens, and sends the incident record when the incident slot opens. The sends
//! are armed from the forecasts provisioned at the epoch and armed again whenever a forecast
//! ground issues later changes them; a send timed from a forecast the node no longer holds is
//! cancelled, and one that fires anyway does nothing.

use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use crate::message::{Class, Payload};
use crate::operator::{AttemptLine, HealthReport, IncidentBrief, IncidentReport};
use crate::ops::OpsTimer;
use crate::scenario::{Slot, SlotDir};
use crate::timers::TimerKind;
use oal_contract::{AssetId, Dur, Time};
use serde::{Deserialize, Serialize};

/// What a reserved slot is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotUse {
    Command,
    Health,
    Result,
    Incident,
}

impl SlotUse {
    /// True when the slot carries traffic from the satellite to the station.
    pub fn downlink(self) -> bool {
        !matches!(self, SlotUse::Command)
    }

    pub fn class(self) -> Class {
        match self {
            SlotUse::Result => Class::Bulk,
            _ => Class::Control,
        }
    }
}

/// One reserved slot, offsets from the window start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSlot {
    #[serde(rename = "use")]
    pub purpose: SlotUse,
    pub from: Dur,
    pub to: Dur,
}

/// The slot plan for every contact between `node` and `station`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReturnPlan {
    pub node: AssetId,
    pub station: AssetId,
    pub slots: Vec<PlanSlot>,
}

impl ReturnPlan {
    /// Slots must be non-empty, sorted and disjoint, and name each purpose at most once.
    pub fn check(&self) -> Result<(), String> {
        let mut last_end = Dur::ZERO;
        for (i, s) in self.slots.iter().enumerate() {
            if s.from.0 < 0 || s.to <= s.from {
                return Err(format!("return plan slot {i} is empty or negative"));
            }
            if s.from < last_end {
                return Err(format!("return plan slots overlap or are unsorted at {i}"));
            }
            last_end = s.to;
            if self.slots[..i].iter().any(|o| o.purpose == s.purpose) {
                return Err(format!("return plan names {:?} twice", s.purpose));
            }
        }
        Ok(())
    }

    /// The slot for `purpose`, if the plan reserves one.
    pub fn slot(&self, purpose: SlotUse) -> Option<&PlanSlot> {
        self.slots.iter().find(|s| s.purpose == purpose)
    }

    /// The plan as link slots, for a link whose first node is `a`.
    pub fn link_slots(&self, a: AssetId) -> Vec<Slot> {
        let node_first = a == self.node;
        self.slots
            .iter()
            .map(|s| {
                let dir = if s.purpose.downlink() == node_first {
                    SlotDir::Forward
                } else {
                    SlotDir::Reverse
                };
                Slot {
                    from: s.from,
                    to: s.to,
                    dir,
                    class: Some(s.purpose.class()),
                }
            })
            .collect()
    }
}

impl Kernel {
    fn plan_for(&self, n: NodeIx) -> Option<ReturnPlan> {
        let me = self.asset(n);
        self.sc
            .ops
            .return_plans
            .iter()
            .find(|p| p.node == me)
            .cloned()
    }

    /// Openings of node `n`'s current forecasts of contacts with `station`.
    fn plan_opens(&self, n: NodeIx, station: AssetId) -> Vec<Time> {
        self.w.nodes[n]
            .know
            .forecasts
            .iter()
            .filter(|f| f.station == station)
            .map(|f| f.opens)
            .collect()
    }

    /// Arms node `n`'s sends for every forecast contact with the plan's station that has no
    /// send armed yet. Sends armed for a contact the node no longer forecasts are cancelled.
    pub(crate) fn plan_arm(&mut self, n: NodeIx, plan: &ReturnPlan) {
        let opens = self.plan_opens(n, plan.station);
        let mut armed = Vec::new();
        let mut stale = Vec::new();
        for (id, k) in self.w.nodes[n].timers.live.iter() {
            if let TimerKind::Ops(
                t @ (OpsTimer::PlanHealth { opens: o } | OpsTimer::PlanIncident { opens: o }),
            ) = k
            {
                if opens.contains(o) {
                    armed.push(*t);
                } else {
                    stale.push(*id);
                }
            }
        }
        for id in stale {
            self.cancel_timer(n, id);
        }
        let now = self.now();
        for o in opens {
            let sends = [
                (SlotUse::Health, OpsTimer::PlanHealth { opens: o }),
                (SlotUse::Incident, OpsTimer::PlanIncident { opens: o }),
            ];
            for (purpose, timer) in sends {
                let Some(s) = plan.slot(purpose) else {
                    continue;
                };
                let at = o.saturating_add(s.from);
                if at >= now && !armed.contains(&timer) {
                    self.set_timer(n, at, TimerKind::Ops(timer));
                }
            }
        }
    }

    /// Node `n`'s forecasts changed (a forecast ground issued after the epoch arrived): arm its
    /// return-plan sends again from the forecasts it now holds.
    pub(crate) fn plan_rearm(&mut self, n: NodeIx) {
        if let Some(plan) = self.plan_for(n) {
            self.plan_arm(n, &plan);
        }
    }

    /// The node still forecasts a contact with `station` opening at `opens`.
    fn plan_holds(&self, n: NodeIx, station: AssetId, opens: Time) -> bool {
        self.plan_opens(n, station).contains(&opens)
    }

    fn plan_station(&self, plan: &ReturnPlan) -> Option<NodeIx> {
        self.ix_of(plan.station)
    }

    /// The health slot opens: measure, verify completed commands against the measurement and
    /// report health and command status.
    pub(crate) fn plan_health(&mut self, n: NodeIx, opens: Time) {
        let Some(plan) = self.plan_for(n) else { return };
        if !self.plan_holds(n, plan.station, opens) {
            return;
        }
        let Some(g) = self.plan_station(&plan) else {
            return;
        };
        let me = self.asset(n);
        let sample = self.measure_health(n);
        let mut rec = Record::new(RecordKind::HealthReported, Subject::None);
        rec.actor = Some(me);
        rec.peer = Some(plan.station);
        rec.sampled = Some(sample.at);
        rec.bytes = sample.config_gen as u64;
        rec.observers = vec![me];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.verify_commands(n, &sample);
        let ops = &self.w.nodes[n].ops;
        let incident = ops.incidents.last().map(|p| IncidentBrief {
            ordinal: p.ordinal,
            phase: p.phase,
            detected: p.detected,
        });
        let report = HealthReport {
            node: me,
            sample,
            incident,
            reviews_raised: ops.reviews.len() as u32,
        };
        self.send(n, g, Payload::Health(report), 0);
        let entries = self.command_status(n);
        let status = crate::command::StatusMsg {
            node: me,
            composed: self.now(),
            entries,
        };
        self.send(n, g, Payload::CommandStatus(status), 0);
        self.cause = prev;
    }

    /// The incident slot opens: send the record of the current incident, if there is one.
    pub(crate) fn plan_incident(&mut self, n: NodeIx, opens: Time) {
        let Some(plan) = self.plan_for(n) else { return };
        if !self.plan_holds(n, plan.station, opens) {
            return;
        }
        let Some(g) = self.plan_station(&plan) else {
            return;
        };
        let Some(p) = self.w.nodes[n].ops.incidents.last().cloned() else {
            return;
        };
        let me = self.asset(n);
        let jobs: Vec<_> = p.aborted.iter().map(|a| a.job).collect();
        let attempts: Vec<AttemptLine> = self.w.nodes[n]
            .proto
            .out
            .values()
            .filter(|o| jobs.contains(&o.id.job))
            .map(|o| AttemptLine {
                attempt: o.id,
                peer: o.peer.map(|(_, x)| self.asset(x)),
                stage: o.stage,
                aborted: p.aborted.contains(&o.id),
            })
            .collect();
        let report = IncidentReport {
            node: me,
            composed: self.now(),
            procedure: p.clone(),
            reviews: self.w.nodes[n].ops.reviews.clone(),
            attempts,
            commands: self.command_status(n),
        };
        let mut rec = Record::new(
            RecordKind::IncidentReported,
            Subject::Incident {
                node: me,
                ordinal: p.ordinal,
            },
        );
        rec.actor = Some(me);
        rec.peer = Some(plan.station);
        rec.outcome = crate::ledger::Outcome::Phase(p.phase);
        rec.observers = vec![me];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.send(n, g, Payload::Incident(report), 0);
        self.cause = prev;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> ReturnPlan {
        let s = |purpose, from, to| PlanSlot {
            purpose,
            from: Dur::secs(from),
            to: Dur::secs(to),
        };
        ReturnPlan {
            node: AssetId(42),
            station: AssetId(7),
            slots: vec![
                s(SlotUse::Command, 0, 2),
                s(SlotUse::Health, 2, 6),
                s(SlotUse::Result, 6, 26),
                s(SlotUse::Incident, 26, 30),
            ],
        }
    }

    #[test]
    fn slots_follow_the_link_pair_order() {
        let p = plan();
        p.check().unwrap();
        let node_first = p.link_slots(AssetId(42));
        assert_eq!(node_first[0].dir, SlotDir::Reverse);
        assert_eq!(node_first[1].dir, SlotDir::Forward);
        assert_eq!(node_first[2].class, Some(Class::Bulk));
        let station_first = p.link_slots(AssetId(7));
        assert_eq!(station_first[0].dir, SlotDir::Forward);
        assert_eq!(station_first[3].dir, SlotDir::Reverse);
        assert_eq!(station_first[3].class, Some(Class::Control));
    }

    #[test]
    fn overlapping_or_repeated_slots_are_refused() {
        let mut p = plan();
        p.slots[1].from = Dur::secs(1);
        assert!(p.check().is_err());
        let mut p = plan();
        p.slots[3].purpose = SlotUse::Health;
        assert!(p.check().is_err());
    }
}
