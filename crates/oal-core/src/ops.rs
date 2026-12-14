//! Operations: mode, configuration generation, private faults, and the cells other subsystems
//! write.
//!
//! The compute-scale cell is the minimum of what operations (mode, faults, the payload cell the
//! protective controller sets, a stall or a reboot), power and heat allow.
//! [`Kernel::settle_cells`] recomputes it in the stable-state iteration that follows any change.
//!
//! Configuration generation: a latched transition (the protective controller entering limited
//! or safe configuration, or a command that installs a configuration) bumps the generation by
//! one. Automatic throttles (heat, power reserve, a private throttle fault) never do.
//!
//! The operations wave lives in its own modules: [`crate::protect`] (the protective controller
//! and recovery procedure), [`crate::command`] (ground commands), [`crate::operator`] (ground's
//! operator records and reconciliation) and [`crate::return_window`] (reserved-slot plans).
//! This module holds the state they share, their scenario block [`OpsSpec`] and their timers.

use crate::command::{CommandId, CommandSpec, SatCommand};
use crate::compute::Task;
use crate::ids::{NodeIx, SortedMap};
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use crate::operator::{OperatorBook, OperatorSpec};
use crate::protect::{HealthSample, PayloadCell, Procedure, ProtectSpec, Review, StallTruth};
use crate::return_window::ReturnPlan;
use crate::scenario::{FaultEffect, NodeKind, Scenario};
use oal_contract::{AssetId, LocalEventKind, Mode, Time, PPM};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ops {
    pub mode: Mode,
    pub config_gen: u32,
    /// Compute scale imposed by a private fault.
    pub fault_scale_ppm: u32,
    /// When the current configuration generation was installed.
    #[serde(default)]
    pub gen_since: Time,
    /// What the protective controller and commands allow the payload to do.
    #[serde(default)]
    pub payload: PayloadCell,
    /// Hidden truth: the payload worker is stalled. Never read by a record builder.
    #[serde(default)]
    pub stall: Option<StallTruth>,
    /// Work preserved across a reboot in progress. `Some` while the payload computer is down.
    #[serde(default)]
    pub rebooting: Option<Vec<Task>>,
    /// When the reboot in progress ends. A reboot during a reboot moves it to the later end.
    #[serde(default)]
    pub reboot_until: Option<Time>,
    /// Incidents and their recovery procedures, oldest first. The last one is current.
    #[serde(default)]
    pub incidents: Vec<Procedure>,
    /// Review requests raised, in order.
    #[serde(default)]
    pub reviews: Vec<Review>,
    /// Commands received, by command ID.
    #[serde(default)]
    pub commands: SortedMap<CommandId, SatCommand>,
    /// Commands awaiting their Apply-phase recheck, by node-local apply ID.
    #[serde(default)]
    pub applying: SortedMap<u32, CommandId>,
    #[serde(default)]
    pub next_apply: u32,
    /// The latest health measurement.
    #[serde(default)]
    pub last_sample: Option<HealthSample>,
    /// The operator's records, on a ground station.
    #[serde(default)]
    pub book: Option<OperatorBook>,
}

impl Ops {
    pub fn new(mode: Mode, config_gen: u32) -> Ops {
        Ops {
            mode,
            config_gen,
            fault_scale_ppm: PPM,
            gen_since: Time::ZERO,
            payload: PayloadCell::Serving,
            stall: None,
            rebooting: None,
            reboot_until: None,
            incidents: Vec::new(),
            reviews: Vec::new(),
            commands: SortedMap::new(),
            applying: SortedMap::new(),
            next_apply: 0,
            last_sample: None,
            book: None,
        }
    }

    /// The compute scale operations allow.
    pub fn scale_request(&self) -> u32 {
        let base = match self.mode {
            Mode::Safe => 0,
            Mode::Nominal | Mode::Limited => self.fault_scale_ppm,
        };
        if self.stall.is_some() || self.rebooting.is_some() {
            return 0;
        }
        match self.payload {
            PayloadCell::Serving => base,
            PayloadCell::Paused => 0,
            PayloadCell::Limited { ppm } => base.min(ppm),
        }
    }

    /// The current incident, if any.
    pub fn current_incident(&self) -> Option<&Procedure> {
        self.incidents.last()
    }
}

/// The operations block of a scenario.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpsSpec {
    /// The protective controller and recovery procedure, the same on every compute node.
    #[serde(default)]
    pub protect: ProtectSpec,
    /// Ground orders: commands each station queues at a fixed time.
    #[serde(default)]
    pub commands: Vec<CommandSpec>,
    /// The operator's provisioned records.
    #[serde(default)]
    pub operator: OperatorSpec,
    /// Reserved-slot plans for return contacts.
    #[serde(default)]
    pub return_plans: Vec<ReturnPlan>,
}

impl OpsSpec {
    /// True when the scenario declares no commands, operator records or return plans.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
            && self.return_plans.is_empty()
            && self.operator.last_reports.is_empty()
    }

    /// Checks references.
    pub fn validate(&self, sc: &Scenario) -> Result<(), String> {
        let kind = |a: AssetId| sc.node(a).map(|n| n.kind);
        for c in &self.commands {
            if kind(c.station) != Some(NodeKind::Ground) {
                return Err(format!(
                    "command {} is not issued by a ground station",
                    c.id
                ));
            }
            if kind(c.target).is_none_or(|k| k == NodeKind::Ground) {
                return Err(format!("command {} targets no satellite", c.id));
            }
            let same: Vec<_> = self.commands.iter().filter(|o| o.id == c.id).collect();
            if same
                .iter()
                .any(|o| o.target != c.target || o.station != c.station)
            {
                return Err(format!(
                    "command {} is listed with different stations or targets",
                    c.id
                ));
            }
        }
        for p in &self.return_plans {
            if kind(p.station) != Some(NodeKind::Ground)
                || kind(p.node).is_none_or(|k| k == NodeKind::Ground)
            {
                return Err(format!(
                    "return plan {}-{} must name a satellite and a ground station",
                    p.node, p.station
                ));
            }
            p.check()?;
        }
        for r in &self.operator.last_reports {
            if kind(r.station) != Some(NodeKind::Ground) || kind(r.node).is_none() {
                return Err(format!(
                    "operator record for {} names a missing node",
                    r.node
                ));
            }
        }
        self.protect.check()
    }
}

/// Operations timers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpsTimer {
    /// The watchdog's latency after a stall has elapsed.
    Detect,
    /// Containment has settled; verification may begin.
    Settle { incident: u32, cycle: u32 },
    /// One fresh measurement of a verification cycle.
    Measure { incident: u32, cycle: u32, k: u8 },
    /// The self-test of a verification cycle ends.
    SelfTest { incident: u32, cycle: u32 },
    /// One check during the dwell.
    Dwell { incident: u32, cycle: u32, k: u8 },
    /// The procedure's deadline for recovery.
    Timeout { incident: u32 },
    /// Periodic monitoring of a recovered service.
    Monitor { incident: u32 },
    /// The payload computer is back after a reboot.
    RebootDone,
    /// The health slot of a planned return contact opens.
    PlanHealth { opens: Time },
    /// The incident-record slot of a planned return contact opens.
    PlanIncident { opens: Time },
    /// A ground station queues a scheduled command (index into the scenario's commands).
    GroundCommand { index: u32 },
    /// A ground station reconciles its records for a satellite after a contact ends.
    Reconcile { node: AssetId },
}

impl Kernel {
    /// Sets up operations at episode start: the operator's records on each ground station, the
    /// scheduled ground orders, and each satellite's planned return-contact sends. The
    /// protective controller needs no setup: it acts on faults.
    pub(crate) fn ops_start(&mut self) {
        let spec = self.sc.ops.clone();
        // Without ground orders, operator records or return plans the ground segment keeps no
        // operator book, tracks no contacts and reconciles nothing: earlier scenarios' committed
        // histories are unchanged.
        if spec.is_empty() {
            return;
        }
        for n in 0..self.w.nodes.len() {
            if self.kind(n) == NodeKind::Ground {
                let me = self.asset(n);
                self.w.nodes[n].ops.book = Some(OperatorBook::provision(me, &spec.operator));
            }
        }
        for (i, c) in spec.commands.iter().enumerate() {
            if let Some(g) = self.ix_of(c.station) {
                self.set_timer(
                    g,
                    c.queue_at,
                    crate::timers::TimerKind::Ops(OpsTimer::GroundCommand { index: i as u32 }),
                );
            }
        }
        for plan in &spec.return_plans {
            if let Some(n) = self.ix_of(plan.node) {
                self.plan_arm(n, plan);
            }
        }
    }

    /// An operations timer fired.
    pub(crate) fn ops_on_timer(&mut self, n: NodeIx, t: OpsTimer) {
        match t {
            OpsTimer::Detect => self.protect_on_watchdog(n),
            OpsTimer::Settle { incident, cycle } => self.protect_settle(n, incident, cycle),
            OpsTimer::Measure { incident, cycle, k } => self.protect_measure(n, incident, cycle, k),
            OpsTimer::SelfTest { incident, cycle } => self.protect_self_test(n, incident, cycle),
            OpsTimer::Dwell { incident, cycle, k } => self.protect_dwell(n, incident, cycle, k),
            OpsTimer::Timeout { incident } => self.protect_timeout(n, incident),
            OpsTimer::Monitor { incident } => self.protect_monitor(n, incident),
            OpsTimer::RebootDone => self.protect_reboot_done(n),
            OpsTimer::PlanHealth { opens } => self.plan_health(n, opens),
            OpsTimer::PlanIncident { opens } => self.plan_incident(n, opens),
            OpsTimer::GroundCommand { index } => self.ground_queue_command(n, index as usize),
            OpsTimer::Reconcile { node } => self.ground_reconcile(n, node),
        }
    }

    /// A latched configuration transition: sets the mode and bumps the generation.
    pub(crate) fn latch_config(&mut self, n: NodeIx, mode: Mode) {
        let now = self.now();
        let ops = &mut self.w.nodes[n].ops;
        ops.mode = mode;
        ops.config_gen += 1;
        ops.gen_since = now;
        let gen = ops.config_gen;
        let mut rec = Record::new(RecordKind::ModeChanged, Subject::None);
        rec.actor = Some(self.asset(n));
        rec.bytes = gen as u64;
        rec.observers = vec![self.asset(n)];
        self.log(rec);
        self.local_event(n, LocalEventKind::ModeChange, None, None);
        self.advert_dirty.insert(n);
        self.change_dirty = true;
    }
}

impl Kernel {
    /// Recomputes node `n`'s compute-scale cell from every subsystem's request.
    pub(crate) fn settle_cells(&mut self, n: NodeIx) {
        let node = &self.w.nodes[n];
        if node.compute.workers.is_empty() {
            return;
        }
        let mut want = node.ops.scale_request().min(PPM);
        if let Some(p) = node.power.scale_request() {
            want = want.min(p);
        }
        if let Some(t) = node.thermal.scale_request(node.hardware.hot_limit_mk) {
            want = want.min(t);
        }
        if want != node.compute.scale_ppm {
            self.set_compute_scale(n, want);
        }
    }

    /// Applies a private fault.
    pub(crate) fn on_fault(&mut self, n: NodeIx, index: u32) {
        let Some(f) = self.sc.private.faults.get(index as usize).cloned() else {
            return;
        };
        let mut rec = Record::new(RecordKind::FaultApplied, Subject::Fault { index });
        rec.actor = Some(self.asset(n));
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        match f.effect {
            FaultEffect::Throttle { ppm } => {
                self.w.nodes[n].ops.fault_scale_ppm = ppm.min(PPM);
                self.change_dirty = true;
            }
            FaultEffect::LinkEnable { peer, enabled } => {
                if let Some(p) = self.ix_of(peer) {
                    self.set_link_enable(n, p, enabled);
                }
            }
            FaultEffect::Mode { mode, config_gen } => {
                let ops = &mut self.w.nodes[n].ops;
                ops.mode = mode;
                ops.config_gen = config_gen;
                let mut rec = Record::new(RecordKind::ModeChanged, Subject::None);
                rec.actor = Some(self.asset(n));
                rec.bytes = config_gen as u64;
                rec.observers = vec![self.asset(n)];
                self.log(rec);
                self.local_event(n, LocalEventKind::ModeChange, None, None);
                self.advert_dirty.insert(n);
                self.change_dirty = true;
            }
            FaultEffect::Stall { persistent } => self.protect_on_stall(n, persistent),
            FaultEffect::Reboot { down } => self.protect_on_reboot(n, down),
        }
        self.cause = prev;
    }
}
