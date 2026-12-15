//! The resolved, in-memory scenario the engine runs.
//!
//! A manifest loader (`oal-scenario`) or a test builds this structure; the engine never reads
//! files. Everything under [`Private`] is hidden cause: it shapes the world but never reaches a
//! record. Contact windows come through a [`ContactSource`]; [`ScriptedContacts`] serves fixed
//! schedules, and a geometric source can be passed to [`crate::Engine::with_contacts`].

use crate::ids::JobId;
use crate::message::{Class, CustodyKind, MsgKind};
use oal_contract::{AssetId, Dur, Fallback, Mode, Time};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// What a node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// A satellite with payload workers.
    Compute,
    /// A satellite or service that carries bytes and has no payload worker.
    Relay,
    /// A ground station or gateway. Receives, validates and credits results.
    Ground,
}

/// Permanent hardware, resolved from the parent fleet by asset ID. Integer units.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hardware {
    pub altitude_m: u32,
    /// Radio line rate, bits per second.
    pub link_bps: u64,
    pub solar_mw: u64,
    pub battery_uj: u64,
    pub cooling_mw: u64,
    pub bus_mw: u32,
    /// Payload draw of one busy worker.
    pub payload_mw: u32,
    /// Draw of one active radio transfer.
    pub radio_mw: u32,
    pub reserve_ppm: u32,
    pub hot_limit_mk: i32,
}

/// Service speed of one worker: `num / den` microseconds per micro-unit of reference work.
/// With one reference job equal to 10^6 units, `num / den` is also seconds per reference job,
/// so 95 s/job is `95 / 1` exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceRate {
    pub num: u64,
    pub den: u64,
}

impl ServiceRate {
    /// `s` seconds per reference job.
    pub fn secs_per_job(s: u64) -> ServiceRate {
        ServiceRate { num: s, den: 1 }
    }
}

/// One node of the scenario.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeSpec {
    pub asset: AssetId,
    /// Role label in this scenario, for example `E`. Never part of a record.
    pub role: String,
    pub kind: NodeKind,
    pub hardware: Hardware,
    pub workers: u8,
    pub service: ServiceRate,
    /// Inputs a node can hold waiting for a worker.
    pub buffer_slots: u8,
    pub storage_bytes: u64,
    pub terminals: u8,
    pub mode: Mode,
    pub config_gen: u32,
}

/// One direction of a link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirSpec {
    /// Usable rate after overhead, bytes per second.
    pub rate: u64,
    /// One-way propagation delay.
    pub delay: Dur,
    /// Airtime of one control message. `None` derives it from the message size and rate.
    /// A fixture that folds control traffic into its transfer budget declares zero.
    pub control_airtime: Option<Dur>,
}

/// A potential link between two nodes. Windows come from the contact source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkSpec {
    pub a: AssetId,
    pub b: AssetId,
    pub ab: DirSpec,
    pub ba: DirSpec,
    /// Time from window open (with terminals allocated) until bytes can flow.
    pub acquisition: Dur,
}

/// Which directions a half-duplex slot permits, relative to the pair order of the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotDir {
    /// From the first node of the pair to the second.
    Forward,
    /// From the second node to the first.
    Reverse,
    Both,
}

/// A scripted slot inside a contact window, offsets from the window start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    pub from: Dur,
    pub to: Dur,
    pub dir: SlotDir,
    /// Restricts the slot to one traffic class.
    pub class: Option<Class>,
}

/// A scheduled contact. With no slots both directions run for the whole window.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactWindow {
    pub start: Time,
    pub end: Time,
    pub slots: Vec<Slot>,
}

impl ContactWindow {
    pub fn new(start: Time, end: Time) -> ContactWindow {
        ContactWindow {
            start,
            end,
            slots: Vec::new(),
        }
    }
}

/// Supplies contact windows for an ordered pair of assets. Implementations must be pure
/// functions of their inputs. Slot directions are relative to `(from, to)`.
pub trait ContactSource {
    fn windows(&self, from: AssetId, to: AssetId) -> Vec<ContactWindow>;
}

/// Scripted windows for listed pairs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptedContacts {
    pub pairs: Vec<ScriptedPair>,
}

/// Windows for one pair, with slot directions relative to `(a, b)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptedPair {
    pub a: AssetId,
    pub b: AssetId,
    pub windows: Vec<ContactWindow>,
}

impl ScriptedContacts {
    pub fn add(&mut self, a: AssetId, b: AssetId, windows: Vec<ContactWindow>) {
        self.pairs.push(ScriptedPair { a, b, windows });
    }
}

impl ContactSource for ScriptedContacts {
    fn windows(&self, from: AssetId, to: AssetId) -> Vec<ContactWindow> {
        let mut out = Vec::new();
        for p in &self.pairs {
            if p.a == from && p.b == to {
                out.extend(p.windows.iter().cloned());
            } else if p.a == to && p.b == from {
                out.extend(p.windows.iter().map(|w| {
                    let mut w = w.clone();
                    for s in &mut w.slots {
                        s.dir = match s.dir {
                            SlotDir::Forward => SlotDir::Reverse,
                            SlotDir::Reverse => SlotDir::Forward,
                            SlotDir::Both => SlotDir::Both,
                        };
                    }
                    w
                }));
            }
        }
        out.sort_by_key(|w| (w.start, w.end));
        out
    }
}

/// One job. Its input starts at `holder`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobSpec {
    pub id: JobId,
    pub input_bytes: u64,
    pub result_bytes: u64,
    /// Micro-units of reference service.
    pub work: u64,
    pub release: Time,
    /// Ground receipt deadline, inclusive.
    pub deadline: Time,
    pub value: u32,
    pub holder: AssetId,
    pub model_version: u32,
}

/// A ground contact forecast provisioned to a node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecastSpec {
    pub node: AssetId,
    /// The ground station the contact is with.
    pub station: AssetId,
    pub issued: Time,
    pub opens: Time,
    pub closes: Time,
    /// Expected usable rate, bytes per second.
    pub rate: u64,
}

/// An advertisement a node already holds at the epoch: the sender's own state sampled at
/// `sampled` (at or before the epoch) and received at the epoch. Before the epoch the world is
/// its provisioned initial state, so the sample is the sender's genuine advert at that instant,
/// never an invented payload. The kernel delivers them before the first event (`epoch_advert.rs`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochAdvert {
    pub sender: AssetId,
    pub to: AssetId,
    pub sampled: Time,
}

/// Decision delay and cost assigned by the engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionProfile {
    /// Simulated time from exposure to application.
    pub delay: Dur,
    /// A response later than this is replaced by the fallback.
    pub timeout: Option<Dur>,
    /// Inference draw while a decision is outstanding.
    pub cost_mw: u32,
    pub fallback: Fallback,
}

impl Default for DecisionProfile {
    fn default() -> Self {
        DecisionProfile {
            delay: Dur::ZERO,
            timeout: None,
            cost_mw: 0,
            fallback: Fallback::Defer,
        }
    }
}

/// Fixed peer protocol parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolParams {
    /// Wire size of one control message, counted as control bytes.
    pub control_bytes: u64,
    /// How long an advertisement stays valid after sampling.
    pub advert_ttl: Dur,
    /// Interval at which an unchanged advertisement is repeated.
    pub advert_refresh: Dur,
    /// How long a sender waits for an application receipt after its last input byte.
    pub receipt_timeout: Dur,
    pub query_timeout: Dur,
    /// Most outstanding copies of one job per holder.
    pub lease: u8,
    /// Bulk transfers interrupted by a window close resume from the last byte instead of
    /// restarting.
    pub resume: bool,
    /// The retry-deadline timer fires this long before the last feasible start.
    pub retry_margin: Dur,
    /// Local events a node remembers.
    pub history: usize,
}

impl Default for ProtocolParams {
    fn default() -> Self {
        ProtocolParams {
            control_bytes: 64,
            advert_ttl: Dur::secs(600),
            advert_refresh: Dur::secs(300),
            receipt_timeout: Dur::secs(60),
            query_timeout: Dur::secs(60),
            lease: 2,
            resume: true,
            retry_margin: Dur::secs(60),
            history: 32,
        }
    }
}

/// Whether a constraint is part of the scenario. Removing one is a treatment, never fidelity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Constraint {
    #[default]
    Unconstrained,
    Modelled,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Treatments {
    pub power: Constraint,
    pub thermal: Constraint,
}

/// A hidden change to the world at a fixed time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultSpec {
    pub at: Time,
    pub node: AssetId,
    pub effect: FaultEffect,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultEffect {
    /// Sets the node's compute scale cell, in parts per million of nominal speed.
    Throttle { ppm: u32 },
    /// Sets the node's link-enable cell toward one neighbour.
    LinkEnable { peer: AssetId, enabled: bool },
    /// A protective controller changes mode and configuration generation.
    Mode { mode: Mode, config_gen: u32 },
    /// The payload worker stops making progress. A transient stall is cleared by the protective
    /// controller's reset; a persistent one survives it. See [`crate::protect`].
    Stall { persistent: bool },
    /// The node's payload computer reboots: running work loses its progress, durably committed
    /// work survives, and the worker is unavailable for `down`.
    Reboot { down: Dur },
}

/// The semantic identity of a message, independent of transport numbering.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MsgIdent {
    pub kind: MsgKind,
    pub to: AssetId,
    pub job: Option<JobId>,
    /// Issuer and ordinal of the attempt the message concerns.
    pub attempt: Option<(AssetId, u16)>,
    /// Occurrence of this identity from this sender, counted from 0.
    pub nth: u32,
    /// For a receipt, the custody it acknowledges. An injection that leaves it out matches
    /// receipts of either kind by attempt and occurrence, as before. An injection that names it
    /// names no attempt, and matches every receipt of that kind for the job from its sender to
    /// its recipient, whatever the attempt, drawing one coin per occurrence among those
    /// receipts: no attempt ordinal, which the policy chooses, escapes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custody: Option<CustodyKind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InjectionEffect {
    /// The message is transmitted and never arrives.
    Drop,
    /// The message arrives this much later than propagation alone.
    Delay(Dur),
    /// The message arrives, and a copy under a fresh transport sequence arrives this much
    /// later than the original.
    Duplicate(Dur),
}

/// A message loss or delay keyed by sender and semantic identity. Invisible to the sender.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Injection {
    pub sender: AssetId,
    pub ident: MsgIdent,
    pub effect: InjectionEffect,
    /// Probability in parts per million, drawn from a stateless keyed stream. 10^6 always applies.
    pub probability_ppm: u32,
}

/// Hidden causes. Never reaches a record.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Private {
    pub faults: Vec<FaultSpec>,
    pub injections: Vec<Injection>,
}

/// What the scorer needs to know about the designed cut. Not visible to any node.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scoring {
    pub cut_start: Time,
    pub cut_end: Time,
    pub island: Vec<AssetId>,
}

/// Loop limits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Rounds at one instant before the run fails as a zero-time cycle.
    pub round_ceiling: u32,
    /// From this round on, a repeated instantaneous state also fails the run.
    pub cycle_check_after: u32,
    /// Passes of the stable-state iteration in one Change phase.
    pub stabilize_passes: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            round_ceiling: 4096,
            cycle_check_after: 64,
            stabilize_passes: 64,
        }
    }
}

/// A fully resolved scenario.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scenario {
    pub name: String,
    /// No event after this instant is processed.
    pub horizon: Time,
    pub nodes: Vec<NodeSpec>,
    pub links: Vec<LinkSpec>,
    pub contacts: ScriptedContacts,
    pub jobs: Vec<JobSpec>,
    pub forecasts: Vec<ForecastSpec>,
    pub decision: DecisionProfile,
    pub protocol: ProtocolParams,
    pub treatments: Treatments,
    pub private: Private,
    pub scoring: Scoring,
    pub limits: Limits,
    /// Operations: protective controller, recovery procedure, ground orders, the operator's
    /// provisioned records and return-window plans.
    #[serde(default)]
    pub ops: crate::ops::OpsSpec,
    /// Illumination and per-node power and thermal parameters, read only under modelled
    /// treatments.
    #[serde(default)]
    pub energy: crate::energy::EnergySpec,
    /// Adverts held at the epoch, sampled before it. Omitted from the serialized scenario when
    /// empty, so a scenario without them serializes as before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub epoch_adverts: Vec<EpochAdvert>,
}

impl Scenario {
    /// An empty scenario to build on.
    pub fn new(name: &str, horizon: Time) -> Scenario {
        Scenario {
            name: name.into(),
            horizon,
            nodes: Vec::new(),
            links: Vec::new(),
            contacts: ScriptedContacts::default(),
            jobs: Vec::new(),
            forecasts: Vec::new(),
            decision: DecisionProfile::default(),
            protocol: ProtocolParams::default(),
            treatments: Treatments::default(),
            private: Private::default(),
            scoring: Scoring::default(),
            limits: Limits::default(),
            ops: crate::ops::OpsSpec::default(),
            energy: crate::energy::EnergySpec::default(),
            epoch_adverts: Vec::new(),
        }
    }

    pub fn node(&self, asset: AssetId) -> Option<&NodeSpec> {
        self.nodes.iter().find(|n| n.asset == asset)
    }

    pub fn job(&self, id: JobId) -> Option<&JobSpec> {
        self.jobs.iter().find(|j| j.id == id)
    }

    /// Checks references and ranges. The engine refuses an invalid scenario.
    ///
    /// Every duration must be zero or positive. A negative one is refused here, by name, so a
    /// scenario never reaches the event loop with an event due in the past, and debug and
    /// release builds treat it alike.
    pub fn validate(&self) -> Result<(), String> {
        self.check_durations()?;
        let mut assets = BTreeSet::new();
        for n in &self.nodes {
            if !assets.insert(n.asset) {
                return Err(format!("duplicate asset {}", n.asset));
            }
            if n.kind == NodeKind::Compute
                && (n.workers == 0 || n.service.num == 0 || n.service.den == 0)
            {
                return Err(format!(
                    "compute node {} needs workers and a nonzero service rate",
                    n.role
                ));
            }
            if n.kind != NodeKind::Compute && n.workers != 0 {
                return Err(format!(
                    "node {} has workers but is not a compute node",
                    n.role
                ));
            }
        }
        if self.nodes.len() > u16::MAX as usize {
            return Err("too many nodes".into());
        }
        let mut pairs = BTreeSet::new();
        for l in &self.links {
            if l.a == l.b || !assets.contains(&l.a) || !assets.contains(&l.b) {
                return Err(format!(
                    "link {}-{} names a missing or identical node",
                    l.a, l.b
                ));
            }
            if !pairs.insert((l.a.min(l.b), l.a.max(l.b))) {
                return Err(format!("duplicate link {}-{}", l.a, l.b));
            }
        }
        let mut ids = BTreeSet::new();
        for j in &self.jobs {
            if !ids.insert(j.id) {
                return Err(format!("duplicate {}", j.id));
            }
            match self.node(j.holder) {
                Some(n) if n.kind != NodeKind::Ground => {}
                _ => return Err(format!("{} has no satellite holder", j.id)),
            }
            if j.deadline < j.release {
                return Err(format!("{} is due before release", j.id));
            }
        }
        for f in &self.forecasts {
            if self.node(f.node).is_none()
                || self.node(f.station).map(|n| n.kind) != Some(NodeKind::Ground)
            {
                return Err(format!(
                    "forecast for {} names a missing node or a non-ground station",
                    f.node
                ));
            }
            if f.closes < f.opens {
                return Err("forecast closes before it opens".into());
            }
            if f.issued > f.opens {
                return Err(format!(
                    "forecast for {} of the contact with {} opening at {} is issued after it opens",
                    f.node, f.station, f.opens
                ));
            }
        }
        for f in &self.private.faults {
            if self.node(f.node).is_none() {
                return Err(format!("fault names missing node {}", f.node));
            }
        }
        for i in &self.private.injections {
            let id = &i.ident;
            if id.custody.is_some()
                && (id.kind != MsgKind::Receipt || id.attempt.is_some() || id.nth != 0)
            {
                return Err(format!(
                    "an injection from {} names a custody kind, so it must be a receipt \
                     injection with no attempt and no occurrence: it covers them all",
                    i.sender
                ));
            }
        }
        let mut held = BTreeSet::new();
        for a in &self.epoch_adverts {
            let linked = self
                .links
                .iter()
                .any(|l| (l.a == a.sender && l.b == a.to) || (l.a == a.to && l.b == a.sender));
            let satellite = |x: AssetId| self.node(x).is_some_and(|n| n.kind != NodeKind::Ground);
            if !linked || !satellite(a.sender) || !satellite(a.to) {
                return Err(format!(
                    "epoch advert from {} to {} needs two linked satellites",
                    a.sender, a.to
                ));
            }
            if a.sampled > Time::ZERO {
                return Err(format!(
                    "epoch advert from {} to {} is sampled after the epoch",
                    a.sender, a.to
                ));
            }
            if a.sampled.saturating_add(self.protocol.advert_ttl) < Time::ZERO {
                return Err(format!(
                    "epoch advert from {} to {} has expired by the epoch",
                    a.sender, a.to
                ));
            }
            if !held.insert((a.sender, a.to)) {
                return Err(format!(
                    "duplicate epoch advert from {} to {}",
                    a.sender, a.to
                ));
            }
        }
        self.ops.validate(self)?;
        if self.protocol.lease == 0 {
            return Err("protocol lease must allow at least one copy".into());
        }
        if self.limits.round_ceiling == 0 {
            return Err("round ceiling must be positive".into());
        }
        self.energy.validate(self)?;
        Ok(())
    }
}

/// Refuses a negative duration, naming the field.
fn non_negative(field: &str, at: &dyn std::fmt::Display, d: Dur) -> Result<(), String> {
    if d.0 < 0 {
        return Err(format!("negative duration {field} ({at}): {} us", d.0));
    }
    Ok(())
}

impl Scenario {
    fn check_durations(&self) -> Result<(), String> {
        let d = &self.decision;
        non_negative("decision.delay", &"policy", d.delay)?;
        if let Some(t) = d.timeout {
            non_negative("decision.timeout", &"policy", t)?;
        }
        for l in &self.links {
            let at = format!("link {}-{}", l.a, l.b);
            for dir in [&l.ab, &l.ba] {
                non_negative("link.delay", &at, dir.delay)?;
                if let Some(c) = dir.control_airtime {
                    non_negative("link.control_airtime", &at, c)?;
                }
            }
            non_negative("link.acquisition", &at, l.acquisition)?;
        }
        let p = &self.protocol;
        for (field, v) in [
            ("protocol.advert_ttl", p.advert_ttl),
            ("protocol.advert_refresh", p.advert_refresh),
            ("protocol.receipt_timeout", p.receipt_timeout),
            ("protocol.query_timeout", p.query_timeout),
            ("protocol.retry_margin", p.retry_margin),
        ] {
            non_negative(field, &"protocol", v)?;
        }
        for i in &self.private.injections {
            let at = format!("injection from {}", i.sender);
            match i.effect {
                InjectionEffect::Drop => {}
                InjectionEffect::Delay(x) => non_negative("injection.delay", &at, x)?,
                InjectionEffect::Duplicate(x) => non_negative("injection.duplicate", &at, x)?,
            }
        }
        for f in &self.private.faults {
            if let FaultEffect::Reboot { down } = f.effect {
                non_negative("fault.reboot", &format!("fault on {}", f.node), down)?;
            }
        }
        // The protective controller's timings and the operator's staleness limit: a negative
        // value would be clamped to now by the timer and silently change behaviour.
        let ps = &self.ops.protect;
        for (field, v) in [
            ("ops.protect.detect_after", ps.detect_after),
            ("ops.protect.settle", ps.settle),
            ("ops.protect.interval", ps.interval),
            ("ops.protect.self_test", ps.self_test),
            ("ops.protect.dwell", ps.dwell),
            ("ops.protect.timeout", ps.timeout),
            ("ops.protect.retry_after", ps.retry_after),
            ("ops.protect.monitor", ps.monitor),
        ] {
            non_negative(field, &"operations", v)?;
        }
        non_negative(
            "ops.operator.stale_after",
            &"operations",
            self.ops.operator.stale_after,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_source_mirrors_slot_directions() {
        let mut c = ScriptedContacts::default();
        let mut w = ContactWindow::new(Time::secs(0), Time::secs(30));
        w.slots.push(Slot {
            from: Dur::ZERO,
            to: Dur::secs(2),
            dir: SlotDir::Forward,
            class: None,
        });
        c.add(AssetId(1), AssetId(2), vec![w]);
        assert_eq!(
            c.windows(AssetId(1), AssetId(2))[0].slots[0].dir,
            SlotDir::Forward
        );
        assert_eq!(
            c.windows(AssetId(2), AssetId(1))[0].slots[0].dir,
            SlotDir::Reverse
        );
        assert!(c.windows(AssetId(1), AssetId(3)).is_empty());
    }
}
