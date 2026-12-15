//! Experiment E driver: warm-up, periodic-state detection, sampling and scoring of one arm.
//!
//! [`run_arm`] drives one engine from time zero through the warm-up and the scored incident in
//! a single run, so every queue, attempt, store, latch, reservation and message is carried
//! forward and nothing is reset before the incident. The world's phase clock (see
//! `oal_scenario::mission_gen`) makes the loop stop at every sampling instant; there the exact
//! state of every store at that instant is read by projecting a copy of the store's current
//! constant segment to the instant (the copy, never the engine, is advanced).
//!
//! The periodic-state criteria of the protocol (section 6) are evaluated by [`assess`] on the
//! states at the cycle boundaries. The primary score is the split delivery share of the frozen
//! cohort ([`frozen_split`]), using the qualification rule of [`crate::summarize`]: an attempt
//! qualifies when it started and finished on one island node inside the cut and its result was
//! credited on time. The split scorer's own output, whose cohort also contains work still
//! pending on the island at the cut start, is reported beside it.
//!
//! Every number this module produces from an engine run is simulated.

use crate::diagnostics::{diagnose, Diagnostics, Observed};
use crate::summarize;
use oal_contract::{AssetId, Dur, Policy, Time, PPM};
use oal_core::{
    AttemptId, Boundary, Capture, Engine, JobId, NodeInfo, NodeKind, RecordKind, Scenario, Subject,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The periodic-state tolerances of section 6.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tolerances {
    pub min_cycles: u32,
    pub max_cycles: u32,
    pub consecutive: u32,
    /// Fraction of installed capacity.
    pub soc_tol: f64,
    pub temp_tol_k: f64,
    /// Fraction of one cycle's offered work.
    pub pending_tol: f64,
    /// Fraction of one cycle's offered jobs; the amended protocol sets 0, so the unresolved
    /// count may not grow at all.
    pub backlog_tol: f64,
}

/// What the driver needs to know about a world: the generator's layout. Built by
/// `oal_scenario::mission_gen`, read here through serde so this crate does not depend on it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub illumination: String,
    pub period: Dur,
    pub warm_cycles: u32,
    pub boundaries: Vec<Time>,
    pub ticks: Vec<Time>,
    pub clock: AssetId,
    pub island: Vec<AssetId>,
    pub island_compute: Vec<AssetId>,
    pub returner: AssetId,
    pub return_station: AssetId,
    pub return_rate: u64,
    pub incident_start: Time,
    pub cut_start: Time,
    pub cut_end: Time,
    pub deadline: Time,
    pub horizon: Time,
    pub cohort: Vec<JobId>,
    pub offered_work_per_cycle: u64,
    pub offered_jobs_per_cycle: u64,
    pub compute: Vec<AssetId>,
    pub relays: Vec<AssetId>,
    pub convergence: Tolerances,
}

impl Plan {
    /// Satellites with stores, compute first then relays, in layout order.
    pub fn satellites(&self) -> Vec<AssetId> {
        self.compute.iter().chain(&self.relays).copied().collect()
    }
}

/// The state of every satellite at one cycle boundary, plus ledger-derived load measures.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundaryInput {
    pub at: Time,
    /// Per satellite in [`Plan::satellites`] order, ppm of installed capacity.
    pub soc_ppm: Vec<u32>,
    pub temp_mk: Vec<i32>,
    /// Released and not yet finished work, micro-units.
    pub pending_work: u64,
    /// Released jobs with no ground credit yet.
    pub unresolved: u64,
    /// Bus-safe entries and empty-store events in the cycle ending here.
    pub bus_violations: u64,
}

/// One cycle's convergence check, against the previous boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CycleCheck {
    pub cycle: u32,
    pub max_soc_change_ppm: u32,
    pub max_temp_change_mk: i32,
    /// Absolute change of pending work, fraction of one cycle's offered work.
    pub pending_change: f64,
    /// Growth of unresolved jobs, fraction of one cycle's offered jobs.
    pub backlog_growth: f64,
    /// Change of the unresolved count, jobs.
    pub unresolved_change: i64,
    pub bus_violations: u64,
    pub within: bool,
    /// The criteria that failed, by name.
    pub failed: Vec<String>,
}

/// The periodic-state verdict for one arm.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Convergence {
    pub checks: Vec<CycleCheck>,
    /// First boundary at which `consecutive` cycles in a row were within tolerance, at or after
    /// `min_cycles` (first eligibility; recorded, never used to stop the warm-up).
    pub first_converged: Option<u32>,
    /// The cycles the verdict at the incident is judged on: the last `consecutive` ones.
    pub judged_cycles: Vec<u32>,
    /// The last `consecutive` cycles before the incident were within tolerance.
    pub at_incident: bool,
    /// The criteria that failed in any judged cycle, by name, sorted (empty when converged).
    pub failing: Vec<String>,
    /// Why the arm is not periodic at the incident, when it is not.
    pub reason: Option<String>,
}

/// Evaluates the periodic-state criteria on boundary states `b[0..=K]`.
pub fn assess(
    b: &[BoundaryInput],
    tol: &Tolerances,
    work_per_cycle: u64,
    jobs_per_cycle: u64,
) -> Convergence {
    let mut checks = Vec::new();
    for k in 1..b.len() {
        let (p, c) = (&b[k - 1], &b[k]);
        let soc = p
            .soc_ppm
            .iter()
            .zip(&c.soc_ppm)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        let temp = p
            .temp_mk
            .iter()
            .zip(&c.temp_mk)
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap_or(0);
        let pending =
            c.pending_work.abs_diff(p.pending_work) as f64 / (work_per_cycle.max(1) as f64);
        let grew = c.unresolved as i64 - p.unresolved as i64;
        let backlog = grew as f64 / (jobs_per_cycle.max(1) as f64);
        let mut failed = Vec::new();
        if (soc as f64) >= tol.soc_tol * PPM as f64 {
            failed.push("charge".to_string());
        }
        if (temp as f64) >= tol.temp_tol_k * 1000.0 {
            failed.push("temperature".to_string());
        }
        if pending >= tol.pending_tol {
            failed.push("pending_work".to_string());
        }
        if backlog > tol.backlog_tol {
            failed.push("backlog_growth".to_string());
        }
        if c.bus_violations > 0 {
            failed.push("bus_violation".to_string());
        }
        checks.push(CycleCheck {
            cycle: k as u32,
            max_soc_change_ppm: soc,
            max_temp_change_mk: temp,
            pending_change: pending,
            backlog_growth: backlog,
            unresolved_change: grew,
            bus_violations: c.bus_violations,
            within: failed.is_empty(),
            failed,
        });
    }
    let n = tol.consecutive.max(1) as usize;
    let converged_at = |k: usize| -> bool {
        k >= tol.min_cycles as usize
            && k <= tol.max_cycles as usize
            && k >= n
            && checks[k - n..k].iter().all(|c| c.within)
    };
    let last = checks.len();
    let first_converged = (1..=last).find(|k| converged_at(*k)).map(|k| k as u32);
    let at_incident = last > 0 && converged_at(last);
    let judged = &checks[last.saturating_sub(n)..];
    let failing: Vec<String> = judged
        .iter()
        .flat_map(|c| c.failed.iter().cloned())
        .collect::<BTreeSet<String>>()
        .into_iter()
        .collect();
    let reason = if at_incident {
        None
    } else if last < tol.min_cycles as usize || last < n {
        Some(format!(
            "warm-up of {last} cycles is shorter than the minimum of {}",
            tol.min_cycles.max(n as u32)
        ))
    } else if last > tol.max_cycles as usize {
        Some(format!(
            "warm-up of {last} cycles is longer than the cap of {}",
            tol.max_cycles
        ))
    } else {
        Some(format!(
            "outside tolerance in the last {n} cycles: {}",
            failing.join(", ")
        ))
    };
    Convergence {
        judged_cycles: judged.iter().map(|c| c.cycle).collect(),
        checks,
        first_converged,
        at_incident,
        failing,
        reason,
    }
}

/// The exact state of one satellite at an instant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeAt {
    pub soc_ppm: u32,
    pub temp_mk: i32,
    pub stored_uj: u64,
    pub generated_uj: i64,
    pub spilled_uj: i64,
    pub unserved_uj: i64,
    pub demanded_uj: i64,
}

fn node_at(e: &Engine, a: AssetId, t: Time) -> NodeAt {
    let mut out = NodeAt::default();
    if let Some(p) = e.power(a).filter(|p| p.active) {
        let mut p = p.clone();
        p.advance_to(t);
        out.soc_ppm = p.soc_ppm().unwrap_or(0);
        out.stored_uj = p.stored_uj();
        out.generated_uj = p.to_uj(p.acc.generated) as i64;
        out.spilled_uj = p.to_uj(p.acc.spilled) as i64;
        out.unserved_uj = p.to_uj(p.acc.unserved) as i64;
        out.demanded_uj = p.to_uj(p.acc.demanded) as i64;
    }
    if let Some(th) = e.thermal(a).filter(|t| t.active) {
        let mut th = th.clone();
        th.advance_to(t);
        out.temp_mk = th.temp_mk().unwrap_or(0);
    }
    out
}

/// One trajectory tick: the island's nodes and fleet aggregates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tick {
    pub t_s: f64,
    /// Island nodes in plan order: `(soc ppm, temperature mK)`.
    pub island: Vec<(u32, i32)>,
    pub fleet_soc_min_ppm: u32,
    pub fleet_soc_mean_ppm: u32,
    pub fleet_temp_max_mk: i32,
}

/// Seconds a latch was engaged inside a window, summed over the nodes of a scope.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LatchTime {
    pub island_cut_s: f64,
    pub island_incident_s: f64,
    pub fleet_incident_s: f64,
    pub fleet_run_s: f64,
}

/// Energy over a window, joules, for a scope.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyWindow {
    pub harvested_j: f64,
    pub curtailed_j: f64,
    pub deficit_j: f64,
    pub demanded_j: f64,
}

/// The frozen-cohort split score.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrozenSplit {
    pub cohort_jobs: usize,
    pub cohort_value: u64,
    pub split_delivered: usize,
    pub split_value: u64,
    pub split_share: f64,
    /// Cohort value finished on the island inside the cut.
    pub value_finished: u64,
    /// Cohort value staged for return by the cut end.
    pub value_staged: u64,
    /// Cohort value credited on time, wherever computed.
    pub value_on_time: u64,
    /// Cohort value finished but with no credit at the horizon.
    pub outstanding_value: u64,
}

/// Scores the frozen cohort with the split qualification rule of [`crate::summarize`]. One pass
/// over the ledger by reference; only the cohort's own attempts are kept.
pub fn frozen_split(e: &Engine, cohort: &[JobId]) -> FrozenSplit {
    let s = &e.scenario().scoring;
    let island: BTreeSet<AssetId> = s.island.iter().copied().collect();
    let cohort: BTreeSet<JobId> = cohort.iter().copied().collect();
    let value: BTreeMap<JobId, u64> = e
        .scenario()
        .jobs
        .iter()
        .filter(|j| cohort.contains(&j.id))
        .map(|j| (j.id, j.value as u64))
        .collect();
    let mut started: BTreeMap<AttemptId, (Time, AssetId)> = BTreeMap::new();
    let mut finished: Vec<(AttemptId, Time, AssetId)> = Vec::new();
    let mut staged: BTreeMap<JobId, Time> = BTreeMap::new();
    for r in e.ledger().records() {
        let Subject::Attempt(a) = r.subject else {
            continue;
        };
        if !value.contains_key(&a.job) {
            continue;
        }
        match r.kind {
            RecordKind::WorkStarted => {
                if let Some(actor) = r.actor {
                    started.insert(a, (r.time, actor));
                }
            }
            RecordKind::WorkFinished => {
                if let Some(actor) = r.actor {
                    finished.push((a, r.time, actor));
                }
            }
            RecordKind::ResultStaged => {
                staged.entry(a.job).or_insert(r.time);
            }
            _ => {}
        }
    }
    let in_cut = |a: &AttemptId, done: Time, actor: AssetId| {
        island.contains(&actor)
            && done <= s.cut_end
            && started
                .get(a)
                .is_some_and(|(t, who)| *t >= s.cut_start && *who == actor)
    };
    let credits: BTreeMap<JobId, &oal_core::Credit> = e.credits().map(|c| (c.job, c)).collect();
    let mut out = FrozenSplit {
        cohort_jobs: value.len(),
        cohort_value: value.values().sum(),
        ..FrozenSplit::default()
    };
    let mut done_jobs = BTreeSet::new();
    let mut finished_in_cut = BTreeSet::new();
    for (a, t, actor) in &finished {
        done_jobs.insert(a.job);
        if in_cut(a, *t, *actor) {
            finished_in_cut.insert(a.job);
        }
    }
    for (job, v) in &value {
        if finished_in_cut.contains(job) {
            out.value_finished += v;
        }
        if staged.get(job).is_some_and(|t| *t <= s.cut_end) {
            out.value_staged += v;
        }
        match credits.get(job) {
            Some(c) if c.on_time => {
                out.value_on_time += v;
                let q = finished
                    .iter()
                    .any(|(a, t, actor)| *a == c.attempt && in_cut(a, *t, *actor));
                if q {
                    out.split_delivered += 1;
                    out.split_value += v;
                }
            }
            Some(_) => {}
            None => {
                if done_jobs.contains(job) {
                    out.outstanding_value += v;
                }
            }
        }
    }
    out.split_share = if out.cohort_value == 0 {
        0.0
    } else {
        out.split_value as f64 / out.cohort_value as f64
    };
    out
}

/// Every diagnostic of one arm beyond the score.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MissionDiagnostics {
    /// Jobs due by the horizon, all nodes, and the share credited on time.
    pub due_jobs: u64,
    pub on_time_share_all: f64,
    /// Jobs held outside the arc, released in the incident cycle before the cut end.
    pub outside_jobs: u64,
    /// Of those, finished first on a node other than their holder.
    pub outside_moved: u64,
    /// Of those, not finished by the horizon.
    pub outside_unfinished: u64,
    /// Island jobs released before the cut and finished outside the arc.
    pub island_exported: u64,
    /// Time at an energy reserve: any power latch (payload shed, bus safe, discharge cap at
    /// level 1 or more) holding the payload off, once per node, as `Diagnostics::reserve_s`.
    pub reserve_time: LatchTime,
    /// Time thermally throttled (`ThermalThrottled` to `ThermalRecovered`), apart from reserve.
    pub throttle_time: LatchTime,
    pub bus_safe_entries: u64,
    pub battery_empty: u64,
    pub thermal_trips: u64,
    pub island_energy_incident: EnergyWindow,
    pub fleet_energy_incident: EnergyWindow,
    pub fleet_energy_run: EnergyWindow,
    /// Largest `|initial + generated - demanded + unserved - losses - spilled - stored|` over
    /// satellites at the end, store units. Zero when the accounts close exactly.
    pub energy_residual_max: u128,
    /// Lowest charge margin above the payload reserve, ppm, from ticks and shed records.
    pub min_reserve_margin_ppm_island: i64,
    pub min_reserve_margin_ppm_fleet: i64,
    /// Highest temperature, mK, from ticks and throttle records.
    pub peak_temp_mk_island: i32,
    pub peak_temp_mk_fleet: i32,
    pub attempts_aborted: u64,
    /// Result bytes taken into custody by relays during the incident cycle.
    pub relay_result_bytes_incident: u64,
    /// Result bytes the returner staged for the return station.
    pub returner_staged_bytes: u64,
    /// Bytes the return window delivered, and their share of its nominal capacity.
    pub return_window_bytes: u64,
    pub return_window_utilisation: f64,
}

/// The complete outcome of one arm.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmRun {
    pub digest: String,
    pub events: u64,
    pub records: u64,
    pub decisions: u64,
    pub score: FrozenSplit,
    /// The split scorer's own output for the same cut (its cohort includes pending pre-cut
    /// island work).
    pub split_scorer: crate::Summary,
    pub diagnostics: Diagnostics,
    pub mission: MissionDiagnostics,
    pub boundaries: Vec<BoundaryInput>,
    pub convergence: Convergence,
    pub trajectory: Vec<Tick>,
    /// Island nodes' state at the cut start, cut end and deadline.
    pub island_at_cut: Vec<NodeAt>,
    pub island_at_cut_end: Vec<NodeAt>,
}

fn interval_s(on: &[(Time, Option<Time>)], from: Time, to: Time, end: Time) -> f64 {
    on.iter()
        .map(|(a, b)| {
            let b = b.unwrap_or(end);
            let (s, e) = ((*a).max(from), b.min(to));
            if e > s {
                (e.0 - s.0) as f64 / 1e6
            } else {
                0.0
            }
        })
        .sum()
}

/// The power latches that hold a node's payload off: payload shed, bus safe and the discharge
/// cap at level 1 or 2. A node is at its energy reserve while any of them holds, counted once
/// however many hold, exactly as [`Diagnostics::reserve_s`] counts it. Thermal throttling is not
/// a power latch and is timed apart (`throttle_time`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PowerLatches {
    shed: bool,
    bus_safe: bool,
    cap: bool,
}

impl PowerLatches {
    fn holding(&self) -> bool {
        self.shed || self.bus_safe || self.cap
    }
}

/// Feeds one record to the per-node reserve spans; returns false for a record that is not a
/// power-latch record.
fn reserve_span_step(
    latches: &mut BTreeMap<AssetId, PowerLatches>,
    spans: &mut BTreeMap<AssetId, Vec<(Time, Option<Time>)>>,
    r: &oal_core::ledger::Record,
) -> bool {
    let Some(a) = r.actor else {
        return false;
    };
    let l = latches.entry(a).or_default();
    let was = l.holding();
    match r.kind {
        RecordKind::PayloadShed => l.shed = true,
        RecordKind::PayloadRestored => l.shed = false,
        RecordKind::BusSafeEntered => l.bus_safe = true,
        RecordKind::BusSafeCleared => l.bus_safe = false,
        RecordKind::DischargeCapped => l.cap = r.bytes >= 1,
        _ => return false,
    }
    match (was, l.holding()) {
        (false, true) => spans.entry(a).or_default().push((r.time, None)),
        (true, false) => {
            if let Some(last) = spans.get_mut(&a).and_then(|v| v.last_mut()) {
                last.1 = Some(r.time);
            }
        }
        _ => {}
    }
    true
}

/// Per node, the spans during which a power latch held the payload off (see
/// [`PowerLatches`]), in ledger order; an open span has no end.
pub fn reserve_spans<'a>(
    records: impl IntoIterator<Item = &'a oal_core::ledger::Record>,
) -> BTreeMap<AssetId, Vec<(Time, Option<Time>)>> {
    let (mut latches, mut spans) = (BTreeMap::new(), BTreeMap::new());
    for r in records {
        reserve_span_step(&mut latches, &mut spans, r);
    }
    spans
}

/// Seconds inside `[from, to)` covered by `spans`, open spans running to `end`.
pub fn span_seconds(spans: &[(Time, Option<Time>)], from: Time, to: Time, end: Time) -> f64 {
    interval_s(spans, from, to, end)
}

/// Which records an arm's engine keeps once they are chained. Neither changes the run, its
/// digest, the record count or any number [`run_arm_with`] returns; only what
/// `Engine::ledger().records()` holds afterwards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArmLedger {
    /// Only [`SCORED_KINDS`] (and the kernel's own kinds); what the arm's scorers take from
    /// any other record is folded as the record goes by. A full arm then holds tens of MiB
    /// of records instead of gigabytes.
    #[default]
    Lean,
    /// Every record, for a caller that reads or exports the whole ledger afterwards.
    Full,
}

/// Every record kind the arm's scorers read back from the ledger after the run:
/// [`run_arm_with`]'s own ledger pass, [`frozen_split`], [`crate::summarize`] (with
/// `frozen_cohort` and its work table) and [`diagnose`] (with its derating split). The
/// returner's `TxFinished` bytes, a third of all records, are folded instead ([`ReturnBytes`]).
/// A kind added to any of those readers must be added here. The unit test
/// `every_kind_a_scorer_names_is_kept_by_the_lean_ledger` refuses a kind named in their source
/// and missing here; the conformance tests `lean_and_full_arms_score_identically` (a whole arm)
/// and `every_scored_kind_is_read_the_same_from_a_lean_ledger` (fixtures that produce every
/// kind listed) compare the two retentions.
pub const SCORED_KINDS: [RecordKind; 27] = [
    RecordKind::JobReleased,
    RecordKind::InputCommitted,
    RecordKind::CustodyReleased,
    RecordKind::WorkStarted,
    RecordKind::WorkFinished,
    RecordKind::ResultStaged,
    RecordKind::ResultForwarded,
    RecordKind::ResultRetransmitted,
    RecordKind::ResultReceived,
    RecordKind::AttemptAborted,
    RecordKind::PayloadShed,
    RecordKind::PayloadRestored,
    RecordKind::BusSafeEntered,
    RecordKind::BusSafeCleared,
    RecordKind::DischargeCapped,
    RecordKind::BatteryEmpty,
    RecordKind::ThermalThrottled,
    RecordKind::ThermalRecovered,
    RecordKind::ThermalTripped,
    RecordKind::ThermalTripCleared,
    RecordKind::ScaleChanged,
    RecordKind::StorageOverflow,
    RecordKind::TxInterrupted,
    RecordKind::MsgWithdrawn,
    RecordKind::MsgLost,
    RecordKind::GroundReceived,
    RecordKind::ResultDiscarded,
];

/// Bytes the returner finished transmitting to the return station, summed as records go by.
#[derive(Clone)]
struct ReturnBytes {
    returner: AssetId,
    station: AssetId,
    bytes: u64,
}

impl oal_core::Fold for ReturnBytes {
    fn record(&mut self, r: &oal_core::Record) {
        if r.kind == RecordKind::TxFinished
            && r.actor == Some(self.returner)
            && r.peer == Some(self.station)
        {
            self.bytes += r.bytes;
        }
    }
    fn clone_box(&self) -> Box<dyn oal_core::Fold> {
        Box::new(self.clone())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Runs one arm from time zero to the horizon with one policy per node made by `factory`,
/// keeping a lean ledger ([`ArmLedger::Lean`]).
pub fn run_arm<F>(sc: &Scenario, plan: &Plan, seed: u64, factory: F) -> Result<ArmRun, String>
where
    F: FnMut(&NodeInfo) -> Box<dyn Policy>,
{
    run_arm_with(sc, plan, seed, ArmLedger::Lean, factory).map(|(run, _)| run)
}

/// Runs one arm as [`run_arm`] with the chosen ledger retention, and returns the finished
/// engine beside the outcome (for a caller that reads or exports its ledger).
pub fn run_arm_with<F>(
    sc: &Scenario,
    plan: &Plan,
    seed: u64,
    ledger: ArmLedger,
    mut factory: F,
) -> Result<(ArmRun, Engine), String>
where
    F: FnMut(&NodeInfo) -> Box<dyn Policy>,
{
    if plan.illumination != "scripted periodic illumination" {
        return Err(format!(
            "unknown illumination source `{}`",
            plan.illumination
        ));
    }
    let sats = plan.satellites();
    let island_ix: Vec<usize> = plan
        .island
        .iter()
        .filter_map(|a| sats.iter().position(|s| s == a))
        .collect();
    let boundary_set: BTreeSet<Time> = plan.boundaries.iter().copied().collect();
    let mut e = Engine::new(sc, seed, Capture::Off).map_err(|e| e.to_string())?;
    if ledger == ArmLedger::Lean {
        e.set_retention(oal_core::Retention::Kinds(SCORED_KINDS.into()));
    }
    // Under either retention the returner's transmissions are summed by the fold, so both
    // read the same number the same way.
    let return_fold = e.add_fold(Box::new(ReturnBytes {
        returner: plan.returner,
        station: plan.return_station,
        bytes: 0,
    }));
    let mut policies: BTreeMap<AssetId, Box<dyn Policy>> = BTreeMap::new();
    let mut obs = Observed::default();
    let mut next_tick = 0usize;
    let mut boundary_states: Vec<(Time, Vec<NodeAt>)> = Vec::new();
    let mut trajectory = Vec::new();
    let mut at_incident: Option<Vec<NodeAt>> = None;
    let mut at_cut: Option<Vec<NodeAt>> = None;
    let mut at_cut_end: Option<Vec<NodeAt>> = None;
    let mut min_margin_island = i64::MAX;
    let mut min_margin_fleet = i64::MAX;
    let mut peak_island = i32::MIN;
    let mut peak_fleet = i32::MIN;
    let reserve: Vec<i64> = sats
        .iter()
        .map(|a| {
            e.power(*a)
                .map_or(0, |p| p.params.payload_reserve_ppm as i64)
        })
        .collect();
    let mut sample = |e: &Engine, t: Time| -> Vec<NodeAt> {
        let states: Vec<NodeAt> = sats.iter().map(|a| node_at(e, *a, t)).collect();
        for (i, s) in states.iter().enumerate() {
            let m = s.soc_ppm as i64 - reserve[i];
            min_margin_fleet = min_margin_fleet.min(m);
            peak_fleet = peak_fleet.max(s.temp_mk);
            if island_ix.contains(&i) {
                min_margin_island = min_margin_island.min(m);
                peak_island = peak_island.max(s.temp_mk);
            }
        }
        states
    };
    loop {
        let b = e.advance().map_err(|err| err.to_string())?;
        let now = e.now();
        while next_tick < plan.ticks.len() && plan.ticks[next_tick] <= now {
            let t = plan.ticks[next_tick];
            if t < now && !matches!(b, Boundary::Terminal) {
                return Err(format!(
                    "the loop passed sampling instant {t} without stopping (now {now})"
                ));
            }
            let states = sample(&e, t);
            let n = states.len().max(1) as u64;
            trajectory.push(Tick {
                t_s: t.0 as f64 / 1e6,
                island: island_ix
                    .iter()
                    .map(|i| (states[*i].soc_ppm, states[*i].temp_mk))
                    .collect(),
                fleet_soc_min_ppm: states.iter().map(|s| s.soc_ppm).min().unwrap_or(0),
                fleet_soc_mean_ppm: (states.iter().map(|s| s.soc_ppm as u64).sum::<u64>() / n)
                    as u32,
                fleet_temp_max_mk: states.iter().map(|s| s.temp_mk).max().unwrap_or(0),
            });
            if t == plan.incident_start {
                at_incident = Some(states.clone());
            }
            if t == plan.cut_start {
                at_cut = Some(island_ix.iter().map(|i| states[*i]).collect());
            }
            if t == plan.cut_end {
                at_cut_end = Some(island_ix.iter().map(|i| states[*i]).collect());
            }
            if boundary_set.contains(&t) {
                boundary_states.push((t, states));
            }
            next_tick += 1;
        }
        match b {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                let mut out = Vec::with_capacity(reqs.len());
                for r in &reqs {
                    if let Some(soc) = r.record.own.soc_ppm {
                        let m = soc as i64 - r.record.own.reserve_ppm as i64;
                        obs.min_reserve_margin_ppm =
                            Some(obs.min_reserve_margin_ppm.map_or(m, |x| x.min(m)));
                    }
                    if let Some(t) = r.record.own.temp_mk {
                        obs.peak_temp_mk = Some(obs.peak_temp_mk.map_or(t, |x| x.max(t)));
                    }
                    obs.records += 1;
                    let info = e
                        .node_info(r.key.node)
                        .ok_or_else(|| format!("unknown decision key {:?}", r.key))?;
                    let p = policies.entry(r.key.node).or_insert_with(|| factory(&info));
                    out.push((r.key, p.decide(&r.record)));
                }
                e.submit(&out).map_err(|err| err.to_string())?;
            }
        }
    }
    if next_tick != plan.ticks.len() {
        return Err(format!(
            "{} of {} sampling instants were never reached",
            plan.ticks.len() - next_tick,
            plan.ticks.len()
        ));
    }
    let at_incident = at_incident.ok_or("no state at the incident start")?;

    // ----- ledger pass -------------------------------------------------------------------
    // One pass over the engine's own ledger by reference: no copy of the ledger or of the
    // scenario, and per-job (not per-record) state only.
    let sc = e.scenario();
    let clock_jobs: BTreeSet<JobId> = sc
        .jobs
        .iter()
        .filter(|j| j.holder == plan.clock)
        .map(|j| j.id)
        .collect();
    let job_of: BTreeMap<JobId, &oal_core::JobSpec> = sc
        .jobs
        .iter()
        .filter(|j| !clock_jobs.contains(&j.id))
        .map(|j| (j.id, j))
        .collect();
    let island: BTreeSet<AssetId> = plan.island.iter().copied().collect();
    let relays: BTreeSet<AssetId> = plan.relays.iter().copied().collect();
    let mut released: BTreeMap<JobId, Time> = BTreeMap::new();
    let mut first_finish: BTreeMap<JobId, (Time, AssetId)> = BTreeMap::new();
    // Time at an energy reserve: any power latch holding the payload off (see `PowerLatches`).
    let mut latches: BTreeMap<AssetId, PowerLatches> = BTreeMap::new();
    let mut shed: BTreeMap<AssetId, Vec<(Time, Option<Time>)>> = BTreeMap::new();
    let mut throttle: BTreeMap<AssetId, Vec<(Time, Option<Time>)>> = BTreeMap::new();
    let mut violations: Vec<Time> = Vec::new();
    let (mut bus_safe, mut empty, mut trips, mut aborted) = (0u64, 0u64, 0u64, 0u64);
    let (mut relay_bytes, mut returner_bytes, mut return_bytes) = (0u64, 0u64, 0u64);
    let open = |v: &mut Vec<(Time, Option<Time>)>, t: Time| {
        if v.last().is_none_or(|(_, b)| b.is_some()) {
            v.push((t, None));
        }
    };
    let close = |v: &mut Vec<(Time, Option<Time>)>, t: Time| {
        if let Some(last) = v.last_mut() {
            if last.1.is_none() {
                last.1 = Some(t);
            }
        }
    };
    let mut peak_island_rec = i32::MIN;
    let mut peak_fleet_rec = i32::MIN;
    let mut shed_island = false;
    let mut shed_fleet = false;
    for r in e.ledger().records() {
        let actor = r.actor;
        match r.kind {
            RecordKind::JobReleased => {
                if let Subject::Job(j) = r.subject {
                    if job_of.contains_key(&j) {
                        released.insert(j, r.time);
                    }
                }
            }
            RecordKind::WorkFinished => {
                if let (Subject::Attempt(a), Some(who)) = (r.subject, actor) {
                    if job_of.contains_key(&a.job) {
                        first_finish.entry(a.job).or_insert((r.time, who));
                    }
                }
            }
            RecordKind::PayloadShed => {
                reserve_span_step(&mut latches, &mut shed, r);
                if let Some(a) = actor {
                    shed_fleet = true;
                    shed_island |= island.contains(&a);
                }
            }
            RecordKind::PayloadRestored
            | RecordKind::BusSafeCleared
            | RecordKind::DischargeCapped => {
                reserve_span_step(&mut latches, &mut shed, r);
            }
            RecordKind::ThermalThrottled => {
                if let Some(a) = actor {
                    open(throttle.entry(a).or_default(), r.time);
                    let t = r.bytes.min(i32::MAX as u64) as i32;
                    peak_fleet_rec = peak_fleet_rec.max(t);
                    if island.contains(&a) {
                        peak_island_rec = peak_island_rec.max(t);
                    }
                }
            }
            RecordKind::ThermalRecovered => {
                if let Some(a) = actor {
                    close(throttle.entry(a).or_default(), r.time);
                }
            }
            RecordKind::BusSafeEntered => {
                reserve_span_step(&mut latches, &mut shed, r);
                bus_safe += 1;
                violations.push(r.time);
            }
            RecordKind::BatteryEmpty => {
                empty += 1;
                violations.push(r.time);
            }
            RecordKind::ThermalTripped => trips += 1,
            RecordKind::AttemptAborted => aborted += 1,
            RecordKind::ResultForwarded => {
                if r.time >= plan.incident_start && r.peer.is_some_and(|p| relays.contains(&p)) {
                    relay_bytes += r.bytes;
                }
            }
            RecordKind::ResultStaged
                if actor == Some(plan.returner) && r.peer == Some(plan.return_station) =>
            {
                returner_bytes += r.bytes;
            }
            _ => {}
        }
    }
    return_bytes += e.fold::<ReturnBytes>(return_fold).map_or(0, |f| f.bytes);
    let end = e.now().max(plan.horizon);
    let credit_at: BTreeMap<JobId, (Time, bool)> =
        e.credits().map(|c| (c.job, (c.at, c.on_time))).collect();

    // ----- boundaries and convergence ----------------------------------------------------
    let mut releases: Vec<(Time, JobId)> = released.iter().map(|(j, t)| (*t, *j)).collect();
    releases.sort();
    let boundaries: Vec<BoundaryInput> = boundary_states
        .iter()
        .enumerate()
        .map(|(k, (t, states))| {
            let mut pending = 0u64;
            let mut unresolved = 0u64;
            for (rt, j) in releases.iter().take_while(|(rt, _)| rt <= t) {
                let _ = rt;
                if !first_finish.get(j).is_some_and(|(ft, _)| ft <= t) {
                    pending += job_of[j].work;
                }
                if !credit_at.get(j).is_some_and(|(ct, _)| ct <= t) {
                    unresolved += 1;
                }
            }
            let prev = if k == 0 {
                Time(i64::MIN)
            } else {
                boundary_states[k - 1].0
            };
            BoundaryInput {
                at: *t,
                soc_ppm: states.iter().map(|s| s.soc_ppm).collect(),
                temp_mk: states.iter().map(|s| s.temp_mk).collect(),
                pending_work: pending,
                unresolved,
                bus_violations: violations
                    .iter()
                    .filter(|v| **v > prev && **v <= *t)
                    .count() as u64,
            }
        })
        .collect();
    let convergence = assess(
        &boundaries,
        &plan.convergence,
        plan.offered_work_per_cycle,
        plan.offered_jobs_per_cycle,
    );

    // ----- diagnostics -------------------------------------------------------------------
    let latch = |m: &BTreeMap<AssetId, Vec<(Time, Option<Time>)>>| {
        let mut l = LatchTime::default();
        for (a, v) in m {
            let isl = island.contains(a);
            if isl {
                l.island_cut_s += interval_s(v, plan.cut_start, plan.cut_end, end);
                l.island_incident_s += interval_s(v, plan.incident_start, end, end);
            }
            l.fleet_incident_s += interval_s(v, plan.incident_start, end, end);
            l.fleet_run_s += interval_s(v, Time::ZERO, end, end);
        }
        l
    };
    let mut final_states = Vec::new();
    let mut residual = 0u128;
    for a in &sats {
        if let Some(p) = e.power(*a).filter(|p| p.active) {
            residual = residual.max((p.acc.closing() - p.stored).unsigned_abs());
        }
        final_states.push(node_at(&e, *a, end));
    }
    let window = |from: &[NodeAt], to: &[NodeAt], only: &dyn Fn(usize) -> bool| {
        let mut w = EnergyWindow::default();
        for i in 0..to.len() {
            if !only(i) {
                continue;
            }
            w.harvested_j += (to[i].generated_uj - from[i].generated_uj) as f64 / 1e6;
            w.curtailed_j += (to[i].spilled_uj - from[i].spilled_uj) as f64 / 1e6;
            w.deficit_j += (to[i].unserved_uj - from[i].unserved_uj) as f64 / 1e6;
            w.demanded_j += (to[i].demanded_uj - from[i].demanded_uj) as f64 / 1e6;
        }
        w
    };
    let zero = vec![NodeAt::default(); sats.len()];
    let due: Vec<&oal_core::JobSpec> = job_of
        .values()
        .filter(|j| j.deadline <= plan.horizon)
        .copied()
        .collect();
    let on_time_due = due
        .iter()
        .filter(|j| credit_at.get(&j.id).is_some_and(|(_, ok)| *ok))
        .count();
    let (mut outside_jobs, mut outside_moved, mut outside_unfinished, mut exported) =
        (0u64, 0u64, 0u64, 0u64);
    for j in job_of.values() {
        let isl = island.contains(&j.holder);
        if !isl && j.release >= plan.incident_start && j.release < plan.cut_end {
            outside_jobs += 1;
            match first_finish.get(&j.id) {
                Some((_, who)) if *who != j.holder => outside_moved += 1,
                Some(_) => {}
                None => outside_unfinished += 1,
            }
        }
        if isl
            && j.release >= plan.incident_start
            && j.release < plan.cut_start
            && first_finish
                .get(&j.id)
                .is_some_and(|(_, who)| !island.contains(who))
        {
            exported += 1;
        }
    }
    let shed_margin = |any: bool, m: i64| if any { m.min(0) } else { m };
    let mission = MissionDiagnostics {
        due_jobs: due.len() as u64,
        on_time_share_all: if due.is_empty() {
            0.0
        } else {
            on_time_due as f64 / due.len() as f64
        },
        outside_jobs,
        outside_moved,
        outside_unfinished,
        island_exported: exported,
        reserve_time: latch(&shed),
        throttle_time: latch(&throttle),
        bus_safe_entries: bus_safe,
        battery_empty: empty,
        thermal_trips: trips,
        island_energy_incident: window(&at_incident, &final_states, &|i| island_ix.contains(&i)),
        fleet_energy_incident: window(&at_incident, &final_states, &|_| true),
        fleet_energy_run: window(&zero, &final_states, &|_| true),
        energy_residual_max: residual,
        min_reserve_margin_ppm_island: shed_margin(shed_island, min_margin_island),
        min_reserve_margin_ppm_fleet: shed_margin(shed_fleet, min_margin_fleet),
        peak_temp_mk_island: peak_island.max(peak_island_rec),
        peak_temp_mk_fleet: peak_fleet.max(peak_fleet_rec),
        attempts_aborted: aborted,
        relay_result_bytes_incident: relay_bytes,
        returner_staged_bytes: returner_bytes,
        return_window_bytes: return_bytes,
        return_window_utilisation: return_bytes as f64
            / (plan.return_rate as f64 * plan.deadline.saturating_since(plan.cut_end).0 as f64
                / 1e6)
                .max(1.0),
    };
    let score = frozen_split(&e, &plan.cohort);
    let split_scorer = summarize(&e);
    let diagnostics = diagnose(&e, &obs);
    let st = e.stats();
    let run = ArmRun {
        digest: e.digest().to_string(),
        events: st.events,
        // Every record chained, whatever the ledger kept.
        records: e.ledger().appended(),
        decisions: st.decisions,
        score,
        split_scorer,
        diagnostics,
        mission,
        boundaries,
        convergence,
        trajectory,
        island_at_cut: at_cut.unwrap_or_default(),
        island_at_cut_end: at_cut_end.unwrap_or_default(),
    };
    Ok((run, e))
}

/// BLAKE3 of `bytes`, for run fingerprints (binary, frozen-rule record, schema).
pub fn digest_of(bytes: &[u8]) -> oal_core::Digest {
    oal_core::Digest(*blake3::hash(bytes).as_bytes())
}

/// Kinds of the satellites in plan order, for reports.
pub fn kinds(sc: &Scenario, plan: &Plan) -> Vec<NodeKind> {
    plan.satellites()
        .iter()
        .map(|a| sc.node(*a).map_or(NodeKind::Relay, |n| n.kind))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The code of a scorer source file, without its tests and comments.
    fn scorer_code(text: &str) -> String {
        let code = text.split("#[cfg(test)]").next().unwrap();
        code.lines()
            .map(|l| l.split("//").next().unwrap())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Every record kind named in the code of the arm's scorers ([`run_arm_with`]'s own pass
    /// and [`frozen_split`] here, `summarize` and `frozen_cohort` in `lib.rs`, `diagnose` and its
    /// derating split in `diagnostics.rs`) is kept by the lean ledger, or is the one folded
    /// kind ([`ReturnBytes`]). Two kinds `summarize` reads were once missing, so a lean arm
    /// reported a retransmitted result as staged late with an unchanged digest
    /// (exact equivalence: docs/amendments.md, deviation entry 2). Kinds must be named in full
    /// (`RecordKind::X`) for this to see them.
    #[test]
    fn every_kind_a_scorer_names_is_kept_by_the_lean_ledger() {
        let sources = [
            ("mission.rs", include_str!("mission.rs")),
            ("lib.rs", include_str!("lib.rs")),
            ("diagnostics.rs", include_str!("diagnostics.rs")),
        ];
        let kept: BTreeSet<String> = SCORED_KINDS
            .iter()
            .chain(&[RecordKind::TxFinished])
            .map(|k| format!("{k:?}"))
            .collect();
        let mut named = BTreeSet::new();
        for (file, text) in sources {
            let code = scorer_code(text);
            for bad in ["RecordKind::*", "RecordKind::{", "RecordKind as"] {
                assert!(
                    !code.contains(bad),
                    "{file}: `{bad}` hides which kinds a scorer reads; name each as RecordKind::X"
                );
            }
            for (i, _) in code.match_indices("RecordKind::") {
                let name: String = code[i + "RecordKind::".len()..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                assert!(!name.is_empty(), "{file}: a bare RecordKind:: at byte {i}");
                named.insert((name, file));
            }
        }
        let missing: Vec<_> = named.iter().filter(|(n, _)| !kept.contains(n)).collect();
        assert!(
            missing.is_empty(),
            "kinds a scorer reads that the lean ledger drops: {missing:?}"
        );
        // Not vacuous: the scan sees the kinds the scorers are known to read.
        for k in [
            "ResultRetransmitted",
            "ResultReceived",
            "ThermalTripCleared",
        ] {
            assert!(named.iter().any(|(n, _)| n == k), "{k} not seen");
        }
    }

    fn tol() -> Tolerances {
        Tolerances {
            min_cycles: 8,
            max_cycles: 24,
            consecutive: 3,
            soc_tol: 0.005,
            temp_tol_k: 0.5,
            pending_tol: 0.01,
            backlog_tol: 0.0,
        }
    }

    fn b(soc: u32, temp: i32) -> BoundaryInput {
        BoundaryInput {
            at: Time::ZERO,
            soc_ppm: vec![soc, 900_000],
            temp_mk: vec![temp, 300_000],
            pending_work: 1_000,
            unresolved: 10,
            bus_violations: 0,
        }
    }

    fn latch(kind: RecordKind, a: u32, t: i64, bytes: u64) -> oal_core::ledger::Record {
        let mut r = oal_core::ledger::Record::new(kind, Subject::None);
        r.actor = Some(AssetId(a));
        r.time = Time::secs(t);
        r.bytes = bytes;
        r
    }

    /// Reserve time counts bus safe and the discharge cap at level 1 or more as well as the
    /// payload shed, once per node however many latches overlap; a cap at level 0 is not a
    /// reserve; the thermal records are not power latches.
    #[test]
    fn reserve_time_counts_every_power_latch_once_per_node() {
        use RecordKind::*;
        let recs = vec![
            latch(BusSafeEntered, 1, 10, 0),
            latch(PayloadShed, 1, 12, 0),
            latch(BusSafeCleared, 1, 20, 0),
            latch(PayloadRestored, 1, 25, 0),
            latch(DischargeCapped, 1, 40, 0),
            latch(DischargeCapped, 1, 50, 1),
            latch(DischargeCapped, 1, 55, 2),
            latch(DischargeCapped, 1, 60, 0),
            latch(ThermalThrottled, 2, 5, 0),
            latch(DischargeCapped, 2, 70, 2),
        ];
        let spans = reserve_spans(&recs);
        let t = Time::secs;
        assert_eq!(
            spans[&AssetId(1)],
            vec![(t(10), Some(t(25))), (t(50), Some(t(60)))]
        );
        assert_eq!(spans[&AssetId(2)], vec![(t(70), None)]);
        assert_eq!(
            span_seconds(&spans[&AssetId(1)], t(0), t(100), t(100)),
            25.0
        );
        assert_eq!(
            span_seconds(&spans[&AssetId(2)], t(0), t(100), t(100)),
            30.0
        );
    }

    #[test]
    fn interval_clips_to_the_window() {
        let t = Time::secs;
        let on = vec![(t(10), Some(t(20))), (t(30), None)];
        assert_eq!(interval_s(&on, t(15), t(35), t(40)), 10.0);
        assert_eq!(interval_s(&on, t(0), t(100), t(40)), 20.0);
    }

    #[test]
    fn a_settling_trajectory_converges_once_three_cycles_are_quiet() {
        // Charge settles geometrically toward 900000 ppm; changes fall below 5000 ppm from
        // cycle 6 on, so with an 8-cycle minimum the first verdict is at boundary 8.
        let mut v = Vec::new();
        let mut soc = 600_000f64;
        for _ in 0..=12 {
            v.push(b(soc.round() as u32, 300_000));
            soc += (900_000.0 - soc) * 0.5;
        }
        let c = assess(&v, &tol(), 100_000, 1_000);
        let quiet: Vec<u32> = c
            .checks
            .iter()
            .filter(|x| x.within)
            .map(|x| x.cycle)
            .collect();
        assert_eq!(quiet.first(), Some(&6));
        assert_eq!(c.first_converged, Some(8));
        assert!(c.at_incident);
        assert!(c.reason.is_none());
    }

    #[test]
    fn a_late_disturbance_or_a_short_warm_up_is_not_converged() {
        let mut v: Vec<BoundaryInput> = (0..=12).map(|_| b(900_000, 300_000)).collect();
        // A 0.6 K jump between boundaries 11 and 12.
        v[12].temp_mk[0] = 300_600;
        let c = assess(&v, &tol(), 100_000, 1_000);
        assert_eq!(c.first_converged, Some(8));
        assert!(!c.at_incident);
        assert!(c.reason.unwrap().contains("temperature"));
        // Growing backlog and a bus violation also fail a cycle.
        let mut w: Vec<BoundaryInput> = (0..=10).map(|_| b(900_000, 300_000)).collect();
        w[10].unresolved = 30;
        w[9].bus_violations = 1;
        let c = assess(&w, &tol(), 100_000, 1_000);
        assert_eq!(c.checks[8].failed, vec!["bus_violation".to_string()]);
        assert_eq!(c.checks[9].failed, vec!["backlog_growth".to_string()]);
        assert!(!c.at_incident);
        // Exactly at the tolerance fails (strict); below passes.
        let mut x: Vec<BoundaryInput> = (0..=8).map(|_| b(900_000, 300_000)).collect();
        x[8].soc_ppm[0] = 905_000;
        assert!(!assess(&x, &tol(), 100_000, 1_000).checks[7].within);
        x[8].soc_ppm[0] = 904_999;
        assert!(assess(&x, &tol(), 100_000, 1_000).at_incident);
        // Five cycles cannot satisfy an eight-cycle minimum.
        let short: Vec<BoundaryInput> = (0..=5).map(|_| b(900_000, 300_000)).collect();
        let c = assess(&short, &tol(), 100_000, 1_000);
        assert!(!c.at_incident);
        assert!(c.reason.unwrap().contains("shorter"));
    }

    #[test]
    fn one_more_unresolved_job_in_a_judged_cycle_fails_convergence() {
        // The amended rule: the unresolved count may not grow at all. One job more than at the
        // previous boundary, out of 1000 offered per cycle (0.1%, inside the former 1%
        // allowance), fails that cycle; a falling or flat count passes.
        let mut v: Vec<BoundaryInput> = (0..=24).map(|_| b(900_000, 300_000)).collect();
        (v[23].unresolved, v[24].unresolved) = (9, 9);
        let c = assess(&v, &tol(), 100_000, 1_000);
        assert!(c.at_incident, "a falling then flat count is nonincreasing");
        assert_eq!(c.judged_cycles, vec![22, 23, 24]);
        assert!(c.failing.is_empty() && c.reason.is_none());
        assert_eq!(c.checks[22].unresolved_change, -1);
        assert_eq!(c.checks[23].unresolved_change, 0);
        v[24].unresolved = 11;
        let c = assess(&v, &tol(), 100_000, 1_000);
        assert!(!c.at_incident);
        assert_eq!(c.failing, vec!["backlog_growth".to_string()]);
        assert_eq!(c.checks[23].unresolved_change, 2);
        assert_eq!(
            c.first_converged,
            Some(8),
            "first eligibility is still recorded"
        );
        // Every criterion is named when it fails in a judged cycle.
        let mut w: Vec<BoundaryInput> = (0..=24).map(|_| b(900_000, 300_000)).collect();
        w[22].soc_ppm[1] = 895_000;
        w[23].temp_mk[0] = 300_500;
        w[24].pending_work = 2_000;
        w[24].bus_violations = 1;
        let c = assess(&w, &tol(), 100_000, 1_000);
        assert_eq!(
            c.failing,
            ["bus_violation", "charge", "pending_work", "temperature"].map(String::from)
        );
    }
}
