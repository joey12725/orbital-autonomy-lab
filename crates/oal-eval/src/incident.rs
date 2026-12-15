//! Incident scores, reported separately: delivery, recovery, operator demand, reconciliation and
//! cost. None of them is folded into another.
//!
//! Everything is read from a finished engine: the ledger, the ground credits, each node's
//! operations state and each station's operator records. All numbers are simulated.
//!
//! - **Delivery**: per job, when a result was first staged at a node holding a ground contact
//!   and when ground credited it.
//! - **Recovery**: per incident, fault to containment and fault to verification; degraded
//!   minutes (payload not serving at full configuration); false recoveries; missed detections;
//!   censored non-recoveries (still open at the end); bus availability kept apart from payload
//!   availability, which counts incident downtime and reboot downtime (from the ledger's
//!   `NodeRebooted` records) once each where they overlap.
//! - **Missed detections** count stall exposures the controller never detected. A stall fault
//!   is an exposure. So is work black-holed on a worker whose stall is still present after an
//!   earlier detection: a task that starts on it, or running work a command lets run again,
//!   while the configuration expects progress (not safe mode, payload not paused). A
//!   `StallDetected` on the node closes the open exposure; the controller's reset clears a
//!   transient stall, a persistent one stays. An exposure still open at the end, or replaced by
//!   a new stall fault, is missed.
//! - **Operator demand**: distinct incidents that request review per 1000 satellite-hours
//!   (several requests for one incident count once; the raw request count is its own field),
//!   requests whose incident record never reached ground, and the time from detection to the
//!   first report ground held.
//! - **Reconciliation**: time from contact start until every item ground knew of was terminal,
//!   items left unresolved, duplicate compute, and stale actions rejected.
//! - **Cost**: worker-minutes per attempt, retransmissions, extra copies and policy decisions.

use oal_contract::{AssetId, Dur, Mode, Time};
use oal_core::command::RejectReason;
use oal_core::message::MsgKind;
use oal_core::operator::Accounting;
use oal_core::protect::ProcPhase;
use oal_core::{AttemptId, Engine, FaultEffect, JobId, NodeKind, Outcome, RecordKind, Subject};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

fn secs(d: Dur) -> f64 {
    d.0 as f64 / 1e6
}

fn mins(d: Dur) -> f64 {
    d.0 as f64 / 6e7
}

/// Delivery: when each job's result was first staged for return and when it was credited.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Delivery {
    pub jobs: usize,
    pub delivered_on_time: usize,
    /// Job ID to the time its first result was staged at a node holding a ground contact,
    /// seconds from episode start.
    pub first_staged_s: BTreeMap<u64, f64>,
    /// Job ID to the time ground credited it, seconds from episode start.
    pub credited_at_s: BTreeMap<u64, f64>,
    /// Results that reached ground after their job was credited.
    pub duplicate_receipts: u64,
}

/// One incident's recovery timeline, seconds from the fault.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IncidentTimes {
    pub node: AssetId,
    pub ordinal: u32,
    pub phase: ProcPhase,
    pub fault_to_containment_s: Option<f64>,
    pub fault_to_verification_s: Option<f64>,
    pub fault_to_recovery_s: Option<f64>,
}

/// Recovery scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recovery {
    pub incidents: Vec<IncidentTimes>,
    /// Minutes, summed over nodes, that the payload spent paused, limited or in fallback.
    pub degraded_min: f64,
    pub false_recoveries: usize,
    /// Stall exposures the protective controller never detected: stall faults, and work
    /// black-holed on a worker whose stall was still present after an earlier detection.
    pub missed_detections: usize,
    /// Tasks started on a stalled worker while the configuration expected progress.
    pub stalled_work_starts: usize,
    /// Incidents still open, not recovered, at the end of the episode.
    pub censored_non_recoveries: usize,
    /// Share of satellite time with the bus powered. The controller never sheds the bus.
    pub bus_availability: f64,
    /// Share of compute-node time with the payload able to serve.
    pub payload_availability: f64,
}

/// Operator demand.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OperatorDemand {
    /// Review requests raised, each counted.
    pub review_requests: usize,
    /// Distinct incidents (node and incident ordinal) that requested review.
    pub review_incidents: usize,
    /// Distinct incidents that requested review, per 1000 satellite-hours.
    pub reviews_per_1000_sat_hours: f64,
    /// Requests whose incident record never reached a ground station.
    pub unresolved_requests: usize,
    /// From detection to the first report about the incident held on the ground, per incident.
    pub time_to_first_actionable_report_s: Vec<Option<f64>>,
}

/// One contact's reconciliation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactAccount {
    pub station: AssetId,
    pub node: AssetId,
    pub opened_s: f64,
    /// From contact start until every item ground knew of was terminal; `None` if never.
    pub accounted_after_s: Option<f64>,
    pub unresolved: u32,
}

/// Reconciliation scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reconciliation {
    pub contacts: Vec<ContactAccount>,
    /// Items ground marked unresolved at reconciliation.
    pub unresolved_items: usize,
    /// Second and later completions of a job, in worker-minutes.
    pub duplicate_compute_min: f64,
    /// Commands rejected for generation mismatch or age.
    pub rejected_stale_commands: usize,
    /// Commands rejected as duplicates of an earlier command ID.
    pub rejected_duplicate_commands: usize,
    /// Decision choices rejected at application because the state had moved on.
    pub stale_choices: u64,
}

/// Cost scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    /// Attempt (`job/issuer#ordinal`) to worker-minutes spent on it, including aborted runs.
    pub worker_min_per_attempt: BTreeMap<String, f64>,
    pub worker_min_total: f64,
    /// Inputs and results a sender queued again for the same attempt, plus repeated command
    /// sends.
    pub retransmissions: usize,
    /// Peer attempts beyond the first per job.
    pub extra_copies: usize,
    pub policy_decisions: u64,
    pub policy_fallbacks: u64,
}

/// The incident scores of one episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IncidentSummary {
    pub delivery: Delivery,
    pub recovery: Recovery,
    pub operator: OperatorDemand,
    pub reconciliation: Reconciliation,
    pub cost: Cost,
}

/// Scores a finished episode. `None` when the scenario declares no operations and no node had
/// an incident or a stall fault.
pub fn summarize(e: &Engine) -> Option<IncidentSummary> {
    let sc = e.scenario();
    let stall_faults: Vec<(usize, AssetId)> = sc
        .private
        .faults
        .iter()
        .enumerate()
        .filter(|(_, f)| matches!(f.effect, FaultEffect::Stall { .. }))
        .map(|(i, f)| (i, f.node))
        .collect();
    let any_incident = sc
        .nodes
        .iter()
        .filter_map(|n| e.ops_of(n.asset))
        .any(|o| !o.incidents.is_empty());
    if sc.ops.is_empty() && stall_faults.is_empty() && !any_incident {
        return None;
    }
    Some(IncidentSummary {
        delivery: delivery(e),
        recovery: recovery(e, &stall_faults),
        operator: operator(e),
        reconciliation: reconciliation(e),
        cost: cost(e),
    })
}

fn end_of(e: &Engine) -> Time {
    e.now().max(e.scenario().horizon)
}

fn delivery(e: &Engine) -> Delivery {
    let mut first_staged_s = BTreeMap::new();
    for r in e.ledger().of_kind(RecordKind::ResultStaged) {
        if let Subject::Attempt(a) = r.subject {
            first_staged_s.entry(a.job.0).or_insert(secs(Dur(r.time.0)));
        }
    }
    let credited_at_s = e.credits().map(|c| (c.job.0, secs(Dur(c.at.0)))).collect();
    Delivery {
        jobs: e.scenario().jobs.len(),
        delivered_on_time: e.credits().filter(|c| c.on_time).count(),
        first_staged_s,
        credited_at_s,
        duplicate_receipts: e.duplicate_receipts(),
    }
}

fn recovery(e: &Engine, stall_faults: &[(usize, AssetId)]) -> Recovery {
    let sc = e.scenario();
    let end = end_of(e);
    // When each stall fault was applied.
    let mut fault_at: Vec<(AssetId, Time)> = Vec::new();
    for r in e.ledger().of_kind(RecordKind::FaultApplied) {
        if let Subject::Fault { index } = r.subject {
            if let Some((_, node)) = stall_faults.iter().find(|(i, _)| *i == index as usize) {
                fault_at.push((*node, r.time));
            }
        }
    }
    let mut incidents = Vec::new();
    let mut degraded = Dur::ZERO;
    let mut false_recoveries = 0;
    let mut censored = 0;
    let compute: Vec<AssetId> = sc
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Compute)
        .map(|n| n.asset)
        .collect();
    let exposures = stall_exposures(e, &compute);
    let mut payload_down = Dur::ZERO;
    for &node in &compute {
        let Some(ops) = e.ops_of(node) else { continue };
        // Intervals with the payload unable to serve: incidents, then reboots.
        let mut down: Vec<(Time, Time)> = Vec::new();
        for p in &ops.incidents {
            // The latest stall fault at or before detection is this incident's fault.
            let fault = fault_at
                .iter()
                .filter(|(n, t)| *n == node && *t <= p.detected)
                .map(|(_, t)| *t)
                .max();
            let from = |t: Option<Time>| fault.zip(t).map(|(f, t)| secs(t.saturating_since(f)));
            incidents.push(IncidentTimes {
                node,
                ordinal: p.ordinal,
                phase: p.phase,
                fault_to_containment_s: from(p.contained),
                fault_to_verification_s: from(p.verified),
                fault_to_recovery_s: from(p.recovered),
            });
            let stop = match p.phase {
                ProcPhase::Restored => p.closed.unwrap_or(end),
                _ => end,
            };
            let next = ops
                .incidents
                .iter()
                .find(|q| q.ordinal == p.ordinal + 1)
                .map(|q| q.detected);
            let stop = next.map_or(stop, |n| n.min(stop));
            degraded = degraded.saturating_add(stop.saturating_since(p.detected));
            // The payload cannot serve from detection until limited service is recovered.
            let serving_from = p.recovered.unwrap_or(stop).min(stop);
            down.push((p.detected, serving_from));
            false_recoveries += p.false_recovery as usize;
            censored += (p.phase.is_open() && p.recovered.is_none()) as usize;
        }
        // A reboot keeps the payload computer down for its stated time, cut at the end.
        for r in e.ledger().of_kind(RecordKind::NodeRebooted) {
            if r.actor == Some(node) {
                let until = r
                    .time
                    .saturating_add(Dur(i64::try_from(r.bytes).unwrap_or(i64::MAX)));
                down.push((r.time, until.min(end)));
            }
        }
        payload_down = payload_down.saturating_add(union_length(down));
    }
    let node_time = |n: usize| secs(end.saturating_since(Time::ZERO)) * n as f64;
    let sats = sc
        .nodes
        .iter()
        .filter(|n| n.kind != NodeKind::Ground)
        .count();
    let compute_time = node_time(compute.len());
    Recovery {
        incidents,
        degraded_min: mins(degraded),
        false_recoveries,
        missed_detections: exposures.missed,
        stalled_work_starts: exposures.stalled_starts,
        censored_non_recoveries: censored,
        bus_availability: if sats == 0 { 0.0 } else { 1.0 },
        payload_availability: if compute_time > 0.0 {
            1.0 - secs(payload_down) / compute_time
        } else {
            0.0
        },
    }
}

/// Total length of a set of intervals `[from, to)`, overlaps counted once.
fn union_length(mut v: Vec<(Time, Time)>) -> Dur {
    v.retain(|(a, b)| b > a);
    v.sort();
    let mut total = Dur::ZERO;
    let mut cur: Option<(Time, Time)> = None;
    for (a, b) in v {
        match cur {
            Some((ca, cb)) if a <= cb => cur = Some((ca, cb.max(b))),
            Some((ca, cb)) => {
                total = total.saturating_add(cb.saturating_since(ca));
                cur = Some((a, b));
            }
            None => cur = Some((a, b)),
        }
    }
    if let Some((ca, cb)) = cur {
        total = total.saturating_add(cb.saturating_since(ca));
    }
    total
}

/// Stall exposures and their detection, replayed from the ledger.
struct Exposures {
    missed: usize,
    stalled_starts: usize,
}

/// One compute node's state as the replay of its records sees it.
#[derive(Default)]
struct NodeWatch {
    /// A stall is present; `persistent` survives the controller's reset.
    stalled: bool,
    persistent: bool,
    /// An exposure is waiting for detection.
    open: bool,
    /// The payload cell is paused (an open incident or a fallback).
    paused: bool,
    safe: bool,
    running: BTreeSet<AttemptId>,
}

impl NodeWatch {
    fn expects_progress(&self) -> bool {
        !self.paused && !self.safe
    }
}

fn stall_exposures(e: &Engine, compute: &[AssetId]) -> Exposures {
    let sc = e.scenario();
    let mut nodes: BTreeMap<AssetId, NodeWatch> =
        compute.iter().map(|a| (*a, NodeWatch::default())).collect();
    let mut out = Exposures {
        missed: 0,
        stalled_starts: 0,
    };
    for r in e.ledger().records() {
        let Some(w) = r.actor.and_then(|a| nodes.get_mut(&a)) else {
            continue;
        };
        match (r.kind, r.subject) {
            (RecordKind::FaultApplied, Subject::Fault { index }) => {
                match sc.private.faults.get(index as usize).map(|f| &f.effect) {
                    Some(&FaultEffect::Stall { persistent }) => {
                        // A new stall replaces the old one; an undetected exposure is missed.
                        out.missed += w.open as usize;
                        w.stalled = true;
                        w.persistent = persistent;
                        w.open = true;
                    }
                    Some(&FaultEffect::Mode { mode, .. }) => w.safe = mode == Mode::Safe,
                    _ => {}
                }
            }
            (RecordKind::StallDetected, _) => {
                w.open = false;
                w.paused = true;
                if !w.persistent {
                    w.stalled = false;
                }
            }
            (RecordKind::ProcedureChanged, _) => match r.outcome {
                Outcome::Phase(ProcPhase::FellBack) => {
                    w.paused = true;
                    w.safe = true;
                }
                Outcome::Phase(ProcPhase::Recovered | ProcPhase::Restored) => w.paused = false,
                Outcome::Phase(_) => w.paused = true,
                _ => {}
            },
            (RecordKind::CommandCompleted, _) => {
                // Every command action (full load, limited) installs a configuration that lets
                // the payload run: work already on a stalled worker is black-holed from here.
                w.paused = false;
                w.safe = false;
                if w.stalled && !w.open && !w.running.is_empty() {
                    w.open = true;
                }
            }
            (RecordKind::WorkStarted | RecordKind::WorkRestarted, Subject::Attempt(a)) => {
                w.running.insert(a);
                if w.stalled && w.expects_progress() {
                    out.stalled_starts += 1;
                    w.open = true;
                }
            }
            (RecordKind::WorkFinished | RecordKind::AttemptAborted, Subject::Attempt(a)) => {
                w.running.remove(&a);
            }
            _ => {}
        }
    }
    out.missed += nodes.values().filter(|w| w.open).count();
    out
}

fn operator(e: &Engine) -> OperatorDemand {
    let sc = e.scenario();
    let end = end_of(e);
    let sats: Vec<AssetId> = sc
        .nodes
        .iter()
        .filter(|n| n.kind != NodeKind::Ground)
        .map(|n| n.asset)
        .collect();
    let stations: Vec<AssetId> = sc
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Ground)
        .map(|n| n.asset)
        .collect();
    let books: Vec<_> = stations
        .iter()
        .filter_map(|s| e.operator_book(*s))
        .collect();
    let mut reviews = 0;
    let mut review_incidents: BTreeSet<(AssetId, u32)> = BTreeSet::new();
    let mut unresolved = 0;
    let mut first_report = Vec::new();
    for &node in &sats {
        let Some(ops) = e.ops_of(node) else { continue };
        for r in &ops.reviews {
            reviews += 1;
            review_incidents.insert((node, r.incident));
            let accounted = books.iter().any(|b| {
                b.incidents
                    .get(&(node, r.incident))
                    .is_some_and(|i| i.record_received.is_some())
            });
            unresolved += (!accounted) as usize;
        }
        for p in &ops.incidents {
            let heard = books
                .iter()
                .filter_map(|b| b.incidents.get(&(node, p.ordinal)))
                .map(|i| i.first_heard)
                .min();
            first_report.push(heard.map(|t| secs(t.saturating_since(p.detected))));
        }
    }
    let sat_hours = secs(end.saturating_since(Time::ZERO)) / 3600.0 * sats.len() as f64;
    OperatorDemand {
        review_requests: reviews,
        review_incidents: review_incidents.len(),
        reviews_per_1000_sat_hours: if sat_hours > 0.0 {
            review_incidents.len() as f64 * 1000.0 / sat_hours
        } else {
            0.0
        },
        unresolved_requests: unresolved,
        time_to_first_actionable_report_s: first_report,
    }
}

/// Worker time per attempt: from each start or restart to its finish, abort or the end.
fn worker_time(e: &Engine) -> (BTreeMap<AttemptId, Dur>, Vec<(JobId, Dur)>) {
    let end = end_of(e);
    let mut open: BTreeMap<(AttemptId, AssetId), Time> = BTreeMap::new();
    let mut total: BTreeMap<AttemptId, Dur> = BTreeMap::new();
    let mut finished: Vec<(JobId, Dur)> = Vec::new();
    for r in e.ledger().records() {
        let (Subject::Attempt(a), Some(actor)) = (r.subject, r.actor) else {
            continue;
        };
        match r.kind {
            RecordKind::WorkStarted | RecordKind::WorkRestarted => {
                open.insert((a, actor), r.time);
            }
            RecordKind::WorkFinished | RecordKind::AttemptAborted => {
                if let Some(t) = open.remove(&(a, actor)) {
                    let d = r.time.saturating_since(t);
                    let x = total.entry(a).or_insert(Dur::ZERO);
                    *x = x.saturating_add(d);
                    if r.kind == RecordKind::WorkFinished {
                        finished.push((a.job, *x));
                    }
                }
            }
            _ => {}
        }
    }
    for ((a, _), t) in open {
        let x = total.entry(a).or_insert(Dur::ZERO);
        *x = x.saturating_add(end.saturating_since(t));
    }
    (total, finished)
}

fn reconciliation(e: &Engine) -> Reconciliation {
    let sc = e.scenario();
    let mut contacts = Vec::new();
    let mut unresolved_items = 0;
    for n in sc.nodes.iter().filter(|n| n.kind == NodeKind::Ground) {
        let Some(b) = e.operator_book(n.asset) else {
            continue;
        };
        for c in &b.contacts {
            contacts.push(ContactAccount {
                station: n.asset,
                node: c.node,
                opened_s: secs(Dur(c.opened.0)),
                accounted_after_s: c.accounted_at.map(|t| secs(t.saturating_since(c.opened))),
                unresolved: c.unresolved,
            });
        }
        unresolved_items += b
            .commands
            .values()
            .filter(|c| c.state == oal_core::command::CmdState::Unresolved)
            .count();
        unresolved_items += b
            .attempts
            .values()
            .filter(|a| a.accounting == Accounting::Unresolved)
            .count();
        unresolved_items += b
            .incidents
            .values()
            .filter(|i| i.accounting == Accounting::Unresolved)
            .count();
    }
    let (_, finished) = worker_time(e);
    let mut seen: BTreeMap<JobId, usize> = BTreeMap::new();
    let mut duplicate = Dur::ZERO;
    for (job, d) in finished {
        let k = seen.entry(job).or_default();
        *k += 1;
        if *k > 1 {
            duplicate = duplicate.saturating_add(d);
        }
    }
    let mut stale = 0;
    let mut dup = 0;
    for r in e.ledger().of_kind(RecordKind::CommandRejected) {
        match r.outcome {
            Outcome::Rejected(RejectReason::GenerationMismatch | RejectReason::Expired) => {
                stale += 1
            }
            Outcome::Rejected(RejectReason::Duplicate) => dup += 1,
            _ => {}
        }
    }
    Reconciliation {
        contacts,
        unresolved_items,
        duplicate_compute_min: mins(duplicate),
        rejected_stale_commands: stale,
        rejected_duplicate_commands: dup,
        stale_choices: e.stats().stale_choices,
    }
}

fn cost(e: &Engine) -> Cost {
    let (per_attempt, _) = worker_time(e);
    let total = per_attempt
        .values()
        .fold(Dur::ZERO, |a, d| a.saturating_add(*d));
    // Relaying a result hop by hop is not a retransmission: count per sender.
    let mut queued: BTreeMap<(AssetId, MsgKind, AttemptId), usize> = BTreeMap::new();
    for r in e.ledger().of_kind(RecordKind::MsgQueued) {
        if let Subject::Message {
            sender,
            kind: kind @ (MsgKind::Input | MsgKind::Result),
            attempt: Some(a),
            ..
        } = r.subject
        {
            *queued.entry((sender, kind, a)).or_default() += 1;
        }
    }
    let mut retransmissions: usize = queued.values().map(|n| n.saturating_sub(1)).sum();
    retransmissions += e
        .ledger()
        .of_kind(RecordKind::CommandQueued)
        .filter(|r| r.bytes > 1)
        .count();
    let mut peers_per_job: BTreeMap<JobId, usize> = BTreeMap::new();
    for r in e.ledger().of_kind(RecordKind::AttemptAssigned) {
        if let (Subject::Attempt(a), Some(_)) = (r.subject, r.peer) {
            *peers_per_job.entry(a.job).or_default() += 1;
        }
    }
    let st = e.stats();
    Cost {
        worker_min_per_attempt: per_attempt
            .iter()
            .map(|(a, d)| (a.to_string(), mins(*d)))
            .collect(),
        worker_min_total: mins(total),
        retransmissions,
        extra_copies: peers_per_job.values().map(|n| n.saturating_sub(1)).sum(),
        policy_decisions: st.decisions,
        policy_fallbacks: st.fallbacks,
    }
}
