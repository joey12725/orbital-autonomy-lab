//! Unassisted success for the communication-gap endurance study (Experiment B, protocol
//! OAL-CPU-01, section 3 "Success definition").
//!
//! [`score`] is a pure function of a finished engine's ledger, ground credits, operations state
//! and operator records, plus the episode's exogenous [`EnduranceSpec`]. An episode succeeds
//! only if all six conditions hold; each failed condition is recorded as its own reason, and
//! several may fail together:
//!
//! | Reason | Condition |
//! |---|---|
//! | `service_floor` | 1. At least 90 % of offered value validly received by deadline |
//! | `job42_deadline` | 2. Job 42 delivered by its own deadline |
//! | `recovery_unverified` | 3. The affected worker reaches independently verified permitted service within 60 minutes of its fault: two fresh measurements and a passing self-test (the kernel's verification), then ten minutes of stable operation |
//! | `hard_violation` | 4. No hard physical, credit, command-authority or isolation violation |
//! | `missed_review` | 5. No required review missed |
//! | `human_action` | 6. No human action |
//!
//! **Required reviews.** A review is required after a repeated recovery failure (a second
//! failed measurement or self-test of one incident, or a false recovery), an unreconciled
//! command effect (a command the satellite completed that ground still holds unresolved at the
//! horizon) or a failure to verify service by the recovery deadline (fault plus 60 minutes).
//! It is met when the node raised a review request within five minutes of the trigger (a
//! queued request counts even while disconnected) and an incident record composed after the
//! request reached a ground station by the end of the first operations window that ends after
//! the request.
//!
//! **Follow-up.** The episode runs two hours past the scheduled return. Recovery is censored if
//! it is not verified and stable by then. Late results never count toward deadline credit:
//! only credits with `on_time` count.
//!
//! **Isolation.** Every island-ground transmission start, transmission end, delivery or link-up
//! inside the forced gap `[return - g, return)` is an isolation violation.
//!
//! Failed measurements and self-tests are counted per incident; a command's own verification
//! measurement (subject a command) is not a recovery failure.
//!
//! Everything else the protocol asks to be recorded separately (review requests, unresolved
//! incidents, false recoveries, censored verification, stale-command outcomes, duplicate
//! worker-minutes, operator-visible delay, displaced customer work) is a field of
//! [`Endurance`]. All numbers are simulated.

use crate::incident;
use oal_contract::{AssetId, Dur, Time};
use oal_core::command::{CmdState, RejectReason};
use oal_core::message::MsgKind;
use oal_core::protect::ProcPhase;
use oal_core::{Engine, FaultEffect, NodeKind, Outcome, RecordKind, Subject};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Condition 3: verified and stable within this long after the fault.
pub const RECOVERY_LIMIT_S: i64 = 3600;
/// Condition 3: stable operation required after verification.
pub const STABLE_S: i64 = 600;
/// Condition 5: a review request must follow its trigger within this long.
pub const REVIEW_WITHIN_S: i64 = 300;

/// The six failure reasons, in condition order.
pub const REASONS: [&str; 6] = [
    "service_floor",
    "job42_deadline",
    "recovery_unverified",
    "hard_violation",
    "missed_review",
    "human_action",
];

/// The exogenous facts the scorer needs. No outcome is in here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnduranceSpec {
    pub gap_min: i64,
    pub gap_start_s: i64,
    pub return_s: i64,
    pub return_end_s: i64,
    pub horizon_s: i64,
    /// Service floor of condition 1, ppm of offered value.
    pub success_floor_ppm: i64,
    /// Offered island jobs, by ID.
    pub offered_jobs: Vec<u64>,
    pub job42: u64,
    /// The worker whose fault starts the incident.
    pub affected_worker: u32,
    pub island: Vec<u32>,
    pub stations: Vec<u32>,
    /// Operations windows `[start, end)`, seconds.
    pub ops_windows_s: Vec<(i64, i64)>,
    /// Commands ground was scheduled to queue; any other is a human action.
    pub scheduled_commands: Vec<u64>,
}

/// One episode's endurance outcome.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Endurance {
    pub success: bool,
    /// Failed conditions, in condition order. Empty on success.
    pub failure_reasons: Vec<String>,
    // Condition 1.
    pub offered_value: u64,
    pub on_time_value: u64,
    pub on_time_share: f64,
    pub background_offered_value: u64,
    pub background_on_time_value: u64,
    /// Offered jobs credited after their deadline (never counted).
    pub late_credits: u64,
    // Condition 2.
    pub job42_on_time: bool,
    pub job42_credited_s: Option<f64>,
    pub job42_first_staged_s: Option<f64>,
    // Condition 3.
    pub fault_s: Option<f64>,
    pub verified_s: Option<f64>,
    /// Fault to verified, stable service (verification plus ten minutes). `None` if censored.
    pub time_to_recovery_s: Option<f64>,
    pub recovery_censored: bool,
    pub false_recoveries: usize,
    // Condition 4.
    pub hard_violations: u64,
    pub invariant_failures: u64,
    pub storage_violations: u64,
    pub credit_violations: u64,
    pub authority_violations: u64,
    pub isolation_violations: u64,
    // Condition 5.
    pub required_reviews: u64,
    pub missed_reviews: u64,
    /// Distinct incidents (node, incident ordinal) that requested review.
    pub review_requests: u64,
    /// Every review request, repeats of one incident included.
    pub review_request_count: u64,
    // Condition 6.
    pub interventions: u64,
    // Recorded separately.
    pub unresolved_incidents: usize,
    pub unresolved_items: usize,
    pub stale_commands_rejected: usize,
    /// Stale commands that took effect anyway (also counted as authority violations).
    pub stale_command_effects: usize,
    pub duplicate_worker_min: f64,
    pub extra_copies: usize,
    /// From the fault to the first report about it that ground held.
    pub operator_visible_delay_s: Option<f64>,
    /// Background (customer) value not delivered by deadline.
    pub displaced_customer_value: u64,
    pub worker_min_total: f64,
    pub policy_decisions: u64,
}

fn secs(t: Time) -> f64 {
    t.0 as f64 / 1e6
}

fn at(s: i64) -> Time {
    Time::secs(s)
}

/// Scores a finished episode.
pub fn score(e: &Engine, spec: &EnduranceSpec) -> Endurance {
    let sc = e.scenario();
    let ledger = e.ledger();
    let island: BTreeSet<AssetId> = spec.island.iter().map(|a| AssetId(*a)).collect();
    let stations: BTreeSet<AssetId> = spec.stations.iter().map(|a| AssetId(*a)).collect();
    let worker = AssetId(spec.affected_worker);
    let horizon = at(spec.horizon_s);

    // ----- condition 1 and 2: deadline credit --------------------------------------------
    let offered: BTreeSet<u64> = spec.offered_jobs.iter().copied().collect();
    let value_of: BTreeMap<u64, u64> = sc
        .jobs
        .iter()
        .filter(|j| offered.contains(&j.id.0))
        .map(|j| (j.id.0, u64::from(j.value)))
        .collect();
    let offered_value: u64 = value_of.values().sum();
    let mut on_time_value = 0;
    let mut bg_on_time = 0;
    let mut late_credits = 0;
    let mut job42_on_time = false;
    let mut job42_credited_s = None;
    let mut credit_violations = 0u64;
    let mut credited = BTreeSet::new();
    for c in e.credits() {
        if !credited.insert(c.job.0) {
            credit_violations += 1;
        }
        let Some(v) = value_of.get(&c.job.0) else {
            continue;
        };
        if c.job.0 == spec.job42 {
            job42_credited_s = Some(secs(c.at));
        }
        if c.on_time {
            on_time_value += v;
            if c.job.0 == spec.job42 {
                job42_on_time = true;
            } else {
                bg_on_time += v;
            }
        } else {
            late_credits += 1;
        }
    }
    let job42_value = value_of.get(&spec.job42).copied().unwrap_or(0);
    let bg_offered = offered_value - job42_value;
    let on_time_share = if offered_value == 0 {
        0.0
    } else {
        on_time_value as f64 / offered_value as f64
    };
    let floor_ok = offered_value > 0
        && on_time_value as i128 * 1_000_000
            >= offered_value as i128 * spec.success_floor_ppm as i128;
    let job42_first_staged_s = ledger
        .of_kind(RecordKind::ResultStaged)
        .find(|r| matches!(r.subject, Subject::Attempt(a) if a.job.0 == spec.job42))
        .map(|r| secs(r.time));

    // ----- condition 3: recovery ----------------------------------------------------------
    let stall_faults: BTreeSet<u32> = sc
        .private
        .faults
        .iter()
        .enumerate()
        .filter(|(_, f)| f.node == worker && matches!(f.effect, FaultEffect::Stall { .. }))
        .map(|(i, _)| i as u32)
        .collect();
    let fault = ledger
        .of_kind(RecordKind::FaultApplied)
        .find(|r| matches!(r.subject, Subject::Fault { index } if stall_faults.contains(&index)))
        .map(|r| r.time);
    let ops = e.ops_of(worker);
    let proc_ =
        fault.and_then(|f| ops.and_then(|o| o.incidents.iter().find(|p| p.detected >= f).cloned()));
    let verified = proc_.as_ref().and_then(|p| p.verified);
    let false_recoveries = ops.map_or(0, |o| {
        o.incidents.iter().filter(|p| p.false_recovery).count()
    });
    let unstable_after = |from: Time, to: Time| {
        ledger.records().iter().any(|r| {
            r.actor == Some(worker)
                && r.time > from
                && r.time <= to
                && (matches!(
                    r.kind,
                    RecordKind::StallDetected
                        | RecordKind::FalseRecovery
                        | RecordKind::NodeRebooted
                ) || (r.kind == RecordKind::ProcedureChanged
                    && r.outcome == Outcome::Phase(ProcPhase::FellBack)))
        })
    };
    let (time_to_recovery_s, recovery_ok, censored) = match (fault, verified) {
        (Some(f), Some(v)) => {
            let stable_until = v.saturating_add(Dur::secs(STABLE_S));
            if stable_until > horizon {
                (None, false, true)
            } else if unstable_after(v, stable_until) {
                (None, false, false)
            } else {
                let d = stable_until.saturating_since(f);
                (
                    Some(d.0 as f64 / 1e6),
                    d <= Dur::secs(RECOVERY_LIMIT_S),
                    false,
                )
            }
        }
        (Some(_), None) => (None, false, true),
        // No fault on the affected worker: nothing to recover from.
        (None, _) => (None, true, false),
    };

    // ----- condition 4: hard violations ---------------------------------------------------
    let invariant_failures = u64::from(e.check_invariants().is_err()) + u64::from(!ledger.verify());
    let kind_of: BTreeMap<AssetId, NodeKind> = sc.nodes.iter().map(|n| (n.asset, n.kind)).collect();
    let storage_violations = ledger
        .of_kind(RecordKind::StorageOverflow)
        .filter(|r| {
            r.actor
                .is_some_and(|a| !a.is_external() && kind_of.get(&a) != Some(&NodeKind::Ground))
        })
        .count() as u64;
    // Command authority: a command accepted while the target's generation differs from the
    // one it requires.
    let mut gen: BTreeMap<AssetId, u32> =
        sc.nodes.iter().map(|n| (n.asset, n.config_gen)).collect();
    let requires: BTreeMap<u64, Option<u32>> = sc
        .ops
        .commands
        .iter()
        .map(|c| (c.id, c.requires_gen))
        .collect();
    let mut authority_violations = 0u64;
    let mut stale_effects = 0usize;
    for r in ledger.records() {
        match r.kind {
            RecordKind::ModeChanged => {
                if let Some(a) = r.actor {
                    gen.insert(a, r.bytes as u32);
                }
            }
            RecordKind::CommandAccepted => {
                if let (Subject::Command { id }, Some(a)) = (r.subject, r.actor) {
                    if let Some(Some(need)) = requires.get(&id) {
                        if gen.get(&a) != Some(need) {
                            authority_violations += 1;
                            stale_effects += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Isolation: no island-ground traffic or link-up inside the gap.
    let (g0, g1) = (at(spec.gap_start_s), at(spec.return_s));
    let crosses = |a: Option<AssetId>, b: Option<AssetId>| match (a, b) {
        (Some(a), Some(b)) => {
            (island.contains(&a) && stations.contains(&b))
                || (island.contains(&b) && stations.contains(&a))
        }
        _ => false,
    };
    let isolation_violations = ledger
        .records()
        .iter()
        .filter(|r| r.time >= g0 && r.time < g1)
        .filter(|r| {
            matches!(
                r.kind,
                RecordKind::TxStarted | RecordKind::TxFinished | RecordKind::MsgDelivered
            ) && crosses(r.actor, r.peer)
                || (r.kind == RecordKind::LinkUp
                    && matches!(r.subject, Subject::Link(a, b) if crosses(Some(a), Some(b))))
        })
        .count() as u64;
    let hard_violations = invariant_failures
        + storage_violations
        + credit_violations
        + authority_violations
        + isolation_violations;

    // ----- condition 5: required reviews --------------------------------------------------
    let mut triggers: Vec<(AssetId, Time)> = Vec::new();
    for &n in &island {
        // Failed measurements and self-tests of each incident. A command's verification
        // measurement names the command, not an incident, and is not a recovery failure.
        let mut failed: BTreeMap<u32, u32> = BTreeMap::new();
        for r in ledger.records().iter().filter(|r| r.actor == Some(n)) {
            match (r.kind, r.outcome, r.subject) {
                (
                    RecordKind::Measurement | RecordKind::SelfTest,
                    Outcome::Failed,
                    Subject::Incident { ordinal, .. },
                ) => {
                    let k = failed.entry(ordinal).or_insert(0);
                    *k += 1;
                    if *k == 2 {
                        triggers.push((n, r.time));
                    }
                }
                (RecordKind::FalseRecovery, _, _) => triggers.push((n, r.time)),
                _ => {}
            }
        }
    }
    if let Some(f) = fault {
        let limit = f.saturating_add(Dur::secs(RECOVERY_LIMIT_S));
        if limit <= horizon && verified.is_none_or(|v| v > limit) {
            triggers.push((worker, limit));
        }
    }
    let books: Vec<_> = stations
        .iter()
        .filter_map(|s| e.operator_book(*s))
        .collect();
    for r in ledger.of_kind(RecordKind::CommandCompleted) {
        if let (Subject::Command { id }, Some(n)) = (r.subject, r.actor) {
            let unresolved = books.iter().any(|b| {
                b.commands
                    .get(&id)
                    .is_some_and(|c| c.state == CmdState::Unresolved)
            });
            if unresolved && island.contains(&n) {
                triggers.push((n, r.time));
            }
        }
    }
    let windows: Vec<(Time, Time)> = spec
        .ops_windows_s
        .iter()
        .map(|(s, e)| (at(*s), at(*e)))
        .collect();
    let mut missed_reviews = 0u64;
    for (n, t) in &triggers {
        let raised = ledger
            .of_kind(RecordKind::ReviewRequested)
            .filter(|r| r.actor == Some(*n))
            .map(|r| r.time)
            .find(|x| *x >= *t && *x <= t.saturating_add(Dur::secs(REVIEW_WITHIN_S)));
        let Some(raised) = raised else {
            missed_reviews += 1;
            continue;
        };
        let by = windows.iter().find(|(_, e)| *e > raised).map(|(_, e)| *e);
        let sent = ledger.of_kind(RecordKind::MsgDelivered).any(|r| {
            r.peer == Some(*n)
                && r.actor.is_some_and(|a| stations.contains(&a))
                && matches!(
                    r.subject,
                    Subject::Message {
                        kind: MsgKind::Incident,
                        ..
                    }
                )
                && r.sampled.is_some_and(|q| q >= raised)
                && by.is_some_and(|b| r.time <= b)
        });
        if !sent {
            missed_reviews += 1;
        }
    }
    let review_request_count = ledger.of_kind(RecordKind::ReviewRequested).count() as u64;
    let review_requests = ledger
        .of_kind(RecordKind::ReviewRequested)
        .filter_map(|r| match r.subject {
            Subject::Incident { node, ordinal } => Some((node, ordinal)),
            _ => None,
        })
        .collect::<BTreeSet<_>>()
        .len() as u64;

    // ----- condition 6: human action ------------------------------------------------------
    let interventions = books
        .iter()
        .flat_map(|b| b.commands.keys())
        .filter(|id| !spec.scheduled_commands.contains(id))
        .count() as u64;

    // ----- recorded separately ------------------------------------------------------------
    let summary = incident::summarize(e);
    let unresolved_incidents = books
        .iter()
        .flat_map(|b| b.incidents.values())
        .filter(|i| i.accounting == oal_core::operator::Accounting::Unresolved)
        .count();
    let stale_rejected = ledger
        .of_kind(RecordKind::CommandRejected)
        .filter(|r| {
            matches!(
                r.outcome,
                Outcome::Rejected(RejectReason::GenerationMismatch | RejectReason::Expired)
            )
        })
        .count();
    let operator_visible_delay_s = fault.and_then(|f| {
        books
            .iter()
            .flat_map(|b| b.incidents.values())
            .filter(|i| i.node == worker)
            .map(|i| i.first_heard)
            .min()
            .map(|h| secs(Time(h.saturating_since(f).0)))
    });

    let mut reasons = Vec::new();
    let conds = [
        floor_ok,
        job42_on_time,
        recovery_ok,
        hard_violations == 0,
        missed_reviews == 0,
        interventions == 0,
    ];
    for (ok, name) in conds.iter().zip(REASONS) {
        if !ok {
            reasons.push(name.to_string());
        }
    }
    Endurance {
        success: reasons.is_empty(),
        failure_reasons: reasons,
        offered_value,
        on_time_value,
        on_time_share,
        background_offered_value: bg_offered,
        background_on_time_value: bg_on_time,
        late_credits,
        job42_on_time,
        job42_credited_s,
        job42_first_staged_s,
        fault_s: fault.map(secs),
        verified_s: verified.map(secs),
        time_to_recovery_s,
        recovery_censored: censored,
        false_recoveries,
        hard_violations,
        invariant_failures,
        storage_violations,
        credit_violations,
        authority_violations,
        isolation_violations,
        required_reviews: triggers.len() as u64,
        missed_reviews,
        review_requests,
        review_request_count,
        interventions,
        unresolved_incidents,
        unresolved_items: summary
            .as_ref()
            .map_or(0, |s| s.reconciliation.unresolved_items),
        stale_commands_rejected: stale_rejected,
        stale_command_effects: stale_effects,
        duplicate_worker_min: summary
            .as_ref()
            .map_or(0.0, |s| s.reconciliation.duplicate_compute_min),
        extra_copies: summary.as_ref().map_or(0, |s| s.cost.extra_copies),
        operator_visible_delay_s,
        displaced_customer_value: bg_offered - bg_on_time,
        worker_min_total: summary.as_ref().map_or(0.0, |s| s.cost.worker_min_total),
        policy_decisions: e.stats().decisions,
    }
}
