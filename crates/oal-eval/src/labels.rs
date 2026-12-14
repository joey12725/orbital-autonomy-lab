//! Per-decision labels computed from the ledger of a finished episode.
//!
//! These are training targets for a ranker, never inputs. They read the whole ledger, so they
//! must only be computed after the episode has ended.
//!
//! - A job **qualifies** under the rule [`crate::summarize`] counts in `split_delivered`, by the
//!   same code: it belongs to the frozen cohort ([`crate::Summary::cohort`], fixed from the
//!   ledger at the cut start, not from the manifest holder), was credited at ground on time, and
//!   the credited attempt started and finished on one island node inside the cut.
//! - The **executor** of a decision is the node the applied action placed the job on: the peer
//!   of an offer or query, otherwise the deciding node. A decision rejected as stale, or never
//!   applied before the episode ended, has the deciding node as executor.
//! - A node **crossed its reserve** when the ledger shows one of its energy-reserve latches
//!   engaging: `PayloadShed` (the payload reserve) or `BusSafeEntered` (the bus reserve). Under
//!   an unconstrained power treatment no node has a reserve and none crosses. A compute scale of
//!   zero from a throttle fault or a mode change is not a crossing.

use oal_contract::AssetId;
use oal_core::{Constraint, Engine, JobId, Outcome, RecordKind, Subject};
use std::collections::{BTreeMap, BTreeSet};

/// One decision's labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionLabel {
    pub node: AssetId,
    /// Node-local decision sequence.
    pub seq: u32,
    pub job: JobId,
    pub executor: AssetId,
    /// The job ended as a qualifying on-time receipt.
    pub qualifying: bool,
    /// The executor crossed its energy reserve at some point in the episode.
    pub executor_crossed_reserve: bool,
}

/// Cohort jobs whose credited result qualifies: [`crate::qualifying_jobs`] over the frozen
/// cohort [`crate::Summary::cohort`], so a label's "qualifying on-time receipt" is exactly what
/// `split_delivered` counts.
pub fn qualifying_jobs(e: &Engine, cohort: &[JobId]) -> BTreeSet<JobId> {
    crate::qualifying_jobs(e, cohort)
}

/// Nodes that crossed their energy reserve, as defined in the module documentation.
pub fn reserve_crossed(e: &Engine) -> BTreeSet<AssetId> {
    if e.scenario().treatments.power != Constraint::Modelled {
        return BTreeSet::new();
    }
    e.ledger()
        .records()
        .iter()
        .filter(|r| matches!(r.kind, RecordKind::PayloadShed | RecordKind::BusSafeEntered))
        .filter_map(|r| r.actor)
        .collect()
}

/// Labels for every decision raised in the episode, in ledger order. `cohort` is the episode's
/// frozen cohort, [`crate::Summary::cohort`] from [`crate::summarize`] of the same engine.
pub fn decision_labels(e: &Engine, cohort: &[JobId]) -> Vec<DecisionLabel> {
    let qualifying = qualifying_jobs(e, cohort);
    let crossed = reserve_crossed(e);
    let mut executor: BTreeMap<(AssetId, u32), AssetId> = BTreeMap::new();
    for r in e.ledger().of_kind(RecordKind::DecisionApplied) {
        let (Subject::Decision { seq, .. }, Some(actor)) = (r.subject, r.actor) else {
            continue;
        };
        let target = match r.outcome {
            Outcome::Applied(_) | Outcome::Fallback(_, _) => r.peer.unwrap_or(actor),
            _ => actor,
        };
        executor.insert((actor, seq), target);
    }
    e.ledger()
        .of_kind(RecordKind::DecisionRaised)
        .filter_map(|r| match (r.subject, r.actor) {
            (Subject::Decision { seq, job }, Some(node)) => Some((node, seq, job)),
            _ => None,
        })
        .map(|(node, seq, job)| {
            let ex = executor.get(&(node, seq)).copied().unwrap_or(node);
            DecisionLabel {
                node,
                seq,
                job,
                executor: ex,
                qualifying: qualifying.contains(&job),
                executor_crossed_reserve: crossed.contains(&ex),
            }
        })
        .collect()
}
