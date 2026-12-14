//! Per-decision labels computed from the ledger of a finished episode.
//!
//! These are training targets for a ranker, never inputs. They read the whole ledger, so they
//! must only be computed after the episode has ended.
//!
//! - A job **qualifies** under the same rule as [`crate::summarize`]: it belongs to the cohort,
//!   was credited at ground on time, and the credited attempt started and finished on an island
//!   node inside the cut.
//! - The **executor** of a decision is the node the applied action placed the job on: the peer
//!   of an offer or query, otherwise the deciding node. A decision rejected as stale, or never
//!   applied before the episode ended, has the deciding node as executor.
//! - A node **crossed its reserve** when its payload was stopped for lack of energy. Under an
//!   unconstrained power treatment no node has a reserve and none crosses. Under a modelled
//!   treatment the kernel does not yet log the crossing itself; it stops the payload by setting
//!   the compute scale to zero. Until a crossing record exists, a node counts as crossed when the
//!   ledger shows its compute scale set to zero. This over-approximates: a safe-mode or
//!   zero-throttle fault also sets the scale to zero.

use oal_contract::{AssetId, Time};
use oal_core::{AttemptId, Constraint, Engine, JobId, Outcome, RecordKind, Subject};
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

/// Cohort jobs whose credited result qualifies, by the rule of [`crate::summarize`].
pub fn qualifying_jobs(e: &Engine) -> BTreeSet<JobId> {
    let sc = e.scenario();
    let s = &sc.scoring;
    let island: BTreeSet<AssetId> = s.island.iter().copied().collect();
    let mut started: BTreeMap<AttemptId, (Time, AssetId)> = BTreeMap::new();
    let mut finished: BTreeMap<AttemptId, (Time, AssetId)> = BTreeMap::new();
    let mut finished_before_cut: BTreeSet<JobId> = BTreeSet::new();
    for r in e.ledger().records() {
        let (Subject::Attempt(a), Some(actor)) = (r.subject, r.actor) else {
            continue;
        };
        match r.kind {
            RecordKind::WorkStarted => {
                started.insert(a, (r.time, actor));
            }
            RecordKind::WorkFinished => {
                finished.entry(a).or_insert((r.time, actor));
                if r.time < s.cut_start {
                    finished_before_cut.insert(a.job);
                }
            }
            _ => {}
        }
    }
    let cohort: BTreeSet<JobId> = sc
        .jobs
        .iter()
        .filter(|j| {
            island.contains(&j.holder)
                && j.release <= s.cut_end
                && !finished_before_cut.contains(&j.id)
        })
        .map(|j| j.id)
        .collect();
    e.credits()
        .filter(|c| c.on_time && cohort.contains(&c.job))
        .filter(|c| {
            finished.get(&c.attempt).is_some_and(|(done, actor)| {
                island.contains(actor)
                    && *done <= s.cut_end
                    && started
                        .get(&c.attempt)
                        .is_some_and(|(t, who)| *t >= s.cut_start && who == actor)
            })
        })
        .map(|c| c.job)
        .collect()
}

/// Nodes that crossed their energy reserve, as defined in the module documentation.
pub fn reserve_crossed(e: &Engine) -> BTreeSet<AssetId> {
    if e.scenario().treatments.power != Constraint::Modelled {
        return BTreeSet::new();
    }
    e.ledger()
        .of_kind(RecordKind::ScaleChanged)
        .filter(|r| r.bytes == 0)
        .filter_map(|r| r.actor)
        .collect()
}

/// Labels for every decision raised in the episode, in ledger order.
pub fn decision_labels(e: &Engine) -> Vec<DecisionLabel> {
    let qualifying = qualifying_jobs(e);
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
