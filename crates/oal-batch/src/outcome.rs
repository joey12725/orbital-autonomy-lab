//! What a finished episode reports. Computed from the ledger after the episode has ended, so
//! nothing here can reach a decision.

use oal_contract::AssetId;
use oal_core::Engine;
use oal_eval::labels::{decision_labels, DecisionLabel};
use oal_eval::summarize;

/// The scored outcome of one finished episode.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeOutcome {
    /// Slot index in the batch, `0..num_episodes`.
    pub episode: usize,
    pub seed: u64,
    /// Qualifying cohort value over cohort value (`oal_eval::Summary::split_share`).
    pub split_share: f64,
    /// Cohort value accepted at ground on time, wherever and whenever computed, over cohort value.
    pub on_time_share: f64,
    /// Cohort value.
    pub offered_value: f64,
    /// Decisions raised, by every node, rule-decided ones included.
    pub decisions: u64,
    /// Responses replaced by the manifest fallback (abstained, out of range or timed out).
    pub fallbacks: u64,
    /// Failed end-of-episode invariant checks (byte conservation, terminal exclusivity, one
    /// finish per attempt, credits for known jobs). The kernel prevents forbidden communication
    /// and duplicate credit by construction; this is 0 or 1.
    pub hard_violations: u64,
    /// Ledger chain head, lowercase hex.
    pub digest: String,
    pub abstentions: u64,
    pub stale_choices: u64,
    pub timed_out: u64,
    /// Engine time at the end, microseconds.
    pub end_time_us: i64,
    pub split_delivered: u64,
    pub on_time_cohort: u64,
    pub cohort_jobs: u64,
    pub duplicate_receipts: u64,
    /// Per-decision labels, for ranker targets.
    pub decision_outcomes: Vec<DecisionLabel>,
}

impl EpisodeOutcome {
    /// Scores a finished engine.
    pub fn of(episode: usize, e: &Engine) -> EpisodeOutcome {
        let s = summarize(e);
        let st = e.stats();
        let share = |v: u64| {
            if s.cohort_value == 0 {
                0.0
            } else {
                v as f64 / s.cohort_value as f64
            }
        };
        EpisodeOutcome {
            episode,
            seed: e.seed(),
            split_share: s.split_share,
            on_time_share: share(s.value_accepted),
            offered_value: s.cohort_value as f64,
            decisions: st.decisions,
            fallbacks: st.fallbacks,
            hard_violations: u64::from(e.check_invariants().is_err()),
            digest: s.digest,
            abstentions: st.abstained,
            stale_choices: st.stale_choices,
            timed_out: st.timed_out,
            end_time_us: e.now().0,
            split_delivered: s.split_delivered as u64,
            on_time_cohort: s.on_time_cohort as u64,
            cohort_jobs: s.cohort_jobs as u64,
            duplicate_receipts: s.duplicate_receipts,
            decision_outcomes: decision_labels(e, &s.cohort),
        }
    }

    /// `(node, seq) -> (qualifying receipt, executor crossed its reserve)`, in ledger order.
    pub fn decision_map(&self) -> impl Iterator<Item = ((AssetId, u32), (bool, bool))> + '_ {
        self.decision_outcomes
            .iter()
            .map(|d| ((d.node, d.seq), (d.qualifying, d.executor_crossed_reserve)))
    }
}
