//! Scoring from the ledger: split delivery share and diagnostics.
//!
//! Everything here reads the finished engine: its ledger, its ground credits, its byte counters
//! and the scenario's scoring block. Nothing feeds back into a run.
//!
//! - Cohort **J** is frozen at the cut start from the ledger (docs/network-split.md): every job
//!   with a complete input on the isolated side and no finished result at that instant, plus
//!   every job scheduled for release on the isolated side during the cut. An input is on the
//!   isolated side when an island node holds a committed, recoverable copy: its release there,
//!   or an input committed there, not since given up (`CustodyReleased`). Records at the cut
//!   start itself count as before it. Inputs staged onto the island before the cut are in J;
//!   inputs moved off it are not.
//! - A result **qualifies** when its attempt started and finished on an island node inside the
//!   cut, is valid, and was credited at ground by the deadline.
//! - **Split delivery share** is the value of qualifying distinct job IDs over the value of J.
//! - The diagnostic **funnel** (Figure A2 of the protocol) counts each job of J once per stage,
//!   linked by attempt: *finished* when an attempt started and finished on one island node
//!   inside the cut (inclusive bounds); *staged* when such a result was, by the cut end, held
//!   at an egress node (an island node with a contact off the island), queued or forwarded to
//!   one, or sent on off the island; *accepted* when its on-time ground credit is from such an
//!   attempt (the split value). Accepted lies within finished by construction. A result first
//!   staged after the cut end can still be accepted, so staging through the job's deadline is a
//!   separate column, and so is the value accepted but staged only after the cut. The value
//!   of J credited on time wherever and whenever computed is its own column, `value_on_time`.
//! - Recovery and cost diagnostics count only J's on-time credits: the time to first receipt is
//!   that of the first one at or after the cut end, and control bytes are divided by their
//!   number. Both report their populations.

pub mod trace;

use oal_contract::Time;
use oal_core::{AttemptId, Engine, JobId, RecordKind, Subject};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub mod bound;
pub mod diagnostics;
pub mod endurance;
pub mod incident;
pub mod labels;
pub mod mission;

pub use bound::{feasibility_bound, Bound};
pub use diagnostics::{diagnose, run_observed, Diagnostics, Observed, Paired};

/// The scored outcome of one episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub scenario: String,
    pub seed: u64,
    pub digest: String,
    /// The frozen cohort J, ascending by job ID.
    pub cohort: Vec<JobId>,
    pub cohort_jobs: usize,
    pub cohort_value: u64,
    /// Qualifying distinct job IDs from J.
    pub split_delivered: usize,
    pub split_value: u64,
    /// `split_value / cohort_value`; 0 for an empty cohort, which is an invalid trial.
    pub split_share: f64,
    /// On-time credits from J regardless of where or when the work was done.
    pub on_time_cohort: usize,
    /// On-time credits for every job in the scenario.
    pub on_time_all: usize,
    pub late_all: usize,
    /// Funnel, value of J: finished on one island node inside the cut.
    pub value_finished: u64,
    /// Funnel: finished inside the cut and staged for return by the cut end (held at, queued
    /// or forwarded to an egress node, or sent on off the island).
    pub value_staged: u64,
    /// Finished inside the cut and staged for return by the job's deadline.
    pub value_staged_by_deadline: u64,
    /// Funnel: qualifying on-time ground credit by attempt, the split value.
    pub value_accepted: u64,
    /// Accepted value whose result was staged only after the cut end.
    pub value_accepted_staged_after_cut: u64,
    /// Value of J credited on time at ground, wherever and whenever computed.
    pub value_on_time: u64,
    /// Island nodes' completed jobs from J during the cut, by role.
    pub finished_by_role: BTreeMap<String, usize>,
    /// Second and later completions of a job, in compute-seconds.
    pub duplicate_compute_s: f64,
    /// Duplicates plus completed work whose job was never credited on time.
    pub wasted_compute_s: f64,
    pub control_bytes: u64,
    pub bulk_bytes: u64,
    /// Control bytes per useful result: all control bytes over `on_time_cohort`, the on-time
    /// credits of J. `None` when there are none; `control_bytes` is the raw total.
    pub control_bytes_per_useful_result: Option<f64>,
    /// The first on-time credit of a job in J at or after the cut end, seconds after the cut
    /// end. `None` is a nonrecovery.
    pub time_to_first_receipt_s: Option<f64>,
    /// How many on-time credits of J came at or after the cut end: the population of
    /// `time_to_first_receipt_s`.
    pub cohort_receipts_after_cut: usize,
    pub duplicate_receipts: u64,
    pub decisions: u64,
    pub fallbacks: u64,
    pub stale_choices: u64,
    pub invalid: bool,
}

fn secs(t: oal_contract::Dur) -> f64 {
    t.0 as f64 / 1e6
}

/// The cohort J, frozen at the cut start from the ledger, ascending by job ID.
///
/// Replays the records up to and including the cut start, tracking which island nodes hold a
/// committed, recoverable copy of each job's input: its release at the holder, or an input
/// committed by a worker, until that node records `CustodyReleased` for the job. A job with a
/// `WorkFinished` by then has a finished result and is out. Jobs released after the cut start
/// are added by their scheduled release on the isolated side during the cut, the half-open
/// interval `(cut_start, cut_end)`: a job released at the instant the cut ends is released
/// after isolation, when no attempt of positive length can both start and finish inside it.
pub fn frozen_cohort(e: &Engine) -> Vec<JobId> {
    let sc = e.scenario();
    let s = &sc.scoring;
    let island: BTreeSet<_> = s.island.iter().copied().collect();
    let mut copies: BTreeMap<JobId, BTreeSet<oal_contract::AssetId>> = BTreeMap::new();
    let mut finished: BTreeSet<JobId> = BTreeSet::new();
    for r in e.ledger().records() {
        if r.time > s.cut_start {
            break;
        }
        let Some(actor) = r.actor else { continue };
        let job = match r.subject {
            Subject::Job(j) => j,
            Subject::Attempt(a) => a.job,
            _ => continue,
        };
        match (r.kind, r.subject) {
            (RecordKind::JobReleased, _) | (RecordKind::InputCommitted, _) => {
                copies.entry(job).or_default().insert(actor);
            }
            (RecordKind::CustodyReleased, Subject::Job(_)) => {
                if let Some(c) = copies.get_mut(&job) {
                    c.remove(&actor);
                }
            }
            (RecordKind::WorkFinished, _) => {
                finished.insert(job);
            }
            _ => {}
        }
    }
    let mut cohort: BTreeSet<JobId> = copies
        .iter()
        .filter(|(j, at)| !finished.contains(j) && at.iter().any(|a| island.contains(a)))
        .map(|(j, _)| *j)
        .collect();
    cohort.extend(
        sc.jobs
            .iter()
            .filter(|j| j.release > s.cut_start && j.release < s.cut_end)
            .filter(|j| island.contains(&j.holder))
            .map(|j| j.id),
    );
    cohort.into_iter().collect()
}

/// Island nodes that can pass a result off the island: those with a link that has a contact
/// window to a node outside it.
fn egress_nodes(sc: &oal_core::Scenario) -> BTreeSet<oal_contract::AssetId> {
    use oal_core::ContactSource;
    let island: BTreeSet<_> = sc.scoring.island.iter().copied().collect();
    let mut out = BTreeSet::new();
    for l in &sc.links {
        for (x, y) in [(l.a, l.b), (l.b, l.a)] {
            if island.contains(&x) && !island.contains(&y) && !sc.contacts.windows(x, y).is_empty()
            {
                out.insert(x);
            }
        }
    }
    out
}

/// When and where every attempt started and finished, and when each attempt's result was first
/// staged for return, read from the ledger.
struct Work {
    started: BTreeMap<AttemptId, (Time, oal_contract::AssetId)>,
    finished: Vec<(AttemptId, Time, oal_contract::AssetId)>,
    /// First evidence that the attempt's result was held at an egress node, queued or
    /// forwarded to one, or sent on off the island.
    staged: BTreeMap<AttemptId, Time>,
}

impl Work {
    fn of(e: &Engine) -> Work {
        let sc = e.scenario();
        let island: BTreeSet<_> = sc.scoring.island.iter().copied().collect();
        let egress = egress_nodes(sc);
        let mut w = Work {
            started: BTreeMap::new(),
            finished: Vec::new(),
            staged: BTreeMap::new(),
        };
        for r in e.ledger().records() {
            let Subject::Attempt(a) = r.subject else {
                continue;
            };
            let staged_here = match r.kind {
                RecordKind::WorkStarted => {
                    if let Some(actor) = r.actor {
                        w.started.insert(a, (r.time, actor));
                    }
                    false
                }
                RecordKind::WorkFinished => {
                    if let Some(actor) = r.actor {
                        w.finished.push((a, r.time, actor));
                    }
                    r.actor.is_some_and(|x| egress.contains(&x))
                }
                RecordKind::ResultStaged
                | RecordKind::ResultForwarded
                | RecordKind::ResultRetransmitted => r
                    .peer
                    .is_some_and(|y| egress.contains(&y) || !island.contains(&y)),
                RecordKind::ResultReceived => r.actor.is_some_and(|x| egress.contains(&x)),
                _ => false,
            };
            if staged_here {
                w.staged.entry(a).or_insert(r.time);
            }
        }
        w
    }

    /// The split rule for one finish: an island node started the attempt at or after the cut
    /// start and that same node finished it at or before the cut end.
    fn in_cut(
        &self,
        s: &oal_core::Scoring,
        island: &BTreeSet<oal_contract::AssetId>,
        a: &AttemptId,
        done: Time,
        actor: oal_contract::AssetId,
    ) -> bool {
        island.contains(&actor)
            && done <= s.cut_end
            && self
                .started
                .get(a)
                .is_some_and(|(t, who)| *t >= s.cut_start && *who == actor)
    }

    /// A credit qualifies: it is on time and its attempt finished inside the cut.
    fn qualifies(
        &self,
        s: &oal_core::Scoring,
        island: &BTreeSet<oal_contract::AssetId>,
        credit: &oal_core::Credit,
    ) -> bool {
        credit.on_time
            && self
                .finished
                .iter()
                .any(|(a, t, actor)| *a == credit.attempt && self.in_cut(s, island, a, *t, *actor))
    }
}

/// The jobs of `cohort` (normally [`Summary::cohort`]) whose result qualifies under the rule
/// [`summarize`] counts in `split_delivered`: credited on time, from an attempt an island node
/// started and finished inside the cut. For the frozen cohort its length is `split_delivered`.
pub fn qualifying_jobs(e: &Engine, cohort: &[JobId]) -> BTreeSet<JobId> {
    let s = &e.scenario().scoring;
    let island: BTreeSet<_> = s.island.iter().copied().collect();
    let work = Work::of(e);
    let cohort: BTreeSet<JobId> = cohort.iter().copied().collect();
    e.credits()
        .filter(|c| cohort.contains(&c.job) && work.qualifies(s, &island, c))
        .map(|c| c.job)
        .collect()
}

/// The diagnostic funnel over a cohort, as job sets linked by attempt (see the module doc).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Funnel {
    /// Jobs with an attempt that started and finished on one island node inside the cut.
    pub finished: BTreeSet<JobId>,
    /// Of those, jobs with such an attempt's result staged for return by the cut end.
    pub staged: BTreeSet<JobId>,
    /// Of `finished`, jobs with such a result staged by the job's deadline.
    pub staged_by_deadline: BTreeSet<JobId>,
    /// Jobs whose on-time ground credit is from such an attempt: the qualifying jobs.
    pub accepted: BTreeSet<JobId>,
}

/// The funnel of `cohort` (normally [`Summary::cohort`]). Accepted lies within staged by the
/// deadline, which lies within finished, for every run; staged by the cut end lies within
/// finished, and accepted lies within it unless a result first reached its return path after
/// the cut end.
pub fn funnel(e: &Engine, cohort: &[JobId]) -> Funnel {
    funnel_of(e, &Work::of(e), cohort)
}

fn funnel_of(e: &Engine, work: &Work, cohort: &[JobId]) -> Funnel {
    let sc = e.scenario();
    let s = &sc.scoring;
    let island: BTreeSet<_> = s.island.iter().copied().collect();
    let cohort: BTreeSet<JobId> = cohort.iter().copied().collect();
    let mut f = Funnel::default();
    // The first staging of any in-cut attempt's result, per job.
    let mut first: BTreeMap<JobId, Time> = BTreeMap::new();
    for (a, t, actor) in &work.finished {
        if !cohort.contains(&a.job) || !work.in_cut(s, &island, a, *t, *actor) {
            continue;
        }
        f.finished.insert(a.job);
        if let Some(x) = work.staged.get(a) {
            let e = first.entry(a.job).or_insert(*x);
            *e = (*e).min(*x);
        }
    }
    for (job, t) in &first {
        if *t <= s.cut_end {
            f.staged.insert(*job);
        }
        if sc.job(*job).is_some_and(|spec| *t <= spec.deadline) {
            f.staged_by_deadline.insert(*job);
        }
    }
    f.accepted = e
        .credits()
        .filter(|c| cohort.contains(&c.job) && work.qualifies(s, &island, c))
        .map(|c| c.job)
        .collect();
    f
}

/// Scores a finished episode.
pub fn summarize(e: &Engine) -> Summary {
    let sc = e.scenario();
    let s = &sc.scoring;
    let island: BTreeSet<_> = s.island.iter().copied().collect();
    let role_of: BTreeMap<_, _> = sc.nodes.iter().map(|n| (n.asset, n.role.clone())).collect();

    // Attempt start and finish times, and who ran them.
    let work = Work::of(e);
    let (started, finished) = (&work.started, &work.finished);
    let in_cut = |a: &AttemptId, done: Time, actor: oal_contract::AssetId| {
        work.in_cut(s, &island, a, done, actor)
    };
    let cohort: BTreeMap<JobId, u32> = frozen_cohort(e)
        .into_iter()
        .filter_map(|j| sc.job(j).map(|spec| (j, spec.value)))
        .collect();
    let cohort_value: u64 = cohort.values().map(|v| *v as u64).sum();

    let credits: BTreeMap<JobId, &oal_core::Credit> = e.credits().map(|c| (c.job, c)).collect();
    let mut finished_by_role: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for (a, t, actor) in finished {
        if cohort.contains_key(&a.job) && in_cut(a, *t, *actor) && seen.insert(a.job) {
            *finished_by_role
                .entry(role_of.get(actor).cloned().unwrap_or_default())
                .or_default() += 1;
        }
    }
    let jobs: Vec<JobId> = cohort.keys().copied().collect();
    let f = funnel_of(e, &work, &jobs);
    let value_of = |set: &BTreeSet<JobId>| -> u64 { set.iter().map(|j| cohort[j] as u64).sum() };

    let mut split_delivered = 0;
    let mut split_value = 0u64;
    let mut on_time_cohort = 0;
    let mut value_on_time = 0u64;
    for (job, value) in &cohort {
        let Some(c) = credits.get(job).filter(|c| c.on_time) else {
            continue;
        };
        on_time_cohort += 1;
        value_on_time += *value as u64;
        if work.qualifies(s, &island, c) {
            split_delivered += 1;
            split_value += *value as u64;
        }
    }
    debug_assert_eq!(value_of(&f.accepted), split_value);

    // Waste: second and later completions per job, and completions never credited on time.
    let mut per_job: BTreeMap<JobId, usize> = BTreeMap::new();
    let mut duplicate = 0f64;
    let mut wasted = 0f64;
    for (a, t, _) in finished {
        let dur = started
            .get(a)
            .map_or(0.0, |(st, _)| secs(t.saturating_since(*st)));
        let n = per_job.entry(a.job).or_default();
        *n += 1;
        if *n > 1 {
            duplicate += dur;
            wasted += dur;
        } else if !credits.get(&a.job).is_some_and(|c| c.on_time) {
            wasted += dur;
        }
    }

    let on_time_all = credits.values().filter(|c| c.on_time).count();
    let late_all = credits.values().filter(|c| !c.on_time).count();
    let bytes = e.bytes();
    let after_cut: Vec<Time> = credits
        .values()
        .filter(|c| c.on_time && c.at >= s.cut_end && cohort.contains_key(&c.job))
        .map(|c| c.at)
        .collect();
    let first = after_cut.iter().min().copied();
    let st = e.stats();
    Summary {
        scenario: sc.name.clone(),
        seed: e.seed(),
        digest: e.digest().to_string(),
        cohort: cohort.keys().copied().collect(),
        cohort_jobs: cohort.len(),
        cohort_value,
        split_delivered,
        split_value,
        split_share: if cohort_value == 0 {
            0.0
        } else {
            split_value as f64 / cohort_value as f64
        },
        on_time_cohort,
        on_time_all,
        late_all,
        value_finished: value_of(&f.finished),
        value_staged: value_of(&f.staged),
        value_staged_by_deadline: value_of(&f.staged_by_deadline),
        value_accepted: split_value,
        value_accepted_staged_after_cut: value_of(
            &f.accepted.difference(&f.staged).copied().collect(),
        ),
        value_on_time,
        finished_by_role,
        duplicate_compute_s: duplicate,
        wasted_compute_s: wasted,
        control_bytes: bytes.control_sent,
        bulk_bytes: bytes.bulk_sent,
        control_bytes_per_useful_result: (on_time_cohort > 0)
            .then(|| bytes.control_sent as f64 / on_time_cohort as f64),
        time_to_first_receipt_s: first.map(|t| secs(t.saturating_since(s.cut_end))),
        cohort_receipts_after_cut: after_cut.len(),
        duplicate_receipts: e.duplicate_receipts(),
        decisions: st.decisions,
        fallbacks: st.fallbacks,
        stale_choices: st.stale_choices,
        invalid: cohort.is_empty(),
    }
}
