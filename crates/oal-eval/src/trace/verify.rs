//! `oal trace verify`: recompute the ledger chain from the exported records and tie every other
//! file of the trace to it.
//!
//! The chain is `head = BLAKE3(head || canonical(record))` from a zero head, the same rule the
//! ledger applies before any sink sees a record. Each exported line is decoded back into a
//! [`oal_core::Record`] and re-encoded canonically, so a lossy export fails here.
//!
//! The chain covers `events.jsonl` only. The other files are checked against it:
//!
//! - `decisions.jsonl`: each line names its own `decision_raised` and `decision_applied`
//!   records; its record matches its hash and the menu length the raised record counts; its
//!   choice, chosen entry, action, status and reason agree with the applied record's outcome and
//!   with its menu; its delay is applied minus raised. With full capture every applied decision
//!   has exactly one line.
//! - `observations.jsonl` and `provision.json`: every observation is anchored by an earlier
//!   record at the same instant that the node observed, and folding each node's provisioned
//!   store with its own observations rebuilds every decision record it received
//!   ([`super::fold_node`]).
//! - `jobs.json`: each `job_released` record matches its job's holder, release and input size;
//!   each job a node learned in its observation stream (sizes, work, deadline, value) is the job
//!   of the plan; each ground credit or late verdict agrees with its job's deadline.
//! - `topology.json`: each opened window is a window of its link that contains the opening
//!   instant, each forecast issue a node received has the size the record counts, and each
//!   node's provisioned forecasts are forecasts of the plan.
//! - The trace ends with `episode_end`, whose credit count matches the ground records, unless the
//!   header marks the export partial.
//!
//! A self-contained trace cannot prove it is the trace of a given run: a forger can recompute
//! every hash. `--expect DIGEST` compares the recomputed chain with a digest from outside the
//! trace, such as a batch result's.

use super::capture::split_outcome;
use super::{fold_node, Trace, LABEL, SCHEMA};
use oal_contract::{canonical_bytes, Action, Time};
use oal_core::knowledge::Obs;
use oal_core::{Capture, Digest, FallbackReason, Outcome, RecordKind, Subject};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// What verification found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub records: u64,
    pub decisions: u64,
    pub observations: u64,
    /// Decision records rebuilt from their node's own stream.
    pub folded: u64,
    /// The recomputed chain head.
    pub chain_head: Digest,
    /// The header marks the export partial.
    pub partial: bool,
    /// Every disagreement found; empty when the trace verifies.
    pub problems: Vec<String>,
}

impl Verified {
    pub fn ok(&self) -> bool {
        self.problems.is_empty()
    }
}

/// Reads and verifies a trace directory.
pub fn verify_dir(dir: &Path) -> Result<Verified, String> {
    Ok(verify(&Trace::read_dir(dir)?))
}

/// Recomputes the chain and checks the header and every file against it.
pub fn verify(t: &Trace) -> Verified {
    let mut problems = Vec::new();
    let h = &t.header;
    if h.schema != SCHEMA {
        problems.push(format!("schema is `{}`, expected `{SCHEMA}`", h.schema));
    }
    if h.label != LABEL {
        problems.push(format!("label is `{}`, expected `{LABEL}`", h.label));
    }
    let mut head = Digest::default();
    for (i, r) in t.events.iter().enumerate() {
        if r.seq != i as u64 {
            problems.push(format!("line {} has seq {}", i + 1, r.seq));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&head.0);
        hasher.update(&r.canonical());
        head = Digest(*hasher.finalize().as_bytes());
    }
    for (what, header, file) in [
        ("records", h.records, t.events.len()),
        ("decisions", h.decisions, t.decisions.len()),
        ("observations", h.observations, t.observations.len()),
    ] {
        if header != file as u64 {
            problems.push(format!(
                "header counts {header} {what}, the trace has {file}"
            ));
        }
    }
    if head.to_string() != h.chain_head {
        problems.push(format!(
            "recomputed chain head {head} differs from header {}",
            h.chain_head
        ));
    }
    check_end(t, &mut problems);
    check_decisions(t, &mut problems);
    check_observations(t, &mut problems);
    let folded = check_fold(t, &mut problems);
    check_jobs(t, &mut problems);
    check_topology(t, &mut problems);
    Verified {
        records: t.events.len() as u64,
        decisions: t.decisions.len() as u64,
        observations: t.observations.len() as u64,
        folded,
        chain_head: head,
        partial: h.partial,
        problems,
    }
}

/// A complete trace ends with one `episode_end`, whose count of jobs credited at ground (on
/// time or late) matches the ground records.
fn check_end(t: &Trace, problems: &mut Vec<String>) {
    let ends: Vec<usize> = t
        .events
        .iter()
        .enumerate()
        .filter(|(_, r)| r.kind == RecordKind::EpisodeEnd)
        .map(|(i, _)| i)
        .collect();
    let last = t.events.len().checked_sub(1);
    if ends.iter().any(|&i| Some(i) != last) {
        problems.push("episode_end is not the last record".into());
    }
    match (
        ends.last().copied() == last && last.is_some(),
        t.header.partial,
    ) {
        (false, false) => problems.push(
            "the last record is not episode_end and the header does not mark the trace partial"
                .into(),
        ),
        (true, true) => {
            problems.push("the header marks a trace that ends with episode_end partial".into())
        }
        (true, false) => {
            let credited: BTreeSet<u64> = t
                .events
                .iter()
                .filter(|r| {
                    r.kind == RecordKind::GroundReceived
                        && matches!(r.outcome, Outcome::Credited | Outcome::Late)
                })
                .filter_map(|r| match r.subject {
                    Subject::Attempt(a) => Some(a.job.0),
                    _ => None,
                })
                .collect();
            let end = &t.events[t.events.len() - 1];
            if end.bytes != credited.len() as u64 {
                problems.push(format!(
                    "episode_end counts {} credited jobs, the ground records {}",
                    end.bytes,
                    credited.len()
                ));
            }
        }
        (false, true) => {}
    }
}

fn check_decisions(t: &Trace, problems: &mut Vec<String>) {
    let mut named: BTreeSet<u64> = BTreeSet::new();
    for d in &t.decisions {
        let k = d.key;
        let name = format!("decision {}/{}", k.node, k.seq);
        let mut bad = |what: &str| problems.push(format!("{name}: {what}"));
        if let Err(e) = d.record.validate() {
            bad(&format!("record out of bounds: {e}"));
        }
        let hash = blake3::hash(&canonical_bytes(&d.record))
            .to_hex()
            .to_string();
        if hash != d.record_blake3 {
            bad("record hash differs from its canonical bytes");
        }
        let raised = d.raised_record.and_then(|s| t.events.get(s as usize));
        match raised {
            Some(r)
                if r.kind == RecordKind::DecisionRaised
                    && r.actor == Some(k.node)
                    && r.time == d.raised
                    && matches!(r.subject, Subject::Decision { seq, job }
                        if seq == k.seq && Some(job.0) == d.job) =>
            {
                if r.bytes != d.record.candidates.len() as u64 {
                    bad("its menu differs in length from the menu its decision_raised record counts");
                }
            }
            _ => bad("raised_record does not name its decision_raised record"),
        }
        let applied = d.applied_record.and_then(|s| t.events.get(s as usize));
        match applied {
            Some(r)
                if r.kind == RecordKind::DecisionApplied
                    && r.actor == Some(k.node)
                    && r.time == d.applied_at
                    && r.outcome == d.outcome
                    && r.sampled == Some(d.raised)
                    && r.received == Some(d.applied_at)
                    && matches!(r.subject, Subject::Decision { seq, .. } if seq == k.seq) =>
            {
                if !named.insert(r.seq) {
                    bad("its decision_applied record is named by another line too");
                }
            }
            _ => bad("applied_record does not name its decision_applied record"),
        }
        if d.record.now != d.raised {
            bad("its record was not built at the instant the decision was raised");
        }
        if d.delay.0 != d.applied_at.0 - d.raised.0 {
            bad("delay is not applied_at minus raised");
        }
        // What the line reports must be what the outcome says.
        if (d.action, d.status, d.reason) != split_outcome(d.outcome) {
            bad("action, status or reason disagrees with the outcome");
        }
        let menu: Vec<Action> = d.record.candidates.iter().map(|c| c.action).collect();
        let pick = d.choice.and_then(|c| c.candidate);
        let named_entry = pick.and_then(|i| menu.get(i as usize).copied());
        if d.chosen != named_entry {
            bad("chosen is not the menu entry the response named");
        }
        let consistent = match d.outcome {
            // A valid pick, applied as named.
            Outcome::Applied(a) => named_entry == Some(a),
            Outcome::Fallback(a, why) => {
                let fallback_ok = a == Action::Defer || menu.contains(&a);
                fallback_ok
                    && match why {
                        FallbackReason::Abstained => pick.is_none(),
                        FallbackReason::OutOfRange => pick.is_some() && named_entry.is_none(),
                        FallbackReason::TimedOut => true,
                    }
            }
            // Rejected on revalidation: a menu action that no longer fit. Deferring always fits.
            Outcome::Stale(a) => a != Action::Defer && menu.contains(&a),
            _ => false,
        };
        if !consistent {
            bad("its response, menu and outcome do not agree");
        }
    }
    if t.header.capture == Capture::Full {
        for r in t
            .events
            .iter()
            .filter(|r| r.kind == RecordKind::DecisionApplied)
        {
            if !named.contains(&r.seq) {
                problems.push(format!(
                    "decision_applied record {} has no line in decisions.jsonl",
                    r.seq
                ));
            }
        }
    }
}

fn check_observations(t: &Trace, problems: &mut Vec<String>) {
    let nodes: BTreeSet<_> = t.header.nodes.iter().map(|n| n.asset).collect();
    let mut last = 0;
    for (i, o) in t.observations.iter().enumerate() {
        let n = i + 1;
        if o.after < last || o.after > t.events.len() as u64 {
            problems.push(format!("observation {n} is out of ledger order"));
            continue;
        }
        last = o.after;
        if !nodes.contains(&o.node) {
            problems.push(format!("observation {n} names unknown node {}", o.node));
        }
        // The observation stream adds content to a change the node observed, never a hidden
        // change: a record at the same instant, before it, names the node among its observers.
        let anchored = t.events[..o.after as usize]
            .iter()
            .rev()
            .take_while(|r| r.time == o.at)
            .any(|r| r.observers.contains(&o.node));
        if !anchored {
            problems.push(format!(
                "observation {n} (node {} at {}) has no record it observed at that instant",
                o.node, o.at.0
            ));
        }
    }
    let provisioned: BTreeSet<_> = t.provision.iter().map(|p| p.node).collect();
    if provisioned.len() != t.provision.len() {
        problems.push("provision.json lists a node twice".into());
    }
    for p in &provisioned {
        if !nodes.contains(p) {
            problems.push(format!("provision.json names unknown node {p}"));
        }
    }
}

/// Rebuilds every decision record from its node's provisioned store and own observations.
fn check_fold(t: &Trace, problems: &mut Vec<String>) -> u64 {
    let deciding: BTreeSet<_> = t.decisions.iter().map(|d| d.key.node).collect();
    let mut folded = 0;
    for node in deciding {
        match fold_node(t, node) {
            Ok(checks) => {
                for c in checks {
                    folded += 1;
                    if !c.matches {
                        problems.push(format!(
                            "decision {}/{}: its record does not rebuild from the node's provisioned knowledge and its own {} observations",
                            node, c.key.seq, c.folded
                        ));
                    }
                }
            }
            Err(e) => problems.push(e),
        }
    }
    folded
}

fn check_jobs(t: &Trace, problems: &mut Vec<String>) {
    let jobs: BTreeMap<u64, &super::JobEntry> = t.jobs.iter().map(|j| (j.id, j)).collect();
    if jobs.len() != t.jobs.len() {
        problems.push("jobs.json lists a job twice".into());
    }
    let mut released = BTreeSet::new();
    for r in &t.events {
        match (r.kind, r.subject) {
            (RecordKind::JobReleased, Subject::Job(id)) => {
                released.insert(id.0);
                let fits = jobs.get(&id.0).is_some_and(|j| {
                    Some(j.holder) == r.actor
                        && r.time == Time(j.release_us).max(Time::ZERO)
                        && r.bytes == j.input_bytes
                });
                if !fits {
                    problems.push(format!(
                        "record {}: job {} released at its holder does not match jobs.json",
                        r.seq, id.0
                    ));
                }
            }
            (RecordKind::GroundReceived, Subject::Attempt(a)) => {
                let Some(j) = jobs.get(&a.job.0) else {
                    if r.outcome != Outcome::Invalid {
                        problems.push(format!(
                            "record {}: ground received job {}, which jobs.json does not list",
                            r.seq, a.job.0
                        ));
                    }
                    continue;
                };
                let on_time = r.time.0 <= j.deadline_us;
                let agrees = match r.outcome {
                    Outcome::Credited => on_time,
                    Outcome::Late => !on_time,
                    _ => true,
                };
                if !agrees {
                    problems.push(format!(
                        "record {}: ground's {} verdict on job {} disagrees with its deadline in jobs.json",
                        r.seq,
                        if on_time { "late" } else { "on-time" },
                        a.job.0
                    ));
                }
            }
            _ => {}
        }
    }
    // What nodes learned of a job is the plan's job.
    for (i, o) in t.observations.iter().enumerate() {
        let Obs::Job { job } = &o.obs else { continue };
        let fits = jobs.get(&job.id.0).is_some_and(|j| {
            j.input_bytes == job.input_bytes
                && j.result_bytes == job.result_bytes
                && j.work == job.work
                && j.deadline_us == job.deadline.0
                && j.value == job.value
        });
        if !fits {
            problems.push(format!(
                "observation {}: job {} as node {} learned it does not match jobs.json",
                i + 1,
                job.id.0,
                o.node
            ));
        }
    }
    // A complete episode releases every job due before its horizon (releases before the start
    // happen at time zero).
    if !t.header.partial {
        for j in &t.jobs {
            if j.release_us.max(0) < t.header.horizon_us && !released.contains(&j.id) {
                problems.push(format!("job {} of jobs.json was never released", j.id));
            }
        }
    }
}

fn check_topology(t: &Trace, problems: &mut Vec<String>) {
    let Some(topo) = &t.topology else { return };
    let mut opened = BTreeSet::new();
    for r in &t.events {
        let (RecordKind::WindowOpened | RecordKind::WindowSkipped, Subject::Link(a, b)) =
            (r.kind, r.subject)
        else {
            continue;
        };
        let wi = r.bytes as usize;
        let w = topo
            .links
            .iter()
            .find(|l| (l.a, l.b) == (a, b) || (l.b, l.a) == (a, b))
            .and_then(|l| l.windows.get(wi));
        let fits = match (r.kind, w) {
            (RecordKind::WindowOpened, Some(w)) => {
                opened.insert((a, b, wi)) && w[0] <= r.time.0 && r.time.0 < w[1]
            }
            // Skipped: zero length, or closed before the instant it would open.
            (_, Some(w)) => w[1] <= r.time.0 || w[0] == w[1],
            (_, None) => false,
        };
        if !fits {
            problems.push(format!(
                "record {}: window {wi} of link {a}-{b} does not match topology.json",
                r.seq
            ));
        }
    }
    // Forecast issues a node received, and the forecasts it was provisioned with, come from the
    // plan topology.json lists.
    for r in &t.events {
        if r.kind != RecordKind::ForecastReceived {
            continue;
        }
        let n = topo
            .forecasts
            .iter()
            .filter(|f| {
                Some(f.node) == r.actor && Some(f.station) == r.peer && f.issued_us == r.time.0
            })
            .count();
        if n as u64 != r.bytes {
            problems.push(format!(
                "record {}: the forecast issue holds {} contacts, topology.json lists {n}",
                r.seq, r.bytes
            ));
        }
    }
    for p in &t.provision {
        for f in &p.knowledge.forecasts {
            let listed = topo.forecasts.iter().any(|x| {
                x.node == p.node
                    && x.station == f.station
                    && x.issued_us == f.issued.0
                    && x.opens_us == f.opens.0
                    && x.closes_us == f.closes.0
                    && x.rate == f.rate
            });
            if !listed {
                problems.push(format!(
                    "node {} is provisioned with a forecast of station {} opening at {} that topology.json does not list",
                    p.node, f.station, f.opens.0
                ));
            }
        }
    }
}
