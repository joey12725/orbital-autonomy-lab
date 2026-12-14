//! Invariant 5 helpers: run a scenario while recording every decision, project a finished run
//! onto a node set, and check the preconditions that make a parent causally disjoint from the
//! roles embedded in it.
//!
//! The run digest chains every record, so a parent and the roles alone cannot have equal run
//! digests. What must match is the projection:
//!
//! - **E1, decisions**: per node in the set, time, node-local sequence, the canonical bytes of the
//!   local record (its menu included) and the choice. Applied or fallback is in E2.
//! - **E2, projected ledger**: records whose actor or peer is in the set, whose link subject
//!   touches it, or whose message sender is in it, in ledger order, with `seq` and `cause`
//!   rewritten to projected indices (`u64::MAX` for a cause outside the projection), chained
//!   with BLAKE3. `round` stays in: the kernel derives it from causal ancestry.
//! - **E3, outcomes**: credits of the set's jobs, the split scores, completions by role within
//!   the set, and energy used per node.

use oal_contract::{canonical_bytes, AssetId, Choice, Policy, Time};
use oal_core::{
    Capture, ContactSource, Credit, Digest, Engine, EngineError, JobId, NodeKind, Record,
    RecordKind, Scenario, Subject,
};
use std::collections::{BTreeMap, BTreeSet};

/// One decision as a node saw and answered it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionLine {
    pub time: Time,
    pub node: AssetId,
    pub seq: u32,
    pub record: Vec<u8>,
    pub choice: Choice,
}

/// A finished run and every decision it made.
pub struct Spied {
    pub engine: Engine,
    pub decisions: Vec<DecisionLine>,
}

/// Runs to the end with one named rule policy per node (one instance each), recording every
/// request and choice. `contacts` overrides the scenario's scripted windows when given.
pub fn run_spied(
    sc: &Scenario,
    contacts: Option<&dyn ContactSource>,
    policy: &str,
    seed: u64,
) -> Result<Spied, EngineError> {
    let mut e = match contacts {
        Some(c) => Engine::with_contacts(sc, c, seed, Capture::Off)?,
        None => Engine::new(sc, seed, Capture::Off)?,
    };
    let mut policies: BTreeMap<AssetId, Box<dyn Policy>> = BTreeMap::new();
    let mut decisions = Vec::new();
    loop {
        match e.advance()? {
            oal_core::Boundary::Terminal => break,
            oal_core::Boundary::Decisions(reqs) => {
                let mut out = Vec::with_capacity(reqs.len());
                for r in &reqs {
                    let p = policies
                        .entry(r.key.node)
                        .or_insert_with(|| oal_policy::by_name(policy).expect("known policy"));
                    let c = p.decide(&r.record);
                    decisions.push(DecisionLine {
                        time: e.now(),
                        node: r.key.node,
                        seq: r.key.seq,
                        record: canonical_bytes(&r.record),
                        choice: c,
                    });
                    out.push((r.key, c));
                }
                e.submit(&out)?;
            }
        }
    }
    Ok(Spied {
        engine: e,
        decisions,
    })
}

/// E1: the decisions of nodes in `set`, grouped by node, in order.
pub fn decisions_of(
    lines: &[DecisionLine],
    set: &BTreeSet<AssetId>,
) -> BTreeMap<AssetId, Vec<DecisionLine>> {
    let mut m: BTreeMap<AssetId, Vec<DecisionLine>> = BTreeMap::new();
    for l in lines.iter().filter(|l| set.contains(&l.node)) {
        m.entry(l.node).or_default().push(l.clone());
    }
    m
}

/// Whether a record belongs to the projection onto `set`.
pub fn touches(r: &Record, set: &BTreeSet<AssetId>) -> bool {
    let in_set = |a: Option<AssetId>| a.is_some_and(|a| set.contains(&a));
    in_set(r.actor)
        || in_set(r.peer)
        || match r.subject {
            Subject::Link(a, b) => set.contains(&a) || set.contains(&b),
            Subject::Message { sender, .. } => set.contains(&sender),
            _ => false,
        }
}

/// E2: the projected ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    /// Projected records with `seq` and `cause` rewritten.
    pub records: Vec<Record>,
    pub digest: Digest,
}

/// Projects a finished run onto `set`.
pub fn projected_view(e: &Engine, set: &BTreeSet<AssetId>) -> Projection {
    let mut index: BTreeMap<u64, u64> = BTreeMap::new();
    let mut records = Vec::new();
    for r in e.ledger().records() {
        if matches!(r.kind, RecordKind::EpisodeStart | RecordKind::EpisodeEnd) || !touches(r, set) {
            continue;
        }
        let mut p = r.clone();
        p.seq = records.len() as u64;
        index.insert(r.seq, p.seq);
        p.cause = r.cause.map(|c| index.get(&c).copied().unwrap_or(u64::MAX));
        records.push(p);
    }
    let mut head = [0u8; 32];
    for r in &records {
        let mut h = blake3::Hasher::new();
        h.update(&head);
        h.update(&r.canonical());
        head = *h.finalize().as_bytes();
    }
    Projection {
        records,
        digest: Digest(head),
    }
}

/// The first difference between two projections, for a failure message.
pub fn first_difference(a: &Projection, b: &Projection) -> Option<String> {
    for (i, (x, y)) in a.records.iter().zip(&b.records).enumerate() {
        if x != y {
            return Some(format!("record {i} differs:\n  {x:?}\n  {y:?}"));
        }
    }
    (a.records.len() != b.records.len()).then(|| {
        format!(
            "lengths differ: {} and {}; next: {:?} / {:?}",
            a.records.len(),
            b.records.len(),
            a.records.get(b.records.len()),
            b.records.get(a.records.len())
        )
    })
}

/// E3: outcomes restricted to `set`.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcomes {
    pub credits: Vec<Credit>,
    pub cohort_jobs: usize,
    pub split_delivered: usize,
    pub split_share: f64,
    pub on_time_cohort: usize,
    pub finished_by_role: BTreeMap<String, usize>,
    pub energy_used_uj: BTreeMap<AssetId, Option<u64>>,
}

pub fn outcomes(e: &Engine, set: &BTreeSet<AssetId>) -> Outcomes {
    let sc = e.scenario();
    let held: BTreeSet<JobId> = sc
        .jobs
        .iter()
        .filter(|j| set.contains(&j.holder))
        .map(|j| j.id)
        .collect();
    let roles: BTreeSet<String> = sc
        .nodes
        .iter()
        .filter(|n| set.contains(&n.asset))
        .map(|n| n.role.clone())
        .collect();
    let s = oal_eval::summarize(e);
    Outcomes {
        credits: e
            .credits()
            .filter(|c| held.contains(&c.job))
            .cloned()
            .collect(),
        cohort_jobs: s.cohort_jobs,
        split_delivered: s.split_delivered,
        split_share: s.split_share,
        on_time_cohort: s.on_time_cohort,
        finished_by_role: s
            .finished_by_role
            .into_iter()
            .filter(|(r, _)| roles.contains(r))
            .collect(),
        energy_used_uj: set.iter().map(|a| (*a, e.energy_used_uj(*a))).collect(),
    }
}

/// N1 to N4 on a parent's ledger: no window, terminal or link-up on a link between the set and
/// an outside satellite (N1), no message across that boundary (N2), no terminal contention on
/// a link touching the set (N3), no station storage overflow (N4). Returns the violations.
pub fn disjointness_violations(e: &Engine, set: &BTreeSet<AssetId>) -> Vec<String> {
    let sat_outside = |a: AssetId| !a.is_external() && !set.contains(&a);
    let crosses = |a: AssetId, b: AssetId| {
        (set.contains(&a) && sat_outside(b)) || (set.contains(&b) && sat_outside(a))
    };
    let mut v = Vec::new();
    for r in e.ledger().records() {
        match (r.kind, r.subject) {
            (
                RecordKind::WindowOpened | RecordKind::TerminalsAllocated | RecordKind::LinkUp,
                Subject::Link(a, b),
            ) if crosses(a, b) => v.push(format!("N1: {:?} on {a}-{b} at {}", r.kind, r.time)),
            (RecordKind::MsgQueued | RecordKind::MsgDelivered, Subject::Message { sender, .. }) => {
                let ends: Vec<AssetId> = [r.actor, r.peer, Some(sender)]
                    .into_iter()
                    .flatten()
                    .collect();
                let has_in = ends.iter().any(|a| set.contains(a));
                let has_out = ends.iter().any(|a| sat_outside(*a));
                if has_in && has_out {
                    v.push(format!("N2: {:?} from {sender} at {}", r.kind, r.time));
                }
            }
            (RecordKind::TerminalsBusy, Subject::Link(a, b))
                if set.contains(&a) || set.contains(&b) =>
            {
                v.push(format!("N3: terminals busy on {a}-{b} at {}", r.time))
            }
            (RecordKind::StorageOverflow, _) if r.actor.is_some_and(|a| a.is_external()) => v.push(
                format!("N4: storage overflow at {:?} at {}", r.actor, r.time),
            ),
            _ => {}
        }
    }
    v
}

/// Terminal holding intervals per link, from allocation to release or window close.
fn holdings(e: &Engine) -> Vec<(AssetId, AssetId, Time, Time)> {
    let mut open: BTreeMap<(AssetId, AssetId), Time> = BTreeMap::new();
    let mut out = Vec::new();
    for r in e.ledger().records() {
        if let Subject::Link(a, b) = r.subject {
            match r.kind {
                RecordKind::TerminalsAllocated => {
                    open.insert((a, b), r.time);
                }
                RecordKind::TerminalsReleased => {
                    if let Some(t) = open.remove(&(a, b)) {
                        out.push((a, b, t, r.time));
                    }
                }
                _ => {}
            }
        }
    }
    let end = e.scenario().horizon;
    out.extend(open.into_iter().map(|((a, b), t)| (a, b, t, end)));
    out
}

/// V1 to V3: the parent really shares stations and instants with the set. Returns which hold.
pub fn non_vacuity(e: &Engine, set: &BTreeSet<AssetId>) -> (bool, bool, bool) {
    let station_of = |a: AssetId, b: AssetId| {
        if b.is_external() {
            Some((b, a))
        } else if a.is_external() {
            Some((a, b))
        } else {
            None
        }
    };
    let h = holdings(e);
    let mut v1 = false;
    for (a, b, s, t) in &h {
        let Some((st, sat)) = station_of(*a, *b) else {
            continue;
        };
        if !set.contains(&sat) {
            continue;
        }
        v1 |= h.iter().any(|(a2, b2, s2, t2)| {
            station_of(*a2, *b2)
                .is_some_and(|(st2, sat2)| st2 == st && !set.contains(&sat2) && s2 < t && s < t2)
        });
    }
    let mut inside: BTreeSet<Time> = BTreeSet::new();
    let mut outside: BTreeSet<Time> = BTreeSet::new();
    for r in e.ledger().records() {
        if matches!(r.kind, RecordKind::EpisodeStart | RecordKind::EpisodeEnd) {
            continue;
        }
        if touches(r, set) {
            inside.insert(r.time);
        } else {
            outside.insert(r.time);
        }
    }
    let v2 = inside.intersection(&outside).next().is_some();
    let sc = e.scenario();
    let holder: BTreeMap<JobId, AssetId> = sc.jobs.iter().map(|j| (j.id, j.holder)).collect();
    let mut inside_st = BTreeSet::new();
    let mut outside_st = BTreeSet::new();
    for c in e.credits() {
        if holder.get(&c.job).is_some_and(|h| set.contains(h)) {
            inside_st.insert(c.station);
        } else {
            outside_st.insert(c.station);
        }
    }
    let v3 = inside_st.intersection(&outside_st).next().is_some();
    (v1, v2, v3)
}

/// The set's satellites and every ground station of a scenario.
pub fn with_stations(sc: &Scenario, set: &BTreeSet<AssetId>) -> BTreeSet<AssetId> {
    sc.nodes
        .iter()
        .filter(|n| set.contains(&n.asset) || n.kind == NodeKind::Ground)
        .map(|n| n.asset)
        .collect()
}

/// G12a: the alone run's inputs equal the projection of the parent's onto the set: node specs
/// of the set and the stations, links touching the set with their windows, the set's
/// forecasts, jobs and illumination, scoring and the run parameters. Returns the differences.
pub fn input_differences(
    parent: &Scenario,
    alone: &Scenario,
    set: &BTreeSet<AssetId>,
) -> Vec<String> {
    let mut d = Vec::new();
    let keep = with_stations(parent, set);
    if keep != with_stations(alone, set) {
        d.push("the set or the stations differ".into());
    }
    // Stubs and ghosts are boundary stand-ins: a ghost holds one terminal by design.
    for n in alone.nodes.iter().filter(|n| keep.contains(&n.asset)) {
        match parent.node(n.asset) {
            Some(p) if p == n => {}
            Some(_) => d.push(format!("node {} differs", n.asset)),
            None => d.push(format!("node {} is not in the parent", n.asset)),
        }
    }
    let touching = |sc: &Scenario| -> BTreeMap<(AssetId, AssetId), _> {
        sc.links
            .iter()
            .filter(|l| set.contains(&l.a) || set.contains(&l.b))
            .map(|l| ((l.a, l.b), (l.clone(), sc.contacts.windows(l.a, l.b))))
            .collect()
    };
    if touching(parent) != touching(alone) {
        d.push("links touching the set differ".into());
    }
    let fc = |sc: &Scenario| -> Vec<_> {
        sc.forecasts
            .iter()
            .filter(|f| set.contains(&f.node))
            .cloned()
            .collect()
    };
    if fc(parent) != fc(alone) {
        d.push("forecasts differ".into());
    }
    let jobs = |sc: &Scenario| -> Vec<_> {
        sc.jobs
            .iter()
            .filter(|j| set.contains(&j.holder))
            .cloned()
            .collect()
    };
    if jobs(parent) != jobs(alone) {
        d.push("jobs held by the set differ".into());
    }
    if parent.scoring != alone.scoring {
        d.push("scoring differs".into());
    }
    let en = |sc: &Scenario| -> Vec<_> {
        sc.energy
            .illumination
            .iter()
            .filter(|s| set.contains(&s.node))
            .cloned()
            .collect()
    };
    if en(parent) != en(alone) {
        d.push("illumination differs".into());
    }
    for (what, eq) in [
        ("protocol", parent.protocol == alone.protocol),
        ("decision", parent.decision == alone.decision),
        ("treatments", parent.treatments == alone.treatments),
        ("limits", parent.limits == alone.limits),
        ("horizon", parent.horizon == alone.horizon),
    ] {
        if !eq {
            d.push(format!("{what} differs"));
        }
    }
    d
}
