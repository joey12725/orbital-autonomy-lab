//! An offline feasibility bound for scripted-contact scenarios.
//!
//! **This is a bound, not a policy.** It reads the whole scenario, future included (contact
//! windows, the realized fault schedule, every release), sends no messages and dispatches
//! nothing. It relaxes the problem until it is a few sums and one small maximum flow, so no run
//! of any policy can score above it. A score above it is a scoring or engine bug.
//!
//! Split bound, on the cohort J (island holders, released before the cut end). The bound reads
//! the scenario only, so it takes the scorer's cohort ([`crate::frozen_cohort`]) only when the
//! cut starts at the epoch and no job is released before it: then nothing has moved or
//! finished at the cut start, and J is every island-held job released before the cut end. It
//! refuses any other scenario rather than bound a different cohort.
//!
//! 1. **Compute.** Each island worker can finish at most `floor(units / work)` jobs between the
//!    earliest instant an input could be in its hands and the cut end, where `units` integrates
//!    its speed under the realized throttle and mode faults. A holder's inputs reach a worker
//!    only over a direct link (placement moves inputs one hop), at most as many as the link's
//!    windows can carry in time. The compute bound is the maximum flow from holders to workers.
//! 2. **Return.** Every qualifying result crosses from the island to the outside, and reaches a
//!    ground station, after the earliest possible finish and by the deadline less propagation.
//!    The return bound is the smaller byte capacity of those two cuts, in whole results.
//! 3. The bound is the value of the most valuable `min(|J|, compute, return)` jobs.
//!
//! The on-time bound drops the compute step (any node may compute, at any time) and keeps the
//! two capacity cuts from the earliest possible finish anywhere to the deadline. Relaxations
//! that only loosen the bound: buffers, storage, terminals, acquisition, slots, link-enable,
//! stall and reboot faults, power and thermal shedding, control traffic, competing traffic and
//! the order of results are all ignored.

use oal_contract::{AssetId, Dur, Mode, Time, PPM};
use oal_core::{ContactSource, FaultEffect, NodeKind, Scenario};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The bound for one scenario. Counts are jobs or whole results.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bound {
    pub cohort_jobs: usize,
    pub cohort_value: u64,
    /// Jobs the island can finish inside the cut (maximum flow).
    pub compute_jobs: u64,
    /// Whole results that can leave the island and reach ground by the deadline.
    pub return_results: u64,
    /// Upper bound on the split delivery value.
    pub split_value: u64,
    /// Upper bound on the value of J accepted on time, wherever computed.
    pub on_time_value: u64,
}

impl Bound {
    pub fn split_share(&self) -> f64 {
        share(self.split_value, self.cohort_value)
    }
    pub fn on_time_share(&self) -> f64 {
        share(self.on_time_value, self.cohort_value)
    }
}

fn share(v: u64, of: u64) -> f64 {
    if of == 0 {
        0.0
    } else {
        v as f64 / of as f64
    }
}

/// Bytes one link direction can carry inside `[from, to]`.
fn capacity(sc: &Scenario, a: AssetId, b: AssetId, from: Time, to: Time) -> u128 {
    let Some(l) = sc
        .links
        .iter()
        .find(|l| (l.a == a && l.b == b) || (l.a == b && l.b == a))
    else {
        return 0;
    };
    let dir = if l.a == a { l.ab } else { l.ba };
    let to = to.0 - dir.delay.0;
    let mut us: u128 = 0;
    for w in sc.contacts.windows(a, b) {
        let s = w.start.0.max(from.0);
        let e = w.end.0.min(to);
        if e > s {
            us += (e - s) as u128;
        }
    }
    us * dir.rate as u128 / 1_000_000
}

/// The earliest instant an input of `bytes` sent from `a` at or after `from` could reach `b`.
fn earliest_arrival(sc: &Scenario, a: AssetId, b: AssetId, from: Time, bytes: u64) -> Option<Time> {
    let l = sc
        .links
        .iter()
        .find(|l| (l.a == a && l.b == b) || (l.a == b && l.b == a))?;
    let dir = if l.a == a { l.ab } else { l.ba };
    let tx = Dur::for_bytes(bytes, dir.rate)?;
    sc.contacts
        .windows(a, b)
        .iter()
        .filter(|w| w.end > from)
        .map(|w| w.start.max(from))
        .min()
        .map(|t| t + tx + dir.delay)
}

/// Work units one worker of `node` completes in `[from, to]`, under the realized faults.
fn units(sc: &Scenario, node: AssetId, from: Time, to: Time) -> u128 {
    let Some(spec) = sc.node(node) else { return 0 };
    if to <= from || spec.service.num == 0 {
        return 0;
    }
    // Piecewise-constant scale: (time, fault scale, mode).
    let mut fault_ppm = PPM;
    let mut mode = spec.mode;
    let mut changes: Vec<(Time, usize)> = sc
        .private
        .faults
        .iter()
        .enumerate()
        .filter(|(_, f)| f.node == node)
        .map(|(i, f)| (f.at.max(Time::ZERO), i))
        .collect();
    changes.sort();
    let scale = |fault_ppm: u32, mode: Mode| if mode == Mode::Safe { 0 } else { fault_ppm };
    let mut t = from;
    let mut total: u128 = 0;
    let seg = |a: Time, b: Time, s: u32, total: &mut u128| {
        if b > a {
            *total += (b.0 - a.0) as u128 * spec.service.den as u128 * s as u128;
        }
    };
    for (at, i) in changes {
        if at > t {
            let end = at.min(to);
            seg(t, end, scale(fault_ppm, mode), &mut total);
            t = end;
        }
        match sc.private.faults[i].effect {
            FaultEffect::Throttle { ppm } => fault_ppm = ppm.min(PPM),
            FaultEffect::Mode { mode: m, .. } => mode = m,
            // Stalls and reboots only take work away; ignoring them loosens the bound.
            FaultEffect::LinkEnable { .. }
            | FaultEffect::Stall { .. }
            | FaultEffect::Reboot { .. } => {}
        }
        if t >= to {
            break;
        }
    }
    seg(t, to, scale(fault_ppm, mode), &mut total);
    total / (spec.service.num as u128 * PPM as u128)
}

/// Maximum flow on a small dense graph (Edmonds–Karp). `cap[i][j]` is the capacity of i→j.
fn max_flow(mut cap: Vec<Vec<u128>>, s: usize, t: usize) -> u128 {
    let n = cap.len();
    let mut flow = 0u128;
    loop {
        let mut prev = vec![usize::MAX; n];
        prev[s] = s;
        let mut q = std::collections::VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for v in 0..n {
                if prev[v] == usize::MAX && cap[u][v] > 0 {
                    prev[v] = u;
                    q.push_back(v);
                }
            }
        }
        if prev[t] == usize::MAX {
            return flow;
        }
        let mut aug = u128::MAX;
        let mut v = t;
        while v != s {
            aug = aug.min(cap[prev[v]][v]);
            v = prev[v];
        }
        let mut v = t;
        while v != s {
            let u = prev[v];
            cap[u][v] -= aug;
            cap[v][u] += aug;
            v = u;
        }
        flow += aug;
    }
}

/// Capacity of the two cuts a result must cross: island to outside, and anything to ground,
/// inside `[from, to]`, in bytes. Inputs leaving the island count at `egress_bytes` per job.
fn cuts(sc: &Scenario, island: &BTreeSet<AssetId>, from: Time, to: Time) -> (u128, u128) {
    let kind = |a: AssetId| sc.node(a).map(|n| n.kind);
    let mut egress = 0u128;
    let mut ingress = 0u128;
    for l in &sc.links {
        for (x, y) in [(l.a, l.b), (l.b, l.a)] {
            if island.contains(&x) && !island.contains(&y) {
                egress += capacity(sc, x, y, from, to);
            }
            if kind(y) == Some(NodeKind::Ground) && kind(x) != Some(NodeKind::Ground) {
                ingress += capacity(sc, x, y, from, to);
            }
        }
    }
    (egress, ingress)
}

fn top_values(values: &[u32], k: u64) -> u64 {
    let mut v: Vec<u64> = values.iter().map(|x| *x as u64).collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.iter().take(k as usize).sum()
}

/// The offline feasibility bound of a scripted-contact scenario. Refuses a cut that does not
/// start at the epoch, or a job released before it, where the scorer's cohort depends on what
/// happened before the cut.
pub fn feasibility_bound(sc: &Scenario) -> Result<Bound, String> {
    let s = &sc.scoring;
    if s.cut_start != Time::ZERO {
        return Err(format!(
            "the feasibility bound needs a cut starting at the epoch; this one starts at {:?}",
            s.cut_start
        ));
    }
    if let Some(j) = sc.jobs.iter().find(|j| j.release < Time::ZERO) {
        return Err(format!(
            "the feasibility bound needs every release at or after the epoch; job {:?} is \
             released at {:?}",
            j.id, j.release
        ));
    }
    let island: BTreeSet<AssetId> = s.island.iter().copied().collect();
    let cohort: Vec<_> = sc
        .jobs
        .iter()
        .filter(|j| island.contains(&j.holder) && j.release < s.cut_end)
        .collect();
    let mut b = Bound {
        cohort_jobs: cohort.len(),
        cohort_value: cohort.iter().map(|j| j.value as u64).sum(),
        ..Bound::default()
    };
    if cohort.is_empty() {
        return Ok(b);
    }
    let values: Vec<u32> = cohort.iter().map(|j| j.value).collect();
    let work = cohort.iter().map(|j| j.work).min().unwrap_or(1).max(1) as u128;
    let input = cohort.iter().map(|j| j.input_bytes).min().unwrap_or(0);
    let result = cohort
        .iter()
        .map(|j| j.result_bytes)
        .min()
        .unwrap_or(0)
        .max(1) as u128;
    let deadline = cohort
        .iter()
        .map(|j| j.deadline)
        .max()
        .unwrap_or(Time::ZERO);

    // Holders and their jobs.
    let mut held: BTreeMap<AssetId, (u64, Time)> = BTreeMap::new();
    for j in &cohort {
        let e = held.entry(j.holder).or_insert((0, j.release));
        e.0 += 1;
        e.1 = e.1.min(j.release);
    }
    let holders: Vec<AssetId> = held.keys().copied().collect();
    let workers: Vec<AssetId> = sc
        .nodes
        .iter()
        .filter(|n| island.contains(&n.asset) && n.kind == NodeKind::Compute && n.workers > 0)
        .map(|n| n.asset)
        .collect();

    // Earliest input in hand and the per-worker cap.
    let cut_start = s.cut_start;
    let mut first_finish: Option<Time> = None;
    let mut wcap: Vec<u128> = Vec::new();
    for &w in &workers {
        let spec = sc.node(w).expect("listed");
        let mut start: Option<Time> = held.get(&w).map(|(_, r)| *r);
        for &h in &holders {
            if h == w {
                continue;
            }
            if let Some(t) = earliest_arrival(sc, h, w, held[&h].1, input) {
                start = Some(start.map_or(t, |s| s.min(t)));
            }
        }
        let cap = match start {
            Some(t) => {
                let t = t.max(cut_start);
                let full = Dur(
                    ((work * spec.service.num as u128).div_ceil(spec.service.den as u128)) as i64
                );
                let f = t + full;
                first_finish = Some(first_finish.map_or(f, |x| x.min(f)));
                units(sc, w, t, s.cut_end) / work * spec.workers as u128
            }
            None => 0,
        };
        wcap.push(cap);
    }

    // Maximum flow: source → holders → workers → sink.
    let (nh, nw) = (holders.len(), workers.len());
    let n = 2 + nh + nw;
    let (src, sink) = (0, n - 1);
    let mut cap = vec![vec![0u128; n]; n];
    for (i, h) in holders.iter().enumerate() {
        cap[src][1 + i] = held[h].0 as u128;
        for (k, w) in workers.iter().enumerate() {
            // A local worker, or inputs of no size, moves without using a link.
            cap[1 + i][1 + nh + k] = if h == w || input == 0 {
                u128::MAX / 4
            } else {
                capacity(sc, *h, *w, held[h].1, s.cut_end) / input as u128
            };
        }
    }
    for (k, c) in wcap.iter().enumerate() {
        cap[1 + nh + k][sink] = *c;
    }
    b.compute_jobs = max_flow(cap, src, sink).min(cohort.len() as u128) as u64;

    // Return cuts from the earliest possible finish to the deadline.
    if let Some(t0) = first_finish {
        let (egress, ingress) = cuts(sc, &island, t0, deadline);
        b.return_results = (egress.min(ingress) / result) as u64;
    }
    let split_jobs = (cohort.len() as u64)
        .min(b.compute_jobs)
        .min(b.return_results);
    b.split_value = top_values(&values, split_jobs);

    // On time, computed anywhere.
    let earliest_release = cohort.iter().map(|j| j.release).min().unwrap_or(Time::ZERO);
    let fastest = sc
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Compute && n.workers > 0 && n.service.den > 0)
        .map(|n| Dur(((work * n.service.num as u128) / n.service.den as u128) as i64))
        .min();
    if let Some(f) = fastest {
        let t0 = earliest_release + f;
        let (egress, ingress) = cuts(sc, &island, t0, deadline);
        let per_job_out = (input as u128).min(result).max(1);
        let ontime = (ingress / result).min(egress / per_job_out);
        b.on_time_value = top_values(&values, (cohort.len() as u128).min(ontime) as u64);
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_flow_on_a_small_graph() {
        // s → a (3), s → b (2), a → t (2), b → t (3), a → b (1).
        let mut c = vec![vec![0u128; 4]; 4];
        c[0][1] = 3;
        c[0][2] = 2;
        c[1][3] = 2;
        c[2][3] = 3;
        c[1][2] = 1;
        assert_eq!(max_flow(c, 0, 3), 5);
    }

    #[test]
    fn top_values_take_the_largest() {
        assert_eq!(top_values(&[1, 5, 3], 2), 8);
        assert_eq!(top_values(&[1, 5, 3], 9), 9);
        assert_eq!(top_values(&[], 2), 0);
    }
}
