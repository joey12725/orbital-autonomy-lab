//! Nested placement search by forks, for an exploratory development screen (outside the
//! registered analyses of OAL-CPU-01; `python/oal/explore/placement.py` drives it).
//!
//! A policy of depth `d` over a controlled-all episode:
//!
//! - depth 0 is the rule (R*) on every row;
//! - depth `d >= 1` decides the rows of a barrier in row order (node, then sequence). A row is
//!   *eligible* when its node is one of the listed assets (the island nodes of role D, E or F)
//!   and its menu has at least two valid entries; every other row takes the rule's choice. Each
//!   candidate of an eligible row is valued by one continuation per salt of the block: a copy of
//!   the engine, **re-keyed with that salt before it advances**, with the rows already decided at
//!   this barrier kept fixed, the candidate applied, the later rows of the barrier and everything
//!   after decided by the depth `d - 1` policy with the same block, to the end of the episode.
//!   The candidate's value is its mean split share over the block. A candidate with a hard
//!   violation in any of its continuations is unsafe and excluded; among the safe ones the best
//!   mean wins, a tie within [`TIE`] keeps the rule's choice, then the lowest menu index. When no
//!   candidate is safe the row records an empty safe menu (a failed screen) and takes the rule's
//!   choice.
//!
//! Depth 1 is one-step lookahead with R* finishing the episode. Depth 2 values each candidate
//! by a continuation that itself plans every later eligible row by one-step lookahead, with R*
//! beyond each inner choice.
//!
//! Every fork re-keys its future with a salt of the block before it advances, so nothing here
//! reads the future of the engine it was given: the values for one state are the same whatever
//! salt that state carries ([`Planner::new`] refuses salt 0, the realized future). The engine
//! handed to [`Planner::plan_row`] is never modified.

use crate::{BatchError, ABSTAIN};
use oal_contract::{AssetId, Choice, DecisionKey, DecisionRequest};
use oal_core::kernel::ExogenousDraw;
use oal_core::{Boundary, Engine};
use std::collections::{BTreeMap, BTreeSet};

/// Two means closer than this are tied.
pub const TIE: f64 = 1e-9;

/// Choices already made at the current barrier, by (node, node-local sequence).
pub type Fixed = BTreeMap<(AssetId, u32), i16>;

/// Counts of one planning call, every level included.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanStats {
    /// Continuations run to the end of the episode under the rule alone (the leaves).
    pub rule_rollouts: u64,
    /// Continuations at every level, leaves included.
    pub continuations: u64,
    /// Eligible rows decided inside continuations (depth >= 2 only).
    pub inner_decisions: u64,
    /// Inner decisions that left the rule's choice.
    pub inner_changed: u64,
    /// Candidates excluded as unsafe inside continuations.
    pub inner_unsafe: u64,
    /// Inner decisions whose every candidate was unsafe.
    pub inner_empty_safe: u64,
    /// Hard violations at the end of continuations, every level.
    pub hard_violation_forks: u64,
    /// Rollouts under the rule not run because the continuation they belong to was on the
    /// rule's own path, which is that rollout (every level).
    pub shadowed: u64,
    /// Continuations not run because a run under another salt of the block made only draws
    /// that fall the same way under this salt (every level; each stands for its whole subtree,
    /// which the other counts include).
    pub reused: u64,
    /// Re-keys by salt.
    pub reseeds: BTreeMap<u64, u64>,
}

impl PlanStats {
    /// The counts of a continuation re-keyed with `from`, for the same continuation re-keyed
    /// with `to`.
    fn relabel_top(&mut self, from: u64, to: u64) {
        if let Some(n) = self.reseeds.get_mut(&from) {
            *n -= 1;
            if *n == 0 {
                self.reseeds.remove(&from);
            }
        }
        *self.reseeds.entry(to).or_default() += 1;
    }

    fn add(&mut self, o: &PlanStats) {
        self.rule_rollouts += o.rule_rollouts;
        self.continuations += o.continuations;
        self.inner_decisions += o.inner_decisions;
        self.inner_changed += o.inner_changed;
        self.inner_unsafe += o.inner_unsafe;
        self.inner_empty_safe += o.inner_empty_safe;
        self.hard_violation_forks += o.hard_violation_forks;
        self.reused += o.reused;
        self.shadowed += o.shadowed;
        for (s, n) in &o.reseeds {
            *self.reseeds.entry(*s).or_default() += n;
        }
    }
}

/// The end of one continuation.
#[derive(Clone, Debug, PartialEq)]
pub struct Leaf {
    pub split_share: f64,
    pub hard_violations: u64,
    /// Ledger chain head, lowercase hex.
    pub digest: String,
}

/// One planned row: every candidate's value and the choice.
#[derive(Clone, Debug, PartialEq)]
pub struct RowPlan {
    /// Menu indices valued, in order: the valid entries, preceded by the rule's choice when that
    /// is an abstention.
    pub candidates: Vec<i16>,
    /// The rule's choice on this row.
    pub rule: i16,
    /// `leaves[c][s]`: candidate `c`'s continuation under the `s`-th salt of the block.
    pub leaves: Vec<Vec<Leaf>>,
    pub means: Vec<f64>,
    pub unsafe_: Vec<bool>,
    /// The chosen menu index. The rule's choice when `empty_safe`.
    pub pick: i16,
    /// No candidate was safe.
    pub empty_safe: bool,
}

/// The choice among `candidates` (see the module documentation). `None` when no candidate is
/// safe.
pub fn pick(candidates: &[i16], means: &[f64], unsafe_: &[bool], rule: i16) -> Option<i16> {
    let safe: Vec<(i16, f64)> = candidates
        .iter()
        .zip(means)
        .zip(unsafe_)
        .filter(|(_, &u)| !u)
        .map(|((&c, &m), _)| (c, m))
        .collect();
    let top = safe
        .iter()
        .map(|&(_, m)| m)
        .fold(f64::NEG_INFINITY, f64::max);
    let best: Vec<i16> = safe
        .iter()
        .filter(|&&(_, m)| m >= top - TIE)
        .map(|&(c, _)| c)
        .collect();
    if best.is_empty() {
        None
    } else if best.contains(&rule) {
        Some(rule)
    } else {
        best.iter().copied().min()
    }
}

/// Indices into `e.pending()` in row order (node, then sequence), as a batch exposes them.
pub fn row_order(e: &Engine) -> Vec<usize> {
    let p = e.pending();
    let mut rows: Vec<usize> = (0..p.len()).collect();
    rows.sort_by_key(|&i| (p[i].key.node, p[i].key.seq));
    rows
}

fn key_of(r: &DecisionRequest) -> (AssetId, u32) {
    (r.key.node, r.key.seq)
}

/// The rule's own continuation inside a depth >= 1 continuation re-keyed with `salt`: the
/// rollout under the rule from the last barrier at which the continuation was on the rule's
/// path, with its draws. While every choice the continuation applies is the rule's, its state at
/// each later barrier is that rollout's state there (same state, same choices, same salt), so
/// the fork of the rule's choice under `salt`, with every earlier row of the barrier at the
/// rule's choice, is that same rollout and ends in the same leaf.
struct Shadow {
    salt: u64,
    run: Option<(Leaf, Vec<ExogenousDraw>)>,
}

/// One candidate's continuations, one per salt of the block, and what they cost.
struct Valued {
    leaves: Vec<Leaf>,
    stats: PlanStats,
    /// The run of `shadow_salt` when it was executed here, for the shadow.
    executed_shadow: Option<(Leaf, Vec<ExogenousDraw>)>,
}

/// Plans rows of one block at one depth.
pub struct Planner {
    rule: String,
    salts: Vec<u64>,
    eligible: BTreeSet<AssetId>,
    /// Let a continuation stand for another that provably ends in the same leaf: a run under
    /// another salt whose draws all fall the same way, or the rule's own path (on by default;
    /// off only to check that nothing changes).
    pub reuse: bool,
    pub stats: PlanStats,
    shadow: Option<Shadow>,
}

impl Planner {
    /// Refuses an unknown rule, an empty block, a repeated salt and salt 0, the realized future.
    pub fn new(
        rule: &str,
        salts: &[u64],
        eligible: BTreeSet<AssetId>,
    ) -> Result<Planner, BatchError> {
        if oal_policy::by_name(rule).is_none() {
            return Err(BatchError::Invalid(format!(
                "unknown rule policy `{rule}`; known: {:?}",
                oal_policy::NAMES
            )));
        }
        if salts.is_empty() {
            return Err(BatchError::Invalid(
                "a salt block needs at least one salt".into(),
            ));
        }
        if salts.contains(&0) {
            return Err(BatchError::Invalid(
                "salt 0 is the realized future and never plans".into(),
            ));
        }
        let distinct: BTreeSet<u64> = salts.iter().copied().collect();
        if distinct.len() != salts.len() {
            return Err(BatchError::Invalid(format!("repeated salt in {salts:?}")));
        }
        Ok(Planner {
            rule: rule.to_string(),
            salts: salts.to_vec(),
            eligible,
            reuse: true,
            stats: PlanStats::default(),
            shadow: None,
        })
    }

    fn fork(&self) -> Planner {
        Planner {
            rule: self.rule.clone(),
            salts: self.salts.clone(),
            eligible: self.eligible.clone(),
            reuse: self.reuse,
            stats: PlanStats::default(),
            shadow: None,
        }
    }

    fn rule_choice(&self, r: &DecisionRequest) -> i16 {
        let mut p = oal_policy::by_name(&self.rule).expect("checked in new");
        p.decide(&r.record).candidate.map_or(ABSTAIN, i16::from)
    }

    fn eligible(&self, r: &DecisionRequest) -> bool {
        self.eligible.contains(&r.key.node) && crate::layout::valid_count(r) >= 2
    }

    /// Values every candidate of row `row` (an index in [`row_order`]) of `e`'s current barrier
    /// with continuations of depth `depth - 1`, the rows in `fixed` kept, and picks. `depth`
    /// must be at least 1 and the row eligible. With `parallel`, candidates are valued in
    /// parallel on the current rayon pool; the result does not depend on it.
    pub fn plan_row(
        &mut self,
        e: &Engine,
        row: usize,
        fixed: &Fixed,
        depth: u8,
        parallel: bool,
    ) -> Result<RowPlan, String> {
        self.plan_row_on(e, row, fixed, depth, parallel, false)
    }

    /// [`Planner::plan_row`]; `on_path` says every earlier row of this barrier is decided as
    /// the rule decides it, so the shadow (inside a continuation) may stand for the rule's fork.
    fn plan_row_on(
        &mut self,
        e: &Engine,
        row: usize,
        fixed: &Fixed,
        depth: u8,
        parallel: bool,
        on_path: bool,
    ) -> Result<RowPlan, String> {
        use rayon::prelude::*;
        if depth == 0 {
            return Err("planning needs depth >= 1".into());
        }
        let order = row_order(e);
        let &i = order
            .get(row)
            .ok_or_else(|| format!("row {row} is out of range 0..{}", order.len()))?;
        let r = &e.pending()[i];
        if !self.eligible(r) {
            return Err(format!(
                "row {row} (node {}, seq {}) is not eligible",
                r.key.node.0, r.key.seq
            ));
        }
        let rule = self.rule_choice(r);
        let n = crate::layout::valid_count(r) as i16;
        let mut candidates: Vec<i16> = Vec::with_capacity(n as usize + 1);
        if rule == ABSTAIN {
            candidates.push(ABSTAIN);
        }
        candidates.extend(0..n);
        let key = key_of(r);
        // The shadow applies to the rule's candidate, under the continuation's own salt, at
        // depth 1 (its forks run the rule to the end), on the rule's path.
        let use_shadow = self.reuse && on_path && depth == 1;
        let shadow_salt = self.shadow.as_ref().filter(|_| use_shadow).map(|s| s.salt);
        let preset = shadow_salt.and_then(|_| self.shadow.as_ref().and_then(|s| s.run.clone()));
        let template = self.fork();
        let salts = self.salts.clone();
        let run = |(c, f): (usize, Engine)| -> Result<Valued, String> {
            let mut fx = fixed.clone();
            fx.insert(key, candidates[c]);
            let mine = candidates[c] == rule;
            template.value(
                f,
                &fx,
                &salts,
                depth - 1,
                if mine { shadow_salt } else { None },
                if mine { preset.clone() } else { None },
            )
        };
        // An engine is Send but not Sync: each candidate gets its own copy (a clone shares the
        // sealed ledger chunks, so it costs about the same at any ledger length).
        let out: Vec<Result<Valued, String>> = if parallel {
            let owned: Vec<(usize, Engine)> =
                (0..candidates.len()).map(|c| (c, e.clone())).collect();
            owned.into_par_iter().map(run).collect()
        } else {
            (0..candidates.len()).map(|c| run((c, e.clone()))).collect()
        };
        let k = self.salts.len();
        let mut leaves: Vec<Vec<Leaf>> = Vec::with_capacity(candidates.len());
        for o in out {
            let v = o?;
            self.stats.add(&v.stats);
            if let (Some(run), Some(sh)) = (v.executed_shadow, self.shadow.as_mut()) {
                sh.run = Some(run);
            }
            leaves.push(v.leaves);
        }
        let means: Vec<f64> = leaves
            .iter()
            .map(|v| v.iter().map(|l| l.split_share).sum::<f64>() / k as f64)
            .collect();
        let unsafe_: Vec<bool> = leaves
            .iter()
            .map(|v| v.iter().any(|l| l.hard_violations > 0))
            .collect();
        let chosen = pick(&candidates, &means, &unsafe_, rule);
        Ok(RowPlan {
            pick: chosen.unwrap_or(rule),
            empty_safe: chosen.is_none(),
            candidates,
            rule,
            leaves,
            means,
            unsafe_,
        })
    }

    /// One candidate (already in `fixed`) valued under each salt by a depth `depth`
    /// continuation of `f`. A salt is not run when a continuation that provably ends in the
    /// same leaf is at hand: `preset` (the shadow) for `shadow_salt`, or a run under an earlier
    /// salt whose draws all fall the same way under this one (the salt reaches a run only
    /// through its draws, `Engine::draws_agree`).
    fn value(
        &self,
        f: Engine,
        fixed: &Fixed,
        salts: &[u64],
        depth: u8,
        shadow_salt: Option<u64>,
        preset: Option<(Leaf, Vec<ExogenousDraw>)>,
    ) -> Result<Valued, String> {
        let mut done: Vec<(u64, Leaf, PlanStats, Vec<ExogenousDraw>)> = Vec::new();
        let mut leaves = Vec::with_capacity(salts.len());
        let mut stats = PlanStats::default();
        let mut executed_shadow = None;
        for &s in salts {
            let shadowed = if shadow_salt == Some(s) {
                preset.clone()
            } else {
                None
            };
            let (leaf, st) = if let Some((leaf, draws)) = shadowed {
                // Depth 0 here: one rollout under the rule, not run.
                let mut st = PlanStats {
                    rule_rollouts: 1,
                    continuations: 1,
                    shadowed: 1,
                    hard_violation_forks: leaf.hard_violations,
                    ..PlanStats::default()
                };
                st.reseeds.insert(s, 1);
                done.push((s, leaf.clone(), st.clone(), draws));
                (leaf, st)
            } else if let Some((s0, leaf, st, _)) =
                done.iter().find(|d| self.reuse && f.draws_agree(&d.3, s))
            {
                // The same path with the same draw outcomes: the earlier run's leaf and draws
                // are this salt's, so they may also serve as the shadow.
                if shadow_salt == Some(s) {
                    let d = done.iter().find(|d| d.0 == *s0).expect("found above");
                    executed_shadow = Some((leaf.clone(), d.3.clone()));
                }
                let mut st = st.clone();
                st.relabel_top(*s0, s);
                st.reused += 1;
                st.shadowed = 0;
                (leaf.clone(), st)
            } else {
                let mut p = self.fork();
                let (leaf, draws) = p.continuation(f.clone(), s, fixed, depth)?;
                if shadow_salt == Some(s) {
                    executed_shadow = Some((leaf.clone(), draws.clone()));
                }
                done.push((s, leaf.clone(), p.stats.clone(), draws));
                (leaf, p.stats)
            };
            stats.add(&st);
            leaves.push(leaf);
        }
        Ok(Valued {
            leaves,
            stats,
            executed_shadow,
        })
    }

    /// One choice per row of `e`'s current barrier, in row order, by the depth `depth` policy,
    /// with the rows in `fixed` kept.
    fn barrier_choices(
        &mut self,
        e: &Engine,
        fixed: &Fixed,
        depth: u8,
    ) -> Result<Vec<i16>, String> {
        let order = row_order(e);
        let pending = e.pending();
        let mut decided = fixed.clone();
        let mut out = Vec::with_capacity(order.len());
        // Every row so far takes the rule's choice.
        let mut on_path = true;
        for (row, &i) in order.iter().enumerate() {
            let r = &pending[i];
            let key = key_of(r);
            let rule = self.rule_choice(r);
            let choice = if let Some(&c) = fixed.get(&key) {
                c
            } else if depth == 0 || !self.eligible(r) {
                rule
            } else {
                let plan = self.plan_row_on(e, row, &decided, depth, false, on_path)?;
                self.stats.inner_decisions += 1;
                self.stats.inner_changed += u64::from(plan.pick != plan.rule);
                self.stats.inner_unsafe += plan.unsafe_.iter().filter(|&&u| u).count() as u64;
                self.stats.inner_empty_safe += u64::from(plan.empty_safe);
                decided.insert(key, plan.pick);
                plan.pick
            };
            on_path &= choice == rule;
            out.push(choice);
        }
        // Off the rule's path the shadow no longer describes this continuation.
        if !on_path {
            if let Some(sh) = self.shadow.as_mut() {
                sh.run = None;
            }
        }
        Ok(out)
    }

    /// `f` (a copy) re-keyed with `salt`, its current barrier decided with `fixed` kept and the
    /// depth `depth` policy elsewhere, then run by that policy to the end. Returns the leaf and
    /// every exogenous draw the continuation itself made.
    fn continuation(
        &mut self,
        mut f: Engine,
        salt: u64,
        fixed: &Fixed,
        depth: u8,
    ) -> Result<(Leaf, Vec<ExogenousDraw>), String> {
        f.reseed_future(salt);
        f.log_draws(true);
        let mut draws = Vec::new();
        *self.stats.reseeds.entry(salt).or_default() += 1;
        self.stats.continuations += 1;
        if depth == 0 {
            self.stats.rule_rollouts += 1;
        }
        let outer = self.shadow.replace(Shadow { salt, run: None });
        let mut first = Some(fixed);
        let empty = Fixed::new();
        let result = loop {
            if !f.pending().is_empty() {
                let choices = match self.barrier_choices(&f, first.unwrap_or(&empty), depth) {
                    Ok(c) => c,
                    Err(m) => break Err(m),
                };
                first = None;
                if let Err(m) = submit(&mut f, &choices) {
                    break Err(m);
                }
            }
            let b = match f.advance() {
                Ok(b) => b,
                Err(x) => break Err(x.to_string()),
            };
            // Taken at every barrier, so a copy made for planning starts with an empty log.
            draws.extend(f.take_draws());
            if matches!(b, Boundary::Terminal) {
                break Ok(());
            }
        };
        self.shadow = outer;
        result?;
        let s = oal_eval::summarize(&f);
        let hard = u64::from(f.check_invariants().is_err());
        self.stats.hard_violation_forks += hard;
        Ok((
            Leaf {
                split_share: s.split_share,
                hard_violations: hard,
                digest: s.digest,
            },
            draws,
        ))
    }
}

/// Submits one choice per row of the current barrier, in row order, as a batch step does.
fn submit(e: &mut Engine, choices: &[i16]) -> Result<(), String> {
    let order = row_order(e);
    let pending = e.pending();
    if choices.len() != order.len() {
        return Err(format!(
            "{} choices for {} rows",
            choices.len(),
            order.len()
        ));
    }
    let responses: Vec<(DecisionKey, Choice)> = order
        .iter()
        .zip(choices)
        .map(|(&i, &c)| {
            let choice = if c < 0 {
                Choice::abstain()
            } else {
                Choice::pick(c as u8)
            };
            (pending[i].key, choice)
        })
        .collect();
    e.submit(&responses).map_err(|x| x.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pick_prefers_the_rule_within_the_tie_then_the_lowest_index() {
        let c = [0, 1, 2];
        assert_eq!(pick(&c, &[0.5, 0.5, 0.5], &[false; 3], 2), Some(2));
        assert_eq!(pick(&c, &[0.5, 0.7, 0.6], &[false; 3], 2), Some(1));
        assert_eq!(pick(&c, &[0.7, 0.7 - 1e-10, 0.6], &[false; 3], 1), Some(1));
        assert_eq!(pick(&c, &[0.6, 0.7, 0.7], &[false; 3], 0), Some(1));
        assert_eq!(pick(&c, &[0.7, 0.7 - 2e-9, 0.6], &[false; 3], 1), Some(0));
    }

    #[test]
    fn unsafe_candidates_are_excluded_and_an_empty_safe_menu_is_reported() {
        let c = [0, 1, 2];
        assert_eq!(
            pick(&c, &[0.5, 0.9, 0.6], &[false, true, false], 0),
            Some(2)
        );
        // The rule's own choice is excluded when unsafe, even on a tie.
        assert_eq!(
            pick(&c, &[0.6, 0.6, 0.6], &[true, false, false], 0),
            Some(1)
        );
        assert_eq!(pick(&c, &[0.5, 0.9, 0.6], &[true; 3], 0), None);
        assert_eq!(
            pick(&[-1, 0, 1], &[0.5, 0.5, 0.4], &[false; 3], -1),
            Some(-1)
        );
    }

    #[test]
    fn salt_zero_and_bad_blocks_are_refused() {
        let none = BTreeSet::new();
        assert!(Planner::new("edf_pull", &[0, 1], none.clone()).is_err());
        assert!(Planner::new("edf_pull", &[], none.clone()).is_err());
        assert!(Planner::new("edf_pull", &[1, 1], none.clone()).is_err());
        assert!(Planner::new("no_such_rule", &[1, 2], none.clone()).is_err());
        assert!(Planner::new("edf_pull", &[3, 4], none).is_ok());
    }
}
