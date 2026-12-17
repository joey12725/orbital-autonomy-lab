//! Many independent episodes behind one decision batch: the Rust core of `oal_engine.BatchEnv`.
//!
//! [`BatchEnv`] holds one [`Engine`] per episode slot. Each call advances every unfinished
//! episode to its next decision barrier or its end, in parallel on a private rayon pool. The
//! rows of a batch are the pending decisions of controlled nodes, sorted by episode, time, node
//! and sequence. Nodes that are not controlled are answered inside Rust by the manifest's rule
//! policy through the same [`Engine::submit`] call a learner's choice takes, at the same barrier
//! and from the same pre-action state.
//!
//! Episodes never share state, so results do not depend on the worker count. A choice is a menu
//! index of its row or [`ABSTAIN`]; anything else is refused before any episode changes.
//! [`Engine::submit`] is atomic for one engine, but a batch spans many, so the whole batch is
//! validated first and a bad choice in one slot cannot let another slot advance. No outcome or
//! label is readable before its episode has ended.
//!
//! An engine panic or error in one episode marks that slot failed (it reports `done`, has no
//! rows and no outcome) and is returned as [`BatchError::Episodes`] after every other episode
//! has advanced; [`BatchEnv::reset_episodes`] reuses the slot. No known input makes the engine
//! panic; the isolation is defence in depth.

pub mod generate;
pub mod layout;
pub mod outcome;
pub mod placement;

pub use layout::{feature_names, shapes, Batch};
pub use oal_scenario::Loaded;
pub use outcome::EpisodeOutcome;

use oal_contract::{AssetId, Choice, DecisionKey, DecisionRequest, LocalRecord, Policy};
use oal_core::{
    Boundary, Capture, DecisionProfile, Engine, Outcome, RecordKind, Snapshot, Subject,
};
use oal_scenario::Manifest;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;

/// The choice that abstains: the engine applies the manifest fallback and logs it.
pub const ABSTAIN: i16 = -1;

/// Why a call was refused or failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchError {
    /// A bad argument. Nothing changed.
    Invalid(String),
    /// A call out of order, for example `step` after `restore` without `observe`. Nothing changed.
    State(String),
    /// Episodes that failed during the call, by slot. Every other episode advanced normally.
    Episodes(Vec<(usize, String)>),
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchError::Invalid(s) | BatchError::State(s) => f.write_str(s),
            BatchError::Episodes(v) => {
                let parts: Vec<String> =
                    v.iter().map(|(i, m)| format!("episode {i}: {m}")).collect();
                write!(f, "{}", parts.join("; "))
            }
        }
    }
}

impl std::error::Error for BatchError {}

/// Which nodes take their choices from the batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Controlled {
    /// Every deciding node.
    All,
    /// Nodes whose scenario role is listed. An empty set leaves every node to its rule policy.
    Roles(BTreeSet<String>),
}

/// Reads a manifest from a file path, or from TOML text when `source` is not an existing file
/// and contains a newline (relative paths in text then resolve against the working directory),
/// applies `key=value` overrides and resolves it.
pub fn load_manifest<S: AsRef<str>>(source: &str, overrides: &[S]) -> Result<Loaded, String> {
    let path = Path::new(source);
    let mut m = if path.is_file() {
        Manifest::from_path(path)?
    } else if source.contains('\n') {
        let dir = std::env::current_dir().map_err(|e| e.to_string())?;
        Manifest::parse(source, &dir)?
    } else {
        return Err(format!("manifest not found: {source}"));
    };
    m.apply_sets(overrides)?;
    m.resolve()
}

/// Rule policy names a manifest may give.
pub fn rule_policies() -> &'static [&'static str] {
    &oal_policy::NAMES
}

/// Read-only facts every episode shares.
struct Shared {
    loaded: Arc<Loaded>,
    controlled: Controlled,
    roles: BTreeMap<AssetId, String>,
}

impl Shared {
    /// Checks that every listed role exists and every rule policy the manifest names is known.
    fn new(loaded: Arc<Loaded>, controlled: Controlled) -> Result<Shared, BatchError> {
        let roles: BTreeMap<AssetId, String> = loaded
            .scenario
            .nodes
            .iter()
            .map(|n| (n.asset, n.role.clone()))
            .collect();
        if let Controlled::Roles(set) = &controlled {
            let known: BTreeSet<&String> = roles.values().collect();
            let unknown: Vec<&String> = set.iter().filter(|r| !known.contains(r)).collect();
            if !unknown.is_empty() {
                return Err(BatchError::Invalid(format!(
                    "unknown roles {unknown:?}; the manifest has {known:?}"
                )));
            }
        }
        for role in roles.values() {
            let name = loaded.policy.for_role(role);
            if oal_policy::by_name(name).is_none() {
                return Err(BatchError::Invalid(format!(
                    "rule policy `{name}` for role {role} is not one of {:?}",
                    oal_policy::NAMES
                )));
            }
        }
        Ok(Shared {
            loaded,
            controlled,
            roles,
        })
    }

    fn is_controlled(&self, node: AssetId) -> bool {
        match &self.controlled {
            Controlled::All => true,
            Controlled::Roles(set) => self.roles.get(&node).is_some_and(|r| set.contains(r)),
        }
    }

    fn rule_for(&self, node: AssetId) -> Box<dyn Policy> {
        let role = self.roles.get(&node).map_or("", String::as_str);
        oal_policy::by_name(self.loaded.policy.for_role(role)).expect("policy names validated")
    }
}

/// One episode slot.
#[derive(Default)]
struct Slot {
    engine: Option<Engine>,
    /// Indices into `engine.pending()` exposed as rows, sorted by node then sequence.
    rows: Vec<usize>,
    /// Rule-policy instances of uncontrolled nodes, one per node.
    rules: BTreeMap<AssetId, Box<dyn Policy>>,
    reported: bool,
    failed: Option<String>,
    /// Applied menu index per row of the previous batch.
    applied: Vec<i16>,
}

impl Slot {
    fn done(&self) -> bool {
        self.failed.is_some() || self.engine.as_ref().is_none_or(Engine::is_terminal)
    }

    fn requests(&self) -> impl Iterator<Item = &DecisionRequest> {
        let pending = self.engine.as_ref().map_or(&[][..], Engine::pending);
        self.rows.iter().map(move |&i| &pending[i])
    }

    /// Answers pending requests of uncontrolled nodes with their rule policy and sets `rows` to
    /// the controlled ones. Returns true when controlled requests remain.
    fn answer_rules(&mut self, sh: &Shared) -> Result<bool, String> {
        let e = self.engine.as_mut().expect("engine present");
        if !matches!(sh.controlled, Controlled::All) {
            let mut out: Vec<(DecisionKey, Choice)> = Vec::new();
            for r in e.pending() {
                if !sh.is_controlled(r.key.node) {
                    let p = self
                        .rules
                        .entry(r.key.node)
                        .or_insert_with(|| sh.rule_for(r.key.node));
                    out.push((r.key, p.decide(&r.record)));
                }
            }
            if !out.is_empty() {
                e.submit(&out).map_err(|x| x.to_string())?;
            }
        }
        let pending = e.pending();
        let mut rows: Vec<usize> = (0..pending.len()).collect();
        rows.sort_by_key(|&i| (pending[i].key.node, pending[i].key.seq));
        self.rows = rows;
        Ok(!self.rows.is_empty())
    }

    /// Runs to the next barrier with a controlled request, or to the end.
    fn advance(&mut self, sh: &Shared) -> Result<(), String> {
        if self
            .engine
            .as_ref()
            .is_some_and(|e| !e.pending().is_empty())
            && self.answer_rules(sh)?
        {
            return Ok(());
        }
        loop {
            let e = self.engine.as_mut().expect("engine present");
            match e.advance().map_err(|x| x.to_string())? {
                Boundary::Terminal => {
                    self.rows.clear();
                    return Ok(());
                }
                Boundary::Decisions(_) => {
                    if self.answer_rules(sh)? {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// Submits one choice per row, advances, and records what was applied for each row.
    fn step(&mut self, choices: &[i16], sh: &Shared) -> Result<(), String> {
        let e = self.engine.as_mut().expect("engine present");
        let profile = e.scenario().decision.clone();
        let mark = e.ledger().len();
        let pending = e.pending();
        let n_rows = self.rows.len();
        let mut watch = Vec::with_capacity(n_rows);
        let mut responses = Vec::with_capacity(n_rows);
        for (&i, &c) in self.rows.iter().zip(choices) {
            let r = &pending[i];
            let choice = if c < 0 {
                Choice::abstain()
            } else {
                Choice::pick(c as u8)
            };
            let prov = provisional(&r.record, choice, &profile);
            let mut menu = [oal_contract::Action::Defer; oal_contract::record::MAX_CANDIDATES];
            let menu_len = r.record.candidates.len().min(menu.len());
            for (dst, cand) in menu[..menu_len].iter_mut().zip(&r.record.candidates) {
                *dst = cand.action;
            }
            watch.push((r.key.node, r.key.seq, prov, menu, menu_len));
            responses.push((r.key, choice));
        }
        e.submit(&responses).map_err(|x| x.to_string())?;
        self.advance(sh)?;
        let e = self.engine.as_ref().expect("engine present");
        let terminal = e.is_terminal();
        self.applied.clear();
        self.applied.resize(n_rows, ABSTAIN);
        if n_rows <= 4 {
            let mut found = [false; 4];
            for r in e.ledger().records().slice(mark..) {
                if let (RecordKind::DecisionApplied, Subject::Decision { seq, .. }, Some(actor)) =
                    (r.kind, r.subject, r.actor)
                {
                    for (idx, (node, wseq, _, menu, menu_len)) in watch.iter().enumerate() {
                        if *node == actor && *wseq == seq {
                            found[idx] = true;
                            self.applied[idx] = match r.outcome {
                                Outcome::Applied(a) | Outcome::Fallback(a, _) => menu[..*menu_len]
                                    .iter()
                                    .position(|m| *m == a)
                                    .map_or(ABSTAIN, |i| i as i16),
                                _ => ABSTAIN,
                            };
                        }
                    }
                }
            }
            if !terminal {
                for (idx, (_, _, prov, _, _)) in watch.iter().enumerate() {
                    if !found[idx] {
                        self.applied[idx] = *prov;
                    }
                }
            }
        } else {
            let mut seen: BTreeMap<(AssetId, u32), Outcome> = BTreeMap::new();
            for r in e.ledger().records().slice(mark..) {
                if let (RecordKind::DecisionApplied, Subject::Decision { seq, .. }, Some(actor)) =
                    (r.kind, r.subject, r.actor)
                {
                    seen.insert((actor, seq), r.outcome);
                }
            }
            for (idx, (node, seq, prov, menu, menu_len)) in watch.into_iter().enumerate() {
                self.applied[idx] = match seen.get(&(node, seq)) {
                    Some(Outcome::Applied(a) | Outcome::Fallback(a, _)) => menu[..menu_len]
                        .iter()
                        .position(|m| m == a)
                        .map_or(ABSTAIN, |i| i as i16),
                    Some(_) => ABSTAIN,
                    None if terminal => ABSTAIN,
                    None => prov,
                };
            }
        }
        Ok(())
    }

    fn fail(&mut self, msg: String, rows_before: usize) {
        self.failed = Some(msg);
        self.rows.clear();
        self.applied = vec![ABSTAIN; rows_before];
    }
}

/// The menu index the engine will apply for `choice` unless revalidation rejects it: the choice
/// itself, or the fallback's entry after an abstention or a timeout; `-1` when that is not on
/// the menu.
fn provisional(record: &LocalRecord, choice: Choice, profile: &DecisionProfile) -> i16 {
    let timed_out = profile.timeout.is_some_and(|t| profile.delay > t);
    let pick = if timed_out { None } else { choice.candidate };
    pick.or_else(|| profile.fallback.choose(record).candidate)
        .filter(|&i| (i as usize) < record.candidates.len())
        .map_or(ABSTAIN, i16::from)
}

/// Runs `f`, turning a panic into an error message.
fn guarded<F: FnOnce() -> Result<(), String>>(f: F) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            Err(format!("engine panicked: {msg}"))
        }
    }
}

/// The manifest facts of slot `i`: one entry serves every slot, or there is one per slot.
fn shared_of(shared: &[Shared], i: usize) -> &Shared {
    if shared.len() == 1 {
        &shared[0]
    } else {
        &shared[i]
    }
}

/// A batch of independent episodes of one manifest, or of one manifest per slot
/// ([`BatchEnv::new_mixed`]).
pub struct BatchEnv {
    /// One entry that serves every slot, or exactly one entry per slot.
    shared: Vec<Shared>,
    slots: Vec<Slot>,
    pool: rayon::ThreadPool,
    /// Rows changed since the last batch was emitted (after `restore`); `step` refuses.
    stale: bool,
    last_applied: Vec<i16>,
    /// The last blob `restore` parsed and the engine it gave, untouched since. Invariant:
    /// `Engine::restore` is a pure function of the blob's bytes and a clone of an engine
    /// continues exactly as the original, so restoring the same bytes again may clone this
    /// engine instead of parsing (a fork loop restores one blob into many slots).
    restored: Option<(Vec<u8>, Engine)>,
}

impl BatchEnv {
    /// `workers = 0` uses every logical CPU.
    pub fn new(
        loaded: Loaded,
        num_episodes: usize,
        controlled: Controlled,
        workers: usize,
    ) -> Result<BatchEnv, BatchError> {
        Self::new_arc(Arc::new(loaded), num_episodes, controlled, workers)
    }

    /// Like [`BatchEnv::new`], sharing a pre-resolved [`Arc<Loaded>`] without copying.
    pub fn new_arc(
        loaded: Arc<Loaded>,
        num_episodes: usize,
        controlled: Controlled,
        workers: usize,
    ) -> Result<BatchEnv, BatchError> {
        Self::check_count(num_episodes)?;
        let shared = vec![Shared::new(loaded, controlled)?];
        Self::with_shared(shared, num_episodes, workers)
    }

    /// One slot per manifest: slot `i` runs `loaded[i]`. Every slot behaves exactly as the
    /// single slot of `BatchEnv::new(loaded[i], 1, ..)` reset with the same seed, except that
    /// its decision keys and outcome carry episode `i` (as any slot `i` of `new` does).
    pub fn new_mixed(
        loaded: Vec<Loaded>,
        controlled: Controlled,
        workers: usize,
    ) -> Result<BatchEnv, BatchError> {
        Self::new_mixed_arc(
            loaded.into_iter().map(Arc::new).collect(),
            controlled,
            workers,
        )
    }

    /// Like [`BatchEnv::new_mixed`], taking pre-wrapped [`Arc<Loaded>`] manifests without copying.
    pub fn new_mixed_arc(
        loaded: Vec<Arc<Loaded>>,
        controlled: Controlled,
        workers: usize,
    ) -> Result<BatchEnv, BatchError> {
        let n = loaded.len();
        Self::check_count(n)?;
        let shared = loaded
            .into_iter()
            .map(|l| Shared::new(l, controlled.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        Self::with_shared(shared, n, workers)
    }

    /// Replaces every slot's manifest in place (reusing this environment's rayon pool) and starts
    /// every slot from `seeds`. If any manifest or argument is invalid, nothing changes.
    pub fn reset_mixed(
        &mut self,
        loaded: Vec<Arc<Loaded>>,
        seeds: &[u64],
    ) -> Result<Batch, BatchError> {
        if loaded.len() != self.slots.len() {
            return Err(BatchError::Invalid(format!(
                "reset_mixed needs {} manifests, got {}",
                self.slots.len(),
                loaded.len()
            )));
        }
        if seeds.len() != self.slots.len() {
            return Err(BatchError::Invalid(format!(
                "reset_mixed needs {} seeds, got {}",
                self.slots.len(),
                seeds.len()
            )));
        }
        let controlled = self.shared[0].controlled.clone();
        let new_shared = loaded
            .into_iter()
            .map(|l| Shared::new(l, controlled.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        self.shared = new_shared;
        self.last_applied.clear();
        self.restored = None;
        let indices: Vec<usize> = (0..seeds.len()).collect();
        self.start(&indices, seeds)
    }

    fn check_count(num_episodes: usize) -> Result<(), BatchError> {
        if num_episodes == 0 {
            return Err(BatchError::Invalid("num_episodes must be positive".into()));
        }
        if u32::try_from(num_episodes).is_err() {
            return Err(BatchError::Invalid(
                "num_episodes must fit in 32 bits".into(),
            ));
        }
        Ok(())
    }

    fn with_shared(
        shared: Vec<Shared>,
        num_episodes: usize,
        workers: usize,
    ) -> Result<BatchEnv, BatchError> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("oal-batch-{i}"))
            .build()
            .map_err(|e| BatchError::Invalid(e.to_string()))?;
        Ok(BatchEnv {
            shared,
            slots: (0..num_episodes).map(|_| Slot::default()).collect(),
            pool,
            stale: false,
            last_applied: Vec::new(),
            restored: None,
        })
    }

    pub fn num_episodes(&self) -> usize {
        self.slots.len()
    }

    /// Worker threads in the pool.
    pub fn workers(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// The resolved manifest (slot 0's when each slot has its own: see [`BatchEnv::loaded_of`]).
    pub fn loaded(&self) -> &Loaded {
        &self.shared[0].loaded
    }

    /// The resolved manifest of one slot.
    pub fn loaded_of(&self, episode: usize) -> Option<&Loaded> {
        (episode < self.slots.len()).then(|| shared_of(&self.shared, episode).loaded.as_ref())
    }

    /// Per slot: no engine yet, ended, or failed.
    pub fn done(&self) -> Vec<bool> {
        self.slots.iter().map(Slot::done).collect()
    }

    /// Per row of the batch passed to the last `step`: the menu index applied after
    /// revalidation and fallback, or `-1` when no menu entry was applied (rejected as stale, the
    /// fallback's action is not on the menu, or the episode ended first). A row whose
    /// application is still pending when `step` returns (a decision delay longer than the gap
    /// to the next barrier) carries the index that will be applied unless revalidation rejects
    /// it.
    pub fn last_applied(&self) -> &[i16] {
        &self.last_applied
    }

    /// The engine of one slot, for inspection.
    pub fn engine(&self, episode: usize) -> Option<&Engine> {
        self.slots.get(episode)?.engine.as_ref()
    }

    fn check_slot(&self, episode: usize) -> Result<(), BatchError> {
        if episode >= self.slots.len() {
            return Err(BatchError::Invalid(format!(
                "episode {episode} is out of range 0..{}",
                self.slots.len()
            )));
        }
        Ok(())
    }

    fn engine_mut(&mut self, episode: usize) -> Result<&mut Engine, BatchError> {
        self.check_slot(episode)?;
        self.slots[episode]
            .engine
            .as_mut()
            .ok_or_else(|| BatchError::State(format!("episode {episode} has not been reset")))
    }

    /// Starts every slot from `seeds` and advances each to its first barrier.
    pub fn reset(&mut self, seeds: &[u64]) -> Result<Batch, BatchError> {
        if seeds.len() != self.slots.len() {
            return Err(BatchError::Invalid(format!(
                "reset needs {} seeds, got {}",
                self.slots.len(),
                seeds.len()
            )));
        }
        let indices: Vec<usize> = (0..seeds.len()).collect();
        self.last_applied.clear();
        self.start(&indices, seeds)
    }

    /// Restarts the listed slots from new seeds, leaving the others where they are, and returns
    /// the whole current batch. Lets a trainer keep every slot busy.
    pub fn reset_episodes(
        &mut self,
        indices: &[usize],
        seeds: &[u64],
    ) -> Result<Batch, BatchError> {
        if indices.len() != seeds.len() {
            return Err(BatchError::Invalid(format!(
                "{} indices but {} seeds",
                indices.len(),
                seeds.len()
            )));
        }
        let mut seen = BTreeSet::new();
        for &i in indices {
            self.check_slot(i)?;
            if !seen.insert(i) {
                return Err(BatchError::Invalid(format!("episode {i} is listed twice")));
            }
        }
        self.start(indices, seeds)
    }

    fn start(&mut self, indices: &[usize], seeds: &[u64]) -> Result<Batch, BatchError> {
        let plan: BTreeMap<usize, u64> =
            indices.iter().copied().zip(seeds.iter().copied()).collect();
        let sh = &self.shared;
        let errors: Vec<(usize, String)> = self.pool.install(|| {
            self.slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let seed = *plan.get(&i)?;
                    *slot = Slot::default();
                    let sh = shared_of(sh, i);
                    let r = guarded(|| {
                        let mut e = Engine::new(&sh.loaded.scenario, seed, Capture::Off)
                            .map_err(|x| x.to_string())?;
                        e.set_episode(i as u32);
                        slot.engine = Some(e);
                        slot.advance(sh)
                    });
                    r.err().map(|m| {
                        slot.fail(m.clone(), 0);
                        (i, m)
                    })
                })
                .collect()
        });
        self.finish_call(errors)
    }

    fn finish_call(&mut self, errors: Vec<(usize, String)>) -> Result<Batch, BatchError> {
        let batch = self.observe();
        if errors.is_empty() {
            Ok(batch)
        } else {
            Err(BatchError::Episodes(errors))
        }
    }

    /// Rows of the current barrier of every unfinished episode, without advancing.
    pub fn observe(&mut self) -> Batch {
        self.stale = false;
        let counts: Vec<usize> = self.slots.iter().map(|s| s.rows.len()).collect();
        let total: usize = counts.iter().sum();
        if total == 0 {
            return Batch::default();
        }
        let mut batch = Batch::zeroed(total);
        let outs = batch.split_by(&counts);
        if total <= 16 || self.pool.current_num_threads() <= 1 {
            for (i, (slot, mut out)) in self.slots.iter().zip(outs).enumerate() {
                for (j, r) in slot.requests().enumerate() {
                    out.fill(j, i, r);
                }
            }
        } else {
            self.pool.install(|| {
                self.slots
                    .par_iter_mut()
                    .zip(outs.into_par_iter())
                    .enumerate()
                    .for_each(|(i, (slot, mut out))| {
                        for (j, r) in slot.requests().enumerate() {
                            out.fill(j, i, r);
                        }
                    });
            });
        }
        batch
    }

    /// Number of rows in the current batch.
    pub fn rows(&self) -> usize {
        self.slots.iter().map(|s| s.rows.len()).sum()
    }

    /// Checks one choice per row of the current batch without changing anything.
    pub fn validate(&self, choices: &[i16]) -> Result<(), BatchError> {
        if self.stale {
            return Err(BatchError::State(
                "the batch changed after restore(); call observe() before step()".into(),
            ));
        }
        let rows = self.rows();
        if choices.len() != rows {
            return Err(BatchError::Invalid(format!(
                "expected {rows} choices, got {}",
                choices.len()
            )));
        }
        let mut k = 0;
        for (i, slot) in self.slots.iter().enumerate() {
            for r in slot.requests() {
                let c = choices[k];
                let n = layout::valid_count(r);
                if c != ABSTAIN && !(c >= 0 && (c as usize) < n) {
                    return Err(BatchError::Invalid(format!(
                        "row {k} (episode {i}, node {}, seq {}): choice {c} is not -1 or a valid entry 0..{n}",
                        r.key.node.0, r.key.seq
                    )));
                }
                k += 1;
            }
        }
        Ok(())
    }

    /// Applies one choice per row of the current batch, then advances every unfinished episode
    /// to its next barrier or its end.
    pub fn step(&mut self, choices: &[i16]) -> Result<Batch, BatchError> {
        self.validate(choices)?;
        let mut chunks = Vec::with_capacity(self.slots.len());
        let mut rest = choices;
        for slot in &self.slots {
            let (head, tail) = rest.split_at(slot.rows.len());
            chunks.push(head);
            rest = tail;
        }
        let sh = &self.shared;
        let errors: Vec<(usize, String)> = self.pool.install(|| {
            self.slots
                .par_iter_mut()
                .zip(chunks.into_par_iter())
                .enumerate()
                .filter_map(|(i, (slot, ch))| {
                    slot.applied.clear();
                    if slot.rows.is_empty() {
                        return None;
                    }
                    let n = slot.rows.len();
                    guarded(|| slot.step(ch, shared_of(sh, i))).err().map(|m| {
                        slot.fail(m.clone(), n);
                        (i, m)
                    })
                })
                .collect()
        });
        self.last_applied = self
            .slots
            .iter()
            .flat_map(|s| s.applied.iter().copied())
            .collect();
        self.finish_call(errors)
    }

    /// Scores of episodes that ended since the last call, by slot.
    pub fn outcomes(&mut self) -> Vec<EpisodeOutcome> {
        let ready = self.slots.iter().any(|slot| {
            !slot.reported
                && slot.failed.is_none()
                && slot.engine.as_ref().is_some_and(Engine::is_terminal)
        });
        if !ready {
            return Vec::new();
        }
        self.pool.install(|| {
            self.slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let e = slot.engine.as_ref()?;
                    if slot.reported || slot.failed.is_some() || !e.is_terminal() {
                        return None;
                    }
                    slot.reported = true;
                    Some(EpisodeOutcome::of(i, e))
                })
                .collect()
        })
    }

    /// Canonical JSON of the local records of the current batch, all rows or the listed ones.
    pub fn records_json(&self, rows: Option<&[usize]>) -> Result<Vec<String>, BatchError> {
        let all: Vec<&DecisionRequest> = self.slots.iter().flat_map(Slot::requests).collect();
        let pick = |i: usize| {
            all.get(i)
                .map(|r| oal_contract::to_json(&r.record))
                .ok_or_else(|| {
                    BatchError::Invalid(format!("row {i} is out of range 0..{}", all.len()))
                })
        };
        match rows {
            None => (0..all.len()).map(pick).collect(),
            Some(idx) => idx.iter().map(|&i| pick(i)).collect(),
        }
    }

    /// The choice a rule policy makes on each row of the current batch: the named policy, or
    /// with `None` the manifest's policy for the row's role. Fresh instances, so a rule's
    /// private memory (none of the current rules has any) does not carry over.
    pub fn rule_choices(&self, name: Option<&str>) -> Result<Vec<i16>, BatchError> {
        if let Some(n) = name {
            if oal_policy::by_name(n).is_none() {
                return Err(BatchError::Invalid(format!(
                    "unknown rule policy `{n}`; known: {:?}",
                    oal_policy::NAMES
                )));
            }
        }
        Ok(self
            .slots
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.requests().map(move |r| (i, r)))
            .map(|(i, r)| {
                let mut p = match name {
                    Some(n) => oal_policy::by_name(n).expect("checked"),
                    None => shared_of(&self.shared, i).rule_for(r.key.node),
                };
                p.decide(&r.record).candidate.map_or(ABSTAIN, i16::from)
            })
            .collect())
    }

    /// The serialized engine of one slot. Rule-policy instances are not part of it; the
    /// current rule policies keep no memory, so a restore continues exactly.
    pub fn snapshot(&self, episode: usize) -> Result<Vec<u8>, BatchError> {
        self.check_slot(episode)?;
        let e = self.slots[episode]
            .engine
            .as_ref()
            .ok_or_else(|| BatchError::State(format!("episode {episode} has not been reset")))?;
        Ok(e.snapshot().0)
    }

    /// Replaces one slot with a snapshot (of this or any other slot or environment). The batch
    /// changes, so call [`BatchEnv::observe`] before the next `step`.
    pub fn restore(&mut self, episode: usize, blob: &[u8]) -> Result<(), BatchError> {
        self.check_slot(episode)?;
        let mut e = match &self.restored {
            Some((bytes, cached)) if bytes.as_slice() == blob => cached.clone(),
            _ => {
                let snap = Snapshot(blob.to_vec());
                let e = Engine::restore(&snap).map_err(|x| BatchError::Invalid(x.to_string()))?;
                self.restored = Some((snap.0, e.clone()));
                e
            }
        };
        e.set_episode(episode as u32);
        let reported = e.is_terminal();
        let slot = &mut self.slots[episode];
        *slot = Slot {
            engine: Some(e),
            reported,
            ..Slot::default()
        };
        self.stale = true;
        let sh = shared_of(&self.shared, episode);
        if let Err(m) = guarded(|| slot.advance(sh).map(|_| ())) {
            slot.fail(m.clone(), 0);
            return Err(BatchError::Episodes(vec![(episode, m)]));
        }
        Ok(())
    }

    /// Steps every unfinished slot to terminal using a rule policy (`name`, or each slot's
    /// manifest policy when `None`) without filling intermediate observation tensors. Returns
    /// the exact number of controlled decision rows submitted across all slots.
    pub fn run_to_end_with_rule(&mut self, name: Option<&str>) -> Result<u64, BatchError> {
        if self.stale {
            return Err(BatchError::State(
                "the batch changed after restore(); call observe() before step()".into(),
            ));
        }
        if let Some(n) = name {
            if oal_policy::by_name(n).is_none() {
                return Err(BatchError::Invalid(format!(
                    "unknown rule policy `{n}`; known: {:?}",
                    oal_policy::NAMES
                )));
            }
        }
        let sh = &self.shared;
        let results: Vec<(usize, Result<u64, String>)> = self.pool.install(|| {
            self.slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| {
                    slot.applied.clear();
                    if slot.rows.is_empty() {
                        return (i, Ok(0));
                    }
                    let sh_i = shared_of(sh, i);
                    let mut count = 0u64;
                    let r = guarded(|| {
                        while !slot.rows.is_empty() {
                            let e = slot.engine.as_mut().expect("engine present");
                            let pending = e.pending();
                            let mut responses = Vec::with_capacity(slot.rows.len());
                            for &row_idx in &slot.rows {
                                let req = &pending[row_idx];
                                // A fresh instance per request, as `rule_choices` makes: the
                                // incident rules remember queried jobs inside an instance, and
                                // one kept across requests or nodes would decide differently.
                                let mut p = match name {
                                    Some(n) => oal_policy::by_name(n).expect("checked"),
                                    None => sh_i.rule_for(req.key.node),
                                };
                                let c = p.decide(&req.record).candidate;
                                let choice = c.map_or_else(Choice::abstain, Choice::pick);
                                responses.push((req.key, choice));
                            }
                            count += responses.len() as u64;
                            e.submit(&responses).map_err(|x| x.to_string())?;
                            slot.advance(sh_i)?;
                        }
                        Ok(())
                    });
                    match r {
                        Ok(()) => (i, Ok(count)),
                        Err(m) => {
                            slot.fail(m.clone(), 0);
                            (i, Err(m))
                        }
                    }
                })
                .collect()
        });
        self.last_applied.clear();
        let mut total = 0u64;
        let mut errors = Vec::new();
        for (i, res) in results {
            match res {
                Ok(n) => total += n,
                Err(m) => errors.push((i, m)),
            }
        }
        if errors.is_empty() {
            Ok(total)
        } else {
            Err(BatchError::Episodes(errors))
        }
    }

    /// Restores and reseeds multiple slots from a table of unique snapshots in one call,
    /// deserializing each snapshot once and cloning/advancing slots in parallel.
    pub fn restore_many(
        &mut self,
        blobs: &[Vec<u8>],
        plan: &[(usize, usize, u64)],
    ) -> Result<(), BatchError> {
        for &(episode, blob_idx, _) in plan {
            self.check_slot(episode)?;
            if blob_idx >= blobs.len() {
                return Err(BatchError::Invalid(format!(
                    "blob index {blob_idx} is out of range 0..{}",
                    blobs.len()
                )));
            }
        }
        let mut engines: Vec<Engine> = Vec::with_capacity(blobs.len());
        for blob in blobs {
            let e = match &self.restored {
                Some((bytes, cached)) if bytes.as_slice() == blob.as_slice() => cached.clone(),
                _ => {
                    let snap = Snapshot(blob.clone());
                    Engine::restore(&snap).map_err(|x| BatchError::Invalid(x.to_string()))?
                }
            };
            engines.push(e);
        }
        if let (Some(last_blob), Some(last_eng)) = (blobs.last(), engines.last()) {
            self.restored = Some((last_blob.clone(), last_eng.clone()));
        }
        self.stale = true;
        let mut salts: Vec<Option<u64>> = vec![None; self.slots.len()];
        for &(episode, blob_idx, salt) in plan {
            let mut e = engines[blob_idx].clone();
            e.set_episode(episode as u32);
            let reported = e.is_terminal();
            self.slots[episode] = Slot {
                engine: Some(e),
                reported,
                ..Slot::default()
            };
            salts[episode] = Some(salt);
        }
        let sh = &self.shared;
        let errors: Vec<(usize, String)> = self.pool.install(|| {
            self.slots
                .par_iter_mut()
                .zip(salts.into_par_iter())
                .enumerate()
                .filter_map(|(episode, (slot, salt))| {
                    let salt = salt?;
                    let sh_i = shared_of(sh, episode);
                    let r = guarded(|| {
                        slot.advance(sh_i)?;
                        if let Some(eng) = slot.engine.as_mut() {
                            eng.reseed_future(salt);
                        }
                        Ok(())
                    });
                    r.err().map(|m| {
                        slot.fail(m.clone(), 0);
                        (episode, m)
                    })
                })
                .collect()
        });
        if errors.is_empty() {
            Ok(())
        } else {
            Err(BatchError::Episodes(errors))
        }
    }

    /// Re-keys the exogenous random draws one slot makes from now on ([`Engine::reseed_future`]).
    pub fn reseed_future(&mut self, episode: usize, salt: u64) -> Result<(), BatchError> {
        self.engine_mut(episode)?.reseed_future(salt);
        Ok(())
    }

    /// Values every candidate of one eligible row of one slot's current batch by forks and
    /// picks one ([`placement::Planner::plan_row`]). `row` is the row's index among the slot's
    /// own rows; `fixed` holds earlier rows of the same barrier as (row, choice) and every one
    /// of them must come before `row`. `reuse` lets a continuation stand for another salt's
    /// when its draws agree (exact; off only to check that). The slot is not changed.
    /// Continuations run on this environment's pool.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_row(
        &mut self,
        episode: usize,
        row: usize,
        fixed: &[(usize, i16)],
        rule: &str,
        salts: &[u64],
        eligible: &[u32],
        depth: u8,
        reuse: bool,
    ) -> Result<(placement::RowPlan, placement::PlanStats), BatchError> {
        if self.stale {
            return Err(BatchError::State(
                "the batch changed after restore(); call observe() before plan_row()".into(),
            ));
        }
        self.check_slot(episode)?;
        let slot = &self.slots[episode];
        let e = slot
            .engine
            .as_ref()
            .ok_or_else(|| BatchError::State(format!("episode {episode} has not been reset")))?;
        if row >= slot.rows.len() {
            return Err(BatchError::Invalid(format!(
                "row {row} is out of range 0..{} of episode {episode}",
                slot.rows.len()
            )));
        }
        let pending = e.pending();
        if depth == 0 {
            return Err(BatchError::Invalid("planning needs depth >= 1".into()));
        }
        let target = &pending[slot.rows[row]];
        if !eligible.contains(&target.key.node.0) || layout::valid_count(target) < 2 {
            return Err(BatchError::Invalid(format!(
                "row {row} (node {}, seq {}) is not eligible: not a listed asset or fewer than two valid actions",
                target.key.node.0, target.key.seq
            )));
        }
        let mut fix = placement::Fixed::new();
        for &(j, c) in fixed {
            if j >= row {
                return Err(BatchError::Invalid(format!(
                    "fixed row {j} does not come before row {row}"
                )));
            }
            let r = &pending[slot.rows[j]];
            let n = layout::valid_count(r);
            if c != ABSTAIN && !(c >= 0 && (c as usize) < n) {
                return Err(BatchError::Invalid(format!(
                    "fixed row {j}: choice {c} is not -1 or a valid entry 0..{n}"
                )));
            }
            if fix.insert((r.key.node, r.key.seq), c).is_some() {
                return Err(BatchError::Invalid(format!(
                    "fixed row {j} is listed twice"
                )));
            }
        }
        let eligible: BTreeSet<AssetId> = eligible.iter().map(|&a| AssetId(a)).collect();
        let mut planner = placement::Planner::new(rule, salts, eligible)?;
        planner.reuse = reuse;
        let mut planner_stats = placement::PlanStats::default();
        // The pool needs a Send closure and an engine is not Sync: plan on a copy.
        let e = e.clone();
        let plan = self
            .pool
            .install(move || {
                planner
                    .plan_row(&e, row, &fix, depth, true)
                    .map(|p| (p, planner))
            })
            .map(|(p, pl)| {
                planner_stats = pl.stats;
                p
            })
            .map_err(|m| {
                BatchError::State(format!("planning failed, the slot is unchanged: {m}"))
            })?;
        Ok((plan, planner_stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use layout::KEY_WIDTH;

    fn load(name: &str) -> Loaded {
        let p = oal_scenario::scenarios_dir().join(name);
        load_manifest::<&str>(p.to_str().expect("utf-8 path"), &[]).expect("manifest loads")
    }

    /// Runs every slot to its end and returns the outcomes. Each row's choice depends on the
    /// row alone (the manifest rule's choice, or an abstention on odd sequence numbers), so
    /// a slot gets the same choices in any batch.
    fn run(env: &mut BatchEnv, seeds: &[u64]) -> Vec<EpisodeOutcome> {
        let mut b = env.reset(seeds).expect("reset");
        while b.rows > 0 {
            let rule = env.rule_choices(None).expect("rule");
            let choices: Vec<i16> = (0..b.rows)
                .map(|j| {
                    let seq = b.keys[j * KEY_WIDTH + 2];
                    if seq % 2 == 1 {
                        ABSTAIN
                    } else {
                        rule[j]
                    }
                })
                .collect();
            b = env.step(&choices).expect("step");
        }
        env.outcomes()
    }

    #[test]
    fn a_mixed_slot_runs_as_the_single_slot_of_its_own_manifest() {
        let names = [
            "split24.toml",
            "job42.toml",
            "split24.toml",
            "eclipse-reserve.toml",
        ];
        let seeds = [3u64, 5, 7, 11];
        for controlled in [Controlled::All, Controlled::Roles(BTreeSet::new())] {
            let loaded: Vec<Loaded> = names.iter().map(|n| load(n)).collect();
            let mut mixed = BatchEnv::new_mixed(loaded, controlled.clone(), 2).expect("mixed");
            let got = run(&mut mixed, &seeds);
            assert_eq!(got.len(), names.len());
            for (i, (n, s)) in names.iter().zip(seeds).enumerate() {
                let one_loaded = load(n);
                assert_eq!(
                    mixed.loaded_of(i).expect("slot").digests.physics,
                    one_loaded.digests.physics
                );
                let mut one = BatchEnv::new(one_loaded, 1, controlled.clone(), 1).expect("one");
                let want = run(&mut one, &[s]);
                assert_eq!(got[i].episode, i);
                assert_eq!(got[i].seed, s);
                assert_eq!(got[i].digest, want[0].digest, "{n} seed {s}");
                assert_eq!(got[i].decisions, want[0].decisions);
                assert_eq!(got[i].split_share.to_bits(), want[0].split_share.to_bits());
            }
        }
        assert!(mixed_refuses_unknown_roles());
    }

    fn mixed_refuses_unknown_roles() -> bool {
        let set: BTreeSet<String> = ["no-such-role".to_string()].into();
        BatchEnv::new_mixed(vec![load("split24.toml")], Controlled::Roles(set), 1).is_err()
    }
}
