//! The engine API: construct, advance to the next decision barrier, submit choices, snapshot,
//! fork and read the ledger.
//!
//! Rule policies and external learners use the same [`Engine::advance`] / [`Engine::submit`]
//! path; [`Engine::run`] is that loop with one policy instance per node.

use crate::comms::{ByteBalance, ByteCounters};
use crate::cycle::CycleCheck;
use crate::event::{Phase, Queue};
use crate::ids::{AttemptId, NodeIx};
use crate::kernel::{Cursor, Kernel, Stats};
use crate::ledger::{Capture, Digest, Fold, Ledger, Record, RecordKind, Retention, Sink, Subject};
use crate::scenario::{ContactSource, NodeKind, Scenario};
use crate::timers::TimerKind;
use crate::world::{Credit, World};
use oal_contract::{AssetId, Choice, DecisionKey, DecisionRequest, Policy, Time};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// Where [`Engine::advance`] stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Every request raised at one barrier, in node order. Answer them all with
    /// [`Engine::submit`] before advancing again.
    Decisions(Vec<DecisionRequest>),
    /// The episode has ended.
    Terminal,
}

/// Why the engine refused or stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    /// The scenario is invalid.
    Scenario(String),
    /// A round at one instant repeated an earlier round's semantic fingerprint.
    ZeroTimeCycle { time: Time, round: u32 },
    /// Too many rounds at one instant.
    RoundCeiling { time: Time, round: u32 },
    /// The stable-state iteration did not settle.
    Unstable { time: Time },
    /// `advance` was called with requests still unanswered.
    Unanswered(usize),
    /// A response names no outstanding request.
    UnknownKey(DecisionKey),
    /// One batch answers the same request twice.
    DuplicateKey(DecisionKey),
    /// A snapshot could not be read.
    Snapshot(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Scenario(s) => write!(f, "invalid scenario: {s}"),
            EngineError::ZeroTimeCycle { time, round } => {
                write!(f, "zero-time cycle at {time}, round {round}")
            }
            EngineError::RoundCeiling { time, round } => {
                write!(f, "round ceiling reached at {time}, round {round}")
            }
            EngineError::Unstable { time } => write!(f, "cells did not settle at {time}"),
            EngineError::Unanswered(n) => write!(f, "{n} decision requests are unanswered"),
            EngineError::UnknownKey(k) => write!(
                f,
                "no outstanding request {}/{}/{}",
                k.episode, k.node, k.seq
            ),
            EngineError::DuplicateKey(k) => write!(
                f,
                "request {}/{}/{} is answered twice in one batch",
                k.episode, k.node, k.seq
            ),
            EngineError::Snapshot(s) => write!(f, "bad snapshot: {s}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// A node as a policy factory sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeInfo {
    pub asset: AssetId,
    pub role: String,
    pub kind: NodeKind,
}

/// The serialized kernel. Restoring it gives an engine that continues exactly as the original.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot(pub Vec<u8>);

/// One simulation episode. `Clone` forks it; the fork keeps the capture level and has no sink.
#[derive(Clone, Debug)]
pub struct Engine {
    k: Kernel,
    started: bool,
}

impl Engine {
    /// An engine over the scenario's scripted contacts.
    pub fn new(sc: &Scenario, seed: u64, capture: Capture) -> Result<Engine, EngineError> {
        let contacts = sc.contacts.clone();
        Engine::with_contacts(sc, &contacts, seed, capture)
    }

    /// An engine whose contact windows come from `contacts`.
    pub fn with_contacts(
        sc: &Scenario,
        contacts: &dyn ContactSource,
        seed: u64,
        capture: Capture,
    ) -> Result<Engine, EngineError> {
        let (w, overflow) = World::build(sc, contacts, seed).map_err(EngineError::Scenario)?;
        let mut k = Kernel {
            sc: Arc::new(sc.clone()),
            seed,
            episode: 0,
            w,
            q: Queue::default(),
            ledger: Ledger::default(),
            cur: Cursor {
                time: Time::ZERO,
                round: 0,
                phase: Phase::Finish,
            },
            in_round: false,
            cause: None,
            advert_dirty: BTreeSet::new(),
            change_dirty: false,
            awaiting: Vec::new(),
            stats: Stats::default(),
            finished: false,
            cycle: CycleCheck::default(),
            overflow,
            future_salt: 0,
            draw_log: Default::default(),
            settle_set: crate::kernel::SettleSet::default(),
        };
        k.ledger.set_sink(None, capture);
        Ok(Engine { k, started: false })
    }

    /// Sets the episode number carried in decision keys.
    pub fn set_episode(&mut self, episode: u32) {
        self.k.episode = episode;
    }

    /// Attaches a passive sink at the engine's capture level: the one given at construction,
    /// which snapshots and forks keep. At [`Capture::Off`] the sink receives nothing; use
    /// [`Engine::set_sink_with`] to choose a level.
    pub fn set_sink(&mut self, sink: Box<dyn Sink>) {
        let c = self.k.ledger.capture();
        self.k.ledger.set_sink(Some(sink), c);
    }

    /// Attaches a sink and sets the capture level.
    pub fn set_sink_with(&mut self, sink: Box<dyn Sink>, capture: Capture) {
        self.k.ledger.set_sink(Some(sink), capture);
    }

    /// Chooses which records the ledger keeps from now on. The digest, the sink and every fold
    /// still see every record; see [`Retention`]. Set it before the first `advance` so the
    /// ledger's contents follow one rule. A snapshot carries it.
    pub fn set_retention(&mut self, retention: Retention) {
        self.k.ledger.set_retention(retention);
    }

    /// Registers a streaming accumulator that sees every record from now on, and returns its
    /// index for [`Engine::fold`]. Forks (`clone`) copy it with its state; a serialized
    /// snapshot does not carry it.
    pub fn add_fold(&mut self, fold: Box<dyn Fold>) -> usize {
        self.k.ledger.add_fold(fold)
    }

    /// The fold registered at `index`, if it has type `T`.
    pub fn fold<T: Fold>(&self, index: usize) -> Option<&T> {
        self.k.ledger.fold(index)?.as_any().downcast_ref()
    }

    fn start(&mut self) -> Result<(), EngineError> {
        self.started = true;
        let k = &mut self.k;
        let mut rec = Record::new(RecordKind::EpisodeStart, Subject::None);
        rec.bytes = k.w.nodes.len() as u64;
        k.log(rec);
        for o in std::mem::take(&mut k.overflow) {
            let mut rec = Record::new(RecordKind::PeerOverflow, Subject::None);
            rec.actor = Some(k.asset(o.node));
            rec.bytes = o.beyond_record as u64;
            k.log(rec);
            if o.unaliased > 0 {
                let mut rec = Record::new(RecordKind::PeerUnaliased, Subject::None);
                rec.actor = Some(k.asset(o.node));
                rec.bytes = o.unaliased as u64;
                k.log(rec);
            }
        }
        for n in 0..k.w.nodes.len() {
            k.loads_changed(n);
        }
        k.provision_epoch_adverts();
        for l in 0..k.w.links.len() {
            if let Some(w) = k.w.links[l].windows.first() {
                let at = w.start.max(Time::ZERO);
                k.schedule(at, crate::event::Event::WindowOpen { link: l, window: 0 });
            }
        }
        for (j, spec) in k.sc.jobs.clone().iter().enumerate() {
            let n = k.ix_of(spec.holder).expect("validated holder");
            k.schedule(
                spec.release.max(Time::ZERO),
                crate::event::Event::Release {
                    node: n,
                    job: j as u32,
                },
            );
        }
        for (i, f) in k.sc.private.faults.clone().iter().enumerate() {
            let n = k.ix_of(f.node).expect("validated fault node");
            k.schedule(
                f.at.max(Time::ZERO),
                crate::event::Event::Fault {
                    node: n,
                    index: i as u32,
                },
            );
        }
        let refresh = k.sc.protocol.advert_refresh;
        if refresh.0 > 0 {
            for n in 0..k.w.nodes.len() {
                if k.kind(n) != NodeKind::Ground && !k.w.nodes[n].know.peers.is_empty() {
                    k.set_timer(
                        n,
                        Time::ZERO.saturating_add(refresh),
                        TimerKind::AdvertRefresh,
                    );
                }
            }
        }
        // Forecasts issued after the epoch reach their node when issued.
        for n in 0..k.w.nodes.len() {
            for issue in crate::world::forecast_issues(&k.sc, k.asset(n)) {
                let (issued, station) = (issue[0].issued, issue[0].station);
                if issued > Time::ZERO {
                    k.schedule(issued, crate::event::Event::Forecast { node: n, station });
                }
            }
        }
        for n in 0..k.w.nodes.len() {
            let closes: Vec<Time> = k.w.nodes[n]
                .know
                .forecasts
                .iter()
                .map(|f| f.closes)
                .collect();
            for c in closes {
                // The forecast stops counting just after its close.
                k.set_timer(
                    n,
                    c.saturating_add(oal_contract::Dur(1)),
                    TimerKind::ForecastClosed,
                );
            }
        }
        k.start_energy();
        k.ops_start();
        k.change_dirty = true;
        k.stabilize()
    }

    fn finish(&mut self) {
        let k = &mut self.k;
        k.cur = Cursor {
            time: k.cur.time.max(k.sc.horizon),
            round: 0,
            phase: Phase::Decide,
        };
        for n in 0..k.w.nodes.len() {
            k.settle_energy(n);
        }
        let mut rec = Record::new(RecordKind::EpisodeEnd, Subject::None);
        rec.bytes = k.w.credits.len() as u64;
        k.log(rec);
        k.finished = true;
    }

    /// Runs the event loop to the next decision barrier with requests, or to the end.
    pub fn advance(&mut self) -> Result<Boundary, EngineError> {
        if !self.k.awaiting.is_empty() {
            return Err(EngineError::Unanswered(self.k.awaiting.len()));
        }
        if !self.started {
            self.start()?;
        }
        loop {
            if self.k.finished {
                return Ok(Boundary::Terminal);
            }
            let next = self.k.q.peek_key();
            let cur = self.k.cur;
            let round_over =
                self.k.in_round && next.is_none_or(|n| (n.time, n.round) != (cur.time, cur.round));
            if round_over {
                let k = &mut self.k;
                k.in_round = false;
                k.cur.phase = Phase::Decide;
                k.flush_adverts();
                let reqs = k.raise_decisions();
                k.close_round()?;
                if !reqs.is_empty() {
                    k.awaiting = reqs.clone();
                    return Ok(Boundary::Decisions(reqs));
                }
                continue;
            }
            let key = match next {
                Some(key) if key.time <= self.k.sc.horizon => key,
                _ => {
                    self.finish();
                    return Ok(Boundary::Terminal);
                }
            };
            let k = &mut self.k;
            let s = k.q.pop().expect("peeked");
            if key.time != k.cur.time {
                k.cycle_new_instant(key.time);
            }
            if k.rounds_without_progress(key.round) >= k.sc.limits.round_ceiling {
                return Err(EngineError::RoundCeiling {
                    time: key.time,
                    round: key.round,
                });
            }
            k.stats.max_round = k.stats.max_round.max(key.round);
            k.cur = Cursor {
                time: key.time,
                round: key.round,
                phase: key.phase,
            };
            k.in_round = true;
            k.cause = s.cause;
            k.dispatch(s.event);
            k.cause = None;
            if k.change_dirty {
                k.stabilize()?;
            }
        }
    }

    /// Answers requests from the last barrier. Each is applied after the decision delay.
    ///
    /// The batch is atomic: every key must name a distinct request still awaiting an answer,
    /// or the call fails and changes nothing. A batch may answer part of the barrier; the rest
    /// stay pending.
    pub fn submit(&mut self, responses: &[(DecisionKey, Choice)]) -> Result<(), EngineError> {
        let mut seen = BTreeSet::new();
        for (key, _) in responses {
            self.k.check_response(*key)?;
            if !seen.insert(*key) {
                return Err(EngineError::DuplicateKey(*key));
            }
        }
        for (key, choice) in responses {
            self.k
                .accept_response(*key, *choice)
                .expect("validated above");
        }
        Ok(())
    }

    /// Requests raised at the last barrier and not yet answered.
    pub fn pending(&self) -> &[DecisionRequest] {
        &self.k.awaiting
    }

    /// Runs the episode to its end with one policy per node, made on the node's first request.
    pub fn run<F>(&mut self, mut factory: F) -> Result<(), EngineError>
    where
        F: FnMut(&NodeInfo) -> Box<dyn Policy>,
    {
        let mut policies: BTreeMap<AssetId, Box<dyn Policy>> = BTreeMap::new();
        loop {
            match self.advance()? {
                Boundary::Terminal => return Ok(()),
                Boundary::Decisions(reqs) => {
                    let mut out = Vec::with_capacity(reqs.len());
                    for r in &reqs {
                        let info = self
                            .node_info(r.key.node)
                            .ok_or(EngineError::UnknownKey(r.key))?;
                        let p = policies.entry(r.key.node).or_insert_with(|| factory(&info));
                        out.push((r.key, p.decide(&r.record)));
                    }
                    self.submit(&out)?;
                }
            }
        }
    }

    /// A node as a policy factory sees it.
    pub fn node_info(&self, asset: AssetId) -> Option<NodeInfo> {
        let n = self.k.ix_of(asset)?;
        let spec = &self.k.sc.nodes[n];
        Some(NodeInfo {
            asset,
            role: spec.role.clone(),
            kind: spec.kind,
        })
    }

    /// The serialized state. Sinks are not part of it.
    pub fn snapshot(&self) -> Snapshot {
        let state = SnapshotState {
            kernel: &self.k,
            started: self.started,
        };
        Snapshot(serde_json::to_vec(&state).expect("kernel state serializes"))
    }

    /// An engine that continues exactly where the snapshot was taken.
    pub fn restore(s: &Snapshot) -> Result<Engine, EngineError> {
        let state: SnapshotOwned =
            serde_json::from_slice(&s.0).map_err(|e| EngineError::Snapshot(e.to_string()))?;
        Ok(Engine {
            k: state.kernel,
            started: state.started,
        })
    }

    /// The ledger chain head.
    pub fn digest(&self) -> Digest {
        self.k.ledger.digest()
    }

    pub fn ledger(&self) -> &Ledger {
        &self.k.ledger
    }

    pub fn scenario(&self) -> &Scenario {
        &self.k.sc
    }

    pub fn now(&self) -> Time {
        self.k.cur.time
    }

    pub fn is_terminal(&self) -> bool {
        self.k.finished
    }

    pub fn stats(&self) -> &Stats {
        &self.k.stats
    }

    pub fn seed(&self) -> u64 {
        self.k.seed
    }

    /// Re-keys every exogenous random draw the engine makes from now on by `salt`, so several
    /// forks of one snapshot can follow different hidden futures. Draws already made, and so
    /// everything already in the ledger, are untouched. Salt 0 restores the episode's own
    /// stream; the same salt always gives the same future. The salt is part of a snapshot.
    pub fn reseed_future(&mut self, salt: u64) {
        self.k.future_salt = salt;
    }

    /// The salt set by [`Engine::reseed_future`]; 0 when none is set.
    pub fn future_salt(&self) -> u64 {
        self.k.future_salt
    }

    /// Switches logging of exogenous draws on (with an empty log) or off. Logging observes and
    /// changes nothing: records, digests and snapshots are the same either way. A clone copies
    /// the switch and the log; a snapshot keeps neither.
    pub fn log_draws(&mut self, on: bool) {
        *self.k.draw_log.borrow_mut() = on.then(Vec::new);
    }

    /// The draws logged since logging was switched on or since the last call, oldest first.
    pub fn take_draws(&mut self) -> Vec<crate::kernel::ExogenousDraw> {
        self.k
            .draw_log
            .borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Whether every draw in `draws` falls on the same side of its threshold under `salt` as it
    /// did. The future salt reaches a run only through these draws, so when `draws` are all the
    /// exogenous draws a run made from some state, the same run under `salt` from that state,
    /// with the same choices, takes exactly the same path and ends in the same state, salt
    /// aside.
    pub fn draws_agree(&self, draws: &[crate::kernel::ExogenousDraw], salt: u64) -> bool {
        let seed = self.k.draw_seed_for(salt);
        draws.iter().all(|d| {
            (crate::rng::unit_ppm(seed, d.domain, d.a, d.b, d.c) < d.threshold_ppm) == d.below
        })
    }

    /// Credited results, by job ID.
    pub fn credits(&self) -> impl Iterator<Item = &Credit> {
        self.k.w.credits.values()
    }

    /// Results that reached ground after their job was already credited.
    pub fn duplicate_receipts(&self) -> u64 {
        self.k.w.duplicates
    }

    pub fn bytes(&self) -> &ByteCounters {
        &self.k.w.bytes
    }

    /// `sent = delivered + in flight + dropped`, including transfers on the air.
    pub fn byte_balance(&self) -> ByteBalance {
        self.k.byte_balance()
    }

    /// Energy a node has used, microjoules, as of its last load change.
    pub fn energy_used_uj(&self, asset: AssetId) -> Option<u64> {
        Some(self.k.w.nodes[self.k.ix_of(asset)?].loads.used_uj())
    }

    /// A node's operations state: mode, configuration generation, incidents and commands.
    pub fn ops_of(&self, asset: AssetId) -> Option<&crate::ops::Ops> {
        Some(&self.k.w.nodes[self.k.ix_of(asset)?].ops)
    }

    /// A ground station's operator records.
    pub fn operator_book(&self, station: AssetId) -> Option<&crate::operator::OperatorBook> {
        self.k.w.nodes[self.k.ix_of(station)?].ops.book.as_ref()
    }

    /// A node's energy store and power latches, exact as of its last settle (the end of the
    /// episode once terminal).
    pub fn power(&self, asset: AssetId) -> Option<&crate::power::Power> {
        Some(&self.k.w.nodes[self.k.ix_of(asset)?].power)
    }

    /// A node's heat store and thermal latches, exact as of its last settle.
    pub fn thermal(&self, asset: AssetId) -> Option<&crate::thermal::Thermal> {
        Some(&self.k.w.nodes[self.k.ix_of(asset)?].thermal)
    }

    /// A node's load registry and illumination.
    pub fn loads(&self, asset: AssetId) -> Option<&crate::loads::Loads> {
        Some(&self.k.w.nodes[self.k.ix_of(asset)?].loads)
    }

    #[cfg(test)]
    pub(crate) fn kernel_mut(&mut self) -> &mut Kernel {
        &mut self.k
    }

    /// A node's knowledge store as it stands now. Read before the first `advance`, it is the
    /// provisioned store a trace export starts each node's observation fold from.
    pub fn knowledge(&self, asset: AssetId) -> Option<&crate::knowledge::Knowledge> {
        Some(&self.k.w.nodes[self.k.ix_of(asset)?].know)
    }

    /// Checks the conservation and exclusivity invariants on the current state.
    pub fn check_invariants(&self) -> Result<(), String> {
        let k = &self.k;
        let b = k.byte_balance();
        if !b.holds() {
            return Err(format!("byte balance fails: {b:?}"));
        }
        for (n, node) in k.w.nodes.iter().enumerate() {
            if node.terminals_used.len() > node.terminals as usize {
                return Err(format!("{} uses more terminals than it has", node.asset));
            }
            let mut seen = BTreeSet::new();
            for l in &node.terminals_used {
                let link = &k.w.links[*l];
                if !seen.insert(*l) || !link.allocated || (link.a != n && link.b != n) {
                    return Err(format!("{} holds a terminal it should not", node.asset));
                }
            }
        }
        for (l, link) in k.w.links.iter().enumerate() {
            let held = |x: NodeIx| k.w.nodes[x].terminals_used.contains(&l);
            if link.allocated != held(link.a) || link.allocated != held(link.b) {
                return Err(format!(
                    "link {}-{} terminal allocation is inconsistent",
                    link.a_asset, link.b_asset
                ));
            }
            if link.up && !link.allocated {
                return Err(format!(
                    "link {}-{} is up without terminals",
                    link.a_asset, link.b_asset
                ));
            }
        }
        let mut finished = BTreeSet::new();
        for r in k.ledger.of_kind(RecordKind::WorkFinished) {
            if let Subject::Attempt(a) = r.subject {
                if !finished.insert(a) {
                    return Err(format!("attempt {a} finished twice"));
                }
            }
        }
        for c in k.w.credits.values() {
            if k.sc.job(c.job).is_none() {
                return Err(format!("credit for unknown {}", c.job));
            }
        }
        k.custody_census()?;
        Ok(())
    }

    /// Where each finished result stands now, in attempt order; an error names a result that
    /// was lost. See [`crate::protocol::CustodyState`].
    pub fn custody(&self) -> Result<Vec<(AttemptId, crate::protocol::CustodyState)>, String> {
        self.k.custody_census()
    }
}

#[derive(Serialize)]
struct SnapshotState<'a> {
    kernel: &'a Kernel,
    started: bool,
}

#[derive(Deserialize)]
struct SnapshotOwned {
    kernel: Kernel,
    started: bool,
}
