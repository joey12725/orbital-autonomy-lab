//! The kernel: world state, the event queue, the ledger, and the helpers every subsystem uses.
//!
//! Subsystems are `impl Kernel` blocks in their own modules. They change state only through
//! these helpers, so every change is logged with the current time, round, phase and cause.

use crate::cycle::CycleCheck;
use crate::event::{Event, EventKey, Owner, Phase, Queue, Scheduled};
use crate::ids::{LinkIx, NodeIx};
use crate::knowledge::Obs;
use crate::ledger::{Ledger, Record, RecordKind, Subject};
use crate::scenario::{NodeKind, Scenario};
use crate::world::World;
use crate::EngineError;
use oal_contract::{AssetId, DecisionRequest, LocalEventKind, Time, Trigger};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

/// One exogenous draw as it was made: its key, the threshold it was compared with, and which
/// side of the threshold it fell on ([`crate::Engine::log_draws`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExogenousDraw {
    pub domain: &'static str,
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub threshold_ppm: u32,
    pub below: bool,
}

/// Where the loop is: the instant, the round at that instant and the phase being committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cursor {
    pub time: Time,
    pub round: u32,
    pub phase: Phase,
}

/// Counters that are not part of the ledger.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stats {
    /// Events committed.
    pub events: u64,
    /// Stale predictions dropped. Counted, never logged.
    pub stale: u64,
    /// Highest round reached at any instant.
    pub max_round: u32,
    pub decisions: u64,
    /// Choices replaced by the fallback (abstained, out of range or timed out).
    pub fallbacks: u64,
    /// Choices rejected at application because they no longer fitted the state.
    pub stale_choices: u64,
    pub abstained: u64,
    pub timed_out: u64,
}

/// The complete simulation state. Cloning it forks the run; serializing it is a snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Kernel {
    pub(crate) sc: Arc<Scenario>,
    pub(crate) seed: u64,
    pub(crate) episode: u32,
    pub(crate) w: World,
    pub(crate) q: Queue,
    pub(crate) ledger: Ledger,
    pub(crate) cur: Cursor,
    /// An event of the current round has been committed and its barrier has not run.
    pub(crate) in_round: bool,
    /// Ledger sequence of the record causing the changes being made.
    pub(crate) cause: Option<u64>,
    /// Nodes whose advertisement may have changed since they last sent one.
    pub(crate) advert_dirty: BTreeSet<NodeIx>,
    /// A cell or mode changed; run the stable-state iteration.
    pub(crate) change_dirty: bool,
    /// Requests exposed at the last barrier and not yet answered.
    pub(crate) awaiting: Vec<DecisionRequest>,
    pub(crate) stats: Stats,
    pub(crate) finished: bool,
    pub(crate) cycle: CycleCheck,
    /// Neighbours beyond the record's peer bound and the alias space, logged at episode start.
    pub(crate) overflow: Vec<crate::world::PeerOverflow>,
    /// Salt that re-keys exogenous random draws made from now on (`Engine::reseed_future`).
    /// Zero keeps the episode's own draws.
    #[serde(default)]
    pub(crate) future_salt: u64,
    /// The exogenous draws made since logging was switched on ([`crate::Engine::log_draws`]).
    /// Observation only: nothing reads it back. Not part of a snapshot.
    #[serde(skip)]
    pub(crate) draw_log: std::cell::RefCell<Option<Vec<ExogenousDraw>>>,
    /// Nodes the stable-state iteration visits next ([`Kernel::stabilize`]). Not part of a
    /// snapshot: a restored or new kernel visits every node once.
    #[serde(skip)]
    pub(crate) settle_set: SettleSet,
}

/// The nodes whose visit by the stable-state iteration may change something: those an event
/// touched (its node, or both ends of its link), those whose draw changed, and those with an
/// own event due at their latches (`Loads::settle_due`). A visit of any other node is a no-op,
/// so [`Kernel::stabilize`] skips it; in debug builds it visits every node and checks that
/// (see [`settle_check`]).
#[derive(Clone, Debug)]
pub(crate) struct SettleSet {
    /// Every node is marked (a new or restored kernel).
    all: bool,
    bits: Vec<u64>,
}

impl Default for SettleSet {
    fn default() -> Self {
        SettleSet {
            all: true,
            bits: Vec::new(),
        }
    }
}

impl SettleSet {
    /// Marks node `n` for the next visit.
    pub(crate) fn mark(&mut self, n: NodeIx) {
        if self.all {
            return;
        }
        let w = n / 64;
        if w >= self.bits.len() {
            self.bits.resize(w + 1, 0);
        }
        self.bits[w] |= 1 << (n % 64);
    }

    fn expand(&mut self, len: usize) {
        if self.all {
            self.all = false;
            self.bits = vec![0; len.div_ceil(64)];
            for n in 0..len {
                self.bits[n / 64] |= 1 << (n % 64);
            }
        }
    }

    /// Unmarks node `n`; returns whether it was marked.
    fn take(&mut self, n: NodeIx, len: usize) -> bool {
        self.expand(len);
        let Some(w) = self.bits.get_mut(n / 64) else {
            return false;
        };
        let bit = 1 << (n % 64);
        let was = *w & bit != 0;
        *w &= !bit;
        was
    }

    /// Unmarks and returns the lowest marked node at or above `from`.
    fn take_from(&mut self, from: NodeIx, len: usize) -> Option<NodeIx> {
        self.expand(len);
        let mut wi = from / 64;
        let mut mask = u64::MAX.checked_shl((from % 64) as u32).unwrap_or(0);
        while let Some(w) = self.bits.get_mut(wi) {
            let hit = *w & mask;
            if hit != 0 {
                let b = hit.trailing_zeros() as usize;
                *w &= !(1 << b);
                return Some(wi * 64 + b);
            }
            wi += 1;
            mask = u64::MAX;
        }
        None
    }
}

/// Whether [`Kernel::stabilize`] runs the full scan of every node and checks that each node it
/// would have skipped changed nothing, panicking otherwise. On in debug builds unless the
/// environment sets `OAL_SETTLE_CHECK=0`; never in release builds.
pub(crate) fn settle_check() -> bool {
    #[cfg(debug_assertions)]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("OAL_SETTLE_CHECK").map_or(true, |v| v != "0"))
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}

impl Kernel {
    pub(crate) fn now(&self) -> Time {
        self.cur.time
    }

    /// The seed every exogenous random draw is keyed by. It is the episode seed until
    /// `Engine::reseed_future` sets a nonzero salt; from then on draws come from a stream keyed
    /// by the seed and the salt, so forks of one snapshot can differ in their hidden future
    /// while every draw already made stays as it was. Only the seed changes: each draw keeps its
    /// own semantic key, so under any salt one draw cannot shift another.
    pub(crate) fn draw_seed(&self) -> u64 {
        self.draw_seed_for(self.future_salt)
    }

    /// [`Kernel::draw_seed`] under `salt`.
    pub(crate) fn draw_seed_for(&self, salt: u64) -> u64 {
        if salt == 0 {
            self.seed
        } else {
            crate::rng::draw(self.seed, "future-salt", salt, 0, 0)
        }
    }

    /// Whether an exogenous draw keyed by `(domain, a, b, c)` falls below `threshold_ppm`: the
    /// only way the future salt reaches a run. Logged when draw logging is on.
    pub(crate) fn exogenous_below(
        &self,
        domain: &'static str,
        a: u64,
        b: u64,
        c: u64,
        threshold_ppm: u32,
    ) -> bool {
        let below = self.exogenous_ppm(domain, a, b, c) < threshold_ppm;
        if let Some(log) = self.draw_log.borrow_mut().as_mut() {
            log.push(ExogenousDraw {
                domain,
                a,
                b,
                c,
                threshold_ppm,
                below,
            });
        }
        below
    }

    /// An exogenous draw in `0..1_000_000` made during the run, keyed by `(domain, a, b, c)`
    /// under [`Kernel::draw_seed`]. Every random draw the kernel makes after the epoch goes
    /// through here, so the future salt reaches all of them. (Draws made while the world is
    /// built, such as the peer-alias permutation, use the episode seed and are not exogenous.)
    pub(crate) fn exogenous_ppm(&self, domain: &str, a: u64, b: u64, c: u64) -> u32 {
        crate::rng::unit_ppm(self.draw_seed(), domain, a, b, c)
    }

    pub(crate) fn asset(&self, n: NodeIx) -> AssetId {
        self.w.nodes[n].asset
    }

    pub(crate) fn kind(&self, n: NodeIx) -> NodeKind {
        self.w.nodes[n].kind
    }

    /// Appends a record stamped with the cursor and, unless set, the current cause.
    pub(crate) fn log(&mut self, mut rec: Record) -> u64 {
        rec.time = self.cur.time;
        rec.round = self.cur.round;
        rec.phase = self.cur.phase;
        if rec.cause.is_none() {
            rec.cause = self.cause;
        }
        self.ledger.append(rec)
    }

    /// Drops a stale prediction: counted, never logged.
    pub(crate) fn stale(&mut self) {
        self.stats.stale += 1;
        self.w.stale += 1;
    }

    /// Folds an observation into node `n`'s knowledge.
    pub(crate) fn observe(&mut self, n: NodeIx, obs: Obs) {
        let now = self.now();
        // Passive: the ledger forwards it to a sink when capture is full, and returns nothing.
        self.ledger
            .trace_observation(self.w.nodes[n].asset, now, &obs);
        self.w.nodes[n].know.observe(now, obs);
    }

    /// Remembers a local event in node `n`'s history.
    pub(crate) fn local_event(
        &mut self,
        n: NodeIx,
        kind: LocalEventKind,
        peer: Option<u8>,
        job: Option<crate::ids::JobId>,
    ) {
        if self.kind(n) == NodeKind::Ground {
            return;
        }
        self.observe(n, Obs::Event { kind, peer, job });
    }

    /// Marks node `n` for a decision at the next barrier. The first trigger since the node's
    /// previous decision is the one the record reports, and the record that caused it is the
    /// cause of the decision.
    pub(crate) fn trigger(&mut self, n: NodeIx, t: Trigger) {
        if self.kind(n) == NodeKind::Ground {
            return;
        }
        let cause = self.cause;
        let d = &mut self.w.nodes[n].decide;
        d.dirty = true;
        if d.trigger.is_none() {
            d.trigger = Some(t);
            d.trigger_cause = cause;
        }
    }

    fn node_owner(&mut self, n: NodeIx) -> (Owner, u64) {
        let node = &mut self.w.nodes[n];
        node.seq += 1;
        (Owner::Node(node.asset), node.seq)
    }

    fn link_owner(&mut self, l: LinkIx) -> (Owner, u64) {
        let link = &mut self.w.links[l];
        link.seq += 1;
        (Owner::Link(link.a_asset, link.b_asset), link.seq)
    }

    /// Schedules an event. A consequence at the current instant in a phase not yet reached
    /// joins this round; one in a phase already processed joins the next round.
    ///
    /// An event due before the current instant is an engine fault in every build: validation
    /// refuses negative durations, so no scenario can cause one.
    pub(crate) fn schedule(&mut self, at: Time, event: Event) {
        assert!(
            at >= self.cur.time,
            "{} scheduled at {at}, before the current instant {}",
            event.name(),
            self.cur.time
        );
        let phase = event.phase();
        let round = if at > self.cur.time {
            0
        } else if phase > self.cur.phase {
            self.cur.round
        } else {
            self.cur.round + 1
        };
        let ((owner, seq), subject) = match &event {
            Event::WorkDone { node, worker, .. } => (self.node_owner(*node), *worker as u64),
            Event::TxDone { link, dir, .. } => (self.link_owner(*link), dir.index() as u64),
            Event::WindowClose { link, window } | Event::WindowOpen { link, window } => {
                (self.link_owner(*link), *window as u64)
            }
            Event::SlotEdge { link, window, edge } => (
                self.link_owner(*link),
                ((*window as u64) << 32) | *edge as u64,
            ),
            Event::Acquired { link, .. } => (self.link_owner(*link), 0),
            Event::Fault { node, index } => (self.node_owner(*node), *index as u64),
            Event::Release { node, job } => {
                let id = self.sc.jobs[*job as usize].id.0;
                (self.node_owner(*node), id)
            }
            Event::Arrive { link, dir, msg } => {
                let to = self.w.links[*link].to_node(*dir);
                ((Owner::Node(self.asset(to)), msg.seq), msg.sender.0 as u64)
            }
            Event::Timer { node, id } => (self.node_owner(*node), *id as u64),
            Event::Apply { node, seq } => (self.node_owner(*node), *seq as u64),
            Event::OpsApply { node, id } => (self.node_owner(*node), *id as u64),
            Event::Sun { node, step } => (self.node_owner(*node), *step as u64),
            Event::PowerEdge { node, .. } | Event::HeatEdge { node, .. } => {
                (self.node_owner(*node), 0)
            }
            Event::Dwell { node, latch, .. } => (self.node_owner(*node), *latch as u64),
            Event::Forecast { node, station } => (self.node_owner(*node), station.0 as u64),
        };
        let key = EventKey {
            time: at,
            round,
            phase,
            kind: event.kind_code(),
            owner,
            subject,
            seq,
        };
        self.q.push(Scheduled {
            key,
            event,
            cause: self.cause,
        });
    }

    /// Commits one event.
    pub(crate) fn dispatch(&mut self, event: Event) {
        self.cycle_note_event(&event);
        self.mark_touched(&event);
        self.stats.events += 1;
        match event {
            Event::WorkDone { node, worker, gen } => self.on_work_done(node, worker, gen),
            Event::TxDone { link, dir, gen } => self.on_tx_done(link, dir, gen),
            Event::WindowClose { link, window } => self.on_window_close(link, window),
            Event::SlotEdge { link, window, .. } => self.on_slot_edge(link, window),
            Event::WindowOpen { link, window } => self.on_window_open(link, window),
            Event::Acquired { link, gen } => self.on_acquired(link, gen),
            Event::Fault { node, index } => self.on_fault(node, index),
            Event::Release { node, job } => self.on_release(node, job as usize),
            Event::Arrive { link, dir, msg } => self.on_arrive(link, dir, *msg),
            Event::Timer { node, id } => self.on_timer(node, id),
            Event::Apply { node, seq } => self.on_apply(node, seq),
            Event::OpsApply { node, id } => self.on_ops_apply(node, id),
            Event::Sun { node, step } => self.on_sun(node, step),
            Event::PowerEdge { node, gen } => self.on_power_edge(node, gen),
            Event::HeatEdge { node, gen } => self.on_heat_edge(node, gen),
            Event::Dwell { node, latch, gen } => self.on_dwell(node, latch, gen),
            Event::Forecast { node, station } => self.on_forecast(node, station),
        }
    }

    /// Delivers the forecast issue for `station` that ground issues now to node `n`. The node's
    /// route and advertisement may change, and a result waiting for a route may now have one.
    fn on_forecast(&mut self, n: NodeIx, station: AssetId) {
        let now = self.now();
        let asset = self.asset(n);
        let Some(issue) = crate::world::forecast_issues(&self.sc, asset)
            .into_iter()
            .find(|i| i[0].station == station && i[0].issued == now)
        else {
            return self.stale();
        };
        let mut rec = Record::new(RecordKind::ForecastReceived, Subject::None);
        rec.actor = Some(asset);
        rec.peer = Some(station);
        rec.sampled = Some(now);
        rec.received = Some(now);
        rec.bytes = issue.len() as u64;
        rec.observers = vec![asset];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        let closes: Vec<Time> = issue.iter().map(|f| f.closes).collect();
        self.observe(n, Obs::Forecast { issue });
        for c in closes {
            // The forecast stops counting just after its close.
            self.set_timer(
                n,
                c.saturating_add(oal_contract::Dur(1)),
                crate::timers::TimerKind::ForecastClosed,
            );
        }
        // The forecast set changed, as when one closes: advertise the route and send any result
        // that was waiting for one.
        self.protocol_on_timer(n, crate::timers::TimerKind::ForecastClosed);
        // Return-plan sends follow the node's own current forecasts.
        self.plan_rearm(n);
        self.cause = prev;
    }

    /// The node index of an asset.
    pub(crate) fn ix_of(&self, asset: AssetId) -> Option<NodeIx> {
        self.w.index.get(&asset).copied()
    }

    /// Marks the nodes an event touches for the stable-state iteration: its node, or both
    /// ends of its link.
    fn mark_touched(&mut self, event: &Event) {
        match *event {
            Event::WorkDone { node, .. }
            | Event::Fault { node, .. }
            | Event::Release { node, .. }
            | Event::Timer { node, .. }
            | Event::Apply { node, .. }
            | Event::OpsApply { node, .. }
            | Event::Sun { node, .. }
            | Event::PowerEdge { node, .. }
            | Event::HeatEdge { node, .. }
            | Event::Dwell { node, .. }
            | Event::Forecast { node, .. } => self.settle_set.mark(node),
            Event::TxDone { link, .. }
            | Event::WindowClose { link, .. }
            | Event::SlotEdge { link, .. }
            | Event::WindowOpen { link, .. }
            | Event::Acquired { link, .. }
            | Event::Arrive { link, .. } => {
                let (a, b) = (self.w.links[link].a, self.w.links[link].b);
                self.settle_set.mark(a);
                self.settle_set.mark(b);
            }
        }
    }

    /// Runs the stable-state iteration until no cell changes. Each pass visits, in ascending
    /// node order, the nodes of [`SettleSet`]; a node marked during a pass is visited later in
    /// the same pass if it comes after the node being visited, else in the next pass. That is
    /// the full scan of every node with the no-op visits left out: the records, their order and
    /// the number of passes are the full scan's. In debug builds the full scan itself runs and
    /// every visit of an unmarked node is checked to be a no-op ([`settle_check`]).
    pub(crate) fn stabilize(&mut self) -> Result<(), EngineError> {
        let len = self.w.nodes.len();
        let check = settle_check();
        for _ in 0..self.sc.limits.stabilize_passes.max(1) {
            self.change_dirty = false;
            if check {
                for n in 0..len {
                    let marked = self.settle_set.take(n, len);
                    let acted = self.settle_node(n);
                    assert!(
                        marked || !acted,
                        "settle check: node {n} ({}) changed at {} round {} without being marked",
                        self.asset(n),
                        self.now(),
                        self.cur.round
                    );
                }
            } else {
                let mut from = 0;
                while let Some(n) = self.settle_set.take_from(from, len) {
                    self.settle_node(n);
                    from = n + 1;
                }
            }
            if !self.change_dirty {
                return Ok(());
            }
        }
        Err(EngineError::Unstable { time: self.now() })
    }

    /// One visit of the stable-state iteration to node `n`. Returns whether it changed
    /// anything: a draw picked up, latches evaluated, the compute scale set or a record logged.
    fn settle_node(&mut self, n: NodeIx) -> bool {
        let scale = self.w.nodes[n].compute.scale_ppm;
        let records = self.ledger.appended();
        // Power and heat latches first; a latch change causes the cell change.
        let prev = self.cause;
        let (first, acted) = self.settle_protection(n);
        if let Some(c) = first {
            self.cause = Some(c);
        }
        self.settle_cells(n);
        self.cause = prev;
        let acted = acted
            || self.w.nodes[n].compute.scale_ppm != scale
            || self.ledger.appended() != records;
        if acted {
            // The next pass picks up what this visit changed (a compute scale set here changes
            // the draw only at the next visit), as the full scan would.
            self.settle_set.mark(n);
        }
        acted
    }
}

#[cfg(test)]
mod tests {
    use super::SettleSet;

    #[test]
    fn the_settle_set_yields_marked_nodes_in_ascending_order_once() {
        // A new set holds every node.
        let mut s = SettleSet::default();
        let all: Vec<_> = std::iter::from_fn(|| s.take_from(0, 130)).collect();
        assert_eq!(all, (0..130).collect::<Vec<_>>());
        assert_eq!(s.take_from(0, 130), None);
        // Marks across word boundaries come back in order; a node below the cursor waits.
        for n in [129, 3, 64, 63, 0] {
            s.mark(n);
        }
        assert_eq!(s.take_from(4, 130), Some(63));
        s.mark(5);
        assert_eq!(s.take_from(64, 130), Some(64));
        assert_eq!(s.take_from(65, 130), Some(129));
        assert_eq!(s.take_from(130, 130), None);
        let rest: Vec<_> = std::iter::from_fn(|| s.take_from(0, 130)).collect();
        assert_eq!(rest, [0, 3, 5]);
        s.mark(7);
        assert!(!s.take(6, 130));
        assert!(s.take(7, 130));
        assert!(!s.take(7, 130));
    }
}
