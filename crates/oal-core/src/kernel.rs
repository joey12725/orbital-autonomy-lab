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
        if self.future_salt == 0 {
            self.seed
        } else {
            crate::rng::draw(self.seed, "future-salt", self.future_salt, 0, 0)
        }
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

    /// Runs the stable-state iteration until no cell changes.
    pub(crate) fn stabilize(&mut self) -> Result<(), EngineError> {
        for _ in 0..self.sc.limits.stabilize_passes.max(1) {
            self.change_dirty = false;
            for n in 0..self.w.nodes.len() {
                // Power and heat latches first; a latch change causes the cell change.
                let prev = self.cause;
                if let Some(c) = self.settle_protection(n) {
                    self.cause = Some(c);
                }
                self.settle_cells(n);
                self.cause = prev;
            }
            if !self.change_dirty {
                return Ok(());
            }
        }
        Err(EngineError::Unstable { time: self.now() })
    }
}
