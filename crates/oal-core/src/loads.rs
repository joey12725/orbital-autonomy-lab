//! The load registry and the energy coordinator: what each node draws, by source, the
//! illumination it receives, and the glue that keeps its energy and heat stores exact.
//!
//! Every subsystem that changes a draw (a worker starting or stopping, a transfer starting or
//! stopping, a decision outstanding, the compute cell) calls [`Kernel::loads_changed`]. That
//! settles the node's stores over the segment that just ended, at the old inputs, then sets the
//! new inputs and predicts the next threshold crossing. Energy used is integrated exactly over
//! constant-draw segments: milliwatts times microseconds is nanojoules, so the total cannot
//! depend on where commits fall.
//!
//! Under modelled treatments the protective latches are evaluated in the stable-state
//! iteration ([`Kernel::settle_protection`], called from `stabilize`) before the cells are
//! recomputed, so a load change feeds back into power and heat in the same instant until
//! nothing changes. Under unconstrained treatments nothing here schedules an event or logs a
//! record.

use crate::energy::PowerParams;
use crate::event::Event;
use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use crate::scenario::{Constraint, NodeKind};
use oal_contract::{Time, PPM};
use serde::{Deserialize, Serialize};

/// Current draw by source, milliwatts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadParts {
    pub bus: u64,
    /// Busy workers times the per-worker payload draw, scaled by the compute cell, rounded up.
    pub payload: u64,
    pub radio: u64,
    pub inference: u64,
    /// Busy workers. Not a draw: the discharge cap reads it, so a worker starting while the
    /// payload is shed still counts as a change.
    pub busy: u64,
}

impl LoadParts {
    pub fn total(&self) -> u64 {
        self.bus + self.payload + self.radio + self.inference
    }
}

/// A node's loads, the energy used so far and its illumination.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loads {
    pub parts: LoadParts,
    /// Start of the current constant-draw segment.
    pub since: Time,
    /// Energy used, nanojoules.
    pub used_nj: u64,
    /// Current illumination, ppm of full sun.
    pub sun_ppm: u32,
    /// The node's illumination steps after time zero, and the next one to apply.
    pub sun_steps: Vec<(Time, u32)>,
    pub sun_next: u32,
}

impl Default for Loads {
    fn default() -> Self {
        Loads {
            parts: LoadParts::default(),
            since: Time::ZERO,
            used_nj: 0,
            sun_ppm: PPM,
            sun_steps: Vec::new(),
            sun_next: 0,
        }
    }
}

impl Loads {
    /// Energy used, microjoules, rounded down.
    pub fn used_uj(&self) -> u64 {
        self.used_nj / 1000
    }
}

impl Kernel {
    /// Node `n` has a modelled energy or heat store.
    pub(crate) fn energy_modelled(&self, n: NodeIx) -> bool {
        let node = &self.w.nodes[n];
        node.power.active || node.thermal.active
    }

    /// Closes the current constant-draw segment of node `n` at the current time.
    pub(crate) fn settle_energy(&mut self, n: NodeIx) {
        let now = self.now();
        let node = &mut self.w.nodes[n];
        let dt = now.saturating_since(node.loads.since).0.max(0) as u64;
        let draw = node.loads.parts.total();
        node.loads.used_nj = node.loads.used_nj.saturating_add(draw.saturating_mul(dt));
        node.loads.since = now;
        node.power.advance_to(now);
        node.thermal.advance_to(now);
    }

    /// Recomputes node `n`'s draw after a change in what it is doing.
    pub(crate) fn loads_changed(&mut self, n: NodeIx) {
        self.settle_energy(n);
        let node = &self.w.nodes[n];
        let radios = node
            .links
            .iter()
            .filter(|(l, _)| {
                let link = &self.w.links[*l];
                link.ch[link.dir_from(n).index()].active.is_some()
            })
            .count() as u64;
        let payload = (node.compute.busy() as u128
            * node.hardware.payload_mw as u128
            * node.compute.scale_ppm as u128)
            .div_ceil(PPM as u128) as u64;
        let parts = LoadParts {
            bus: node.hardware.bus_mw as u64,
            payload,
            radio: radios * node.hardware.radio_mw as u64,
            inference: if node.decide.outstanding.is_some() {
                self.sc.decision.cost_mw as u64
            } else {
                0
            },
            busy: node.compute.busy() as u64,
        };
        if parts != node.loads.parts {
            self.w.nodes[n].loads.parts = parts;
            if self.w.nodes[n].power.constraint == Constraint::Modelled || self.energy_modelled(n) {
                self.change_dirty = true;
            }
            if self.energy_modelled(n) {
                self.energy_inputs_changed(n);
            }
        }
    }

    /// Pushes node `n`'s current load and illumination into its stores and predicts the next
    /// crossing. The stores must be settled at the current time.
    pub(crate) fn energy_inputs_changed(&mut self, n: NodeIx) {
        let node = &mut self.w.nodes[n];
        let (load, sun) = (node.loads.parts.total(), node.loads.sun_ppm);
        if node.power.active {
            node.power.set_inputs(load, sun);
        }
        if node.thermal.active {
            node.thermal.set_inputs(load, sun);
        }
        self.repredict(n);
    }

    /// Schedules node `n`'s next power and heat crossings if they moved. A moved prediction
    /// gets a new generation; the old event is dropped as stale.
    pub(crate) fn repredict(&mut self, n: NodeIx) {
        let now = self.now();
        let node = &self.w.nodes[n];
        let p = node.power.next_edge(now);
        if node.power.active && p != node.power.edge.at {
            let e = &mut self.w.nodes[n].power.edge;
            e.gen += 1;
            e.at = p;
            let gen = e.gen;
            if let Some(t) = p {
                self.schedule(t, Event::PowerEdge { node: n, gen });
            }
        }
        let node = &self.w.nodes[n];
        let h = node.thermal.next_edge(now);
        if node.thermal.active && h != node.thermal.edge.at {
            let e = &mut self.w.nodes[n].thermal.edge;
            e.gen += 1;
            e.at = h;
            let gen = e.gen;
            if let Some(t) = h {
                self.schedule(t, Event::HeatEdge { node: n, gen });
            }
        }
    }

    /// Activates the modelled stores at episode start and schedules illumination changes.
    /// Steps at or before time zero set the initial illumination without a record.
    pub(crate) fn start_energy(&mut self) {
        let now = self.now();
        let sc = self.sc.clone();
        for n in 0..self.w.nodes.len() {
            let asset = self.asset(n);
            if self.kind(n) == NodeKind::Ground {
                continue;
            }
            let spec = sc.energy.node(asset);
            let hw = self.w.nodes[n].hardware.clone();
            if sc.treatments.power == Constraint::Modelled {
                let params = spec
                    .and_then(|e| e.power.clone())
                    .unwrap_or_else(|| PowerParams::from_hardware(&hw));
                self.w.nodes[n].power.configure(params, hw.solar_mw, now);
            }
            if sc.treatments.thermal == Constraint::Modelled {
                if let Some(t) = spec.and_then(|e| e.thermal.clone()) {
                    self.w.nodes[n].thermal.configure(t, hw.cooling_mw, now);
                }
            }
            if !self.energy_modelled(n) {
                continue;
            }
            let mut sun = PPM;
            let mut later = Vec::new();
            for (at, ppm) in sc.energy.steps_of(asset) {
                if at <= now {
                    sun = ppm;
                } else {
                    later.push((at, ppm));
                }
            }
            let loads = &mut self.w.nodes[n].loads;
            loads.sun_ppm = sun;
            loads.sun_steps = later;
            loads.sun_next = 0;
            if let Some(&(at, _)) = loads.sun_steps.first() {
                self.schedule(at, Event::Sun { node: n, step: 0 });
            }
            self.energy_inputs_changed(n);
        }
    }

    /// An illumination step for node `n`.
    pub(crate) fn on_sun(&mut self, n: NodeIx, step: u32) {
        if self.w.nodes[n].loads.sun_next != step {
            return self.stale();
        }
        self.settle_energy(n);
        let loads = &mut self.w.nodes[n].loads;
        let (_, ppm) = loads.sun_steps[step as usize];
        loads.sun_ppm = ppm;
        loads.sun_next += 1;
        let next = loads.sun_steps.get(loads.sun_next as usize).copied();
        let asset = self.asset(n);
        let mut rec = Record::new(RecordKind::IlluminationChanged, Subject::None);
        rec.actor = Some(asset);
        rec.bytes = ppm as u64;
        rec.observers = vec![asset];
        self.log(rec);
        if let Some((at, _)) = next {
            self.schedule(
                at.max(self.now()),
                Event::Sun {
                    node: n,
                    step: step + 1,
                },
            );
        }
        self.energy_inputs_changed(n);
        self.change_dirty = true;
    }

    /// Evaluates node `n`'s power and heat latches in the stable-state iteration. Picks up any
    /// load change from the previous pass first. Returns the first latch record logged, which
    /// becomes the cause of the cell changes that follow.
    pub(crate) fn settle_protection(&mut self, n: NodeIx) -> Option<u64> {
        if !self.energy_modelled(n) {
            return None;
        }
        self.loads_changed(n);
        let mut first = None;
        if self.w.nodes[n].power.active {
            first = self.settle_power(n);
        }
        if self.w.nodes[n].thermal.active {
            let t = self.settle_thermal(n);
            first = first.or(t);
        }
        self.repredict(n);
        first
    }
}
