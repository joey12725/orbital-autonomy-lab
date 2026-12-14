//! The load registry: what each node draws, by source, and the energy it has used.
//!
//! Every subsystem that changes a draw (a worker starting or stopping, a transfer starting or
//! stopping, a decision outstanding) calls [`Kernel::loads_changed`]. Energy is integrated
//! exactly over constant-draw segments: milliwatts times microseconds is nanojoules, so the
//! total cannot depend on where commits fall.

use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::scenario::Constraint;
use oal_contract::Time;
use serde::{Deserialize, Serialize};

/// Current draw by source, milliwatts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadParts {
    pub bus: u64,
    pub payload: u64,
    pub radio: u64,
    pub inference: u64,
}

impl LoadParts {
    pub fn total(&self) -> u64 {
        self.bus + self.payload + self.radio + self.inference
    }
}

/// A node's loads and the energy used so far.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loads {
    pub parts: LoadParts,
    /// Start of the current constant-draw segment.
    pub since: Time,
    /// Energy used, nanojoules.
    pub used_nj: u64,
}

impl Loads {
    /// Energy used, microjoules, rounded down.
    pub fn used_uj(&self) -> u64 {
        self.used_nj / 1000
    }
}

impl Kernel {
    /// Closes the current constant-draw segment of node `n` at the current time.
    pub(crate) fn settle_energy(&mut self, n: NodeIx) {
        let now = self.now();
        let node = &mut self.w.nodes[n];
        let dt = now.saturating_since(node.loads.since).0.max(0) as u64;
        let draw = node.loads.parts.total();
        node.loads.used_nj = node.loads.used_nj.saturating_add(draw.saturating_mul(dt));
        node.power.integrate(draw, dt);
        node.loads.since = now;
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
        let parts = LoadParts {
            bus: node.hardware.bus_mw as u64,
            payload: node.compute.busy() as u64 * node.hardware.payload_mw as u64,
            radio: radios * node.hardware.radio_mw as u64,
            inference: if node.decide.outstanding.is_some() {
                self.sc.decision.cost_mw as u64
            } else {
                0
            },
        };
        if parts != node.loads.parts {
            self.w.nodes[n].loads.parts = parts;
            if self.w.nodes[n].power.constraint == Constraint::Modelled {
                self.change_dirty = true;
            }
        }
    }
}
