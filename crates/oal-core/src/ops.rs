//! Operations: mode, configuration generation, private faults, and the cells other subsystems
//! write.
//!
//! The compute-scale cell is the minimum of what operations (mode and faults), power and heat
//! allow. [`Kernel::settle_cells`] recomputes it in the stable-state iteration that follows any
//! change. Commands with a generation check, procedures and the lost-receipt operations come in
//! a later wave; this module is where they attach.

use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use crate::scenario::FaultEffect;
use oal_contract::{LocalEventKind, Mode, PPM};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ops {
    pub mode: Mode,
    pub config_gen: u32,
    /// Compute scale imposed by a private fault.
    pub fault_scale_ppm: u32,
}

impl Ops {
    /// The compute scale operations allow.
    pub fn scale_request(&self) -> u32 {
        match self.mode {
            Mode::Safe => 0,
            Mode::Nominal | Mode::Limited => self.fault_scale_ppm,
        }
    }
}

impl Kernel {
    /// Recomputes node `n`'s compute-scale cell from every subsystem's request.
    pub(crate) fn settle_cells(&mut self, n: NodeIx) {
        let node = &self.w.nodes[n];
        if node.compute.workers.is_empty() {
            return;
        }
        let mut want = node.ops.scale_request().min(PPM);
        if let Some(p) = node.power.scale_request() {
            want = want.min(p);
        }
        if let Some(t) = node.thermal.scale_request(node.hardware.hot_limit_mk) {
            want = want.min(t);
        }
        if want != node.compute.scale_ppm {
            self.set_compute_scale(n, want);
        }
    }

    /// Applies a private fault.
    pub(crate) fn on_fault(&mut self, n: NodeIx, index: u32) {
        let Some(f) = self.sc.private.faults.get(index as usize).cloned() else {
            return;
        };
        let mut rec = Record::new(RecordKind::FaultApplied, Subject::Fault { index });
        rec.actor = Some(self.asset(n));
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        match f.effect {
            FaultEffect::Throttle { ppm } => {
                self.w.nodes[n].ops.fault_scale_ppm = ppm.min(PPM);
                self.change_dirty = true;
            }
            FaultEffect::LinkEnable { peer, enabled } => {
                if let Some(p) = self.ix_of(peer) {
                    self.set_link_enable(n, p, enabled);
                }
            }
            FaultEffect::Mode { mode, config_gen } => {
                let ops = &mut self.w.nodes[n].ops;
                ops.mode = mode;
                ops.config_gen = config_gen;
                let mut rec = Record::new(RecordKind::ModeChanged, Subject::None);
                rec.actor = Some(self.asset(n));
                rec.bytes = config_gen as u64;
                rec.observers = vec![self.asset(n)];
                self.log(rec);
                self.local_event(n, LocalEventKind::ModeChange, None, None);
                self.advert_dirty.insert(n);
                self.change_dirty = true;
            }
        }
        self.cause = prev;
    }
}
