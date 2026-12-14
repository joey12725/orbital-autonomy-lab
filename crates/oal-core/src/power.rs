//! Power. A stub with the interfaces the power wave fills in.
//!
//! Under an unconstrained treatment the battery is not sensed and never limits anything. Under a
//! modelled treatment the battery integrates `solar - draw` exactly at every load change, and
//! the stable-state iteration stops the payload (compute scale 0) while the state of charge is
//! below reserve. Not yet modelled: eclipse, and predicted reserve-crossing events (a crossing
//! is noticed only at the next load change; it should be scheduled, firing early).

use crate::scenario::{Constraint, Hardware};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Power {
    pub constraint: Constraint,
    pub capacity_nj: u64,
    pub stored_nj: u64,
    pub solar_mw: u64,
    pub reserve_ppm: u32,
}

impl Power {
    pub fn new(constraint: Constraint, hw: &Hardware) -> Power {
        let capacity_nj = hw.battery_uj.saturating_mul(1000);
        Power {
            constraint,
            capacity_nj,
            stored_nj: capacity_nj,
            solar_mw: hw.solar_mw,
            reserve_ppm: hw.reserve_ppm,
        }
    }

    /// Integrates one constant segment of `dt_us` microseconds at `draw_mw`.
    pub fn integrate(&mut self, draw_mw: u64, dt_us: u64) {
        if self.constraint != Constraint::Modelled {
            return;
        }
        let gain = self.solar_mw.saturating_mul(dt_us);
        let loss = draw_mw.saturating_mul(dt_us);
        self.stored_nj = if gain >= loss {
            self.stored_nj
                .saturating_add(gain - loss)
                .min(self.capacity_nj)
        } else {
            self.stored_nj.saturating_sub(loss - gain)
        };
    }

    /// State of charge in parts per million, when sensed.
    pub fn soc_ppm(&self) -> Option<u32> {
        if self.constraint != Constraint::Modelled || self.capacity_nj == 0 {
            return None;
        }
        Some((self.stored_nj as u128 * 1_000_000 / self.capacity_nj as u128) as u32)
    }

    /// The compute scale power allows, if it limits it.
    pub fn scale_request(&self) -> Option<u32> {
        let soc = self.soc_ppm()?;
        (soc < self.reserve_ppm).then_some(0)
    }
}
