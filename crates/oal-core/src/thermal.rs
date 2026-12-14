//! Heat. A stub with the interfaces the thermal wave fills in.
//!
//! Under an unconstrained treatment the heat store is not sensed. Under a modelled treatment
//! the stub holds the store at its initial temperature; the closed-form first-order solution,
//! the hot-limit crossing event (firing early) and the throttle request are still to come.

use crate::scenario::Constraint;
use serde::{Deserialize, Serialize};

/// Initial heat-store temperature, millikelvin.
pub const INITIAL_MK: i32 = 293_150;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Thermal {
    pub constraint: Constraint,
    pub temp_mk: i32,
}

impl Thermal {
    pub fn new(constraint: Constraint) -> Thermal {
        Thermal {
            constraint,
            temp_mk: INITIAL_MK,
        }
    }

    /// Heat-store temperature, when sensed.
    pub fn temp_mk(&self) -> Option<i32> {
        (self.constraint == Constraint::Modelled).then_some(self.temp_mk)
    }

    /// The compute scale heat allows, if it limits it.
    pub fn scale_request(&self, hot_limit_mk: i32) -> Option<u32> {
        let t = self.temp_mk()?;
        (hot_limit_mk > 0 && t >= hot_limit_mk).then_some(0)
    }
}

/// Closed-form first-order relaxation of a heat store toward `target_mk` over `dt_us` with time
/// constant `tau_us`, quantized to millikelvin. Uses `libm` so results are portable.
pub fn relax_mk(t0_mk: i32, target_mk: i32, dt_us: i64, tau_us: i64) -> i32 {
    if tau_us <= 0 {
        return target_mk;
    }
    let k = libm::exp(-(dt_us.max(0) as f64) / tau_us as f64);
    let t = target_mk as f64 + (t0_mk as f64 - target_mk as f64) * k;
    libm::round(t) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxation_is_closed_form_and_quantized() {
        assert_eq!(relax_mk(300_000, 300_000, 1_000_000, 10_000_000), 300_000);
        assert_eq!(relax_mk(310_000, 300_000, 0, 10_000_000), 310_000);
        // One time constant leaves e^-1 of the gap.
        assert_eq!(relax_mk(310_000, 300_000, 10_000_000, 10_000_000), 303_679);
        assert_eq!(relax_mk(310_000, 300_000, 5, 0), 300_000);
    }
}
