//! Heat: one first-order store per node, closed-form between events, with a throttle and a
//! trip.
//!
//! `C dT/dt = Q_internal + Q_external × sunlit - G (T - T_sink)`. `Q_internal` is the node's
//! whole electrical load, all of which ends as heat. `G = cooling / (T_hot - T_sink)` reads the
//! sampled cooling capacity as rejection at the hot limit. With constant inputs the store
//! relaxes toward `T_inf = T_sink + Q / G` with time constant `τ = C / G`:
//! `T(t) = T_inf + (T_0 - T_inf) e^(-t/τ)`. A crossing of `T_th` lies at
//! `t = τ ln((T_inf - T_0) / (T_inf - T_th))`, computed with `libm`.
//!
//! The state is `f64`, and every ledger record carries it rounded to millikelvin. Scheduling is
//! conservative. A rising (protective) crossing is predicted early: the floor of the closed
//! form, shortened by one microsecond and a relative 10^-9. When it fires the latch engages if
//! the threshold is reached now or within the next microsecond; otherwise the crossing is
//! predicted again from the new state, never later than it truly is. A falling (beneficial)
//! crossing is predicted late.
//!
//! | Latch | Enters | Effect | Leaves |
//! |---|---|---|---|
//! | Throttle | `T ≥ T_hot` | compute cell at most `throttle` | `T ≤ T_recover`, not in the instant it entered |
//! | Trip | `T ≥ T_crit` | payload off | only through [`Kernel::thermal_trip_reset`], a procedure hook, once `T ≤ T_recover` |

use crate::energy::ThermalParams;
use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use crate::power::Prediction;
use crate::scenario::Constraint;
use oal_contract::{Time, PPM};
use serde::{Deserialize, Serialize};

/// Initial heat-store temperature when no parameters say otherwise, millikelvin.
pub const INITIAL_MK: i32 = 293_150;

/// Tolerance of the lateness check, kelvin. Floating evaluation of the same closed form at two
/// instants can differ by far less than this.
pub const LATE_TOLERANCE_K: f64 = 1e-6;

/// An `f64` compared by bit pattern, so states that hold one stay `Eq`. It serializes as its
/// bit pattern, so a snapshot restores the exact value.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(into = "u64", from = "u64")]
pub struct Bits(pub f64);

impl From<Bits> for u64 {
    fn from(b: Bits) -> u64 {
        b.0.to_bits()
    }
}

impl From<u64> for Bits {
    fn from(u: u64) -> Bits {
        Bits(f64::from_bits(u))
    }
}

impl PartialEq for Bits {
    fn eq(&self, o: &Self) -> bool {
        self.0.to_bits() == o.0.to_bits()
    }
}

impl Eq for Bits {}

/// A thermal latch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeatLatch {
    pub on: bool,
    pub changed: Option<Time>,
    /// The record that engaged the latch; the cause of the record that clears it.
    pub record: Option<u64>,
}

/// A node's heat store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Thermal {
    pub constraint: Constraint,
    /// The node has a modelled heat store.
    pub active: bool,
    pub params: Option<ThermalParams>,
    pub cooling_mw: u64,
    pub since: Time,
    /// Temperature at `since`, kelvin.
    pub temp_k: Bits,
    pub load_mw: u64,
    pub sun_ppm: u32,
    /// Heat absorbed and rejected since the start, joules.
    pub heat_in_j: Bits,
    pub heat_out_j: Bits,
    pub throttle: HeatLatch,
    pub trip: HeatLatch,
    pub edge: Prediction,
    /// Protective crossings found already passed by more than [`LATE_TOLERANCE_K`] when the
    /// store was settled. Always zero unless scheduling is wrong.
    pub late: u64,
}

impl Thermal {
    /// An inactive store. [`Thermal::configure`] activates it under a modelled treatment.
    pub fn new(constraint: Constraint) -> Thermal {
        Thermal {
            constraint,
            active: false,
            params: None,
            cooling_mw: 0,
            since: Time::ZERO,
            temp_k: Bits(INITIAL_MK as f64 / 1000.0),
            load_mw: 0,
            sun_ppm: PPM,
            heat_in_j: Bits(0.0),
            heat_out_j: Bits(0.0),
            throttle: HeatLatch::default(),
            trip: HeatLatch::default(),
            edge: Prediction::default(),
            late: 0,
        }
    }

    /// Activates the store at `now`.
    pub fn configure(&mut self, params: ThermalParams, cooling_mw: u64, now: Time) {
        self.temp_k = Bits(params.initial_mk as f64 / 1000.0);
        self.params = Some(params);
        self.cooling_mw = cooling_mw;
        self.since = now;
        self.active = cooling_mw > 0;
    }

    fn p(&self) -> &ThermalParams {
        self.params.as_ref().expect("active stores have parameters")
    }

    /// Conductance to the sink, watts per kelvin.
    pub fn conductance(&self) -> f64 {
        let p = self.p();
        self.cooling_mw as f64 / (p.hot_mk - p.sink_mk) as f64
    }

    /// Total heat input, watts.
    pub fn heat_w(&self) -> f64 {
        let ext = self.p().external_mw as f64 * self.sun_ppm as f64 / PPM as f64;
        (self.load_mw as f64 + ext) / 1000.0
    }

    fn sink_k(&self) -> f64 {
        self.p().sink_mk as f64 / 1000.0
    }

    /// The temperature the store relaxes toward, kelvin.
    pub fn t_inf(&self) -> f64 {
        self.sink_k() + self.heat_w() / self.conductance()
    }

    /// Time constant, seconds.
    pub fn tau_s(&self) -> f64 {
        self.p().heat_capacity_j_per_k as f64 / self.conductance()
    }

    /// Temperature `dt_us` after `since` with the current inputs, kelvin.
    pub fn temp_after(&self, dt_us: i64) -> f64 {
        let tinf = self.t_inf();
        let k = libm::exp(-(dt_us.max(0) as f64) / 1e6 / self.tau_s());
        tinf + (self.temp_k.0 - tinf) * k
    }

    /// Temperature at `now`, millikelvin, when sensed.
    pub fn temp_mk_at(&self, now: Time) -> Option<i32> {
        if !self.active {
            return None;
        }
        let t = self.temp_after(now.saturating_since(self.since).0);
        Some(libm::round(t * 1000.0) as i32)
    }

    /// Temperature at the last settle, millikelvin, when sensed.
    pub fn temp_mk(&self) -> Option<i32> {
        self.temp_mk_at(self.since)
    }

    /// Sets the constant inputs of the next segment. Settle first.
    pub fn set_inputs(&mut self, load_mw: u64, sun_ppm: u32) {
        self.load_mw = load_mw;
        self.sun_ppm = sun_ppm;
    }

    /// Integrates the current segment up to `now`, accumulating heat in and out.
    pub fn advance_to(&mut self, now: Time) {
        let dt = now.saturating_since(self.since).0.max(0);
        self.since = now.max(self.since);
        if !self.active || dt == 0 {
            return;
        }
        let (g, q, tinf, tau) = (
            self.conductance(),
            self.heat_w(),
            self.t_inf(),
            self.tau_s(),
        );
        let dt_s = dt as f64 / 1e6;
        let k = libm::exp(-dt_s / tau);
        let t0 = self.temp_k.0;
        let t1 = tinf + (t0 - tinf) * k;
        self.heat_in_j.0 += q * dt_s;
        self.heat_out_j.0 += g * ((tinf - self.sink_k()) * dt_s + (t0 - tinf) * tau * (1.0 - k));
        let p = self.p();
        let (hot, crit) = (p.hot_mk as f64 / 1000.0, p.crit_mk as f64 / 1000.0);
        if !self.throttle.on && t1 > hot + LATE_TOLERANCE_K {
            self.late += 1;
        }
        if !self.trip.on && t1 > crit + LATE_TOLERANCE_K {
            self.late += 1;
        }
        self.temp_k = Bits(t1);
    }

    /// The threshold `th_k` is reached now or within the next microsecond.
    pub fn reached_high(&self, th_k: f64) -> bool {
        self.temp_k.0 >= th_k || self.temp_after(1) >= th_k
    }

    /// Microseconds until a rising store reaches `th_k`, predicted early.
    fn rise_us(&self, th_k: f64) -> Option<i64> {
        let (t0, tinf) = (self.temp_k.0, self.t_inf());
        if t0 >= th_k {
            return Some(0);
        }
        if tinf <= th_k {
            return None;
        }
        let s = self.tau_s() * libm::log((tinf - t0) / (tinf - th_k));
        let us = libm::floor(s * 1e6 * (1.0 - 1e-9)) - 1.0;
        Some(if us.is_finite() && us < 9e15 {
            us.max(0.0) as i64
        } else {
            i64::MAX / 4
        })
    }

    /// Microseconds until a falling store reaches `th_k`, predicted late.
    fn fall_us(&self, th_k: f64) -> Option<i64> {
        let (t0, tinf) = (self.temp_k.0, self.t_inf());
        if t0 <= th_k {
            return Some(0);
        }
        if tinf >= th_k {
            return None;
        }
        let s = self.tau_s() * libm::log((t0 - tinf) / (th_k - tinf));
        let us = libm::ceil(s * 1e6 * (1.0 + 1e-9)) + 1.0;
        (us.is_finite() && us < 9e15).then_some(us as i64)
    }

    /// The next instant at which a latch may change with the inputs unchanged.
    pub fn next_edge(&self, now: Time) -> Option<Time> {
        if !self.active {
            return None;
        }
        let p = self.p();
        let mk = |x: i32| x as f64 / 1000.0;
        let mut best: Option<i64> = None;
        let mut take = |d: Option<i64>| {
            if let Some(d) = d {
                best = Some(best.map_or(d, |b: i64| b.min(d)));
            }
        };
        for (on, th) in [
            (self.throttle.on, mk(p.hot_mk)),
            (self.trip.on, mk(p.crit_mk)),
        ] {
            if !on {
                // A prediction that fired without the threshold in reach tries again one
                // microsecond on, which is still no later than the crossing.
                take(self.rise_us(th).map(|d| {
                    if d == 0 && !self.reached_high(th) {
                        1
                    } else {
                        d
                    }
                }));
            }
        }
        if self.throttle.on {
            take(self.fall_us(mk(p.recover_mk)).map(|d| {
                if d == 0 && self.throttle.changed == Some(now) {
                    1
                } else {
                    d
                }
            }));
        }
        let d = best?;
        Some(Time(now.0.saturating_add(d)))
    }

    /// The compute scale heat allows, if it limits it. The latches decide; the argument is the
    /// hardware hot limit the record reports and is not consulted.
    pub fn scale_request(&self, _hot_limit_mk: i32) -> Option<u32> {
        if !self.active {
            return None;
        }
        if self.trip.on {
            Some(0)
        } else if self.throttle.on {
            Some(self.p().throttle_ppm)
        } else {
            None
        }
    }
}

impl Kernel {
    fn thermal_record(&mut self, n: NodeIx, kind: RecordKind) -> u64 {
        let asset = self.asset(n);
        let mut rec = Record::new(kind, Subject::None);
        rec.actor = Some(asset);
        rec.bytes = self.w.nodes[n].thermal.temp_mk().unwrap_or(0).max(0) as u64;
        rec.observers = vec![asset];
        self.change_dirty = true;
        self.log(rec)
    }

    /// Evaluates node `n`'s thermal latches at the current instant from the settled store.
    /// Returns the first record logged.
    pub(crate) fn settle_thermal(&mut self, n: NodeIx) -> Option<u64> {
        let now = self.now();
        let mut first = None;
        let th = &self.w.nodes[n].thermal;
        let p = th.p().clone();
        let mk = |x: i32| x as f64 / 1000.0;
        if !th.trip.on && th.reached_high(mk(p.crit_mk)) {
            let seq = self.thermal_record(n, RecordKind::ThermalTripped);
            self.w.nodes[n].thermal.trip = HeatLatch {
                on: true,
                changed: Some(now),
                record: Some(seq),
            };
            first = first.or(Some(seq));
        }
        let th = &self.w.nodes[n].thermal;
        if !th.throttle.on && th.reached_high(mk(p.hot_mk)) {
            let seq = self.thermal_record(n, RecordKind::ThermalThrottled);
            self.w.nodes[n].thermal.throttle = HeatLatch {
                on: true,
                changed: Some(now),
                record: Some(seq),
            };
            first = first.or(Some(seq));
        }
        let th = &self.w.nodes[n].thermal;
        if th.throttle.on && th.throttle.changed != Some(now) && th.temp_k.0 <= mk(p.recover_mk) {
            let prev = std::mem::replace(&mut self.cause, th.throttle.record);
            let seq = self.thermal_record(n, RecordKind::ThermalRecovered);
            self.cause = prev;
            self.w.nodes[n].thermal.throttle = HeatLatch {
                on: false,
                changed: Some(now),
                record: None,
            };
            first = first.or(Some(seq));
        }
        first
    }

    /// A thermal crossing prediction fired.
    pub(crate) fn on_heat_edge(&mut self, n: NodeIx, gen: u64) {
        let th = &self.w.nodes[n].thermal;
        if !th.active || th.edge.gen != gen {
            return self.stale();
        }
        self.w.nodes[n].thermal.edge.at = None;
        self.settle_energy(n);
        self.w.nodes[n].loads.settle_due = true;
        self.change_dirty = true;
    }

    /// The procedure hook that clears a thermal trip. It succeeds only once the store has
    /// cooled to the recovery temperature; returns whether the trip cleared.
    #[allow(dead_code)]
    pub(crate) fn thermal_trip_reset(&mut self, n: NodeIx) -> bool {
        self.settle_energy(n);
        let th = &self.w.nodes[n].thermal;
        if !th.active || !th.trip.on {
            return false;
        }
        if th.temp_k.0 > th.p().recover_mk as f64 / 1000.0 {
            return false;
        }
        let prev = std::mem::replace(&mut self.cause, th.trip.record);
        self.thermal_record(n, RecordKind::ThermalTripCleared);
        self.cause = prev;
        self.w.nodes[n].thermal.trip = HeatLatch {
            on: false,
            changed: Some(self.now()),
            record: None,
        };
        self.w.nodes[n].loads.settle_due = true;
        self.repredict(n);
        true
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

    fn store(load_mw: u64, initial_mk: i32) -> Thermal {
        let mut t = Thermal::new(Constraint::Modelled);
        t.configure(
            ThermalParams {
                heat_capacity_j_per_k: 2_000_000,
                sink_mk: 250_000,
                hot_mk: 330_000,
                recover_mk: 320_000,
                crit_mk: 345_000,
                initial_mk,
                external_mw: 0,
                throttle_ppm: 500_000,
            },
            160_000_000,
            Time::ZERO,
        );
        t.set_inputs(load_mw, PPM);
        t
    }

    #[test]
    fn rising_predictions_are_early_and_falling_ones_late() {
        // 180 kW against G = 2 kW/K: T_inf = 250 + 90 = 340 K, tau = 1000 s.
        let t = store(180_000_000, 300_000);
        assert!((t.t_inf() - 340.0).abs() < 1e-12);
        assert!((t.tau_s() - 1000.0).abs() < 1e-9);
        let edge = t.next_edge(Time::ZERO).unwrap();
        // Exact crossing of 330 K: 1000 s × ln(40 / 10).
        let exact_us = 1000.0 * libm::log(4.0) * 1e6;
        assert!((edge.0 as f64) <= exact_us);
        assert!(exact_us - (edge.0 as f64) < 1e-9 * exact_us + 3.0);
        let mut s = t.clone();
        s.advance_to(edge);
        assert!(s.temp_k.0 <= 330.0);
        // Cooling from 335 K with no load toward 250 K crosses 320 K at 1000 s × ln(85 / 70);
        // the prediction lies at or after it.
        let mut c = store(0, 335_000);
        c.throttle.on = true;
        let edge = c.next_edge(Time::ZERO).unwrap();
        let exact_us = 1000.0 * libm::log(85.0 / 70.0) * 1e6;
        assert!(edge.0 as f64 >= exact_us);
        c.advance_to(edge);
        assert!(c.temp_k.0 <= 320.0);
    }

    #[test]
    fn heat_balance_closes() {
        let mut t = store(180_000_000, 300_000);
        let start = t.temp_k.0;
        let mut now = 0i64;
        for (i, load) in [180_000_000u64, 20_000_000, 100_000_000, 0, 150_000_000]
            .iter()
            .enumerate()
        {
            t.set_inputs(*load, if i % 2 == 0 { PPM } else { 0 });
            now += 377_000_000 + i as i64 * 1_234_567;
            t.advance_to(Time(now));
        }
        let stored = 2_000_000.0 * (t.temp_k.0 - start);
        let net = t.heat_in_j.0 - t.heat_out_j.0;
        assert!(
            (stored - net).abs() <= 1e-9 * t.heat_in_j.0,
            "{stored} vs {net}"
        );
    }

    struct Abstain;

    impl oal_contract::Policy for Abstain {
        fn name(&self) -> &str {
            "abstain"
        }
        fn decide(&mut self, _: &oal_contract::LocalRecord) -> oal_contract::Choice {
            oal_contract::Choice::abstain()
        }
    }

    /// A node that starts above its critical temperature trips at time zero; the trip
    /// survives cooling and clears only through the procedure hook, once below `T_recover`.
    fn tripped(horizon_s: i64) -> crate::engine::Engine {
        use crate::energy::NodeEnergy;
        use crate::fixture::Builder;
        use crate::scenario::Treatments;
        use oal_contract::AssetId;
        let h = Time::secs(horizon_s);
        let mut b = Builder::new("trip", h);
        b.compute(1, "X", 60, 1, 1);
        b.job(1, 1, Time::ZERO, h, 1_000, 1_000);
        let mut sc = b.build();
        sc.jobs[0].work *= 1_000;
        sc.treatments = Treatments {
            power: Constraint::Unconstrained,
            thermal: Constraint::Modelled,
        };
        let hw = &mut sc.nodes[0].hardware;
        hw.bus_mw = 10_000_000;
        hw.payload_mw = 135_000_000;
        hw.cooling_mw = 160_000_000;
        hw.hot_limit_mk = 330_000;
        sc.energy.nodes.push(NodeEnergy {
            asset: AssetId(1),
            power: None,
            thermal: Some(ThermalParams {
                heat_capacity_j_per_k: 2_000_000,
                sink_mk: 250_000,
                hot_mk: 330_000,
                recover_mk: 320_000,
                crit_mk: 345_000,
                initial_mk: 350_000,
                external_mw: 0,
                throttle_ppm: 500_000,
            }),
        });
        // The default capture level is off; subsystems never name it (see the capture tests).
        let mut e = crate::engine::Engine::new(&sc, 7, Default::default()).unwrap();
        e.run(|_| Box::new(Abstain)).unwrap();
        e
    }

    #[test]
    fn a_trip_clears_only_through_the_hook_once_cool() {
        use oal_contract::AssetId;
        let kinds = |e: &crate::engine::Engine, k: RecordKind| -> Vec<Record> {
            e.ledger().of_kind(k).cloned().collect()
        };
        // Bus only after the trip: T_inf = 255 K, tau = 1000 s; 350 K falls to 320 K at
        // 1000 s × ln(95 / 65) = 379.5 s.
        let mut hot = tripped(300);
        let trip = kinds(&hot, RecordKind::ThermalTripped);
        assert_eq!(trip.len(), 1);
        assert_eq!(trip[0].time, Time::ZERO);
        assert!(!hot.kernel_mut().thermal_trip_reset(0));
        assert!(hot.thermal(AssetId(1)).unwrap().trip.on);

        let mut cool = tripped(1_000);
        let trip = kinds(&cool, RecordKind::ThermalTripped)[0].clone();
        // The throttle recovers on its own at the crossing; the trip does not.
        let rec = kinds(&cool, RecordKind::ThermalRecovered);
        let exact_us = 1000.0 * libm::log(95.0 / 65.0) * 1e6;
        assert_eq!(rec.len(), 1);
        assert!(rec[0].time.0 as f64 >= exact_us && (rec[0].time.0 as f64) < exact_us + 3.0);
        assert!(kinds(&cool, RecordKind::ThermalTripCleared).is_empty());
        assert!(cool.thermal(AssetId(1)).unwrap().trip.on);
        assert!(cool.kernel_mut().thermal_trip_reset(0));
        let cleared = kinds(&cool, RecordKind::ThermalTripCleared);
        assert_eq!(cleared.len(), 1);
        assert_eq!(cleared[0].cause, Some(trip.seq));
        assert!(!cool.thermal(AssetId(1)).unwrap().trip.on);
        // A second reset has nothing to clear.
        assert!(!cool.kernel_mut().thermal_trip_reset(0));
    }
}
