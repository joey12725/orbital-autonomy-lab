//! Power: an exact integer energy store, closed-form threshold crossings and the protective
//! latches that hold the reserves. The latches are engine code; they run whether or not any
//! policy answers.
//!
//! ## The store
//!
//! Between events the net bus power `supply - load` is constant, in integer milliwatts. Supply
//! is the array output times the illumination, rounded down; load is the node's load registry
//! (bus, payload per busy worker scaled by the compute cell, radio per active transmission,
//! policy inference), rounded up. A surplus charges the store through the charge efficiency
//! `η_c`; a deficit draws from it through the discharge efficiency `η_d`. Both are integers in
//! ppm.
//!
//! The store counts in *store units*: one store unit is `10^-21 J × 10^6 / η_d`. In those
//! units one milliwatt for one microsecond at the bus is `k = 10^6 η_d`, a surplus `P` adds
//! `P η_c η_d` per microsecond and a deficit `D` removes `D × 10^12` per microsecond. Every
//! term is an integer, so the store, and the accounts
//!
//! ```text
//! initial + generated - demanded + unserved - losses - spilled = final
//! ```
//!
//! close exactly, and integrating one constant segment in pieces gives the same integers as
//! integrating it whole. `spilled` is surplus a full store could not take; `unserved` is
//! deficit an empty store could not supply, counted at its terminals. Values use `i128`.
//! `spilled` and `unserved` are store-side quantities, so with efficiencies below one the
//! conversion losses booked on them are part of this convention: unserved energy can exceed
//! demanded energy and a full store's spill carries a charge loss, and the identity still
//! closes.
//!
//! ## Crossings and latches
//!
//! Within a segment the store is linear, so a crossing time is closed form. Protective edges
//! (falling to a reserve, or below a dwell's exit level) fire at the floor of the exact
//! rational time, never late; beneficial edges (rising to an exit level) fire at the ceiling.
//! The latches, with every level from [`PowerParams`]:
//!
//! | Latch | Enters | Effect | Leaves |
//! |---|---|---|---|
//! | Payload shed | at `payload_reserve` | compute cell to 0 | at `payload_reserve + payload_margin` held for `dwell` |
//! | Bulk pause | payload shed and supply below the load with the payload off | bulk sends from the node wait; links, terminals and control traffic stay | as soon as supply covers that load, or the payload shed clears |
//! | Bus safe | at `bus_reserve` | payload off, radio restricted to the command path | at `bus_reserve + bus_margin` held for `dwell` |
//! | Discharge cap | the store would exceed `discharge_cap` | level 1 sheds the payload; level 2 also restricts the radio | when the full demand fits again |
//!
//! The bulk pause is re-evaluated at every settle of the node. While it holds, the radio counts
//! one transmission for every direction out of the node with a transfer on the air or bulk
//! waiting, which is at least what a resume would put on the air, so stopping bulk
//! transmission cannot by itself lift the pause and a resume cannot pause again in the same
//! instant. A transfer on the air when it begins is interrupted under the declared resume rule
//! and waits in its queue; nothing else on the link changes.
//!
//! A restricted radio (bus safe, cap level 2) sends no bulk, keeps terminals only on links to
//! ground stations (the command path, control traffic only) and releases every other terminal;
//! a transfer on the air is interrupted under the declared resume rule.
//!
//! A latch never leaves its protective state in the instant it entered it; such an exit waits
//! one microsecond. Nor does a latch leave where it would enter again at once: the payload
//! latch's exit level is at least one microsecond of drain above its reserve at the load the
//! node would draw with its payload restored ([`Power::restore_mw`]), so a latch never leaves
//! and re-enters in one instant. Validation refuses a reserve with neither margin nor dwell.

use crate::comms::{self};
use crate::energy::PowerParams;
use crate::event::Event;
use crate::ids::{Dir, LinkIx, NodeIx};
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use crate::message::Class;
use crate::scenario::{Constraint, Hardware, NodeKind};
use oal_contract::{Time, PPM};
use serde::{Deserialize, Serialize};

const MEGA: i128 = 1_000_000;

/// Remembers the first and the latest record of one evaluation.
fn note(first: &mut Option<u64>, last: &mut Option<u64>, seq: u64) {
    first.get_or_insert(seq);
    *last = Some(seq);
}

/// A threshold latch with its exit dwell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Latch {
    pub on: bool,
    /// When the latch last changed.
    pub changed: Option<Time>,
    /// End of the running exit dwell.
    pub dwell_until: Option<Time>,
    /// Bumped whenever the dwell is started or cancelled.
    pub dwell_gen: u64,
    /// The record that engaged the latch; the cause of the record that clears it.
    pub record: Option<u64>,
}

/// A scheduled prediction and its generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prediction {
    pub at: Option<Time>,
    pub gen: u64,
}

/// Cumulative energy accounts in store units. See the module documentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnergyAccounts {
    pub initial: i128,
    pub generated: i128,
    pub demanded: i128,
    pub unserved: i128,
    pub losses: i128,
    pub spilled: i128,
}

impl EnergyAccounts {
    /// `initial + generated - demanded + unserved - losses - spilled`.
    pub fn closing(&self) -> i128 {
        self.initial + self.generated - self.demanded + self.unserved - self.losses - self.spilled
    }
}

/// Which dwell an [`Event::Dwell`] ends.
pub const DWELL_PAYLOAD: u8 = 0;
pub const DWELL_BUS: u8 = 1;

/// A node's energy store and power latches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Power {
    pub constraint: Constraint,
    /// The node has a modelled store: the treatment is modelled, the node is not a ground
    /// station and its capacity is positive.
    pub active: bool,
    pub params: PowerParams,
    /// Array output in full sun.
    pub solar_mw: u64,
    /// Start of the current constant segment; the store and accounts are exact at this time.
    pub since: Time,
    pub stored: i128,
    pub cap: i128,
    pub sun_ppm: u32,
    pub supply_mw: u64,
    pub load_mw: u64,
    pub acc: EnergyAccounts,
    pub payload: Latch,
    pub bus: Latch,
    /// Bulk sends paused: payload shed and supply below the load with the payload off.
    pub bulk: bool,
    /// The `BulkPaused` record of the running pause; the cause of the `BulkResumed` that ends it.
    #[serde(default)]
    pub bulk_record: Option<u64>,
    /// Load the node would add, milliwatts, if its payload ran at the scale operations and heat
    /// allow: the busy workers' full payload draw less the draw the compute cell lets through.
    /// Exits are tested against it so a latch never leaves where it would re-enter at once.
    #[serde(default)]
    pub restore_mw: u64,
    /// Discharge-cap shedding level: 0 none, 1 payload, 2 payload and radio.
    pub cap_level: u8,
    pub cap_changed: Option<Time>,
    /// Radio draw when level 2 was entered.
    pub cap_radio_mw: u64,
    /// A level drop was deferred to the next microsecond.
    pub recheck: bool,
    /// The store has reached empty and not yet recharged.
    pub empty: bool,
    /// The radio is restricted to the command path.
    pub radio_restricted: bool,
    pub edge: Prediction,
    /// Protective crossings found already passed when the store was settled. Always zero
    /// unless scheduling is wrong; the conformance suite asserts it.
    pub late: u64,
}

impl Power {
    /// An inactive store. [`Power::configure`] activates it under a modelled treatment.
    pub fn new(constraint: Constraint, hw: &Hardware) -> Power {
        Power {
            constraint,
            active: false,
            params: PowerParams::from_hardware(hw),
            solar_mw: hw.solar_mw,
            since: Time::ZERO,
            stored: 0,
            cap: 0,
            sun_ppm: PPM,
            supply_mw: 0,
            load_mw: 0,
            acc: EnergyAccounts::default(),
            payload: Latch::default(),
            bus: Latch::default(),
            bulk: false,
            bulk_record: None,
            restore_mw: 0,
            cap_level: 0,
            cap_changed: None,
            cap_radio_mw: 0,
            recheck: false,
            empty: false,
            radio_restricted: false,
            edge: Prediction::default(),
            late: 0,
        }
    }

    /// Activates the store with `params` at `now`.
    pub fn configure(&mut self, params: PowerParams, solar_mw: u64, now: Time) {
        let eta_d = params.discharge_eff_ppm as i128;
        self.cap = params.capacity_uj as i128 * 1_000_000_000 * eta_d;
        self.stored = params.initial_uj as i128 * 1_000_000_000 * eta_d;
        self.acc = EnergyAccounts {
            initial: self.stored,
            ..EnergyAccounts::default()
        };
        self.params = params;
        self.solar_mw = solar_mw;
        self.since = now;
        self.active = self.cap > 0;
        self.set_inputs(0, PPM);
    }

    fn eta_c(&self) -> i128 {
        self.params.charge_eff_ppm as i128
    }

    fn eta_d(&self) -> i128 {
        self.params.discharge_eff_ppm as i128
    }

    /// Store units per milliwatt-microsecond at the bus.
    pub fn bus_unit(&self) -> i128 {
        MEGA * self.eta_d()
    }

    /// Converts store units to microjoules, rounding toward zero.
    pub fn to_uj(&self, su: i128) -> i128 {
        let denom = 1_000_000_000u128 * self.params.discharge_eff_ppm as u128;
        if su >= 0 {
            (su as u128 / denom) as i128
        } else {
            -((su.unsigned_abs() / denom) as i128)
        }
    }

    /// Sets the constant inputs of the next segment. Settle first.
    pub fn set_inputs(&mut self, load_mw: u64, sun_ppm: u32) {
        self.load_mw = load_mw;
        self.sun_ppm = sun_ppm;
        self.supply_mw = (self.solar_mw as u128 * sun_ppm as u128 / PPM as u128) as u64;
    }

    /// Net bus power, milliwatts.
    pub fn net_mw(&self) -> i128 {
        self.supply_mw as i128 - self.load_mw as i128
    }

    /// Store change per microsecond before saturation, store units.
    pub fn rate(&self) -> i128 {
        self.rate_with(0)
    }

    /// Store change per microsecond with `extra_mw` more load, store units.
    fn rate_with(&self, extra_mw: u64) -> i128 {
        let net = self.net_mw() - extra_mw as i128;
        if net >= 0 {
            net * self.eta_c() * self.eta_d()
        } else {
            net * MEGA * MEGA
        }
    }

    /// The store at `now`, projected from the current segment.
    pub fn stored_at(&self, now: Time) -> i128 {
        let dt = now.saturating_since(self.since).0.max(0) as i128;
        (self.stored + self.rate() * dt).clamp(0, self.cap)
    }

    /// Integrates the current segment up to `now`.
    pub fn advance_to(&mut self, now: Time) {
        let dt = now.saturating_since(self.since).0.max(0) as i128;
        self.since = now.max(self.since);
        if !self.active || dt == 0 {
            return;
        }
        let k = self.bus_unit();
        let net = self.net_mw();
        self.acc.generated += self.supply_mw as i128 * k * dt;
        self.acc.demanded += self.load_mw as i128 * k * dt;
        let mut e = self.stored + self.rate() * dt;
        if net >= 0 {
            self.acc.losses += net * (MEGA - self.eta_c()) * self.eta_d() * dt;
            if e > self.cap {
                self.acc.spilled += e - self.cap;
                e = self.cap;
            }
        } else {
            self.acc.losses += -net * MEGA * (MEGA - self.eta_d()) * dt;
            if e < 0 {
                self.acc.unserved += -e;
                e = 0;
            }
        }
        // A protective level passed strictly inside the segment while its latch was clear
        // means the crossing event was scheduled late.
        if self.params.payload_reserve_ppm > 0
            && !self.payload.on
            && e < self.threshold(self.params.payload_reserve_ppm)
        {
            self.late += 1;
        }
        if self.params.bus_reserve_ppm > 0
            && !self.bus.on
            && e < self.threshold(self.params.bus_reserve_ppm)
        {
            self.late += 1;
        }
        self.stored = e;
    }

    /// Store units per ppm of capacity (`cap / MEGA`).
    ///
    /// `configure` sets `cap = capacity_uj * 1_000_000_000 * eta_d`, an exact multiple of `MEGA`,
    /// so threshold multiplication and `soc_ppm_at` cancel the factor of `MEGA` identically.
    #[inline]
    fn cap_per_ppm(&self) -> i128 {
        if self.active {
            self.params.capacity_uj as i128 * 1_000 * self.eta_d()
        } else {
            0
        }
    }

    /// A level in store units, `ppm` of capacity rounded up.
    #[inline]
    pub fn threshold(&self, ppm: u32) -> i128 {
        let exact = self.cap_per_ppm() * ppm as i128;
        debug_assert_eq!(exact, (self.cap * ppm as i128 + MEGA - 1) / MEGA);
        exact
    }

    /// The level a latch over `reserve_ppm` must reach to leave: `reserve + margin`, and above
    /// that at least one microsecond of drain above the reserve at the load leaving would add
    /// (`extra_mw`), so that leaving never finds the reserve reached again in the same instant.
    fn exit_level(&self, reserve_ppm: u32, margin_ppm: u32, extra_mw: u64) -> i128 {
        let t = self.threshold(reserve_ppm);
        let level = self.threshold(reserve_ppm + margin_ppm).max(t + 1);
        let r = self.rate_with(extra_mw);
        if r < 0 {
            level.max(t - r)
        } else {
            level
        }
    }

    /// The payload latch's exit level. Leaving restores the payload unless bus safe or the
    /// discharge cap still holds it off.
    fn payload_exit(&self) -> i128 {
        let extra = if self.bus.on || self.cap_level >= 1 {
            0
        } else {
            self.restore_mw
        };
        let p = &self.params;
        self.exit_level(p.payload_reserve_ppm, p.payload_margin_ppm, extra)
    }

    /// The bus latch's exit level. Leaving restores the payload too when neither the payload
    /// latch nor the discharge cap holds it off.
    fn bus_exit(&self) -> i128 {
        let extra = if self.payload.on || self.cap_level >= 1 {
            0
        } else {
            self.restore_mw
        };
        let p = &self.params;
        self.exit_level(p.bus_reserve_ppm, p.bus_margin_ppm, extra)
    }

    /// The store is at or below `t`, or falls below it within the next microsecond.
    pub fn reached_low(&self, t: i128) -> bool {
        let r = self.rate();
        self.stored <= t || (r < 0 && self.stored + r < t)
    }

    /// The store is below `t`, or falls below it within the next microsecond.
    pub fn falls_below(&self, t: i128) -> bool {
        let r = self.rate();
        self.stored < t || (r < 0 && self.stored + r < t)
    }

    /// Microseconds until a falling store reaches `t`, rounded down (protective).
    #[inline]
    fn fall_time_at(&self, t: i128, r: i128) -> i128 {
        if self.stored <= t {
            0
        } else {
            ((self.stored - t) as u128 / (-r) as u128) as i128
        }
    }

    /// Microseconds until a rising store reaches `t`, rounded up (beneficial).
    #[inline]
    fn rise_time_at(&self, t: i128, r: i128) -> Option<i128> {
        if r <= 0 || t > self.cap {
            return None;
        }
        if self.stored >= t {
            Some(0)
        } else {
            Some(((t - self.stored) as u128).div_ceil(r as u128) as i128)
        }
    }

    /// The next instant at which a latch may change with the inputs unchanged.
    pub fn next_edge(&self, now: Time) -> Option<Time> {
        if !self.active {
            return None;
        }
        let r = self.rate();
        let mut best: Option<i128> = None;
        let mut take = |d: i128| {
            best = Some(best.map_or(d, |b: i128| b.min(d)));
        };
        // `fall_time_at(t, r)` is monotonically non-increasing in `t`, so the earliest falling
        // crossing across all active targets is achieved at the highest target `t` (one division).
        let mut fall_target: Option<i128> = None;
        let mut note_fall = |t: i128| {
            fall_target = Some(fall_target.map_or(t, |cur: i128| cur.max(t)));
        };
        let p = &self.params;
        if r < 0 {
            if !self.payload.on && p.payload_reserve_ppm > 0 {
                note_fall(self.threshold(p.payload_reserve_ppm));
            }
            if !self.bus.on && p.bus_reserve_ppm > 0 {
                note_fall(self.threshold(p.bus_reserve_ppm));
            }
            if !self.empty && self.stored > 0 {
                note_fall(0);
            }
        }
        for which in [DWELL_PAYLOAD, DWELL_BUS] {
            let l = match which {
                DWELL_PAYLOAD => &self.payload,
                _ => &self.bus,
            };
            if !l.on {
                continue;
            }
            if l.dwell_until.is_some() {
                if r < 0 {
                    let exit = match which {
                        DWELL_PAYLOAD => self.payload_exit(),
                        _ => self.bus_exit(),
                    };
                    note_fall(exit);
                }
            } else {
                let exit = match which {
                    DWELL_PAYLOAD => self.payload_exit(),
                    _ => self.bus_exit(),
                };
                let falls = self.stored < exit || (r < 0 && self.stored + r < exit);
                let d = if falls {
                    self.rise_time_at(exit, r)
                } else {
                    Some(0)
                };
                // An exit refused in the instant of entry waits one microsecond.
                if let Some(d) = d {
                    take(if d == 0 && l.changed == Some(now) {
                        1
                    } else {
                        d
                    });
                }
            }
        }
        if let Some(t) = fall_target {
            take(self.fall_time_at(t, r));
        }
        if self.recheck {
            take(1);
        }
        let d = best?;
        let d = i64::try_from(d).unwrap_or(i64::MAX);
        Some(Time(now.0.saturating_add(d)))
    }

    /// State of charge at `now`, ppm, when sensed.
    pub fn soc_ppm_at(&self, now: Time) -> Option<u32> {
        if !self.active {
            return None;
        }
        let s = self.stored_at(now);
        let soc = (s as u128 / self.cap_per_ppm() as u128) as u32;
        debug_assert_eq!(soc, (s * MEGA / self.cap) as u32);
        Some(soc)
    }

    /// State of charge at the last settle, ppm, when sensed.
    pub fn soc_ppm(&self) -> Option<u32> {
        self.soc_ppm_at(self.since)
    }

    /// Stored energy at the last settle, microjoules.
    pub fn stored_uj(&self) -> u64 {
        if !self.active {
            return 0;
        }
        self.to_uj(self.stored) as u64
    }

    /// The compute scale power allows, if it limits it.
    pub fn scale_request(&self) -> Option<u32> {
        (self.active && (self.payload.on || self.bus.on || self.cap_level >= 1)).then_some(0)
    }

    /// Whether the latches call for a restricted radio. The bulk pause does not: it holds bulk
    /// sends only.
    pub fn wants_radio_restricted(&self) -> bool {
        self.active && (self.bus.on || self.cap_level >= 2)
    }
}

impl Kernel {
    fn power_record(&mut self, n: NodeIx, kind: RecordKind) -> u64 {
        let uj = self.w.nodes[n].power.stored_uj();
        self.power_record_with(n, kind, uj)
    }

    /// Logs a power record for node `n`; `bytes` carries the stored energy in microjoules, or
    /// the shedding level for [`RecordKind::DischargeCapped`].
    fn power_record_with(&mut self, n: NodeIx, kind: RecordKind, bytes: u64) -> u64 {
        let asset = self.asset(n);
        let mut rec = Record::new(kind, Subject::None);
        rec.actor = Some(asset);
        rec.bytes = bytes;
        rec.observers = vec![asset];
        self.change_dirty = true;
        self.log(rec)
    }

    /// Evaluates node `n`'s power latches at the current instant from the settled store.
    /// Returns the first record logged, the cause of the cell changes that follow.
    pub(crate) fn settle_power(&mut self, n: NodeIx) -> Option<u64> {
        let now = self.now();
        let (mut first, mut last) = (None, None);
        let p = &self.w.nodes[n].power;
        let (pr, br) = (p.params.payload_reserve_ppm, p.params.bus_reserve_ppm);
        // Entries are protective and always allowed.
        if !p.bus.on && br > 0 && p.reached_low(p.threshold(br)) {
            let l = &mut self.w.nodes[n].power.bus;
            l.on = true;
            l.changed = Some(now);
            l.dwell_until = None;
            l.dwell_gen += 1;
            let seq = self.power_record(n, RecordKind::BusSafeEntered);
            self.w.nodes[n].power.bus.record = Some(seq);
            note(&mut first, &mut last, seq);
        }
        let p = &self.w.nodes[n].power;
        if !p.payload.on && pr > 0 && p.reached_low(p.threshold(pr)) {
            let l = &mut self.w.nodes[n].power.payload;
            l.on = true;
            l.changed = Some(now);
            l.dwell_until = None;
            l.dwell_gen += 1;
            let seq = self.power_record(n, RecordKind::PayloadShed);
            self.w.nodes[n].power.payload.record = Some(seq);
            note(&mut first, &mut last, seq);
        }
        // Dwells and exits.
        for which in [DWELL_PAYLOAD, DWELL_BUS] {
            let p = &self.w.nodes[n].power;
            let l = match which {
                DWELL_PAYLOAD => p.payload,
                _ => p.bus,
            };
            if !l.on {
                continue;
            }
            let exit = match which {
                DWELL_PAYLOAD => p.payload_exit(),
                _ => p.bus_exit(),
            };
            let dwell = p.params.dwell;
            let mut next = l;
            let mut leave = false;
            match l.dwell_until {
                Some(_) if p.falls_below(exit) => {
                    next.dwell_until = None;
                    next.dwell_gen += 1;
                }
                Some(t) if t <= now && l.changed != Some(now) => leave = true,
                Some(_) => {}
                None if !p.falls_below(exit) => {
                    if dwell.0 == 0 {
                        leave = l.changed != Some(now);
                    } else {
                        next.dwell_until = Some(now + dwell);
                        next.dwell_gen += 1;
                        let gen = next.dwell_gen;
                        self.schedule(
                            now + dwell,
                            Event::Dwell {
                                node: n,
                                latch: which,
                                gen,
                            },
                        );
                    }
                }
                None => {}
            }
            if leave {
                next.on = false;
                next.changed = Some(now);
                next.dwell_until = None;
                next.dwell_gen += 1;
            }
            let pw = &mut self.w.nodes[n].power;
            match which {
                DWELL_PAYLOAD => pw.payload = next,
                _ => pw.bus = next,
            }
            if leave {
                let kind = match which {
                    DWELL_PAYLOAD => RecordKind::PayloadRestored,
                    _ => RecordKind::BusSafeCleared,
                };
                let prev = std::mem::replace(&mut self.cause, l.record);
                note(&mut first, &mut last, self.power_record(n, kind));
                self.cause = prev;
            }
        }
        // Bulk pause: payload shed and still net-negative with the payload off.
        let radio = if self.w.nodes[n].power.bulk {
            self.bulk_radio_mw(n)
        } else {
            self.w.nodes[n].loads.parts.radio
        };
        let node = &self.w.nodes[n];
        let p = &node.power;
        let parts = node.loads.parts;
        let without = parts.bus as u128 + parts.inference as u128 + radio as u128;
        let pause = p.payload.on && (p.supply_mw as u128) < without;
        if pause != p.bulk {
            note(&mut first, &mut last, self.set_bulk_paused(n, pause));
        }
        // Discharge cap.
        let level = self.cap_level(n);
        let p = &self.w.nodes[n].power;
        if level != p.cap_level {
            if level > p.cap_level || p.cap_changed != Some(now) {
                let radio = self.w.nodes[n].loads.parts.radio;
                let pw = &mut self.w.nodes[n].power;
                if level >= 2 && pw.cap_level < 2 {
                    pw.cap_radio_mw = radio;
                }
                pw.cap_level = level;
                pw.cap_changed = Some(now);
                pw.recheck = false;
                note(
                    &mut first,
                    &mut last,
                    self.power_record_with(n, RecordKind::DischargeCapped, level as u64),
                );
            } else {
                self.w.nodes[n].power.recheck = true;
            }
        } else {
            self.w.nodes[n].power.recheck = false;
        }
        // Empty store.
        let p = &self.w.nodes[n].power;
        if !p.empty && p.reached_low(0) && p.rate() < 0 {
            self.w.nodes[n].power.empty = true;
            note(
                &mut first,
                &mut last,
                self.power_record(n, RecordKind::BatteryEmpty),
            );
        } else if p.empty && p.rate() > 0 {
            self.w.nodes[n].power.empty = false;
        }
        // Radio restriction follows the latches.
        let want = self.w.nodes[n].power.wants_radio_restricted();
        if want != self.w.nodes[n].power.radio_restricted {
            let prev = self.cause;
            if let Some(c) = last {
                self.cause = Some(c);
            }
            self.set_radio_restricted(n, want);
            self.cause = prev;
        }
        first
    }

    /// The discharge-cap shedding level node `n` needs. Level 1 when the full demand (the
    /// payload at the scale operations and heat allow) would draw more than the cap from the
    /// store; level 2 when the demand with the payload off still would. While at level 2 the
    /// radio counts at least the draw it had when the level was entered, so restricting the
    /// radio cannot by itself lift the restriction. Every input is part of the load registry,
    /// which changes only at events, so the level does not depend on when it is evaluated.
    fn cap_level(&self, n: NodeIx) -> u8 {
        let node = &self.w.nodes[n];
        let p = &node.power;
        let cap = p.params.discharge_cap_mw as i128;
        if cap == 0 {
            return 0;
        }
        let payload = self.full_payload_mw(n) as i128;
        let parts = node.loads.parts;
        let radio = if p.cap_level >= 2 {
            parts.radio.max(p.cap_radio_mw)
        } else {
            parts.radio
        } as i128;
        let base = (parts.bus + parts.inference) as i128 + radio;
        let fits = |load: i128| (load - p.supply_mw as i128).max(0) * MEGA <= cap * p.eta_d();
        if fits(base + payload) {
            0
        } else if fits(base) {
            1
        } else {
            2
        }
    }

    /// Radio draw node `n` counts while its bulk sends are paused: one transmission for every
    /// direction out of the node with a transfer on the air or bulk waiting. That covers the
    /// radio on the air and everything a resume could start, so a resume never pushes the
    /// node back under its load in the same instant.
    fn bulk_radio_mw(&self, n: NodeIx) -> u64 {
        let node = &self.w.nodes[n];
        let dirs = node
            .links
            .iter()
            .filter(|(l, _)| {
                let link = &self.w.links[*l];
                let ch = &link.ch[link.dir_from(n).index()];
                ch.active.is_some() || !ch.bulk.is_empty()
            })
            .count() as u64;
        dirs * node.hardware.radio_mw as u64
    }

    /// Node `n` may send `class` on link `l`.
    pub(crate) fn radio_allows(&self, n: NodeIx, l: LinkIx, class: Class) -> bool {
        let p = &self.w.nodes[n].power;
        if class == Class::Bulk && p.bulk {
            return false;
        }
        !p.radio_restricted || (class == Class::Control && self.radio_allows_link(n, l))
    }

    /// Pauses or resumes node `n`'s bulk sends. A pause interrupts each bulk transfer the node
    /// has on the air under the resume rule and leaves the link, its terminals and its control
    /// traffic alone; a resume restarts every queue of the node. Returns the record logged.
    fn set_bulk_paused(&mut self, n: NodeIx, on: bool) -> u64 {
        let seq = if on {
            let pw = &mut self.w.nodes[n].power;
            pw.bulk = true;
            let seq = self.power_record(n, RecordKind::BulkPaused);
            self.w.nodes[n].power.bulk_record = Some(seq);
            seq
        } else {
            let pw = &mut self.w.nodes[n].power;
            pw.bulk = false;
            let paused = pw.bulk_record.take();
            let prev = std::mem::replace(&mut self.cause, paused);
            let seq = self.power_record(n, RecordKind::BulkResumed);
            self.cause = prev;
            seq
        };
        let prev = self.cause.replace(seq);
        let incident = self.w.nodes[n].links.clone();
        for &(l, _) in &incident {
            let d = self.w.links[l].dir_from(n);
            if on {
                let bulk = self.w.links[l].ch[d.index()]
                    .active
                    .as_ref()
                    .is_some_and(|a| a.msg.class() == Class::Bulk);
                if !bulk {
                    continue;
                }
                self.interrupt(l, d);
            }
            self.pump(l, d);
        }
        self.cause = prev;
        seq
    }

    /// Node `n` may hold a terminal for link `l`.
    pub(crate) fn radio_allows_link(&self, n: NodeIx, l: LinkIx) -> bool {
        let node = &self.w.nodes[n];
        if !node.power.radio_restricted {
            return true;
        }
        let other = self.w.links[l].other(n);
        self.w.nodes[other].kind == NodeKind::Ground
    }

    /// Applies or lifts the radio restriction of node `n`.
    fn set_radio_restricted(&mut self, n: NodeIx, on: bool) {
        self.w.nodes[n].power.radio_restricted = on;
        let kind = if on {
            RecordKind::RadioRestricted
        } else {
            RecordKind::RadioRestored
        };
        let seq = self.power_record(n, kind);
        let prev = self.cause.replace(seq);
        let incident = self.w.nodes[n].links.clone();
        if on {
            for &(l, _) in &incident {
                if self.w.links[l].allocated && !self.radio_allows_link(n, l) {
                    self.release_terminals(l);
                } else {
                    let d = self.w.links[l].dir_from(n);
                    let bulk = self.w.links[l].ch[d.index()]
                        .active
                        .as_ref()
                        .is_some_and(|a| a.msg.class() == Class::Bulk);
                    if bulk {
                        self.interrupt(l, d);
                    }
                }
            }
            // Freed terminals may let a waiting link elsewhere allocate.
            for k in 0..self.w.links.len() {
                if self.w.links[k].wanting {
                    self.try_allocate(k);
                }
            }
        } else {
            for &(l, _) in &incident {
                if self.w.links[l].wanting {
                    self.try_allocate(l);
                }
                let d = self.w.links[l].dir_from(n);
                self.pump(l, d);
            }
        }
        self.cause = prev;
    }

    /// Releases both terminals of link `l` while its window stays open. Transfers on the air are
    /// interrupted under the resume rule; the link waits to allocate again.
    fn release_terminals(&mut self, l: LinkIx) {
        for d in [Dir::Ab, Dir::Ba] {
            self.interrupt(l, d);
        }
        let link = &mut self.w.links[l];
        link.acquired = false;
        link.gen += 1;
        link.allocated = false;
        link.wanting = link.open.is_some();
        let (a, b, aa, ba) = (link.a, link.b, link.a_asset, link.b_asset);
        self.refresh_link(l);
        self.w.nodes[a].terminals_used.retain(|x| *x != l);
        self.w.nodes[b].terminals_used.retain(|x| *x != l);
        let mut rec = Record::new(RecordKind::TerminalsReleased, Subject::Link(aa, ba));
        rec.observers = comms::sorted(vec![aa, ba]);
        self.log(rec);
    }

    /// A power crossing prediction fired.
    pub(crate) fn on_power_edge(&mut self, n: NodeIx, gen: u64) {
        let p = &self.w.nodes[n].power;
        if !p.active || p.edge.gen != gen {
            return self.stale();
        }
        self.w.nodes[n].power.edge.at = None;
        self.settle_energy(n);
        self.settle_due(n);
        self.change_dirty = true;
    }

    /// A latch's exit dwell ended.
    pub(crate) fn on_dwell(&mut self, n: NodeIx, latch: u8, gen: u64) {
        let p = &self.w.nodes[n].power;
        let l = if latch == DWELL_PAYLOAD {
            p.payload
        } else {
            p.bus
        };
        if !p.active || l.dwell_gen != gen || !l.on {
            return self.stale();
        }
        self.settle_energy(n);
        self.settle_due(n);
        self.change_dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(cap_uj: u64, init_uj: u64, eta_c: u32, eta_d: u32) -> Power {
        let hw = Hardware {
            battery_uj: cap_uj,
            solar_mw: 1_000_000,
            reserve_ppm: 200_000,
            ..Hardware::default()
        };
        let mut p = Power::new(Constraint::Modelled, &hw);
        let mut params = PowerParams::from_hardware(&hw);
        params.initial_uj = init_uj;
        params.charge_eff_ppm = eta_c;
        params.discharge_eff_ppm = eta_d;
        p.configure(params, hw.solar_mw, Time::ZERO);
        p
    }

    /// A tiny deterministic generator for property tests.
    fn mix(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn accounts_close_and_do_not_depend_on_subdivision() {
        let mut seed = 7u64;
        for case in 0..400 {
            let cap = 1 + mix(&mut seed) % 10_000_000_000;
            let init = mix(&mut seed) % (cap + 1);
            let eta_c = 500_000 + (mix(&mut seed) % 500_001) as u32;
            let eta_d = 500_000 + (mix(&mut seed) % 500_001) as u32;
            let mut whole = store(cap, init, eta_c, eta_d);
            let mut parts = whole.clone();
            let mut t = 0i64;
            for _ in 0..20 {
                let load = mix(&mut seed) % 3_000_000;
                let sun = (mix(&mut seed) % 2) as u32 * PPM;
                let len = 1 + (mix(&mut seed) % 5_000_000_000) as i64;
                whole.set_inputs(load, sun);
                parts.set_inputs(load, sun);
                // Split the segment at random interior points.
                let mut cuts: Vec<i64> = (0..(mix(&mut seed) % 5))
                    .map(|_| t + (mix(&mut seed) % len as u64) as i64)
                    .collect();
                cuts.sort();
                for c in cuts {
                    parts.advance_to(Time(c));
                }
                t += len;
                whole.advance_to(Time(t));
                parts.advance_to(Time(t));
                assert_eq!(whole.stored, parts.stored, "case {case}");
                assert_eq!(whole.acc, parts.acc, "case {case}");
                assert_eq!(whole.acc.closing(), whole.stored, "case {case}");
                assert!((0..=whole.cap).contains(&whole.stored));
            }
        }
    }

    #[test]
    fn protective_edges_round_down_and_beneficial_edges_round_up() {
        // 1 J store, starts full, 3 mW net drain: the 20 % reserve is 0.8 J away, and
        // 0.8 J / 3 mW = 266.666 666 67 s.
        let mut p = store(1_000_000, 1_000_000, PPM, PPM);
        p.set_inputs(3, 0);
        let t = p.next_edge(Time::ZERO).unwrap();
        assert_eq!(t, Time(266_666_666));
        p.advance_to(t);
        assert!(p.stored >= p.threshold(200_000));
        assert!(p.reached_low(p.threshold(200_000)));
        // One microsecond earlier the reserve is not yet within reach.
        let mut q = store(1_000_000, 1_000_000, PPM, PPM);
        q.set_inputs(3, 0);
        q.advance_to(Time(t.0 - 1));
        assert!(!q.reached_low(q.threshold(200_000)));
        // Rising to an exit level rounds up: from 0.2 J at 3 mW net charge, 0.25 J is reached
        // after 16.666 666 67 s.
        let mut r = store(1_000_000, 200_000, PPM, PPM);
        r.payload.on = true;
        r.params.payload_margin_ppm = 50_000;
        r.solar_mw = 3;
        r.set_inputs(0, PPM);
        assert_eq!(r.next_edge(Time::ZERO), Some(Time(16_666_667)));
        r.advance_to(Time(16_666_666));
        assert!(r.stored < r.payload_exit());
        r.advance_to(Time(16_666_667));
        assert!(r.stored >= r.payload_exit());
    }

    /// The expressions the division-free paths replaced, kept verbatim as the reference: the
    /// threshold rounded up through a 128-bit division, the state of charge through
    /// `stored * MEGA / cap`, `to_uj` through a signed division, and `next_edge` with one fall
    /// and rise time per target. `None` where the old expression overflows `i128`.
    mod old {
        use super::super::*;

        pub fn threshold(p: &Power, ppm: u32) -> Option<i128> {
            Some(p.cap.checked_mul(ppm as i128)?.checked_add(MEGA - 1)? / MEGA)
        }

        pub fn soc_ppm_at(p: &Power, now: Time) -> Option<Option<u32>> {
            if !p.active {
                return Some(None);
            }
            Some(Some((p.stored_at(now).checked_mul(MEGA)? / p.cap) as u32))
        }

        pub fn to_uj(p: &Power, su: i128) -> i128 {
            su / (1_000_000_000 * p.params.discharge_eff_ppm as i128)
        }

        fn exit_level(p: &Power, reserve_ppm: u32, margin_ppm: u32, extra_mw: u64) -> Option<i128> {
            let t = threshold(p, reserve_ppm)?;
            let level = threshold(p, reserve_ppm + margin_ppm)?.max(t + 1);
            let r = p.rate_with(extra_mw);
            Some(if r < 0 { level.max(t - r) } else { level })
        }

        pub fn payload_exit(p: &Power) -> Option<i128> {
            let extra = if p.bus.on || p.cap_level >= 1 {
                0
            } else {
                p.restore_mw
            };
            exit_level(
                p,
                p.params.payload_reserve_ppm,
                p.params.payload_margin_ppm,
                extra,
            )
        }

        pub fn bus_exit(p: &Power) -> Option<i128> {
            let extra = if p.payload.on || p.cap_level >= 1 {
                0
            } else {
                p.restore_mw
            };
            exit_level(p, p.params.bus_reserve_ppm, p.params.bus_margin_ppm, extra)
        }

        fn fall_time(p: &Power, t: i128) -> Option<i128> {
            let r = p.rate();
            (r < 0).then(|| ((p.stored - t).max(0)) / -r)
        }

        fn rise_time(p: &Power, t: i128) -> Option<i128> {
            let r = p.rate();
            (r > 0 && t <= p.cap).then(|| ((t - p.stored).max(0) + r - 1) / r)
        }

        pub fn next_edge(p: &Power, now: Time) -> Option<Option<Time>> {
            if !p.active {
                return Some(None);
            }
            let mut best: Option<i128> = None;
            let mut take = |d: Option<i128>| {
                if let Some(d) = d {
                    best = Some(best.map_or(d, |b: i128| b.min(d)));
                }
            };
            let q = &p.params;
            if !p.payload.on && q.payload_reserve_ppm > 0 {
                take(fall_time(p, threshold(p, q.payload_reserve_ppm)?));
            }
            if !p.bus.on && q.bus_reserve_ppm > 0 {
                take(fall_time(p, threshold(p, q.bus_reserve_ppm)?));
            }
            if !p.empty && p.stored > 0 {
                take(fall_time(p, 0));
            }
            for (l, exit) in [(&p.payload, payload_exit(p)?), (&p.bus, bus_exit(p)?)] {
                if !l.on {
                    continue;
                }
                if l.dwell_until.is_some() {
                    take(fall_time(p, exit));
                } else {
                    let d = if p.falls_below(exit) {
                        rise_time(p, exit)
                    } else {
                        Some(0)
                    };
                    take(d.map(|d| {
                        if d == 0 && l.changed == Some(now) {
                            1
                        } else {
                            d
                        }
                    }));
                }
            }
            if p.recheck {
                take(Some(1));
            }
            let d = best?;
            let d = i64::try_from(d).unwrap_or(i64::MAX);
            Some(Some(Time(now.0.saturating_add(d))))
        }
    }

    /// A random store in a random state: capacities from one microjoule to the top of `u64`
    /// (beyond about 1.7e17 uJ the old threshold overflows), efficiencies at and inside their
    /// bounds, reserves and margins with their sum at most one, the store anywhere from empty to
    /// full, every latch, dwell and recheck combination, and supply and load from zero to large.
    fn random_store(seed: &mut u64) -> Power {
        let caps = [
            1u64,
            2,
            999_999,
            1_000_000,
            1_000_001,
            356_400_000_000_000, // 99 kWh
            170_000_000_000_000_000,
            171_000_000_000_000_000,
            u64::MAX / 2,
            u64::MAX,
        ];
        let k = mix(seed);
        let cap_uj = match k % 4 {
            0 => caps[(mix(seed) % caps.len() as u64) as usize],
            1 => 1 + mix(seed) % 10_000_000_000,
            2 => 1 + mix(seed) % 1_000_000_000_000_000,
            _ => mix(seed).max(1),
        };
        let eta = |s: &mut u64| match mix(s) % 4 {
            0 => PPM,
            1 => 1,
            _ => 1 + (mix(s) % PPM as u64) as u32,
        };
        let (eta_c, eta_d) = (eta(seed), eta(seed));
        let init = match mix(seed) % 4 {
            0 => 0,
            1 => cap_uj,
            _ => mix(seed) % cap_uj.saturating_add(1).max(1),
        };
        let mut p = store(cap_uj, init.min(cap_uj), eta_c, eta_d);
        let ppm = |s: &mut u64, max: u32| match mix(s) % 5 {
            0 => 0,
            1 => max,
            _ => (mix(s) % (max as u64 + 1)) as u32,
        };
        let pr = ppm(seed, PPM);
        let pm = ppm(seed, PPM - pr);
        let br = ppm(seed, pr);
        let bm = ppm(seed, PPM - br);
        p.params.payload_reserve_ppm = pr;
        p.params.payload_margin_ppm = pm;
        p.params.bus_reserve_ppm = br;
        p.params.bus_margin_ppm = bm;
        p.stored = match mix(seed) % 5 {
            0 => 0,
            1 => p.cap,
            2 => p.cap / MEGA * pr as i128,
            3 => p.cap / MEGA * pr as i128 + (mix(seed) % 3) as i128 - 1,
            _ => ((mix(seed) >> 1) as i128 * (mix(seed) >> 1) as i128).rem_euclid(p.cap.max(1) + 1),
        }
        .clamp(0, p.cap);
        let big = |s: &mut u64| match mix(s) % 4 {
            0 => 0,
            1 => mix(s) % 10,
            2 => mix(s) % 10_000_000,
            _ => mix(s) % 1_000_000_000_000,
        };
        p.solar_mw = big(seed);
        let load = big(seed);
        p.set_inputs(load, (mix(seed) % 2) as u32 * PPM);
        p.restore_mw = big(seed);
        let now = Time((mix(seed) % 1_000_000_000) as i64);
        p.since = Time(now.0 - (mix(seed) % 1_000_000) as i64);
        for l in [&mut p.payload, &mut p.bus] {
            l.on = mix(seed) % 2 == 0;
            l.changed = (mix(seed) % 3 == 0).then_some(now);
            l.dwell_until = (mix(seed) % 3 == 0).then_some(Time(now.0 + 5));
        }
        p.cap_level = (mix(seed) % 3) as u8;
        p.empty = mix(seed) % 4 == 0;
        p.recheck = mix(seed) % 5 == 0;
        p
    }

    /// The division-free threshold, state of charge, `to_uj` and single-division `next_edge`
    /// equal the 128-bit expressions they replaced wherever those did not overflow; where the
    /// old threshold or state of charge overflowed `i128` the new value is the exact one.
    #[test]
    fn division_free_paths_equal_the_wide_expressions() {
        let mut seed = 0x5eed_u64;
        let (mut compared, mut overflowed) = (0u64, 0u64);
        for case in 0..200_000 {
            let p = random_store(&mut seed);
            assert_eq!(
                p.cap % MEGA,
                0,
                "case {case}: capacity is a multiple of MEGA"
            );
            let now = Time(p.since.0 + (mix(&mut seed) % 2_000_000) as i64);
            let ppms = [
                0,
                1,
                p.params.payload_reserve_ppm,
                p.params.bus_reserve_ppm,
                PPM,
            ];
            let mut overflow = false;
            for ppm in ppms {
                let exact = p.cap / MEGA * ppm as i128;
                match old::threshold(&p, ppm) {
                    // Evaluated directly: in debug builds `threshold` itself evaluates the old
                    // expression in a debug assertion and would panic on the overflow.
                    Some(v) => assert_eq!(p.threshold(ppm), v, "case {case} ppm {ppm}"),
                    None => {
                        overflow = true;
                        assert_eq!(
                            p.cap_per_ppm() * ppm as i128,
                            exact,
                            "case {case} ppm {ppm}"
                        );
                    }
                }
            }
            for su in [
                0i128,
                1,
                -1,
                p.stored,
                -p.stored,
                p.cap,
                i128::MAX,
                i128::MIN,
                i128::MIN + 1,
                (mix(&mut seed) >> 1) as i128 * (mix(&mut seed) >> 1) as i128,
                -((mix(&mut seed) >> 1) as i128 * (mix(&mut seed) >> 1) as i128),
            ] {
                assert_eq!(p.to_uj(su), old::to_uj(&p, su), "case {case} su {su}");
            }
            match (old::soc_ppm_at(&p, now), old::next_edge(&p, now)) {
                (Some(soc), Some(edge)) if !overflow => {
                    assert_eq!(p.soc_ppm_at(now), soc, "case {case}");
                    assert_eq!(p.next_edge(now), edge, "case {case}: {p:?}");
                    compared += 1;
                }
                _ => {
                    overflowed += 1;
                    let s = p.stored_at(now);
                    let soc = (s as u128 / (p.cap / MEGA) as u128) as u32;
                    assert!(soc <= PPM, "case {case}");
                }
            }
        }
        assert!(
            compared > 100_000 && overflowed > 1_000,
            "{compared} {overflowed}"
        );
    }
}
