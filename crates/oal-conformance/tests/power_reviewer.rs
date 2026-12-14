//! Reviewer fact: at full load a compute node is energy-negative over an orbit with 63 %
//! sunlight, so the battery factor mainly moves the first reserve crossing.
//!
//! The mixed fleet's compute class generates 190 kW in sunlight: 119.7 kW averaged over an
//! orbit of 5700 s with 3591 s of sun, against 125 to 145 kW at full load. On
//! `eclipse-orbit.toml` the engine shows:
//!
//! - every orbit generates exactly `190 kW × 3591 s`, less than a full-load orbit demands;
//! - the first shed comes at `3591 s + 0.8 × capacity ÷ load`: the store fills in the first
//!   sunlit pass, so the battery factor moves the first crossing in proportion;
//! - after some orbits (more for larger batteries) the shed and restore repeat with the orbit period. In that periodic
//!   state a battery that carries the sunlit surplus into eclipse without spilling runs its
//!   payload for `(generation − bus) ÷ payload` of the orbit whatever its size; a battery too
//!   small for the surplus fills, spills and runs less. For parent 7 factors 1.0 and 1.25 reach
//!   the same duty cycle and 0.75 a lower one.

mod power_common;

use oal_contract::{AssetId, Time};
use oal_core::{Engine, RecordKind};
use power_common::{fleet, manifest_edited, run_with, times};

const PERIOD: i64 = 5_700_000_000;
const SUNLIT: i64 = 3_591_000_000;
/// Twenty orbits: the largest batteries take more than ten to settle into the periodic state.
const ORBITS: i64 = 20;
const SOLAR_MW: i64 = 190_000_000;

fn run(id: u32, factor: f64) -> Engine {
    let sc = manifest_edited(
        "eclipse-orbit.toml",
        &[
            ("asset = 7", format!("asset = {id}")),
            (
                "horizon_s = 57000",
                format!("horizon_s = {}", PERIOD * ORBITS / 1_000_000),
            ),
            (
                "deadline_s = 57000",
                format!("deadline_s = {}", PERIOD * ORBITS / 1_000_000),
            ),
            ("work = 1000.0", "work = 2000.0".to_string()),
        ],
        &[format!("scenario.energy.battery_factor={factor}")],
    );
    run_with(&sc, |_| power_common::run_local())
}

/// Payload-on time within `[from, to)`, from the latch records.
fn on_time(e: &Engine, a: AssetId, from: i64, to: i64) -> i64 {
    let mut edges: Vec<(i64, bool)> = e
        .ledger()
        .records()
        .iter()
        .filter(|r| r.actor == Some(a))
        .filter_map(|r| match r.kind {
            RecordKind::PayloadShed => Some((r.time.0, false)),
            RecordKind::PayloadRestored => Some((r.time.0, true)),
            _ => None,
        })
        .collect();
    edges.push((to, false));
    let (mut on, mut at, mut total) = (true, 0i64, 0i64);
    for (t, next) in edges {
        let (s, z) = (at.max(from), t.min(to));
        if on && z > s {
            total += z - s;
        }
        on = next;
        at = t;
    }
    total
}

#[test]
fn compute_is_energy_negative_over_an_orbit() {
    let fleet = fleet();
    let avg_kw = 190.0 * SUNLIT as f64 / PERIOD as f64;
    let mut lightest = f64::INFINITY;
    for id in 0..fleet.count() {
        let s = fleet.sample(id).unwrap();
        if s.kind == "compute" {
            assert_eq!(s.solar_kw, 190.0);
            lightest = lightest.min(s.bus_kw + s.payload_kw);
        }
    }
    eprintln!(
        "orbit-average generation {avg_kw:.3} kW; lightest compute full load {lightest:.3} kW"
    );
    assert!(avg_kw < lightest);

    let a = AssetId(7);
    let e = run(7, 1.0);
    let p = e.power(a).unwrap();
    let hw = &e.scenario().node(a).unwrap().hardware;
    assert_eq!(p.since, Time(PERIOD * ORBITS));
    // Generated energy is exact: mW × µs / 1000 = µJ.
    let gen_uj = p.to_uj(p.acc.generated);
    assert_eq!(
        gen_uj,
        SOLAR_MW as i128 * SUNLIT as i128 * ORBITS as i128 / 1000
    );
    let full_load_uj = (hw.bus_mw as i64 + hw.payload_mw as i64) as i128 * PERIOD as i128 / 1000;
    eprintln!(
        "parent 7: generated {:.1} MJ per orbit, full load demands {:.1} MJ per orbit (simulated)",
        gen_uj as f64 / ORBITS as f64 / 1e12,
        full_load_uj as f64 / 1e12
    );
    assert!(gen_uj / (ORBITS as i128) < full_load_uj);
    assert_eq!(p.acc.unserved, 0);
}

#[test]
fn battery_factor_moves_the_first_crossing_and_the_periodic_state() {
    for id in [7u32, 42, 113] {
        let mut firsts = Vec::new();
        let mut duties = Vec::new();
        for f in [0.75, 1.0, 1.25] {
            let e = run(id, f);
            let a = AssetId(id);
            let p = e.power(a).unwrap();
            let pp = &p.params;
            let hw = &e.scenario().node(a).unwrap().hardware;
            let load = hw.bus_mw as i128 + hw.payload_mw as i128;
            let shed = times(&e, RecordKind::PayloadShed, a);
            let restored = times(&e, RecordKind::PayloadRestored, a);
            // The first sunlit pass fills the store; the first eclipse drains it from full and
            // reaches the reserve before the sun returns, or the first shed comes later.
            let head = pp.capacity_uj as i128 * (1_000_000 - pp.payload_reserve_ppm as i128);
            let want = SUNLIT + (head * 1000 / (load * 1_000_000)) as i64;
            if want < PERIOD {
                assert_eq!(shed[0], Time(want), "ID {id} factor {f}");
            } else {
                assert!(shed[0] > Time(PERIOD), "ID {id} factor {f}");
            }
            firsts.push(shed[0].0);
            // Periodic state: the last three orbits repeat the same shed and restore offsets.
            let n = shed.len();
            for w in shed[n - 4..].windows(2) {
                assert!(
                    (w[1].0 - w[0].0 - PERIOD).abs() <= 2,
                    "ID {id} factor {f} {w:?}"
                );
            }
            let m = restored.len();
            for w in restored[m - 3..].windows(2) {
                assert!(
                    (w[1].0 - w[0].0 - PERIOD).abs() <= 2,
                    "ID {id} factor {f} {w:?}"
                );
            }
            let from = PERIOD * (ORBITS - 4);
            let duty = on_time(&e, a, from, PERIOD * ORBITS) as f64 / (PERIOD * 4) as f64;
            let limit = (SOLAR_MW as f64 * SUNLIT as f64 / PERIOD as f64 - hw.bus_mw as f64)
                / hw.payload_mw as f64;
            eprintln!(
                "ID {id} factor {f}: capacity {:.2} kWh, first shed {:.3} s, periodic duty \
                 {duty:.5} (energy limit {limit:.5}), spilled {:.1} MJ (simulated)",
                pp.capacity_uj as f64 / 3.6e12,
                shed[0].0 as f64 / 1e6,
                p.to_uj(p.acc.spilled) as f64 / 1e12
            );
            assert!(duty <= limit + 1e-4);
            duties.push((duty, limit));
            assert_eq!(p.late, 0);
        }
        assert!(firsts[0] < firsts[1] && firsts[1] <= firsts[2]);
        if id == 7 {
            assert!((duties[1].0 - duties[1].1).abs() < 1e-4);
            assert!((duties[2].0 - duties[2].1).abs() < 1e-4);
            assert!(duties[0].0 < duties[1].0 - 0.005);
        }
    }
}
