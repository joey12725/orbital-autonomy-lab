//! The engine reproduces the eclipse calculator in `experiments/fleet`.
//!
//! The calculator gives
//! `minutes to reserve = 60 × kWh × factor × (initial − reserve) ÷ (bus kW + payload kW)` at
//! constant full load with no generation or losses. The engine binds the same
//! parent IDs from the same fleet file, applies the battery factor after sampling, runs the
//! node in darkness at full load and sheds its payload when the store reaches the reserve.
//!
//! Rounding: the engine's inputs are integers (energy in µJ, power in mW), and the shed fires
//! at the floor of the exact rational crossing time on those inputs, so it is never late.
//!
//! - It equals that floor exactly.
//! - It lies within one microsecond (the floor) of the calculator's formula evaluated in `f64`
//!   on the same integer inputs.
//! - Against the calculator on the unrounded `f64` fleet draws it also carries the effect of
//!   rounding power to the milliwatt: under 0.5 mW in about 1.4 × 10^8 mW, a relative
//!   4 × 10^-9 of the time. The largest difference over the 21 cases here is 7.3 µs
//!   (measured; printed by the test).

mod power_common;

use oal_contract::{AssetId, Time};
use oal_core::RecordKind;
use power_common::{fleet, manifest_edited, run_with, times};

const IDS: [u32; 7] = [0, 1, 2, 3, 7, 113, 999];
const FACTORS: [f64; 3] = [0.75, 1.0, 1.25];

fn shed_times(
    id: u32,
    factor: f64,
    convention: &str,
    eclipse_s: i64,
) -> (oal_core::Engine, Vec<Time>) {
    let sc = manifest_edited(
        "eclipse-reserve.toml",
        &[("asset = 7", format!("asset = {id}"))],
        &[
            format!("scenario.energy.battery_factor={factor}"),
            format!("scenario.energy.initial_charge={convention}"),
            format!("scenario.params.eclipse_s={eclipse_s}"),
            "scenario.horizon_s=4000".into(),
        ],
    );
    let e = run_with(&sc, |_| power_common::run_local());
    let t = times(&e, RecordKind::PayloadShed, AssetId(id));
    (e, t)
}

/// The exact crossing on the engine's integer inputs, rounded down: stored headroom above the
/// reserve in µJ, times 1000, over the load in mW.
fn exact_floor_us(capacity_uj: u64, initial_uj: u64, reserve_ppm: u32, load_mw: u64) -> i64 {
    let head = initial_uj as i128 * 1_000_000 - capacity_uj as i128 * reserve_ppm as i128;
    (head * 1000 / (load_mw as i128 * 1_000_000)) as i64
}

#[test]
fn reserve_crossing_matches_the_calculator() {
    let fleet = fleet();
    let mut worst_us = 0f64;
    for id in IDS {
        let s = fleet.sample(id).unwrap();
        assert_eq!(s.kind, "compute");
        for f in FACTORS {
            let (e, shed) = shed_times(id, f, "fixed_fraction", 4000);
            let sc = e.scenario();
            let node = sc.node(AssetId(id)).unwrap();
            let p = sc.energy.node(AssetId(id)).unwrap().power.clone().unwrap();
            let load = node.hardware.bus_mw as u64 + node.hardware.payload_mw as u64;
            let want = exact_floor_us(p.capacity_uj, p.initial_uj, p.payload_reserve_ppm, load);
            assert_eq!(shed, vec![Time(want)], "ID {id} factor {f}");
            // The calculator's formula on the engine's integer inputs.
            let kwh = p.capacity_uj as f64 / 3.6e12;
            let kw = load as f64 / 1e6;
            let minutes = 60.0 * kwh * (0.9 - p.payload_reserve_ppm as f64 / 1e6) / kw;
            let on_ints = minutes * 60e6;
            assert!(
                (want as f64 - on_ints).abs() < 1.0 && want as f64 <= on_ints + 1e-6,
                "ID {id} factor {f}: {want} vs {on_ints}"
            );
            let calc_us = s.minutes_to_reserve(0.9, f) * 60e6;
            let diff = (want as f64 - calc_us).abs();
            worst_us = worst_us.max(diff);
            assert!(
                diff <= 1.0 + 4e-9 * calc_us,
                "ID {id} factor {f}: {diff} µs"
            );
            assert_eq!(e.power(AssetId(id)).unwrap().late, 0);
        }
    }
    eprintln!(
        "largest |engine - calculator| over {} cases: {worst_us:.3} µs",
        IDS.len() * 3
    );
}

#[test]
fn thirty_minute_classification_matches_the_calculator() {
    let fleet = fleet();
    for id in IDS {
        for f in FACTORS {
            let calc = fleet.sample(id).unwrap().minutes_to_reserve(0.9, f);
            let (_, shed) = shed_times(id, f, "fixed_fraction", 1800);
            // The calculator counts a member that reaches reserve strictly before the end.
            assert_eq!(
                !shed.is_empty() && shed[0] < Time::secs(1800),
                calc < 30.0,
                "ID {id} f {f}"
            );
        }
    }
}

#[test]
fn equal_energy_starts_every_factor_with_the_same_charge() {
    for id in [3u32, 7, 999] {
        let mut initial = Vec::new();
        for f in FACTORS {
            let (e, shed) = shed_times(id, f, "equal_energy", 4000);
            let p = e
                .scenario()
                .energy
                .node(AssetId(id))
                .unwrap()
                .power
                .clone()
                .unwrap();
            let hw = &e.scenario().node(AssetId(id)).unwrap().hardware;
            // 0.9 of the unscaled battery, clamped to the scaled capacity (only at 0.75).
            let want = ((hw.battery_uj as u128 * 900_000 / 1_000_000) as u64).min(p.capacity_uj);
            assert_eq!(p.initial_uj, want, "ID {id} factor {f}");
            initial.push(p.initial_uj);
            let load = hw.bus_mw as u64 + hw.payload_mw as u64;
            let t = exact_floor_us(p.capacity_uj, p.initial_uj, p.payload_reserve_ppm, load);
            assert_eq!(shed, vec![Time(t)], "ID {id} factor {f}");
        }
        assert!(
            initial[0] < initial[1],
            "0.75 is clamped to its own capacity"
        );
        assert_eq!(initial[1], initial[2]);
    }
}
