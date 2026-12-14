//! Reviewer fact: the compute class cannot overheat at the default cooling.
//!
//! The mixed fleet's compute class rejects 160 kW at its hot limit and dissipates at most
//! 10 kW of bus plus 135 kW of payload. With no external heat its steady temperature is
//! `sink + load / G` with `G = 160 kW / (hot − sink)`, below the hot limit for every node. The
//! engine confirms it on the largest node of the population, and shows that a cooling factor of
//! 0.85 makes the same node throttle at the closed-form crossing.

mod power_common;

use oal_contract::{AssetId, Time};
use oal_core::RecordKind;
use power_common::{fleet, manifest_edited, run_with, times};

/// The compute node of the population with the largest full-load draw, and that draw in kW.
fn hottest() -> (u32, f64, f64) {
    let fleet = fleet();
    let mut best = (0u32, 0f64, f64::INFINITY);
    for id in 0..fleet.count() {
        let s = fleet.sample(id).unwrap();
        if s.kind != "compute" {
            continue;
        }
        best.2 = best.2.min(s.cooling_kw);
        if s.bus_kw + s.payload_kw > best.1 {
            best = (id, s.bus_kw + s.payload_kw, best.2);
        }
    }
    best
}

fn run(id: u32, cooling_factor: f64) -> oal_core::Engine {
    let sc = manifest_edited(
        "eclipse-thermal.toml",
        &[("asset = 7", format!("asset = {id}"))],
        &[format!("scenario.energy.cooling_factor={cooling_factor}")],
    );
    run_with(&sc, |_| power_common::run_local())
}

#[test]
fn compute_heat_cannot_bind_at_default_cooling() {
    let (id, load_kw, min_cooling_kw) = hottest();
    eprintln!(
        "largest compute draw {load_kw:.3} kW (parent ID {id}); smallest compute cooling \
         {min_cooling_kw:.1} kW (simulated population)"
    );
    assert!(load_kw <= 145.0 && load_kw < min_cooling_kw);

    let e = run(id, 1.0);
    let a = AssetId(id);
    let sc = e.scenario();
    let hw = &sc.node(a).unwrap().hardware;
    let tp = sc.energy.node(a).unwrap().thermal.clone().unwrap();
    let load_w = (hw.bus_mw as f64 + hw.payload_mw as f64) / 1000.0;
    let g = hw.cooling_mw as f64 / 1000.0 / ((tp.hot_mk - tp.sink_mk) as f64 / 1000.0);
    let steady_k = tp.sink_mk as f64 / 1000.0 + load_w / g;
    let th = e.thermal(a).unwrap();
    let end_k = th.temp_mk_at(sc.horizon).unwrap() as f64 / 1000.0;
    eprintln!(
        "factor 1.00: steady {steady_k:.3} K, engine at {} s {end_k:.3} K, hot {} K",
        sc.horizon.0 / 1_000_000,
        tp.hot_mk as f64 / 1000.0
    );
    assert!(steady_k < tp.hot_mk as f64 / 1000.0);
    assert!((end_k - steady_k).abs() < 0.01, "{end_k} vs {steady_k}");
    assert!(times(&e, RecordKind::ThermalThrottled, a).is_empty());
    assert_eq!(th.late, 0);
}

#[test]
fn a_tighter_cooling_factor_throttles_at_the_closed_form_crossing() {
    let (id, _, _) = hottest();
    let f = 0.85;
    let e = run(id, f);
    let a = AssetId(id);
    let sc = e.scenario();
    let hw = &sc.node(a).unwrap().hardware;
    let tp = sc.energy.node(a).unwrap().thermal.clone().unwrap();
    let k = |mk: i32| mk as f64 / 1000.0;
    let g = hw.cooling_mw as f64 / 1000.0 / (k(tp.hot_mk) - k(tp.sink_mk));
    let load_w = (hw.bus_mw as f64 + hw.payload_mw as f64) / 1000.0;
    let t_inf = k(tp.sink_mk) + load_w / g;
    let tau = tp.heat_capacity_j_per_k as f64 / g;
    let cross_s = tau * ((k(tp.initial_mk) - t_inf) / (k(tp.hot_mk) - t_inf)).ln();
    let throttled = times(&e, RecordKind::ThermalThrottled, a);
    eprintln!(
        "factor {f}: cooling {:.1} kW, T_inf {t_inf:.3} K, tau {tau:.1} s, crossing \
         {cross_s:.6} s, engine {:?}, {} throttles",
        hw.cooling_mw as f64 / 1e6,
        throttled.first().map(|t| t.0 as f64 / 1e6),
        throttled.len()
    );
    assert!(t_inf > k(tp.hot_mk));
    let first = throttled[0].0 as f64;
    // Never after the crossing; at most a few microseconds before it.
    assert!(first <= cross_s * 1e6 + 1.0 && first >= cross_s * 1e6 - 5.0);
    assert!(throttled.len() > 1);
    assert_eq!(e.thermal(a).unwrap().late, 0);
    assert!(times(&e, RecordKind::ThermalTripped, a).is_empty());
    assert!(throttled.iter().all(|t| *t < Time::secs(12_000)));
}
