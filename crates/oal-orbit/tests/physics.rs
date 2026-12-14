//! Period, secular J2 rates, eclipse geometry and the asset ID mapping.

mod common;

use common::{HOUR, MINUTE};
use oal_orbit::{
    in_shadow, shadow_windows, Asset, Constellation, Elements, Env, Gravity, Orbit, Refine, Shell,
    Slot, Sun, EARTH_RADIUS_KM, MICROS, MU_KM3_S2,
};

const DAY_S: f64 = 86_400.0;

fn orbit(alt: f64, inc: f64, raan: f64, u: f64, g: Gravity) -> Orbit {
    Orbit::new(&Elements::from_degrees(alt, inc, raan, u), g).unwrap()
}

#[test]
fn period_at_560_km_matches_the_replay_window() {
    // experiments/replay/window.json: "period_s": 5751.42270031632
    let p = orbit(560.0, 30.0, 0.0, 0.0, Gravity::J2).kepler_period_s();
    assert!((p - 5751.42).abs() < 0.01, "{p}");
    assert!((p - 5_751.422_700_316_32).abs() < 1e-6, "{p}");
    // With J2 off the nodal period is the Keplerian period.
    let s = orbit(560.0, 30.0, 0.0, 0.0, Gravity::Spherical);
    assert_eq!(s.nodal_period_s(), s.kepler_period_s());
}

#[test]
fn nodal_regression_in_the_published_bands() {
    let low = orbit(560.0, 30.0, 0.0, 0.0, Gravity::J2)
        .raan_rate_rad_s()
        .to_degrees()
        * DAY_S;
    assert!((low + 6.4).abs() < 0.05, "560 km / 30°: {low} deg/day");
    let polar = orbit(575.0, 97.7, 0.0, 0.0, Gravity::J2)
        .raan_rate_rad_s()
        .to_degrees()
        * DAY_S;
    assert!(
        (polar - 0.99).abs() < 0.01,
        "575 km / 97.7°: {polar} deg/day"
    );
    // Independent anchor: a Sun-synchronous node advances 360° per tropical year (0.9856°/day).
    assert!((polar - 0.9856).abs() < 0.005, "{polar}");
    // J2 off: the node is fixed.
    assert_eq!(
        orbit(575.0, 97.7, 0.0, 0.0, Gravity::Spherical).raan_rate_rad_s(),
        0.0
    );
}

#[test]
fn velocity_is_the_derivative_of_position() {
    let o = orbit(575.0, 97.7, 33.0, 12.0, Gravity::J2);
    for t in [0, 1_234_567_891, 86_400 * MICROS] {
        let h = 1000; // 1 ms
        let (p0, p1) = (o.position_km(t - h), o.position_km(t + h));
        let v = o.velocity_km_s(t);
        for k in 0..3 {
            let fd = (p1[k] - p0[k]) / (2.0 * h as f64 / 1e6);
            assert!((fd - v[k]).abs() < 1e-6, "axis {k}: {fd} vs {}", v[k]);
        }
        let r = o.position_km(t);
        let radius = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        assert!((radius - (EARTH_RADIUS_KM + 575.0)).abs() < 1e-9);
    }
}

fn frozen_sun_env() -> Env {
    Env {
        earth_angle0_rad: 0.0,
        sun: Sun {
            rate_rad_s: 0.0,
            ..Sun::default()
        },
    }
}

/// Analytic cylindrical eclipse duration for a circular orbit, s.
fn analytic_eclipse_s(a: f64, beta: f64, n: f64) -> f64 {
    let k = EARTH_RADIUS_KM / a;
    let c = (1.0 - k * k).sqrt() / beta.cos();
    if c >= 1.0 {
        0.0
    } else {
        2.0 * c.acos() / n
    }
}

fn interior(w: &[oal_orbit::Window]) -> Vec<oal_orbit::Window> {
    w.iter().copied().filter(|w| w.clip == 0).collect()
}

#[test]
fn eclipse_lasts_about_35_6_minutes_at_beta_zero() {
    let env = frozen_sun_env();
    // Sun on +x at the epoch, node on +x: the Sun lies in the orbit plane, beta = 0.
    let o = orbit(560.0, 30.0, 0.0, 0.0, Gravity::Spherical);
    assert!(o.beta_rad(&env.sun, 0).abs() < 1e-12);
    let asset = Asset { id: 0, orbit: o };
    let refine = Refine::new(1000);
    let w = interior(&shadow_windows(&[asset], &env, &refine, 0, 3 * 5752 * MICROS).unwrap());
    assert!(w.len() >= 2, "{w:?}");
    let n = (MU_KM3_S2 / o.a_km().powi(3)).sqrt();
    let expect = analytic_eclipse_s(o.a_km(), 0.0, n);
    assert!((expect / 60.0 - 35.585).abs() < 0.001, "analytic {expect}");
    for x in &w {
        let d = x.duration_us() as f64 / 1e6;
        assert!((d / 60.0 - 35.6).abs() < 0.05, "{d} s");
        // Shadow edges round outward by at most one grid step each.
        assert!(
            d >= expect - 1e-3 && d <= expect + 2.0 * x.err as f64 / 1e6 + 1e-3,
            "{d} vs {expect}"
        );
        // Entry is early and exit late: the sample just inside each reported edge is lit.
        assert!(!in_shadow(&o, &env, x.open) && in_shadow(&o, &env, x.open + x.err));
        assert!(!in_shadow(&o, &env, x.close) && in_shadow(&o, &env, x.close - x.err));
    }
    // With J2 on and the Sun moving the duration stays near the same value.
    let j2 = Asset {
        id: 0,
        orbit: orbit(560.0, 30.0, 0.0, 0.0, Gravity::J2),
    };
    let w =
        interior(&shadow_windows(&[j2], &Env::default(), &refine, 0, 3 * 5752 * MICROS).unwrap());
    for x in &w {
        let d = x.duration_us() as f64 / 60e6;
        assert!((d - 35.6).abs() < 0.3, "{d} min");
    }
}

#[test]
fn no_eclipse_above_the_critical_beta() {
    let env = frozen_sun_env();
    let a = EARTH_RADIUS_KM + 560.0;
    let critical = (EARTH_RADIUS_KM / a).asin().to_degrees();
    assert!((critical - 66.8).abs() < 0.05, "{critical}");
    let refine = Refine::new(1000);
    let n = (MU_KM3_S2 / a.powi(3)).sqrt();
    for (beta_deg, expect_shadow) in [(66.7, true), (66.9, false), (75.0, false), (60.0, true)] {
        // Polar orbit with node at beta: normal = (sin Ω, −cos Ω, 0), Sun on +x.
        let o = orbit(560.0, 90.0, beta_deg, 0.0, Gravity::Spherical);
        assert!((o.beta_rad(&env.sun, 0).to_degrees() - beta_deg).abs() < 1e-9);
        let w = shadow_windows(&[Asset { id: 7, orbit: o }], &env, &refine, 0, 3 * HOUR).unwrap();
        assert_eq!(!w.is_empty(), expect_shadow, "beta {beta_deg}: {w:?}");
        let expect = analytic_eclipse_s(a, beta_deg.to_radians(), n);
        for x in interior(&w) {
            let d = x.duration_us() as f64 / 1e6;
            assert!(
                d >= expect - 1e-3 && d <= expect + 2e-3 + 1e-3,
                "beta {beta_deg}: {d} vs {expect}"
            );
        }
    }
}

#[test]
fn shell_ids_are_dense_stable_and_invertible() {
    let shells = vec![
        Shell::delta(3, 5, 560.0, 30.0, 1.0),
        Shell::delta(0, 4, 560.0, 30.0, 0.0),
        Shell::star(4, 2, 575.0, 97.7, 1.0),
    ];
    let irregular = vec![Elements::from_degrees(700.0, 45.0, 1.0, 2.0)];
    let c = Constellation::new(shells.clone(), irregular.clone()).unwrap();
    assert_eq!(c.len(), 15 + 8 + 1);
    let mut seen = Vec::new();
    for (s, shell) in c.shells().iter().enumerate() {
        for p in 0..shell.planes {
            for j in 0..shell.slots {
                let id = c.asset_id(s as u32, p, j).unwrap();
                assert_eq!(
                    c.locate(id),
                    Some(Slot::Shell {
                        shell: s as u32,
                        plane: p,
                        slot: j
                    })
                );
                assert_eq!(c.elements(id), Some(shell.elements(p, j)));
                seen.push(id);
            }
        }
    }
    seen.push(c.irregular_id(0).unwrap());
    assert_eq!(seen, (0..c.len()).collect::<Vec<_>>());
    assert_eq!(c.locate(c.len()), None);
    assert_eq!(c.asset_id(0, 3, 0), None);
    // Appending a shell and more irregular assets renumbers nothing that existed.
    let mut more = shells.clone();
    more.push(Shell::delta(2, 2, 600.0, 53.0, 0.0));
    let bigger = Constellation::new(more, irregular).unwrap();
    for id in 0..c.irregular_id(0).unwrap() {
        assert_eq!(bigger.elements(id), c.elements(id));
    }
    // The serialized form round-trips and is revalidated on the way back.
    let spec = oal_orbit::ConstellationSpec::from(bigger.clone());
    assert_eq!(Constellation::try_from(spec.clone()).unwrap(), bigger);
    let mut bad = spec;
    bad.irregular
        .push(Elements::from_degrees(-10.0, 0.0, 0.0, 0.0));
    assert!(Constellation::try_from(bad).is_err());
    // The probe's phasing: one slot of accumulated offset across the planes.
    let probe = Shell::delta(4, 10, 560.0, 30.0, 1.0);
    let e = probe.elements(2, 3);
    assert!((e.arg_lat_rad - std::f64::consts::TAU * (3.0 + 0.5) / 10.0).abs() < 1e-15);
    assert!((e.raan_rad - std::f64::consts::PI).abs() < 1e-15);
}

#[test]
fn shadow_rolling_matches_one_shot() {
    let assets = common::fleet24();
    let env = Env::default();
    let refine = Refine::new(5000);
    let all = shadow_windows(&assets, &env, &refine, 17, 4 * HOUR).unwrap();
    for chunk in [7 * MINUTE, 33 * MINUTE] {
        let rolled: Vec<_> = oal_orbit::Rolling::new(
            oal_orbit::Source::Shadow {
                assets: &assets,
                env,
            },
            refine,
            17,
            4 * HOUR,
            chunk,
        )
        .unwrap()
        .collect();
        assert_eq!(rolled, all, "chunk {chunk}");
    }
}
