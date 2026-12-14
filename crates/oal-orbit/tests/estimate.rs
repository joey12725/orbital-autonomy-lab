//! Estimate versus truth: an along-track forecast error shifts predicted passes and leaves the
//! true orbit and its windows untouched.

mod common;

use common::{Rng, HOUR};
use oal_orbit::{
    ground_visible, ground_windows, Asset, Elements, Env, EstimatedElements, Gravity, Orbit,
    Refine, Station, Window, STATION_ID_BASE,
};

fn along_track_offset_km(truth: &Orbit, forecast: &Orbit, t: i64) -> f64 {
    let s = t as f64 / 1e6;
    let du = forecast.angles(s).1 - truth.angles(s).1;
    let du = (du + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    du * truth.a_km()
}

#[test]
fn forecast_error_grows_with_age_and_never_touches_the_truth() {
    let truth_e = Elements::from_degrees(560.0, 53.0, 40.0, 10.0);
    let truth = Orbit::new(&truth_e, Gravity::J2).unwrap();
    let before = truth;
    let t_est = 2 * HOUR;
    let est = EstimatedElements::from_truth(&truth_e, Gravity::J2, t_est, 1.5, 2e-4, 0.1, 1e-5);
    let forecast = est.orbit().unwrap();
    assert_eq!(truth, before);
    for (t, expect) in [(t_est, 1.5), (t_est + HOUR, 1.5 + 0.72), (0, 1.5 - 1.44)] {
        let got = along_track_offset_km(&truth, &forecast, t);
        assert!((got - expect).abs() < 1e-6, "t {t}: {got} vs {expect}");
    }
    // The node and plane are the same; only the along-track phase differs.
    assert_eq!(forecast.raan_rate_rad_s(), truth.raan_rate_rad_s());
    assert_eq!(forecast.normal(5 * HOUR), truth.normal(5 * HOUR));
    // Uncertainty grows with age in both directions from the estimate time.
    assert!((est.sigma_km(t_est) - 0.1).abs() < 1e-12);
    assert!(est.sigma_km(t_est + HOUR) > est.sigma_km(t_est + 1));
    assert!((est.sigma_km(t_est - HOUR) - est.sigma_km(t_est + HOUR)).abs() < 1e-12);
    assert!(est.timing_sigma_us(t_est + HOUR) > est.timing_sigma_us(t_est));
    // A perfect estimate forecasts exactly the true windows.
    let perfect = EstimatedElements::from_truth(&truth_e, Gravity::J2, 0, 0.0, 0.0, 0.0, 0.0)
        .orbit()
        .unwrap();
    let st = [Station::from_degrees(STATION_ID_BASE, 40.0, 10.0, 10.0)];
    let env = Env::default();
    let refine = Refine::new(1000);
    let w = |o: Orbit| {
        ground_windows(
            &[Asset { id: 3, orbit: o }],
            &st,
            &env,
            &refine,
            0,
            24 * HOUR,
        )
        .unwrap()
    };
    assert_eq!(w(perfect), w(truth));
}

/// Property: for random orbits, stations and errors, each well-conditioned predicted pass is the
/// true pass shifted by −e(T)/v, and the true pass is where it was.
#[test]
fn estimate_error_shifts_the_predicted_pass_not_the_true_one() {
    let mut rng = Rng(0x0E57_1A7E);
    let env = Env::default();
    let refine = Refine::new(2000);
    let mut checked = 0;
    let mut worst = 0.0f64;
    for case in 0..24 {
        let e = Elements::from_degrees(
            rng.uniform(500.0, 700.0),
            rng.uniform(30.0, 98.0),
            rng.uniform(0.0, 360.0),
            rng.uniform(0.0, 360.0),
        );
        let station = Station::from_degrees(
            STATION_ID_BASE + case,
            rng.uniform(-60.0, 60.0),
            rng.uniform(-180.0, 180.0),
            10.0,
        );
        let truth = Asset {
            id: case,
            orbit: Orbit::new(&e, Gravity::J2).unwrap(),
        };
        let (err0, drift) = (rng.uniform(-5.0, 5.0), rng.uniform(-1e-4, 1e-4));
        let est = EstimatedElements::from_truth(&e, Gravity::J2, 0, err0, drift, 0.0, 0.0);
        let forecast = Asset {
            id: case,
            orbit: est.orbit().unwrap(),
        };

        let real: Vec<Window> =
            ground_windows(&[truth], &[station], &env, &refine, 0, 24 * HOUR).unwrap();
        let predicted =
            ground_windows(&[forecast], &[station], &env, &refine, 0, 24 * HOUR).unwrap();
        // The truth is a pure function of its own elements: recomputing it after building the
        // forecast gives the same windows.
        assert_eq!(
            ground_windows(&[truth], &[station], &env, &refine, 0, 24 * HOUR).unwrap(),
            real
        );

        let speed = e.a_km * truth.orbit.u_rate_rad_s();
        for r in real
            .iter()
            .filter(|w| w.clip == 0 && w.peak_elevation_rad > 30f64.to_radians())
        {
            let along = err0 + drift * r.peak as f64 / 1e6;
            let shift = -along / speed * 1e6; // µs; positive error means the forecast is early
            let hits: Vec<&Window> = predicted
                .iter()
                .filter(|p| p.open < r.close && p.close > r.open)
                .collect();
            assert_eq!(hits.len(), 1, "case {case}: pass {r:?}");
            let p = hits[0];
            let tol = 100_000.0 + 0.1 * shift.abs();
            for (got, want) in [(p.open, r.open), (p.close, r.close)] {
                let resid = (got - want) as f64 - shift;
                worst = worst.max(resid.abs());
                assert!(resid.abs() <= tol, "case {case}: edge {got} vs {want}, shift {shift:.0} µs, residual {resid:.0} µs");
            }
            // The forecast is wrong by a whole timing error, and the truth does not follow it.
            if shift.abs() > 4.0 * r.err as f64 {
                let probe = if shift < 0.0 {
                    p.open + r.err
                } else {
                    p.close - 2 * r.err
                };
                assert!(ground_visible(&forecast.orbit, &station, &env, probe));
                assert!(
                    !ground_visible(&truth.orbit, &station, &env, probe),
                    "case {case}: truth moved with the forecast"
                );
            }
            checked += 1;
        }
    }
    assert!(checked >= 20, "only {checked} passes checked");
    // Measured on the seeded cases: 44 passes, largest residual about 83 ms.
    assert!(worst < 100_000.0 + 0.1 * 1.2e6, "{worst}");
}
