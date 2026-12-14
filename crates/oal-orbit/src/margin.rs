//! Predicates as margins with derivative and curvature bounds.
//!
//! Each predicate is a conjunction of at most two components c_k(t) >= 0. For every component
//! the evaluation returns its value v, a slope `d_up` such that
//! c(t + τ) <= v + d_up τ + g2 τ² / 2, and a slope `d_lo` such that
//! c(t + τ) >= v + d_lo τ − g2 τ² / 2, for all τ in [0, horizon]. `g2` bounds |c''| over that
//! horizon (all time when the horizon is infinite). For a smooth component both slopes are the
//! exact derivative. These two inequalities are the only facts the window finder relies on to
//! skip time without sampling it.

use crate::contacts::LinkParams;
use crate::elements::{Asset, Orbit};
use crate::frames::{visibility_threshold, Env, Station, Sun};
use crate::vec3::{add, dot, norm2, scale, sub};
use crate::window::Rounding;
use crate::{seconds, EARTH_RADIUS_KM, EARTH_RATE_RAD_S};
use std::f64::consts::TAU;

/// Relative inflation applied to every curvature bound to absorb rounding in the bound itself.
const BOUND_SLACK: f64 = 1.0 + 1e-6;

/// Horizon of the local curvature bound for the link range component, s.
const LOCAL_HORIZON_S: f64 = 60.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Comp {
    pub v: f64,
    pub d_up: f64,
    pub d_lo: f64,
    pub g2: f64,
    /// Seconds for which `g2` is valid.
    pub horizon: f64,
}

impl Comp {
    #[inline]
    fn smooth(v: f64, d: f64, g2: f64) -> Self {
        Comp {
            v,
            d_up: d,
            d_lo: d,
            g2,
            horizon: f64::INFINITY,
        }
    }

    /// Largest τ such that the upper bound stays negative on [0, τ). Requires v < 0.
    #[inline]
    pub fn negative_for(&self) -> f64 {
        let (v, d, g2) = (self.v, self.d_up, self.g2);
        let root = if g2 <= 0.0 {
            if d > 0.0 {
                -v / d
            } else {
                f64::INFINITY
            }
        } else {
            // Positive root of v + d τ + g2 τ²/2 = 0, choosing the form without cancellation.
            let disc = (d * d - 2.0 * g2 * v).sqrt();
            if d > 0.0 {
                -2.0 * v / (d + disc)
            } else {
                (disc - d) / g2
            }
        };
        root.min(self.horizon)
    }

    /// Largest τ such that the lower bound stays non-negative on [0, τ]. Requires v >= 0.
    #[inline]
    pub fn nonnegative_for(&self) -> f64 {
        let (v, d, g2) = (self.v, self.d_lo, self.g2);
        let root = if g2 <= 0.0 {
            if d < 0.0 {
                -v / d
            } else {
                f64::INFINITY
            }
        } else {
            // Positive root of v + d τ − g2 τ²/2 = 0, choosing the form without cancellation.
            let disc = (d * d + 2.0 * g2 * v).sqrt();
            if d >= 0.0 {
                (d + disc) / g2
            } else {
                2.0 * v / (disc - d)
            }
        };
        root.min(self.horizon)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sample {
    pub comps: [Comp; 2],
    pub n: usize,
}

impl Sample {
    #[inline]
    pub fn ok(&self) -> bool {
        self.comps[..self.n].iter().all(|c| c.v >= 0.0)
    }

    /// Time in seconds for which the current truth value is certain to persist.
    #[inline]
    pub fn hold_s(&self) -> f64 {
        let comps = &self.comps[..self.n];
        if self.ok() {
            comps
                .iter()
                .map(Comp::nonnegative_for)
                .fold(f64::INFINITY, f64::min)
        } else {
            comps
                .iter()
                .filter(|c| c.v < 0.0)
                .map(Comp::negative_for)
                .fold(0.0, f64::max)
        }
    }
}

pub(crate) trait Margin {
    /// How edges round: a contact opens late and closes early, a shadow opens early and closes late.
    const ROUND: Rounding;
    fn eval(&self, t_s: f64) -> Sample;
    /// A predicted time after `t_s` near a local maximum of the first component, if the geometry
    /// gives one in closed form. Only used as an extra sample; never used to skip time.
    fn seed_after(&self, _t_s: f64) -> Option<f64> {
        None
    }
    /// (range km, elevation rad) reported in a window summary at `t_s`.
    fn summary(&self, t_s: f64) -> (f64, f64);
}

/// Ground visibility: g·s − threshold >= 0.
pub(crate) struct GroundMargin<'a> {
    orbit: &'a Orbit,
    station: &'a Station,
    env: &'a Env,
    threshold: f64,
    g2: f64,
}

impl<'a> GroundMargin<'a> {
    pub fn new(orbit: &'a Orbit, station: &'a Station, env: &'a Env) -> Self {
        let w = EARTH_RATE_RAD_S + orbit.angular_rate_bound();
        GroundMargin {
            orbit,
            station,
            env,
            threshold: visibility_threshold(orbit.a_km(), station.min_elevation_rad),
            // |d²(g·s)/dt²| <= |g̈| + 2|ġ||ṡ| + |s̈| <= (ω_E + |u̇| + |Ω̇|)².
            g2: w * w * BOUND_SLACK,
        }
    }
}

impl Margin for GroundMargin<'_> {
    const ROUND: Rounding = Rounding::Shrink;

    #[inline]
    fn eval(&self, t_s: f64) -> Sample {
        let (s, sd) = self.orbit.unit_state(t_s);
        let (g, gd) = self.station.state(self.env, t_s);
        let c = Comp::smooth(dot(g, s) - self.threshold, dot(gd, s) + dot(g, sd), self.g2);
        Sample {
            comps: [c, c],
            n: 1,
        }
    }

    fn seed_after(&self, t_s: f64) -> Option<f64> {
        // In the orbit plane g·s = (g·P) cos u + (g·Q) sin u, largest at u* = atan2(g·Q, g·P).
        // Two fixed-point passes account for the station moving while the satellite catches up.
        let rate = self.orbit.u_rate_rad_s();
        let lag = |t: f64| {
            let (p, q) = self.orbit.basis(t);
            let (g, _) = self.station.state(self.env, t);
            let target = libm::atan2(dot(g, q), dot(g, p));
            target - self.orbit.angles(t).1
        };
        let mut t = t_s + lag(t_s).rem_euclid(TAU) / rate;
        for _ in 0..2 {
            let d = (lag(t) + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
            t += d / rate;
        }
        (t > t_s).then_some(t)
    }

    fn summary(&self, t_s: f64) -> (f64, f64) {
        let s = self.orbit.unit_position_s(t_s);
        let (g, _) = self.station.state(self.env, t_s);
        let diff = sub(scale(s, self.orbit.a_km()), scale(g, EARTH_RADIUS_KM));
        let range = norm2(diff).sqrt();
        (range, libm::asin((dot(diff, g) / range).clamp(-1.0, 1.0)))
    }
}

/// Cylindrical Earth shadow: behind the Earth (−s·ŝ >= 0) and inside the cylinder
/// ((s·ŝ)² − (1 − (R/a)²) >= 0).
pub(crate) struct ShadowMargin<'a> {
    orbit: &'a Orbit,
    sun: &'a Sun,
    cyl: f64,
    w2: f64,
}

impl<'a> ShadowMargin<'a> {
    pub fn new(orbit: &'a Orbit, sun: &'a Sun) -> Self {
        let k = EARTH_RADIUS_KM / orbit.a_km();
        let w = orbit.angular_rate_bound() + sun.rate_rad_s.abs();
        ShadowMargin {
            orbit,
            sun,
            cyl: 1.0 - k * k,
            w2: w * w * BOUND_SLACK,
        }
    }
}

impl Margin for ShadowMargin<'_> {
    const ROUND: Rounding = Rounding::Expand;

    #[inline]
    fn eval(&self, t_s: f64) -> Sample {
        let (s, sd) = self.orbit.unit_state(t_s);
        let (h, hd) = self.sun.state(t_s);
        let x = dot(s, h);
        let xd = dot(sd, h) + dot(s, hd);
        // |ẍ| <= W² with W = |u̇| + |Ω̇| + |λ̇|; |d²(x²)/dt²| = |2ẋ² + 2xẍ| <= 4W².
        Sample {
            comps: [
                Comp::smooth(-x, -xd, self.w2),
                Comp::smooth(x * x - self.cyl, 2.0 * x * xd, 4.0 * self.w2),
            ],
            n: 2,
        }
    }

    fn seed_after(&self, t_s: f64) -> Option<f64> {
        // Centre of the shadow arc: the anti-Sun direction projected into the orbit plane.
        let (p, q) = self.orbit.basis(t_s);
        let h = self.sun.direction(t_s);
        let centre = libm::atan2(dot(h, q), dot(h, p)) + TAU / 2.0;
        let du = (centre - self.orbit.angles(t_s).1).rem_euclid(TAU);
        let t = t_s + du / self.orbit.u_rate_rad_s();
        (t > t_s).then_some(t)
    }

    fn summary(&self, _t_s: f64) -> (f64, f64) {
        (0.0, 0.0)
    }
}

/// Inter-satellite link: range within the maximum, and the segment between the two spacecraft
/// stays at least the grazing height above the surface.
///
/// The line-of-sight component is h(t) = min over σ in [0, 1] of |p_a + σ (p_b − p_a)|² − ρ².
/// Its upper slope is the partial derivative at the minimizing σ; its lower slope is the
/// negative of the largest partial derivative over σ, which bounds the decrease of a minimum.
pub(crate) struct LinkMargin<'a> {
    a: &'a Orbit,
    b: &'a Orbit,
    range2: f64,
    rho2: f64,
    g2_range: f64,
    accel: f64,
    g2_los: f64,
}

impl<'a> LinkMargin<'a> {
    /// `a` and `b` must be given in a canonical order (lower asset ID first) so that the
    /// floating-point evaluation is the same whichever way a caller names the pair.
    pub fn new(a: &'a Orbit, b: &'a Orbit, params: &LinkParams) -> Self {
        let speed = a.speed_bound_km_s() + b.speed_bound_km_s();
        let accel = a.accel_bound_km_s2() + b.accel_bound_km_s2();
        let reach = a.a_km() + b.a_km();
        let vmax = a.speed_bound_km_s().max(b.speed_bound_km_s());
        let rmax = a.a_km().max(b.a_km());
        let amax = a.accel_bound_km_s2().max(b.accel_bound_km_s2());
        let rho = EARTH_RADIUS_KM + params.min_grazing_km;
        LinkMargin {
            a,
            b,
            range2: params.max_range_km * params.max_range_km,
            rho2: rho * rho,
            // |d²|r|²/dt²| = 2|ṙ|² + 2 r·r̈ <= 2 (V² + D A).
            g2_range: 2.0 * (speed * speed + reach * accel) * BOUND_SLACK,
            accel,
            // |∂²/∂t² |p(σ)|²| = 2|ṗ|² + 2 p·p̈ <= 2 (vmax² + rmax amax).
            g2_los: 2.0 * (vmax * vmax + rmax * amax) * BOUND_SLACK,
        }
    }

    #[inline]
    fn states(&self, t_s: f64) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let (sa, sad) = self.a.unit_state(t_s);
        let (sb, sbd) = self.b.unit_state(t_s);
        let (ra, rb) = (self.a.a_km(), self.b.a_km());
        (scale(sa, ra), scale(sad, ra), scale(sb, rb), scale(sbd, rb))
    }
}

impl Margin for LinkMargin<'_> {
    const ROUND: Rounding = Rounding::Shrink;

    #[inline]
    fn eval(&self, t_s: f64) -> Sample {
        let (pa, va, pb, vb) = self.states(t_s);
        let r = sub(pb, pa);
        let rd = sub(vb, va);
        let rr = norm2(r);
        let mut range = Comp::smooth(self.range2 - rr, -2.0 * dot(r, rd), self.g2_range);
        // Local bound for τ <= T: |ṙ| <= |ṙ0| + A T, |r| <= |r0| + |ṙ0| T + A T²/2, |r̈| <= A,
        // so |d²|r|²/dt²| <= 2 ((|ṙ0| + A T)² + (|r0| + |ṙ0| T + A T²/2) A). Much tighter than
        // the global bound for neighbours that drift slowly relative to each other.
        let (t, a) = (LOCAL_HORIZON_S, self.accel);
        let (rn, vn) = (rr.sqrt(), norm2(rd).sqrt());
        let speed = vn + a * t;
        let local = 2.0 * (speed * speed + (rn + vn * t + 0.5 * a * t * t) * a) * BOUND_SLACK;
        if local < range.g2 {
            range.g2 = local;
            range.horizon = t;
        }

        let sigma = if rr > 0.0 {
            (-dot(pa, r) / rr).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p = add(pa, scale(r, sigma));
        let pd = add(va, scale(rd, sigma));
        // ∂/∂t |p(σ)|² = 2 (c0 + c1 σ + c2 σ²); bound its magnitude over σ in [0, 1].
        let (c0, c1, c2) = (dot(pa, va), dot(pa, rd) + dot(r, va), dot(r, rd));
        let mut slope = c0.abs().max((c0 + c1 + c2).abs());
        if c2 != 0.0 {
            let sv = -c1 / (2.0 * c2);
            if sv > 0.0 && sv < 1.0 {
                slope = slope.max((c0 + c1 * sv + c2 * sv * sv).abs());
            }
        }
        let los = Comp {
            v: norm2(p) - self.rho2,
            d_up: 2.0 * dot(p, pd),
            d_lo: -2.0 * slope,
            g2: self.g2_los,
            horizon: f64::INFINITY,
        };
        Sample {
            comps: [range, los],
            n: 2,
        }
    }

    fn summary(&self, t_s: f64) -> (f64, f64) {
        let pa = scale(self.a.unit_position_s(t_s), self.a.a_km());
        let pb = scale(self.b.unit_position_s(t_s), self.b.a_km());
        (norm2(sub(pb, pa)).sqrt(), 0.0)
    }
}

/// Whether `station` sees `orbit` at or above its elevation mask at `t_us`. The window finder
/// uses exactly this predicate.
pub fn ground_visible(orbit: &Orbit, station: &Station, env: &Env, t_us: i64) -> bool {
    GroundMargin::new(orbit, station, env)
        .eval(seconds(t_us))
        .ok()
}

/// Elevation of `orbit` above the local horizontal of `station` at `t_us`, rad.
pub fn elevation_rad(orbit: &Orbit, station: &Station, env: &Env, t_us: i64) -> f64 {
    GroundMargin::new(orbit, station, env)
        .summary(seconds(t_us))
        .1
}

/// Whether `orbit` is inside the cylindrical Earth shadow at `t_us`.
pub fn in_shadow(orbit: &Orbit, env: &Env, t_us: i64) -> bool {
    ShadowMargin::new(orbit, &env.sun).eval(seconds(t_us)).ok()
}

/// Whether two assets are within range with clear line of sight at `t_us`. Symmetric in its
/// arguments: the pair is evaluated with the lower asset ID first.
pub fn link_clear(a: &Asset, b: &Asset, params: &LinkParams, t_us: i64) -> bool {
    let (a, b) = if a.id <= b.id { (a, b) } else { (b, a) };
    LinkMargin::new(&a.orbit, &b.orbit, params)
        .eval(seconds(t_us))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::{Elements, Gravity};
    use crate::window::{scan, Found, Refine, Scratch, Span};
    use crate::{MICROS, STATION_ID_BASE};

    /// SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            lo + (hi - lo) * ((z >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    fn random_orbit(rng: &mut Rng, gravity: Gravity) -> Orbit {
        let e = Elements::from_degrees(
            rng.uniform(300.0, 2000.0),
            rng.uniform(0.0, 180.0),
            rng.uniform(0.0, 360.0),
            rng.uniform(0.0, 360.0),
        );
        Orbit::new(&e, gravity).unwrap()
    }

    fn random_station(rng: &mut Rng) -> Station {
        Station::from_degrees(
            STATION_ID_BASE,
            rng.uniform(-89.0, 89.0),
            rng.uniform(-180.0, 180.0),
            rng.uniform(0.0, 30.0),
        )
    }

    /// Check the two inequalities of the module documentation for every component of `m` at
    /// `t` against the predicate itself at later times. `scale` sets the rounding allowance.
    /// Returns how many (component, τ) cases were checked.
    fn check_bounds<M: Margin>(label: &str, m: &M, t: f64, scale: f64) -> usize {
        let s = m.eval(t);
        let mut checked = 0;
        for (k, c) in s.comps[..s.n].iter().enumerate() {
            for tau in [0.25, 1.0, 3.0, 10.0, 30.0, 60.0, 150.0, 400.0, 1000.0] {
                if tau > c.horizon {
                    continue;
                }
                let later = m.eval(t + tau).comps[k].v;
                let slack = 1e-9 * (scale + c.v.abs() + later.abs());
                let upper = c.v + c.d_up * tau + 0.5 * c.g2 * tau * tau;
                let lower = c.v + c.d_lo * tau - 0.5 * c.g2 * tau * tau;
                assert!(
                    later <= upper + slack,
                    "{label} comp {k} t {t} τ {tau}: {later} above the upper bound {upper}"
                );
                assert!(
                    later >= lower - slack,
                    "{label} comp {k} t {t} τ {tau}: {later} below the lower bound {lower}"
                );
                checked += 1;
            }
        }
        checked
    }

    #[test]
    fn every_component_respects_its_slope_and_curvature_bounds() {
        let mut rng = Rng(0x000B_00D5);
        let env = Env {
            earth_angle0_rad: 0.4,
            sun: Sun {
                // A fast Sun makes the Sun-rate terms of the shadow bound matter.
                rate_rad_s: 3e-4,
                ..Sun::default()
            },
        };
        let mut checked = 0;
        for case in 0..300 {
            let gravity = if case % 2 == 0 {
                Gravity::J2
            } else {
                Gravity::Spherical
            };
            let (oa, ob) = (
                random_orbit(&mut rng, gravity),
                random_orbit(&mut rng, gravity),
            );
            let st = random_station(&mut rng);
            let params = LinkParams::new(rng.uniform(500.0, 12000.0), rng.uniform(-50.0, 300.0));
            let ground = GroundMargin::new(&oa, &st, &env);
            let shadow = ShadowMargin::new(&oa, &env.sun);
            let link = LinkMargin::new(&oa, &ob, &params);
            let link_scale = (oa.a_km() + ob.a_km()).powi(2);
            for _ in 0..12 {
                let t = rng.uniform(0.0, 86_400.0);
                checked += check_bounds("ground", &ground, t, 1.0);
                checked += check_bounds("shadow", &shadow, t, 1.0);
                checked += check_bounds("link", &link, t, link_scale);
            }
        }
        assert!(checked > 50_000, "{checked}");
    }

    /// A margin with its closed-form seeds removed: only the certified bounds decide where the
    /// finder samples.
    struct NoSeed<'a, M>(&'a M);

    impl<M: Margin> Margin for NoSeed<'_, M> {
        const ROUND: Rounding = M::ROUND;
        fn eval(&self, t_s: f64) -> Sample {
            self.0.eval(t_s)
        }
        fn summary(&self, t_s: f64) -> (f64, f64) {
            self.0.summary(t_s)
        }
    }

    fn windows_of<M: Margin>(m: &M, from: i64, to: i64, q: i64) -> Vec<Found> {
        let span = Span {
            s: from,
            e: to,
            hard_end: to,
            from,
            to,
            skip_initial: false,
        };
        let mut out = Vec::new();
        scan(m, &span, q, &mut Scratch::default(), |f| out.push(f));
        out
    }

    /// Every instant at which the predicate holds, sampled every `step`, must lie in a reported
    /// window widened by `step`.
    fn assert_covers<M: Margin>(label: &str, m: &M, w: &[Found], from: i64, to: i64, step: i64) {
        let mut t = from;
        while t < to {
            if m.eval(seconds(t)).ok() {
                assert!(
                    w.iter().any(|f| f.open - step <= t && t <= f.close + step),
                    "{label}: true at {t} µs but in no window of {w:?}"
                );
            }
            t += step;
        }
    }

    #[test]
    fn without_seeds_the_bounds_alone_find_near_grazing_contacts() {
        let mut rng = Rng(0x06EA_21A6);
        let env = Env::default();
        let q = Refine::new(20_000).grid_us();
        let step = 250_000;
        let mut grazing = 0;
        for case in 0..60 {
            let o = random_orbit(&mut rng, Gravity::J2);
            let mut st = random_station(&mut rng);
            let (from, to) = (0, 8 * 3600 * MICROS);
            // Raise the mask until the highest pass only just clears it.
            let peak = {
                let m = GroundMargin::new(&o, &st, &env);
                let mut best = f64::MIN;
                let mut t = from;
                while t < to {
                    best = best.max(m.summary(seconds(t)).1);
                    t += 1_000_000;
                }
                best
            };
            if peak < 0.0 {
                continue;
            }
            st.min_elevation_rad = (peak - rng.uniform(0.0, 0.01)).min(1.5);
            let m = GroundMargin::new(&o, &st, &env);
            let w = windows_of(&NoSeed(&m), from, to, q);
            assert_covers(&format!("ground case {case}"), &m, &w, from, to, step);
            grazing += w.iter().filter(|f| f.close - f.open < 60 * MICROS).count();
            // Links limited by line of sight: grazing heights near the pair's lowest segment.
            let ob = random_orbit(&mut rng, Gravity::J2);
            let params = LinkParams::new(15_000.0, rng.uniform(0.0, 400.0));
            let (a, b) = (&o, &ob);
            let lm = LinkMargin::new(a, b, &params);
            let w = windows_of(&lm, from, to, q);
            assert_covers(&format!("link case {case}"), &lm, &w, from, to, step);
        }
        assert!(grazing >= 10, "only {grazing} grazing passes");
    }
}
