//! Circular elements, secular J2 motion, regular shells and dated orbit estimates.

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use crate::frames::Sun;
use crate::vec3::{dot, V3};
use crate::{seconds, OrbitError, EARTH_RADIUS_KM, J2, MU_KM3_S2, STATION_ID_BASE};

/// Circular orbital elements at the scenario epoch (t = 0).
///
/// `arg_lat_rad` is the argument of latitude u, the angle from the ascending node to the
/// spacecraft measured in the direction of motion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Elements {
    pub a_km: f64,
    pub inclination_rad: f64,
    pub raan_rad: f64,
    pub arg_lat_rad: f64,
}

impl Elements {
    /// Elements from an altitude above the spherical Earth and angles in degrees.
    pub fn from_degrees(
        altitude_km: f64,
        inclination_deg: f64,
        raan_deg: f64,
        arg_lat_deg: f64,
    ) -> Self {
        Elements {
            a_km: EARTH_RADIUS_KM + altitude_km,
            inclination_rad: inclination_deg.to_radians(),
            raan_rad: raan_deg.to_radians(),
            arg_lat_rad: arg_lat_deg.to_radians(),
        }
    }
}

/// Which secular motion to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Gravity {
    /// Point mass: fixed node, argument of latitude advances at the Keplerian mean motion.
    Spherical,
    /// Point mass plus the secular J2 rates of the node and argument of latitude for e = 0.
    J2,
}

/// A propagatable circular orbit: angles advance linearly in time.
///
/// Not serializable on purpose: it caches derived values. Store [`Elements`] (with a
/// [`Gravity`]) or an [`EstimatedElements`] and rebuild.
///
/// Ω(t) = Ω0 + Ω̇ t and u(t) = u0 + u̇ t, with t in seconds since the scenario epoch. The rates
/// come from [`Gravity`] for a true orbit, or from an [`EstimatedElements`] for a forecast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    a_km: f64,
    inclination_rad: f64,
    sin_i: f64,
    cos_i: f64,
    raan0_rad: f64,
    raan_rate_rad_s: f64,
    u0_rad: f64,
    u_rate_rad_s: f64,
}

/// Keplerian mean motion, rad/s.
pub(crate) fn mean_motion(a_km: f64) -> f64 {
    (MU_KM3_S2 / (a_km * a_km * a_km)).sqrt()
}

/// Secular rates (Ω̇, u̇) for a circular orbit.
fn secular_rates(a_km: f64, inclination_rad: f64, gravity: Gravity) -> (f64, f64) {
    let n = mean_motion(a_km);
    match gravity {
        Gravity::Spherical => (0.0, n),
        Gravity::J2 => {
            let k = EARTH_RADIUS_KM / a_km;
            let c = libm::cos(inclination_rad);
            let factor = J2 * k * k;
            // dΩ/dt = -3/2 n J2 (R/a)^2 cos i
            // du/dt = dω/dt + dM/dt = n [1 + 3/4 J2 (R/a)^2 (8 cos^2 i - 2)]
            (
                -1.5 * n * factor * c,
                n * (1.0 + 0.75 * factor * (8.0 * c * c - 2.0)),
            )
        }
    }
}

impl Orbit {
    /// The true motion of `elements` under `gravity`.
    pub fn new(elements: &Elements, gravity: Gravity) -> Result<Self, OrbitError> {
        let (raan_rate, u_rate) = secular_rates(elements.a_km, elements.inclination_rad, gravity);
        Self::from_rates(elements, raan_rate, u_rate)
    }

    /// An orbit with explicit secular rates, for forecasts and tests.
    pub fn from_rates(
        elements: &Elements,
        raan_rate_rad_s: f64,
        u_rate_rad_s: f64,
    ) -> Result<Self, OrbitError> {
        let a = elements.a_km;
        if !(a.is_finite() && a > EARTH_RADIUS_KM) {
            return Err(OrbitError::BadRadius { a_km: a });
        }
        let finite = [
            elements.inclination_rad,
            elements.raan_rad,
            elements.arg_lat_rad,
            raan_rate_rad_s,
            u_rate_rad_s,
        ];
        if finite.iter().any(|v| !v.is_finite()) {
            return Err(OrbitError::BadParameter(
                "orbit angles and rates must be finite",
            ));
        }
        if u_rate_rad_s <= 0.0 {
            return Err(OrbitError::BadParameter(
                "argument of latitude rate must be positive",
            ));
        }
        Ok(Orbit {
            a_km: a,
            inclination_rad: elements.inclination_rad,
            sin_i: libm::sin(elements.inclination_rad),
            cos_i: libm::cos(elements.inclination_rad),
            raan0_rad: elements.raan_rad,
            raan_rate_rad_s,
            u0_rad: elements.arg_lat_rad,
            u_rate_rad_s,
        })
    }

    pub fn a_km(&self) -> f64 {
        self.a_km
    }
    pub fn inclination_rad(&self) -> f64 {
        self.inclination_rad
    }
    pub fn raan0_rad(&self) -> f64 {
        self.raan0_rad
    }
    pub fn u0_rad(&self) -> f64 {
        self.u0_rad
    }
    /// Nodal rate dΩ/dt, rad/s.
    pub fn raan_rate_rad_s(&self) -> f64 {
        self.raan_rate_rad_s
    }
    /// Argument-of-latitude rate du/dt, rad/s.
    pub fn u_rate_rad_s(&self) -> f64 {
        self.u_rate_rad_s
    }

    /// Keplerian period 2π √(a³/μ), s. Independent of the J2 setting.
    pub fn kepler_period_s(&self) -> f64 {
        TAU / mean_motion(self.a_km)
    }

    /// Time between ascending node passages, 2π / u̇, s.
    pub fn nodal_period_s(&self) -> f64 {
        TAU / self.u_rate_rad_s
    }

    /// (Ω, u) at `t_s` seconds.
    #[inline]
    pub fn angles(&self, t_s: f64) -> (f64, f64) {
        (
            self.raan0_rad + self.raan_rate_rad_s * t_s,
            self.u0_rad + self.u_rate_rad_s * t_s,
        )
    }

    /// Bound on the angular rate of the position unit vector, |u̇| + |Ω̇|, rad/s.
    #[inline]
    pub fn angular_rate_bound(&self) -> f64 {
        self.u_rate_rad_s.abs() + self.raan_rate_rad_s.abs()
    }

    /// Bound on the inertial speed, km/s.
    #[inline]
    pub fn speed_bound_km_s(&self) -> f64 {
        self.a_km * self.angular_rate_bound()
    }

    /// Bound on the inertial acceleration magnitude, km/s^2.
    #[inline]
    pub fn accel_bound_km_s2(&self) -> f64 {
        let w = self.angular_rate_bound();
        self.a_km * w * w
    }

    /// In-plane basis (P toward the ascending node, Q 90° ahead in the plane) at `t_s`.
    #[inline]
    pub(crate) fn basis(&self, t_s: f64) -> (V3, V3) {
        let raan = self.raan0_rad + self.raan_rate_rad_s * t_s;
        let (sn, cn) = libm::sincos(raan);
        (
            [cn, sn, 0.0],
            [-sn * self.cos_i, cn * self.cos_i, self.sin_i],
        )
    }

    /// Unit position and its time derivative (rad/s units) at `t_s`.
    #[inline]
    pub(crate) fn unit_state(&self, t_s: f64) -> (V3, V3) {
        let (raan, u) = self.angles(t_s);
        let (sn, cn) = libm::sincos(raan);
        let (su, cu) = libm::sincos(u);
        let ci = self.cos_i;
        let s = [
            cn * cu - sn * ci * su,
            sn * cu + cn * ci * su,
            self.sin_i * su,
        ];
        // ds/du and ds/dΩ = z × s.
        let du = [
            -cn * su - sn * ci * cu,
            -sn * su + cn * ci * cu,
            self.sin_i * cu,
        ];
        let dn = [-s[1], s[0], 0.0];
        let (ud, nd) = (self.u_rate_rad_s, self.raan_rate_rad_s);
        let v = [ud * du[0] + nd * dn[0], ud * du[1] + nd * dn[1], ud * du[2]];
        (s, v)
    }

    /// Unit position vector at `t_s` seconds.
    #[inline]
    pub(crate) fn unit_position_s(&self, t_s: f64) -> V3 {
        let (raan, u) = self.angles(t_s);
        let (sn, cn) = libm::sincos(raan);
        let (su, cu) = libm::sincos(u);
        let ci = self.cos_i;
        [
            cn * cu - sn * ci * su,
            sn * cu + cn * ci * su,
            self.sin_i * su,
        ]
    }

    /// Inertial position, km, at `t_us` microseconds.
    pub fn position_km(&self, t_us: i64) -> [f64; 3] {
        let s = self.unit_position_s(seconds(t_us));
        [s[0] * self.a_km, s[1] * self.a_km, s[2] * self.a_km]
    }

    /// Inertial velocity, km/s, at `t_us` microseconds.
    pub fn velocity_km_s(&self, t_us: i64) -> [f64; 3] {
        let (_, v) = self.unit_state(seconds(t_us));
        [v[0] * self.a_km, v[1] * self.a_km, v[2] * self.a_km]
    }

    /// Orbit normal (unit angular momentum direction) at `t_us`.
    pub fn normal(&self, t_us: i64) -> [f64; 3] {
        let (sn, cn) = libm::sincos(self.raan0_rad + self.raan_rate_rad_s * seconds(t_us));
        [self.sin_i * sn, -self.sin_i * cn, self.cos_i]
    }

    /// Solar beta angle: elevation of the Sun above the orbit plane, rad.
    pub fn beta_rad(&self, sun: &Sun, t_us: i64) -> f64 {
        let x = dot(self.normal(t_us), sun.direction(seconds(t_us)));
        libm::asin(x.clamp(-1.0, 1.0))
    }
}

/// A dated orbit estimate. Its forecast motion can differ from the truth along track.
///
/// The truth is never stored here. An estimate made at `t_est` predicts the argument of
/// latitude `u_true(t) + (e0 + e1 (t - t_est)) / a`, so its along-track error grows linearly
/// with age. Forecast windows computed from [`EstimatedElements::orbit`] can be wrong while the
/// true orbit, and every window computed from it, stays the same.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EstimatedElements {
    /// Believed elements referenced to the scenario epoch.
    pub elements: Elements,
    pub gravity: Gravity,
    /// Believed extra along-track rate relative to the modelled rate, rad/s.
    pub u_rate_bias_rad_s: f64,
    /// When the estimate was made, µs.
    pub t_est: i64,
    /// One-sigma along-track uncertainty at `t_est`, km.
    pub sigma0_km: f64,
    /// Growth of the one-sigma along-track uncertainty per second of age, km/s.
    pub sigma_rate_km_s: f64,
}

impl EstimatedElements {
    /// Build an estimate of `truth` made at `t_est` whose realized along-track error at time t
    /// is `error_km + drift_km_s * (t - t_est)` (positive: the estimate is ahead).
    ///
    /// This is how a scenario injects a known estimation error. The node holding the estimate
    /// sees only the result, never `truth`.
    pub fn from_truth(
        truth: &Elements,
        gravity: Gravity,
        t_est: i64,
        error_km: f64,
        drift_km_s: f64,
        sigma0_km: f64,
        sigma_rate_km_s: f64,
    ) -> Self {
        let a = truth.a_km;
        let mut elements = *truth;
        elements.arg_lat_rad += (error_km - drift_km_s * seconds(t_est)) / a;
        EstimatedElements {
            elements,
            gravity,
            u_rate_bias_rad_s: drift_km_s / a,
            t_est,
            sigma0_km,
            sigma_rate_km_s,
        }
    }

    /// The forecast motion.
    pub fn orbit(&self) -> Result<Orbit, OrbitError> {
        let (raan_rate, u_rate) = secular_rates(
            self.elements.a_km,
            self.elements.inclination_rad,
            self.gravity,
        );
        Orbit::from_rates(&self.elements, raan_rate, u_rate + self.u_rate_bias_rad_s)
    }

    /// Age of the estimate at `t`, µs. Negative before it was made.
    pub fn age_us(&self, t: i64) -> i64 {
        t - self.t_est
    }

    /// One-sigma along-track uncertainty at `t`, km.
    pub fn sigma_km(&self, t: i64) -> f64 {
        self.sigma0_km + self.sigma_rate_km_s * seconds(self.age_us(t)).abs()
    }

    /// One-sigma along-track uncertainty at `t` expressed as timing, µs (rounded up).
    pub fn timing_sigma_us(&self, t: i64) -> i64 {
        let speed = self.elements.a_km * mean_motion(self.elements.a_km);
        (self.sigma_km(t) / speed * 1e6).ceil() as i64
    }
}

/// A regular shell: `planes` equally spaced nodes across `raan_spread_rad`, `slots` equally
/// spaced positions per plane, and a Walker phasing factor.
///
/// Plane p has Ω = raan0 + spread · p / planes. Slot j in plane p has
/// u = 2π (j + phasing · p / planes) / slots. With spread 2π and phasing 1 this is the
/// population of experiments/visibility/probe.rs. Spread π gives a Walker star pattern with a
/// counter-rotating seam between the last and first planes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Shell {
    pub planes: u32,
    pub slots: u32,
    pub altitude_km: f64,
    pub inclination_rad: f64,
    pub raan0_rad: f64,
    pub raan_spread_rad: f64,
    pub phasing: f64,
}

impl Shell {
    /// A Walker delta shell (node spread 2π) with angles in degrees.
    pub fn delta(
        planes: u32,
        slots: u32,
        altitude_km: f64,
        inclination_deg: f64,
        phasing: f64,
    ) -> Self {
        Shell {
            planes,
            slots,
            altitude_km,
            inclination_rad: inclination_deg.to_radians(),
            raan0_rad: 0.0,
            raan_spread_rad: TAU,
            phasing,
        }
    }

    /// A Walker star shell (node spread π) with angles in degrees.
    pub fn star(
        planes: u32,
        slots: u32,
        altitude_km: f64,
        inclination_deg: f64,
        phasing: f64,
    ) -> Self {
        Shell {
            raan_spread_rad: TAU / 2.0,
            ..Shell::delta(planes, slots, altitude_km, inclination_deg, phasing)
        }
    }

    pub fn len(&self) -> u64 {
        self.planes as u64 * self.slots as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Elements of (plane, slot). Panics if either index is out of range.
    pub fn elements(&self, plane: u32, slot: u32) -> Elements {
        assert!(
            plane < self.planes && slot < self.slots,
            "slot outside shell"
        );
        let f = plane as f64 / self.planes as f64;
        Elements {
            a_km: EARTH_RADIUS_KM + self.altitude_km,
            inclination_rad: self.inclination_rad,
            raan_rad: self.raan0_rad + self.raan_spread_rad * f,
            arg_lat_rad: TAU * (slot as f64 + self.phasing * f) / self.slots as f64,
        }
    }
}

/// The serialized form of a [`Constellation`]: shells and irregular elements in ID order.
/// Deserializing revalidates and rebuilds the ID mapping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstellationSpec {
    pub shells: Vec<Shell>,
    pub irregular: Vec<Elements>,
}

impl TryFrom<ConstellationSpec> for Constellation {
    type Error = OrbitError;
    fn try_from(spec: ConstellationSpec) -> Result<Self, OrbitError> {
        Constellation::new(spec.shells, spec.irregular)
    }
}

impl From<Constellation> for ConstellationSpec {
    fn from(c: Constellation) -> Self {
        ConstellationSpec {
            shells: c.shells,
            irregular: c.irregular,
        }
    }
}

/// Where an asset ID comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Slot {
    Shell { shell: u32, plane: u32, slot: u32 },
    Irregular(u32),
}

/// A population of regular shells followed by irregular per-asset elements, with a dense,
/// stable mapping to `u32` asset IDs.
///
/// IDs are assigned shell by shell in declaration order, plane-major within a shell
/// (id = first_id(shell) + plane · slots + slot), then irregular assets in order. The ID of a
/// slot depends only on the shells declared before it and its own shell's slot count, so
/// appending shells or irregular assets never renumbers existing assets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ConstellationSpec", into = "ConstellationSpec")]
pub struct Constellation {
    shells: Vec<Shell>,
    irregular: Vec<Elements>,
    starts: Vec<u32>,
    irregular_start: u32,
}

impl Constellation {
    pub fn new(shells: Vec<Shell>, irregular: Vec<Elements>) -> Result<Self, OrbitError> {
        let mut starts = Vec::with_capacity(shells.len());
        let mut next: u64 = 0;
        for s in &shells {
            if !(s.altitude_km.is_finite() && s.altitude_km > 0.0) {
                return Err(OrbitError::BadRadius {
                    a_km: EARTH_RADIUS_KM + s.altitude_km,
                });
            }
            if !(s.inclination_rad.is_finite()
                && s.raan0_rad.is_finite()
                && s.raan_spread_rad.is_finite()
                && s.phasing.is_finite())
            {
                return Err(OrbitError::BadParameter("shell angles must be finite"));
            }
            starts.push(next as u32);
            next += s.len();
            if next >= STATION_ID_BASE as u64 {
                return Err(OrbitError::TooManyAssets(next));
            }
        }
        for e in &irregular {
            if !(e.a_km.is_finite() && e.a_km > EARTH_RADIUS_KM) {
                return Err(OrbitError::BadRadius { a_km: e.a_km });
            }
        }
        let total = next + irregular.len() as u64;
        if total >= STATION_ID_BASE as u64 {
            return Err(OrbitError::TooManyAssets(total));
        }
        Ok(Constellation {
            shells,
            irregular,
            starts,
            irregular_start: next as u32,
        })
    }

    pub fn shells(&self) -> &[Shell] {
        &self.shells
    }

    pub fn irregular(&self) -> &[Elements] {
        &self.irregular
    }

    /// Number of assets.
    pub fn len(&self) -> u32 {
        self.irregular_start + self.irregular.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Asset ID of a regular slot.
    pub fn asset_id(&self, shell: u32, plane: u32, slot: u32) -> Option<u32> {
        let s = self.shells.get(shell as usize)?;
        (plane < s.planes && slot < s.slots)
            .then(|| self.starts[shell as usize] + plane * s.slots + slot)
    }

    /// Asset ID of the k-th irregular asset.
    pub fn irregular_id(&self, k: u32) -> Option<u32> {
        ((k as usize) < self.irregular.len()).then(|| self.irregular_start + k)
    }

    /// Inverse of [`Constellation::asset_id`] and [`Constellation::irregular_id`].
    pub fn locate(&self, id: u32) -> Option<Slot> {
        if id >= self.irregular_start {
            let k = id - self.irregular_start;
            return ((k as usize) < self.irregular.len()).then_some(Slot::Irregular(k));
        }
        // starts is non-decreasing and an empty shell shares its start with its successor, so
        // the last shell starting at or before `id` is the non-empty shell that contains it.
        let shell = self.starts.partition_point(|&s| s <= id).checked_sub(1)?;
        let s = &self.shells[shell];
        let local = id - self.starts[shell];
        Some(Slot::Shell {
            shell: shell as u32,
            plane: local / s.slots,
            slot: local % s.slots,
        })
    }

    /// Elements of an asset.
    pub fn elements(&self, id: u32) -> Option<Elements> {
        match self.locate(id)? {
            Slot::Shell { shell, plane, slot } => {
                Some(self.shells[shell as usize].elements(plane, slot))
            }
            Slot::Irregular(k) => Some(self.irregular[k as usize]),
        }
    }

    /// Every asset with its true motion, in ID order.
    pub fn assets(&self, gravity: Gravity) -> Result<Vec<Asset>, OrbitError> {
        (0..self.len())
            .map(|id| {
                let e = self.elements(id).expect("dense IDs");
                Ok(Asset {
                    id,
                    orbit: Orbit::new(&e, gravity)?,
                })
            })
            .collect()
    }
}

/// An asset ID with the motion used to compute its windows (truth or forecast).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Asset {
    pub id: u32,
    pub orbit: Orbit,
}
