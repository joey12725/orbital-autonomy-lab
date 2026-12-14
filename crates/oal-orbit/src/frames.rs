//! Rotating Earth, ground stations and the Sun direction.

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use crate::vec3::V3;
use crate::{OrbitError, EARTH_RADIUS_KM, EARTH_RATE_RAD_S, STATION_ID_BASE};

/// Mean ecliptic longitude of the Sun advancing at a constant rate, with a fixed obliquity.
///
/// Direction in the inertial frame: (cos λ, sin λ cos ε, sin λ sin ε), λ = λ0 + λ̇ t.
/// This ignores the equation of centre (up to about 1.9° in longitude), which is acceptable for
/// a cylindrical shadow on synthetic shells and is stated wherever eclipse timing is reported.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sun {
    pub longitude0_rad: f64,
    pub rate_rad_s: f64,
    pub obliquity_rad: f64,
}

impl Default for Sun {
    /// March equinox at the epoch, one sidereal year per revolution, obliquity 23.4392911°.
    fn default() -> Self {
        Sun {
            longitude0_rad: 0.0,
            rate_rad_s: TAU / (365.256_363_004 * 86_400.0),
            obliquity_rad: 23.439_291_1_f64.to_radians(),
        }
    }
}

impl Sun {
    /// Unit vector toward the Sun at `t_s` seconds.
    #[inline]
    pub fn direction(&self, t_s: f64) -> V3 {
        let (sl, cl) = libm::sincos(self.longitude0_rad + self.rate_rad_s * t_s);
        let (se, ce) = libm::sincos(self.obliquity_rad);
        [cl, sl * ce, sl * se]
    }

    /// Unit vector toward the Sun and its time derivative.
    #[inline]
    pub(crate) fn state(&self, t_s: f64) -> (V3, V3) {
        let (sl, cl) = libm::sincos(self.longitude0_rad + self.rate_rad_s * t_s);
        let (se, ce) = libm::sincos(self.obliquity_rad);
        let w = self.rate_rad_s;
        ([cl, sl * ce, sl * se], [-w * sl, w * cl * ce, w * cl * se])
    }
}

/// The frame conventions shared by every predicate.
///
/// The inertial frame has z along the rotation axis. Earth's rotation angle is
/// `earth_angle0_rad + EARTH_RATE_RAD_S · t`; a station at longitude 0 sits at that inertial
/// angle. With `earth_angle0_rad = 0` this matches experiments/visibility/probe.rs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Env {
    pub earth_angle0_rad: f64,
    pub sun: Sun,
}

impl Default for Env {
    fn default() -> Self {
        Env {
            earth_angle0_rad: 0.0,
            sun: Sun::default(),
        }
    }
}

/// A ground station on the spherical Earth with an elevation mask.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Station {
    /// Node ID, at or above [`STATION_ID_BASE`].
    pub id: u32,
    pub lat_rad: f64,
    pub lon_rad: f64,
    pub min_elevation_rad: f64,
}

impl Station {
    pub fn from_degrees(id: u32, lat_deg: f64, lon_deg: f64, min_elevation_deg: f64) -> Self {
        Station {
            id,
            lat_rad: lat_deg.to_radians(),
            lon_rad: lon_deg.to_radians(),
            min_elevation_rad: min_elevation_deg.to_radians(),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), OrbitError> {
        if self.id < STATION_ID_BASE {
            return Err(OrbitError::StationId(self.id));
        }
        let ok = self.lat_rad.is_finite()
            && self.lat_rad.abs() <= TAU / 4.0
            && self.lon_rad.is_finite()
            && self.min_elevation_rad.is_finite()
            && self.min_elevation_rad > -TAU / 4.0
            && self.min_elevation_rad < TAU / 4.0;
        if ok {
            Ok(())
        } else {
            Err(OrbitError::BadParameter(
                "station latitude, longitude or mask",
            ))
        }
    }

    /// Unit vector to the station and its time derivative at `t_s`.
    #[inline]
    pub(crate) fn state(&self, env: &Env, t_s: f64) -> (V3, V3) {
        let (sl, cl) = libm::sincos(self.lat_rad);
        let (st, ct) = libm::sincos(env.earth_angle0_rad + self.lon_rad + EARTH_RATE_RAD_S * t_s);
        let w = EARTH_RATE_RAD_S;
        ([cl * ct, cl * st, sl], [-w * cl * st, w * cl * ct, 0.0])
    }
}

/// Lower bound on the dot product of station and satellite unit vectors for elevation at or
/// above `min_elevation_rad`, for a satellite at radius `a_km`.
///
/// Same formula as experiments/visibility/probe.rs: with k = R/a,
/// threshold = k cos²e + sin e √(1 − k² cos²e), the cosine of the largest Earth-central angle.
pub fn visibility_threshold(a_km: f64, min_elevation_rad: f64) -> f64 {
    let k = EARTH_RADIUS_KM / a_km;
    let (se, ce) = libm::sincos(min_elevation_rad);
    k * ce * ce + se * (1.0 - (k * ce) * (k * ce)).sqrt()
}

pub use crate::margin::{elevation_rad, ground_visible, in_shadow, link_clear};
