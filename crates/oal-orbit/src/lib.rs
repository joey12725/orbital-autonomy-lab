//! Geometry: circular J2 orbits, eclipse, ground visibility and inter-satellite contact generation.
//!
//! Every function here is a pure function of orbital elements, stations, parameters and an
//! interval of integer microseconds since the scenario epoch. Nothing reads a clock, a global
//! counter or the platform's transcendental functions: sines, cosines and arctangents come from
//! the `libm` crate so that results, and any digest built from them, are portable.
//!
//! The model is deliberately small. Orbits are circular. Oblateness enters only as the secular
//! J2 drift of the ascending node and of the argument of latitude. Earth is a sphere of radius
//! [`EARTH_RADIUS_KM`] rotating at a constant rate about the inertial z axis. The Sun direction
//! moves along the ecliptic at a constant rate. The shadow is a cylinder.
//!
//! Window edges are found by bounded stepping on the true predicate followed by bisection on a
//! power-of-two grid of microseconds. See [`window`] for the guarantee and its limits.
//!
//! Units: kilometres, seconds for rates, radians for angles, `i64` microseconds for time.

mod contacts;
mod elements;
mod frames;
mod margin;
mod par;
mod vec3;
pub mod window;

pub use contacts::{
    ground_windows, link_windows, link_windows_exhaustive, pair_ground_windows, pair_link_windows,
    pair_shadow_windows, shadow_windows, LinkParams, LinkReport, Rolling, RollingState, Source,
};
pub use elements::{
    Asset, Constellation, ConstellationSpec, Elements, EstimatedElements, Gravity, Orbit, Shell,
    Slot,
};
pub use frames::{
    elevation_rad, ground_visible, in_shadow, link_clear, visibility_threshold, Env, Station, Sun,
};
pub use window::{Kind, Refine, Window, CLOSE_CLIPPED, OPEN_CLIPPED};

/// Equatorial radius of the spherical Earth, km. Same value as the visibility probe.
pub const EARTH_RADIUS_KM: f64 = 6378.137;
/// Gravitational parameter, km^3/s^2. Same value as the visibility probe.
pub const MU_KM3_S2: f64 = 398_600.441_8;
/// Earth rotation rate, rad/s. Same value as the visibility probe.
pub const EARTH_RATE_RAD_S: f64 = 7.292115e-5;
/// Second zonal harmonic (EGM2008 value, rounded).
pub const J2: f64 = 1.082_626_68e-3;
/// Microseconds per second.
pub const MICROS: i64 = 1_000_000;
/// Ground stations, gateways and external relays use node IDs at and above this value
/// (crates/README.md). Asset IDs are below it.
pub const STATION_ID_BASE: u32 = 0xF000_0000;

/// Convert integer microseconds to seconds.
#[inline]
pub fn seconds(t_us: i64) -> f64 {
    t_us as f64 / 1e6
}

/// Invalid input. The generators validate before doing any work.
#[derive(Clone, Debug, PartialEq)]
pub enum OrbitError {
    /// Semi-major axis at or below the Earth's surface, or not finite.
    BadRadius { a_km: f64 },
    /// A shell or station parameter is out of range.
    BadParameter(&'static str),
    /// The interval is reversed.
    BadInterval { from: i64, to: i64 },
    /// The constellation would use IDs at or above [`STATION_ID_BASE`].
    TooManyAssets(u64),
    /// A station ID below [`STATION_ID_BASE`].
    StationId(u32),
    /// Two assets share an ID.
    DuplicateAsset(u32),
    /// Two stations share a node ID.
    DuplicateStation(u32),
}

impl std::fmt::Display for OrbitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrbitError::BadRadius { a_km } => {
                write!(f, "semi-major axis {a_km} km is not above the surface")
            }
            OrbitError::BadParameter(what) => write!(f, "invalid parameter: {what}"),
            OrbitError::BadInterval { from, to } => {
                write!(f, "interval [{from}, {to}) is reversed")
            }
            OrbitError::TooManyAssets(n) => {
                write!(f, "{n} assets would reach the station ID range")
            }
            OrbitError::StationId(id) => write!(f, "station ID {id:#x} is below 0xF000_0000"),
            OrbitError::DuplicateAsset(id) => write!(f, "asset ID {id} appears twice"),
            OrbitError::DuplicateStation(id) => write!(f, "station ID {id:#x} appears twice"),
        }
    }
}

impl std::error::Error for OrbitError {}
