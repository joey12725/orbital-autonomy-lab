//! Integer time. Both types count microseconds; `Time` from the scenario epoch, `Dur` as a span.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, Sub};

/// Microseconds per second.
pub const MICROS_PER_SEC: i64 = 1_000_000;

/// An instant, in microseconds from the scenario epoch. Every event time is an integer.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Time(pub i64);

/// A span of time in microseconds. May be negative (for example a deadline slack).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Dur(pub i64);

impl Time {
    /// The scenario epoch.
    pub const ZERO: Time = Time(0);
    /// The latest representable instant. Used as "never".
    pub const MAX: Time = Time(i64::MAX);

    /// Whole seconds from the epoch.
    pub const fn secs(s: i64) -> Time {
        Time(s * MICROS_PER_SEC)
    }
    /// Whole minutes from the epoch.
    pub const fn mins(m: i64) -> Time {
        Time(m * 60 * MICROS_PER_SEC)
    }
    /// Milliseconds from the epoch.
    pub const fn millis(ms: i64) -> Time {
        Time(ms * 1_000)
    }
    /// Microseconds from the epoch.
    pub const fn micros(self) -> i64 {
        self.0
    }
    /// `self + d`, or `None` on overflow.
    pub fn checked_add(self, d: Dur) -> Option<Time> {
        self.0.checked_add(d.0).map(Time)
    }
    /// `self - d`, or `None` on overflow.
    pub fn checked_sub(self, d: Dur) -> Option<Time> {
        self.0.checked_sub(d.0).map(Time)
    }
    /// `self + d`, clamped to the representable range.
    pub fn saturating_add(self, d: Dur) -> Time {
        Time(self.0.saturating_add(d.0))
    }
    /// The span from `earlier` to `self`, or `None` on overflow.
    pub fn checked_since(self, earlier: Time) -> Option<Dur> {
        self.0.checked_sub(earlier.0).map(Dur)
    }
    /// The span from `earlier` to `self`, clamped.
    pub fn saturating_since(self, earlier: Time) -> Dur {
        Dur(self.0.saturating_sub(earlier.0))
    }
}

impl Dur {
    /// No time.
    pub const ZERO: Dur = Dur(0);
    /// The longest representable span.
    pub const MAX: Dur = Dur(i64::MAX);

    /// Whole seconds.
    pub const fn secs(s: i64) -> Dur {
        Dur(s * MICROS_PER_SEC)
    }
    /// Whole minutes.
    pub const fn mins(m: i64) -> Dur {
        Dur(m * 60 * MICROS_PER_SEC)
    }
    /// Milliseconds.
    pub const fn millis(ms: i64) -> Dur {
        Dur(ms * 1_000)
    }
    /// Microseconds.
    pub const fn micros(self) -> i64 {
        self.0
    }
    /// `self + o`, or `None` on overflow.
    pub fn checked_add(self, o: Dur) -> Option<Dur> {
        self.0.checked_add(o.0).map(Dur)
    }
    /// `self - o`, or `None` on overflow.
    pub fn checked_sub(self, o: Dur) -> Option<Dur> {
        self.0.checked_sub(o.0).map(Dur)
    }
    /// `self * k`, or `None` on overflow.
    pub fn checked_mul(self, k: i64) -> Option<Dur> {
        self.0.checked_mul(k).map(Dur)
    }
    /// `self + o`, clamped.
    pub fn saturating_add(self, o: Dur) -> Dur {
        Dur(self.0.saturating_add(o.0))
    }
    /// `self - o`, clamped.
    pub fn saturating_sub(self, o: Dur) -> Dur {
        Dur(self.0.saturating_sub(o.0))
    }
    /// The time to move `bytes` at `rate` bytes per second, rounded up to a whole microsecond.
    /// Rounding up makes a completion fire late, never early. `None` when the rate is zero.
    pub fn for_bytes(bytes: u64, rate: u64) -> Option<Dur> {
        if rate == 0 {
            return None;
        }
        let us = (bytes as u128 * MICROS_PER_SEC as u128).div_ceil(rate as u128);
        i64::try_from(us).ok().map(Dur)
    }
}

impl Add<Dur> for Time {
    type Output = Time;
    /// Panics on overflow. Use [`Time::checked_add`] where overflow is possible.
    fn add(self, d: Dur) -> Time {
        self.checked_add(d).expect("time overflow")
    }
}

impl Sub<Dur> for Time {
    type Output = Time;
    fn sub(self, d: Dur) -> Time {
        self.checked_sub(d).expect("time overflow")
    }
}

impl Sub<Time> for Time {
    type Output = Dur;
    fn sub(self, o: Time) -> Dur {
        self.checked_since(o).expect("time overflow")
    }
}

impl Add for Dur {
    type Output = Dur;
    fn add(self, o: Dur) -> Dur {
        self.checked_add(o).expect("duration overflow")
    }
}

impl Sub for Dur {
    type Output = Dur;
    fn sub(self, o: Dur) -> Dur {
        self.checked_sub(o).expect("duration overflow")
    }
}

/// Writes microseconds as seconds with six decimals, using integer arithmetic only.
pub(crate) fn fmt_micros(us: i64, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let sign = if us < 0 { "-" } else { "" };
    let a = us.unsigned_abs();
    write!(f, "{sign}{}.{:06}s", a / 1_000_000, a % 1_000_000)
}

impl fmt::Display for Time {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_micros(self.0, f)
    }
}

impl fmt::Display for Dur {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_micros(self.0, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_are_exact() {
        assert_eq!(Time::secs(600).micros(), 600_000_000);
        assert_eq!(Dur::mins(70), Dur::secs(4200));
        assert_eq!(Dur::millis(1500).micros(), 1_500_000);
        assert_eq!(Time::secs(5) + Dur::secs(60), Time::secs(65));
        assert_eq!(Time::secs(630) - Time::secs(600), Dur::secs(30));
    }

    #[test]
    fn checked_arithmetic_reports_overflow() {
        assert_eq!(Time::MAX.checked_add(Dur(1)), None);
        assert_eq!(Dur::MAX.checked_mul(2), None);
        assert_eq!(Time::MAX.saturating_add(Dur(5)), Time::MAX);
    }

    #[test]
    fn transfer_time_rounds_up() {
        assert_eq!(Dur::for_bytes(5_000_000, 1_000_000), Some(Dur::secs(5)));
        assert_eq!(Dur::for_bytes(1, 3_000_000), Some(Dur(1)));
        assert_eq!(Dur::for_bytes(10, 0), None);
    }

    #[test]
    fn display_uses_integer_seconds() {
        assert_eq!(Time::secs(95).to_string(), "95.000000s");
        assert_eq!(Dur(-1_500_000).to_string(), "-1.500000s");
    }
}
