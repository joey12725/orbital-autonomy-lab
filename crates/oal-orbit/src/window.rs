//! Windows and the edge finder.
//!
//! # Guarantee
//!
//! The finder walks forward from the start of an interval. At each sample it asks every
//! component of the predicate how long its sign is certain to persist, using the value, a slope
//! and a curvature bound valid over a stated horizon (see the `margin` module). It then jumps
//! that far, rounded down to a grid of `q` microseconds, where `q` is the largest power of two not
//! above the requested tolerance, and never by less than one grid step. Where the geometry gives
//! a closed form (culmination of a ground pass, centre of a shadow arc) the predicted time is
//! added as an extra sample, never used to skip time. When two consecutive samples disagree it
//! bisects on grid points between them until they are adjacent. Approaching a crossing, the
//! certified steps shrink roughly as in Newton's method, so most brackets are already one grid
//! step wide when bisection starts.
//!
//! Consequences, each relied on by the tests:
//!
//! * A window or a gap longer than `q` cannot fall between two samples, because consecutive
//!   samples are either at most `q` apart or separated by an interval the bounds certify.
//! * A shadow longer than `q` is therefore always reported. A contact is reported only if at
//!   least two grid points lie inside it, which every contact longer than `2q` satisfies: its
//!   edges round inward to the first and last true grid points, so a contact holding at a single
//!   grid point (possible for any length up to `2q`) rounds to nothing and is dropped.
//! * Every reported edge is within `q` of a true crossing, displaced against the benefit: a
//!   contact opens late and closes early, a shadow opens early and closes late
//!   (crates/README.md, "Rounding goes against the benefit"). `Window::err` reports `q`.
//! * Every sample except the ends of the requested interval lies on the absolute grid, so an
//!   isolated crossing is reported at the same instant whichever interval, chunk or candidate
//!   bracket found it. This is what lets the rolling form and the indexed inter-satellite search
//!   agree exactly with the one-shot and exhaustive references.
//!
//! Limits: contacts shorter than `2q`, and shadows, dropouts or pairs of crossings within `q`,
//! may be dropped or merged. Near a tangency the crossing time is ill-conditioned and
//! floating-point error in the predicate, not `q`, dominates the edge error.

use serde::{Deserialize, Serialize};

use crate::margin::{Margin, Sample};
use crate::{seconds, OrbitError};

/// What a window describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Kind {
    /// `a` is the asset, `b` the station node ID.
    Ground,
    /// `a` < `b` are the two asset IDs.
    Link,
    /// `a` = `b` is the asset in the Earth's shadow.
    Shadow,
}

/// The window was already open at the start of the requested interval.
pub const OPEN_CLIPPED: u8 = 1;
/// The window was still open at the end of the requested interval.
pub const CLOSE_CLIPPED: u8 = 2;

/// A half-open interval [open, close) in microseconds during which a predicate holds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Window {
    pub kind: Kind,
    pub a: u32,
    pub b: u32,
    pub open: i64,
    pub close: i64,
    /// Bound on the displacement of each edge from the true crossing, µs. The displacement is
    /// always against the benefit (see the module documentation).
    pub err: i64,
    /// [`OPEN_CLIPPED`] and [`CLOSE_CLIPPED`] bits.
    pub clip: u8,
    /// Time of the best geometry found inside the window: highest elevation for a ground
    /// contact, shortest range for a link. Equal to `open` for a shadow.
    pub peak: i64,
    /// Slant range (ground) or separation (link) at `peak`, km. Zero for a shadow.
    pub peak_range_km: f64,
    /// Elevation at `peak` for a ground contact, rad. Zero otherwise.
    pub peak_elevation_rad: f64,
}

impl Window {
    /// Sort key: windows are returned in increasing (open, close, kind, a, b).
    pub fn key(&self) -> (i64, i64, Kind, u32, u32) {
        (self.open, self.close, self.kind, self.a, self.b)
    }

    pub fn duration_us(&self) -> i64 {
        self.close - self.open
    }

    pub fn contains(&self, t: i64) -> bool {
        self.open <= t && t < self.close
    }
}

pub(crate) fn sort_windows(w: &mut [Window]) {
    w.sort_unstable_by_key(Window::key);
}

/// Edge tolerance and parallelism.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refine {
    /// Requested edge tolerance, µs. The grid is the largest power of two not above it.
    pub tol_us: i64,
    /// Worker threads; 0 uses the available parallelism. Results do not depend on it.
    pub threads: usize,
}

impl Refine {
    pub fn new(tol_us: i64) -> Self {
        Refine { tol_us, threads: 0 }
    }

    pub fn with_threads(self, threads: usize) -> Self {
        Refine { threads, ..self }
    }

    /// Grid step q in µs: the largest power of two not above `tol_us`.
    pub fn grid_us(&self) -> i64 {
        let t = self.tol_us.max(1) as u64;
        1i64 << (63 - t.leading_zeros())
    }

    pub(crate) fn validate(&self) -> Result<(), OrbitError> {
        if self.tol_us < 1 {
            return Err(OrbitError::BadParameter("tolerance must be at least 1 µs"));
        }
        Ok(())
    }

    pub(crate) fn thread_count(&self) -> usize {
        if self.threads > 0 {
            self.threads
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        }
    }
}

/// Which way an edge rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rounding {
    /// A benefit: open at the first true grid point, close at the last true grid point.
    Shrink,
    /// A hazard: open at the last false grid point, close at the first false grid point.
    Expand,
}

/// What to scan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Span {
    /// Report windows whose opening lies in [s, e].
    pub s: i64,
    pub e: i64,
    /// Follow a window that is open at `e` until it closes or this time.
    pub hard_end: i64,
    /// The interval requested by the caller, for clip flags.
    pub from: i64,
    pub to: i64,
    /// A window already open at `s` continues one reported earlier: follow it, do not report it.
    pub skip_initial: bool,
}

/// An edge pair found by [`scan`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Found {
    pub open: i64,
    pub close: i64,
    pub clip: u8,
    pub peak: i64,
    /// The first sample after the window at which the predicate was seen false, or
    /// `span.hard_end` if the window was still open there. A later scan of the same pair may
    /// start here instead of following the window again: no window opens before it.
    pub resume: i64,
}

/// Reusable per-thread scratch for [`scan`].
#[derive(Default)]
pub(crate) struct Scratch {
    inside: Vec<(i64, Sample)>,
}

#[cfg(test)]
thread_local! {
    /// Predicate evaluations made by the finder on this thread, for work-bound tests.
    pub(crate) static EVALS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Evaluate the predicate; counted in tests.
#[inline]
fn eval<M: Margin>(m: &M, t: i64) -> Sample {
    #[cfg(test)]
    EVALS.with(|c| c.set(c.get() + 1));
    m.eval(seconds(t))
}

#[inline]
fn next_grid_after(t: i64, q: i64) -> i64 {
    (t.div_euclid(q) + 1) * q
}

#[inline]
fn next_sample(t: i64, hold_s: f64, q: i64, limit: i64) -> i64 {
    let first = next_grid_after(t, q);
    let reach = hold_s * 1e6 * (1.0 - 1e-9);
    // NaN, negative or zero: no certified hold, take one grid step.
    let tn = if reach.is_nan() || reach <= 0.0 {
        first
    } else if reach >= (limit - t) as f64 {
        limit
    } else {
        ((t + reach as i64).div_euclid(q) * q).max(first)
    };
    tn.min(limit)
}

/// Narrow a bracket whose ends disagree to adjacent grid points. Returns the two ends with
/// their samples; the first has the truth value of the original `lo`.
fn bisect<M: Margin>(
    m: &M,
    mut lo: (i64, Sample),
    mut hi: (i64, Sample),
    q: i64,
) -> ((i64, Sample), (i64, Sample)) {
    let state = lo.1.ok();
    loop {
        let first = next_grid_after(lo.0, q);
        let last = (hi.0 - 1).div_euclid(q) * q;
        if first > last {
            return (lo, hi);
        }
        let mid = first + (last - first) / q / 2 * q;
        let s = eval(m, mid);
        if s.ok() == state {
            lo = (mid, s);
        } else {
            hi = (mid, s);
        }
    }
}

/// Best geometry among the samples inside a window, refined by bisection on the sign of the
/// first component's derivative.
fn peak<M: Margin>(m: &M, samples: &[(i64, Sample)], q: i64) -> i64 {
    let v = |s: &Sample| s.comps[0].v;
    let d = |s: &Sample| s.comps[0].d_up;
    let Some(best) = (0..samples.len()).max_by(|&i, &j| {
        v(&samples[i].1)
            .total_cmp(&v(&samples[j].1))
            .then(j.cmp(&i))
    }) else {
        return i64::MIN;
    };
    let (mut lo, mut hi) = if d(&samples[best].1) > 0.0
        && best + 1 < samples.len()
        && d(&samples[best + 1].1) <= 0.0
    {
        (samples[best], samples[best + 1])
    } else if d(&samples[best].1) < 0.0 && best > 0 && d(&samples[best - 1].1) > 0.0 {
        (samples[best - 1], samples[best])
    } else {
        return samples[best].0;
    };
    loop {
        let first = next_grid_after(lo.0, q);
        let last = (hi.0 - 1).div_euclid(q) * q;
        if first > last {
            break;
        }
        let mid = first + (last - first) / q / 2 * q;
        let s = eval(m, mid);
        if d(&s) > 0.0 {
            lo = (mid, s);
        } else {
            hi = (mid, s);
        }
    }
    if v(&hi.1) > v(&lo.1) {
        hi.0
    } else {
        lo.0
    }
}

/// Find every window of `m` that opens in [span.s, span.e], following each to its close or to
/// `span.hard_end`. Calls `emit` in time order.
pub(crate) fn scan<M: Margin>(
    m: &M,
    span: &Span,
    q: i64,
    scratch: &mut Scratch,
    mut emit: impl FnMut(Found),
) {
    let buf = &mut scratch.inside;
    buf.clear();
    let mut t = span.s;
    let mut cur = eval(m, t);
    let mut inside = cur.ok();
    let mut report = inside && !span.skip_initial;
    let mut open = t;
    let mut clip = if inside && t == span.from {
        OPEN_CLIPPED
    } else {
        0
    };
    if inside {
        buf.push((t, cur));
    }
    let mut seed: Option<i64> = None;
    let mut finish = |open: i64, close: i64, clip: u8, resume: i64, buf: &[(i64, Sample)]| {
        if close > open {
            let p = peak(m, buf, q).clamp(open, close - 1);
            emit(Found {
                open,
                close,
                clip,
                peak: if M::ROUND == Rounding::Expand {
                    open
                } else {
                    p
                },
                resume,
            });
        }
    };
    loop {
        let limit = if inside { span.hard_end } else { span.e };
        if t >= limit {
            break;
        }
        if seed.is_none_or(|sd| sd <= t) {
            seed = m.seed_after(seconds(t)).map(|x| {
                let us = (x * 1e6).ceil().min(i64::MAX as f64 / 2.0) as i64;
                us.div_euclid(q) * q + if us.rem_euclid(q) == 0 { 0 } else { q }
            });
        }
        let mut tn = next_sample(t, cur.hold_s(), q, limit);
        if let Some(sd) = seed {
            if sd > t && sd < tn {
                tn = sd;
            }
        }
        let nx = eval(m, tn);
        if nx.ok() != inside {
            let (lo, hi) = bisect(m, (t, cur), (tn, nx), q);
            if inside {
                let close = match M::ROUND {
                    Rounding::Shrink => lo.0,
                    Rounding::Expand => hi.0,
                };
                if report {
                    if buf.last().is_none_or(|l| l.0 < lo.0) {
                        buf.push(lo);
                    }
                    finish(open, close, clip, hi.0, buf);
                }
                buf.clear();
                inside = false;
                report = false;
            } else {
                open = match M::ROUND {
                    Rounding::Shrink => hi.0,
                    Rounding::Expand => lo.0,
                };
                clip = 0;
                inside = true;
                report = true;
                buf.clear();
                buf.push(hi);
            }
        }
        t = tn;
        cur = nx;
        if inside && buf.last().is_none_or(|l| l.0 < t) {
            buf.push((t, cur));
        }
    }
    if inside && report {
        if span.hard_end == span.to {
            clip |= CLOSE_CLIPPED;
        }
        finish(open, span.hard_end, clip, span.hard_end, buf);
    }
}
