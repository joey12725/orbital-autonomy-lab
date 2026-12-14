//! Contact generation: ground contacts, Earth shadow and inter-satellite links, one-shot and
//! rolling.
//!
//! Every generator is a pure function of (assets, stations, parameters, interval) and returns
//! windows sorted by [`Window::key`] with integer microsecond edges. The rolling form produces
//! the same windows, in the same order, a chunk at a time.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::elements::Asset;
use crate::frames::{Env, Station};
use crate::margin::{GroundMargin, LinkMargin, Margin, ShadowMargin};
use crate::par::{map_blocks, map_parts, merge_sorted};
use crate::vec3::{norm2, scale, sub, V3};
use crate::window::{scan, sort_windows, Found, Kind, Refine, Scratch, Span, Window};
use crate::{seconds, OrbitError, EARTH_RADIUS_KM};

/// Inter-satellite link geometry and the candidate index time step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkParams {
    /// Largest usable separation, km.
    pub max_range_km: f64,
    /// Lowest altitude the line of sight may graze, km above the spherical surface.
    pub min_grazing_km: f64,
    /// Length of one index bucket, µs (rounded up to a multiple of the edge grid). Affects only
    /// speed and candidate counts, never which windows are found.
    pub bucket_us: i64,
}

impl LinkParams {
    /// Range and grazing height with a 30 s index bucket.
    pub fn new(max_range_km: f64, min_grazing_km: f64) -> Self {
        LinkParams {
            max_range_km,
            min_grazing_km,
            bucket_us: 30_000_000,
        }
    }

    fn validate(&self) -> Result<(), OrbitError> {
        let ok = self.max_range_km.is_finite()
            && self.max_range_km > 0.0
            && self.min_grazing_km.is_finite()
            && self.min_grazing_km > -EARTH_RADIUS_KM
            && self.bucket_us >= 1;
        ok.then_some(()).ok_or(OrbitError::BadParameter(
            "link range, grazing height or bucket",
        ))
    }
}

/// Indexed inter-satellite windows with the work the index did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LinkReport {
    pub windows: Vec<Window>,
    /// Candidate (pair, interval) entries handed to refinement: a pair that survives the
    /// conservative bound in consecutive buckets forms one candidate.
    pub candidates: u64,
    /// Sum over buckets of the pairs surviving the bound in that bucket.
    pub bucket_pairs: u64,
    pub buckets: u64,
}

fn check_interval(from: i64, to: i64) -> Result<(), OrbitError> {
    if from > to {
        return Err(OrbitError::BadInterval { from, to });
    }
    Ok(())
}

fn check_unique(assets: &[Asset]) -> Result<(), OrbitError> {
    let mut ids: Vec<u32> = assets.iter().map(|a| a.id).collect();
    ids.sort_unstable();
    match ids.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(OrbitError::DuplicateAsset(w[0])),
        None => Ok(()),
    }
}

fn make_window<M: Margin>(m: &M, kind: Kind, a: u32, b: u32, f: Found, q: i64) -> Window {
    let (range, elevation) = m.summary(seconds(f.peak));
    Window {
        kind,
        a,
        b,
        open: f.open,
        close: f.close,
        err: q,
        clip: f.clip,
        peak: f.peak,
        peak_range_km: range,
        peak_elevation_rad: elevation,
    }
}

/// Run `f` on blocks of `0..n` in parallel, sort each block's windows in its worker, and merge.
fn sorted_parts(
    n: usize,
    threads: usize,
    grain: usize,
    f: impl Fn(std::ops::Range<usize>) -> Vec<Window> + Sync,
) -> Vec<Vec<Window>> {
    map_parts(n, threads, grain, |r| {
        let mut w = f(r);
        sort_windows(&mut w);
        w
    })
}

/// The span of one chunk [c0, c1] of a request [from, to].
fn chunk_span(c0: i64, c1: i64, from: i64, to: i64) -> Span {
    Span {
        s: c0,
        e: c1,
        hard_end: to,
        from,
        to,
        skip_initial: c0 > from,
    }
}

fn ground_chunk(
    assets: &[Asset],
    stations: &[Station],
    env: &Env,
    refine: &Refine,
    span: Span,
) -> Vec<Window> {
    let q = refine.grid_us();
    let parts = sorted_parts(assets.len(), refine.thread_count(), 8, |range| {
        let mut scratch = Scratch::default();
        let mut found = Vec::new();
        for asset in &assets[range] {
            for st in stations {
                let m = GroundMargin::new(&asset.orbit, st, env);
                scan(&m, &span, q, &mut scratch, |f| {
                    found.push(make_window(&m, Kind::Ground, asset.id, st.id, f, q))
                });
            }
        }
        found
    });
    merge_sorted(parts, Window::key, refine.thread_count())
}

fn shadow_chunk(assets: &[Asset], env: &Env, refine: &Refine, span: Span) -> Vec<Window> {
    let q = refine.grid_us();
    let parts = sorted_parts(assets.len(), refine.thread_count(), 64, |range| {
        let mut scratch = Scratch::default();
        let mut found = Vec::new();
        for asset in &assets[range] {
            let m = ShadowMargin::new(&asset.orbit, &env.sun);
            scan(&m, &span, q, &mut scratch, |f| {
                found.push(make_window(&m, Kind::Shadow, asset.id, asset.id, f, q))
            });
        }
        found
    });
    merge_sorted(parts, Window::key, refine.thread_count())
}

/// Ground contacts for every (asset, station) pair over [from, to).
///
/// `a` is the asset ID and `b` the station node ID. Windows open at or after the elevation mask
/// is reached and close at or before it is lost, each edge within `refine` grid of the truth.
pub fn ground_windows(
    assets: &[Asset],
    stations: &[Station],
    env: &Env,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<Vec<Window>, OrbitError> {
    refine.validate()?;
    check_interval(from, to)?;
    stations.iter().try_for_each(Station::validate)?;
    Ok(ground_chunk(
        assets,
        stations,
        env,
        refine,
        chunk_span(from, to, from, to),
    ))
}

/// Ground contacts for one asset and one station.
pub fn pair_ground_windows(
    asset: &Asset,
    station: &Station,
    env: &Env,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<Vec<Window>, OrbitError> {
    ground_windows(
        std::slice::from_ref(asset),
        std::slice::from_ref(station),
        env,
        &refine.with_threads(1),
        from,
        to,
    )
}

/// Earth-shadow intervals for every asset over [from, to). Edges round outward: entry early,
/// exit late. `a` = `b` = asset ID.
pub fn shadow_windows(
    assets: &[Asset],
    env: &Env,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<Vec<Window>, OrbitError> {
    refine.validate()?;
    check_interval(from, to)?;
    Ok(shadow_chunk(
        assets,
        env,
        refine,
        chunk_span(from, to, from, to),
    ))
}

/// Earth-shadow intervals for one asset.
pub fn pair_shadow_windows(
    asset: &Asset,
    env: &Env,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<Vec<Window>, OrbitError> {
    shadow_windows(
        std::slice::from_ref(asset),
        env,
        &refine.with_threads(1),
        from,
        to,
    )
}

/// Link windows for one pair, in either order. `a` < `b` in every returned window.
pub fn pair_link_windows(
    a: &Asset,
    b: &Asset,
    params: &LinkParams,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<Vec<Window>, OrbitError> {
    refine.validate()?;
    params.validate()?;
    check_interval(from, to)?;
    if a.id == b.id {
        return Err(OrbitError::DuplicateAsset(a.id));
    }
    let mut out = Vec::new();
    refine_pair(
        a,
        b,
        params,
        refine.grid_us(),
        &chunk_span(from, to, from, to),
        &mut Scratch::default(),
        &mut out,
    );
    Ok(out)
}

fn refine_pair(
    a: &Asset,
    b: &Asset,
    params: &LinkParams,
    q: i64,
    span: &Span,
    scratch: &mut Scratch,
    out: &mut Vec<Window>,
) {
    let (a, b) = if a.id < b.id { (a, b) } else { (b, a) };
    let m = LinkMargin::new(&a.orbit, &b.orbit, params);
    scan(&m, span, q, scratch, |f| {
        out.push(make_window(&m, Kind::Link, a.id, b.id, f, q))
    });
}

/// Exhaustive reference: refine every one of the N (N − 1) / 2 pairs over [from, to).
///
/// O(N²) by construction. Use it to validate [`link_windows`] on small fleets.
pub fn link_windows_exhaustive(
    assets: &[Asset],
    params: &LinkParams,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<Vec<Window>, OrbitError> {
    refine.validate()?;
    params.validate()?;
    check_interval(from, to)?;
    check_unique(assets)?;
    let q = refine.grid_us();
    let span = chunk_span(from, to, from, to);
    let parts = sorted_parts(assets.len(), refine.thread_count(), 2, |range| {
        let mut scratch = Scratch::default();
        let mut found = Vec::new();
        for i in range {
            for j in i + 1..assets.len() {
                refine_pair(
                    &assets[i],
                    &assets[j],
                    params,
                    q,
                    &span,
                    &mut scratch,
                    &mut found,
                );
            }
        }
        found
    });
    Ok(merge_sorted(parts, Window::key, refine.thread_count()))
}

/// Indexed inter-satellite windows over [from, to).
///
/// Time is cut into buckets aligned to absolute multiples of `params.bucket_us`. In each
/// bucket every asset is placed at its mid-bucket position with a sweep radius equal to its
/// speed bound times half the bucket, so the whole of its motion in the closed bucket lies in
/// that ball. Positions are binned in a cubic grid whose cell is the maximum range plus twice the
/// largest sweep radius; a pair can come within range during the bucket only if the two centres
/// are within range plus both radii, which places them in the same or adjacent cells. Pairs
/// surviving that test in consecutive buckets become one candidate interval, which is then
/// refined on the true predicate (range and line of sight). Same-plane neighbours, adjacent and
/// crossing planes, the seam, polar convergence and encounters between shells are all found by
/// the same spatial test; nothing assumes a plane structure or caps the number of peers.
pub fn link_windows(
    assets: &[Asset],
    params: &LinkParams,
    refine: &Refine,
    from: i64,
    to: i64,
) -> Result<LinkReport, OrbitError> {
    refine.validate()?;
    params.validate()?;
    check_interval(from, to)?;
    check_unique(assets)?;
    Ok(link_chunk(
        assets,
        params,
        refine,
        chunk_span(from, to, from, to),
    ))
}

const CELL_OFFSET: i64 = 1 << 20;
const CELL_MASK: i64 = (1 << 21) - 1;

#[inline]
fn cell_coord(x: f64, cell: f64) -> i64 {
    ((x / cell).floor() as i64 + CELL_OFFSET).clamp(0, CELL_MASK)
}

#[inline]
fn cell_key(c: [i64; 3]) -> u64 {
    ((c[0] as u64) << 42) | ((c[1] as u64) << 21) | c[2] as u64
}

/// Sorted pair keys (i << 32 | j, i < j as indices into `assets`) that may be within range
/// at some instant of the closed bucket [b0, b1].
fn bucket_pairs(assets: &[Asset], b0: i64, b1: i64, range_km: f64, threads: usize) -> Vec<u64> {
    let tm = (seconds(b0) + seconds(b1)) / 2.0;
    let half = seconds(b1 - b0) / 2.0;
    let centres: Vec<(V3, f64)> = map_blocks(assets.len(), threads, 4096, |r| {
        assets[r]
            .iter()
            .map(|a| {
                let p = scale(a.orbit.unit_position_s(tm), a.orbit.a_km());
                // Arc length bounds chord length; the slack covers rounding in the centre.
                (p, a.orbit.speed_bound_km_s() * half * (1.0 + 1e-9) + 1e-6)
            })
            .collect()
    });
    let rmax = centres.iter().map(|c| c.1).fold(0.0, f64::max);
    let cell = range_km + 2.0 * rmax;
    let coords: Vec<[i64; 3]> = centres
        .iter()
        .map(|(p, _)| {
            [
                cell_coord(p[0], cell),
                cell_coord(p[1], cell),
                cell_coord(p[2], cell),
            ]
        })
        .collect();
    let mut keys: Vec<(u64, u32)> = coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (cell_key(c), i as u32))
        .collect();
    keys.sort_unstable();
    map_blocks(assets.len(), threads, 512, |r| {
        let mut out = Vec::new();
        let mut local: Vec<u32> = Vec::new();
        for i in r {
            local.clear();
            let (pi, ri) = centres[i];
            let c = coords[i];
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let n = [c[0] + dx, c[1] + dy, c[2] + dz];
                        if n.iter().any(|&v| !(0..=CELL_MASK).contains(&v)) {
                            continue;
                        }
                        let k = cell_key(n);
                        let lo = keys.partition_point(|e| e.0 < k);
                        let hi = lo + keys[lo..].partition_point(|e| e.0 == k);
                        for &(_, j) in &keys[lo..hi] {
                            let j = j as usize;
                            if j <= i {
                                continue;
                            }
                            let (pj, rj) = centres[j];
                            let reach = range_km + ri + rj;
                            if norm2(sub(pi, pj)) <= reach * reach {
                                local.push(j as u32);
                            }
                        }
                    }
                }
            }
            local.sort_unstable();
            out.extend(local.iter().map(|&j| ((i as u64) << 32) | j as u64));
        }
        out
    })
}

/// Bucket boundaries in [c0, c1]: c0, every multiple of `step` strictly inside, c1.
fn bucket_edges(c0: i64, c1: i64, step: i64) -> Vec<i64> {
    let mut edges = vec![c0];
    let mut t = (c0.div_euclid(step) + 1) * step;
    while t < c1 {
        edges.push(t);
        t += step;
    }
    if c1 > c0 {
        edges.push(c1);
    }
    edges
}

fn link_chunk(assets: &[Asset], params: &LinkParams, refine: &Refine, span: Span) -> LinkReport {
    let q = refine.grid_us();
    let threads = refine.thread_count();
    let step = (params.bucket_us.max(1) + q - 1) / q * q;
    let edges = bucket_edges(span.s, span.e, step);
    let mut report = LinkReport::default();
    // Bucket k is [edges[k], edges[k + 1]]; a single instant when the chunk is empty.
    let last = edges.len() - 1;
    let bucket = |k: usize| (edges[k], edges[(k + 1).min(last)]);
    let count = last.max(1);
    // Candidate intervals as (i, j, first edge index, last edge index), 16 bytes each.
    let mut candidates: Vec<[u32; 4]> = Vec::new();
    let mut active: Vec<(u64, u32)> = Vec::new();
    let mut next: Vec<(u64, u32)> = Vec::new();
    let close = |key: u64, s: u32, e: usize, out: &mut Vec<[u32; 4]>| {
        out.push([(key >> 32) as u32, key as u32, s, e as u32])
    };
    for k in 0..count {
        let (b0, b1) = bucket(k);
        let pairs = bucket_pairs(assets, b0, b1, params.max_range_km, threads);
        report.buckets += 1;
        report.bucket_pairs += pairs.len() as u64;
        next.clear();
        let (mut x, mut y) = (0, 0);
        while x < active.len() || y < pairs.len() {
            let ka = active.get(x).map_or(u64::MAX, |a| a.0);
            let kb = pairs.get(y).copied().unwrap_or(u64::MAX);
            if ka < kb {
                close(ka, active[x].1, k, &mut candidates);
                x += 1;
            } else if kb < ka {
                next.push((kb, k as u32));
                y += 1;
            } else {
                next.push(active[x]);
                x += 1;
                y += 1;
            }
        }
        std::mem::swap(&mut active, &mut next);
    }
    for &(key, s) in &active {
        close(key, s, last, &mut candidates);
    }
    drop(active);
    drop(next);
    report.candidates = candidates.len() as u64;
    let parts = sorted_parts(candidates.len(), threads, 256, |r| {
        let mut scratch = Scratch::default();
        let mut found = Vec::new();
        for &[i, j, ks, ke] in &candidates[r] {
            let (s, e) = (edges[ks as usize], edges[ke as usize]);
            let sub_span = Span {
                s,
                e,
                skip_initial: span.skip_initial && s == span.s,
                ..span
            };
            refine_pair(
                &assets[i as usize],
                &assets[j as usize],
                params,
                q,
                &sub_span,
                &mut scratch,
                &mut found,
            );
        }
        found
    });
    drop(candidates);
    report.windows = merge_sorted(parts, Window::key, threads);
    report
}

/// What a [`Rolling`] generator produces.
#[derive(Clone, Copy, Debug)]
pub enum Source<'a> {
    Ground {
        assets: &'a [Asset],
        stations: &'a [Station],
        env: Env,
    },
    Shadow {
        assets: &'a [Asset],
        env: Env,
    },
    Links {
        assets: &'a [Asset],
        params: LinkParams,
    },
}

/// Incremental, rolling-horizon form of the generators.
///
/// Work proceeds in chunks of `chunk_us` (rounded up to a multiple of the edge grid and aligned
/// to absolute multiples of it). A window is released once no later chunk can produce a window
/// that sorts before it. Each released window is complete: one still open at the end of its
/// chunk is followed on the true predicate until it closes or the request ends. The sequence of
/// windows is identical to the one-shot generator over the same [from, to), whatever the chunk
/// size or the horizons requested.
pub struct Rolling<'a> {
    source: Source<'a>,
    refine: Refine,
    from: i64,
    to: i64,
    chunk: i64,
    done: i64,
    started: bool,
    pending: Vec<Window>,
    ready: VecDeque<Window>,
    candidates: u64,
    bucket_pairs: u64,
}

impl<'a> Rolling<'a> {
    pub fn new(
        source: Source<'a>,
        refine: Refine,
        from: i64,
        to: i64,
        chunk_us: i64,
    ) -> Result<Self, OrbitError> {
        refine.validate()?;
        check_interval(from, to)?;
        if chunk_us < 1 {
            return Err(OrbitError::BadParameter("chunk length must be positive"));
        }
        match &source {
            Source::Ground { stations, .. } => stations.iter().try_for_each(Station::validate)?,
            Source::Shadow { .. } => {}
            Source::Links { assets, params } => {
                params.validate()?;
                check_unique(assets)?;
            }
        }
        let q = refine.grid_us();
        Ok(Rolling {
            source,
            refine,
            from,
            to,
            chunk: (chunk_us + q - 1) / q * q,
            done: from,
            started: false,
            pending: Vec::new(),
            ready: VecDeque::new(),
            candidates: 0,
            bucket_pairs: 0,
        })
    }

    /// Everything before this time has been searched.
    pub fn searched_to(&self) -> i64 {
        self.done
    }

    pub fn is_finished(&self) -> bool {
        self.started && self.done >= self.to && self.ready.is_empty()
    }

    /// Link candidates refined so far (zero for other sources).
    pub fn link_candidates(&self) -> u64 {
        self.candidates
    }

    /// Sum of per-bucket surviving pairs so far (zero for other sources).
    pub fn link_bucket_pairs(&self) -> u64 {
        self.bucket_pairs
    }

    /// Search one more chunk. Returns false when the request is exhausted.
    fn step(&mut self) -> bool {
        if self.started && self.done >= self.to {
            return false;
        }
        let c0 = self.done;
        let c1 = ((c0.div_euclid(self.chunk) + 1) * self.chunk).min(self.to);
        let span = chunk_span(c0, c1, self.from, self.to);
        let mut found = match self.source {
            Source::Ground {
                assets,
                stations,
                env,
            } => ground_chunk(assets, stations, &env, &self.refine, span),
            Source::Shadow { assets, env } => shadow_chunk(assets, &env, &self.refine, span),
            Source::Links { assets, params } => {
                let r = link_chunk(assets, &params, &self.refine, span);
                self.candidates += r.candidates;
                self.bucket_pairs += r.bucket_pairs;
                r.windows
            }
        };
        self.started = true;
        self.done = c1;
        self.pending.append(&mut found);
        sort_windows(&mut self.pending);
        // A later chunk only opens windows at or after c1.
        let cut = if c1 >= self.to {
            self.pending.len()
        } else {
            self.pending.partition_point(|w| w.open < c1)
        };
        self.ready.extend(self.pending.drain(..cut));
        true
    }

    /// Every window not yet returned whose opening is before `horizon`, in order. Searches as
    /// far as needed. A horizon at or past the end of the request returns everything left.
    pub fn advance(&mut self, horizon: i64) -> Vec<Window> {
        // Windows opening before `done` are all released, so searching to the horizon suffices.
        while !(self.started && self.done >= horizon) && self.step() {}
        let n = self.ready.iter().take_while(|w| w.open < horizon).count();
        self.ready.drain(..n).collect()
    }
}

impl Iterator for Rolling<'_> {
    type Item = Window;

    fn next(&mut self) -> Option<Window> {
        while self.ready.is_empty() {
            if !self.step() {
                return None;
            }
        }
        self.ready.pop_front()
    }
}
