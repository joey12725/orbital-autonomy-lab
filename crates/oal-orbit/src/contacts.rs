//! Contact generation: ground contacts, Earth shadow and inter-satellite links, one-shot and
//! rolling.
//!
//! Every generator is a pure function of (assets, stations, parameters, interval) and returns
//! windows sorted by [`Window::key`] with integer microsecond edges. The rolling form produces
//! the same windows, in the same order, a chunk at a time.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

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

/// Every key of the merge must be distinct, so every asset ID must be.
fn check_unique(assets: &[Asset]) -> Result<(), OrbitError> {
    let mut ids: Vec<u32> = assets.iter().map(|a| a.id).collect();
    ids.sort_unstable();
    match ids.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(OrbitError::DuplicateAsset(w[0])),
        None => Ok(()),
    }
}

/// Each station is valid and no two share a node ID.
fn check_stations(stations: &[Station]) -> Result<(), OrbitError> {
    stations.iter().try_for_each(Station::validate)?;
    let mut ids: Vec<u32> = stations.iter().map(|s| s.id).collect();
    ids.sort_unstable();
    match ids.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(OrbitError::DuplicateStation(w[0])),
        None => Ok(()),
    }
}

/// `x` rounded up to a multiple of `q` (> 0), saturating at the largest multiple of `q`.
fn round_up_to(x: i64, q: i64) -> i64 {
    let r = x.rem_euclid(q);
    if r == 0 {
        x
    } else {
        x.checked_add(q - r).unwrap_or(i64::MAX - i64::MAX % q)
    }
}

/// The first multiple of `step` (> 0) strictly after `t`, if it is representable.
fn next_multiple_after(t: i64, step: i64) -> Option<i64> {
    t.div_euclid(step).checked_add(1)?.checked_mul(step)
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

/// Identity of a pair's window sequence: (kind, a, b) as in [`Window`].
type PairKey = (Kind, u32, u32);

/// For pairs whose last reported window extends past the searched time: where their search
/// resumes. A rolling generator carries this from one chunk to the next so that a window is
/// followed to its close once, by the chunk that reports it, and never again.
type Carry = BTreeMap<PairKey, i64>;

/// What one chunk produced: sorted windows, and resume points for windows still open at the
/// end of the chunk.
struct ChunkOut {
    windows: Vec<Window>,
    carry: Vec<(PairKey, i64)>,
}

/// Collects one worker's windows and the resume points the next chunk needs.
struct Collector {
    windows: Vec<Window>,
    carry: Vec<(PairKey, i64)>,
    chunk_end: i64,
}

impl Collector {
    fn new(span: &Span) -> Self {
        Collector {
            windows: Vec::new(),
            carry: Vec::new(),
            chunk_end: span.e,
        }
    }

    fn push(&mut self, w: Window, resume: i64) {
        if resume > self.chunk_end {
            self.carry.push(((w.kind, w.a, w.b), resume));
        }
        self.windows.push(w);
    }
}

/// The span to scan for one pair in a chunk, or `None` if a window reported by an earlier chunk
/// covers the whole chunk. Starting at the resume point skips the part of that window already
/// followed; the predicate is false there, so nothing is reported twice.
fn pair_span(span: &Span, carry: &Carry, key: PairKey) -> Option<Span> {
    let resume = match carry.get(&key) {
        Some(&r) if r > span.s => r,
        _ => return Some(*span),
    };
    (resume <= span.e).then_some(Span {
        s: resume,
        skip_initial: true,
        ..*span
    })
}

/// Per-worker sorted windows and the resume points they produced, before the merge.
struct Parts {
    windows: Vec<Vec<Window>>,
    carry: Vec<(PairKey, i64)>,
}

impl Parts {
    fn merge(self, threads: usize) -> ChunkOut {
        ChunkOut {
            windows: merge_sorted(self.windows, Window::key, threads),
            carry: self.carry,
        }
    }
}

/// Run `f` on blocks of `0..n` in parallel and sort each block's windows in its worker.
fn run_parts(
    n: usize,
    threads: usize,
    grain: usize,
    f: impl Fn(std::ops::Range<usize>) -> Collector + Sync,
) -> Parts {
    let parts = map_parts(n, threads, grain, |r| {
        let mut c = f(r);
        sort_windows(&mut c.windows);
        // Workers hold their parts until the merge: keep only what is used.
        c.windows.shrink_to_fit();
        vec![(c.windows, c.carry)]
    });
    let mut windows = Vec::with_capacity(parts.len());
    let mut carry = Vec::new();
    for (w, c) in parts.into_iter().flatten() {
        windows.push(w);
        carry.extend(c);
    }
    Parts { windows, carry }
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
    carry: &Carry,
) -> ChunkOut {
    let q = refine.grid_us();
    run_parts(assets.len(), refine.thread_count(), 8, |range| {
        let mut scratch = Scratch::default();
        let mut out = Collector::new(&span);
        for asset in &assets[range] {
            for st in stations {
                let Some(sp) = pair_span(&span, carry, (Kind::Ground, asset.id, st.id)) else {
                    continue;
                };
                let m = GroundMargin::new(&asset.orbit, st, env);
                scan(&m, &sp, q, &mut scratch, |f| {
                    out.push(
                        make_window(&m, Kind::Ground, asset.id, st.id, f, q),
                        f.resume,
                    )
                });
            }
        }
        out
    })
    .merge(refine.thread_count())
}

fn shadow_chunk(
    assets: &[Asset],
    env: &Env,
    refine: &Refine,
    span: Span,
    carry: &Carry,
) -> ChunkOut {
    let q = refine.grid_us();
    run_parts(assets.len(), refine.thread_count(), 64, |range| {
        let mut scratch = Scratch::default();
        let mut out = Collector::new(&span);
        for asset in &assets[range] {
            let Some(sp) = pair_span(&span, carry, (Kind::Shadow, asset.id, asset.id)) else {
                continue;
            };
            let m = ShadowMargin::new(&asset.orbit, &env.sun);
            scan(&m, &sp, q, &mut scratch, |f| {
                out.push(
                    make_window(&m, Kind::Shadow, asset.id, asset.id, f, q),
                    f.resume,
                )
            });
        }
        out
    })
    .merge(refine.thread_count())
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
    check_unique(assets)?;
    check_stations(stations)?;
    Ok(ground_chunk(
        assets,
        stations,
        env,
        refine,
        chunk_span(from, to, from, to),
        &Carry::new(),
    )
    .windows)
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
    check_unique(assets)?;
    Ok(shadow_chunk(
        assets,
        env,
        refine,
        chunk_span(from, to, from, to),
        &Carry::new(),
    )
    .windows)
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
    let span = chunk_span(from, to, from, to);
    let mut out = Collector::new(&span);
    refine_pair(
        a,
        b,
        params,
        refine.grid_us(),
        &span,
        &Carry::new(),
        &mut Scratch::default(),
        &mut out,
    );
    Ok(out.windows)
}

#[allow(clippy::too_many_arguments)]
fn refine_pair(
    a: &Asset,
    b: &Asset,
    params: &LinkParams,
    q: i64,
    span: &Span,
    carry: &Carry,
    scratch: &mut Scratch,
    out: &mut Collector,
) {
    let (a, b) = if a.id < b.id { (a, b) } else { (b, a) };
    let Some(sp) = pair_span(span, carry, (Kind::Link, a.id, b.id)) else {
        return;
    };
    let m = LinkMargin::new(&a.orbit, &b.orbit, params);
    scan(&m, &sp, q, scratch, |f| {
        out.push(make_window(&m, Kind::Link, a.id, b.id, f, q), f.resume)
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
    let none = Carry::new();
    let out = run_parts(assets.len(), refine.thread_count(), 2, |range| {
        let mut scratch = Scratch::default();
        let mut out = Collector::new(&span);
        for i in range {
            for j in i + 1..assets.len() {
                refine_pair(
                    &assets[i],
                    &assets[j],
                    params,
                    q,
                    &span,
                    &none,
                    &mut scratch,
                    &mut out,
                );
            }
        }
        out
    });
    Ok(out.merge(refine.thread_count()).windows)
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
    let (report, _) = link_chunk(
        assets,
        params,
        refine,
        chunk_span(from, to, from, to),
        &Carry::new(),
    );
    Ok(report)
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
    let mut t = next_multiple_after(c0, step);
    while let Some(x) = t.filter(|&x| x < c1) {
        edges.push(x);
        t = x.checked_add(step);
    }
    if c1 > c0 {
        edges.push(c1);
    }
    edges
}

fn link_chunk(
    assets: &[Asset],
    params: &LinkParams,
    refine: &Refine,
    span: Span,
    carry: &Carry,
) -> (LinkReport, Vec<(PairKey, i64)>) {
    let q = refine.grid_us();
    let threads = refine.thread_count();
    let step = round_up_to(params.bucket_us.max(1), q);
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
    let parts = run_parts(candidates.len(), threads, 256, |r| {
        let mut scratch = Scratch::default();
        let mut out = Collector::new(&span);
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
                carry,
                &mut scratch,
                &mut out,
            );
        }
        out
    });
    drop(candidates);
    let out = parts.merge(threads);
    report.windows = out.windows;
    (report, out.carry)
}

/// What a [`Rolling`] generator produces. The generator shares, and never changes, the inputs.
#[derive(Clone, Debug)]
pub enum Source {
    Ground {
        assets: Arc<[Asset]>,
        stations: Arc<[Station]>,
        env: Env,
    },
    Shadow {
        assets: Arc<[Asset]>,
        env: Env,
    },
    Links {
        assets: Arc<[Asset]>,
        params: LinkParams,
    },
}

impl Source {
    fn validate(&self) -> Result<(), OrbitError> {
        match self {
            Source::Ground {
                assets, stations, ..
            } => {
                check_unique(assets)?;
                check_stations(stations)
            }
            Source::Shadow { assets, .. } => check_unique(assets),
            Source::Links { assets, params } => {
                params.validate()?;
                check_unique(assets)
            }
        }
    }
}

/// A pair whose search resumes at `resume` because a window already released covers the time
/// before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Resume {
    kind: Kind,
    a: u32,
    b: u32,
    resume: i64,
}

/// The complete progress of a [`Rolling`] generator apart from its [`Source`]: serializable,
/// so an engine can snapshot it and continue later with [`Rolling::restore`]. Opaque.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RollingState {
    refine: Refine,
    from: i64,
    to: i64,
    chunk: i64,
    done: i64,
    started: bool,
    pending: Vec<Window>,
    ready: VecDeque<Window>,
    /// Sorted by pair.
    carry: Vec<Resume>,
    candidates: u64,
    bucket_pairs: u64,
}

/// Incremental, rolling-horizon form of the generators.
///
/// Work proceeds in chunks of `chunk_us` (rounded up to a multiple of the edge grid and aligned
/// to absolute multiples of it). A window is released once no later chunk can produce a window
/// that sorts before it. Each released window is complete: one still open at the end of its
/// chunk is followed on the true predicate until it closes or the request ends. The sequence of
/// windows is identical to the one-shot generator over the same [from, to), whatever the chunk
/// size or the horizons requested.
///
/// Cost: a window is followed to its close once, by the chunk that reports it. Later chunks
/// resume that pair's search where the window was seen to close, so the total work is the
/// one-shot work plus a per-chunk overhead, whatever the chunk size. The chunk that reports a
/// long window pays for following it: a contact that never closes (a permanent neighbour, a
/// relay always in view) is followed to `to` when it is first released, so keep `to` the real
/// end of the scenario.
///
/// `Rolling` is `Clone` for forks. [`Rolling::state`] and [`Rolling::restore`] snapshot and
/// resume it without searching again.
#[derive(Clone, Debug)]
pub struct Rolling {
    source: Source,
    refine: Refine,
    from: i64,
    to: i64,
    chunk: i64,
    done: i64,
    started: bool,
    pending: Vec<Window>,
    ready: VecDeque<Window>,
    carry: Carry,
    candidates: u64,
    bucket_pairs: u64,
}

impl Rolling {
    pub fn new(
        source: Source,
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
        source.validate()?;
        Ok(Rolling {
            source,
            refine,
            from,
            to,
            chunk: round_up_to(chunk_us, refine.grid_us()),
            done: from,
            started: false,
            pending: Vec::new(),
            ready: VecDeque::new(),
            carry: Carry::new(),
            candidates: 0,
            bucket_pairs: 0,
        })
    }

    /// Everything this generator has computed, for a snapshot.
    pub fn state(&self) -> RollingState {
        RollingState {
            refine: self.refine,
            from: self.from,
            to: self.to,
            chunk: self.chunk,
            done: self.done,
            started: self.started,
            pending: self.pending.clone(),
            ready: self.ready.clone(),
            carry: self
                .carry
                .iter()
                .map(|(&(kind, a, b), &resume)| Resume { kind, a, b, resume })
                .collect(),
            candidates: self.candidates,
            bucket_pairs: self.bucket_pairs,
        }
    }

    /// Continue from a snapshot taken with [`Rolling::state`]. `source` must be the one the
    /// snapshot was taken from; only its validity can be checked here.
    pub fn restore(source: Source, state: RollingState) -> Result<Self, OrbitError> {
        let s = state;
        s.refine.validate()?;
        check_interval(s.from, s.to)?;
        source.validate()?;
        let q = s.refine.grid_us();
        let consistent = s.chunk >= 1
            && s.chunk % q == 0
            && s.from <= s.done
            && s.done <= s.to
            && (s.done == s.from || s.done == s.to || s.done % s.chunk == 0)
            && (s.started || (s.done == s.from && s.pending.is_empty() && s.ready.is_empty()))
            && s.carry
                .windows(2)
                .all(|w| (w[0].kind, w[0].a, w[0].b) < (w[1].kind, w[1].a, w[1].b));
        if !consistent {
            return Err(OrbitError::BadParameter("rolling state is inconsistent"));
        }
        Ok(Rolling {
            source,
            refine: s.refine,
            from: s.from,
            to: s.to,
            chunk: s.chunk,
            done: s.done,
            started: s.started,
            pending: s.pending,
            ready: s.ready,
            carry: s
                .carry
                .into_iter()
                .map(|r| ((r.kind, r.a, r.b), r.resume))
                .collect(),
            candidates: s.candidates,
            bucket_pairs: s.bucket_pairs,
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
        let c1 = next_multiple_after(c0, self.chunk).map_or(self.to, |c| c.min(self.to));
        let span = chunk_span(c0, c1, self.from, self.to);
        let out = match &self.source {
            Source::Ground {
                assets,
                stations,
                env,
            } => ground_chunk(assets, stations, env, &self.refine, span, &self.carry),
            Source::Shadow { assets, env } => {
                shadow_chunk(assets, env, &self.refine, span, &self.carry)
            }
            Source::Links { assets, params } => {
                let (r, carry) = link_chunk(assets, params, &self.refine, span, &self.carry);
                self.candidates += r.candidates;
                self.bucket_pairs += r.bucket_pairs;
                ChunkOut {
                    windows: r.windows,
                    carry,
                }
            }
        };
        self.started = true;
        self.done = c1;
        // The next chunk starts at c1: only resume points after it still save work.
        self.carry.retain(|_, r| *r > c1);
        self.carry.extend(out.carry);
        let mut found = out.windows;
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

impl Iterator for Rolling {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::{Constellation, Elements, Gravity, Shell};
    use crate::par::tests::with_fine_grain;
    use crate::window::{CLOSE_CLIPPED, EVALS, OPEN_CLIPPED};
    use crate::{MICROS, STATION_ID_BASE};

    const MINUTE: i64 = 60 * MICROS;
    const HOUR: i64 = 60 * MINUTE;

    fn evals() -> u64 {
        EVALS.with(|c| c.get())
    }

    /// Twelve same-plane neighbours 30° apart: every adjacent pair is in permanent contact.
    fn ring12() -> Vec<Asset> {
        Constellation::new(vec![Shell::delta(1, 12, 560.0, 53.0, 0.0)], vec![])
            .unwrap()
            .assets(Gravity::J2)
            .unwrap()
    }

    #[test]
    fn rolling_does_not_refollow_long_windows_in_every_chunk() {
        let assets = ring12();
        let params = LinkParams::new(5000.0, 80.0);
        let refine = Refine::new(1000).with_threads(1);
        let (from, to) = (0, 8 * HOUR);
        let before = evals();
        let one = link_windows(&assets, &params, &refine, from, to)
            .unwrap()
            .windows;
        let one_shot = evals() - before;
        let before = evals();
        let rolled: Vec<_> = Rolling::new(
            Source::Links {
                assets: assets.clone().into(),
                params,
            },
            refine,
            from,
            to,
            10 * MINUTE,
        )
        .unwrap()
        .collect();
        let rolling = evals() - before;
        assert_eq!(rolled, one);
        assert!(one.iter().any(|w| w.clip == OPEN_CLIPPED | CLOSE_CLIPPED));
        // 48 chunks: re-following each permanent window to `to` in every chunk costs about 24
        // times the one-shot work (142,323 against 5,835 evaluations before the fix). Carrying
        // the known close makes it the one-shot work plus a little per chunk.
        assert!(
            rolling * 10 < one_shot * 11,
            "rolling {rolling} evaluations, one-shot {one_shot}"
        );
    }

    #[test]
    fn huge_chunk_and_bucket_lengths_do_not_overflow() {
        let assets = ring12();
        let refine = Refine::new(1000).with_threads(1);
        let env = Env::default();
        let expect = shadow_windows(&assets, &env, &refine, 0, 3 * HOUR).unwrap();
        let got: Vec<_> = Rolling::new(
            Source::Shadow {
                assets: assets.clone().into(),
                env,
            },
            refine,
            0,
            3 * HOUR,
            i64::MAX,
        )
        .unwrap()
        .collect();
        assert_eq!(got, expect);
        let params = LinkParams::new(5000.0, 80.0);
        let base = link_windows(&assets, &params, &refine, 0, HOUR).unwrap();
        let huge = LinkParams {
            bucket_us: i64::MAX,
            ..params
        };
        assert_eq!(
            link_windows(&assets, &huge, &refine, 0, HOUR)
                .unwrap()
                .windows,
            base.windows
        );
    }

    #[test]
    fn duplicate_assets_or_stations_are_rejected_by_every_generator() {
        let assets = ring12();
        let env = Env::default();
        let refine = Refine::new(1000);
        let st = Station::from_degrees(STATION_ID_BASE, 10.0, 20.0, 10.0);
        let twice = [assets[0], assets[1], assets[0]];
        assert_eq!(
            ground_windows(&twice, &[st], &env, &refine, 0, HOUR),
            Err(OrbitError::DuplicateAsset(assets[0].id))
        );
        assert_eq!(
            shadow_windows(&twice, &env, &refine, 0, HOUR),
            Err(OrbitError::DuplicateAsset(assets[0].id))
        );
        assert_eq!(
            ground_windows(&assets, &[st, st], &env, &refine, 0, HOUR),
            Err(OrbitError::DuplicateStation(st.id))
        );
        let ground = Source::Ground {
            assets: assets.clone().into(),
            stations: vec![st, st].into(),
            env,
        };
        assert!(Rolling::new(ground, refine, 0, HOUR, MINUTE).is_err());
        let shadow = Source::Shadow {
            assets: twice.to_vec().into(),
            env,
        };
        assert!(Rolling::new(shadow, refine, 0, HOUR, MINUTE).is_err());
    }

    #[test]
    fn rolling_ground_with_a_relay_always_in_view_does_the_one_shot_work() {
        // A geostationary relay over a station on the equator is in view for the whole 30-day
        // request, while a low asset's passes come and go.
        let geo = Elements::from_degrees(35_786.0, 0.0, 0.0, 0.0);
        let assets = vec![
            ring12()[0],
            Asset {
                id: 100,
                orbit: crate::elements::Orbit::new(&geo, Gravity::Spherical).unwrap(),
            },
        ];
        let stations = vec![
            Station::from_degrees(STATION_ID_BASE, 0.0, 0.0, 5.0),
            Station::from_degrees(STATION_ID_BASE + 1, 45.0, 30.0, 10.0),
        ];
        let env = Env::default();
        let refine = Refine::new(1000).with_threads(1);
        let (from, to, chunk) = (0, 30 * 24 * HOUR, HOUR);
        let before = evals();
        let one = ground_windows(&assets, &stations, &env, &refine, from, to).unwrap();
        let one_shot = evals() - before;
        assert!(one
            .iter()
            .any(|w| w.a == 100 && w.clip == OPEN_CLIPPED | CLOSE_CLIPPED));
        let before = evals();
        let source = Source::Ground {
            assets: assets.into(),
            stations: stations.into(),
            env,
        };
        let rolled: Vec<_> = Rolling::new(source, refine, from, to, chunk)
            .unwrap()
            .collect();
        let rolling = evals() - before;
        assert_eq!(rolled, one);
        // Each chunk starts each of the 4 pairs afresh; nothing else is repeated. Following the
        // relay to `to` again in each of the 720 chunks cost 355,494 evaluations against 16,380
        // one-shot before the fix.
        let overhead = 3 * 4 * (to - from) / chunk;
        assert!(
            rolling <= one_shot + overhead as u64,
            "rolling {rolling} evaluations, one-shot {one_shot}"
        );
    }

    /// Two shells and irregular assets, 36 in all.
    fn mixed36() -> Vec<Asset> {
        Constellation::new(
            vec![
                Shell::delta(3, 4, 560.0, 30.0, 1.0),
                Shell::star(3, 4, 575.0, 97.7, 1.0),
            ],
            (0..12)
                .map(|k| {
                    Elements::from_degrees(
                        500.0 + 20.0 * k as f64,
                        7.0 * k as f64,
                        31.0 * k as f64,
                        17.0 * k as f64,
                    )
                })
                .collect(),
        )
        .unwrap()
        .assets(Gravity::J2)
        .unwrap()
    }

    #[test]
    fn results_do_not_depend_on_thread_count_on_the_parallel_paths() {
        let assets = mixed36();
        let stations = vec![
            Station::from_degrees(STATION_ID_BASE, 25.0, 0.0, 10.0),
            Station::from_degrees(STATION_ID_BASE + 1, -70.0, 40.0, 0.0),
            Station::from_degrees(STATION_ID_BASE + 2, 51.5, -120.0, 25.0),
        ];
        let env = Env::default();
        let params = LinkParams::new(3000.0, 80.0);
        let (from, to) = (17, 3 * HOUR);
        let run = |threads: usize| {
            let r = Refine::new(20_000).with_threads(threads);
            let rolled: Vec<_> = Rolling::new(
                Source::Links {
                    assets: assets.clone().into(),
                    params,
                },
                r,
                from,
                to,
                13 * MINUTE,
            )
            .unwrap()
            .collect();
            (
                ground_windows(&assets, &stations, &env, &r, from, to).unwrap(),
                shadow_windows(&assets, &env, &r, from, to).unwrap(),
                link_windows(&assets, &params, &r, from, to).unwrap(),
                link_windows_exhaustive(&assets, &params, &r, from, to).unwrap(),
                rolled,
            )
        };
        let base = run(1);
        assert!(base.2.candidates > 50 && !base.0.is_empty() && !base.1.is_empty());
        for threads in [2, 3, 7, 16] {
            let (got, parallel) = with_fine_grain(|| run(threads));
            assert!(
                parallel > 20,
                "threads {threads}: {parallel} parallel calls"
            );
            assert_eq!(got, base, "threads {threads}");
        }
    }
}
