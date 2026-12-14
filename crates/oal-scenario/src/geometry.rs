//! Geometric contacts: windows, forecasts, eclipses and the embedded split incident, generated
//! from orbits by `oal-orbit` and baked into the scenario the shared event loop runs.
//!
//! Selected with `[fidelity] contacts = "geometric"`. Resolution is a one-shot precomputation:
//! [`compile`] turns a [`GeoSpec`] (the manifest, deserialized) and the parent fleet into a
//! plain [`Scenario`] whose `contacts` hold every window. `World::build` copies windows into its
//! links, so clone, snapshot and restore need no new state, and the scripted path of the loader
//! is untouched. [`GeometricContacts`] serves the same windows through
//! [`oal_core::ContactSource`] for `Engine::with_contacts` on large runs.
//!
//! The pipeline (every step a pure function of the parent and its asset IDs, never of which
//! assets a slice keeps; `BTreeMap` and `BTreeSet` only; timings go to the report, never into
//! anything hashed):
//!
//! 1. **Parent.** Shells plus irregular elements give a `Constellation`; the fleet file gives
//!    hardware by the same ID. Their sizes must match, and every sampled altitude must match its
//!    shell within 1 m.
//! 2. **Topology.** A declared "+Grid": fore, aft, right `(p+1, j+k)` and left. `k` is the
//!    manifest's `cross_plane_offset`; a closed delta shell with integer phasing `F` wraps the
//!    last plane to `(0, j+k+F)`. At most four inter-satellite links per satellite.
//! 3. **Roles** by the chain rule on fleet classes (`[population.chain]`) plus explicit roles.
//! 4. **True windows**: declared links, and ground contacts of every parent asset.
//! 5. **Knowledge**: forecasts from estimated elements, in [`crate::knowledge`].
//! 6. **Incident and outages**, subtracted in integer microseconds.
//! 7. **Filter**: windows shorter than the class's `min_usable_s` are dropped and counted.
//! 8. **Selection** (`[fidelity.slice]`): core, closed stubs, ghost contenders, certificates.
//! 9. **Emit**: nodes by asset ID (stations last), links by `(a, b)` with `a < b`, forecasts by
//!    `(node, opens, station)`, jobs as cohort, far side, then background by `(asset, k)`.
//!
//! Stated limits: circular orbits with secular J2, a spherical Earth, a cylindrical shadow with
//! no penumbra, the mean-longitude Sun (up to 1.9° off), one propagation delay per link class
//! (the range bound, so it overstates), untyped terminals, no acquisition time, and fleet link
//! rates ignored in favour of the class rate. One shell carries the topology.

use crate::energy::EnergyBlock;
use crate::{hardware_of, Digests, Loaded, Manifest, PolicySpec, Secs};
use oal_contract::{AssetId, Dur, Fallback, Mode, Time, PPM, REFERENCE_JOB_WORK};
use oal_core::{
    Capture, Constraint, ContactSource, ContactWindow, DecisionProfile, DirSpec, Hardware,
    IlluminationSource, JobId, JobSpec, Limits, LinkSpec, NodeKind, NodeSpec, ProtocolParams,
    Scenario, Scoring, ScriptedContacts, ServiceRate, Treatments,
};
use oal_orbit::{
    ground_windows, pair_link_windows, shadow_windows, Asset, Constellation, Elements, Env,
    EstimatedElements, Gravity, LinkParams, Refine, Shell, Station, Sun, Window, CLOSE_CLIPPED,
    EARTH_RADIUS_KM,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use toml::Value;

/// The geometry crate, for callers that build a [`GeoSpec`] in code.
pub use oal_orbit as orbit;

/// Speed of light, km/s.
const C_KM_S: f64 = 299_792.458;
/// Cohort and background job shape: the split fixture's.
pub const INPUT_BYTES: u64 = 5_000_000;
pub const RESULT_BYTES: u64 = 1_000_000;

// ----- the specification ------------------------------------------------------------------

/// A ground station.
#[derive(Clone, Debug, PartialEq)]
pub struct StationSpec {
    pub role: String,
    pub id: u32,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub min_elevation_deg: f64,
    pub terminals: u8,
}

/// The declared inter-satellite topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Topology {
    /// No inter-satellite links.
    None,
    /// Fore, aft, right `(p+1, j+k)` and left in the first shell.
    PlusGrid { cross_plane_offset: i32 },
    /// Listed pairs, for small cases built in code.
    Explicit(Vec<(u32, u32)>),
}

/// The inter-satellite link class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslClass {
    pub max_range_km: f64,
    pub min_grazing_km: f64,
    /// Bytes per second, both directions.
    pub rate: u64,
    pub control_airtime: Dur,
    pub min_usable: Dur,
}

/// The ground link class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundClass {
    pub rate: u64,
    pub control_airtime: Dur,
    pub min_usable: Dur,
}

/// Public estimation parameters: one issue at `-initial_age`, covering `[0, lookahead)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimation {
    /// Emit forecasts at all.
    pub enabled: bool,
    pub sigma0_km: f64,
    pub sigma_rate_km_per_day: f64,
    pub initial_age: Dur,
    pub lookahead: Dur,
}

/// Hidden realized errors: keyed draws from `seed`, or explicit `(e0 km, e1 km/s)` per asset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ErrorModel {
    pub seed: u64,
    pub overrides: BTreeMap<u32, (f64, f64)>,
}

/// Background load on outside compute assets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Background {
    pub seed: u64,
    pub jobs_per_compute_asset: u32,
    /// Extra jobs, one each on this many lowest-ID outside compute assets, released at the
    /// cohort release instant.
    pub coincident: u32,
    pub first_id: u64,
}

/// Per-node defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeDefaults {
    pub terminals: u8,
    pub service: ServiceRate,
    pub buffer_slots: u8,
    pub storage_bytes: u64,
}

/// Per-role overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeOverride {
    pub service: Option<ServiceRate>,
    pub terminals: Option<u8>,
    pub buffer_slots: Option<u8>,
}

/// The embedded split incident (Section 5 of the build brief).
#[derive(Clone, Debug, PartialEq)]
pub struct IncidentSpec {
    pub island: Vec<String>,
    pub holder: String,
    /// The island role whose first true pass at or after `return_not_before` is the return.
    pub return_role: String,
    pub cut: Dur,
    pub return_window: Dur,
    pub return_not_before: Time,
    /// Deadline after the forecast opening of the return pass.
    pub deadline_after: Dur,
    pub cohort_jobs: u32,
    pub first_id: u64,
    pub far_role: Option<String>,
    pub far_jobs: u32,
    pub far_first_id: u64,
}

/// Which node set an outage cuts off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutageBoundary {
    /// Every named role (the chain roles and explicit roles).
    Roles,
    /// The incident's island.
    Island,
}

/// Link classes an outage applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LinkClassName {
    Isl,
    Ground,
}

/// A declared outage: inter-satellite links with exactly one end in the set, or ground links of
/// the set, lose `[from, to)`.
#[derive(Clone, Debug, PartialEq)]
pub struct OutageSpec {
    pub name: String,
    pub boundary_of: OutageBoundary,
    pub classes: Vec<LinkClassName>,
    pub from: Time,
    pub to: Time,
}

/// Which assets a run keeps in full detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Core {
    All,
    Roles,
}

/// How a slice treats contended stations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundSlice {
    /// Every other asset with a pass at a contended station becomes a ghost contender.
    GhostContenders,
    /// No ghosts.
    None,
}

/// `[fidelity.slice]`. The inter-satellite boundary is always closed stubs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceSpec {
    pub core: Core,
    pub halo_hops: u32,
    pub ground: GroundSlice,
}

/// Everything [`compile`] needs besides the fleet. Plain data, so tests build tiny cases in
/// code.
#[derive(Clone, Debug)]
pub struct GeoSpec {
    pub name: String,
    pub horizon: Time,
    pub env: Env,
    pub gravity: Gravity,
    pub edge_tolerance_us: i64,
    /// Geometry worker threads. Results never depend on it.
    pub threads: usize,
    pub shells: Vec<Shell>,
    pub irregular: Vec<Elements>,
    pub stations: Vec<StationSpec>,
    pub topology: Topology,
    pub isl: IslClass,
    pub ground: GroundClass,
    pub estimation: Estimation,
    pub errors: ErrorModel,
    pub background: Option<Background>,
    /// `pick` of the in-plane chain rule.
    pub chain: Option<u32>,
    /// Explicit roles: name and asset.
    pub named: Vec<(String, u32)>,
    pub defaults: NodeDefaults,
    pub overrides: BTreeMap<String, NodeOverride>,
    pub incident: Option<IncidentSpec>,
    pub outages: Vec<OutageSpec>,
    pub slice: SliceSpec,
    /// Eclipses from the cylindrical shadow feed the power subsystem.
    pub illumination: bool,
    pub treatments: Treatments,
    pub protocol: ProtocolParams,
    pub decision: DecisionProfile,
    pub limits: Limits,
    pub energy: Option<EnergyBlock>,
}

impl GeoSpec {
    /// A minimal specification: no stations, no topology, perfect zero-age forecasts over the
    /// horizon, 1 MB/s links, 60 s per job.
    pub fn new(name: &str, horizon: Time) -> GeoSpec {
        GeoSpec {
            name: name.into(),
            horizon,
            env: Env::default(),
            gravity: Gravity::J2,
            edge_tolerance_us: 1000,
            threads: 1,
            shells: Vec::new(),
            irregular: Vec::new(),
            stations: Vec::new(),
            topology: Topology::None,
            isl: IslClass {
                max_range_km: 5000.0,
                min_grazing_km: 80.0,
                rate: 1_000_000,
                control_airtime: Dur::ZERO,
                min_usable: Dur::secs(1),
            },
            ground: GroundClass {
                rate: 1_000_000,
                control_airtime: Dur::ZERO,
                min_usable: Dur::secs(1),
            },
            estimation: Estimation {
                enabled: true,
                sigma0_km: 0.0,
                sigma_rate_km_per_day: 0.0,
                initial_age: Dur::ZERO,
                lookahead: Dur(horizon.0),
            },
            errors: ErrorModel::default(),
            background: None,
            chain: None,
            named: Vec::new(),
            defaults: NodeDefaults {
                terminals: 5,
                service: ServiceRate::secs_per_job(60),
                buffer_slots: 1,
                storage_bytes: 100_000_000_000,
            },
            overrides: BTreeMap::new(),
            incident: None,
            outages: Vec::new(),
            slice: SliceSpec {
                core: Core::All,
                halo_hops: 0,
                ground: GroundSlice::GhostContenders,
            },
            illumination: false,
            treatments: Treatments::default(),
            protocol: ProtocolParams::default(),
            decision: DecisionProfile::default(),
            limits: Limits::default(),
            energy: None,
        }
    }
}

// ----- sources ----------------------------------------------------------------------------

/// Resolved windows by unordered pair, keyed `(min, max)`. Geometric windows carry no slots,
/// so the order of a request does not change them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometricContacts(pub BTreeMap<(AssetId, AssetId), Vec<ContactWindow>>);

impl ContactSource for GeometricContacts {
    fn windows(&self, from: AssetId, to: AssetId) -> Vec<ContactWindow> {
        self.0
            .get(&(from.min(to), from.max(to)))
            .cloned()
            .unwrap_or_default()
    }
}

impl GeometricContacts {
    /// The same windows as a scripted list, in pair order.
    pub fn to_scripted(&self) -> ScriptedContacts {
        let mut s = ScriptedContacts::default();
        for ((a, b), w) in &self.0 {
            s.add(*a, *b, w.clone());
        }
        s
    }
}

/// Illumination from Earth-shadow windows: each shadow `[open, close)` is a step to darkness at
/// `open` and back to full sun at `close`, unless the shadow is clipped at the horizon.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GeometricIllumination(pub BTreeMap<AssetId, Vec<(Time, u32)>>);

impl GeometricIllumination {
    /// From shadow windows as `oal_orbit::shadow_windows` returns them.
    pub fn from_shadows(shadows: &[Window]) -> GeometricIllumination {
        let mut m: BTreeMap<AssetId, Vec<(Time, u32)>> = BTreeMap::new();
        for w in shadows {
            let steps = m.entry(AssetId(w.a)).or_default();
            steps.push((Time(w.open), 0));
            if w.clip & CLOSE_CLIPPED == 0 {
                steps.push((Time(w.close), PPM));
            }
        }
        for v in m.values_mut() {
            v.sort();
        }
        GeometricIllumination(m)
    }
}

impl IlluminationSource for GeometricIllumination {
    fn steps(&self, node: AssetId, horizon: Time) -> Vec<(Time, u32)> {
        self.0
            .get(&node)
            .map(|v| v.iter().copied().filter(|(t, _)| *t <= horizon).collect())
            .unwrap_or_default()
    }
}

// ----- the report -------------------------------------------------------------------------

/// What resolve found about the slice boundary.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Certificates {
    /// Every declared core-to-outside inter-satellite link has no window after outages.
    pub isl_boundary_closed: bool,
    /// Per station role: most simultaneous true passes, terminals, and whether a slice
    /// instantiated ghost contenders there.
    pub stations: BTreeMap<String, StationLoad>,
    /// Every station the core uses is uncontended or ghosted.
    pub stations_covered: bool,
    /// No asset has time-overlapping passes over two stations.
    pub one_station_at_a_time: bool,
    pub power_unconstrained: bool,
    /// All of the above, or the whole parent.
    pub slice_exact: bool,
}

/// Contention at one station.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationLoad {
    pub max_simultaneous: u32,
    pub terminals: u8,
    pub used_by_core: bool,
    pub ghosts: u32,
}

/// The resolved incident.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncidentReport {
    pub return_asset: u32,
    pub station: String,
    /// The true return pass, µs.
    pub pass: (i64, i64),
    pub cut_end: i64,
    /// End of the kept return window.
    pub keep_end: i64,
    /// The return role's issue-0 forecast of the return pass.
    pub forecast: (i64, i64),
    pub release: i64,
    pub deadline: i64,
}

/// What the compiler resolved. Timings are informational and never hashed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GeoReport {
    pub parent_assets: u32,
    pub nodes: usize,
    pub core: usize,
    pub stubs: usize,
    pub ghosts: usize,
    pub stations: usize,
    pub links_isl: usize,
    pub links_ground: usize,
    /// Emitted windows by class (`isl`, `ground`, `shadow`, `forecast`), and the parent's
    /// generated totals (`parent_isl`, `parent_ground`).
    pub windows: BTreeMap<String, u64>,
    /// Windows dropped by the `min_usable_s` filter, by class.
    pub dropped: BTreeMap<String, u64>,
    /// BLAKE3 over every emitted link's `(a, b, start, end)` in link order.
    pub window_digest: String,
    pub roles: BTreeMap<String, u32>,
    pub incident: Option<IncidentReport>,
    pub certificates: Certificates,
    pub isl_delay_us: i64,
    pub ground_delay_us: i64,
    pub timings_ms: BTreeMap<String, f64>,
}

/// The compiler's output.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub scenario: Scenario,
    pub contacts: GeometricContacts,
    pub report: GeoReport,
}

/// An emitted link: whether it is inter-satellite, and its `[start, end)` windows in µs.
type LinkWindows = (bool, Vec<(i64, i64)>);

// ----- helpers ----------------------------------------------------------------------------

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Order-preserving parallel map over at most `threads` scoped workers.
fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = threads.max(1).min(items.len().max(1));
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let chunk = items.len().div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("geometry worker"))
            .collect()
    })
}

/// `windows` minus the union of `cuts`, in integer microseconds.
pub fn subtract(windows: &[(i64, i64)], cuts: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut cuts: Vec<(i64, i64)> = cuts.iter().copied().filter(|c| c.1 > c.0).collect();
    cuts.sort();
    let mut out = Vec::new();
    for &(s, e) in windows {
        let mut cur = s;
        for &(cs, ce) in &cuts {
            if ce <= cur || cs >= e {
                continue;
            }
            if cs > cur {
                out.push((cur, cs));
            }
            cur = cur.max(ce);
            if cur >= e {
                break;
            }
        }
        if cur < e {
            out.push((cur, e));
        }
    }
    out
}

/// Most intervals open at once; half-open, so a close and an open at one instant do not
/// overlap.
pub fn max_overlap(windows: impl Iterator<Item = (i64, i64)>) -> u32 {
    let mut ev: Vec<(i64, i32)> = Vec::new();
    for (s, e) in windows {
        if e > s {
            ev.push((s, 1));
            ev.push((e, -1));
        }
    }
    ev.sort();
    let (mut c, mut m) = (0i32, 0i32);
    for (_, d) in ev {
        c += d;
        m = m.max(c);
    }
    m as u32
}

/// `ceil(km / c)` in microseconds.
pub fn delay_us(km: f64) -> i64 {
    (km / C_KM_S * 1e6).ceil() as i64
}

/// Slant range at elevation `e` from radius `a_km`.
pub fn slant_km(a_km: f64, min_elevation_rad: f64) -> f64 {
    let (s, c) = (libm::sin(min_elevation_rad), libm::cos(min_elevation_rad));
    (a_km * a_km - (EARTH_RADIUS_KM * c).powi(2)).sqrt() - EARTH_RADIUS_KM * s
}

/// The declared +Grid pairs `(a, b)` with `a < b`, in the first shell.
pub fn plus_grid(con: &Constellation, offset: i32) -> Result<BTreeSet<(u32, u32)>, String> {
    let mut pairs = BTreeSet::new();
    let Some(shell) = con.shells().first() else {
        return Ok(pairs);
    };
    if con.shells().len() > 1 {
        return Err("plus_grid topology covers one shell only".into());
    }
    let (np, ns) = (shell.planes as i64, shell.slots as i64);
    let closed = (shell.raan_spread_rad - std::f64::consts::TAU).abs() < 1e-12;
    let f = shell.phasing;
    if closed && f.fract() != 0.0 {
        return Err("a closed plus_grid needs integer Walker phasing".into());
    }
    let id = |p: i64, j: i64| (p * ns + j.rem_euclid(ns)) as u32;
    for p in 0..np {
        for j in 0..ns {
            let me = id(p, j);
            let mut others = vec![id(p, j + 1)];
            if p + 1 < np {
                others.push(id(p + 1, j + offset as i64));
            } else if closed && np > 1 {
                others.push(id(0, j + offset as i64 + f as i64));
            }
            for o in others {
                if o != me {
                    pairs.insert((me.min(o), me.max(o)));
                }
            }
        }
    }
    Ok(pairs)
}

/// The cross-plane slot offset `k` minimising the largest separation between `(0, 0)` and
/// `(1, k)` over one nodal period at 720 samples; ties go to the smaller `|k|`, then the
/// smaller `k`. Used by tests and the scale harness, never by resolution.
pub fn best_offset(shell: &Shell, gravity: Gravity) -> Result<(i32, f64), String> {
    let con = Constellation::new(vec![*shell], vec![]).map_err(|e| e.to_string())?;
    if shell.planes < 2 {
        return Err("best_offset needs two planes".into());
    }
    let assets = con.assets(gravity).map_err(|e| e.to_string())?;
    let np = assets[0].orbit.nodal_period_s();
    let s = shell.slots as i32;
    let mut best = (0i32, f64::MAX);
    for k in -(s / 2)..=(s / 2) {
        let j = k.rem_euclid(s) as usize;
        let mut hi = 0f64;
        for i in 0..720 {
            let t = (np * i as f64 / 720.0 * 1e6) as i64;
            let p = assets[0].orbit.position_km(t);
            let q = assets[shell.slots as usize + j].orbit.position_km(t);
            let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
            hi = hi.max(d);
        }
        let better = hi < best.1 - 1e-9
            || ((hi - best.1).abs() <= 1e-9
                && (k.abs() < best.0.abs() || (k.abs() == best.0.abs() && k < best.0)));
        if better {
            best = (k, hi);
        }
    }
    Ok(best)
}

/// Role names of the in-plane chain rule: planes ascending, start slots ascending, direction
/// +1 then −1. `start + i·d` for `i` in `0..6` must be compute and `start − d` relay; `pick`
/// takes the n-th match. Returns `[(R, A, ..., F)]` as `(role, asset)`.
pub fn chain_roles(
    con: &Constellation,
    kinds: &[NodeKind],
    pick: u32,
) -> Result<Vec<(String, u32)>, String> {
    let shell = con.shells().first().ok_or("the chain rule needs a shell")?;
    let (np, ns) = (shell.planes as i64, shell.slots as i64);
    if ns < 7 {
        return Err("the chain rule needs at least 7 slots per plane".into());
    }
    let mut n = 0u32;
    for p in 0..np {
        for start in 0..ns {
            for d in [1i64, -1] {
                let at = |j: i64| (p * ns + j.rem_euclid(ns)) as usize;
                let chain_ok = (0..6).all(|i| kinds[at(start + i * d)] == NodeKind::Compute);
                if chain_ok && kinds[at(start - d)] == NodeKind::Relay {
                    if n == pick {
                        let mut out = vec![("R".to_string(), at(start - d) as u32)];
                        for (i, name) in ["A", "B", "C", "D", "E", "F"].iter().enumerate() {
                            out.push((name.to_string(), at(start + i as i64 * d) as u32));
                        }
                        return Ok(out);
                    }
                    n += 1;
                }
            }
        }
    }
    Err(format!(
        "the chain rule found {n} matching chains; pick = {pick} is out of range"
    ))
}

/// The realized along-track error `(e0 km, e1 km/s)` of one asset's estimate.
fn ephemeris_error(spec: &GeoSpec, asset: u32) -> (f64, f64) {
    if let Some(o) = spec.errors.overrides.get(&asset) {
        return *o;
    }
    let u = |k: u64| {
        let d = oal_core::rng::draw(spec.errors.seed, "ephemeris", asset as u64, 0, k);
        (d >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    };
    let r3 = 3f64.sqrt();
    let rate = spec.estimation.sigma_rate_km_per_day / 86_400.0;
    (
        (2.0 * u(0) - 1.0) * r3 * spec.estimation.sigma0_km,
        (2.0 * u(1) - 1.0) * r3 * rate,
    )
}

/// The only place an estimate is made from truth.
fn estimate_of(spec: &GeoSpec, truth: &Elements, asset: u32) -> EstimatedElements {
    let (e0, e1) = ephemeris_error(spec, asset);
    EstimatedElements::from_truth(
        truth,
        spec.gravity,
        -spec.estimation.initial_age.0,
        e0,
        e1,
        spec.estimation.sigma0_km,
        spec.estimation.sigma_rate_km_per_day / 86_400.0,
    )
}

fn floor_u(seed: u64, asset: u32, k: u64) -> f64 {
    let d = oal_core::rng::draw(seed, "background", asset as u64, k, 0);
    (d >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

fn role_name(roles_by_asset: &BTreeMap<u32, String>, id: u32) -> String {
    roles_by_asset
        .get(&id)
        .cloned()
        .unwrap_or_else(|| format!("a{id:03}"))
}

fn job(id: u64, holder: u32, release: Time, deadline: Time) -> JobSpec {
    JobSpec {
        id: JobId(id),
        input_bytes: INPUT_BYTES,
        result_bytes: RESULT_BYTES,
        work: REFERENCE_JOB_WORK,
        release,
        deadline,
        value: 1,
        holder: AssetId(holder),
        model_version: 1,
    }
}

// ----- the compiler -----------------------------------------------------------------------

/// Compiles a geometric specification against the parent fleet. Pure: no clock reaches the
/// scenario, only the report's timings.
pub fn compile(spec: &GeoSpec, fleet: Option<&fleet_sample::Fleet>) -> Result<Compiled, String> {
    let t_all = Instant::now();
    let mut timings: BTreeMap<String, f64> = BTreeMap::new();
    let h = spec.horizon.0;
    if h <= 0 {
        return Err("horizon must be positive".into());
    }
    let refine = Refine::new(spec.edge_tolerance_us).with_threads(spec.threads.max(1));

    // 1. Parent.
    let t = Instant::now();
    let con = Constellation::new(spec.shells.clone(), spec.irregular.clone())
        .map_err(|e| format!("constellation: {e}"))?;
    let n = con.len();
    if n == 0 {
        return Err("the parent has no assets".into());
    }
    let assets = con
        .assets(spec.gravity)
        .map_err(|e| format!("constellation: {e}"))?;
    let elements: Vec<Elements> = (0..n)
        .map(|id| con.elements(id).expect("dense IDs"))
        .collect();
    let mut kinds = vec![NodeKind::Compute; n as usize];
    let mut hardware = vec![Hardware::default(); n as usize];
    if let Some(f) = fleet {
        if f.count() != n {
            return Err(format!(
                "the fleet has {} assets but the constellation has {n}",
                f.count()
            ));
        }
        for id in 0..n {
            let s = f.sample(id)?;
            let alt = elements[id as usize].a_km - EARTH_RADIUS_KM;
            if (s.altitude_km - alt).abs() > 1e-3 {
                return Err(format!(
                    "asset {id}: fleet altitude {} km does not match its orbit at {alt} km",
                    s.altitude_km
                ));
            }
            kinds[id as usize] = if s.kind == "compute" {
                NodeKind::Compute
            } else {
                NodeKind::Relay
            };
            hardware[id as usize] = hardware_of(&s);
        }
    }
    let mut stations: Vec<Station> = Vec::new();
    let mut station_role: BTreeMap<u32, &StationSpec> = BTreeMap::new();
    for s in &spec.stations {
        if s.id < AssetId::EXTERNAL_BASE {
            return Err(format!(
                "station {} needs an asset at or above 0xF000_0000",
                s.role
            ));
        }
        if station_role.insert(s.id, s).is_some() {
            return Err(format!("station asset {:#x} is listed twice", s.id));
        }
        stations.push(Station::from_degrees(
            s.id,
            s.lat_deg,
            s.lon_deg,
            s.min_elevation_deg,
        ));
    }
    timings.insert("parent".into(), ms(t));

    // 2. Topology.
    let t = Instant::now();
    let pairs = match &spec.topology {
        Topology::None => BTreeSet::new(),
        Topology::PlusGrid { cross_plane_offset } => plus_grid(&con, *cross_plane_offset)?,
        Topology::Explicit(v) => {
            let mut s = BTreeSet::new();
            for &(a, b) in v {
                if a == b || a >= n || b >= n {
                    return Err(format!("declared link {a}-{b} is not between two assets"));
                }
                s.insert((a.min(b), a.max(b)));
            }
            s
        }
    };
    let mut neighbours: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(a, b) in &pairs {
        neighbours.entry(a).or_default().push(b);
        neighbours.entry(b).or_default().push(a);
    }
    for (a, v) in &neighbours {
        if v.len() > oal_contract::MAX_PEERS {
            return Err(format!(
                "asset {a} has {} declared inter-satellite neighbours; the record shows at most {}",
                v.len(),
                oal_contract::MAX_PEERS
            ));
        }
    }

    // 3. Roles.
    let mut roles: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(pick) = spec.chain {
        for (r, a) in chain_roles(&con, &kinds, pick)? {
            roles.insert(r, a);
        }
    }
    for (r, a) in &spec.named {
        if *a >= n {
            return Err(format!("role `{r}` names asset {a} outside the parent"));
        }
        if roles.insert(r.clone(), *a).is_some() {
            return Err(format!("role `{r}` is assigned twice"));
        }
    }
    let mut roles_by_asset: BTreeMap<u32, String> = BTreeMap::new();
    for (r, a) in &roles {
        if let Some(prev) = roles_by_asset.insert(*a, r.clone()) {
            return Err(format!("asset {a} holds roles `{prev}` and `{r}`"));
        }
    }
    for s in &spec.stations {
        if roles.contains_key(&s.role) {
            return Err(format!(
                "station role `{}` is also a satellite role",
                s.role
            ));
        }
    }
    for r in spec.overrides.keys() {
        if !roles.contains_key(r) {
            return Err(format!(
                "population.roles names `{r}`, which no rule assigns"
            ));
        }
    }
    let role_set: BTreeSet<u32> = roles.values().copied().collect();
    let terminals_of = |id: u32| -> u8 {
        roles_by_asset
            .get(&id)
            .and_then(|r| spec.overrides.get(r))
            .and_then(|o| o.terminals)
            .unwrap_or(spec.defaults.terminals)
    };
    for id in 0..n {
        let deg = neighbours.get(&id).map_or(0, Vec::len);
        if (terminals_of(id) as usize) < deg + 1 {
            return Err(format!(
                "asset {id} has {} terminals for {deg} inter-satellite links plus ground",
                terminals_of(id)
            ));
        }
    }

    // Core and halo, on the declared graph.
    let mut core: BTreeSet<u32> = match spec.slice.core {
        Core::All => (0..n).collect(),
        Core::Roles => {
            if role_set.is_empty() {
                return Err("slice core = \"roles\" but no roles are assigned".into());
            }
            role_set.clone()
        }
    };
    for _ in 0..spec.slice.halo_hops {
        let grow: Vec<u32> = core
            .iter()
            .flat_map(|c| neighbours.get(c).cloned().unwrap_or_default())
            .collect();
        core.extend(grow);
    }
    timings.insert("topology".into(), ms(t));

    // 4. True windows.
    let lp = LinkParams::new(spec.isl.max_range_km, spec.isl.min_grazing_km);
    let t = Instant::now();
    let pair_list: Vec<(u32, u32)> = pairs.iter().copied().collect();
    let isl_raw: Vec<Result<Vec<Window>, String>> = par_map(&pair_list, spec.threads, |&(a, b)| {
        pair_link_windows(
            &assets[a as usize],
            &assets[b as usize],
            &lp,
            &refine.with_threads(1),
            0,
            h,
        )
        .map_err(|e| format!("link {a}-{b}: {e}"))
    });
    let mut isl: BTreeMap<(u32, u32), Vec<(i64, i64)>> = BTreeMap::new();
    for (p, w) in pair_list.iter().zip(isl_raw) {
        isl.insert(*p, w?.iter().map(|w| (w.open, w.close)).collect());
    }
    timings.insert("links".into(), ms(t));
    let t = Instant::now();
    let mut ground: BTreeMap<(u32, u32), Vec<(i64, i64)>> = BTreeMap::new();
    if !stations.is_empty() {
        for w in ground_windows(&assets, &stations, &spec.env, &refine, 0, h)
            .map_err(|e| format!("ground windows: {e}"))?
        {
            ground
                .entry((w.a, w.b))
                .or_default()
                .push((w.open, w.close));
        }
    }
    for v in ground.values_mut() {
        v.sort();
    }
    timings.insert("ground".into(), ms(t));

    // 5. Estimates and forecasts, for the core only.
    let t = Instant::now();
    let core_sats: Vec<u32> = core.iter().copied().collect();
    let forecasts = if spec.estimation.enabled {
        let ests: Vec<(AssetId, EstimatedElements)> = core_sats
            .iter()
            .map(|&id| (AssetId(id), estimate_of(spec, &elements[id as usize], id)))
            .collect();
        crate::knowledge::forecasts(
            &ests,
            &stations,
            &spec.env,
            &refine,
            spec.estimation.lookahead.0,
            spec.ground.min_usable.0,
            spec.ground.rate,
        )?
    } else {
        Vec::new()
    };
    timings.insert("forecasts".into(), ms(t));

    // 6. Incident and outages.
    let t = Instant::now();
    let role = |r: &str| {
        roles
            .get(r)
            .copied()
            .ok_or_else(|| format!("unknown role `{r}`"))
    };
    let mut cuts: BTreeMap<(u32, u32), Vec<(i64, i64)>> = BTreeMap::new();
    let mut incident_report = None;
    let mut jobs: Vec<JobSpec> = Vec::new();
    let mut scoring = Scoring::default();
    let mut cohort_release = None;
    if let Some(inc) = &spec.incident {
        let island: BTreeSet<u32> = inc
            .island
            .iter()
            .map(|r| role(r))
            .collect::<Result<_, _>>()?;
        let holder = role(&inc.holder)?;
        let ret = role(&inc.return_role)?;
        if !island.contains(&ret) || !island.contains(&holder) {
            return Err("the holder and the return role must be on the island".into());
        }
        let nb = inc.return_not_before.0;
        let min_g = spec.ground.min_usable.0;
        let pass = ground
            .iter()
            .filter(|((a, _), _)| *a == ret)
            .flat_map(|((_, st), w)| w.iter().map(move |&(o, c)| (o, c, *st)))
            .filter(|&(o, c, _)| o >= nb && c - o >= min_g)
            .min()
            .ok_or_else(|| {
                format!(
                    "return role `{}` (asset {ret}) has no pass at or after {} s",
                    inc.return_role,
                    nb as f64 / 1e6
                )
            })?;
        let (p_open, p_close, p_station) = pass;
        let st_name = station_role[&p_station].role.clone();
        let cut_end = p_open;
        let keep_end = (cut_end + inc.return_window.0).min(p_close);
        let fc = forecasts
            .iter()
            .find(|f| {
                f.node.0 == ret
                    && f.station.0 == p_station
                    && f.opens.0 < p_close
                    && p_open < f.closes.0
            })
            .ok_or_else(|| {
                format!(
                    "no forecast of asset {ret} at {st_name} overlaps the return pass [{}, {}] s",
                    p_open as f64 / 1e6,
                    p_close as f64 / 1e6
                )
            })?
            .clone();
        let release = fc.opens.0 - inc.cut.0;
        if release < 0 {
            return Err(format!(
                "the cohort would be released at {} s, before the epoch",
                release as f64 / 1e6
            ));
        }
        let deadline = fc.opens.0 + inc.deadline_after.0;
        // The guard: the return forecast is the island's strictly earliest live forecast.
        for f in &forecasts {
            if island.contains(&f.node.0)
                && f.closes.0 >= release
                && *f != fc
                && f.opens <= fc.opens
            {
                let st = station_role
                    .get(&f.station.0)
                    .map_or(String::new(), |s| s.role.clone());
                return Err(format!(
                    "incident guard: island asset {} forecasts a contact with {st} opening at \
                     {:.2} s, not after the return forecast of asset {ret} at {:.2} s",
                    f.node.0,
                    f.opens.0 as f64 / 1e6,
                    fc.opens.0 as f64 / 1e6
                ));
            }
        }
        // Isolate the island from the epoch.
        for &(a, b) in &pairs {
            if island.contains(&a) != island.contains(&b) {
                cuts.entry((a, b)).or_default().push((0, h));
            }
        }
        for (&(a, st), _) in ground.iter().filter(|((a, _), _)| island.contains(a)) {
            let c = cuts.entry((a, st)).or_default();
            if a == ret && st == p_station {
                c.push((0, cut_end));
                c.push((keep_end, h));
            } else {
                c.push((0, h));
            }
        }
        for k in 0..inc.cohort_jobs as u64 {
            jobs.push(job(inc.first_id + k, holder, Time(release), Time(deadline)));
        }
        if let Some(far) = &inc.far_role {
            let far = role(far)?;
            for k in 0..inc.far_jobs as u64 {
                jobs.push(job(
                    inc.far_first_id + k,
                    far,
                    Time(release),
                    Time(deadline),
                ));
            }
        }
        scoring = Scoring {
            cut_start: Time(release),
            cut_end: Time(cut_end),
            island: island.iter().map(|a| AssetId(*a)).collect(),
        };
        cohort_release = Some(release);
        incident_report = Some(IncidentReport {
            return_asset: ret,
            station: st_name,
            pass: (p_open, p_close),
            cut_end,
            keep_end,
            forecast: (fc.opens.0, fc.closes.0),
            release,
            deadline,
        });
    }
    for o in &spec.outages {
        let set: BTreeSet<u32> = match o.boundary_of {
            OutageBoundary::Roles => role_set.clone(),
            OutageBoundary::Island => spec
                .incident
                .as_ref()
                .ok_or("an island outage needs an incident")?
                .island
                .iter()
                .map(|r| role(r))
                .collect::<Result<_, _>>()?,
        };
        let span = (o.from.0, o.to.0);
        if o.classes.contains(&LinkClassName::Isl) {
            for &(a, b) in &pairs {
                if set.contains(&a) != set.contains(&b) {
                    cuts.entry((a, b)).or_default().push(span);
                }
            }
        }
        if o.classes.contains(&LinkClassName::Ground) {
            for &(a, st) in ground.keys().filter(|(a, _)| set.contains(a)) {
                cuts.entry((a, st)).or_default().push(span);
            }
        }
    }

    // 7. Outages subtracted, then the usable-length filter.
    let mut dropped: BTreeMap<String, u64> = BTreeMap::new();
    let mut finalize = |class: &str,
                        raw: &BTreeMap<(u32, u32), Vec<(i64, i64)>>,
                        min: i64|
     -> BTreeMap<(u32, u32), Vec<(i64, i64)>> {
        let mut out = BTreeMap::new();
        let mut d = 0u64;
        for (k, w) in raw {
            let w = match cuts.get(k) {
                Some(c) => subtract(w, c),
                None => w.clone(),
            };
            let kept: Vec<(i64, i64)> = w.iter().copied().filter(|x| x.1 - x.0 >= min).collect();
            d += (w.len() - kept.len()) as u64;
            out.insert(*k, kept);
        }
        dropped.insert(class.to_string(), d);
        out
    };
    let isl_final = finalize("isl", &isl, spec.isl.min_usable.0);
    let ground_final = finalize("ground", &ground, spec.ground.min_usable.0);
    timings.insert("outages".into(), ms(t));

    // 8. Selection.
    let t = Instant::now();
    let stubs: BTreeSet<u32> = core
        .iter()
        .flat_map(|c| neighbours.get(c).cloned().unwrap_or_default())
        .filter(|x| !core.contains(x))
        .collect();
    let mut certs = Certificates {
        isl_boundary_closed: pairs
            .iter()
            .filter(|(a, b)| core.contains(a) != core.contains(b))
            .all(|p| isl_final[p].is_empty()),
        power_unconstrained: spec.treatments.power == Constraint::Unconstrained,
        ..Certificates::default()
    };
    let mut ghosts_at: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut covered = true;
    for s in &spec.stations {
        let used = ground.keys().any(|(a, st)| *st == s.id && core.contains(a));
        let max = max_overlap(
            ground_final
                .iter()
                .filter(|((_, st), _)| *st == s.id)
                .flat_map(|(_, w)| w.iter().copied()),
        );
        let mut load = StationLoad {
            max_simultaneous: max,
            terminals: s.terminals,
            used_by_core: used,
            ghosts: 0,
        };
        if used && max > s.terminals as u32 {
            if spec.slice.ground == GroundSlice::GhostContenders {
                let g: BTreeSet<u32> = ground_final
                    .iter()
                    .filter(|((a, st), w)| *st == s.id && !core.contains(a) && !w.is_empty())
                    .map(|((a, _), _)| *a)
                    .collect();
                load.ghosts = g.len() as u32;
                ghosts_at.insert(s.id, g);
            } else if spec.slice.core != Core::All {
                covered = false;
            }
        }
        certs.stations.insert(s.role.clone(), load);
    }
    certs.stations_covered = covered;
    let mut by_asset: BTreeMap<u32, Vec<(i64, i64, u32)>> = BTreeMap::new();
    for ((a, st), w) in &ground_final {
        for &(o, c) in w {
            by_asset.entry(*a).or_default().push((o, c, *st));
        }
    }
    certs.one_station_at_a_time = by_asset.values_mut().all(|v| {
        v.sort();
        let mut reach = (i64::MIN, u32::MAX);
        for &(o, c, st) in v.iter() {
            if o < reach.0 && st != reach.1 {
                return false;
            }
            if c > reach.0 {
                reach = (c, st);
            }
        }
        true
    });
    certs.slice_exact = spec.slice.core == Core::All
        || (certs.isl_boundary_closed
            && certs.stations_covered
            && certs.one_station_at_a_time
            && certs.power_unconstrained);
    let ghosts: BTreeSet<u32> = ghosts_at
        .values()
        .flatten()
        .copied()
        .filter(|a| !core.contains(a) && !stubs.contains(a))
        .collect();
    let emitted: BTreeSet<u32> = core
        .iter()
        .chain(stubs.iter())
        .chain(ghosts.iter())
        .copied()
        .collect();
    if emitted.len() + stations.len() > u16::MAX as usize {
        return Err(format!(
            "the resolved scenario has {} nodes; the kernel accepts at most {}",
            emitted.len() + stations.len(),
            u16::MAX
        ));
    }
    timings.insert("selection".into(), ms(t));

    // 9. Emit.
    let t = Instant::now();
    let mut sc = Scenario::new(&spec.name, spec.horizon);
    for &id in &emitted {
        let kind = kinds[id as usize];
        let r = roles_by_asset.get(&id).and_then(|r| spec.overrides.get(r));
        let service = r.and_then(|o| o.service).unwrap_or(spec.defaults.service);
        let terminals = if ghosts.contains(&id) {
            1
        } else {
            terminals_of(id)
        };
        sc.nodes.push(NodeSpec {
            asset: AssetId(id),
            role: role_name(&roles_by_asset, id),
            kind,
            hardware: hardware[id as usize].clone(),
            workers: u8::from(kind == NodeKind::Compute),
            service: if kind == NodeKind::Compute {
                service
            } else {
                ServiceRate::secs_per_job(1)
            },
            buffer_slots: r
                .and_then(|o| o.buffer_slots)
                .unwrap_or(spec.defaults.buffer_slots),
            storage_bytes: spec.defaults.storage_bytes,
            terminals,
            mode: Mode::Nominal,
            config_gen: 1,
        });
    }
    for s in &spec.stations {
        sc.nodes.push(NodeSpec {
            asset: AssetId(s.id),
            role: s.role.clone(),
            kind: NodeKind::Ground,
            hardware: Hardware::default(),
            workers: 0,
            service: ServiceRate::secs_per_job(1),
            buffer_slots: 0,
            storage_bytes: spec.defaults.storage_bytes,
            terminals: s.terminals,
            mode: Mode::Nominal,
            config_gen: 1,
        });
    }
    let isl_delay = delay_us(spec.isl.max_range_km);
    let a_max = elements.iter().map(|e| e.a_km).fold(0.0, f64::max);
    let ground_delay = spec
        .stations
        .iter()
        .map(|s| delay_us(slant_km(a_max, s.min_elevation_deg.to_radians())))
        .max()
        .unwrap_or(0)
        .max(1);
    let mut contacts = GeometricContacts::default();
    // Per emitted pair: whether it is an inter-satellite link, and its windows.
    let mut links: BTreeMap<(u32, u32), LinkWindows> = BTreeMap::new();
    for &(a, b) in &pairs {
        match (core.contains(&a), core.contains(&b)) {
            (true, true) => {
                links.insert((a, b), (true, isl_final[&(a, b)].clone()));
            }
            (true, false) | (false, true) => {
                links.insert((a, b), (true, Vec::new()));
            }
            _ => {}
        }
    }
    for ((a, st), w) in &ground_final {
        let keep = core.contains(a) || ghosts_at.get(st).is_some_and(|g| g.contains(a));
        if keep {
            links.insert((*a, *st), (false, w.clone()));
        }
    }
    let mut digest = blake3::Hasher::new();
    let (mut n_isl, mut n_ground, mut w_isl, mut w_ground) = (0usize, 0usize, 0u64, 0u64);
    for (&(a, b), (is_isl, w)) in &links {
        let (rate, air, delay) = if *is_isl {
            n_isl += 1;
            w_isl += w.len() as u64;
            (spec.isl.rate, spec.isl.control_airtime, isl_delay)
        } else {
            n_ground += 1;
            w_ground += w.len() as u64;
            (spec.ground.rate, spec.ground.control_airtime, ground_delay)
        };
        let dir = DirSpec {
            rate,
            delay: Dur(delay),
            control_airtime: Some(air),
        };
        sc.links.push(LinkSpec {
            a: AssetId(a),
            b: AssetId(b),
            ab: dir,
            ba: dir,
            acquisition: Dur::ZERO,
        });
        let cw: Vec<ContactWindow> = w
            .iter()
            .map(|&(s, e)| ContactWindow::new(Time(s), Time(e)))
            .collect();
        digest.update(&a.to_le_bytes());
        digest.update(&b.to_le_bytes());
        for &(s, e) in w {
            digest.update(&s.to_le_bytes());
            digest.update(&e.to_le_bytes());
        }
        sc.contacts.add(AssetId(a), AssetId(b), cw.clone());
        contacts.0.insert((AssetId(a), AssetId(b)), cw);
    }
    sc.forecasts = forecasts;
    if let Some(bg) = &spec.background {
        let outside: Vec<u32> = core
            .iter()
            .copied()
            .filter(|a| !role_set.contains(a) && kinds[*a as usize] == NodeKind::Compute)
            .collect();
        let all_outside: Vec<u32> = (0..n)
            .filter(|a| !role_set.contains(a) && kinds[*a as usize] == NodeKind::Compute)
            .collect();
        let coincident: BTreeSet<u32> = all_outside
            .iter()
            .copied()
            .take(bg.coincident as usize)
            .collect();
        let mut bgj = Vec::new();
        for &a in &outside {
            for k in 0..bg.jobs_per_compute_asset as u64 {
                let rel = (floor_u(bg.seed, a, k) * (h / 2) as f64).floor() as i64;
                bgj.push(job(
                    bg.first_id + 4 * a as u64 + k,
                    a,
                    Time(rel),
                    Time(rel + 1_800_000_000),
                ));
            }
            if let (true, Some(rel)) = (coincident.contains(&a), cohort_release) {
                let k = bg.jobs_per_compute_asset as u64;
                bgj.push(job(
                    bg.first_id + 4 * a as u64 + k,
                    a,
                    Time(rel),
                    Time(rel + 1_800_000_000),
                ));
            }
        }
        if bg.jobs_per_compute_asset >= 4 {
            return Err("background allows at most 3 jobs per compute asset".into());
        }
        jobs.extend(bgj);
    }
    sc.jobs = jobs;
    sc.scoring = scoring;
    sc.treatments = spec.treatments.clone();
    sc.protocol = spec.protocol.clone();
    sc.decision = spec.decision.clone();
    sc.limits = spec.limits.clone();
    let role_of_name: BTreeMap<String, AssetId> =
        sc.nodes.iter().map(|n| (n.role.clone(), n.asset)).collect();
    let role_fn = |r: &str| {
        role_of_name
            .get(r)
            .copied()
            .ok_or_else(|| format!("unknown role `{r}`"))
    };
    crate::energy::bind(
        &mut sc,
        spec.energy.as_ref(),
        fleet.map(|f| f.eclipse().initial_soc),
        &role_fn,
    )?;
    let mut n_shadow = 0u64;
    let modelled = sc.treatments.power == Constraint::Modelled
        || sc.treatments.thermal == Constraint::Modelled;
    if spec.illumination && modelled {
        let ts = Instant::now();
        let sats: Vec<Asset> = emitted.iter().map(|&id| assets[id as usize]).collect();
        let shadows = shadow_windows(&sats, &spec.env, &refine, 0, h)
            .map_err(|e| format!("shadow windows: {e}"))?;
        n_shadow = shadows.len() as u64;
        let src = GeometricIllumination::from_shadows(&shadows);
        let ids: Vec<AssetId> = emitted.iter().map(|a| AssetId(*a)).collect();
        sc.energy.set_illumination(&ids, &src, spec.horizon);
        timings.insert("shadow".into(), ms(ts));
    }
    timings.insert("emit".into(), ms(t));
    timings.insert("total".into(), ms(t_all));

    let mut windows = BTreeMap::new();
    windows.insert("isl".to_string(), w_isl);
    windows.insert("ground".to_string(), w_ground);
    windows.insert("shadow".to_string(), n_shadow);
    windows.insert("forecast".to_string(), sc.forecasts.len() as u64);
    windows.insert(
        "parent_isl".to_string(),
        isl.values().map(|v| v.len() as u64).sum(),
    );
    windows.insert(
        "parent_ground".to_string(),
        ground.values().map(|v| v.len() as u64).sum(),
    );
    let report = GeoReport {
        parent_assets: n,
        nodes: sc.nodes.len(),
        core: core.len(),
        stubs: stubs.len(),
        ghosts: ghosts.len(),
        stations: stations.len(),
        links_isl: n_isl,
        links_ground: n_ground,
        windows,
        dropped,
        window_digest: digest.finalize().to_hex().to_string(),
        roles,
        incident: incident_report,
        certificates: certs,
        isl_delay_us: isl_delay,
        ground_delay_us: ground_delay,
        timings_ms: timings,
    };
    Ok(Compiled {
        scenario: sc,
        contacts,
        report,
    })
}

// ----- the manifest surface ---------------------------------------------------------------

/// Whether a fidelity block selects geometric contacts.
pub fn is_geometric(fidelity: &Value) -> bool {
    fidelity.get("contacts").and_then(Value::as_str) == Some("geometric")
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioBlock {
    #[allow(dead_code)]
    version: u32,
    name: String,
    horizon_s: Secs,
    #[serde(default)]
    #[allow(dead_code)]
    params: BTreeMap<String, Value>,
    #[serde(default)]
    treatments: crate::TreatmentsBlock,
    #[serde(default)]
    protocol: crate::ProtocolBlock,
    #[serde(default)]
    epoch: EpochBlock,
    #[serde(default)]
    ground: GroundBlock,
    #[serde(default)]
    topology: TopologyBlock,
    link_classes: LinkClassesBlock,
    #[serde(default)]
    estimation: Option<EstimationBlock>,
    #[serde(default)]
    background: Option<BackgroundBlock>,
    #[serde(default)]
    private: PrivateBlock,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EpochBlock {
    #[serde(default)]
    earth_angle0_deg: f64,
    #[serde(default)]
    sun_longitude0_deg: f64,
    /// `false` fixes the Sun at its epoch longitude.
    #[serde(default = "yes")]
    sun_moves: bool,
}

fn yes() -> bool {
    true
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct GroundBlock {
    #[serde(default)]
    stations: Vec<StationBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StationBlock {
    role: String,
    asset: u32,
    lat_deg: f64,
    lon_deg: f64,
    #[serde(default = "ten")]
    min_elevation_deg: f64,
    #[serde(default = "eight")]
    terminals: u8,
}

fn ten() -> f64 {
    10.0
}
fn eight() -> u8 {
    8
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TopologyBlock {
    #[serde(default)]
    isl: Option<String>,
    #[serde(default)]
    cross_plane_offset: Option<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LinkClassesBlock {
    isl: Option<LinkClassBlock>,
    ground: LinkClassBlock,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LinkClassBlock {
    max_range_km: Option<f64>,
    min_grazing_km: Option<f64>,
    rate: u64,
    #[serde(default)]
    control_airtime_s: Secs,
    #[serde(default)]
    acquisition_s: Secs,
    #[serde(default = "one_f")]
    min_usable_s: f64,
}

fn one_f() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EstimationBlock {
    #[serde(default)]
    sigma0_km: f64,
    #[serde(default)]
    sigma_rate_km_per_day: f64,
    #[serde(default)]
    initial_age_s: Secs,
    lookahead_s: Option<Secs>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BackgroundBlock {
    seed: u64,
    #[serde(default = "two")]
    jobs_per_compute_asset: u32,
    #[serde(default)]
    coincident: u32,
    first_id: u64,
}

fn two() -> u32 {
    2
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrivateBlock {
    #[serde(default)]
    estimation: PrivateEstimation,
    #[serde(default)]
    incident: Option<IncidentBlock>,
    #[serde(default)]
    outages: Vec<OutageBlock>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrivateEstimation {
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    errors: Vec<ErrorBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ErrorBlock {
    asset: u32,
    #[serde(default)]
    e0_km: f64,
    #[serde(default)]
    e1_km_per_day: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IncidentBlock {
    island: Vec<String>,
    holder: String,
    return_role: String,
    cut_s: Secs,
    return_window_s: Secs,
    #[serde(default)]
    return_not_before_s: Secs,
    #[serde(default = "thirty")]
    deadline_after_s: Secs,
    #[serde(default = "twenty_four")]
    cohort_jobs: u32,
    #[serde(default = "one_u64")]
    first_id: u64,
    #[serde(default)]
    far_role: Option<String>,
    #[serde(default)]
    far_jobs: u32,
    #[serde(default = "far_first")]
    far_first_id: u64,
}

fn thirty() -> Secs {
    Secs::I(30)
}
fn twenty_four() -> u32 {
    24
}
fn one_u64() -> u64 {
    1
}
fn far_first() -> u64 {
    101
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OutageBlock {
    name: String,
    boundary_of: String,
    classes: Vec<String>,
    from_s: Secs,
    to_s: Secs,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PopulationBlock {
    #[allow(dead_code)]
    version: u32,
    fleet: String,
    #[serde(default)]
    shells: Vec<ShellBlock>,
    #[serde(default)]
    irregular: Vec<IrregularBlock>,
    #[serde(default)]
    chain: Option<ChainBlock>,
    #[serde(default)]
    defaults: DefaultsBlock,
    #[serde(default)]
    roles: Vec<RoleBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellBlock {
    planes: u32,
    slots: u32,
    altitude_km: f64,
    inclination_deg: f64,
    #[serde(default)]
    raan0_deg: f64,
    #[serde(default = "full_spread")]
    raan_spread_deg: f64,
    #[serde(default)]
    phasing: f64,
}

fn full_spread() -> f64 {
    360.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IrregularBlock {
    altitude_km: f64,
    inclination_deg: f64,
    raan_deg: f64,
    arg_lat_deg: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChainBlock {
    rule: String,
    #[serde(default)]
    pick: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultsBlock {
    #[serde(default = "five")]
    terminals: u8,
    #[serde(default = "sixty")]
    seconds_per_job: Secs,
    #[serde(default = "one_u8")]
    buffer_slots: u8,
    #[serde(default = "storage")]
    storage_bytes: u64,
}

impl Default for DefaultsBlock {
    fn default() -> Self {
        DefaultsBlock {
            terminals: 5,
            seconds_per_job: Secs::I(60),
            buffer_slots: 1,
            storage_bytes: storage(),
        }
    }
}

fn five() -> u8 {
    5
}
fn sixty() -> Secs {
    Secs::I(60)
}
fn one_u8() -> u8 {
    1
}
fn storage() -> u64 {
    100_000_000_000
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoleBlock {
    role: String,
    #[serde(default)]
    asset: Option<u32>,
    /// Checked against the fleet when given.
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    seconds_per_job: Option<Secs>,
    #[serde(default)]
    terminals: Option<u8>,
    #[serde(default)]
    buffer_slots: Option<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FidelityBlock {
    #[allow(dead_code)]
    version: u32,
    #[allow(dead_code)]
    contacts: String,
    #[serde(default)]
    gravity: Option<String>,
    #[serde(default)]
    edge_tolerance_us: Option<i64>,
    #[serde(default)]
    threads: Option<usize>,
    #[serde(default)]
    slice: SliceBlock,
    round_ceiling: Option<u32>,
    cycle_check_after: Option<u32>,
    stabilize_passes: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SliceBlock {
    #[serde(default = "all")]
    core: String,
    #[serde(default)]
    halo_hops: u32,
    #[serde(default = "closed")]
    isl: String,
    #[serde(default = "ghost")]
    ground: String,
}

impl Default for SliceBlock {
    fn default() -> Self {
        SliceBlock {
            core: all(),
            halo_hops: 0,
            isl: closed(),
            ground: ghost(),
        }
    }
}

fn all() -> String {
    "all".into()
}
fn closed() -> String {
    "closed".into()
}
fn ghost() -> String {
    "ghost_contenders".into()
}

fn protocol_of(p: &crate::ProtocolBlock) -> ProtocolParams {
    let d = ProtocolParams::default();
    ProtocolParams {
        control_bytes: p.control_bytes.unwrap_or(d.control_bytes),
        advert_ttl: p.advert_ttl_s.map_or(d.advert_ttl, Secs::dur),
        advert_refresh: p.advert_refresh_s.map_or(d.advert_refresh, Secs::dur),
        receipt_timeout: p.receipt_timeout_s.map_or(d.receipt_timeout, Secs::dur),
        query_timeout: p.query_timeout_s.map_or(d.query_timeout, Secs::dur),
        lease: p.lease.unwrap_or(d.lease),
        resume: p.resume.unwrap_or(d.resume),
        retry_margin: p.retry_margin_s.map_or(d.retry_margin, Secs::dur),
        history: p.history.unwrap_or(d.history),
    }
}

/// Resolves a geometric manifest. Called by [`Manifest::resolve`] before any scripted parsing,
/// so the scripted path is unchanged.
pub(crate) fn resolve(m: &Manifest, digests: Digests) -> Result<Loaded, String> {
    let (spec, fleet, policy, capture, params) = spec_of(m)?;
    let compiled = compile(&spec, Some(&fleet))?;
    compiled.scenario.validate()?;
    Ok(Loaded {
        scenario: compiled.scenario,
        policy,
        capture,
        digests,
        params,
        geometry: Some(compiled.report),
    })
}

type Parsed = (
    GeoSpec,
    fleet_sample::Fleet,
    PolicySpec,
    Capture,
    BTreeMap<String, i64>,
);

/// The specification a geometric manifest describes, with its fleet, policy and capture.
pub fn spec_of(m: &Manifest) -> Result<Parsed, String> {
    let scenario_block = crate::cases::apply(&m.blocks["scenario"])?;
    let params = crate::params_of(&scenario_block)?;
    let mut sb = crate::substitute(&scenario_block, &params)?;
    let t = sb.as_table_mut().ok_or("scenario must be a table")?;
    for k in ["links", "forecasts", "scoring", "ops", "jobs"] {
        if t.contains_key(k) {
            return Err(format!(
                "`scenario.{k}` is not allowed under contacts = \"geometric\""
            ));
        }
    }
    if let Some(p) = t.get("private").and_then(Value::as_table) {
        for k in ["faults", "injections"] {
            if p.contains_key(k) {
                return Err(format!(
                    "`scenario.private.{k}` is not allowed under contacts = \"geometric\" \
                     (index-keyed identities would differ between a parent and its slice)"
                ));
            }
        }
    }
    let mut illumination = false;
    let energy: Option<EnergyBlock> = match t.remove("energy") {
        Some(Value::Table(mut e)) => {
            match e.remove("illumination") {
                Some(Value::String(s)) if s == "geometric" => illumination = true,
                Some(Value::String(s)) if s == "scripted" => {}
                Some(x) => return Err(format!("energy.illumination `{x}` is not geometric")),
                None => {}
            }
            if illumination && (e.contains_key("eclipses") || e.contains_key("orbit")) {
                return Err(
                    "energy.illumination = \"geometric\" excludes eclipses and orbit".into(),
                );
            }
            Some(
                Value::Table(e)
                    .try_into()
                    .map_err(|e| format!("scenario.energy: {e}"))?,
            )
        }
        Some(_) => return Err("scenario.energy must be a table".into()),
        None => None,
    };
    let sc: ScenarioBlock = sb.try_into().map_err(|e| format!("scenario: {e}"))?;
    let pop: PopulationBlock = crate::substitute(&m.blocks["population"], &params)?
        .try_into()
        .map_err(|e| format!("population: {e}"))?;
    let fid: FidelityBlock = crate::substitute(&m.blocks["fidelity"], &params)?
        .try_into()
        .map_err(|e| format!("fidelity: {e}"))?;
    let pol: crate::PolicyBlock = crate::substitute(&m.blocks["policy"], &params)?
        .try_into()
        .map_err(|e| format!("policy: {e}"))?;
    let cap: crate::CaptureBlock = m.blocks["capture"]
        .clone()
        .try_into()
        .map_err(|e| format!("capture: {e}"))?;

    let path = m.base_dir.join(&pop.fleet);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let fleet = fleet_sample::Fleet::parse(&text)?;

    let horizon = sc.horizon_s.time();
    let mut spec = GeoSpec::new(&sc.name, horizon);
    spec.env = Env {
        earth_angle0_rad: sc.epoch.earth_angle0_deg.to_radians(),
        sun: Sun {
            longitude0_rad: sc.epoch.sun_longitude0_deg.to_radians(),
            rate_rad_s: if sc.epoch.sun_moves {
                Sun::default().rate_rad_s
            } else {
                0.0
            },
            obliquity_rad: Sun::default().obliquity_rad,
        },
    };
    spec.gravity = match fid.gravity.as_deref().unwrap_or("j2") {
        "j2" => Gravity::J2,
        "spherical" => Gravity::Spherical,
        x => return Err(format!("gravity `{x}` is not j2 or spherical")),
    };
    spec.edge_tolerance_us = fid.edge_tolerance_us.unwrap_or(1000);
    if spec.edge_tolerance_us < 1 {
        return Err("edge_tolerance_us must be positive".into());
    }
    spec.threads = fid.threads.unwrap_or(1).clamp(1, 8);
    for s in &pop.shells {
        spec.shells.push(Shell {
            planes: s.planes,
            slots: s.slots,
            altitude_km: s.altitude_km,
            inclination_rad: s.inclination_deg.to_radians(),
            raan0_rad: s.raan0_deg.to_radians(),
            raan_spread_rad: s.raan_spread_deg.to_radians(),
            phasing: s.phasing,
        });
    }
    for e in &pop.irregular {
        spec.irregular.push(Elements::from_degrees(
            e.altitude_km,
            e.inclination_deg,
            e.raan_deg,
            e.arg_lat_deg,
        ));
    }
    for s in &sc.ground.stations {
        spec.stations.push(StationSpec {
            role: s.role.clone(),
            id: s.asset,
            lat_deg: s.lat_deg,
            lon_deg: s.lon_deg,
            min_elevation_deg: s.min_elevation_deg,
            terminals: s.terminals,
        });
    }
    spec.topology = match sc.topology.isl.as_deref() {
        None | Some("none") => Topology::None,
        Some("plus_grid") => Topology::PlusGrid {
            cross_plane_offset: sc
                .topology
                .cross_plane_offset
                .ok_or("plus_grid needs a pinned cross_plane_offset")?,
        },
        Some(x) => return Err(format!("topology `{x}` is not plus_grid or none")),
    };
    let class = |c: &LinkClassBlock, name: &str| -> Result<(Dur, Dur), String> {
        if c.acquisition_s.dur() > Dur::ZERO {
            return Err(format!(
                "link class {name}: acquisition_s > 0 is not supported (late allocation under \
                 contention can sense a link acquiring forever)"
            ));
        }
        if !(c.min_usable_s.is_finite() && c.min_usable_s > 0.0) {
            return Err(format!("link class {name}: min_usable_s must be positive"));
        }
        Ok((
            c.control_airtime_s.dur(),
            Dur((c.min_usable_s * 1e6).round() as i64),
        ))
    };
    if let Some(i) = &sc.link_classes.isl {
        let (air, min) = class(i, "isl")?;
        spec.isl = IslClass {
            max_range_km: i.max_range_km.ok_or("link class isl needs max_range_km")?,
            min_grazing_km: i.min_grazing_km.unwrap_or(80.0),
            rate: i.rate,
            control_airtime: air,
            min_usable: min,
        };
    } else if spec.topology != Topology::None {
        return Err("a topology needs [scenario.link_classes.isl]".into());
    }
    let g = &sc.link_classes.ground;
    let (air, min) = class(g, "ground")?;
    spec.ground = GroundClass {
        rate: g.rate,
        control_airtime: air,
        min_usable: min,
    };
    match &sc.estimation {
        Some(e) => {
            spec.estimation = Estimation {
                enabled: true,
                sigma0_km: e.sigma0_km,
                sigma_rate_km_per_day: e.sigma_rate_km_per_day,
                initial_age: e.initial_age_s.dur(),
                lookahead: e.lookahead_s.map_or(Dur(horizon.0), Secs::dur),
            };
            if spec.estimation.initial_age < Dur::ZERO {
                return Err(
                    "estimation.initial_age_s must not be negative: a forecast issued after \
                     the epoch would be visible at t = 0"
                        .into(),
                );
            }
        }
        None => spec.estimation.enabled = false,
    }
    spec.errors = ErrorModel {
        seed: sc.private.estimation.seed,
        overrides: sc
            .private
            .estimation
            .errors
            .iter()
            .map(|e| (e.asset, (e.e0_km, e.e1_km_per_day / 86_400.0)))
            .collect(),
    };
    spec.background = sc.background.as_ref().map(|b| Background {
        seed: b.seed,
        jobs_per_compute_asset: b.jobs_per_compute_asset,
        coincident: b.coincident,
        first_id: b.first_id,
    });
    if let Some(c) = &pop.chain {
        if c.rule != "in_plane" {
            return Err(format!("chain rule `{}` is not in_plane", c.rule));
        }
        spec.chain = Some(c.pick);
    }
    spec.defaults = NodeDefaults {
        terminals: pop.defaults.terminals,
        service: crate::service_of(pop.defaults.seconds_per_job)?,
        buffer_slots: pop.defaults.buffer_slots,
        storage_bytes: pop.defaults.storage_bytes,
    };
    let mut kinds_named = Vec::new();
    for r in &pop.roles {
        if let Some(a) = r.asset {
            spec.named.push((r.role.clone(), a));
        }
        if let (Some(a), Some(k)) = (r.asset, &r.kind) {
            kinds_named.push((r.role.clone(), a, k.clone()));
        }
        let o = NodeOverride {
            service: r.seconds_per_job.map(crate::service_of).transpose()?,
            terminals: r.terminals,
            buffer_slots: r.buffer_slots,
        };
        if spec.overrides.insert(r.role.clone(), o).is_some() {
            return Err(format!("role `{}` is listed twice", r.role));
        }
    }
    for (role, a, k) in kinds_named {
        let s = fleet.sample(a)?;
        if s.kind != k {
            return Err(format!(
                "role `{role}` is {k} but fleet asset {a} is {}",
                s.kind
            ));
        }
    }
    if let Some(i) = &sc.private.incident {
        spec.incident = Some(IncidentSpec {
            island: i.island.clone(),
            holder: i.holder.clone(),
            return_role: i.return_role.clone(),
            cut: i.cut_s.dur(),
            return_window: i.return_window_s.dur(),
            return_not_before: i.return_not_before_s.time(),
            deadline_after: i.deadline_after_s.dur(),
            cohort_jobs: i.cohort_jobs,
            first_id: i.first_id,
            far_role: i.far_role.clone(),
            far_jobs: i.far_jobs,
            far_first_id: i.far_first_id,
        });
    }
    for o in &sc.private.outages {
        spec.outages.push(OutageSpec {
            name: o.name.clone(),
            boundary_of: match o.boundary_of.as_str() {
                "roles" => OutageBoundary::Roles,
                "island" => OutageBoundary::Island,
                x => return Err(format!("outage boundary_of `{x}` is not roles or island")),
            },
            classes: o
                .classes
                .iter()
                .map(|c| match c.as_str() {
                    "isl" => Ok(LinkClassName::Isl),
                    "ground" => Ok(LinkClassName::Ground),
                    x => Err(format!("outage class `{x}` is not isl or ground")),
                })
                .collect::<Result<_, _>>()?,
            from: o.from_s.time(),
            to: o.to_s.time(),
        });
    }
    spec.slice = SliceSpec {
        core: match fid.slice.core.as_str() {
            "all" => Core::All,
            "roles" => Core::Roles,
            x => return Err(format!("slice core `{x}` is not all or roles")),
        },
        halo_hops: fid.slice.halo_hops,
        ground: match fid.slice.ground.as_str() {
            "ghost_contenders" => GroundSlice::GhostContenders,
            "none" => GroundSlice::None,
            x => {
                return Err(format!(
                    "slice ground `{x}` is not ghost_contenders or none"
                ))
            }
        },
    };
    if fid.slice.isl != "closed" {
        return Err(format!(
            "slice isl `{}` is not closed (open boundaries are deferred)",
            fid.slice.isl
        ));
    }
    spec.illumination = illumination;
    spec.treatments = Treatments {
        power: crate::constraint_of(sc.treatments.power.as_deref())?,
        thermal: crate::constraint_of(sc.treatments.thermal.as_deref())?,
    };
    spec.protocol = protocol_of(&sc.protocol);
    spec.decision = DecisionProfile {
        delay: pol.delay_s.dur(),
        timeout: pol.timeout_s.map(Secs::dur),
        cost_mw: pol.cost_mw,
        fallback: Fallback::parse(&pol.fallback)
            .ok_or_else(|| format!("fallback `{}` is not defer or run_local", pol.fallback))?,
    };
    let dl = Limits::default();
    spec.limits = Limits {
        round_ceiling: fid.round_ceiling.unwrap_or(dl.round_ceiling),
        cycle_check_after: fid.cycle_check_after.unwrap_or(dl.cycle_check_after),
        stabilize_passes: fid.stabilize_passes.unwrap_or(dl.stabilize_passes),
    };
    spec.energy = energy;
    let capture = match cap.level.as_str() {
        "off" => Capture::Off,
        "records" => Capture::Records,
        "full" => Capture::Full,
        x => return Err(format!("capture level `{x}` is not off, records or full")),
    };
    let policy = PolicySpec {
        default: pol.default.clone(),
        roles: pol.roles.clone(),
    };
    Ok((spec, fleet, policy, capture, params))
}

// ----- export as a scripted manifest ------------------------------------------------------

fn secs_str(t: i64) -> String {
    let sign = if t < 0 { "-" } else { "" };
    let a = t.unsigned_abs();
    format!("{sign}{}.{:06}", a / 1_000_000, a % 1_000_000)
}

fn toml_str(s: &str) -> String {
    Value::String(s.to_string()).to_string()
}

/// Writes a resolved scenario as a scripted manifest whose resolution gives the same
/// scenario: every window as a scripted list, every job and forecast spelled out. `fleet` is
/// the fleet path as the manifest should name it. Refuses what the scripted surface cannot
/// state exactly (illumination steps, per-node energy, operations, private causes).
pub fn export_scripted(sc: &Scenario, fleet: &str, policy: &PolicySpec) -> Result<String, String> {
    use std::fmt::Write;
    if !sc.energy.illumination.is_empty() || !sc.energy.nodes.is_empty() {
        return Err("export_scripted does not write energy; use unconstrained treatments".into());
    }
    if sc.ops != oal_core::ops::OpsSpec::default()
        || !sc.private.faults.is_empty()
        || !sc.private.injections.is_empty()
    {
        return Err("export_scripted does not write operations or private causes".into());
    }
    let role: BTreeMap<AssetId, &str> = sc
        .nodes
        .iter()
        .map(|n| (n.asset, n.role.as_str()))
        .collect();
    let mut o = String::new();
    let w = &mut o;
    let c = |t: Constraint| match t {
        Constraint::Unconstrained => "unconstrained",
        Constraint::Modelled => "modelled",
    };
    let p = &sc.protocol;
    writeln!(
        w,
        "# Exported from a geometric resolution: every window is a scripted list.\n\n\
         [scenario]\nversion = 1\nname = {}\nhorizon_s = {}\n\n\
         [scenario.treatments]\npower = \"{}\"\nthermal = \"{}\"\n\n\
         [scenario.protocol]\ncontrol_bytes = {}\nadvert_ttl_s = {}\nadvert_refresh_s = {}\n\
         receipt_timeout_s = {}\nquery_timeout_s = {}\nlease = {}\nresume = {}\n\
         retry_margin_s = {}\nhistory = {}\n",
        toml_str(&sc.name),
        secs_str(sc.horizon.0),
        c(sc.treatments.power),
        c(sc.treatments.thermal),
        p.control_bytes,
        secs_str(p.advert_ttl.0),
        secs_str(p.advert_refresh.0),
        secs_str(p.receipt_timeout.0),
        secs_str(p.query_timeout.0),
        p.lease,
        p.resume,
        secs_str(p.retry_margin.0),
        p.history
    )
    .ok();
    for l in &sc.links {
        if l.acquisition != Dur::ZERO || l.ab.delay != l.ba.delay {
            return Err("export_scripted needs symmetric delays and no acquisition".into());
        }
        if l.ab.control_airtime != l.ba.control_airtime {
            return Err("export_scripted needs symmetric control airtime".into());
        }
        let wins: Vec<String> = sc
            .contacts
            .windows(l.a, l.b)
            .iter()
            .map(|x| {
                if !x.slots.is_empty() {
                    return Err("export_scripted does not write slots".to_string());
                }
                Ok(format!("[{}, {}]", secs_str(x.start.0), secs_str(x.end.0)))
            })
            .collect::<Result<_, _>>()?;
        writeln!(
            w,
            "[[scenario.links]]\na = {}\nb = {}\nrate = {}\nrate_ba = {}\ndelay_s = {}\n{}\
             windows = [{}]\n",
            toml_str(role[&l.a]),
            toml_str(role[&l.b]),
            l.ab.rate,
            l.ba.rate,
            secs_str(l.ab.delay.0),
            l.ab.control_airtime.map_or(String::new(), |d| format!(
                "control_airtime_s = {}\n",
                secs_str(d.0)
            )),
            wins.join(", ")
        )
        .ok();
    }
    for j in &sc.jobs {
        if j.work % REFERENCE_JOB_WORK != 0 {
            return Err("export_scripted writes whole reference jobs only".into());
        }
        writeln!(
            w,
            "[[scenario.jobs]]\nholder = {}\nfirst_id = {}\ncount = 1\nrelease_s = {}\n\
             deadline_s = {}\ninput_bytes = {}\nresult_bytes = {}\nwork = {}.0\nvalue = {}\n\
             model_version = {}\n",
            toml_str(role[&j.holder]),
            j.id.0,
            secs_str(j.release.0),
            secs_str(j.deadline.0),
            j.input_bytes,
            j.result_bytes,
            j.work / REFERENCE_JOB_WORK,
            j.value,
            j.model_version
        )
        .ok();
    }
    for f in &sc.forecasts {
        writeln!(
            w,
            "[[scenario.forecasts]]\nnode = {}\nstation = {}\nissued_s = {}\nopens_s = {}\n\
             closes_s = {}\nrate = {}\n",
            toml_str(role[&f.node]),
            toml_str(role[&f.station]),
            secs_str(f.issued.0),
            secs_str(f.opens.0),
            secs_str(f.closes.0),
            f.rate
        )
        .ok();
    }
    if sc.scoring != Scoring::default() {
        let island: Vec<String> = sc
            .scoring
            .island
            .iter()
            .map(|a| toml_str(role[a]))
            .collect();
        writeln!(
            w,
            "[scenario.scoring]\ncut_s = [{}, {}]\nisland = [{}]\n",
            secs_str(sc.scoring.cut_start.0),
            secs_str(sc.scoring.cut_end.0),
            island.join(", ")
        )
        .ok();
    }
    writeln!(
        w,
        "[population]\nversion = 1\nfleet = {}\n",
        toml_str(fleet)
    )
    .ok();
    for n in &sc.nodes {
        let kind = match n.kind {
            NodeKind::Compute => "compute",
            NodeKind::Relay => "relay",
            NodeKind::Ground => "ground",
        };
        let mode = match n.mode {
            Mode::Nominal => "nominal",
            Mode::Limited => "limited",
            Mode::Safe => "safe",
        };
        let spj = if n.kind == NodeKind::Compute {
            if n.service.den == 1 {
                format!("seconds_per_job = {}\n", n.service.num)
            } else if n.service.den == 1_000_000 {
                format!("seconds_per_job = {}\n", secs_str(n.service.num as i64))
            } else {
                return Err("export_scripted needs a service rate in whole microseconds".into());
            }
        } else {
            String::new()
        };
        writeln!(
            w,
            "[[population.roles]]\nrole = {}\nasset = {}\nkind = \"{kind}\"\nworkers = {}\n{spj}\
             buffer_slots = {}\nterminals = {}\nstorage_bytes = {}\nradio_mw = {}\n\
             hot_limit_mk = {}\nmode = \"{mode}\"\nconfig_gen = {}\n",
            toml_str(&n.role),
            n.asset.0,
            n.workers,
            n.buffer_slots,
            n.terminals,
            n.storage_bytes,
            n.hardware.radio_mw,
            n.hardware.hot_limit_mk,
            n.config_gen
        )
        .ok();
    }
    let fb = match sc.decision.fallback {
        Fallback::Defer => "defer",
        Fallback::RunLocal => "run_local",
    };
    let mut roles = String::new();
    for (r, name) in &policy.roles {
        writeln!(roles, "{} = {}", toml_str(r), toml_str(name)).ok();
    }
    writeln!(
        w,
        "[fidelity]\nversion = 1\ncontacts = \"scripted\"\nround_ceiling = {}\n\
         cycle_check_after = {}\nstabilize_passes = {}\n\n\
         [policy]\nversion = 1\ndefault = {}\nfallback = \"{fb}\"\ndelay_s = {}\n{}cost_mw = {}\n\n\
         [policy.roles]\n{roles}\n[capture]\nversion = 1\nlevel = \"off\"",
        sc.limits.round_ceiling,
        sc.limits.cycle_check_after,
        sc.limits.stabilize_passes,
        toml_str(&policy.default),
        secs_str(sc.decision.delay.0),
        sc.decision.timeout.map_or(String::new(), |d| format!(
            "timeout_s = {}\n",
            secs_str(d.0)
        )),
        sc.decision.cost_mw
    )
    .ok();
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knowledge_never_names_truth() {
        // The forecast side may not reach the true orbits. Rust cannot enforce this inside
        // one crate, so this scan is the enforcement.
        let src = include_str!("knowledge.rs");
        for banned in ["Constellation", "from_truth", "Gravity::"] {
            assert!(!src.contains(banned), "knowledge.rs names `{banned}`");
        }
    }

    #[test]
    fn subtract_cuts_integer_intervals() {
        assert_eq!(
            subtract(&[(0, 100)], &[(10, 20), (15, 30)]),
            [(0, 10), (30, 100)]
        );
        assert_eq!(subtract(&[(0, 100)], &[(0, 100)]), []);
        assert_eq!(
            subtract(&[(0, 10), (20, 30)], &[(5, 25)]),
            [(0, 5), (25, 30)]
        );
        assert_eq!(subtract(&[(0, 10)], &[]), [(0, 10)]);
    }

    #[test]
    fn overlap_is_half_open() {
        assert_eq!(max_overlap([(0, 10), (10, 20)].into_iter()), 1);
        assert_eq!(max_overlap([(0, 10), (5, 20), (6, 7)].into_iter()), 3);
    }

    #[test]
    fn plus_grid_wraps_a_closed_delta_and_stops_an_open_strip() {
        let con = Constellation::new(vec![Shell::delta(8, 12, 560.0, 30.0, 1.0)], vec![]).unwrap();
        let p = plus_grid(&con, -1).unwrap();
        assert_eq!(p.len(), 192);
        // Right neighbour of (7, j) is (0, j).
        for j in 0..12u32 {
            let me = 84 + j;
            assert!(p.contains(&(j.min(me), j.max(me))), "(7,{j})");
        }
        let strip = Shell {
            planes: 2,
            slots: 12,
            altitude_km: 560.0,
            inclination_rad: 30f64.to_radians(),
            raan0_rad: 0.0,
            raan_spread_rad: 90f64.to_radians(),
            phasing: 0.25,
        };
        let con = Constellation::new(vec![strip], vec![]).unwrap();
        assert_eq!(plus_grid(&con, -1).unwrap().len(), 36);
    }

    #[test]
    fn delays_round_up() {
        assert_eq!(delay_us(5000.0), 16_679);
        let a = EARTH_RADIUS_KM + 560.0;
        assert_eq!(delay_us(slant_km(a, 10f64.to_radians())), 6_136);
        assert!((slant_km(a, 10f64.to_radians()) - 1839.274).abs() < 1e-3);
    }
}
