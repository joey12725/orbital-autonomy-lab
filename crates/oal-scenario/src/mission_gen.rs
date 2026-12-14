//! The `mission` generator: Experiment E's 96-node parent under **scripted periodic
//! illumination** (protocol OAL-CPU-01, section 6).
//!
//! Every world built here is labelled [`ILLUMINATION_LABEL`]: sunlight and contacts are scripted,
//! not derived from orbital geometry. All constants are synthetic engineering assumptions read
//! from a configuration file (`scenarios/mission-e.toml`).
//!
//! ## The parent
//!
//! `planes × per_plane` satellite slots. Slot `(p, s)` has global index `g = per_plane·p + s`.
//! A slot is a relay when `g mod relay_modulus` is one of `relay_residues`, otherwise compute
//! (8 × 12 with residues {1, 4, 7} mod 10 gives 29 relays and 67 compute, the 7:3 mixture).
//! The parent seed picks the asset IDs: the fleet's compute IDs and relay IDs are each ordered
//! by a keyed draw and taken in order, compute IDs into compute slots and relay IDs into relay
//! slots. Hardware is then resolved once, by parent asset ID, from the fleet file; a battery
//! factor or a thermal family is applied afterwards to the same IDs, so every arm of a parent
//! has the same sampled hardware.
//!
//! Each satellite links to its two in-plane neighbours (a ring) and to the same slot in the two
//! adjacent planes (no wrap between the last and first plane unless `cross_plane_wrap`), so no
//! node has more than four peers. Every relay has one gateway contact per cycle with the ground
//! station `G`; compute nodes reach ground through the mesh and the relays.
//!
//! ## Operating schedule
//!
//! Plane `p` is sunlit for `sunlit_s` from `cycle·period + φ_p` and eclipsed for the rest of the
//! period, `φ_p = p · period / planes` (fixed phase offset per plane). Each compute node is
//! offered `duty` of one worker averaged over every period: a back-to-back burst of
//! `burst_s` starting `burst_lead_s` before eclipse entry, and the remaining work spread over
//! the off-burst time in slots of about `offburst_slot_s`.
//!
//! ## Warm-up
//!
//! E1 starts every satellite at `initial_fraction` and runs `warm_cycles` whole periods with all
//! state carried forward. Every E1 arm of every parent warms for the same number of periods,
//! which keeps the incident time and exogenous inputs paired across arms (amendment 7 of the
//! protocol: `warm_ladder = [24]`, one common rung, never a shortened warm-up). The warm-up is
//! the convergence cap `max_cycles`; convergence is assessed at every boundary from
//! `min_cycles` on and judged at the incident on the last `consecutive` cycles
//! (`oal_eval::mission::assess`).
//!
//! ## Cold starts
//!
//! E2 and E3 begin the scored episode at the affected plane's burst start, `burst_lead_s` before
//! its eclipse entry (orbit time `t0 = φ_p* + sunlit_s - burst_lead_s` becomes episode time
//! zero), with empty queues and the declared initial temperature: E2 at `initial_fraction` of
//! each installed capacity, E3 at `equal_energy_fraction` of each original sampled capacity.
//! Starting a full sunlit arc earlier would refill every store before the cut and erase the
//! starting-state treatment.
//!
//! ## The scored incident
//!
//! After the warm-up, the affected neighbourhood (an arc of `neighbourhood`
//! consecutive in-plane slots of one plane, both drawn from the parent seed before any policy
//! runs; the arc's first slot is drawn among the starts whose arc holds both a relay and a
//! compute node) is cut for its 35-minute eclipse. Every link from the arc to the rest of the mesh and
//! every gateway window of its relays is suppressed from the eclipse entry until the return
//! deadline, so the only path to ground is a five-minute return window from the arc's first
//! relay (the returner) to a second station `H`, opening at eclipse exit. Its rate carries
//! `return_fraction` of the cohort's result bytes after a fixed reservation for the result bytes
//! of the arc's pre-cut burst jobs. The frozen cohort is every job released to the arc's compute
//! nodes during the cut; it is due at the end of the return window.
//!
//! A phase clock (an external, unlinked compute node with no energy or heat store) receives a
//! zero-byte job at every sampling instant, so the event loop stops at each cycle boundary and
//! trajectory tick. It has no link, draws nothing and cannot reach any other node.

use crate::energy::{bind, EnergyBlock, InitialCharge};
use crate::families::{draw, exogenous_digests, uniform, ExoDigests};
use oal_contract::{AssetId, Dur, Fallback, Mode, Time, PPM, REFERENCE_JOB_WORK};
use oal_core::{
    Constraint, ContactWindow, DecisionProfile, Digest, DirSpec, ForecastSpec, Hardware,
    IlluminationStep, JobId, JobSpec, Limits, LinkSpec, NodeKind, NodeSpec, Private,
    ProtocolParams, Scenario, Scoring, ScriptedContacts, ServiceRate, Treatments,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The label every mission world carries.
pub const ILLUMINATION_LABEL: &str = "scripted periodic illumination";
/// Generator revision; changes whenever the same configuration and seed would build a
/// different world.
pub const GENERATOR_REVISION: &str = "mission-gen/1";
/// Development parent seeds of the protocol (section 1.3): namespace `mission_dev` of the seed
/// registry (`experiments/program/seeds.toml`), half-open.
pub fn dev_seeds() -> std::ops::Range<u64> {
    crate::seed_registry::namespace("mission_dev")
}
/// Held-out evaluation parent seeds of the protocol (section 1.3): namespace `mission_eval`.
pub fn eval_seeds() -> std::ops::Range<u64> {
    crate::seed_registry::namespace("mission_eval")
}
/// The routine gateway station.
pub const GATEWAY: AssetId = AssetId(0xF000_0000);
/// The station of the scored return window.
pub const RETURN_STATION: AssetId = AssetId(0xF000_0001);
/// The phase clock.
pub const CLOCK: AssetId = AssetId(0xF000_00C0);
/// First job ID of the phase clock's zero-byte jobs.
pub const CLOCK_JOB_BASE: u64 = 9_000_000_000;

/// The `[mission.convergence]` table: the periodic-state criteria of section 6.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvergenceConfig {
    pub min_cycles: u32,
    pub max_cycles: u32,
    pub consecutive: u32,
    /// Largest per-node charge change between boundaries, fraction of installed capacity.
    pub soc_tol: f64,
    /// Largest per-node temperature change between boundaries, kelvin.
    pub temp_tol_k: f64,
    /// Largest change of aggregate pending work, fraction of one cycle's offered work.
    pub pending_tol: f64,
    /// Largest growth of unresolved transactions, fraction of one cycle's offered jobs. The
    /// amended protocol requires 0: the unresolved count may not grow at all.
    pub backlog_tol: f64,
}

/// The `[mission]` table. Every value is synthetic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MissionConfig {
    pub version: u32,
    pub name: String,
    pub label: String,
    /// Parent fleet file, relative to the configuration file.
    pub fleet: String,
    pub planes: u32,
    pub per_plane: u32,
    pub cross_plane_wrap: bool,
    pub relay_modulus: u32,
    pub relay_residues: Vec<u32>,
    /// Consecutive in-plane slots in the affected arc.
    pub neighbourhood: u32,
    pub period_s: u64,
    pub sunlit_s: u64,
    pub burst_s: u64,
    pub burst_lead_s: u64,
    /// Offered compute duty averaged over one period, ppm of one worker.
    pub duty_ppm: u64,
    pub burst_job_s: u64,
    pub offburst_slot_s: u64,
    /// Service time of one reference job on every compute node, seconds.
    pub service_s: u64,
    pub result_bytes: u64,
    pub input_ratio: u64,
    /// One-way inter-satellite delay, microseconds.
    pub isl_delay_us: i64,
    pub gateway_rate: u64,
    pub gateway_window_s: u64,
    pub ground_delay_us: i64,
    pub return_window_s: u64,
    /// Fraction of the cohort's result bytes the return window carries after reservations, ppm.
    pub return_fraction_ppm: u64,
    pub post_s: u64,
    /// Background jobs are due this long after release.
    pub background_deadline_s: u64,
    /// E1 warm-up of [`generate`], whole periods; equal to the convergence cap.
    pub warm_cycles: u32,
    /// E1 warm-up rungs. The amended protocol allows exactly one, `[warm_cycles]`: one common
    /// warm-up for every arm, so pairing is preserved and no parent climbs to a longer one.
    pub warm_ladder: Vec<u32>,
    pub tick_s: u64,
    pub incident_tick_s: u64,
    pub decision_delay_us: i64,
    pub buffer_slots: u8,
    pub terminals: u8,
    pub storage_bytes: u64,
    /// E1 and E2 initial charge, fraction of installed capacity.
    pub initial_fraction: f64,
    /// E3 initial charge, fraction of the original sampled capacity.
    pub equal_energy_fraction: f64,
    pub battery_factors: Vec<f64>,
    /// Compute cooling of the tight family over the nominal sampled cooling.
    pub tight_compute_cooling_factor: f64,
    pub convergence: ConvergenceConfig,
}

/// A configuration file: `[mission]` plus an `[energy]` block in the `[scenario.energy]` format.
#[derive(Clone)]
pub struct Config {
    pub mission: MissionConfig,
    pub energy: EnergyBlock,
    /// BLAKE3 of the file's TOML tables as JSON.
    pub digest: Digest,
    pub path: PathBuf,
    fleet: std::sync::Arc<fleet_sample::Fleet>,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("mission", &self.mission)
            .field("digest", &self.digest)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigFile {
    mission: MissionConfig,
    #[serde(default)]
    energy: Option<EnergyBlock>,
}

impl Config {
    /// Parses a configuration; the fleet path resolves against `base`.
    pub fn parse(text: &str, base: &Path) -> Result<Config, String> {
        let table: toml::Table = toml::from_str(text).map_err(|e| format!("mission: {e}"))?;
        let json = serde_json::to_vec(&table).map_err(|e| e.to_string())?;
        let digest = Digest(*blake3::hash(&json).as_bytes());
        let f: ConfigFile = toml::Value::Table(table)
            .try_into()
            .map_err(|e| format!("mission: {e}"))?;
        let m = f.mission;
        if m.version != 1 {
            return Err("mission needs version = 1".into());
        }
        if m.label != ILLUMINATION_LABEL {
            return Err(format!(
                "mission label must be `{ILLUMINATION_LABEL}`: no geometric source is wired here"
            ));
        }
        let fleet_path = base.join(&m.fleet);
        let text = std::fs::read_to_string(&fleet_path)
            .map_err(|e| format!("{}: {e}", fleet_path.display()))?;
        let fleet = fleet_sample::Fleet::parse(&text)?;
        let c = Config {
            mission: m,
            energy: f.energy.unwrap_or_default(),
            digest,
            path: base.to_path_buf(),
            fleet: std::sync::Arc::new(fleet),
        };
        c.check()?;
        Ok(c)
    }

    /// Reads a configuration file.
    pub fn from_path(path: &Path) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Config::parse(&text, path.parent().unwrap_or(Path::new(".")))
    }

    /// The repository's Experiment E configuration.
    pub fn experiment_e() -> Result<Config, String> {
        Config::from_path(&crate::scenarios_dir().join("mission-e.toml"))
    }

    pub fn fleet(&self) -> &fleet_sample::Fleet {
        &self.fleet
    }

    fn check(&self) -> Result<(), String> {
        let m = &self.mission;
        if m.planes == 0 || m.per_plane < 3 {
            return Err("a parent needs at least one plane of three".into());
        }
        if m.neighbourhood == 0 || m.neighbourhood > m.per_plane {
            return Err("the neighbourhood must fit in one plane".into());
        }
        if m.relay_modulus == 0 || m.relay_residues.iter().any(|r| *r >= m.relay_modulus) {
            return Err("relay residues must lie below the modulus".into());
        }
        if !(m.sunlit_s < m.period_s
            && m.burst_lead_s <= m.sunlit_s
            && m.burst_s >= m.burst_lead_s
            && m.sunlit_s - m.burst_lead_s + m.burst_s <= m.period_s)
        {
            return Err("the burst must span eclipse entry inside one period".into());
        }
        let busy_us = m.duty_ppm as u128 * m.period_s as u128;
        if busy_us < m.burst_s as u128 * 1_000_000 || m.duty_ppm > 1_000_000 {
            return Err("the duty must cover the burst and stay below one".into());
        }
        if m.burst_job_s == 0 || m.burst_s % m.burst_job_s != 0 {
            return Err("burst_s must be a whole number of burst jobs".into());
        }
        if m.service_s == 0 || m.offburst_slot_s == 0 || m.tick_s == 0 || m.incident_tick_s == 0 {
            return Err("service, slot and tick lengths must be positive".into());
        }
        if m.return_window_s == 0 || m.return_fraction_ppm == 0 {
            return Err("the return window needs a length and a fraction".into());
        }
        if m.battery_factors
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.0)
        {
            return Err("battery factors must be positive".into());
        }
        if m.convergence.consecutive == 0 || m.convergence.max_cycles < m.convergence.min_cycles {
            return Err("convergence needs consecutive >= 1 and max >= min".into());
        }
        if m.warm_cycles != m.convergence.max_cycles || m.warm_cycles < m.convergence.min_cycles {
            return Err("the warm-up must be the convergence cap, at least min_cycles".into());
        }
        if m.warm_ladder != [m.warm_cycles] {
            return Err(
                "warm_ladder must be the single common rung [warm_cycles]: every arm warms \
                 for the same number of periods"
                    .into(),
            );
        }
        let c = &m.convergence;
        if [c.soc_tol, c.temp_tol_k, c.pending_tol, c.backlog_tol]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err("convergence tolerances must be finite and nonnegative".into());
        }
        Ok(())
    }

    fn period(&self) -> Dur {
        Dur::secs(self.mission.period_s as i64)
    }

    /// Plane `p`'s phase offset.
    pub fn phase(&self, plane: u32) -> Dur {
        Dur((self.period().0 as i128 * plane as i128 / self.mission.planes as i128) as i64)
    }

    /// The slot kind rule.
    pub fn is_relay_slot(&self, plane: u32, index: u32) -> bool {
        let m = &self.mission;
        let g = m.per_plane * plane + index;
        m.relay_residues.contains(&(g % m.relay_modulus))
    }
}

/// How an arm starts the scored episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Start {
    /// E1: periodic operation, warmed for `warm_cycles` periods from 90% charge.
    E1,
    /// E2: equal fractional cold start.
    E2,
    /// E3: equal absolute-energy cold start.
    E3,
}

/// Thermal family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cooling {
    Nominal,
    Tight,
}

/// One treatment arm.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Arm {
    pub start: Start,
    pub cooling: Cooling,
    pub factor: f64,
}

impl Arm {
    /// A stable label, for example `E1-nominal-1.25`.
    pub fn label(&self) -> String {
        let c = match self.cooling {
            Cooling::Nominal => "nominal",
            Cooling::Tight => "tight",
        };
        format!("{:?}-{c}-{:.2}", self.start, self.factor)
    }

    /// Parses a label made by [`Arm::label`].
    pub fn parse(s: &str) -> Option<Arm> {
        let mut it = s.split('-');
        let start = match it.next()? {
            "E1" => Start::E1,
            "E2" => Start::E2,
            "E3" => Start::E3,
            _ => return None,
        };
        let cooling = match it.next()? {
            "nominal" => Cooling::Nominal,
            "tight" => Cooling::Tight,
            _ => return None,
        };
        let factor: f64 = it.next()?.parse().ok()?;
        it.next().is_none().then_some(Arm {
            start,
            cooling,
            factor,
        })
    }
}

/// The twelve arms of section 6, in protocol order: E1 nominal and tight × factors, then E2
/// and E3 nominal × factors.
pub fn arms(factors: &[f64]) -> Vec<Arm> {
    let mut out = Vec::new();
    for cooling in [Cooling::Nominal, Cooling::Tight] {
        for &factor in factors {
            out.push(Arm {
                start: Start::E1,
                cooling,
                factor,
            });
        }
    }
    for start in [Start::E2, Start::E3] {
        for &factor in factors {
            out.push(Arm {
                start,
                cooling: Cooling::Nominal,
                factor,
            });
        }
    }
    out
}

/// One satellite slot of a parent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotAsset {
    pub plane: u32,
    pub index: u32,
    pub asset: u32,
    pub kind: NodeKind,
}

/// A parent: its seed and the asset in every slot, resolved once.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parent {
    pub seed: u64,
    pub slots: Vec<SlotAsset>,
    /// The affected arc: plane and first slot, drawn from the parent seed.
    pub plane: u32,
    pub first: u32,
}

impl Parent {
    /// Resolves a parent's slots from its seed. Fails when the fleet lacks enough IDs of a kind.
    pub fn resolve(cfg: &Config, seed: u64) -> Result<Parent, String> {
        let m = &cfg.mission;
        let fleet = cfg.fleet();
        let (mut compute, mut relay) = (Vec::new(), Vec::new());
        for id in 0..fleet.count() {
            let s = fleet.sample(id)?;
            if s.kind == "compute" {
                compute.push(id);
            } else {
                relay.push(id);
            }
        }
        compute.sort_by_key(|id| (draw(seed, "mission_compute_id", *id as u64), *id));
        relay.sort_by_key(|id| (draw(seed, "mission_relay_id", *id as u64), *id));
        let (mut ci, mut ri) = (0usize, 0usize);
        let mut slots = Vec::new();
        for p in 0..m.planes {
            for s in 0..m.per_plane {
                let relay_slot = cfg.is_relay_slot(p, s);
                let (asset, kind) = if relay_slot {
                    ri += 1;
                    (relay.get(ri - 1).copied(), NodeKind::Relay)
                } else {
                    ci += 1;
                    (compute.get(ci - 1).copied(), NodeKind::Compute)
                };
                let asset = asset.ok_or("the fleet has too few assets of a kind")?;
                slots.push(SlotAsset {
                    plane: p,
                    index: s,
                    asset,
                    kind,
                });
            }
        }
        let plane = uniform(seed, "mission_plane", 0, 0, m.planes as i64 - 1) as u32;
        // The arc must hold a relay (the returner) and a compute node (the cohort): draw its
        // first slot among the starts that give one.
        let starts: Vec<u32> = (0..m.per_plane)
            .filter(|f| {
                let kinds: BTreeSet<bool> = (0..m.neighbourhood)
                    .map(|i| cfg.is_relay_slot(plane, (f + i) % m.per_plane))
                    .collect();
                kinds.len() == 2
            })
            .collect();
        if starts.is_empty() {
            return Err(format!(
                "plane {plane} has no arc with a relay and a compute node"
            ));
        }
        let first = starts[uniform(seed, "mission_arc", 0, 0, starts.len() as i64 - 1) as usize];
        Ok(Parent {
            seed,
            slots,
            plane,
            first,
        })
    }

    pub fn slot(&self, plane: u32, index: u32, per_plane: u32) -> &SlotAsset {
        &self.slots[(plane * per_plane + index) as usize]
    }
}

/// Everything the driver and the scorer need to know about a built world. Never visible to a
/// node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    pub illumination: String,
    pub generator: String,
    pub period: Dur,
    pub warm_cycles: u32,
    /// Cycle boundaries `k · period` for `k = 0..=warm_cycles`.
    pub boundaries: Vec<Time>,
    /// Every sampling instant (boundaries, trajectory ticks, cut edges), ascending.
    pub ticks: Vec<Time>,
    pub clock: AssetId,
    pub island: Vec<AssetId>,
    pub island_compute: Vec<AssetId>,
    pub returner: AssetId,
    pub return_station: AssetId,
    pub plane: u32,
    pub first_slot: u32,
    /// Orbit time of episode time zero: zero for E1, the affected plane's burst start for a
    /// cold start.
    pub epoch: Dur,
    pub incident_start: Time,
    pub cut_start: Time,
    pub cut_end: Time,
    pub deadline: Time,
    pub horizon: Time,
    /// The frozen cohort: jobs released to the arc's compute nodes during the cut.
    pub cohort: Vec<JobId>,
    pub cohort_result_bytes: u64,
    /// Result bytes of the arc's pre-cut burst jobs, reserved in the return window.
    pub reserved_bytes: u64,
    pub return_rate: u64,
    /// Offered work of one period over every compute node, micro-units.
    pub offered_work_per_cycle: u64,
    pub offered_jobs_per_cycle: u64,
    pub compute: Vec<AssetId>,
    pub relays: Vec<AssetId>,
    /// Asset of every slot, `[plane][index]`.
    pub grid: Vec<Vec<u32>>,
    pub convergence: ConvergenceConfig,
}

/// One generated arm of one parent.
#[derive(Clone, Debug)]
pub struct MissionEpisode {
    pub parent: Parent,
    pub arm: Arm,
    pub scenario: Scenario,
    pub layout: Layout,
    pub exo: ExoDigests,
    /// BLAKE3 of the resolved scenario as JSON.
    pub scenario_digest: Digest,
    /// BLAKE3 of the illumination steps.
    pub illumination_digest: Digest,
    pub config_digest: Digest,
}

fn secs(s: u64) -> Dur {
    Dur::secs(s as i64)
}

/// The windows of `[from, to)` left after removing `[cut_from, cut_to)`.
fn minus(from: Time, to: Time, cut_from: Time, cut_to: Time) -> Vec<(Time, Time)> {
    if to <= cut_from || from >= cut_to {
        return vec![(from, to)];
    }
    let mut out = Vec::new();
    if from < cut_from {
        out.push((from, cut_from));
    }
    if to > cut_to {
        out.push((cut_to, to));
    }
    out
}

/// One job of a plane's cycle, relative to the plane's cycle start.
#[derive(Clone, Copy, Debug)]
struct Template {
    offset: Dur,
    /// Service at nominal speed, microseconds.
    busy_us: i64,
    burst: bool,
}

/// The per-cycle job template of every compute node.
fn template(cfg: &Config) -> Vec<Template> {
    let m = &cfg.mission;
    let period_us = secs(m.period_s).0;
    let burst_start = secs(m.sunlit_s - m.burst_lead_s).0;
    let burst_end = burst_start + secs(m.burst_s).0;
    let off_work_us =
        (m.duty_ppm as i128 * period_us as i128 / 1_000_000) as i64 - secs(m.burst_s).0;
    let off_total = period_us - secs(m.burst_s).0;
    let mut out = Vec::new();
    // Off-burst intervals: before the burst and after it, each cut into near-equal slots.
    let push_off = |from: i64, to: i64, out: &mut Vec<Template>| {
        let len = to - from;
        if len <= 0 {
            return;
        }
        let slot = secs(m.offburst_slot_s).0;
        let n = ((len + slot / 2) / slot).max(1);
        for i in 0..n {
            let a = from + len * i / n;
            let b = from + len * (i + 1) / n;
            let busy = (off_work_us as i128 * (b - a) as i128 / off_total as i128) as i64;
            if busy > 0 {
                out.push(Template {
                    offset: Dur(a),
                    busy_us: busy,
                    burst: false,
                });
            }
        }
    };
    push_off(0, burst_start, &mut out);
    let job = secs(m.burst_job_s).0;
    let mut t = burst_start;
    while t < burst_end {
        out.push(Template {
            offset: Dur(t),
            busy_us: job,
            burst: true,
        });
        t += job;
    }
    push_off(burst_end, period_us, &mut out);
    out
}

/// Work in micro-units for `busy_us` of service at `service_s` seconds per reference job.
fn work_units(busy_us: i64, service_s: u64) -> u64 {
    (busy_us as u128 * REFERENCE_JOB_WORK as u128 / (service_s as u128 * 1_000_000)) as u64
}

/// Scripted periodic illumination in episode time: orbit time `t0 + t`, each period starting
/// with `sunlit` of sunlight at `phase + c · period` (sunlit before `phase`). With `t0 = 0` this
/// is exactly `oal_core::PeriodicSunlight` through `oal_core::energy::schedule`; a node that starts the episode in
/// eclipse gets a dark step at time zero.
pub fn periodic_steps(
    nodes: &[AssetId],
    period: Dur,
    sunlit: Dur,
    phase: Dur,
    t0: Dur,
    horizon: Time,
) -> Vec<IlluminationStep> {
    let mut out = Vec::new();
    let mut start = Time(phase.0.max(0) - t0.0);
    while start <= horizon {
        let (dark, light) = (start + sunlit, start + period);
        if dark > horizon {
            break;
        }
        if light > Time::ZERO {
            for n in nodes {
                out.push(IlluminationStep {
                    at: dark.max(Time::ZERO),
                    node: *n,
                    sunlit_ppm: 0,
                });
                out.push(IlluminationStep {
                    at: light,
                    node: *n,
                    sunlit_ppm: PPM,
                });
            }
        }
        start = light;
    }
    out.sort_by_key(|s| (s.at, s.node));
    out
}

/// Builds one arm of one parent.
pub fn generate(cfg: &Config, parent: &Parent, arm: Arm) -> Result<MissionEpisode, String> {
    let m = &cfg.mission;
    let fleet = cfg.fleet();
    let period = cfg.period();
    let warm = match arm.start {
        Start::E1 => m.warm_cycles,
        Start::E2 | Start::E3 => 0,
    };
    let k = warm as i64;
    let phase_star = cfg.phase(parent.plane);
    // Episode time is orbit time minus `t0`. E1 starts at orbit time zero and warms `k`
    // periods; a cold start (E2, E3) starts at the affected plane's burst, `burst_lead_s`
    // before its eclipse entry, with empty queues, so its initial charge is the charge the arc
    // carries into the cut.
    let t0 = match arm.start {
        Start::E1 => Dur::ZERO,
        Start::E2 | Start::E3 => phase_star + secs(m.sunlit_s - m.burst_lead_s),
    };
    let at = |orbit: Time| Time(orbit.0 - t0.0);
    let incident_start = Time((period.0 * k - t0.0).max(0));
    let cut_start = at(Time(period.0 * k) + phase_star + secs(m.sunlit_s));
    let cut_end = at(Time(period.0 * k) + phase_star + period);
    let deadline = cut_end + secs(m.return_window_s);
    let horizon = deadline + secs(m.post_s);

    // ----- nodes -------------------------------------------------------------------------
    let mut sc = Scenario::new(
        &format!("mission/{}/{}/{}", m.name, arm.label(), parent.seed),
        horizon,
    );
    let grid: Vec<Vec<u32>> = (0..m.planes)
        .map(|p| {
            (0..m.per_plane)
                .map(|s| parent.slot(p, s, m.per_plane).asset)
                .collect()
        })
        .collect();
    let mut hw_of: BTreeMap<u32, Hardware> = BTreeMap::new();
    for sl in &parent.slots {
        let s = fleet.sample(sl.asset)?;
        let fleet_kind = if s.kind == "compute" {
            NodeKind::Compute
        } else {
            NodeKind::Relay
        };
        if fleet_kind != sl.kind {
            return Err(format!("asset {} changed kind", sl.asset));
        }
        let hw = crate::hardware_of(&s);
        hw_of.insert(sl.asset, hw.clone());
        let compute = sl.kind == NodeKind::Compute;
        sc.nodes.push(NodeSpec {
            asset: AssetId(sl.asset),
            role: format!("p{}s{}", sl.plane, sl.index),
            kind: sl.kind,
            hardware: hw,
            workers: u8::from(compute),
            service: ServiceRate::secs_per_job(if compute { m.service_s } else { 1 }),
            buffer_slots: if compute { m.buffer_slots } else { 0 },
            storage_bytes: m.storage_bytes,
            terminals: m.terminals,
            mode: Mode::Nominal,
            config_gen: 1,
        });
    }
    for (asset, role, terminals) in [(GATEWAY, "G", 255u8), (RETURN_STATION, "H", 8)] {
        sc.nodes.push(NodeSpec {
            asset,
            role: role.into(),
            kind: NodeKind::Ground,
            hardware: Hardware::default(),
            workers: 0,
            service: ServiceRate::secs_per_job(1),
            buffer_slots: 0,
            storage_bytes: m.storage_bytes,
            terminals,
            mode: Mode::Nominal,
            config_gen: 1,
        });
    }
    sc.nodes.push(NodeSpec {
        asset: CLOCK,
        role: "clock".into(),
        kind: NodeKind::Compute,
        hardware: Hardware::default(),
        workers: 1,
        service: ServiceRate::secs_per_job(1),
        buffer_slots: 0,
        storage_bytes: 0,
        terminals: 0,
        mode: Mode::Nominal,
        config_gen: 1,
    });

    // ----- the affected arc --------------------------------------------------------------
    let island_slots: Vec<u32> = (0..m.neighbourhood)
        .map(|i| (parent.first + i) % m.per_plane)
        .collect();
    let island: Vec<AssetId> = island_slots
        .iter()
        .map(|s| AssetId(grid[parent.plane as usize][*s as usize]))
        .collect();
    let island_set: BTreeSet<AssetId> = island.iter().copied().collect();
    let kind_of = |a: AssetId| {
        parent
            .slots
            .iter()
            .find(|s| AssetId(s.asset) == a)
            .map(|s| s.kind)
    };
    let island_compute: Vec<AssetId> = island
        .iter()
        .copied()
        .filter(|a| kind_of(*a) == Some(NodeKind::Compute))
        .collect();
    let returner = island
        .iter()
        .copied()
        .find(|a| kind_of(*a) == Some(NodeKind::Relay))
        .ok_or("the affected arc holds no relay")?;
    if island_compute.is_empty() {
        return Err("the affected arc holds no compute node".into());
    }

    // ----- links and windows -------------------------------------------------------------
    let isl_rate = |a: u32, b: u32| hw_of[&a].link_bps.min(hw_of[&b].link_bps) / 8;
    let isl_dir = |rate: u64| DirSpec {
        rate,
        delay: Dur(m.isl_delay_us),
        control_airtime: None,
    };
    let mut contacts = ScriptedContacts::default();
    let mut add_isl = |sc: &mut Scenario, a: u32, b: u32| {
        let (aa, bb) = (AssetId(a), AssetId(b));
        let rate = isl_rate(a, b);
        sc.links.push(LinkSpec {
            a: aa,
            b: bb,
            ab: isl_dir(rate),
            ba: isl_dir(rate),
            acquisition: Dur::ZERO,
        });
        let boundary = island_set.contains(&aa) != island_set.contains(&bb);
        let spans = if boundary {
            minus(Time::ZERO, horizon, cut_start, deadline)
        } else {
            vec![(Time::ZERO, horizon)]
        };
        contacts.add(
            aa,
            bb,
            spans
                .into_iter()
                .map(|(s, e)| ContactWindow::new(s, e))
                .collect(),
        );
    };
    let mut seen: BTreeSet<(u32, u32)> = BTreeSet::new();
    for p in 0..m.planes {
        for s in 0..m.per_plane {
            let a = grid[p as usize][s as usize];
            let mut nb = vec![grid[p as usize][((s + 1) % m.per_plane) as usize]];
            if p + 1 < m.planes {
                nb.push(grid[(p + 1) as usize][s as usize]);
            } else if m.cross_plane_wrap && m.planes > 2 {
                nb.push(grid[0][s as usize]);
            }
            for b in nb {
                let key = (a.min(b), a.max(b));
                if a != b && seen.insert(key) {
                    add_isl(&mut sc, a, b);
                }
            }
        }
    }
    let ground_dir = |rate: u64| DirSpec {
        rate,
        delay: Dur(m.ground_delay_us),
        control_airtime: None,
    };
    // Gateway windows: one per cycle per relay, staggered along the plane.
    for sl in parent.slots.iter().filter(|s| s.kind == NodeKind::Relay) {
        let a = AssetId(sl.asset);
        let offset = Dur(period.0 * sl.index as i64 / m.per_plane as i64);
        let len = secs(m.gateway_window_s);
        let mut spans = Vec::new();
        let mut c = 0i64;
        loop {
            let orbit = Time(period.0 * c) + cfg.phase(sl.plane) + offset;
            let (start, end) = (at(orbit), at(orbit + len).min(horizon));
            if start >= horizon {
                break;
            }
            c += 1;
            if end <= Time::ZERO {
                continue;
            }
            let start = start.max(Time::ZERO);
            if island_set.contains(&a) {
                spans.extend(minus(start, end, cut_start, deadline));
            } else {
                spans.push((start, end));
            }
        }
        spans.retain(|(s, e)| e > s);
        sc.links.push(LinkSpec {
            a,
            b: GATEWAY,
            ab: ground_dir(m.gateway_rate),
            ba: ground_dir(m.gateway_rate),
            acquisition: Dur::ZERO,
        });
        for (s, e) in &spans {
            sc.forecasts.push(ForecastSpec {
                node: a,
                station: GATEWAY,
                issued: Time::ZERO,
                opens: *s,
                closes: *e,
                rate: m.gateway_rate,
            });
        }
        contacts.add(
            a,
            GATEWAY,
            spans
                .into_iter()
                .map(|(s, e)| ContactWindow::new(s, e))
                .collect(),
        );
    }

    // ----- jobs --------------------------------------------------------------------------
    let tpl = template(cfg);
    let input_bytes = m.result_bytes * m.input_ratio;
    let mut next_id = 1u64;
    let mut cohort = Vec::new();
    let mut reserved_bytes = 0u64;
    let compute_slots: Vec<&SlotAsset> = parent
        .slots
        .iter()
        .filter(|s| s.kind == NodeKind::Compute)
        .collect();
    let cycles = ((horizon.0 + t0.0) / period.0) + 2;
    for c in 0..cycles {
        for sl in &compute_slots {
            let holder = AssetId(sl.asset);
            let base = at(Time(period.0 * c) + cfg.phase(sl.plane));
            for t in &tpl {
                let release = base + t.offset;
                if release >= horizon || release < Time::ZERO {
                    continue;
                }
                let in_island = island_set.contains(&holder);
                let in_cohort = in_island && release >= cut_start && release < cut_end;
                if in_island
                    && t.burst
                    && release < cut_start
                    && release >= cut_start - secs(m.burst_lead_s)
                {
                    reserved_bytes += m.result_bytes;
                }
                let due = if in_cohort {
                    deadline
                } else {
                    release + secs(m.background_deadline_s)
                };
                let id = JobId(next_id);
                next_id += 1;
                if in_cohort {
                    cohort.push(id);
                }
                sc.jobs.push(JobSpec {
                    id,
                    input_bytes,
                    result_bytes: m.result_bytes,
                    work: work_units(t.busy_us, m.service_s).max(1),
                    release,
                    deadline: due,
                    value: 1,
                    holder,
                    model_version: 1,
                });
            }
        }
    }
    if cohort.is_empty() {
        return Err("the frozen cohort is empty".into());
    }
    let cohort_result_bytes = cohort.len() as u64 * m.result_bytes;
    let window_bytes = (cohort_result_bytes as u128 * m.return_fraction_ppm as u128)
        .div_ceil(1_000_000) as u64
        + reserved_bytes;
    let return_rate = window_bytes.div_ceil(m.return_window_s).max(1);
    sc.links.push(LinkSpec {
        a: returner,
        b: RETURN_STATION,
        ab: ground_dir(return_rate),
        ba: ground_dir(return_rate),
        acquisition: Dur::ZERO,
    });
    contacts.add(
        returner,
        RETURN_STATION,
        vec![ContactWindow::new(cut_end, deadline)],
    );
    sc.forecasts.push(ForecastSpec {
        node: returner,
        station: RETURN_STATION,
        issued: Time::ZERO,
        opens: cut_end,
        closes: deadline,
        rate: return_rate,
    });
    sc.contacts = contacts;

    // ----- the phase clock ---------------------------------------------------------------
    let boundaries: Vec<Time> = (0..=k).map(|c| Time(period.0 * c)).collect();
    let mut ticks: BTreeSet<Time> = boundaries.iter().copied().collect();
    let mut t = Time::ZERO;
    while t < incident_start {
        ticks.insert(t);
        t = t + secs(m.tick_s);
    }
    let mut t = incident_start;
    while t <= horizon {
        ticks.insert(t);
        t = t + secs(m.incident_tick_s);
    }
    for x in [cut_start, cut_end, deadline, horizon] {
        ticks.insert(x);
    }
    let ticks: Vec<Time> = ticks.into_iter().collect();
    for (i, t) in ticks.iter().enumerate() {
        sc.jobs.push(JobSpec {
            id: JobId(CLOCK_JOB_BASE + i as u64),
            input_bytes: 0,
            result_bytes: 0,
            work: 1,
            release: *t,
            deadline: *t,
            value: 0,
            holder: CLOCK,
            model_version: 1,
        });
    }

    // ----- policy, protocol, treatments and energy ---------------------------------------
    sc.decision = DecisionProfile {
        delay: Dur(m.decision_delay_us),
        timeout: None,
        cost_mw: 0,
        fallback: Fallback::Defer,
    };
    sc.protocol = ProtocolParams::default();
    sc.limits = Limits::default();
    sc.private = Private::default();
    sc.scoring = Scoring {
        cut_start,
        cut_end,
        island: island.clone(),
    };
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Modelled,
    };
    let mut block = cfg.energy.clone();
    block.battery_factor = arm.factor;
    block.cooling_factor = 1.0;
    let (charge, fraction) = match arm.start {
        Start::E1 | Start::E2 => (InitialCharge::FixedFraction, m.initial_fraction),
        Start::E3 => (InitialCharge::EqualEnergy, m.equal_energy_fraction),
    };
    block.initial_charge = charge;
    block.initial_fraction = Some(fraction);
    block.eclipses.clear();
    block.orbit = None;
    if arm.cooling == Cooling::Tight {
        block
            .kinds
            .entry("compute".into())
            .or_default()
            .cooling_factor = m.tight_compute_cooling_factor;
    }
    bind(&mut sc, Some(&block), Some(fraction), &|r: &str| {
        Err(format!(
            "mission worlds name no role `{r}` in the energy block"
        ))
    })?;
    let mut steps = Vec::new();
    for p in 0..m.planes {
        let nodes: Vec<AssetId> = grid[p as usize].iter().map(|a| AssetId(*a)).collect();
        steps.extend(periodic_steps(
            &nodes,
            period,
            secs(m.sunlit_s),
            cfg.phase(p),
            t0,
            horizon,
        ));
    }
    steps.sort_by_key(|s| (s.at, s.node));
    sc.energy.illumination = steps;
    sc.validate()?;

    // ----- layout ------------------------------------------------------------------------
    let offered_work_per_cycle: u64 = tpl
        .iter()
        .map(|t| work_units(t.busy_us, m.service_s).max(1))
        .sum::<u64>()
        * compute_slots.len() as u64;
    let illumination_digest = Digest(
        *blake3::hash(&serde_json::to_vec(&sc.energy.illumination).map_err(|e| e.to_string())?)
            .as_bytes(),
    );
    let scenario_digest =
        Digest(*blake3::hash(&serde_json::to_vec(&sc).map_err(|e| e.to_string())?).as_bytes());
    let layout = Layout {
        illumination: ILLUMINATION_LABEL.into(),
        generator: GENERATOR_REVISION.into(),
        period,
        warm_cycles: warm,
        boundaries,
        ticks,
        clock: CLOCK,
        island: island.clone(),
        island_compute,
        returner,
        return_station: RETURN_STATION,
        plane: parent.plane,
        first_slot: parent.first,
        epoch: t0,
        incident_start,
        cut_start,
        cut_end,
        deadline,
        horizon,
        cohort,
        cohort_result_bytes,
        reserved_bytes,
        return_rate,
        offered_work_per_cycle,
        offered_jobs_per_cycle: (tpl.len() * compute_slots.len()) as u64,
        compute: compute_slots.iter().map(|s| AssetId(s.asset)).collect(),
        relays: parent
            .slots
            .iter()
            .filter(|s| s.kind == NodeKind::Relay)
            .map(|s| AssetId(s.asset))
            .collect(),
        grid,
        convergence: m.convergence.clone(),
    };
    Ok(MissionEpisode {
        parent: parent.clone(),
        arm,
        exo: exogenous_digests(&sc),
        scenario: sc,
        layout,
        scenario_digest,
        illumination_digest,
        config_digest: cfg.digest,
    })
}

/// The schema of Experiment A's frozen-rule record, `experiments/program/frozen/rstar.json`.
pub const RSTAR_SCHEMA: &str = "oal.program.a.rstar/1";

/// The frozen strongest rule R*, as Experiment A froze it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrozenRule {
    /// The full policy specification under the record's `rstar` key, parameters included.
    pub spec: String,
    /// The record's path.
    pub source: PathBuf,
    /// BLAKE3 of the record's bytes.
    pub file_digest: Digest,
}

/// Reads R* from Experiment A's frozen record: its `rstar` key, under schema [`RSTAR_SCHEMA`].
/// There is no default and no fallback: a missing file, another schema, or a missing or empty
/// `rstar` is an error, so no Experiment E row can be made under an unfrozen rule.
pub fn frozen_rule(frozen: &Path) -> Result<FrozenRule, String> {
    let bytes = std::fs::read(frozen).map_err(|e| {
        format!(
            "{}: {e} (the frozen R* is written by run_a.sh dev; Experiment E has no default rule)",
            frozen.display()
        )
    })?;
    let v: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", frozen.display()))?;
    if v.get("schema").and_then(|s| s.as_str()) != Some(RSTAR_SCHEMA) {
        return Err(format!(
            "{}: expected schema {RSTAR_SCHEMA}",
            frozen.display()
        ));
    }
    let spec = v
        .get("rstar")
        .and_then(|s| s.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{}: no `rstar` specification", frozen.display()))?;
    Ok(FrozenRule {
        spec: spec.to_string(),
        source: frozen.to_path_buf(),
        file_digest: Digest(*blake3::hash(&bytes).as_bytes()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minus_cuts_out_an_interval() {
        let t = Time::secs;
        assert_eq!(
            minus(t(0), t(10), t(3), t(5)),
            vec![(t(0), t(3)), (t(5), t(10))]
        );
        assert_eq!(minus(t(0), t(10), t(10), t(15)), vec![(t(0), t(10))]);
        assert_eq!(minus(t(4), t(6), t(3), t(7)), vec![]);
    }

    #[test]
    fn unshifted_illumination_matches_the_periodic_source() {
        use oal_core::energy::schedule;
        use oal_core::PeriodicSunlight;
        let nodes = [AssetId(3), AssetId(9)];
        let (period, sunlit) = (Dur::secs(5700), Dur::secs(3600));
        for phase in [Dur::ZERO, Dur::secs(712), Dur::secs(4987)] {
            let horizon = Time::secs(5 * 5700 + 1234);
            let src = PeriodicSunlight {
                nodes: nodes.to_vec(),
                period,
                sunlit,
                phase,
            };
            assert_eq!(
                periodic_steps(&nodes, period, sunlit, phase, Dur::ZERO, horizon),
                schedule(&src, &nodes, horizon)
            );
        }
        // Shifted into an eclipse: dark at time zero, light when the eclipse ends.
        let s = periodic_steps(
            &nodes[..1],
            period,
            sunlit,
            Dur::ZERO,
            Dur::secs(4000),
            Time::secs(9000),
        );
        let at: Vec<(i64, u32)> = s
            .iter()
            .map(|x| (x.at.0 / 1_000_000, x.sunlit_ppm))
            .collect();
        assert_eq!(at, vec![(0, 0), (1700, PPM), (5300, 0), (7400, PPM)]);
    }

    #[test]
    fn the_frozen_rule_has_no_default_and_no_fallback() {
        let dir = std::env::temp_dir().join(format!("oal-rstar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, text: &str| {
            let p = dir.join(name);
            std::fs::write(&p, text).unwrap();
            p
        };
        let missing = frozen_rule(&dir.join("absent.json")).unwrap_err();
        assert!(missing.contains("no default rule"), "{missing}");
        let other = file("other.json", r#"{"schema": "x/1", "rstar": "edf_pull"}"#);
        assert!(frozen_rule(&other).unwrap_err().contains("schema"));
        // The old reader accepted `spec`, `policy` or `name`; only `rstar` is the frozen rule.
        let named = file(
            "named.json",
            r#"{"schema": "oal.program.a.rstar/1", "spec": "greedy_pull", "name": "x"}"#,
        );
        assert!(frozen_rule(&named).unwrap_err().contains("rstar"));
        let empty = file(
            "empty.json",
            r#"{"schema": "oal.program.a.rstar/1", "rstar": " "}"#,
        );
        assert!(frozen_rule(&empty).is_err());
        let spec = "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=240]";
        let text = format!(r#"{{"schema": "oal.program.a.rstar/1", "rstar": "{spec}"}}"#);
        let good = file("good.json", &text);
        let r = frozen_rule(&good).unwrap();
        assert_eq!(r.spec, spec, "the full specification, parameters included");
        assert_eq!(
            r.file_digest,
            Digest(*blake3::hash(text.as_bytes()).as_bytes())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_warm_up_is_one_common_rung_at_the_cap() {
        let text =
            std::fs::read_to_string(crate::scenarios_dir().join("mission-small.toml")).unwrap();
        let base = crate::scenarios_dir();
        assert!(Config::parse(&text, &base).is_ok());
        let ladder = text.replace("warm_ladder = [4]", "warm_ladder = [4, 6]");
        assert_ne!(ladder, text);
        assert!(Config::parse(&ladder, &base)
            .unwrap_err()
            .contains("single common rung"));
        let short = text.replace("warm_cycles = 4", "warm_cycles = 3");
        assert!(Config::parse(&short, &base).unwrap_err().contains("cap"));
    }

    #[test]
    fn arm_labels_round_trip() {
        for a in arms(&[0.75, 1.0, 1.25]) {
            assert_eq!(Arm::parse(&a.label()), Some(a));
        }
        assert_eq!(arms(&[0.75, 1.0, 1.25]).len(), 12);
    }
}
