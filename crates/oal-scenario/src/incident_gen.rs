//! The `incident` generator: the randomized lost-receipt world of Experiment B
//! (`docs/preregistration.md`, section 3, protocol OAL-CPU-01).
//!
//! One **parent** is a seed. Everything random about it is drawn from the seed alone, with
//! keyed draws ([`crate::families::uniform`]) under names that start with `b.`: the hidden
//! cause, the forecast error, the service multiplier of each compute node and the transfer
//! multiplier of each island link direction. A parent is then crossed with a **cell**
//! (workload, relay regime, deadline mode, gap), and the generator writes one five-block
//! manifest. Nothing a cell changes can move a parent draw, so a parent is paired across
//! policies, gaps, deadline modes, workloads and relay regimes.
//!
//! ```text
//! minute   0 ......... 120 .. 132 .. 135-140 .. 145 ......... 235 .. 240 ....... 360
//!          background releases every 10 min (0..230)          cmd   return     follow-up end
//!                      42 on E  stall  E->D input  F linked        queued  E-G 30 s
//!          ordinary ground passes (contact plan)  .....  forced gap [240-g, 240)
//! ```
//!
//! **The incident** is the job-42 fixture (`scenarios/job42.toml`) moved to minute 120, with its
//! relative timings: job 42 starts on E at 120, E's payload stalls at 132 (containment, limited
//! configuration 17 -> 18, review request), the D-E link opens at 135 with the fixture's
//! half-duplex slots (E to D only over minutes 140-146), F's link opens at 145, verification at
//! 155-156, ground queues the return-to-full-load command (conditional on generation 17) at 235,
//! valid to 250, and the return contact opens at 240 with the fixture's reserved slots
//! (command 0-2 s, health 2-6 s, results 6-26 s, incident record 26-30 s). Job 42's deadline is
//! minute 240 plus 30 s. The hidden cause (`receipt`, `lost`, `late`) is the fixture's.
//!
//! **Communication plan.** E, the island's gateway, has a 30 s ground pass every ten minutes
//! (minute 0, 10, ..., 230), the return at 240 and passes on through the follow-up. Every E-G
//! window carries the return plan's slots. D and F have their own 20 s passes (minute 3, 13, ...
//! for D until minute 130, minute 6, 16, ... for F until minute 140) while they are out of
//! E's reach; from the moment they link to E they reach ground through E. Island links (D-E,
//! E-F) are never suppressed. The **forced gap** removes every island-ground window that starts
//! in `[240 - g, 240)`; at `g = 0` nothing is removed.
//!
//! **Forecasts.** Each node is provisioned with forecasts of its own direct passes (D and F)
//! and, for E, of the return contact (minute 240 plus the parent's forecast error) and of three
//! follow-up contacts (minutes 270, 300 and 330, exact). E's ordinary passes are not forecast:
//! traffic queued for ground drains whenever a pass is up. This keeps E's estimate of its next
//! ground contact on the return, so the retry deadline is recomputed from the node's own
//! forecast of the return and its locally advertised service and link rates, as the protocol
//! requires. (The contract estimator takes the earliest forecast contact; a forecast of every
//! short pass would make every deadline fall in the past.) This is recorded as a deviation.
//!
//! **Capacity.** Every ground contact carries the same nominal bulk capacity: 125 % of the
//! light workload's total result bytes (24 background results plus job 42's) in its 20 s
//! result period. In the shared regime 40 % of that capacity is taken by competing demand,
//! modelled as a 40 % lower bulk rate on every island-ground contact (see
//! [`Capacity`]). Operations traffic keeps its reserved slots in both regimes because the
//! kernel times health and incident sends from the return plan.
//!
//! All numbers are synthetic.

use crate::families::{exogenous_digests, manifest_from_text, uniform, ExoDigests, Rejected};
use crate::split_gen::{
    capture_digest, fidelity_digest, fleet, json_digest, physics_digest, service_of_ms,
};
use crate::{Digests, Loaded, Manifest, PolicySpec};
use oal_contract::{AssetId, Dur, Fallback, Mode, Time, PPM, REFERENCE_JOB_WORK};
use oal_core::command::{Authority, CommandAction, CommandSpec};
use oal_core::message::MsgKind;
use oal_core::operator::{OperatorSpec, ProvisionedReport};
use oal_core::ops::OpsSpec;
use oal_core::protect::ProtectSpec;
use oal_core::return_window::{PlanSlot, ReturnPlan, SlotUse};
use oal_core::{
    Capture, Constraint, ContactWindow, DecisionProfile, Digest, DirSpec, FaultEffect, FaultSpec,
    ForecastSpec, Hardware, Injection, InjectionEffect, JobId, JobSpec, Limits, LinkSpec, MsgIdent,
    NodeKind, NodeSpec, Private, ProtocolParams, Scenario, Scoring, ScriptedContacts, ServiceRate,
    Slot, SlotDir, Treatments,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use toml::Value;

/// The generator name in a family manifest.
pub const GENERATOR: &str = "incident";
/// Bumped whenever the generated world changes for the same manifest and parent.
pub const GENERATOR_REVISION: &str = "incident-gen/1";

/// Development parents of Experiment B: namespace `incident_dev` of the seed registry
/// (`experiments/program/seeds.toml`, protocol section 1.3), half-open.
pub fn dev_seeds() -> std::ops::Range<u64> {
    crate::seed_registry::namespace("incident_dev")
}
/// Held-out incident evaluation parents, namespace `incident_eval`. Never run before the scored
/// run.
pub fn eval_seeds() -> std::ops::Range<u64> {
    crate::seed_registry::namespace("incident_eval")
}

/// The two seed lists of Experiment B.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedSet {
    Dev,
    Eval,
}

impl SeedSet {
    pub fn parse(s: &str) -> Option<SeedSet> {
        match s {
            "dev" => Some(SeedSet::Dev),
            "eval" => Some(SeedSet::Eval),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            SeedSet::Dev => "dev",
            SeedSet::Eval => "eval",
        }
    }
    pub fn range(self) -> std::ops::Range<u64> {
        match self {
            SeedSet::Dev => dev_seeds(),
            SeedSet::Eval => eval_seeds(),
        }
    }
    /// The set a seed belongs to.
    pub fn of(seed: u64) -> Option<SeedSet> {
        [SeedSet::Dev, SeedSet::Eval]
            .into_iter()
            .find(|s| s.range().contains(&seed))
    }
}

/// The first `n` parents of a set, in order.
pub fn seeds(set: SeedSet, n: u64) -> Vec<u64> {
    set.range().take(n as usize).collect()
}

// ----- factors -----------------------------------------------------------------------------

/// The tested gaps, minutes.
pub const GAPS_MIN: [i64; 6] = [0, 10, 30, 60, 120, 240];

/// Relay regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relay {
    /// The island's results and operations traffic have the contact to themselves.
    Reserved,
    /// Competing demand takes a share of every contact's bulk capacity.
    Shared,
}

impl Relay {
    pub const ALL: [Relay; 2] = [Relay::Reserved, Relay::Shared];
    pub fn name(self) -> &'static str {
        match self {
            Relay::Reserved => "reserved",
            Relay::Shared => "shared",
        }
    }
    pub fn parse(s: &str) -> Option<Relay> {
        Relay::ALL.into_iter().find(|r| r.name() == s)
    }
}

/// Deadline mode of the background work. Job 42 keeps its own deadline in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeadlineMode {
    /// Due a fixed time after release (60 minutes).
    Fixed,
    /// Due by the end of the scheduled return opportunity. Named as the report expects.
    NextReturn,
}

impl DeadlineMode {
    pub const ALL: [DeadlineMode; 2] = [DeadlineMode::Fixed, DeadlineMode::NextReturn];
    /// The `deadline_mode` value of `python/oal/report/load.py`.
    pub fn name(self) -> &'static str {
        match self {
            DeadlineMode::Fixed => "fixed",
            DeadlineMode::NextReturn => "next_return",
        }
    }
    pub fn parse(s: &str) -> Option<DeadlineMode> {
        match s {
            "fixed" => Some(DeadlineMode::Fixed),
            "next_return" | "return_aligned" => Some(DeadlineMode::NextReturn),
            _ => None,
        }
    }
}

/// The hidden cause of the missing receipt, as in the fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hidden {
    Receipt,
    Lost,
    Late,
}

impl Hidden {
    pub const ALL: [Hidden; 3] = [Hidden::Receipt, Hidden::Lost, Hidden::Late];
    pub fn name(self) -> &'static str {
        match self {
            Hidden::Receipt => "receipt",
            Hidden::Lost => "lost",
            Hidden::Late => "late",
        }
    }
}

/// One cell of the design, apart from the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Cell {
    pub relay: Relay,
    pub mode: DeadlineMode,
    pub gap_min: i64,
}

impl Cell {
    /// The 12 cells of one relay regime: deadline modes then gaps.
    pub fn of_relay(relay: Relay) -> Vec<Cell> {
        let mut out = Vec::new();
        for mode in DeadlineMode::ALL {
            for gap_min in GAPS_MIN {
                out.push(Cell {
                    relay,
                    mode,
                    gap_min,
                });
            }
        }
        out
    }
}

// ----- the parent ----------------------------------------------------------------------------

/// Everything random about one parent. Drawn from the seed alone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parent {
    pub seed: u64,
    pub hidden: Hidden,
    /// E's error on the return forecast, minutes: the forecast opens at `240 + error`.
    pub forecast_error_min: i64,
    /// Service-time multiplier per compute role (`D`, `E`, `F`), ppm.
    pub service_ppm: BTreeMap<String, i64>,
    /// Transfer-time multiplier per island link direction (`E>D`, `D>E`, `E>F`, `F>E`), ppm.
    pub transfer_ppm: BTreeMap<String, i64>,
}

/// Island link directions with transfer variation.
pub const DIRECTIONS: [&str; 4] = ["E>D", "D>E", "E>F", "F>E"];
/// Compute roles with service variation.
pub const COMPUTE: [&str; 3] = ["D", "E", "F"];

impl Parent {
    /// Draws a parent from its seed under a family's distributions.
    pub fn draw(seed: u64, d: &Draws) -> Parent {
        let hidden = Hidden::ALL[uniform(seed, "b.hidden", 0, 0, 2) as usize];
        let fe = &d.forecast_error_min;
        let forecast_error_min =
            fe[uniform(seed, "b.forecast_error", 0, 0, fe.len() as i64 - 1) as usize];
        let service_ppm = COMPUTE
            .iter()
            .map(|r| {
                (
                    r.to_string(),
                    uniform(
                        seed,
                        &format!("b.service.{r}"),
                        0,
                        d.service_ppm[0],
                        d.service_ppm[1],
                    ),
                )
            })
            .collect();
        let transfer_ppm = DIRECTIONS
            .iter()
            .map(|x| {
                (
                    x.to_string(),
                    uniform(
                        seed,
                        &format!("b.transfer.{x}"),
                        0,
                        d.transfer_ppm[0],
                        d.transfer_ppm[1],
                    ),
                )
            })
            .collect();
        Parent {
            seed,
            hidden,
            forecast_error_min,
            service_ppm,
            transfer_ppm,
        }
    }

    /// A hand-built parent: nominal service and transfer times, a chosen cause and error.
    pub fn nominal(seed: u64, hidden: Hidden, forecast_error_min: i64) -> Parent {
        Parent {
            seed,
            hidden,
            forecast_error_min,
            service_ppm: COMPUTE.iter().map(|r| (r.to_string(), 1_000_000)).collect(),
            transfer_ppm: DIRECTIONS
                .iter()
                .map(|x| (x.to_string(), 1_000_000))
                .collect(),
        }
    }
}

// ----- the family manifest -----------------------------------------------------------------

/// `[timeline]`: minutes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub return_min: i64,
    pub follow_up_min: i64,
    pub incident_min: i64,
    pub gaps_min: Vec<i64>,
    pub pass_every_min: i64,
    /// Length of every E-G contact, seconds (the return plan's 30 s).
    pub contact_s: i64,
    /// Length of D's and F's direct passes, seconds.
    pub direct_pass_s: i64,
    /// D's and F's passes: offset in the ten-minute cycle and the minute they stop.
    pub d_pass_offset_min: i64,
    pub d_pass_until_min: i64,
    pub f_pass_offset_min: i64,
    pub f_pass_until_min: i64,
    /// Follow-up contacts E is provisioned to forecast, minutes.
    pub follow_up_forecasts_min: Vec<i64>,
}

/// `[workload]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    pub label: String,
    pub jobs_per_release: i64,
    pub release_every_min: i64,
    pub last_release_min: i64,
    /// Work per background job in ppm of the reference job (job 42 is 1 000 000).
    pub work_ppm: i64,
    pub input_bytes: i64,
    pub result_bytes: i64,
    pub fixed_deadline_min: i64,
    /// Background job IDs start here (job 42 keeps its ID).
    pub first_id: u64,
}

/// `[capacity]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapacitySpec {
    /// Background jobs per release of the light workload, the sizing reference.
    pub light_jobs_per_release: i64,
    /// Nominal bulk capacity per contact as ppm of the light workload's result bytes.
    pub factor_ppm: i64,
    /// Share of nominal capacity taken by competing demand in the shared regime, ppm.
    pub competing_ppm: i64,
    /// Bulk seconds per contact the capacity is sized over (the return plan's result slot).
    pub result_slot_s: i64,
}

/// `[draws]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Draws {
    pub hidden: Vec<String>,
    pub forecast_error_min: Vec<i64>,
    pub service_ppm: [i64; 2],
    pub transfer_ppm: [i64; 2],
}

/// `[policy]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyKnobs {
    pub delay_s: f64,
    pub fallback: String,
}

/// `[family]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyHead {
    pub version: i64,
    pub name: String,
    pub generator: String,
    pub description: String,
    pub protocol: String,
    /// Service floor of success condition 1, ppm of offered value.
    pub success_floor_ppm: i64,
}

/// One regime entry: a relay regime with its inclusion probability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegimeEntry {
    pub label: String,
    pub probability: f64,
}

/// An Experiment B family manifest (`scenarios/families/prereg-b*.toml`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IncidentFamily {
    pub family: FamilyHead,
    pub timeline: Timeline,
    pub workload: Workload,
    pub capacity: CapacitySpec,
    pub draws: Draws,
    pub policy: PolicyKnobs,
    pub regimes: Vec<RegimeEntry>,
    #[serde(skip)]
    pub digest: String,
    #[serde(skip)]
    pub path: Option<PathBuf>,
}

impl IncidentFamily {
    pub fn parse(text: &str) -> Result<IncidentFamily, String> {
        let mut f: IncidentFamily =
            toml::from_str(text).map_err(|e| format!("incident family: {e}"))?;
        if f.family.version != 1 {
            return Err("[family] needs version = 1".into());
        }
        if f.family.generator != GENERATOR {
            return Err(format!(
                "generator `{}` is not `{GENERATOR}`",
                f.family.generator
            ));
        }
        if f.timeline
            .gaps_min
            .iter()
            .any(|g| *g < 0 || *g > f.timeline.return_min)
        {
            return Err("every gap lies in [0, return_min]".into());
        }
        let hid: Vec<&str> = Hidden::ALL.iter().map(|h| h.name()).collect();
        if f.draws.hidden != hid {
            return Err(format!(
                "draws.hidden must be {hid:?}, the fixture's causes"
            ));
        }
        if f.draws.forecast_error_min.is_empty()
            || f.draws.service_ppm[0] > f.draws.service_ppm[1]
            || f.draws.transfer_ppm[0] > f.draws.transfer_ppm[1]
            || f.draws.service_ppm[0] <= 0
            || f.draws.transfer_ppm[0] <= 0
        {
            return Err("draw ranges must be nonempty and positive".into());
        }
        for r in &f.regimes {
            if Relay::parse(&r.label).is_none() {
                return Err(format!("regime `{}` is not reserved or shared", r.label));
            }
        }
        let total: f64 = f.regimes.iter().map(|r| r.probability).sum();
        if (total - 1.0).abs() > 1e-9 {
            return Err(format!("regime probabilities sum to {total}, not 1"));
        }
        if f.workload.jobs_per_release <= 0 || f.workload.work_ppm <= 0 {
            return Err("the workload must be positive".into());
        }
        // Passes and releases repeat every period until a minute is reached: a period that
        // is not positive never reaches it, and the episode would grow without bound.
        if f.timeline.pass_every_min <= 0 || f.workload.release_every_min <= 0 {
            return Err("pass_every_min and release_every_min must be positive".into());
        }
        let v: Value = toml::from_str(text).map_err(|e| e.to_string())?;
        let canon = serde_json::to_vec(&v).map_err(|e| e.to_string())?;
        f.digest = blake3::hash(&canon).to_hex().to_string();
        Ok(f)
    }

    pub fn from_path(path: &Path) -> Result<IncidentFamily, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut f = IncidentFamily::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        f.path = Some(path.to_path_buf());
        Ok(f)
    }

    /// Every `prereg-b*.toml` in a directory, by file name.
    pub fn load_dir(dir: &Path) -> Result<Vec<IncidentFamily>, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().is_some_and(|x| x == "toml")
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("prereg-b"))
            })
            .collect();
        paths.sort();
        paths.iter().map(|p| IncidentFamily::from_path(p)).collect()
    }

    /// The repository's two Experiment B families, light then heavy.
    pub fn prereg() -> Result<Vec<IncidentFamily>, String> {
        let mut v = IncidentFamily::load_dir(&crate::families::families_dir())?;
        v.sort_by_key(|f| f.workload.jobs_per_release);
        Ok(v)
    }

    pub fn relays(&self) -> Vec<Relay> {
        self.regimes
            .iter()
            .filter_map(|r| Relay::parse(&r.label))
            .collect()
    }

    pub fn parent(&self, seed: u64) -> Parent {
        Parent::draw(seed, &self.draws)
    }

    /// Capacity and offered load for a relay regime.
    pub fn capacity(&self, relay: Relay) -> Capacity {
        let w = &self.workload;
        let c = &self.capacity;
        let releases = w.last_release_min / w.release_every_min + 1;
        let job42 = JOB42_RESULT;
        let light = releases * c.light_jobs_per_release * w.result_bytes + job42;
        let offered = releases * w.jobs_per_release * w.result_bytes + job42;
        let nominal = (light as i128 * c.factor_ppm as i128 / 1_000_000) as i64;
        let competing = match relay {
            Relay::Reserved => 0,
            Relay::Shared => (nominal as i128 * c.competing_ppm as i128 / 1_000_000) as i64,
        };
        let available = nominal - competing;
        let nominal_rate = ceil_div(nominal, c.result_slot_s);
        let rate = ceil_div(available, c.result_slot_s);
        Capacity {
            relay,
            light_result_bytes: light,
            offered_result_bytes: offered,
            nominal_bytes_per_contact: nominal,
            competing_bytes_per_contact: competing,
            available_bytes_per_contact: available,
            nominal_rate_bps: nominal_rate,
            rate_bps: rate,
            offered_load_ratio: offered as f64 / available as f64,
            nominal_offered_load_ratio: offered as f64 / nominal as f64,
        }
    }
}

fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// Bulk capacity of one island-ground contact and the offered load against it, for one
/// workload and relay regime. The offered-load ratio is the workload's total result bytes
/// over one contact's available capacity: the load the return contact faces after a gap as
/// long as the whole timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Capacity {
    pub relay: Relay,
    pub light_result_bytes: i64,
    pub offered_result_bytes: i64,
    pub nominal_bytes_per_contact: i64,
    pub competing_bytes_per_contact: i64,
    pub available_bytes_per_contact: i64,
    pub nominal_rate_bps: i64,
    /// The island's bulk rate on every ground contact.
    pub rate_bps: i64,
    pub offered_load_ratio: f64,
    pub nominal_offered_load_ratio: f64,
}

// ----- the fixture constants moved to minute 120 -------------------------------------------

/// Job 42: 300 MB input, 60 MB result, one reference job (70 minutes on D or F).
pub const JOB42: u64 = 42;
const JOB42_INPUT: i64 = 300_000_000;
const JOB42_RESULT: i64 = 60_000_000;
const REFERENCE_SERVICE_S: i64 = 4200;
const ISL_RATE: i64 = 1_000_000;
const D_ASSET: u32 = 999;
const E_ASSET: u32 = 42;
const F_ASSET: u32 = 1;
const G_ASSET: u32 = 0xF000_0000;

/// One generated episode without its parsed TOML manifest. Built directly from the generator's
/// intermediate representation; produces the exact same [`Scenario`], [`Digests`], [`ExoDigests`],
/// [`Capacity`] and [`EpisodeSpec`] as [`generate`].
#[derive(Clone, Debug)]
pub struct DirectIncidentEpisode {
    pub family: String,
    pub parent: Parent,
    pub cell: Cell,
    pub loaded: Loaded,
    pub exo: ExoDigests,
    pub capacity: Capacity,
    /// What the scorer needs, all in seconds from the episode start.
    pub spec: EpisodeSpec,
    policy_delay_s: f64,
    policy_fallback: String,
}

impl DirectIncidentEpisode {
    /// The manifest digests under `policy`, matching `IncidentEpisode::manifest_for(policy).digests()`.
    pub fn digests_for(&self, policy: &str) -> Digests {
        let d = &self.loaded.digests;
        let pol = incident_policy_digest(policy, &self.policy_fallback, self.policy_delay_s);
        Digests {
            scenario: d.scenario,
            population: d.population,
            fidelity: d.fidelity,
            policy: pol,
            capture: d.capture,
            physics: physics_digest(d.scenario, d.population, d.fidelity, pol),
        }
    }
}

/// One generated episode.
#[derive(Clone, Debug)]
pub struct IncidentEpisode {
    pub family: String,
    pub parent: Parent,
    pub cell: Cell,
    pub manifest: Manifest,
    pub loaded: Loaded,
    pub exo: ExoDigests,
    pub capacity: Capacity,
    /// What the scorer needs, all in seconds from the episode start.
    pub spec: EpisodeSpec,
}

/// Facts about an episode the success scorer reads. Exogenous: no outcome is in here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodeSpec {
    pub gap_min: i64,
    pub gap_start_s: i64,
    pub return_s: i64,
    pub return_end_s: i64,
    pub horizon_s: i64,
    pub success_floor_ppm: i64,
    /// Offered island jobs (job 42 and the background), by ID.
    pub offered_jobs: Vec<u64>,
    pub job42: u64,
    pub affected_worker: u32,
    pub island: Vec<u32>,
    pub stations: Vec<u32>,
    /// Operations windows (E-G, every one carries the return plan), seconds.
    pub ops_windows_s: Vec<(i64, i64)>,
    /// Command IDs ground was scheduled to queue (none of them is a human action).
    pub scheduled_commands: Vec<u64>,
}

fn secs_ms(ms: i64) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

/// Windows `[s, e)` in seconds every `every` minutes from `first` while the start is before
/// `until` (minutes), minus those starting in the gap.
fn passes(
    first_min: i64,
    every_min: i64,
    until_min: i64,
    len_s: i64,
    gap: (i64, i64),
) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    let mut m = first_min;
    while m < until_min {
        let s = m * 60;
        let e = s + len_s;
        if !(s < gap.1 && e > gap.0) {
            out.push((s, e));
        }
        m += every_min;
    }
    out
}

fn windows_toml(w: &[(i64, i64)]) -> String {
    w.iter()
        .map(|(s, e)| format!("[{s}, {e}]"))
        .collect::<Vec<_>>()
        .join(", ")
}

struct JobOut {
    holder: &'static str,
    id: u64,
    release: i64,
    deadline: i64,
    input: i64,
    result: i64,
    work_ppm: i64,
}

/// Intermediate representation shared between [`generate`] (TOML text path) and
/// [`generate_direct`] (direct `Scenario` + streaming JSON digest path).
struct DrawnIncident {
    family: String,
    name: String,
    parent: Parent,
    cell: Cell,
    cap: Capacity,
    ret: i64,
    horizon: i64,
    inc: i64,
    de_open: i64,
    ef_open: i64,
    rate: i64,
    rate_ed: i64,
    rate_de: i64,
    rate_ef: i64,
    rate_fe: i64,
    svc_d_ms: i64,
    svc_e_ms: i64,
    svc_f_ms: i64,
    eg: Vec<(i64, i64)>,
    dg: Vec<(i64, i64)>,
    fg: Vec<(i64, i64)>,
    jobs: Vec<JobOut>,
    fc: Vec<(&'static str, i64, i64)>,
    policy_fallback: String,
    policy_delay_s: f64,
    spec: EpisodeSpec,
}

#[derive(Serialize)]
#[serde(untagged)]
enum NumJson {
    Int(i64),
    Float(f64),
}

/// Matches how `format!("{x}")` for `f64` parses back as TOML (`Value::Integer` when whole,
/// `Value::Float` otherwise).
fn num_from_display_f64(x: f64) -> NumJson {
    if x.is_finite() && x.fract() == 0.0 && x >= i64::MIN as f64 && x <= i64::MAX as f64 {
        NumJson::Int(x as i64)
    } else {
        NumJson::Float(x)
    }
}

fn incident_policy_digest(default: &str, fallback: &str, delay_s: f64) -> Digest {
    #[derive(Serialize)]
    struct PolicyJson<'a> {
        cost_mw: i64,
        default: &'a str,
        delay_s: NumJson,
        fallback: &'a str,
        version: i64,
    }
    json_digest(&PolicyJson {
        cost_mw: 0,
        default,
        delay_s: num_from_display_f64(delay_s),
        fallback,
        version: 1,
    })
}

fn draw_incident(
    fam: &IncidentFamily,
    parent: &Parent,
    cell: &Cell,
) -> Result<DrawnIncident, Rejected> {
    let reject = |reason: String| Rejected { reason };
    let t = &fam.timeline;
    let w = &fam.workload;
    if !t.gaps_min.contains(&cell.gap_min) {
        return Err(reject(format!("gap {} is not a tested gap", cell.gap_min)));
    }
    if !fam.relays().contains(&cell.relay) {
        return Err(reject(format!(
            "family {} has no relay regime {}",
            fam.family.name,
            cell.relay.name()
        )));
    }
    let ret = t.return_min * 60;
    let horizon = (t.return_min + t.follow_up_min) * 60;
    let gap = (ret - cell.gap_min * 60, ret);
    let inc = t.incident_min * 60;
    let at = |rel_min: i64| inc + rel_min * 60;
    let cap = fam.capacity(cell.relay);
    let rate = cap.rate_bps;
    let ret_end = ret + t.contact_s;

    // ----- contacts ------------------------------------------------------------------------
    // E-G: ordinary passes before the return, the return itself, and follow-up passes.
    let mut eg = passes(0, t.pass_every_min, t.return_min, t.contact_s, gap);
    eg.push((ret, ret_end));
    eg.extend(passes(
        t.return_min + t.pass_every_min,
        t.pass_every_min,
        t.return_min + t.follow_up_min,
        t.contact_s,
        (0, 0),
    ));
    let dg = passes(
        t.d_pass_offset_min,
        t.pass_every_min,
        t.d_pass_until_min,
        t.direct_pass_s,
        gap,
    );
    let fg = passes(
        t.f_pass_offset_min,
        t.pass_every_min,
        t.f_pass_until_min,
        t.direct_pass_s,
        gap,
    );
    // The island links open at the fixture's relative minutes 15 (D) and 25 (F).
    let de_open = at(15);
    let ef_open = at(25);
    if de_open <= t.d_pass_until_min * 60 || ef_open <= t.f_pass_until_min * 60 {
        return Err(reject(
            "D's and F's direct passes must end before they link to E".into(),
        ));
    }
    let xrate = |dir: &str| -> i64 {
        let ppm = parent.transfer_ppm[dir];
        ((ISL_RATE as i128 * 1_000_000) / ppm as i128) as i64
    };
    let svc_ms = |role: &str| -> i64 {
        (REFERENCE_SERVICE_S * 1000 * parent.service_ppm[role] + 500_000) / 1_000_000
    };

    // ----- jobs ----------------------------------------------------------------------------
    let mut jobs = vec![JobOut {
        holder: "E",
        id: JOB42,
        release: inc,
        deadline: ret + 30,
        input: JOB42_INPUT,
        result: JOB42_RESULT,
        work_ppm: 1_000_000,
    }];
    let mut id = w.first_id;
    let mut k = 0i64;
    let mut m = 0i64;
    while m <= w.last_release_min {
        for j in 0..w.jobs_per_release {
            // D and F alternate; with three per release the third goes to the one that took
            // fewer so far.
            let holder = if (k + j) % 2 == 0 { "D" } else { "F" };
            let release = m * 60;
            let deadline = match cell.mode {
                DeadlineMode::Fixed => release + w.fixed_deadline_min * 60,
                DeadlineMode::NextReturn => ret_end,
            };
            jobs.push(JobOut {
                holder,
                id,
                release,
                deadline,
                input: w.input_bytes,
                result: w.result_bytes,
                work_ppm: w.work_ppm,
            });
            id += 1;
        }
        k += 1;
        m += w.release_every_min;
    }
    let offered_jobs: Vec<u64> = jobs.iter().map(|j| j.id).collect();

    // Forecasts: E's return (with the parent's error) and follow-ups; D's and F's own passes.
    let fopen = ret + parent.forecast_error_min * 60;
    let mut fc: Vec<(&'static str, i64, i64)> = vec![("E", fopen, fopen + t.contact_s)];
    for f in &t.follow_up_forecasts_min {
        fc.push(("E", f * 60, f * 60 + t.contact_s));
    }
    for (s0, e0) in &dg {
        fc.push(("D", *s0, *e0));
    }
    for (s0, e0) in &fg {
        fc.push(("F", *s0, *e0));
    }

    let name = format!(
        "{}/{}/{}/{}/g{}/{}",
        fam.family.name,
        cell.relay.name(),
        cell.mode.name(),
        parent.hidden.name(),
        cell.gap_min,
        parent.seed
    );
    let spec = EpisodeSpec {
        gap_min: cell.gap_min,
        gap_start_s: gap.0,
        return_s: ret,
        return_end_s: ret_end,
        horizon_s: horizon,
        success_floor_ppm: fam.family.success_floor_ppm,
        offered_jobs,
        job42: JOB42,
        affected_worker: E_ASSET,
        island: vec![D_ASSET, E_ASSET, F_ASSET],
        stations: vec![G_ASSET],
        ops_windows_s: eg.clone(),
        scheduled_commands: vec![1],
    };
    Ok(DrawnIncident {
        family: fam.family.name.clone(),
        name,
        parent: parent.clone(),
        cell: *cell,
        cap,
        ret,
        horizon,
        inc,
        de_open,
        ef_open,
        rate,
        rate_ed: xrate("E>D"),
        rate_de: xrate("D>E"),
        rate_ef: xrate("E>F"),
        rate_fe: xrate("F>E"),
        svc_d_ms: svc_ms("D"),
        svc_e_ms: svc_ms("E"),
        svc_f_ms: svc_ms("F"),
        eg,
        dg,
        fg,
        jobs,
        fc,
        policy_fallback: fam.policy.fallback.clone(),
        policy_delay_s: fam.policy.delay_s,
        spec,
    })
}

impl DrawnIncident {
    fn at(&self, rel_min: i64) -> i64 {
        self.inc + rel_min * 60
    }

    fn build_scenario(&self) -> Result<Scenario, String> {
        let f = fleet("mixed")?;
        let mut sc = Scenario::new(&self.name, Time::secs(self.horizon));
        let role_asset = |r: &str| match r {
            "D" => AssetId(D_ASSET),
            "E" => AssetId(E_ASSET),
            "F" => AssetId(F_ASSET),
            "G" => AssetId(G_ASSET),
            _ => unreachable!("incident roles are D, E, F, G"),
        };

        for (role, asset_u32, workers, gen, svc_ms) in [
            ("D", D_ASSET, 2u8, 1u32, self.svc_d_ms),
            ("E", E_ASSET, 1u8, 17u32, self.svc_e_ms),
            ("F", F_ASSET, 2u8, 1u32, self.svc_f_ms),
        ] {
            let s = f
                .sample(asset_u32)
                .map_err(|e| format!("role `{role}`: {e}"))?;
            if s.kind != "compute" {
                return Err(format!(
                    "role `{role}` is compute but fleet asset {asset_u32} is {}",
                    s.kind
                ));
            }
            let hardware = crate::hardware_of(&s);
            sc.nodes.push(NodeSpec {
                asset: AssetId(asset_u32),
                role: role.to_string(),
                kind: NodeKind::Compute,
                hardware,
                workers,
                service: service_of_ms(svc_ms)?,
                buffer_slots: 1,
                storage_bytes: 100_000_000_000,
                terminals: 4,
                mode: Mode::Nominal,
                config_gen: gen,
            });
        }
        sc.nodes.push(NodeSpec {
            asset: AssetId(G_ASSET),
            role: "G".to_string(),
            kind: NodeKind::Ground,
            hardware: Hardware::default(),
            workers: 0,
            service: ServiceRate::secs_per_job(1),
            buffer_slots: 0,
            storage_bytes: 100_000_000_000,
            terminals: 8,
            mode: Mode::Nominal,
            config_gen: 1,
        });

        let ops_spec = OpsSpec {
            protect: ProtectSpec {
                detect_after: Dur::ZERO,
                limited_ppm: 500_000,
                settle: Dur::secs(1380),
                measurements: 2,
                interval: Dur::secs(30),
                self_test: Dur::secs(60),
                dwell: Dur::secs(300),
                timeout: Dur::secs(3600),
                retries: 1,
                retry_after: Dur::secs(300),
                monitor: Dur::secs(600),
                ..ProtectSpec::default()
            },
            commands: vec![CommandSpec {
                id: 1,
                station: AssetId(G_ASSET),
                target: AssetId(E_ASSET),
                queue_at: Time::secs(self.at(115)),
                valid_until: Time::secs(self.at(130)),
                requires_gen: Some(17),
                action: CommandAction::ReturnToFullLoad,
                authority: Authority::Operator,
            }],
            operator: OperatorSpec {
                stale_after: Dur::secs(3600),
                last_reports: vec![ProvisionedReport {
                    node: AssetId(E_ASSET),
                    station: AssetId(G_ASSET),
                    sampled: Time::secs(-600),
                    config_gen: 17,
                    mode: Mode::Nominal,
                }],
            },
            return_plans: vec![ReturnPlan {
                node: AssetId(E_ASSET),
                station: AssetId(G_ASSET),
                slots: vec![
                    PlanSlot {
                        purpose: SlotUse::Command,
                        from: Dur::secs(0),
                        to: Dur::secs(2),
                    },
                    PlanSlot {
                        purpose: SlotUse::Health,
                        from: Dur::secs(2),
                        to: Dur::secs(6),
                    },
                    PlanSlot {
                        purpose: SlotUse::Result,
                        from: Dur::secs(6),
                        to: Dur::secs(26),
                    },
                    PlanSlot {
                        purpose: SlotUse::Incident,
                        from: Dur::secs(26),
                        to: Dur::secs(30),
                    },
                ],
            }],
        };

        let mut contacts = ScriptedContacts::default();
        let mut add_link = |a: AssetId,
                            b: AssetId,
                            rate_ab: u64,
                            rate_ba: u64,
                            windows: &[(i64, i64)],
                            mut slots: Vec<Slot>| {
            let ab = DirSpec {
                rate: rate_ab,
                delay: Dur::ZERO,
                control_airtime: Some(Dur::ZERO),
            };
            let ba = DirSpec {
                rate: rate_ba,
                ..ab
            };
            sc.links.push(LinkSpec {
                a,
                b,
                ab,
                ba,
                acquisition: Dur::ZERO,
            });
            slots.extend(crate::ops::plan_slots(&ops_spec, a, b));
            contacts.add(
                a,
                b,
                windows
                    .iter()
                    .map(|&(s, e)| ContactWindow {
                        slots: slots.clone(),
                        ..ContactWindow::new(Time::secs(s), Time::secs(e))
                    })
                    .collect(),
            );
        };
        let de_to = self.horizon - self.de_open;
        if de_to <= 660 {
            return Err("a link slot ends before it starts".into());
        }
        // Rates and sizes are unsigned in a scenario: the text path refuses a negative one
        // when it reads the manifest, so the direct path refuses it too (and then reports the
        // text path's reason) rather than wrapping it.
        let unsigned = |x: i64| u64::try_from(x).map_err(|_| format!("{x} is negative"));
        let (rate, rate_ed, rate_de, rate_ef, rate_fe) = (
            unsigned(self.rate)?,
            unsigned(self.rate_ed)?,
            unsigned(self.rate_de)?,
            unsigned(self.rate_ef)?,
            unsigned(self.rate_fe)?,
        );
        add_link(
            AssetId(E_ASSET),
            AssetId(D_ASSET),
            rate_ed,
            rate_de,
            &[(self.de_open, self.horizon)],
            vec![
                Slot {
                    from: Dur::secs(0),
                    to: Dur::secs(300),
                    dir: SlotDir::Both,
                    class: None,
                },
                Slot {
                    from: Dur::secs(300),
                    to: Dur::secs(660),
                    dir: SlotDir::Forward,
                    class: None,
                },
                Slot {
                    from: Dur::secs(660),
                    to: Dur::secs(de_to),
                    dir: SlotDir::Both,
                    class: None,
                },
            ],
        );
        add_link(
            AssetId(E_ASSET),
            AssetId(F_ASSET),
            rate_ef,
            rate_fe,
            &[(self.ef_open, self.horizon)],
            Vec::new(),
        );
        add_link(
            AssetId(E_ASSET),
            AssetId(G_ASSET),
            rate,
            rate,
            &self.eg,
            Vec::new(),
        );
        if !self.dg.is_empty() {
            add_link(
                AssetId(D_ASSET),
                AssetId(G_ASSET),
                rate,
                rate,
                &self.dg,
                Vec::new(),
            );
        }
        if !self.fg.is_empty() {
            add_link(
                AssetId(F_ASSET),
                AssetId(G_ASSET),
                rate,
                rate,
                &self.fg,
                Vec::new(),
            );
        }
        sc.contacts = contacts;

        sc.jobs.reserve(self.jobs.len());
        for j in &self.jobs {
            sc.jobs.push(JobSpec {
                id: JobId(j.id),
                input_bytes: unsigned(j.input)?,
                result_bytes: unsigned(j.result)?,
                work: ((j.work_ppm as f64 / 1e6) * REFERENCE_JOB_WORK as f64).round() as u64,
                release: Time::secs(j.release),
                deadline: Time::secs(j.deadline),
                value: 1,
                holder: role_asset(j.holder),
                model_version: 1,
            });
        }

        sc.forecasts.reserve(self.fc.len());
        for &(node, a, b) in &self.fc {
            sc.forecasts.push(ForecastSpec {
                node: role_asset(node),
                station: AssetId(G_ASSET),
                issued: Time::ZERO,
                opens: Time::secs(a),
                closes: Time::secs(b),
                rate,
            });
        }

        let d = ProtocolParams::default();
        sc.protocol = ProtocolParams {
            control_bytes: 64,
            advert_ttl: Dur::secs(7200),
            advert_refresh: Dur::ZERO,
            receipt_timeout: Dur::secs(300),
            query_timeout: Dur::secs(1500),
            lease: 2,
            resume: true,
            retry_margin: Dur::secs(60),
            history: d.history,
        };
        sc.treatments = Treatments {
            power: Constraint::Unconstrained,
            thermal: Constraint::Unconstrained,
        };

        let mut private = Private::default();
        private.faults.push(FaultSpec {
            at: Time::secs(self.at(12)),
            node: AssetId(E_ASSET),
            effect: FaultEffect::Stall { persistent: false },
        });
        match self.parent.hidden {
            Hidden::Receipt => private.injections.push(Injection {
                sender: AssetId(D_ASSET),
                ident: MsgIdent {
                    kind: MsgKind::Receipt,
                    to: AssetId(E_ASSET),
                    job: Some(JobId(JOB42)),
                    attempt: Some((AssetId(E_ASSET), 2)),
                    nth: 0,
                    custody: None,
                },
                effect: InjectionEffect::Drop,
                probability_ppm: PPM,
            }),
            Hidden::Lost => private.injections.push(Injection {
                sender: AssetId(E_ASSET),
                ident: MsgIdent {
                    kind: MsgKind::Input,
                    to: AssetId(D_ASSET),
                    job: Some(JobId(JOB42)),
                    attempt: Some((AssetId(E_ASSET), 2)),
                    nth: 0,
                    custody: None,
                },
                effect: InjectionEffect::Drop,
                probability_ppm: PPM,
            }),
            Hidden::Late => {
                private.injections.push(Injection {
                    sender: AssetId(E_ASSET),
                    ident: MsgIdent {
                        kind: MsgKind::Input,
                        to: AssetId(D_ASSET),
                        job: Some(JobId(JOB42)),
                        attempt: Some((AssetId(E_ASSET), 2)),
                        nth: 0,
                        custody: None,
                    },
                    effect: InjectionEffect::Drop,
                    probability_ppm: PPM,
                });
                private.injections.push(Injection {
                    sender: AssetId(D_ASSET),
                    ident: MsgIdent {
                        kind: MsgKind::Reply,
                        to: AssetId(E_ASSET),
                        job: Some(JobId(JOB42)),
                        attempt: Some((AssetId(E_ASSET), 2)),
                        nth: 0,
                        custody: None,
                    },
                    effect: InjectionEffect::Delay(Dur::secs(1440)),
                    probability_ppm: PPM,
                });
            }
        }
        sc.private = private;
        sc.ops = ops_spec;
        sc.scoring = Scoring {
            cut_start: Time::ZERO,
            cut_end: Time::secs(self.ret),
            island: vec![AssetId(D_ASSET), AssetId(E_ASSET), AssetId(F_ASSET)],
        };
        let delay = match num_from_display_f64(self.policy_delay_s) {
            NumJson::Int(i) => Dur::secs(i),
            NumJson::Float(x) => Dur((x * 1e6).round() as i64),
        };
        sc.decision = DecisionProfile {
            delay,
            timeout: None,
            cost_mw: 0,
            fallback: Fallback::parse(&self.policy_fallback).ok_or_else(|| {
                format!(
                    "fallback `{}` is not defer or run_local",
                    self.policy_fallback
                )
            })?,
        };
        let dl = Limits::default();
        sc.limits = Limits {
            round_ceiling: 4096,
            cycle_check_after: 64,
            stabilize_passes: dl.stabilize_passes,
        };
        sc.validate()?;
        Ok(sc)
    }

    fn build_digests(&self, policy: &str) -> Digests {
        // Every struct below declares its fields in strict ASCII alphabetical order, matching
        // `toml::Table` (`BTreeMap`) serialization so `json_digest` produces the exact same
        // BLAKE3 digest as `Manifest::digests()`.
        #[derive(Serialize)]
        struct ForecastJson<'a> {
            closes_s: i64,
            node: &'a str,
            opens_s: i64,
            rate: i64,
            station: &'static str,
        }
        #[derive(Serialize)]
        struct JobJson<'a> {
            deadline_s: i64,
            first_id: u64,
            holder: &'a str,
            input_bytes: i64,
            release_s: i64,
            result_bytes: i64,
            value: i64,
            work: NumJson,
        }
        #[derive(Serialize)]
        struct SlotJson {
            dir: &'static str,
            from_s: i64,
            to_s: i64,
        }
        #[derive(Serialize)]
        struct LinkJson<'a> {
            a: &'static str,
            b: &'static str,
            control_airtime_s: i64,
            rate: i64,
            #[serde(skip_serializing_if = "Option::is_none")]
            rate_ba: Option<i64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            slots: Option<[SlotJson; 3]>,
            windows: &'a [(i64, i64)],
        }
        #[derive(Serialize)]
        struct CommandJson {
            action: &'static str,
            authority: &'static str,
            id: i64,
            queue_at_s: i64,
            requires_gen: i64,
            station: &'static str,
            target: &'static str,
            valid_until_s: i64,
        }
        #[derive(Serialize)]
        struct LastReportJson {
            config_gen: i64,
            mode: &'static str,
            node: &'static str,
            sampled_s: i64,
            station: &'static str,
        }
        #[derive(Serialize)]
        struct OperatorJson {
            last_reports: [LastReportJson; 1],
            stale_after_s: i64,
        }
        #[derive(Serialize)]
        struct ProtectJson {
            detect_after_s: i64,
            dwell_s: i64,
            interval_s: i64,
            limited_ppm: i64,
            measurements: i64,
            monitor_s: i64,
            retries: i64,
            retry_after_s: i64,
            self_test_s: i64,
            settle_s: i64,
            timeout_s: i64,
        }
        #[derive(Serialize)]
        struct PlanSlotJson {
            from_s: i64,
            to_s: i64,
            #[serde(rename = "use")]
            purpose: &'static str,
        }
        #[derive(Serialize)]
        struct ReturnPlanJson {
            node: &'static str,
            slots: [PlanSlotJson; 4],
            station: &'static str,
        }
        #[derive(Serialize)]
        struct OpsJson {
            commands: [CommandJson; 1],
            operator: OperatorJson,
            protect: ProtectJson,
            return_plans: [ReturnPlanJson; 1],
        }
        #[derive(Serialize)]
        struct FaultJson {
            at_s: i64,
            node: &'static str,
            stall: &'static str,
        }
        #[derive(Serialize)]
        struct InjJson {
            attempt_issuer: &'static str,
            attempt_ordinal: i64,
            #[serde(skip_serializing_if = "Option::is_none")]
            delay_s: Option<i64>,
            effect: &'static str,
            job: i64,
            kind: &'static str,
            sender: &'static str,
            to: &'static str,
        }
        #[derive(Serialize)]
        struct PrivateJson {
            faults: [FaultJson; 1],
            injections: Vec<InjJson>,
        }
        #[derive(Serialize)]
        struct ProtocolJson {
            advert_refresh_s: i64,
            advert_ttl_s: i64,
            control_bytes: i64,
            lease: i64,
            query_timeout_s: i64,
            receipt_timeout_s: i64,
            resume: bool,
            retry_margin_s: i64,
        }
        #[derive(Serialize)]
        struct ScoringJson {
            cut_s: [i64; 2],
            island: [&'static str; 3],
        }
        #[derive(Serialize)]
        struct TreatmentsJson {
            power: &'static str,
            thermal: &'static str,
        }
        #[derive(Serialize)]
        struct ScenarioJson<'a> {
            forecasts: Vec<ForecastJson<'a>>,
            horizon_s: i64,
            jobs: Vec<JobJson<'a>>,
            links: Vec<LinkJson<'a>>,
            name: &'a str,
            ops: OpsJson,
            private: PrivateJson,
            protocol: ProtocolJson,
            scoring: ScoringJson,
            treatments: TreatmentsJson,
            version: i64,
        }

        let ed_win = [(self.de_open, self.horizon)];
        let ef_win = [(self.ef_open, self.horizon)];
        let mut links = Vec::with_capacity(5);
        links.push(LinkJson {
            a: "E",
            b: "D",
            control_airtime_s: 0,
            rate: self.rate_ed,
            rate_ba: Some(self.rate_de),
            slots: Some([
                SlotJson {
                    dir: "both",
                    from_s: 0,
                    to_s: 300,
                },
                SlotJson {
                    dir: "forward",
                    from_s: 300,
                    to_s: 660,
                },
                SlotJson {
                    dir: "both",
                    from_s: 660,
                    to_s: self.horizon - self.de_open,
                },
            ]),
            windows: &ed_win,
        });
        links.push(LinkJson {
            a: "E",
            b: "F",
            control_airtime_s: 0,
            rate: self.rate_ef,
            rate_ba: Some(self.rate_fe),
            slots: None,
            windows: &ef_win,
        });
        links.push(LinkJson {
            a: "E",
            b: "G",
            control_airtime_s: 0,
            rate: self.rate,
            rate_ba: None,
            slots: None,
            windows: &self.eg,
        });
        if !self.dg.is_empty() {
            links.push(LinkJson {
                a: "D",
                b: "G",
                control_airtime_s: 0,
                rate: self.rate,
                rate_ba: None,
                slots: None,
                windows: &self.dg,
            });
        }
        if !self.fg.is_empty() {
            links.push(LinkJson {
                a: "F",
                b: "G",
                control_airtime_s: 0,
                rate: self.rate,
                rate_ba: None,
                slots: None,
                windows: &self.fg,
            });
        }

        let injections = match self.parent.hidden {
            Hidden::Receipt => vec![InjJson {
                attempt_issuer: "E",
                attempt_ordinal: 2,
                delay_s: None,
                effect: "drop",
                job: 42,
                kind: "receipt",
                sender: "D",
                to: "E",
            }],
            Hidden::Lost => vec![InjJson {
                attempt_issuer: "E",
                attempt_ordinal: 2,
                delay_s: None,
                effect: "drop",
                job: 42,
                kind: "input",
                sender: "E",
                to: "D",
            }],
            Hidden::Late => vec![
                InjJson {
                    attempt_issuer: "E",
                    attempt_ordinal: 2,
                    delay_s: None,
                    effect: "drop",
                    job: 42,
                    kind: "input",
                    sender: "E",
                    to: "D",
                },
                InjJson {
                    attempt_issuer: "E",
                    attempt_ordinal: 2,
                    delay_s: Some(1440),
                    effect: "delay",
                    job: 42,
                    kind: "reply",
                    sender: "D",
                    to: "E",
                },
            ],
        };

        let scenario = json_digest(&ScenarioJson {
            forecasts: self
                .fc
                .iter()
                .map(|&(node, opens_s, closes_s)| ForecastJson {
                    closes_s,
                    node,
                    opens_s,
                    rate: self.rate,
                    station: "G",
                })
                .collect(),
            horizon_s: self.horizon,
            jobs: self
                .jobs
                .iter()
                .map(|j| JobJson {
                    deadline_s: j.deadline,
                    first_id: j.id,
                    holder: j.holder,
                    input_bytes: j.input,
                    release_s: j.release,
                    result_bytes: j.result,
                    value: 1,
                    work: num_from_display_f64(j.work_ppm as f64 / 1e6),
                })
                .collect(),
            links,
            name: &self.name,
            ops: OpsJson {
                commands: [CommandJson {
                    action: "return_to_full_load",
                    authority: "operator",
                    id: 1,
                    queue_at_s: self.at(115),
                    requires_gen: 17,
                    station: "G",
                    target: "E",
                    valid_until_s: self.at(130),
                }],
                operator: OperatorJson {
                    last_reports: [LastReportJson {
                        config_gen: 17,
                        mode: "nominal",
                        node: "E",
                        sampled_s: -600,
                        station: "G",
                    }],
                    stale_after_s: 3600,
                },
                protect: ProtectJson {
                    detect_after_s: 0,
                    dwell_s: 300,
                    interval_s: 30,
                    limited_ppm: 500_000,
                    measurements: 2,
                    monitor_s: 600,
                    retries: 1,
                    retry_after_s: 300,
                    self_test_s: 60,
                    settle_s: 1380,
                    timeout_s: 3600,
                },
                return_plans: [ReturnPlanJson {
                    node: "E",
                    slots: [
                        PlanSlotJson {
                            from_s: 0,
                            to_s: 2,
                            purpose: "command",
                        },
                        PlanSlotJson {
                            from_s: 2,
                            to_s: 6,
                            purpose: "health",
                        },
                        PlanSlotJson {
                            from_s: 6,
                            to_s: 26,
                            purpose: "result",
                        },
                        PlanSlotJson {
                            from_s: 26,
                            to_s: 30,
                            purpose: "incident",
                        },
                    ],
                    station: "G",
                }],
            },
            private: PrivateJson {
                faults: [FaultJson {
                    at_s: self.at(12),
                    node: "E",
                    stall: "transient",
                }],
                injections,
            },
            protocol: ProtocolJson {
                advert_refresh_s: 0,
                advert_ttl_s: 7200,
                control_bytes: 64,
                lease: 2,
                query_timeout_s: 1500,
                receipt_timeout_s: 300,
                resume: true,
                retry_margin_s: 60,
            },
            scoring: ScoringJson {
                cut_s: [0, self.ret],
                island: ["D", "E", "F"],
            },
            treatments: TreatmentsJson {
                power: "unconstrained",
                thermal: "unconstrained",
            },
            version: 1,
        });

        #[derive(Serialize)]
        #[serde(untagged)]
        enum PopRoleJson {
            Compute {
                asset: u32,
                buffer_slots: i64,
                config_gen: i64,
                kind: &'static str,
                role: &'static str,
                seconds_per_job: f64,
                workers: i64,
            },
            Ground {
                asset: u32,
                kind: &'static str,
                role: &'static str,
                terminals: i64,
            },
        }
        #[derive(Serialize)]
        struct PopulationJson {
            fleet: &'static str,
            roles: [PopRoleJson; 4],
            version: i64,
        }
        let population = json_digest(&PopulationJson {
            fleet: "../experiments/fleet/mixed.toml",
            roles: [
                PopRoleJson::Compute {
                    asset: D_ASSET,
                    buffer_slots: 1,
                    config_gen: 1,
                    kind: "compute",
                    role: "D",
                    seconds_per_job: self.svc_d_ms as f64 / 1000.0,
                    workers: 2,
                },
                PopRoleJson::Compute {
                    asset: E_ASSET,
                    buffer_slots: 1,
                    config_gen: 17,
                    kind: "compute",
                    role: "E",
                    seconds_per_job: self.svc_e_ms as f64 / 1000.0,
                    workers: 1,
                },
                PopRoleJson::Compute {
                    asset: F_ASSET,
                    buffer_slots: 1,
                    config_gen: 1,
                    kind: "compute",
                    role: "F",
                    seconds_per_job: self.svc_f_ms as f64 / 1000.0,
                    workers: 2,
                },
                PopRoleJson::Ground {
                    asset: G_ASSET,
                    kind: "ground",
                    role: "G",
                    terminals: 8,
                },
            ],
            version: 1,
        });

        let fidelity = fidelity_digest();
        let pol = incident_policy_digest(policy, &self.policy_fallback, self.policy_delay_s);
        let capture = capture_digest();
        let physics = physics_digest(scenario, population, fidelity, pol);
        Digests {
            scenario,
            population,
            fidelity,
            policy: pol,
            capture,
            physics,
        }
    }

    fn to_toml_text(&self, policy: &str) -> String {
        let mut s = String::new();
        let o = &mut s;
        let wr = |o: &mut String, x: String| o.push_str(&x);
        wr(
            o,
            format!(
                "[scenario]\nversion = 1\nname = \"{}\"\nhorizon_s = {}\n\n",
                self.name, self.horizon
            ),
        );
        wr(
            o,
            "[scenario.treatments]\npower = \"unconstrained\"\nthermal = \"unconstrained\"\n\n"
                .into(),
        );
        wr(
            o,
            "[scenario.protocol]\ncontrol_bytes = 64\nadvert_ttl_s = 7200\nadvert_refresh_s = 0\nreceipt_timeout_s = 300\nquery_timeout_s = 1500\nlease = 2\nresume = true\nretry_margin_s = 60\n\n".into(),
        );
        // Island links, in the fixture's order (E's aliases: D = 0, F = 1).
        wr(
            o,
            format!(
                "[[scenario.links]]\na = \"E\"\nb = \"D\"\nrate = {}\nrate_ba = {}\ncontrol_airtime_s = 0\nwindows = [[{}, {}]]\nslots = [\n    {{ from_s = 0, to_s = 300, dir = \"both\" }},\n    {{ from_s = 300, to_s = 660, dir = \"forward\" }},\n    {{ from_s = 660, to_s = {}, dir = \"both\" }},\n]\n\n",
                self.rate_ed,
                self.rate_de,
                self.de_open,
                self.horizon,
                self.horizon - self.de_open
            ),
        );
        wr(
            o,
            format!(
                "[[scenario.links]]\na = \"E\"\nb = \"F\"\nrate = {}\nrate_ba = {}\ncontrol_airtime_s = 0\nwindows = [[{}, {}]]\n\n",
                self.rate_ef, self.rate_fe, self.ef_open, self.horizon
            ),
        );
        wr(
            o,
            format!(
                "[[scenario.links]]\na = \"E\"\nb = \"G\"\nrate = {}\ncontrol_airtime_s = 0\nwindows = [{}]\n\n",
                self.rate,
                windows_toml(&self.eg)
            ),
        );
        for (role, ws) in [("D", &self.dg), ("F", &self.fg)] {
            if ws.is_empty() {
                continue;
            }
            wr(
                o,
                format!(
                    "[[scenario.links]]\na = \"{role}\"\nb = \"G\"\nrate = {}\ncontrol_airtime_s = 0\nwindows = [{}]\n\n",
                    self.rate,
                    windows_toml(ws)
                ),
            );
        }
        for j in &self.jobs {
            wr(
                o,
                format!(
                    "[[scenario.jobs]]\nholder = \"{}\"\nfirst_id = {}\nrelease_s = {}\ndeadline_s = {}\ninput_bytes = {}\nresult_bytes = {}\nwork = {}\nvalue = 1\n\n",
                    j.holder,
                    j.id,
                    j.release,
                    j.deadline,
                    j.input,
                    j.result,
                    j.work_ppm as f64 / 1e6
                ),
            );
        }
        for &(node, a, b) in &self.fc {
            wr(
                o,
                format!(
                    "[[scenario.forecasts]]\nnode = \"{node}\"\nstation = \"G\"\nopens_s = {a}\ncloses_s = {b}\nrate = {}\n\n",
                    self.rate
                ),
            );
        }
        // Private: the stall and the hidden cause (the fixture's injections).
        wr(
            o,
            format!(
                "[scenario.private]\n\n[[scenario.private.faults]]\nat_s = {}\nnode = \"E\"\nstall = \"transient\"\n\n",
                self.at(12)
            ),
        );
        match self.parent.hidden {
            Hidden::Receipt => wr(
                o,
                "[[scenario.private.injections]]\nsender = \"D\"\nto = \"E\"\nkind = \"receipt\"\njob = 42\nattempt_issuer = \"E\"\nattempt_ordinal = 2\neffect = \"drop\"\n\n".into(),
            ),
            Hidden::Lost => wr(
                o,
                "[[scenario.private.injections]]\nsender = \"E\"\nto = \"D\"\nkind = \"input\"\njob = 42\nattempt_issuer = \"E\"\nattempt_ordinal = 2\neffect = \"drop\"\n\n".into(),
            ),
            Hidden::Late => wr(
                o,
                "[[scenario.private.injections]]\nsender = \"E\"\nto = \"D\"\nkind = \"input\"\njob = 42\nattempt_issuer = \"E\"\nattempt_ordinal = 2\neffect = \"drop\"\n\n[[scenario.private.injections]]\nsender = \"D\"\nto = \"E\"\nkind = \"reply\"\njob = 42\nattempt_issuer = \"E\"\nattempt_ordinal = 2\neffect = \"delay\"\ndelay_s = 1440\n\n".into(),
            ),
        }
        wr(
            o,
            format!(
                "[scenario.scoring]\ncut_s = [0, {}]\nisland = [\"D\", \"E\", \"F\"]\n\n",
                self.ret
            ),
        );
        // Operations: the fixture's block with times moved by the incident offset.
        wr(
            o,
            "[scenario.ops.protect]\ndetect_after_s = 0\nlimited_ppm = 500000\nsettle_s = 1380\nmeasurements = 2\ninterval_s = 30\nself_test_s = 60\ndwell_s = 300\ntimeout_s = 3600\nretries = 1\nretry_after_s = 300\nmonitor_s = 600\n\n".into(),
        );
        wr(
            o,
            "[scenario.ops.operator]\nstale_after_s = 3600\nlast_reports = [\n    { node = \"E\", station = \"G\", sampled_s = -600, config_gen = 17, mode = \"nominal\" },\n]\n\n".into(),
        );
        wr(
            o,
            format!(
                "[[scenario.ops.commands]]\nid = 1\nstation = \"G\"\ntarget = \"E\"\nqueue_at_s = {}\nvalid_until_s = {}\nrequires_gen = 17\naction = \"return_to_full_load\"\nauthority = \"operator\"\n\n",
                self.at(115),
                self.at(130)
            ),
        );
        wr(
            o,
            "[[scenario.ops.return_plans]]\nnode = \"E\"\nstation = \"G\"\nslots = [\n    { use = \"command\", from_s = 0, to_s = 2 },\n    { use = \"health\", from_s = 2, to_s = 6 },\n    { use = \"result\", from_s = 6, to_s = 26 },\n    { use = \"incident\", from_s = 26, to_s = 30 },\n]\n\n".into(),
        );
        wr(
            o,
            "[population]\nversion = 1\nfleet = \"../experiments/fleet/mixed.toml\"\n\n".into(),
        );
        for (role, asset, workers, gen, svc_ms) in [
            ("D", D_ASSET, 2, 1, self.svc_d_ms),
            ("E", E_ASSET, 1, 17, self.svc_e_ms),
            ("F", F_ASSET, 2, 1, self.svc_f_ms),
        ] {
            wr(
                o,
                format!(
                    "[[population.roles]]\nrole = \"{role}\"\nasset = {asset}\nkind = \"compute\"\nworkers = {workers}\nseconds_per_job = {}\nbuffer_slots = 1\nconfig_gen = {gen}\n\n",
                    secs_ms(svc_ms)
                ),
            );
        }
        wr(
            o,
            format!(
                "[[population.roles]]\nrole = \"G\"\nasset = {G_ASSET}\nkind = \"ground\"\nterminals = 8\n\n"
            ),
        );
        wr(
            o,
            format!(
                "[fidelity]\nversion = 1\ncontacts = \"scripted\"\nround_ceiling = 4096\ncycle_check_after = 64\n\n[policy]\nversion = 1\ndefault = \"{policy}\"\nfallback = \"{}\"\ndelay_s = {}\ncost_mw = 0\n\n[capture]\nversion = 1\nlevel = \"off\"\n",
                self.policy_fallback, self.policy_delay_s
            ),
        );
        let _ = writeln!(o);
        s
    }
}

/// Builds one episode directly without rendering or parsing TOML text.
pub fn generate_direct(
    fam: &IncidentFamily,
    parent: &Parent,
    cell: &Cell,
    policy: &str,
) -> Result<DirectIncidentEpisode, Rejected> {
    let drawn = draw_incident(fam, parent, cell)?;
    // A refusal carries the text path's own reason, exactly as the manifest loader words it.
    let scenario =
        drawn
            .build_scenario()
            .map_err(|e| match generate(fam, parent, cell, policy) {
                Err(r) => r,
                Ok(_) => Rejected {
                    reason: format!("resolve: {e}"),
                },
            })?;
    let digests = drawn.build_digests(policy);
    let exo = exogenous_digests(&scenario);
    let loaded = Loaded {
        scenario,
        policy: PolicySpec {
            default: policy.to_string(),
            roles: BTreeMap::new(),
        },
        capture: Capture::Off,
        digests,
        params: BTreeMap::new(),
        geometry: None,
    };
    Ok(DirectIncidentEpisode {
        family: drawn.family,
        parent: drawn.parent,
        cell: drawn.cell,
        loaded,
        exo,
        capacity: drawn.cap,
        spec: drawn.spec,
        policy_delay_s: drawn.policy_delay_s,
        policy_fallback: drawn.policy_fallback,
    })
}

/// Builds one episode. `policy` names the policy block's default (informational for runs that
/// build their own policies).
pub fn generate(
    fam: &IncidentFamily,
    parent: &Parent,
    cell: &Cell,
    policy: &str,
) -> Result<IncidentEpisode, Rejected> {
    let reject = |reason: String| Rejected { reason };
    let drawn = draw_incident(fam, parent, cell)?;
    let s = drawn.to_toml_text(policy);
    let manifest = manifest_from_text(&s).map_err(|e| reject(format!("manifest: {e}")))?;
    let loaded = manifest
        .resolve()
        .map_err(|e| reject(format!("resolve: {e}")))?;
    let exo = exogenous_digests(&loaded.scenario);
    Ok(IncidentEpisode {
        family: drawn.family,
        parent: drawn.parent,
        cell: drawn.cell,
        manifest,
        loaded,
        exo,
        capacity: drawn.cap,
        spec: drawn.spec,
    })
}

impl IncidentEpisode {
    /// The manifest with another policy name in its policy block.
    pub fn manifest_for(&self, policy: &str) -> Manifest {
        let mut m = self.manifest.clone();
        m.blocks
            .get_mut("policy")
            .and_then(Value::as_table_mut)
            .expect("policy block")
            .insert("default".into(), Value::String(policy.into()));
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fams() -> Vec<IncidentFamily> {
        IncidentFamily::prereg().expect("the prereg-b families load")
    }

    #[test]
    fn the_two_workload_families_load_with_both_relay_regimes() {
        let f = fams();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].workload.jobs_per_release, 1);
        assert_eq!(f[1].workload.jobs_per_release, 3);
        for x in &f {
            assert_eq!(x.relays(), vec![Relay::Reserved, Relay::Shared]);
            assert_eq!(x.timeline.gaps_min, GAPS_MIN.to_vec());
        }
    }

    #[test]
    fn capacity_is_sized_from_the_light_workload() {
        let f = fams();
        let light = f[0].capacity(Relay::Reserved);
        // 24 background results and job 42's, 60 MB each; 125 % of that per contact.
        assert_eq!(light.light_result_bytes, 25 * 60_000_000);
        assert_eq!(light.nominal_bytes_per_contact, 1_875_000_000);
        assert!((light.offered_load_ratio - 0.8).abs() < 1e-12);
        let shared = f[0].capacity(Relay::Shared);
        assert_eq!(shared.available_bytes_per_contact, 1_125_000_000);
        let heavy = f[1].capacity(Relay::Reserved);
        assert_eq!(heavy.light_result_bytes, light.light_result_bytes);
        assert_eq!(heavy.offered_result_bytes, 73 * 60_000_000);
    }

    #[test]
    fn every_cell_of_a_dev_parent_resolves() {
        for fam in fams() {
            for seed in seeds(SeedSet::Dev, 3) {
                let p = fam.parent(seed);
                for relay in Relay::ALL {
                    for cell in Cell::of_relay(relay) {
                        let e = generate(&fam, &p, &cell, "x").unwrap();
                        assert_eq!(
                            e.spec.offered_jobs.len() as i64,
                            1 + 24 * fam.workload.jobs_per_release
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn direct_and_text_incident_paths_match_across_all_dev_parents() {
        for fam in fams() {
            for seed in seeds(SeedSet::Dev, 30) {
                let p = fam.parent(seed);
                for relay in Relay::ALL {
                    for cell in Cell::of_relay(relay) {
                        let text = generate(&fam, &p, &cell, "query_first@edf_pull").unwrap();
                        let direct =
                            generate_direct(&fam, &p, &cell, "query_first@edf_pull").unwrap();
                        assert_eq!(direct.loaded.scenario, text.loaded.scenario);
                        assert_eq!(direct.loaded.digests, text.loaded.digests);
                        assert_eq!(direct.exo, text.exo);
                        assert_eq!(direct.capacity, text.capacity);
                        assert_eq!(direct.spec, text.spec);
                        for pol in [
                            "retry_immediately@edf_pull",
                            "trust@edf_pull",
                            "query_deadline@edf_pull",
                        ] {
                            assert_eq!(
                                direct.digests_for(pol),
                                text.manifest_for(pol).digests(),
                                "{}/{seed}/{cell:?}/{pol}",
                                fam.family.name
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_period_that_is_not_positive_is_refused() {
        let path = crate::families::families_dir().join("prereg-b-light.toml");
        let text = std::fs::read_to_string(path).expect("the light family");
        assert!(IncidentFamily::parse(&text).is_ok());
        for (from, to) in [
            ("pass_every_min = 10", "pass_every_min = 0"),
            ("pass_every_min = 10", "pass_every_min = -10"),
            ("release_every_min = 10", "release_every_min = 0"),
            ("release_every_min = 10", "release_every_min = -10"),
        ] {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            let e = IncidentFamily::parse(&text.replace(from, to)).unwrap_err();
            assert!(e.contains("must be positive"), "{to}: {e}");
        }
    }

    /// Every integer of a family manifest moved to edge values: the direct and the text path
    /// agree on acceptance, on the refusal reason (`oal gaps` reports it) and on the resolved
    /// scenario, digests, capacity and scorer facts. Values stay within twice the shipped
    /// ones, so no count grows the episode beyond twice its size.
    #[test]
    fn direct_and_text_incident_paths_agree_on_edge_manifests_and_refusals() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let path = crate::families::families_dir().join("prereg-b-light.toml");
        let text = std::fs::read_to_string(path).expect("the light family");
        let table: toml::Table = toml::from_str(&text).expect("toml");
        let mut edits: Vec<(String, toml::Table)> = Vec::new();
        let edge = |v: i64| [-1, 0, 1, v / 2, v - 1, v + 1, 2 * v];
        for section in ["timeline", "workload", "capacity", "draws"] {
            for (key, value) in table[section].as_table().expect("section") {
                let mut put = |at: String, new: toml::Value| {
                    let mut t = table.clone();
                    t[section].as_table_mut().expect("section")[key] = new;
                    edits.push((at, t));
                };
                match value {
                    toml::Value::Integer(v) => {
                        for x in edge(*v) {
                            put(format!("{section}.{key} = {x}"), toml::Value::Integer(x));
                        }
                    }
                    toml::Value::Array(a) => {
                        for (i, e) in a.iter().enumerate() {
                            let Some(v) = e.as_integer() else { continue };
                            for x in edge(v) {
                                let mut b = a.clone();
                                b[i] = toml::Value::Integer(x);
                                put(format!("{section}.{key}[{i}] = {x}"), toml::Value::Array(b));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let seed = seeds(SeedSet::Dev, 1)[0];
        let (mut cases, mut refused) = (0u32, 0u32);
        for (at, t) in &edits {
            let Ok(fam) = IncidentFamily::parse(&toml::to_string(t).expect("toml")) else {
                continue;
            };
            let p = catch_unwind(AssertUnwindSafe(|| fam.parent(seed)));
            let Ok(p) = p else { continue };
            for relay in Relay::ALL {
                for cell in Cell::of_relay(relay) {
                    let pol = "query_first@edf_pull";
                    let d =
                        catch_unwind(AssertUnwindSafe(|| generate_direct(&fam, &p, &cell, pol)));
                    let x = catch_unwind(AssertUnwindSafe(|| generate(&fam, &p, &cell, pol)));
                    let at = format!("{at} {cell:?}");
                    cases += 1;
                    match (d, x) {
                        (Err(_), Err(_)) => {}
                        (Ok(Ok(d)), Ok(Ok(x))) => {
                            assert_eq!(d.loaded.scenario, x.loaded.scenario, "{at}");
                            assert_eq!(d.loaded.digests, x.loaded.digests, "{at}");
                            assert_eq!(d.exo, x.exo, "{at}");
                            assert_eq!(d.capacity, x.capacity, "{at}");
                            assert_eq!(d.spec, x.spec, "{at}");
                        }
                        (Ok(Err(d)), Ok(Err(x))) => {
                            assert_eq!(d.reason, x.reason, "{at}");
                            refused += 1;
                        }
                        (d, x) => {
                            let say = |r: &std::thread::Result<Result<(), Rejected>>| match r {
                                Ok(Ok(())) => "accepted".to_string(),
                                Ok(Err(r)) => format!("refused ({})", r.reason),
                                Err(_) => "panicked".to_string(),
                            };
                            let d = d.map(|r| r.map(|_| ()));
                            let x = x.map(|r| r.map(|_| ()));
                            panic!("{at}: direct {} but text {}", say(&d), say(&x));
                        }
                    }
                }
            }
        }
        eprintln!("{} edits, {cases} cases, {refused} refused", edits.len());
        assert!(
            cases > 1_000 && refused > 0,
            "{cases} cases, {refused} refused"
        );
    }

    #[test]
    fn seed_sets_are_the_protocol_namespaces() {
        assert_eq!(seeds(SeedSet::Dev, 100).len(), 30);
        assert_eq!(seeds(SeedSet::Eval, 1000).len(), 640);
        assert_eq!(SeedSet::of(200_029), Some(SeedSet::Dev));
        assert_eq!(SeedSet::of(210_639), Some(SeedSet::Eval));
        assert_eq!(SeedSet::of(210_640), None);
        assert_eq!(SeedSet::of(1_000_000), None);
    }
}
