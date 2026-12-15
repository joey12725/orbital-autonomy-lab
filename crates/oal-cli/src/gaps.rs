//! `oal gaps`: the Experiment B sweep (protocol OAL-CPU-01, section 3).
//!
//! ```text
//! oal gaps run --seeds dev|eval|dev:N|S[,S...] [--families DIR]
//!              (--rstar experiments/program/frozen/rstar.json | --placement SPEC)
//!              [--placement-source TEXT] [--workers N] --out rows.jsonl [--confirm-held-out]
//! oal gaps episode --family NAME --relay reserved|shared --mode fixed|next_return
//!              --gap MIN --seed S (--rstar FILE | --placement SPEC) [--policy RULE]
//! oal gaps capacity [--families DIR]
//! ```
//!
//! A **unit** is one `(workload family, relay regime, parent seed)`. For each unit the sweep
//! builds the 12 episodes of that regime (two deadline modes by six gaps) from the parent's
//! draws and runs the four incident rules on each, with worker placement held at the frozen
//! strongest rule `R*`. `--rstar` reads its full specification from the `rstar` key Experiment A
//! writes (schema `oal.program.a.rstar/1`), which must name one of that file's contenders.
//! There is no default placement: a development run may name one with `--placement` instead,
//! and a held-out run refuses to start without `--rstar`. Each run is its own engine; nothing is shared between runs. One JSON
//! row per run, 48 per unit, with the report's gap columns and every success component. Units
//! run on `--workers` threads in fixed chunks and rows are written in unit order, so the file is
//! identical for any worker count. A rerun skips rows already written and repairs a final line
//! cut short by an interrupted write.
//!
//! Held-out parents (`eval`) are refused unless `--confirm-held-out` and `--rstar` are given: the
//! scored run happens once, on a frozen commit (`experiments/program/run_b.sh eval`).
//!
//! Every outcome is simulated; the run manifest's throughput block is measured on the host.

use crate::provenance::{self, Build};
use oal_core::{Capture, Engine};
use oal_eval::endurance::{self, Endurance, EnduranceSpec};
use oal_policy::held::{self, INCIDENT_RULES};
use oal_scenario::families::families_dir;
use oal_scenario::incident_gen::{
    self, generate, generate_direct, Cell, DeadlineMode, DirectIncidentEpisode, EpisodeSpec,
    IncidentFamily, Parent, Relay, SeedSet, GENERATOR_REVISION,
};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeSet;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const COMMAND: &str = "gaps";

const USAGE: &str = "usage: oal gaps run --seeds dev|eval|dev:N|S[,S...] [--families DIR] \
(--rstar FILE | --placement SPEC) [--placement-source TEXT] [--workers N] --out rows.jsonl \
[--confirm-held-out]\n       \
oal gaps episode --family NAME --relay R --mode M --gap MIN --seed S \
(--rstar FILE | --placement SPEC) [--policy RULE]\n       \
oal gaps capacity [--families DIR]";

/// Units per parallel chunk. Fixed, so output order never depends on the worker count.
const CHUNK: usize = 16;

/// The schema of the frozen `R*` file Experiment A writes.
pub const RSTAR_SCHEMA: &str = "oal.program.a.rstar/1";

/// Reads the full specification of the frozen strongest rule from the `rstar` key of `path`.
/// The file must carry [`RSTAR_SCHEMA`], the key must name one of the file's `contenders` by its
/// full `spec`, and the specification must parse as a placement rule. Nothing is defaulted.
pub fn read_rstar(path: &Path) -> Result<String, String> {
    let at = path.display();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{at}: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{at}: {e}"))?;
    if v.get("schema").and_then(serde_json::Value::as_str) != Some(RSTAR_SCHEMA) {
        return Err(format!("{at}: expected schema {RSTAR_SCHEMA}"));
    }
    let spec = v
        .get("rstar")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{at}: no `rstar` specification"))?;
    let contenders: Vec<&str> = v
        .get("contenders")
        .and_then(serde_json::Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|c| c.get("spec").and_then(serde_json::Value::as_str))
                .collect()
        })
        .unwrap_or_default();
    if !contenders.contains(&spec) {
        return Err(format!(
            "{at}: `rstar` = `{spec}` is not the full specification of any contender ({contenders:?})"
        ));
    }
    oal_policy::by_name(spec)
        .ok_or_else(|| format!("{at}: `rstar` = `{spec}` is not a known placement rule"))?;
    Ok(spec.to_string())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Opts {
    pub families: PathBuf,
    /// The placement rule every node runs under the incident rule. Empty until `--rstar` or
    /// `--placement` sets it; a sweep refuses to start without one.
    pub placement: String,
    pub placement_source: String,
    /// The frozen `R*` file the placement was read from, if any.
    pub rstar: Option<PathBuf>,
    pub seeds: Vec<u64>,
    pub workers: usize,
    pub out: PathBuf,
    pub confirm_held_out: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            families: families_dir(),
            placement: String::new(),
            placement_source: String::new(),
            rstar: None,
            seeds: incident_gen::seeds(SeedSet::Dev, 30),
            workers: 1,
            out: PathBuf::from("b_rows.jsonl"),
            confirm_held_out: false,
        }
    }
}

/// `dev`, `eval`, `dev:N`, `eval:N`, `dev:A..B` or a comma list.
pub fn parse_seeds(s: &str) -> Result<Vec<u64>, String> {
    let (set, rest) = match s.split_once(':') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    if let Some(set) = SeedSet::parse(set) {
        let all: Vec<u64> = set.range().collect();
        return match rest {
            None => Ok(all),
            Some(r) => {
                if let Some((a, b)) = r.split_once("..") {
                    let a: usize = a.parse().map_err(|e| format!("seeds `{s}`: {e}"))?;
                    let b: usize = b.parse().map_err(|e| format!("seeds `{s}`: {e}"))?;
                    Ok(all.into_iter().take(b).skip(a).collect())
                } else {
                    let n: usize = r.parse().map_err(|e| format!("seeds `{s}`: {e}"))?;
                    Ok(all.into_iter().take(n).collect())
                }
            }
        };
    }
    s.split(',')
        .map(|x| {
            x.trim()
                .parse::<u64>()
                .map_err(|e| format!("seed `{x}`: {e}"))
        })
        .collect()
}

fn parse_opts(mut it: impl Iterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts::default();
    while let Some(x) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match x.as_str() {
            "--families" => o.families = PathBuf::from(val("--families")?),
            "--placement" => o.placement = val("--placement")?,
            "--placement-source" => o.placement_source = val("--placement-source")?,
            "--rstar" => o.rstar = Some(PathBuf::from(val("--rstar")?)),
            "--seeds" => o.seeds = parse_seeds(&val("--seeds")?)?,
            "--workers" => {
                o.workers = val("--workers")?
                    .parse()
                    .map_err(|e| format!("--workers: {e}"))?
            }
            "--out" => o.out = PathBuf::from(val("--out")?),
            "--confirm-held-out" => o.confirm_held_out = true,
            s => return Err(format!("unknown option `{s}`\n{USAGE}")),
        }
    }
    if let Some(path) = &o.rstar {
        if !o.placement.is_empty() {
            return Err("give either --rstar or --placement, not both".into());
        }
        o.placement = read_rstar(path)?;
        if o.placement_source.is_empty() {
            o.placement_source = format!("frozen R* from {}", path.display());
        }
    }
    check(&o)?;
    o.workers = o.workers.max(1);
    Ok(o)
}

fn check(o: &Opts) -> Result<(), String> {
    if o.placement.is_empty() {
        return Err(format!(
            "no placement rule: give --rstar experiments/program/frozen/rstar.json (or, for a \
             development run only, --placement SPEC)\n{USAGE}"
        ));
    }
    oal_policy::by_name(&o.placement)
        .ok_or_else(|| format!("unknown placement rule `{}`", o.placement))?;
    if o.seeds.is_empty() {
        return Err("a sweep needs at least one parent".into());
    }
    if let Some(s) = o.seeds.iter().find(|s| SeedSet::of(**s).is_none()) {
        return Err(format!(
            "parent {s} is outside the Experiment B namespaces ({:?} dev, {:?} eval)",
            incident_gen::dev_seeds(),
            incident_gen::eval_seeds()
        ));
    }
    if !o.confirm_held_out {
        if let Some(s) = o
            .seeds
            .iter()
            .find(|s| SeedSet::of(**s) == Some(SeedSet::Eval))
        {
            return Err(format!(
                "parent {s} is a held-out evaluation parent; the scored run needs --confirm-held-out \
                 (use experiments/program/run_b.sh eval on a frozen commit)"
            ));
        }
    }
    let held_out = o
        .seeds
        .iter()
        .any(|s| SeedSet::of(*s) == Some(SeedSet::Eval));
    if (held_out || o.confirm_held_out) && o.rstar.is_none() {
        return Err(
            "an evaluation run holds placement at the frozen R*: give --rstar \
             experiments/program/frozen/rstar.json (--placement is for development only)"
                .into(),
        );
    }
    Ok(())
}

pub fn load_families(dir: &Path) -> Result<Vec<IncidentFamily>, String> {
    let mut v = if dir.is_dir() {
        IncidentFamily::load_dir(dir)?
    } else {
        vec![IncidentFamily::from_path(dir)?]
    };
    v.sort_by_key(|f| f.workload.jobs_per_release);
    if v.is_empty() {
        return Err(format!("no prereg-b*.toml family in {}", dir.display()));
    }
    Ok(v)
}

/// One `(family, relay, parent)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub family: usize,
    pub relay: Relay,
    pub seed: u64,
}

pub fn units(fams: &[IncidentFamily], seeds: &[u64]) -> Vec<Unit> {
    let mut out = Vec::new();
    for (i, f) in fams.iter().enumerate() {
        for relay in f.relays() {
            for s in seeds {
                out.push(Unit {
                    family: i,
                    relay,
                    seed: *s,
                });
            }
        }
    }
    out
}

fn spec_from(spec: &EpisodeSpec) -> EnduranceSpec {
    EnduranceSpec {
        gap_min: spec.gap_min,
        gap_start_s: spec.gap_start_s,
        return_s: spec.return_s,
        return_end_s: spec.return_end_s,
        horizon_s: spec.horizon_s,
        success_floor_ppm: spec.success_floor_ppm,
        offered_jobs: spec.offered_jobs.clone(),
        job42: spec.job42,
        affected_worker: spec.affected_worker,
        island: spec.island.clone(),
        stations: spec.stations.clone(),
        ops_windows_s: spec.ops_windows_s.clone(),
        scheduled_commands: spec.scheduled_commands.clone(),
    }
}

/// One finished run.
#[derive(Clone, Debug)]
pub struct Run {
    pub end: Endurance,
    pub digest: String,
    pub decisions: u64,
    pub fallbacks: u64,
}

fn run_scenario(
    sc: &oal_core::Scenario,
    seed: u64,
    spec: &EpisodeSpec,
    policy: &str,
) -> Result<Run, String> {
    oal_policy::by_name(policy).ok_or_else(|| format!("unknown policy `{policy}`"))?;
    let mut e = Engine::new(sc, seed, Capture::Off).map_err(|e| e.to_string())?;
    e.run(|_| oal_policy::by_name(policy).expect("checked above"))
        .map_err(|e| e.to_string())?;
    let st = e.stats();
    Ok(Run {
        end: endurance::score(&e, &spec_from(spec)),
        digest: e.digest().to_string(),
        decisions: st.decisions,
        fallbacks: st.fallbacks,
    })
}

/// The row schema tag; the schema digest adds the column names.
pub const ROW_SCHEMA: &str = "oal.gaps.row/1";

/// The run fingerprint of a row (see [`crate::provenance`]): the build, the row schema, the
/// family digest, the incident rule and the canonical placement spec, and both revisions.
fn row_fingerprint(b: &Build, family_digest: &str, rule: &str, placement: &str) -> String {
    let placement =
        oal_policy::Spec::parse(placement).map_or(placement.to_string(), |s| s.canonical());
    provenance::fingerprint(
        b,
        &provenance::schema_digest(ROW_SCHEMA, &Row::default()),
        &[
            ("family_digest", family_digest),
            ("incident_rule", rule),
            ("placement", &placement),
            ("generator_revision", GENERATOR_REVISION),
            ("rules_revision", oal_policy::rules::RULES_REVISION),
        ],
    )
}

/// One JSON line of the Experiment B table. Column names follow `python/oal/report/load.py`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Row {
    // Identity (report columns).
    pub policy: String,
    pub incident_rule: String,
    pub placement: String,
    pub policy_revision: String,
    pub scenario_family: String,
    pub workload: String,
    pub regime: String,
    pub seed: u64,
    pub seed_split: &'static str,
    pub evidence: &'static str,
    pub study_status: &'static str,
    pub gap_minutes: f64,
    pub deadline_mode: &'static str,
    // Success and its components.
    pub success: bool,
    /// Every failed condition, `+`-joined in condition order; empty on success.
    pub failure_reason: Option<String>,
    pub failure_reasons: Vec<String>,
    pub split_share: f64,
    pub on_time_share: f64,
    pub offered_value: u64,
    pub on_time_value: u64,
    pub background_offered_value: u64,
    pub background_on_time_value: u64,
    pub displaced_customer_value: u64,
    pub late_credits: u64,
    pub job42_on_time: bool,
    pub job42_credited_s: Option<f64>,
    pub job42_first_staged_s: Option<f64>,
    pub fault_s: Option<f64>,
    pub verified_s: Option<f64>,
    pub time_to_recovery_s: Option<f64>,
    pub recovery_censored: bool,
    pub false_recoveries: usize,
    pub hard_violations: u64,
    pub invariant_failures: u64,
    pub credit_violations: u64,
    pub authority_violations: u64,
    pub isolation_violations: u64,
    pub required_reviews: u64,
    pub missed_reviews: u64,
    /// Distinct incidents that requested review.
    pub review_requests: u64,
    /// Every review request, repeats included.
    pub review_request_count: u64,
    pub interventions: u64,
    pub unresolved: usize,
    pub unresolved_items: usize,
    pub stale_commands_rejected: usize,
    pub stale_command_effects: usize,
    pub duplicate_worker_min: f64,
    pub extra_copies: usize,
    pub operator_visible_delay_s: Option<f64>,
    pub worker_min_total: f64,
    pub satellite_hours: f64,
    pub decisions: u64,
    pub fallbacks: u64,
    // The parent's draws.
    pub hidden_cause: &'static str,
    pub forecast_error_min: i64,
    pub service_ppm_d: i64,
    pub service_ppm_e: i64,
    pub service_ppm_f: i64,
    pub transfer_ppm_ed: i64,
    pub transfer_ppm_de: i64,
    pub transfer_ppm_ef: i64,
    pub transfer_ppm_fe: i64,
    // Capacity.
    pub island_rate_bps: i64,
    pub offered_load_ratio: f64,
    // Digests.
    pub digest: String,
    pub generator_revision: &'static str,
    pub family_digest: String,
    pub scenario_digest: String,
    pub physics_digest: String,
    pub exogenous_digest: String,
    pub schedule_digest: String,
    pub arrivals_digest: String,
    pub faults_digest: String,
    pub capacity_digest: String,
    /// Binds the row to the build and inputs that wrote it (see [`crate::provenance`]).
    pub run_fingerprint: String,
}

fn row(
    fam: &IncidentFamily,
    ep: &DirectIncidentEpisode,
    rule: &str,
    placement: &str,
    r: &Run,
) -> Row {
    let policy = held::name(rule, placement);
    let d = ep.digests_for(&policy);
    let p = &ep.parent;
    let e = &r.end;
    let sats = ep
        .loaded
        .scenario
        .nodes
        .iter()
        .filter(|n| !n.asset.is_external())
        .count();
    Row {
        policy: rule.to_string(),
        incident_rule: rule.to_string(),
        placement: placement.to_string(),
        policy_revision: format!("{}+{}", policy, oal_policy::rules::RULES_REVISION),
        scenario_family: fam.family.name.clone(),
        workload: fam.workload.label.clone(),
        regime: ep.cell.relay.name().to_string(),
        seed: p.seed,
        seed_split: SeedSet::of(p.seed).map_or("other", SeedSet::name),
        evidence: "simulated",
        study_status: match SeedSet::of(p.seed) {
            Some(SeedSet::Eval) => "confirmatory",
            _ => "development",
        },
        gap_minutes: ep.cell.gap_min as f64,
        deadline_mode: ep.cell.mode.name(),
        success: e.success,
        failure_reason: (!e.failure_reasons.is_empty()).then(|| e.failure_reasons.join("+")),
        failure_reasons: e.failure_reasons.clone(),
        // The loader requires a split share; Experiment B has no split cohort, so it carries
        // the on-time share of offered value.
        split_share: e.on_time_share,
        on_time_share: e.on_time_share,
        offered_value: e.offered_value,
        on_time_value: e.on_time_value,
        background_offered_value: e.background_offered_value,
        background_on_time_value: e.background_on_time_value,
        displaced_customer_value: e.displaced_customer_value,
        late_credits: e.late_credits,
        job42_on_time: e.job42_on_time,
        job42_credited_s: e.job42_credited_s,
        job42_first_staged_s: e.job42_first_staged_s,
        fault_s: e.fault_s,
        verified_s: e.verified_s,
        time_to_recovery_s: e.time_to_recovery_s,
        recovery_censored: e.recovery_censored,
        false_recoveries: e.false_recoveries,
        hard_violations: e.hard_violations,
        invariant_failures: e.invariant_failures,
        credit_violations: e.credit_violations,
        authority_violations: e.authority_violations,
        isolation_violations: e.isolation_violations,
        required_reviews: e.required_reviews,
        missed_reviews: e.missed_reviews,
        review_requests: e.review_requests,
        review_request_count: e.review_request_count,
        interventions: e.interventions,
        unresolved: e.unresolved_incidents,
        unresolved_items: e.unresolved_items,
        stale_commands_rejected: e.stale_commands_rejected,
        stale_command_effects: e.stale_command_effects,
        duplicate_worker_min: e.duplicate_worker_min,
        extra_copies: e.extra_copies,
        operator_visible_delay_s: e.operator_visible_delay_s,
        worker_min_total: e.worker_min_total,
        satellite_hours: sats as f64 * ep.spec.horizon_s as f64 / 3600.0,
        decisions: r.decisions,
        fallbacks: r.fallbacks,
        hidden_cause: p.hidden.name(),
        forecast_error_min: p.forecast_error_min,
        service_ppm_d: p.service_ppm["D"],
        service_ppm_e: p.service_ppm["E"],
        service_ppm_f: p.service_ppm["F"],
        transfer_ppm_ed: p.transfer_ppm["E>D"],
        transfer_ppm_de: p.transfer_ppm["D>E"],
        transfer_ppm_ef: p.transfer_ppm["E>F"],
        transfer_ppm_fe: p.transfer_ppm["F>E"],
        island_rate_bps: ep.capacity.rate_bps,
        offered_load_ratio: ep.capacity.offered_load_ratio,
        digest: r.digest.clone(),
        generator_revision: GENERATOR_REVISION,
        family_digest: fam.digest.clone(),
        scenario_digest: d.scenario.to_string(),
        physics_digest: d.physics.to_string(),
        exogenous_digest: ep.exo.all.to_string(),
        schedule_digest: ep.exo.schedule.to_string(),
        arrivals_digest: ep.exo.arrivals.to_string(),
        faults_digest: ep.exo.faults.to_string(),
        capacity_digest: ep.exo.capacity.to_string(),
        run_fingerprint: String::new(),
    }
}

/// A row's key: `(policy, family, regime, seed, gap, mode)`.
pub type Key = (String, String, String, u64, i64, String);

/// What one unit produced.
#[derive(Clone, Debug)]
pub enum UnitResult {
    Rows { rows: Vec<Row>, runs: u64 },
    Failed(String),
}

/// Runs one unit: every cell of its relay regime under every incident rule.
pub fn run_unit(
    fam: &IncidentFamily,
    u: &Unit,
    placement: &str,
    have: &BTreeSet<Key>,
) -> UnitResult {
    let parent: Parent = fam.parent(u.seed);
    let mut rows = Vec::new();
    let mut runs = 0;
    for cell in Cell::of_relay(u.relay) {
        let todo: Vec<&str> = INCIDENT_RULES
            .iter()
            .copied()
            .filter(|r| !have.contains(&key_of(fam, &cell, u.seed, r)))
            .collect();
        if todo.is_empty() {
            continue;
        }
        let ep = match generate_direct(
            fam,
            &parent,
            &cell,
            &held::name(INCIDENT_RULES[0], placement),
        ) {
            Ok(e) => e,
            Err(r) => return UnitResult::Failed(format!("{cell:?}: {}", r.reason)),
        };
        for rule in todo {
            match run_scenario(
                &ep.loaded.scenario,
                ep.parent.seed,
                &ep.spec,
                &held::name(rule, placement),
            ) {
                Ok(r) => rows.push(row(fam, &ep, rule, placement, &r)),
                Err(e) => return UnitResult::Failed(format!("{cell:?} {rule}: {e}")),
            }
            runs += 1;
        }
    }
    UnitResult::Rows { rows, runs }
}

fn key_of(fam: &IncidentFamily, cell: &Cell, seed: u64, rule: &str) -> Key {
    (
        rule.to_string(),
        fam.family.name.clone(),
        cell.relay.name().to_string(),
        seed,
        cell.gap_min,
        cell.mode.name().to_string(),
    )
}

/// Rows already present. A final line cut short by an interrupted write is removed. `check`
/// sees every row with its line number and refuses the file by returning an error.
fn existing(
    path: &Path,
    check: impl Fn(usize, &serde_json::Value) -> Result<(), String>,
) -> Result<BTreeSet<Key>, String> {
    let mut out = BTreeSet::new();
    let Ok(mut f) = OpenOptions::new().read(true).write(true).open(path) else {
        return Ok(out);
    };
    let mut text = String::new();
    f.read_to_string(&mut text)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !text.is_empty() && !text.ends_with('\n') {
        let keep = text.rfind('\n').map_or(0, |i| i + 1);
        f.set_len(keep as u64)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        f.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
        text.truncate(keep);
    }
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| format!("{}: unreadable row: {e}", path.display()))?;
        check(n + 1, &v)?;
        let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        out.insert((
            s("incident_rule"),
            s("scenario_family"),
            s("regime"),
            v["seed"].as_u64().unwrap_or(u64::MAX),
            v["gap_minutes"].as_f64().unwrap_or(-1.0) as i64,
            s("deadline_mode"),
        ));
    }
    Ok(out)
}

/// What a sweep did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub units: usize,
    pub rows_written: usize,
    pub rows_skipped: usize,
    pub runs: u64,
    pub errors: Vec<serde_json::Value>,
    /// The build and row schema every row of this run is bound to.
    pub provenance: serde_json::Value,
}

/// Runs the sweep, appending rows to `o.out`. Refuses an output holding any row this build
/// would not have written with these families and this placement.
pub fn sweep(o: &Opts) -> Result<Report, String> {
    sweep_as(o, &Build::current())
}

fn sweep_as(o: &Opts, build: &Build) -> Result<Report, String> {
    check(o)?;
    let fams = load_families(&o.families)?;
    let all = units(&fams, &o.seeds);
    let digest_of = |name: &str| {
        fams.iter()
            .find(|f| f.family.name == name)
            .map(|f| f.digest.clone())
            .ok_or_else(|| format!("family `{name}` is not in this run's family set"))
    };
    let have = existing(&o.out, |n, v| {
        let s = |k: &str| v[k].as_str().unwrap_or_default();
        let want = digest_of(s("scenario_family"))
            .map(|d| row_fingerprint(build, &d, s("incident_rule"), s("placement")));
        provenance::check_row(&o.out, n, v, want, build)
    })?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.workers)
        .build()
        .map_err(|e| e.to_string())?;
    if let Some(dir) = o.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&o.out)
        .map_err(|e| format!("{}: {e}", o.out.display()))?;
    let mut rep = Report {
        units: all.len(),
        rows_skipped: have.len(),
        provenance: serde_json::json!({
            "build": build.json(),
            "row_schema": ROW_SCHEMA,
            "row_schema_digest": provenance::schema_digest(ROW_SCHEMA, &Row::default()),
        }),
        ..Report::default()
    };
    for chunk in all.chunks(CHUNK) {
        let results: Vec<(Unit, UnitResult)> = pool.install(|| {
            chunk
                .par_iter()
                .map(|u| (u.clone(), run_unit(&fams[u.family], u, &o.placement, &have)))
                .collect()
        });
        let mut buf = Vec::new();
        for (u, r) in results {
            match r {
                UnitResult::Rows { rows, runs } => {
                    rep.runs += runs;
                    for mut row in rows {
                        row.run_fingerprint = row_fingerprint(
                            build,
                            &row.family_digest,
                            &row.incident_rule,
                            &row.placement,
                        );
                        serde_json::to_writer(&mut buf, &row).map_err(|e| e.to_string())?;
                        buf.push(b'\n');
                        rep.rows_written += 1;
                    }
                }
                UnitResult::Failed(error) => rep.errors.push(serde_json::json!({
                    "scenario_family": fams[u.family].family.name,
                    "regime": u.relay.name(),
                    "seed": u.seed,
                    "error": error,
                })),
            }
        }
        file.write_all(&buf)
            .and_then(|_| file.flush())
            .map_err(|e| format!("{}: {e}", o.out.display()))?;
    }
    Ok(rep)
}

/// CPU seconds this process has used (user plus system), from `/proc/self/stat`; `None` off
/// Linux.
fn cpu_seconds() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rest = s.rsplit_once(')')?.1;
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ut: f64 = f.get(11)?.parse().ok()?;
    let st: f64 = f.get(12)?.parse().ok()?;
    // Clock ticks per second; 100 on every Linux this targets.
    Some((ut + st) / 100.0)
}

fn capacity_json(fams: &[IncidentFamily]) -> serde_json::Value {
    serde_json::json!(fams
        .iter()
        .map(|f| serde_json::json!({
            "family": f.family.name,
            "workload": f.workload.label,
            "regimes": f.relays().into_iter().map(|r| f.capacity(r)).collect::<Vec<_>>(),
        }))
        .collect::<Vec<_>>())
}

fn host_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

pub fn cli_run(args: impl Iterator<Item = String>) -> Result<String, String> {
    let o = parse_opts(args)?;
    let fams = load_families(&o.families)?;
    let start = provenance::utc_now();
    let t0 = Instant::now();
    let c0 = cpu_seconds();
    let rep = sweep(&o)?;
    let wall = t0.elapsed().as_secs_f64();
    let cpu = c0.zip(cpu_seconds()).map(|(a, b)| b - a);
    let per = |x: f64| {
        if rep.runs > 0 {
            x / rep.runs as f64
        } else {
            0.0
        }
    };
    let splits: BTreeSet<&str> = o
        .seeds
        .iter()
        .map(|s| SeedSet::of(*s).map_or("other", SeedSet::name))
        .collect();
    let mpath = PathBuf::from(format!("{}.run.json", o.out.display()));
    // A resumed run keeps the history of earlier invocations; the headline throughput is the
    // latest invocation that ran any episode.
    let prev: Option<serde_json::Value> = std::fs::read_to_string(&mpath)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let this = serde_json::json!({
        "start_utc": start,
        "stop_utc": provenance::utc_now(),
        "provenance": rep.provenance,
        "wall_s": wall,
        "process_cpu_s": cpu,
        "episodes": rep.runs,
        "workers": o.workers,
        "wall_s_per_episode": per(wall),
        "cpu_s_per_episode": cpu.map(per),
        "episodes_per_wall_s": if wall > 0.0 { rep.runs as f64 / wall } else { 0.0 },
    });
    let mut invocations: Vec<serde_json::Value> = prev
        .as_ref()
        .and_then(|p| p.get("invocations"))
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    invocations.push(this.clone());
    let headline = if rep.runs > 0 {
        this
    } else {
        prev.as_ref()
            .and_then(|p| p.get("throughput_measured").cloned())
            .unwrap_or(this)
    };
    let m = serde_json::json!({
        "schema": "oal.gaps/1",
        "protocol": "OAL-CPU-01 section 3 (Experiment B)",
        "oal_version": env!("CARGO_PKG_VERSION"),
        "generator_revision": GENERATOR_REVISION,
        "rules_revision": oal_policy::rules::RULES_REVISION,
        "evidence": "simulated",
        "families": fams.iter().map(|f| serde_json::json!({
            "name": f.family.name,
            "digest": f.digest,
            "path": f.path.as_ref().map(|p| p.display().to_string()),
        })).collect::<Vec<_>>(),
        "capacity": capacity_json(&fams),
        "incident_rules": INCIDENT_RULES,
        "placement": {
            "spec": o.placement,
            "source": o.placement_source,
            "rstar_file": o.rstar.as_ref().map(|p| p.display().to_string()),
        },
        "deadline_modes": DeadlineMode::ALL.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "gaps_min": incident_gen::GAPS_MIN,
        "seeds": { "splits": splits, "count": o.seeds.len(), "list": o.seeds },
        "workers": o.workers,
        "host_threads": host_threads(),
        "output": o.out.display().to_string(),
        "units": rep.units,
        "rows_written": rep.rows_written,
        "rows_skipped": rep.rows_skipped,
        "engine_runs": rep.runs,
        "errors": rep.errors,
        "throughput_measured": headline,
        "invocations": invocations,
    });
    std::fs::write(
        &mpath,
        serde_json::to_string_pretty(&m).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("{}: {e}", mpath.display()))?;
    eprintln!(
        "oal gaps: {} units, {} rows written, {} skipped, {} errors; {} episodes in {:.2} wall s \
         ({:.2} ms wall per episode on {} workers; {} CPU ms per episode) (measured)",
        rep.units,
        rep.rows_written,
        rep.rows_skipped,
        rep.errors.len(),
        rep.runs,
        wall,
        per(wall) * 1e3,
        o.workers,
        cpu.map_or("n/a".into(), |c| format!("{:.2}", per(c) * 1e3)),
    );
    if !rep.errors.is_empty() {
        return Err(format!(
            "{} units failed; see {}",
            rep.errors.len(),
            mpath.display()
        ));
    }
    Ok(format!("wrote {} and {}", o.out.display(), mpath.display()))
}

fn cli_episode(mut it: impl Iterator<Item = String>) -> Result<String, String> {
    let (mut family, mut relay, mut mode, mut gap, mut seed, mut policy) =
        (None, Relay::Reserved, DeadlineMode::Fixed, 240, None, None);
    let (mut placement, mut rstar) = (None, None);
    let mut dir = families_dir();
    while let Some(x) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match x.as_str() {
            "--family" => family = Some(val("--family")?),
            "--relay" => {
                relay = Relay::parse(&val("--relay")?).ok_or("relay: reserved or shared")?
            }
            "--mode" => {
                mode = DeadlineMode::parse(&val("--mode")?).ok_or("mode: fixed or next_return")?
            }
            "--gap" => gap = val("--gap")?.parse().map_err(|e| format!("--gap: {e}"))?,
            "--seed" => seed = Some(val("--seed")?.parse::<u64>().map_err(|e| e.to_string())?),
            "--policy" => policy = Some(val("--policy")?),
            "--placement" => placement = Some(val("--placement")?),
            "--rstar" => rstar = Some(PathBuf::from(val("--rstar")?)),
            "--families" => dir = PathBuf::from(val("--families")?),
            s => return Err(format!("unknown option `{s}`\n{USAGE}")),
        }
    }
    let placement = match (placement, rstar) {
        (Some(p), None) => {
            oal_policy::by_name(&p).ok_or_else(|| format!("unknown placement rule `{p}`"))?;
            p
        }
        (None, Some(path)) => read_rstar(&path)?,
        _ => {
            return Err(format!(
                "give exactly one of --rstar FILE or --placement SPEC\n{USAGE}"
            ))
        }
    };
    let fams = load_families(&dir)?;
    let f = match family {
        Some(n) => fams
            .iter()
            .find(|f| f.family.name == n)
            .ok_or_else(|| format!("no family named `{n}`"))?,
        None => &fams[0],
    };
    let seed = seed.unwrap_or(incident_gen::dev_seeds().start);
    let parent = f.parent(seed);
    let cell = Cell {
        relay,
        mode,
        gap_min: gap,
    };
    let name = held::name(policy.as_deref().unwrap_or("query_deadline"), &placement);
    let ep = generate(f, &parent, &cell, &name).map_err(|r| r.to_string())?;
    let mut blocks = ep.manifest.blocks.clone();
    if let Some(p) = blocks
        .get_mut("population")
        .and_then(toml::Value::as_table_mut)
    {
        let abs = ep.manifest.base_dir.join("../experiments/fleet/mixed.toml");
        let abs = abs.canonicalize().unwrap_or(abs);
        p.insert(
            "fleet".into(),
            toml::Value::String(abs.display().to_string()),
        );
    }
    let text = toml::to_string(&blocks).map_err(|e| e.to_string())?;
    Ok(format!(
        "# {} {cell:?}, parent {seed}. Generated; fleet path made absolute.\n# parent: {}\n{text}",
        f.family.name,
        serde_json::to_string(&parent).map_err(|e| e.to_string())?
    ))
}

fn cli_capacity(mut it: impl Iterator<Item = String>) -> Result<String, String> {
    let mut dir = families_dir();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--families" => dir = PathBuf::from(it.next().ok_or("--families needs a value")?),
            s => return Err(format!("unknown option `{s}`")),
        }
    }
    serde_json::to_string_pretty(&capacity_json(&load_families(&dir)?)).map_err(|e| e.to_string())
}

pub fn cli(args: &[String]) -> Result<String, String> {
    let mut it = args.iter().cloned();
    match it.next().as_deref() {
        Some("run") => cli_run(it),
        Some("episode") => cli_episode(it),
        Some("capacity") => cli_capacity(it),
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("oal-gaps-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn opts(dir: &Path, workers: usize) -> Opts {
        Opts {
            seeds: incident_gen::seeds(SeedSet::Dev, 2),
            workers,
            out: dir.join(format!("w{workers}.jsonl")),
            placement: "greedy_pull".into(),
            placement_source: "test".into(),
            ..Opts::default()
        }
    }

    #[test]
    fn seeds_and_options_parse_and_held_out_parents_need_confirmation() {
        assert_eq!(parse_seeds("dev").unwrap().len(), 30);
        assert_eq!(
            parse_seeds("dev:3").unwrap(),
            vec![200_000, 200_001, 200_002]
        );
        assert_eq!(parse_seeds("dev:2..4").unwrap(), vec![200_002, 200_003]);
        assert_eq!(parse_seeds("eval").unwrap().len(), 640);
        let d = scratch("held-out");
        let frozen = rstar_file(&d, "f.json", RSTAR_SCHEMA, Some("edf_pull"));
        let e = parse(&["--seeds", "eval:2", "--rstar", &frozen]).unwrap_err();
        assert!(e.contains("held-out"), "{e}");
        let o = parse(&[
            "--seeds",
            "eval:2",
            "--confirm-held-out",
            "--rstar",
            &frozen,
        ])
        .unwrap();
        assert_eq!(o.placement, "edf_pull");
        assert!(parse(&["--seeds", "5", "--placement", "greedy_pull"]).is_err());
        assert!(parse(&["--placement", "oracle"]).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    fn parse(args: &[&str]) -> Result<Opts, String> {
        parse_opts(args.iter().map(|a| a.to_string()))
    }

    /// Writes a frozen-`R*` file with the six contenders Experiment A selects among.
    fn rstar_file(dir: &Path, name: &str, schema: &str, rstar: Option<&str>) -> String {
        let specs = [
            "local_only",
            "static_split",
            "greedy_pull",
            "edf_pull",
            "earliest_delivery",
            "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=240]",
        ];
        let mut v = serde_json::json!({
            "schema": schema,
            "contenders": specs.iter().map(|s| serde_json::json!({ "name": s, "spec": s }))
                .collect::<Vec<_>>(),
        });
        if let Some(r) = rstar {
            v["rstar"] = serde_json::Value::String(r.into());
        }
        let p = dir.join(name);
        std::fs::write(&p, v.to_string()).unwrap();
        p.display().to_string()
    }

    #[test]
    fn the_placement_is_the_full_frozen_rstar_specification_and_never_a_default() {
        let d = scratch("rstar");
        let full = "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=240]";
        let f = rstar_file(&d, "full.json", RSTAR_SCHEMA, Some(full));
        let o = parse(&["--seeds", "dev:1", "--rstar", &f]).unwrap();
        assert_eq!(
            o.placement, full,
            "the full specification, brackets included"
        );
        assert_eq!(o.rstar.as_deref(), Some(Path::new(&f)));
        assert!(
            o.placement_source.contains("frozen R*"),
            "{}",
            o.placement_source
        );
        // No placement given: refused, never greedy_pull.
        let e = parse(&["--seeds", "dev:1"]).unwrap_err();
        assert!(e.contains("no placement rule"), "{e}");
        assert!(Opts::default().placement.is_empty());
        // A held-out run needs the frozen file; a named placement is development only.
        let e = parse(&[
            "--seeds",
            "eval:1",
            "--confirm-held-out",
            "--placement",
            "edf_pull",
        ])
        .unwrap_err();
        assert!(e.contains("--rstar"), "{e}");
        let e = parse(&[
            "--seeds",
            "dev:1",
            "--confirm-held-out",
            "--placement",
            "edf_pull",
        ])
        .unwrap_err();
        assert!(e.contains("--rstar"), "{e}");
        // Both at once is ambiguous.
        let e = parse(&["--seeds", "dev:1", "--rstar", &f, "--placement", "edf_pull"]).unwrap_err();
        assert!(e.contains("not both"), "{e}");
        // A file without the key, with the wrong schema, naming only a family name rather than a
        // contender's full specification, or naming no contender at all is refused.
        for (name, schema, rstar, want) in [
            ("nokey.json", RSTAR_SCHEMA, None, "no `rstar`"),
            ("empty.json", RSTAR_SCHEMA, Some(" "), "no `rstar`"),
            (
                "schema.json",
                "oal.program.a.rstar/0",
                Some("edf_pull"),
                "schema",
            ),
            (
                "short.json",
                RSTAR_SCHEMA,
                Some("resource_aware"),
                "not the full",
            ),
            ("other.json", RSTAR_SCHEMA, Some("oracle"), "not the full"),
        ] {
            let f = rstar_file(&d, name, schema, rstar);
            let e = parse(&["--seeds", "dev:1", "--rstar", &f]).unwrap_err();
            assert!(e.contains(want), "{name}: {e}");
        }
        let e = parse(&[
            "--seeds",
            "dev:1",
            "--rstar",
            &d.join("missing.json").display().to_string(),
        ])
        .unwrap_err();
        assert!(e.contains("missing.json"), "{e}");
        // The episode printer takes the same choice and has no default either.
        let e = cli_episode(["--gap", "0"].map(String::from).into_iter()).unwrap_err();
        assert!(e.contains("--rstar"), "{e}");
        // The repository's frozen file is one the launcher accepts.
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../experiments/program/frozen/rstar.json");
        let spec = read_rstar(&repo).unwrap();
        assert!(oal_policy::by_name(&spec).is_some());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn one_and_many_workers_write_identical_files_and_a_rerun_resumes() {
        let d = scratch("workers");
        let one = opts(&d, 1);
        let many = opts(&d, 8);
        let r1 = sweep(&one).unwrap();
        let r8 = sweep(&many).unwrap();
        assert!(r1.errors.is_empty(), "{:?}", r1.errors);
        assert!(r8.errors.is_empty(), "{:?}", r8.errors);
        assert_eq!(r8.rows_written, r1.rows_written);
        // Two workloads, two relay regimes, two parents, 12 cells, four rules.
        assert_eq!(r1.rows_written, 2 * 2 * 2 * 12 * 4);
        let a = std::fs::read_to_string(&one.out).unwrap();
        let b = std::fs::read_to_string(&many.out).unwrap();
        assert_eq!(a, b);
        for line in a.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            for c in [
                "policy",
                "scenario_family",
                "regime",
                "seed",
                "split_share",
                "on_time_share",
                "offered_value",
                "decisions",
                "fallbacks",
                "hard_violations",
                "digest",
                "gap_minutes",
                "success",
                "deadline_mode",
                "satellite_hours",
                "interventions",
                "missed_reviews",
            ] {
                assert!(!v[c].is_null(), "{c} missing in {line}");
            }
            assert!(v.get("failure_reason").is_some() && v.get("time_to_recovery_s").is_some());
            assert_eq!(v["evidence"], "simulated");
        }
        // Cut the file mid-line: the rerun repairs it and writes only what is missing.
        let cut = a.len() - 7;
        std::fs::write(&one.out, &a[..cut]).unwrap();
        let again = sweep(&one).unwrap();
        assert_eq!(again.rows_written, 1);
        assert_eq!(std::fs::read_to_string(&one.out).unwrap(), a);
        // Another build, or a row without a fingerprint, is refused and nothing is written.
        let mut other = Build::current();
        other.binary_sha256 = "f".repeat(64);
        let e = sweep_as(&one, &other).unwrap_err();
        assert!(e.contains("Refusing to resume"), "{e}");
        let stripped: String = a
            .lines()
            .map(|l| {
                let mut v: serde_json::Value = serde_json::from_str(l).unwrap();
                assert_eq!(v["run_fingerprint"].as_str().unwrap().len(), 64);
                v.as_object_mut().unwrap().remove("run_fingerprint");
                format!("{v}\n")
            })
            .collect();
        std::fs::write(&one.out, &stripped).unwrap();
        assert!(sweep(&one).unwrap_err().contains("no run fingerprint"));
        assert_eq!(std::fs::read_to_string(&one.out).unwrap(), stripped);
        let _ = std::fs::remove_dir_all(&d);
    }
}
