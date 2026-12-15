//! `oal sweep` and `oal tune`: paired runs over scenario families, regimes, policies and seeds.
//!
//! ```text
//! oal sweep [--families DIR|FILE[,FILE...]] [--family NAME]... [--regime LABEL]...
//!           [--policies SPEC[,SPEC...]] [--seeds dev:N|test:N|dev:A..B|S[,S...]]
//!           [--workers N] [--out results.jsonl] [--manifest-out run.json] [--freeze FILE]
//! oal tune  [--families ...] [--family NAME]... [--policies SPEC[,...]|grid] [--seeds dev:N]
//!           [--workers N]
//! ```
//!
//! A **unit** is one `(family, regime, parent seed)`. For each unit the sweep builds the
//! episode and its uncut twin, runs every requested policy plus the local-only and static
//! controls on both (one engine per run, no shared state), and writes one JSON line per
//! requested policy with the summary, the diagnostics, the paired comparisons, the feasibility
//! bound, the manifest and exogenous digests and the event digest. Nothing per event is
//! written. Units run in parallel on `--workers` threads in fixed chunks, and rows are written in
//! unit order, so the file is identical for any worker count. A rerun skips rows already in the
//! output, after checking every one of them carries the run fingerprint this run would write
//! (see [`crate::provenance`]); it refuses to append to a file written by another build, family
//! version, policy spelling, rules revision or row schema. The run manifest keeps one entry per
//! invocation, with its start and stop times. Column names follow `python/oal/report/load.py`;
//! `evidence` is always `simulated`.
//!
//! Every row carries `binary_sha256`, the identity of the build that wrote it (the SHA-256 of
//! the `oal` executable, see [`crate::provenance`]). `--freeze FILE` names the program freeze
//! record (`python/oal/program/freeze.py`): the sweep refuses to write a row unless the record
//! holds this binary's digest under `binaries_sha256.oal`. Held-out parents (a `held_out`
//! namespace of `experiments/program/seeds.toml`) run only with `--freeze`, and only against an
//! evaluation freeze record.
//!
//! `oal episode --family NAME --regime LABEL --seed S [--uncut]` prints one generated
//! manifest as TOML, with the fleet path made absolute so `oal run` can read it from anywhere
//! (which changes its population digest, so it is for inspection only).
//!
//! `tune` runs the same units on development seeds only and ranks the policies by mean split
//! share (regimes weighted by their inclusion probabilities, families equally), then on-time
//! share. `--policies grid` searches [`oal_policy::rules::tuning_grid`].

use crate::provenance::{self, Build};
use oal_core::{Capture, Engine};
use oal_eval::{diagnose, feasibility_bound, run_observed, Bound, Diagnostics, Paired};
use oal_policy::rules::{Spec, RULES_REVISION};
use oal_scenario::families::{self, split_of, Family, Split};
use oal_scenario::split_gen::Episode;
use oal_scenario::Digests;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Subcommands this module handles.
pub const COMMANDS: [&str; 3] = ["sweep", "tune", "episode"];

const USAGE: &str =
    "usage: oal sweep [--families DIR|FILE[,FILE...]] [--family NAME]... [--regime LABEL]... \
[--policies SPEC[,SPEC...]] [--seeds dev:N|test:N|dev:A..B|S[,S...]] [--workers N] \
[--out results.jsonl] [--manifest-out run.json] [--freeze freeze.json]\n       oal tune [same options] [--policies grid]";

/// The rule field run by default.
pub const DEFAULT_POLICIES: [&str; 6] = [
    "local_only",
    "static_split",
    "greedy_pull",
    "edf_pull",
    "earliest_delivery",
    "resource_aware",
];

/// Units per parallel chunk. Fixed, so output order never depends on the worker count.
const CHUNK: usize = 64;

/// Parsed sweep options.
#[derive(Clone, Debug, PartialEq)]
pub struct Opts {
    pub families: Vec<PathBuf>,
    pub family_names: Vec<String>,
    pub regimes: Vec<String>,
    pub policies: Vec<String>,
    pub seeds: Vec<u64>,
    pub workers: usize,
    pub out: PathBuf,
    pub manifest_out: Option<PathBuf>,
    /// The program freeze record this binary must match (required for held-out parents).
    pub freeze: Option<PathBuf>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            families: vec![families::families_dir()],
            family_names: Vec::new(),
            regimes: Vec::new(),
            policies: DEFAULT_POLICIES.iter().map(|s| s.to_string()).collect(),
            seeds: families::seeds(Split::Dev, 30),
            workers: 1,
            out: PathBuf::from("results.jsonl"),
            manifest_out: None,
            freeze: None,
        }
    }
}

/// Parses a seed list: `dev:N`, `test:N`, `dev:A..B` or comma-separated integers.
pub fn parse_seeds(s: &str) -> Result<Vec<u64>, String> {
    if let Some((split, rest)) = s.split_once(':') {
        let split = Split::parse(split).ok_or_else(|| format!("seed list `{s}`: dev or test"))?;
        let all = |n: u64| families::seeds(split, n);
        if let Some((a, b)) = rest.split_once("..") {
            let a: u64 = a.parse().map_err(|e| format!("seed list `{s}`: {e}"))?;
            let b: u64 = b.parse().map_err(|e| format!("seed list `{s}`: {e}"))?;
            Ok(all(b).into_iter().skip(a as usize).collect())
        } else {
            Ok(all(rest
                .parse()
                .map_err(|e| format!("seed list `{s}`: {e}"))?))
        }
    } else {
        s.split(',')
            .map(|x| {
                x.trim()
                    .parse::<u64>()
                    .map_err(|e| format!("seed `{x}`: {e}"))
            })
            .collect()
    }
}

/// Splits a policy list on commas outside knob brackets, so `rule[a=1,b=2],other` is two specs.
fn split_specs(v: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0i32);
    for ch in v.chars() {
        match ch {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(ch);
    }
    out.push(cur.trim().to_string());
    out
}

fn parse_opts(mut it: impl Iterator<Item = String>, tune: bool) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut policies_set = false;
    while let Some(x) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match x.as_str() {
            "--families" => o.families = val("--families")?.split(',').map(PathBuf::from).collect(),
            "--family" => o.family_names.push(val("--family")?),
            "--regime" => o.regimes.push(val("--regime")?),
            "--policies" => {
                let v = val("--policies")?;
                o.policies = if tune && v == "grid" {
                    oal_policy::rules::tuning_grid()
                } else {
                    split_specs(&v)
                };
                policies_set = true;
            }
            "--seeds" => o.seeds = parse_seeds(&val("--seeds")?)?,
            "--workers" => {
                o.workers = val("--workers")?
                    .parse()
                    .map_err(|e| format!("--workers: {e}"))?
            }
            "--out" => o.out = PathBuf::from(val("--out")?),
            "--manifest-out" => o.manifest_out = Some(PathBuf::from(val("--manifest-out")?)),
            "--freeze" if !tune => o.freeze = Some(PathBuf::from(val("--freeze")?)),
            s => return Err(format!("unknown option `{s}`\n{USAGE}")),
        }
    }
    if tune && !policies_set {
        o.policies = oal_policy::rules::tuning_grid();
    }
    for p in &o.policies {
        Spec::parse(p)?;
    }
    if o.policies.is_empty() || o.seeds.is_empty() {
        return Err("a sweep needs at least one policy and one seed".into());
    }
    o.workers = o.workers.max(1);
    Ok(o)
}

/// Loads the selected families.
pub fn load_families(o: &Opts) -> Result<Vec<Family>, String> {
    let mut out = Vec::new();
    for p in &o.families {
        if p.is_dir() {
            out.extend(Family::load_dir(p)?);
        } else {
            out.push(Family::from_path(p)?);
        }
    }
    if !o.family_names.is_empty() {
        for n in &o.family_names {
            if !out.iter().any(|f| &f.name == n) {
                return Err(format!("no family named `{n}`"));
            }
        }
        out.retain(|f| o.family_names.contains(&f.name));
    }
    if out.is_empty() {
        return Err("no families selected".into());
    }
    Ok(out)
}

/// One `(family, regime, seed)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Unit {
    pub family: usize,
    pub regime: String,
    pub seed: u64,
}

/// Every unit of a sweep, in family, regime, seed order.
pub fn units(fams: &[Family], regimes: &[String], seeds: &[u64]) -> Vec<Unit> {
    let mut out = Vec::new();
    for (i, f) in fams.iter().enumerate() {
        for r in &f.regimes {
            if !regimes.is_empty() && !regimes.contains(&r.label) {
                continue;
            }
            for s in seeds {
                out.push(Unit {
                    family: i,
                    regime: r.label.clone(),
                    seed: *s,
                });
            }
        }
    }
    out
}

/// The row schema tag; the schema digest adds the column names.
pub const ROW_SCHEMA: &str = "oal.sweep.row/1";

/// The digest of the sweep row schema.
pub fn row_schema_digest() -> String {
    provenance::schema_digest(ROW_SCHEMA, &Row::default())
}

/// The run fingerprint of a row of `family_digest` under the canonical spec `policy`.
pub fn row_fingerprint(build: &Build, schema: &str, family_digest: &str, policy: &str) -> String {
    provenance::fingerprint(
        build,
        schema,
        &[
            ("family_digest", family_digest),
            ("policy", policy),
            ("rules_revision", RULES_REVISION),
        ],
    )
}

/// One JSON line of the results table.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Row {
    // Identity.
    pub policy: String,
    pub policy_revision: String,
    pub scenario_family: String,
    pub regime: String,
    pub seed: u64,
    pub seed_split: Option<&'static str>,
    pub evidence: &'static str,
    pub deadline_mode: &'static str,
    pub gap_minutes: f64,
    // Primary scores.
    pub split_share: f64,
    pub on_time_share: f64,
    pub offered_value: u64,
    pub split_value: u64,
    pub on_time_value: u64,
    pub decisions: u64,
    pub fallbacks: u64,
    pub fallback_rate: f64,
    pub hard_violations: u64,
    pub success: bool,
    pub failure_reason: Option<&'static str>,
    pub satellite_hours: f64,
    pub interventions: u64,
    pub missed_reviews: u64,
    // Diagnostics. The funnel (protocol Figure A2): finished inside the cut, staged by the cut
    // end, staged by the deadline, accepted (the split value), and accepted but staged only
    // after the cut end. All-on-time value is `on_time_value`.
    pub value_finished: u64,
    pub value_staged: u64,
    pub value_staged_by_deadline: u64,
    pub value_accepted: u64,
    pub value_accepted_staged_after_cut: u64,
    pub unrecovered_value: u64,
    pub time_to_first_receipt_s: Option<f64>,
    pub time_to_90pct_s: Option<f64>,
    pub split_minus_local_pp: Option<f64>,
    pub split_minus_static_pp: Option<f64>,
    pub uncut_on_time_share: Option<f64>,
    pub on_time_vs_uncut: Option<f64>,
    pub bound_split_share: f64,
    pub bound_on_time_share: f64,
    pub bound_split_value: u64,
    // Costs.
    pub wasted_compute_s: f64,
    pub duplicate_compute_s: f64,
    pub expired_compute_s: f64,
    pub discarded_partial_bytes: u64,
    pub lost_bytes: u64,
    pub control_bytes: u64,
    pub bulk_bytes: u64,
    pub control_bytes_per_useful_result: Option<f64>,
    pub duplicate_receipts: u64,
    pub relay_overflow_bytes: u64,
    pub resources_sensed: bool,
    pub min_reserve_margin_ppm: i64,
    pub peak_temp_mk: i32,
    pub throttle_s: f64,
    pub reserve_crossings: u64,
    pub thermal_throttles: u64,
    pub thermal_throttle_s: f64,
    pub stale_choices: u64,
    pub abstained: u64,
    pub timed_out: u64,
    // Episode.
    pub cohort_jobs: usize,
    pub outage_s: i64,
    pub cut: String,
    pub holders: String,
    pub bridge_role: String,
    pub returner_role: String,
    pub bottleneck_role: String,
    // Digests.
    pub digest: String,
    pub uncut_digest: String,
    pub family_digest: String,
    pub scenario_digest: String,
    pub population_digest: String,
    pub fidelity_digest: String,
    pub policy_digest: String,
    pub physics_digest: String,
    pub exogenous_digest: String,
    pub schedule_digest: String,
    pub arrivals_digest: String,
    pub placement_digest: String,
    pub faults_digest: String,
    pub capacity_digest: String,
    /// Binds the row to the build and inputs that wrote it (see [`crate::provenance`]).
    pub run_fingerprint: String,
    /// The identity of the build that wrote the row: SHA-256 of the `oal` executable, the
    /// digest the program freeze record holds under `binaries_sha256.oal`.
    pub binary_sha256: String,
}

/// What one unit produced.
#[derive(Clone, Debug)]
pub enum UnitResult {
    Rows {
        rows: Vec<Row>,
        /// Engine runs and simulated seconds, for throughput.
        runs: u64,
        sim_s: f64,
    },
    Rejected(String),
    Failed(String),
}

/// One finished run of one policy.
#[derive(Clone, Debug)]
pub struct Run {
    pub diag: Diagnostics,
    pub digest: String,
}

/// Runs one policy spec on a scenario to the end.
pub fn run_policy(sc: &oal_core::Scenario, spec: &Spec, seed: u64) -> Result<Run, String> {
    let mut e = Engine::new(sc, seed, Capture::Off).map_err(|e| e.to_string())?;
    let obs = run_observed(&mut e, |_| spec.build()).map_err(|e| e.to_string())?;
    Ok(Run {
        diag: diagnose(&e, &obs),
        digest: e.digest().to_string(),
    })
}

fn control_specs(policies: &[String]) -> Vec<String> {
    let mut all: Vec<String> = policies.to_vec();
    for c in ["local_only", "static_split"] {
        if !all.iter().any(|p| p == c) {
            all.push(c.to_string());
        }
    }
    all
}

/// Runs one unit: the episode and its uncut twin under every policy and control.
pub fn run_unit(
    fam: &Family,
    u: &Unit,
    policies: &[String],
    skip: &BTreeSet<String>,
) -> UnitResult {
    let ep = match fam.episode(&u.regime, u.seed) {
        Ok(e) => e,
        Err(r) => return UnitResult::Rejected(r.reason),
    };
    let twin = if ep.cut == "uncut" {
        None
    } else {
        match fam.episode_with(
            &u.regime,
            u.seed,
            &[("cut", toml::Value::String("uncut".into()))],
        ) {
            Ok(t) => Some(t),
            Err(r) => return UnitResult::Failed(format!("uncut twin: {}", r.reason)),
        }
    };
    let sc = &ep.loaded.scenario;
    let bound = match feasibility_bound(sc) {
        Ok(b) => b,
        Err(e) => return UnitResult::Failed(format!("feasibility bound: {e}")),
    };
    let all = control_specs(policies);
    let mut cut_runs: BTreeMap<String, Run> = BTreeMap::new();
    let mut uncut_runs: BTreeMap<String, Run> = BTreeMap::new();
    let mut runs = 0u64;
    let mut sim_s = 0.0;
    let horizon_s = |e: &Episode| e.loaded.scenario.horizon.0 as f64 / 1e6;
    for p in &all {
        let needed =
            policies.contains(p) && !skip.contains(p) || (p == "local_only" || p == "static_split");
        if !needed {
            continue;
        }
        let spec = Spec::parse(p).expect("validated spec");
        match run_policy(sc, &spec, u.seed) {
            Ok(r) => cut_runs.insert(p.clone(), r),
            Err(e) => return UnitResult::Failed(format!("{p}: {e}")),
        };
        runs += 1;
        sim_s += horizon_s(&ep);
        if !policies.contains(p) || skip.contains(p) {
            continue;
        }
        match &twin {
            Some(t) => match run_policy(&t.loaded.scenario, &spec, u.seed) {
                Ok(r) => {
                    uncut_runs.insert(p.clone(), r);
                    runs += 1;
                    sim_s += horizon_s(t);
                }
                Err(e) => return UnitResult::Failed(format!("{p} uncut: {e}")),
            },
            None => {
                let r = cut_runs[p].clone();
                uncut_runs.insert(p.clone(), r);
            }
        }
    }
    let mut rows = Vec::new();
    let mut manifest = ep.manifest.clone();
    for p in policies {
        if skip.contains(p) {
            continue;
        }
        let run = &cut_runs[p];
        let uncut = &uncut_runs[p];
        let paired = Paired::new(
            &run.diag,
            cut_runs.get("local_only").map(|r| &r.diag),
            cut_runs.get("static_split").map(|r| &r.diag),
            Some(&uncut.diag),
        );
        let digests = policy_digests(&ep, &mut manifest, p);
        rows.push(row(fam, &ep, p, run, uncut, &paired, &bound, &digests));
    }
    UnitResult::Rows { rows, runs, sim_s }
}

/// The manifest digests of `ep` under `policy`, as `ep.manifest_for(policy).digests()` gives
/// them. `m` is one copy of the episode's manifest reused across the unit's policies: setting
/// its default policy makes it equal to `manifest_for(policy)` (debug builds check this), so a
/// row costs no deep copy of the manifest.
fn policy_digests(ep: &Episode, m: &mut oal_scenario::Manifest, policy: &str) -> Digests {
    m.blocks
        .get_mut("policy")
        .and_then(toml::Value::as_table_mut)
        .expect("policy block")
        .insert("default".into(), toml::Value::String(policy.into()));
    debug_assert!(*m == ep.manifest_for(policy));
    m.digests()
}

#[allow(clippy::too_many_arguments)]
fn row(
    fam: &Family,
    ep: &Episode,
    policy: &str,
    run: &Run,
    uncut: &Run,
    paired: &Paired,
    bound: &Bound,
    digests: &Digests,
) -> Row {
    let d = &run.diag;
    let spec = Spec::parse(policy).expect("validated spec");
    let sc = &ep.loaded.scenario;
    let sats = sc.nodes.iter().filter(|n| !n.asset.is_external()).count();
    let floor = ep.success_floor_ppm as f64 / 1e6;
    let failure = if d.cohort_jobs == 0 {
        Some("invalid_cohort")
    } else if d.hard_violations > 0 {
        Some("hard_violation")
    } else if d.on_time_share < floor {
        Some("below_service_floor")
    } else {
        None
    };
    Row {
        policy: policy.to_string(),
        policy_revision: format!("{RULES_REVISION}:{}", spec.canonical()),
        scenario_family: fam.name.clone(),
        regime: ep.regime.clone(),
        seed: ep.seed,
        seed_split: split_of(ep.seed).map(Split::name),
        evidence: "simulated",
        deadline_mode: "fixed",
        gap_minutes: ep.outage_s as f64 / 60.0,
        split_share: d.split_share,
        on_time_share: d.on_time_share,
        offered_value: d.offered_value,
        split_value: d.split_value,
        on_time_value: d.on_time_value,
        decisions: d.decisions,
        fallbacks: d.fallbacks,
        fallback_rate: d.fallback_rate,
        hard_violations: d.hard_violations,
        success: failure.is_none(),
        failure_reason: failure,
        satellite_hours: sats as f64 * sc.horizon.0 as f64 / 3.6e9,
        interventions: 0,
        missed_reviews: 0,
        value_finished: d.value_finished,
        value_staged: d.value_staged,
        value_staged_by_deadline: d.value_staged_by_deadline,
        value_accepted: d.value_accepted,
        value_accepted_staged_after_cut: d.value_accepted_staged_after_cut,
        unrecovered_value: d.unrecovered_value,
        time_to_first_receipt_s: d.time_to_first_receipt_s,
        time_to_90pct_s: d.time_to_90pct_s,
        split_minus_local_pp: paired.split_minus_local_pp,
        split_minus_static_pp: paired.split_minus_static_pp,
        uncut_on_time_share: paired.uncut_on_time_share,
        on_time_vs_uncut: paired.on_time_vs_uncut,
        bound_split_share: bound.split_share(),
        bound_on_time_share: bound.on_time_share(),
        bound_split_value: bound.split_value,
        wasted_compute_s: d.wasted_compute_s,
        duplicate_compute_s: d.duplicate_compute_s,
        expired_compute_s: d.expired_compute_s,
        discarded_partial_bytes: d.discarded_partial_bytes,
        lost_bytes: d.lost_bytes,
        control_bytes: d.control_bytes,
        bulk_bytes: d.bulk_bytes,
        control_bytes_per_useful_result: d.control_bytes_per_useful_result,
        duplicate_receipts: d.duplicate_receipts,
        relay_overflow_bytes: d.relay_overflow_bytes,
        resources_sensed: d.resources_sensed,
        min_reserve_margin_ppm: d.min_reserve_margin_ppm,
        peak_temp_mk: d.peak_temp_mk,
        throttle_s: d.throttle_s,
        reserve_crossings: d.reserve_crossings,
        thermal_throttles: d.thermal_throttles,
        thermal_throttle_s: d.thermal_throttle_s,
        stale_choices: d.stale_choices,
        abstained: d.abstained,
        timed_out: d.timed_out,
        cohort_jobs: d.cohort_jobs,
        outage_s: ep.outage_s,
        cut: ep.cut.clone(),
        holders: ep.roles.holders.join("+"),
        bridge_role: ep.roles.bridge.clone(),
        returner_role: ep.roles.returner.clone(),
        bottleneck_role: ep.roles.bottleneck.clone(),
        digest: run.digest.clone(),
        uncut_digest: uncut.digest.clone(),
        family_digest: fam.digest.to_string(),
        scenario_digest: digests.scenario.to_string(),
        population_digest: digests.population.to_string(),
        fidelity_digest: digests.fidelity.to_string(),
        policy_digest: digests.policy.to_string(),
        physics_digest: digests.physics.to_string(),
        exogenous_digest: ep.exo.all.to_string(),
        schedule_digest: ep.exo.schedule.to_string(),
        arrivals_digest: ep.exo.arrivals.to_string(),
        placement_digest: ep.exo.placement.to_string(),
        faults_digest: ep.exo.faults.to_string(),
        capacity_digest: ep.exo.capacity.to_string(),
        // Set by the sweep, which knows the build.
        run_fingerprint: String::new(),
        binary_sha256: String::new(),
    }
}

/// Rows already present in an output file, by `(policy, family, regime, seed)`. A final line
/// cut short by an interrupted write is removed from the file. `check` sees every row, with
/// its line number, and refuses the file by returning an error.
fn existing(
    path: &Path,
    check: impl Fn(usize, &serde_json::Value) -> Result<(), String>,
) -> Result<BTreeSet<(String, String, String, u64)>, String> {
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
    for (n, line) in BufReader::new(text.as_bytes()).lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line)
            .map_err(|e| format!("{}: unreadable row: {e}", path.display()))?;
        check(n + 1, &v)?;
        let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        out.insert((
            s("policy"),
            s("scenario_family"),
            s("regime"),
            v["seed"].as_u64().unwrap_or(u64::MAX),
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
    pub sim_seconds: f64,
    pub rejected: Vec<serde_json::Value>,
    pub errors: Vec<serde_json::Value>,
    /// The build and row schema every row of this run is bound to, and the freeze record the
    /// build was checked against.
    pub provenance: serde_json::Value,
}

/// Checks `build` against the freeze record `o.freeze`, which held-out parents require.
/// Returns what the run manifest keeps of the record, or `null` without one.
pub fn check_freeze(o: &Opts, build: &Build) -> Result<serde_json::Value, String> {
    let held: BTreeSet<String> = o
        .seeds
        .iter()
        .filter_map(|s| oal_scenario::seed_registry::held_out_namespace_of(*s))
        .collect();
    let Some(path) = &o.freeze else {
        if held.is_empty() {
            return Ok(serde_json::Value::Null);
        }
        return Err(format!(
            "held-out parents ({}) run only against the program freeze record: pass --freeze \
             FILE (experiments/program/run_a.sh eval passes runs/program/freeze.json)",
            held.into_iter().collect::<Vec<_>>().join(", ")
        ));
    };
    let mut kept = build
        .check_freeze(&provenance::read_freeze(path)?, "oal", !held.is_empty())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    kept["path"] = path.display().to_string().into();
    Ok(kept)
}

/// Runs a sweep as `build`, appending rows to `o.out`. Refuses an output holding any row this
/// build would not have written with these families, and a build the freeze record (required
/// for held-out parents) does not hold.
pub fn sweep(o: &Opts, build: &Build) -> Result<Report, String> {
    let freeze = check_freeze(o, build)?;
    let fams = load_families(o)?;
    let all = units(&fams, &o.regimes, &o.seeds);
    let schema = row_schema_digest();
    let digest_of: BTreeMap<&str, String> = fams
        .iter()
        .map(|f| (f.name.as_str(), f.digest.to_string()))
        .collect();
    let fingerprint_of = |family: &str, policy: &str| -> Result<String, String> {
        let d = digest_of
            .get(family)
            .ok_or_else(|| format!("family `{family}` is not in this sweep's family set"))?;
        let spec = Spec::parse(policy).map_err(|e| format!("policy `{policy}`: {e}"))?;
        Ok(row_fingerprint(build, &schema, d, &spec.canonical()))
    };
    let have = existing(&o.out, |n, v| {
        let s = |k: &str| v[k].as_str().unwrap_or_default();
        let want = fingerprint_of(s("scenario_family"), s("policy"));
        provenance::check_row(&o.out, n, v, want, build)
    })?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.workers)
        .build()
        .map_err(|e| e.to_string())?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&o.out)
        .map_err(|e| format!("{}: {e}", o.out.display()))?;
    let mut rep = Report {
        units: all.len(),
        provenance: serde_json::json!({ "build": build.json(), "row_schema": ROW_SCHEMA,
                                        "row_schema_digest": schema, "freeze": freeze }),
        ..Report::default()
    };
    for chunk in all.chunks(CHUNK) {
        let results: Vec<(Unit, usize, UnitResult)> = pool.install(|| {
            chunk
                .par_iter()
                .map(|u| {
                    let f = &fams[u.family];
                    let skip: BTreeSet<String> = o
                        .policies
                        .iter()
                        .filter(|p| {
                            have.contains(&((*p).clone(), f.name.clone(), u.regime.clone(), u.seed))
                        })
                        .cloned()
                        .collect();
                    if skip.len() == o.policies.len() {
                        return (
                            u.clone(),
                            skip.len(),
                            UnitResult::Rows {
                                rows: Vec::new(),
                                runs: 0,
                                sim_s: 0.0,
                            },
                        );
                    }
                    let n = skip.len();
                    (u.clone(), n, run_unit(f, u, &o.policies, &skip))
                })
                .collect()
        });
        let mut buf = Vec::new();
        for (u, skipped, r) in results {
            rep.rows_skipped += skipped;
            let id = serde_json::json!({
                "scenario_family": fams[u.family].name,
                "regime": u.regime,
                "seed": u.seed,
            });
            match r {
                UnitResult::Rows { rows, runs, sim_s } => {
                    rep.runs += runs;
                    rep.sim_seconds += sim_s;
                    for mut row in rows {
                        row.run_fingerprint = fingerprint_of(&row.scenario_family, &row.policy)?;
                        row.binary_sha256 = build.binary_sha256.clone();
                        serde_json::to_writer(&mut buf, &row).map_err(|e| e.to_string())?;
                        buf.push(b'\n');
                        rep.rows_written += 1;
                    }
                }
                UnitResult::Rejected(reason) => {
                    let mut v = id;
                    v["reason"] = reason.into();
                    rep.rejected.push(v);
                }
                UnitResult::Failed(error) => {
                    let mut v = id;
                    v["error"] = error.into();
                    rep.errors.push(v);
                }
            }
        }
        file.write_all(&buf)
            .and_then(|_| file.flush())
            .map_err(|e| format!("{}: {e}", o.out.display()))?;
    }
    Ok(rep)
}

fn host_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn run_manifest(o: &Opts, fams: &[Family], rep: &Report, wall_s: f64) -> serde_json::Value {
    let splits: BTreeSet<&str> = o
        .seeds
        .iter()
        .map(|s| split_of(*s).map_or("other", Split::name))
        .collect();
    serde_json::json!({
        "schema": "oal.sweep/1",
        "oal_version": env!("CARGO_PKG_VERSION"),
        "rules_revision": RULES_REVISION,
        "evidence": "simulated",
        "provenance": rep.provenance,
        "families": fams.iter().map(|f| serde_json::json!({
            "name": f.name,
            "digest": f.digest.to_string(),
            "path": f.path.as_ref().map(|p| p.display().to_string()),
            "success_floor": f.success_floor_ppm as f64 / 1e6,
            "regimes": f.regimes.iter().map(|r| serde_json::json!({
                "label": r.label, "probability": r.probability,
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "regime_filter": o.regimes,
        "policies": o.policies.iter().map(|p| serde_json::json!({
            "spec": p,
            "canonical": Spec::parse(p).map(|s| s.canonical()).unwrap_or_default(),
        })).collect::<Vec<_>>(),
        "seeds": { "splits": splits, "count": o.seeds.len(), "list": o.seeds },
        "workers": o.workers,
        "host_threads": host_threads(),
        "output": o.out.display().to_string(),
        "units": rep.units,
        "rows_written": rep.rows_written,
        "rows_skipped": rep.rows_skipped,
        "engine_runs": rep.runs,
        "rejected": rep.rejected,
        "errors": rep.errors,
        "throughput_measured": {
            "wall_s": wall_s,
            "simulated_s": rep.sim_seconds,
            "simulated_s_per_wall_s": if wall_s > 0.0 { rep.sim_seconds / wall_s } else { 0.0 },
            "episodes_per_s": if wall_s > 0.0 { rep.runs as f64 / wall_s } else { 0.0 },
        },
    })
}

/// `oal sweep`: returns the text to print.
pub fn cli_sweep(args: impl Iterator<Item = String>) -> Result<String, String> {
    let o = parse_opts(args, false)?;
    let fams = load_families(&o)?;
    let mpath = o
        .manifest_out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{}.run.json", o.out.display())));
    // Record the invocation before running, so an interrupted or refused run leaves a trace.
    let build = Build::current();
    let begun = serde_json::json!({
        "start_utc": provenance::utc_now(),
        "workers": o.workers,
        "build": build.json(),
    });
    let top = std::fs::read_to_string(&mpath)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .unwrap_or_else(|| serde_json::json!({ "schema": "oal.sweep/1", "evidence": "simulated" }));
    provenance::write_manifest(&mpath, top, begun)?;
    let t0 = Instant::now();
    let rep = match sweep(&o, &build) {
        Ok(r) => r,
        Err(e) => {
            provenance::finish_invocation(
                &mpath,
                None,
                serde_json::json!({ "stop_utc": provenance::utc_now(), "refused": e }),
            )?;
            return Err(e);
        }
    };
    let wall = t0.elapsed().as_secs_f64();
    let m = run_manifest(&o, &fams, &rep, wall);
    let this = serde_json::json!({
        "stop_utc": provenance::utc_now(),
        "wall_s": wall,
        "workers": o.workers,
        "units": rep.units,
        "rows_written": rep.rows_written,
        "rows_skipped": rep.rows_skipped,
        "engine_runs": rep.runs,
        "rejected": rep.rejected.len(),
        "errors": rep.errors.len(),
        "provenance": rep.provenance,
    });
    provenance::finish_invocation(&mpath, Some(m), this)?;
    eprintln!(
        "oal sweep: {} units, {} rows written, {} skipped, {} rejected, {} errors; {} engine runs, \
         {:.0} simulated s in {:.2} wall s: {:.0} simulated s per wall s, {:.1} episodes per s (measured)",
        rep.units,
        rep.rows_written,
        rep.rows_skipped,
        rep.rejected.len(),
        rep.errors.len(),
        rep.runs,
        rep.sim_seconds,
        wall,
        if wall > 0.0 { rep.sim_seconds / wall } else { 0.0 },
        if wall > 0.0 { rep.runs as f64 / wall } else { 0.0 },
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

/// One tuning result.
#[derive(Clone, Debug, Serialize)]
pub struct Ranked {
    pub policy: String,
    pub mean_split_share: f64,
    pub mean_on_time_share: f64,
    pub units: usize,
}

/// Where the preregistered program tunes: `oal tune` is the generic generator-dev search and
/// never stands in for it.
const PROGRAM_TUNING: &str = "the preregistered resource-aware grid is tuned only by \
     `experiments/program/run_a.sh dev` (nine-point grid, seeds from experiments/program/seeds.toml)";

/// Ranks policies on development seeds. Refuses any held-out test seed, and the program's
/// registered parents and families.
pub fn tune(o: &Opts) -> Result<Vec<Ranked>, String> {
    if let Some(s) = o.seeds.iter().find(|s| split_of(**s) != Some(Split::Dev)) {
        return Err(format!(
            "oal tune reads the generator's development seeds only; seed {s} is not one. \
             {PROGRAM_TUNING}"
        ));
    }
    let fams = load_families(o)?;
    if let Some(f) = fams.iter().find(|f| f.name.starts_with("prereg_")) {
        return Err(format!(
            "oal tune does not tune program family `{}`: {PROGRAM_TUNING}",
            f.name
        ));
    }
    let all = units(&fams, &o.regimes, &o.seeds);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.workers)
        .build()
        .map_err(|e| e.to_string())?;
    let results: Vec<(Unit, UnitResult)> = pool.install(|| {
        all.par_iter()
            .map(|u| {
                (
                    u.clone(),
                    run_unit(&fams[u.family], u, &o.policies, &BTreeSet::new()),
                )
            })
            .collect()
    });
    // Per policy: family -> (weighted split, weighted on-time, weight, rows).
    type Sums = BTreeMap<usize, (f64, f64, f64, usize)>;
    let mut acc: BTreeMap<String, Sums> = BTreeMap::new();
    for (u, r) in &results {
        let UnitResult::Rows { rows, .. } = r else {
            if let UnitResult::Failed(e) = r {
                return Err(format!(
                    "{} {} {}: {e}",
                    fams[u.family].name, u.regime, u.seed
                ));
            }
            continue;
        };
        let w = fams[u.family]
            .regime(&u.regime)
            .map_or(0.0, |r| r.probability);
        for row in rows {
            let e = acc
                .entry(row.policy.clone())
                .or_default()
                .entry(u.family)
                .or_insert((0.0, 0.0, 0.0, 0));
            e.0 += w * row.split_share;
            e.1 += w * row.on_time_share;
            e.2 += w;
            e.3 += 1;
        }
    }
    let mut ranked: Vec<Ranked> = acc
        .into_iter()
        .map(|(policy, per)| {
            let n = per.len().max(1) as f64;
            let (mut s, mut t, mut k) = (0.0, 0.0, 0);
            for (a, b, w, c) in per.values() {
                if *w > 0.0 {
                    s += a / w;
                    t += b / w;
                }
                k += c;
            }
            Ranked {
                policy,
                mean_split_share: s / n,
                mean_on_time_share: t / n,
                units: k,
            }
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.mean_split_share
            .total_cmp(&a.mean_split_share)
            .then(b.mean_on_time_share.total_cmp(&a.mean_on_time_share))
            .then(a.policy.cmp(&b.policy))
    });
    Ok(ranked)
}

/// `oal tune`: returns the ranking as JSON.
pub fn cli_tune(args: impl Iterator<Item = String>) -> Result<String, String> {
    let o = parse_opts(args, true)?;
    let ranked = tune(&o)?;
    let best = ranked.first().map(|r| r.policy.clone());
    serde_json::to_string_pretty(&serde_json::json!({
        "evidence": "simulated",
        "seeds": { "split": "dev", "count": o.seeds.len() },
        "best": best,
        "ranking": ranked,
    }))
    .map_err(|e| e.to_string())
}

/// `oal episode`: one generated manifest as TOML.
pub fn cli_episode(mut it: impl Iterator<Item = String>) -> Result<String, String> {
    let (mut family, mut regime, mut seed, mut uncut) = (None, None, None, false);
    let mut dir = families::families_dir();
    while let Some(x) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match x.as_str() {
            "--family" => family = Some(val("--family")?),
            "--regime" => regime = Some(val("--regime")?),
            "--seed" => seed = Some(val("--seed")?.parse::<u64>().map_err(|e| e.to_string())?),
            "--families" => dir = PathBuf::from(val("--families")?),
            "--uncut" => uncut = true,
            s => return Err(format!("unknown option `{s}`")),
        }
    }
    let name = family.ok_or("--family is required")?;
    let fams = Family::load_dir(&dir)?;
    let f = fams
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| format!("no family named `{name}`"))?;
    let regime = regime.unwrap_or_else(|| f.regimes[0].label.clone());
    let seed = seed.unwrap_or(families::seeds(Split::Dev, 1)[0]);
    let over = if uncut {
        vec![("cut", toml::Value::String("uncut".into()))]
    } else {
        vec![]
    };
    let ep = f
        .episode_with(&regime, seed, &over)
        .map_err(|r| r.to_string())?;
    let mut blocks = ep.manifest.blocks.clone();
    if let Some(p) = blocks
        .get_mut("population")
        .and_then(toml::Value::as_table_mut)
    {
        // The generator's own fleet path (relative to the scenarios directory), made
        // absolute: the mixed fleet unless the family names another (`fleet`).
        let rel = p
            .get("fleet")
            .and_then(toml::Value::as_str)
            .unwrap_or("../experiments/fleet/mixed.toml")
            .to_string();
        let abs = ep.manifest.base_dir.join(rel);
        let abs = abs.canonicalize().unwrap_or(abs);
        p.insert(
            "fleet".into(),
            toml::Value::String(abs.display().to_string()),
        );
    }
    let text = toml::to_string(&blocks).map_err(|e| e.to_string())?;
    Ok(format!(
        "# {name}/{regime}, parent seed {seed}{}. Generated; fleet path made absolute.\n# roles: {}\n{text}",
        if uncut { ", uncut twin" } else { "" },
        serde_json::to_string(&ep.roles).map_err(|e| e.to_string())?
    ))
}

/// Dispatches `sweep`, `tune` or `episode`.
pub fn cli(cmd: &str, args: impl Iterator<Item = String>) -> Result<String, String> {
    match cmd {
        "sweep" => cli_sweep(args),
        "tune" => cli_tune(args),
        "episode" => cli_episode(args),
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(dir: &Path, workers: usize) -> Opts {
        Opts {
            family_names: vec!["controls".into(), "stale_adverts".into()],
            policies: vec![
                "local_only".into(),
                "greedy_pull".into(),
                "earliest_delivery".into(),
                "resource_aware+no_fresh".into(),
            ],
            seeds: families::seeds(Split::Dev, 3),
            workers,
            out: dir.join(format!("w{workers}.jsonl")),
            ..Opts::default()
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("oal-sweep-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn options_parse() {
        let o = parse_opts(
            "--family controls --regime uncut --policies local_only,edf_pull --seeds dev:2..5 --workers 4 --out x.jsonl"
                .split_whitespace()
                .map(String::from),
            false,
        )
        .unwrap();
        assert_eq!(o.family_names, vec!["controls"]);
        assert_eq!(o.policies, vec!["local_only", "edf_pull"]);
        assert_eq!(o.seeds, vec![1_000_002, 1_000_003, 1_000_004]);
        assert_eq!(o.workers, 4);
        assert!(parse_opts(
            ["--policies".to_string(), "oracle".into()].into_iter(),
            false
        )
        .is_err());
        assert_eq!(parse_seeds("5,7").unwrap(), vec![5, 7]);
        assert!(parse_seeds("prod:3").is_err());
        // A tuned spec printed by `oal tune` goes back into `--policies` unchanged.
        assert_eq!(
            split_specs("edf_pull, resource_aware[stale=0,commit=120]+no_msgs,local_only"),
            vec![
                "edf_pull",
                "resource_aware[stale=0,commit=120]+no_msgs",
                "local_only"
            ]
        );
    }

    #[test]
    fn one_and_many_workers_write_identical_files() {
        let d = scratch("workers");
        let one = opts(&d, 1);
        let many = opts(&d, 24);
        let r1 = sweep(&one, &Build::current()).unwrap();
        let r24 = sweep(&many, &Build::current()).unwrap();
        assert!(
            r1.errors.is_empty() && r1.rejected.is_empty(),
            "{:?}",
            r1.errors
        );
        // controls: 3 regimes, stale_adverts: 4 regimes; 3 seeds and 4 policies each.
        assert_eq!(r1.rows_written, 3 * 3 * 4 + 4 * 3 * 4);
        assert_eq!(r1.rows_written, r24.rows_written);
        let a = std::fs::read_to_string(&one.out).unwrap();
        let b = std::fs::read_to_string(&many.out).unwrap();
        assert_eq!(a, b);
        // Every row carries the required report columns and the simulated label.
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
            ] {
                assert!(!v[c].is_null(), "{c} missing in {line}");
            }
            assert_eq!(v["evidence"], "simulated");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_rerun_skips_rows_already_written() {
        let d = scratch("resume");
        let mut o = opts(&d, 2);
        o.family_names = vec!["controls".into()];
        o.seeds = families::seeds(Split::Dev, 2);
        let first = sweep(&o, &Build::current()).unwrap();
        assert_eq!(first.rows_written, 3 * 2 * 4);
        let text = std::fs::read_to_string(&o.out).unwrap();
        // Cut the file in the middle of its last line, as an interrupted write would.
        let cut = text.len() - 10;
        std::fs::write(&o.out, &text[..cut]).unwrap();
        let again = sweep(&o, &Build::current()).unwrap();
        assert_eq!(again.rows_written, 1);
        assert_eq!(again.rows_skipped, 3 * 2 * 4 - 1);
        assert_eq!(std::fs::read_to_string(&o.out).unwrap(), text);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_resume_refuses_rows_written_by_another_build_or_family_version() {
        let d = scratch("fingerprint");
        let mut o = opts(&d, 2);
        o.family_names = vec!["controls".into()];
        o.seeds = families::seeds(Split::Dev, 1);
        let b = Build::current();
        let first = sweep(&o, &b).unwrap();
        assert_eq!(first.rows_written, 3 * 4);
        let text = std::fs::read_to_string(&o.out).unwrap();
        for line in text.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["run_fingerprint"].as_str().unwrap().len(), 64);
        }
        // The same build resumes; more seeds append.
        o.seeds = families::seeds(Split::Dev, 2);
        assert_eq!(sweep(&o, &b).unwrap().rows_skipped, 3 * 4);
        let full = std::fs::read_to_string(&o.out).unwrap();
        // Another binary is refused, and nothing is written. The build's identity is the
        // binary's digest alone: the source tree is not read at run time.
        let mut other = b.clone();
        other.binary_sha256 = "f".repeat(64);
        let e = sweep(&o, &other).unwrap_err();
        assert!(
            e.contains("Refusing to resume") && e.contains("line 1"),
            "{e}"
        );
        assert_eq!(std::fs::read_to_string(&o.out).unwrap(), full);
        for line in full.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["binary_sha256"], b.binary_sha256.as_str());
        }
        // A row from an edited family file, and a row without a fingerprint, are refused.
        let mut lines: Vec<serde_json::Value> = full
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let write = |rows: &[serde_json::Value]| {
            let t: String = rows.iter().map(|r| format!("{r}\n")).collect();
            std::fs::write(&o.out, t).unwrap();
        };
        let fam = families::families_dir().join("controls.toml");
        let digest = oal_scenario::families::Family::from_path(&fam)
            .unwrap()
            .digest
            .to_string();
        lines[5]["run_fingerprint"] = row_fingerprint(
            &b,
            &row_schema_digest(),
            &format!("{digest}-edited"),
            lines[5]["policy"].as_str().unwrap(),
        )
        .into();
        write(&lines);
        assert!(sweep(&o, &b).unwrap_err().contains("line 6"));
        lines[5].as_object_mut().unwrap().remove("run_fingerprint");
        write(&lines);
        assert!(sweep(&o, &b).unwrap_err().contains("no run fingerprint"));
        // A family outside this sweep's set cannot be checked and is refused.
        lines[5]["scenario_family"] = "elsewhere".into();
        write(&lines);
        assert!(sweep(&o, &b)
            .unwrap_err()
            .contains("not in this sweep's family set"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_row_schema_digest_covers_every_column() {
        let v = serde_json::to_value(Row::default()).unwrap();
        let cols = v.as_object().unwrap();
        assert!(cols.contains_key("run_fingerprint") && cols.contains_key("value_staged"));
        assert_eq!(row_schema_digest(), row_schema_digest());
        assert_ne!(
            row_schema_digest(),
            provenance::schema_digest("oal.sweep.row/0", &Row::default())
        );
    }

    #[test]
    fn tuning_refuses_test_seeds() {
        let o = Opts {
            seeds: families::seeds(Split::Test, 2),
            ..Opts::default()
        };
        assert!(tune(&o).unwrap_err().contains("development"));
    }

    #[test]
    fn tuning_refuses_registered_program_parents_and_families_and_points_to_run_a() {
        // A split_dev parent of the preregistered program.
        let o = Opts {
            seeds: vec![10_000],
            ..Opts::default()
        };
        let e = tune(&o).unwrap_err();
        assert!(
            e.contains("seed 10000") && e.contains("run_a.sh dev"),
            "{e}"
        );
        // A program family, even on generator development seeds.
        let o = Opts {
            families: vec![families::families_dir().join("prereg-a")],
            seeds: families::seeds(Split::Dev, 1),
            ..Opts::default()
        };
        let e = tune(&o).unwrap_err();
        assert!(e.contains("prereg_a") && e.contains("run_a.sh dev"), "{e}");
    }
}
