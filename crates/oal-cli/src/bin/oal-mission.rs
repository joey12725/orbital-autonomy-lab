//! `oal-mission`: Experiment E (protocol OAL-CPU-01, section 6) on the 96-node parent under
//! scripted periodic illumination.
//!
//! ```text
//! oal-mission run   --seeds dev|eval|A..B|a,b,c --out DIR [--arms all|e1|LABEL,..]
//!                   [--workers N] [--max-rss-gb G] [--config FILE] [--frozen FILE] [--scored]
//!                   [--full-ledger]
//! oal-mission episode --seed S [--arm LABEL] [--config FILE]
//! ```
//!
//! **Placement** is the frozen strongest rule R*: the full specification under the `rstar` key
//! of `experiments/program/frozen/rstar.json` (or `--frozen FILE` outside a scored run). There
//! is no default and no fallback; the runner refuses to start without it.
//!
//! **Warm-up.** Every E1 arm warms for the configuration's one common rung (24 periods in
//! `scenarios/mission-e.toml`); there is no override, so no run has a shortened warm-up.
//!
//! **Arms.** `all` (12 per parent), `e1` (the six periodic arms) or a list of labels. A scored
//! run takes only the reduced tiers of the protocol's drop order, fixed before results: `all`,
//! `e1`, or `E1-nominal-1.00,E1-nominal-1.25`.
//!
//! **Memory.** An arm keeps only the record kinds its scorers read and folds the rest as they go
//! by (`oal_eval::mission::ArmLedger::Lean`); `--full-ledger` keeps every record instead, with
//! identical rows, at about forty times the memory. Arms in flight are bounded by measured peak
//! memory. The budget is `--max-rss-gb` (default: everything available) less nothing for the
//! runner itself, never more than the memory available at start less 5 GiB reserved for the
//! host. The first arm (the heaviest of the selection: tight before nominal, lowest battery
//! factor first, periodic before cold starts) runs alone and its peak is measured; then at most
//! `budget / peak` arms run at once, never more than `--workers` (default: the host's hardware
//! threads). A budget that cannot hold one arm is refused.
//!
//! **Resume and provenance.** Each finished arm is appended to `DIR/rows.jsonl` (one JSON object
//! per line, no timing), after its trajectory (`DIR/trajectories.jsonl`) and measured cost
//! (`DIR/timing.jsonl`), so a row is written only once everything it refers to is. Each line is
//! written with one write. A resume removes a final line cut short by an interrupted write from
//! each of the three files and from the invocation and batch logs (as the sweep does; a cut log
//! line is first kept in `<log>.torn` with the time and its offset), and keeps one trajectory and one timing line per
//! finished row, so an arm interrupted before its row is run again without a duplicate. Every row
//! carries the run's fingerprint: git revision and dirty flag, SHA-256 of this binary (the
//! build identity the program freeze record holds, `crates/oal-cli/src/provenance.rs`), the
//! configuration digest, generator revision, the placement rule with the digest of its frozen
//! record, the warm-up and the row schema digest; and its own scenario digest. A rerun with the
//! same selection skips finished arms after checking every one of them: a row whose fingerprint
//! differs, whose scenario digest no longer matches a regenerated world, that lies outside the
//! selection or repeats another, or a directory whose `run.json` records another selection, is
//! refused. `DIR/run.json` holds the fingerprint and selection, `DIR/invocations.jsonl` a
//! `start` line when an invocation begins (its id, process, time, the arms it will run and those
//! already done) and an `end` line with the same id when it finishes (workers, memory budget,
//! admitted concurrency), so an invocation that was killed shows as a start without an end;
//! `DIR/batches.jsonl` the measured cost of each finished invocation. Rows depend only on the
//! inputs, never on the worker count or the order arms finish: once an invocation's arms are
//! done, `rows.jsonl`, `trajectories.jsonl` and `timing.jsonl` are rewritten (each through a
//! temporary file and a rename, every line unchanged) in canonical (seed, arm) order, so an
//! interrupted and resumed run and an uninterrupted one leave the same row and trajectory bytes.
//!
//! Held-out evaluation seeds run only with `--scored`, which also demands exactly the
//! evaluation namespace, a clean tree (untracked files included), the committed configuration
//! and frozen record, and one of the three tiers.

// The shared build identity (the SHA-256 of the running executable, as the program freeze
// record holds it); the rest of the module serves `oal`'s runners.
#[allow(dead_code)]
#[path = "../provenance.rs"]
mod provenance;

use oal_core::Scenario;
use oal_eval::mission::{digest_of, run_arm_with, ArmLedger, Plan};
use oal_scenario::mission_gen::{
    arms, dev_seeds, eval_seeds, frozen_rule, generate, Arm, Config, Cooling, FrozenRule, Parent,
    Start, GENERATOR_REVISION, ILLUMINATION_LABEL,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Version of the row layout below. Bump it whenever a key is added, removed or changes meaning.
const ROW_SCHEMA: &str = "oal.program.e.row/3";
/// Every top-level key of a row, sorted. The schema digest covers this list, and a row whose
/// keys differ is refused before it is written.
const ROW_KEYS: [&str; 31] = [
    "arm",
    "battery_factor",
    "config_digest",
    "convergence",
    "cooling",
    "decisions",
    "diagnostics",
    "digest",
    "events",
    "evidence",
    "exogenous",
    "experiment",
    "fingerprint",
    "generator",
    "illumination",
    "illumination_digest",
    "island_at_cut",
    "island_at_cut_end",
    "island_initial_usable_wh",
    "layout",
    "mission",
    "placement",
    "records",
    "scenario_digest",
    "score",
    "seed",
    "split",
    "split_scorer",
    "split_share",
    "start",
    "study_status",
];
/// Memory reserved for the host, never given to arms.
const HOST_RESERVE_MIB: f64 = 5.0 * 1024.0;
/// The reduced tiers a scored run may take, in the protocol's drop order.
const TIERS: [&str; 3] = ["all", "e1", "E1-nominal-1.00,E1-nominal-1.25"];

struct Opts {
    seeds: Vec<u64>,
    split: String,
    arms: Vec<Arm>,
    /// The tier name when the arms are one of [`TIERS`].
    tier: Option<&'static str>,
    workers: usize,
    max_rss_gb: Option<f64>,
    out: PathBuf,
    config: PathBuf,
    frozen: PathBuf,
    scored: bool,
    /// What each arm's engine keeps of its ledger (`--full-ledger`); rows are the same either
    /// way.
    ledger: ArmLedger,
}

/// The checkout this run reads its configuration and frozen rule from, resolved at run time
/// (`oal_scenario::repo_dir`; the runners set `OAL_REPO`), never a path compiled in.
fn repo() -> PathBuf {
    oal_scenario::repo_dir()
}

fn parse_seeds(s: &str) -> Result<(Vec<u64>, String), String> {
    let v: Vec<u64> = match s {
        "dev" => dev_seeds().collect(),
        "eval" => eval_seeds().collect(),
        _ => {
            if let Some((a, b)) = s.split_once("..") {
                let a: u64 = a.parse().map_err(|_| format!("bad seed range `{s}`"))?;
                let b: u64 = b.parse().map_err(|_| format!("bad seed range `{s}`"))?;
                (a..b).collect()
            } else {
                s.split(',')
                    .map(|x| x.trim().parse().map_err(|_| format!("bad seed `{x}`")))
                    .collect::<Result<_, _>>()?
            }
        }
    };
    let set: BTreeSet<u64> = v.iter().copied().collect();
    if set.len() != v.len() || v.is_empty() {
        return Err(format!("--seeds `{s}` is empty or repeats a parent"));
    }
    let split = if v.iter().all(|x| dev_seeds().contains(x)) {
        "dev"
    } else if v.iter().all(|x| eval_seeds().contains(x)) {
        "eval"
    } else {
        "other"
    };
    Ok((set.into_iter().collect(), split.into()))
}

/// The selected arms in protocol order, and the tier they form, if any.
fn parse_arms(s: &str, factors: &[f64]) -> Result<(Vec<Arm>, Option<&'static str>), String> {
    let all = arms(factors);
    let chosen: Vec<Arm> = match s {
        "all" => all.clone(),
        "e1" => all
            .iter()
            .copied()
            .filter(|a| a.start == Start::E1)
            .collect(),
        _ => {
            let mut labels = BTreeSet::new();
            for x in s.split(',') {
                let a = Arm::parse(x.trim()).ok_or_else(|| format!("bad arm `{x}`"))?;
                if !all.iter().any(|p| p.label() == a.label()) {
                    return Err(format!("`{x}` is not one of the protocol's twelve arms"));
                }
                if !labels.insert(a.label()) {
                    return Err(format!("arm `{x}` is listed twice"));
                }
            }
            all.iter()
                .copied()
                .filter(|a| labels.contains(&a.label()))
                .collect()
        }
    };
    let label_set = |v: &[Arm]| v.iter().map(Arm::label).collect::<BTreeSet<_>>();
    let tier = TIERS.into_iter().find(|t| {
        let tier_arms = match *t {
            "all" => all.clone(),
            "e1" => all
                .iter()
                .copied()
                .filter(|a| a.start == Start::E1)
                .collect(),
            list => list.split(',').filter_map(Arm::parse).collect(),
        };
        label_set(&tier_arms) == label_set(&chosen)
    });
    Ok((chosen, tier))
}

fn opts(args: &[String]) -> Result<Opts, String> {
    let mut seeds = None;
    let mut arms_s = "all".to_string();
    let mut workers = None;
    let mut max_rss_gb = None;
    let mut out = None;
    let mut config = repo().join("scenarios/mission-e.toml");
    let mut frozen = repo().join("experiments/program/frozen/rstar.json");
    let mut scored = false;
    let mut ledger = ArmLedger::Lean;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--seeds" => seeds = Some(val()?),
            "--arms" => arms_s = val()?,
            "--workers" => workers = Some(val()?.parse().map_err(|_| "bad --workers")?),
            "--max-rss-gb" => {
                let g: f64 = val()?.parse().map_err(|_| "bad --max-rss-gb")?;
                if !(g.is_finite() && g > 0.0) {
                    return Err("--max-rss-gb needs a positive number of GiB".into());
                }
                max_rss_gb = Some(g);
            }
            "--out" => out = Some(PathBuf::from(val()?)),
            "--config" => config = PathBuf::from(val()?),
            "--frozen" => frozen = PathBuf::from(val()?),
            "--scored" => scored = true,
            "--full-ledger" => ledger = ArmLedger::Full,
            x => return Err(format!("unknown option `{x}`")),
        }
    }
    // By default as many arms as the host has hardware threads; memory admission (`admit`)
    // then lowers it to what the budget holds at the measured peak of one arm.
    let workers = workers.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    });
    if workers == 0 {
        return Err("--workers needs a positive integer".into());
    }
    let cfg = Config::from_path(&config)?;
    let (seeds, split) = parse_seeds(&seeds.ok_or("--seeds is required")?)?;
    let (arms, tier) = parse_arms(&arms_s, &cfg.mission.battery_factors)?;
    let touches_eval = seeds.iter().any(|s| eval_seeds().contains(s));
    if touches_eval && !scored {
        return Err(
            "held-out evaluation seeds run only with --scored (the frozen scored run)".into(),
        );
    }
    if scored {
        if seeds != eval_seeds().collect::<Vec<_>>() {
            return Err("--scored takes exactly the evaluation seeds (--seeds eval)".into());
        }
        if config != repo().join("scenarios/mission-e.toml")
            || frozen != repo().join("experiments/program/frozen/rstar.json")
        {
            return Err("the scored run uses the committed configuration unchanged".into());
        }
        if tier.is_none() {
            return Err(format!(
                "a scored run takes one tier of the drop order, fixed before results: {}",
                TIERS.join(" | ")
            ));
        }
        if tree_dirty()? {
            return Err("the scored run needs a clean, committed tree".into());
        }
    }
    Ok(Opts {
        seeds,
        split,
        arms,
        tier,
        workers,
        max_rss_gb,
        out: out.ok_or("--out is required")?,
        config,
        frozen,
        scored,
        ledger,
    })
}

// ----- measurement ---------------------------------------------------------------------------

/// CPU seconds this process has used (user + system), from `/proc/self/stat` at 100 ticks per
/// second; `None` off Linux.
fn process_cpu_s() -> Option<f64> {
    stat_cpu_s("/proc/self/stat")
}

/// CPU seconds of the calling thread, from `/proc/thread-self/stat`.
fn thread_cpu_s() -> Option<f64> {
    stat_cpu_s("/proc/thread-self/stat")
}

fn stat_cpu_s(path: &str) -> Option<f64> {
    let s = std::fs::read_to_string(path).ok()?;
    let rest = &s[s.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let utime: f64 = f.get(11)?.parse().ok()?;
    let stime: f64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) / 100.0)
}

/// A `kB` field of a `/proc` status file, in MiB.
fn proc_mib(path: &str, field: &str) -> Option<f64> {
    let s = std::fs::read_to_string(path).ok()?;
    let line = s.lines().find(|l| l.starts_with(field))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

/// Peak resident set of this process since start or the last [`reset_peak`], MiB.
fn peak_rss_mib() -> Option<f64> {
    proc_mib("/proc/self/status", "VmHWM:")
}

fn rss_mib() -> Option<f64> {
    proc_mib("/proc/self/status", "VmRSS:")
}

/// Resets the peak resident set to the current one (Linux `clear_refs` value 5). Returns
/// whether it worked; when it does not, the next peak still bounds the arm from above.
fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// The memory arms may use, MiB: `--max-rss-gb` when given, never more than what is available
/// at start less [`HOST_RESERVE_MIB`].
fn memory_budget_mib(max_rss_gb: Option<f64>) -> Result<(f64, Value), String> {
    let avail = proc_mib("/proc/meminfo", "MemAvailable:")
        .ok_or("cannot read MemAvailable from /proc/meminfo")?;
    let host_cap = avail - HOST_RESERVE_MIB;
    let asked = max_rss_gb.map(|g| g * 1024.0);
    let budget = asked.map_or(host_cap, |a| a.min(host_cap));
    let info = json!({
        "evidence": "measured",
        "mem_available_mib": avail,
        "host_reserve_mib": HOST_RESERVE_MIB,
        "max_rss_mib_requested": asked,
        "budget_mib": budget,
    });
    Ok((budget, info))
}

/// How many arms may run at once: as many whole arms of `per_arm_mib` as fit in the budget
/// above the runner's own `baseline_mib`, never more than `workers`. Refuses a budget that does
/// not hold one arm.
fn admit(
    workers: usize,
    budget_mib: f64,
    baseline_mib: f64,
    per_arm_mib: f64,
) -> Result<usize, String> {
    let room = budget_mib - baseline_mib;
    let fit = if per_arm_mib > 0.0 {
        (room / per_arm_mib).floor()
    } else {
        workers as f64
    };
    if fit < 1.0 {
        return Err(format!(
            "the memory budget of {budget_mib:.0} MiB (runner at {baseline_mib:.0} MiB) does not \
             hold one arm of {per_arm_mib:.0} MiB measured peak"
        ));
    }
    Ok(workers.min(fit as usize))
}

// ----- provenance ----------------------------------------------------------------------------

fn git(args: &[&str]) -> Result<String, String> {
    let o = std::process::Command::new("git")
        .args(args)
        .current_dir(repo())
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if !o.status.success() {
        return Err(format!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&o.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// Whether the working tree has uncommitted changes, untracked files included (ignored files,
/// such as run outputs under `runs/`, are not changes).
fn tree_dirty() -> Result<bool, String> {
    Ok(!git(&["status", "--porcelain"])?.is_empty())
}

/// The schema digest: the row schema version, its key list and the convergence rule's
/// criteria, so a change to any of them changes every new row's fingerprint.
fn schema_digest() -> String {
    let text = format!(
        "{ROW_SCHEMA}\n{}\ncriteria: charge temperature pending_work backlog_growth bus_violation",
        ROW_KEYS.join(",")
    );
    digest_of(text.as_bytes()).to_string()
}

/// The run's fingerprint: everything that, with a row's own seed, arm and scenario digest,
/// decides that row.
fn fingerprint(
    cfg: &Config,
    rule: &FrozenRule,
    split: &str,
    scored: bool,
) -> Result<Value, String> {
    let build = provenance::Build::current();
    if build.binary_sha256 == "unreadable" {
        return Err("cannot read this binary to identify the build".into());
    }
    Ok(json!({
        "schema": ROW_SCHEMA,
        "schema_digest": schema_digest(),
        "revision": git(&["rev-parse", "HEAD"])?,
        "tree_dirty": tree_dirty()?,
        "binary_sha256": build.binary_sha256,
        "config_digest": cfg.digest.to_string(),
        "generator": GENERATOR_REVISION,
        "illumination": ILLUMINATION_LABEL,
        "warm_cycles": cfg.mission.warm_cycles,
        "placement": rule.spec,
        "policy_digest": digest_of(rule.spec.as_bytes()).to_string(),
        "rstar_file_digest": rule.file_digest.to_string(),
        "split": split,
        "scored": scored,
    }))
}

/// The keys of `a` and `b` whose values differ.
fn differing(a: &Value, b: &Value) -> Vec<String> {
    let keys: BTreeSet<&String> = a
        .as_object()
        .into_iter()
        .chain(b.as_object())
        .flat_map(|m| m.keys())
        .collect();
    keys.into_iter()
        .filter(|k| a.get(k.as_str()) != b.get(k.as_str()))
        .cloned()
        .collect()
}

// ----- one arm -------------------------------------------------------------------------------

/// One arm's row, trajectory and timing.
pub struct ArmOut {
    row: Value,
    trajectory: Value,
    timing: Value,
}

fn run_one(
    cfg: &Config,
    parent: &Parent,
    arm: Arm,
    fp: &Value,
    split: &str,
    ledger: ArmLedger,
) -> Result<ArmOut, String> {
    let wall = Instant::now();
    let cpu0 = thread_cpu_s();
    let ep = generate(cfg, parent, arm)?;
    let plan: Plan =
        serde_json::from_value(serde_json::to_value(&ep.layout).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let build_s = wall.elapsed().as_secs_f64();
    let sc: &Scenario = &ep.scenario;
    let rule = fp["placement"]
        .as_str()
        .ok_or("fingerprint has no placement")?;
    let (run, engine) = run_arm_with(sc, &plan, parent.seed, ledger, |_| {
        oal_policy::by_name(rule).expect("placement rule resolves")
    })?;
    drop(engine);
    let wall_s = wall.elapsed().as_secs_f64();
    let cpu_s = match (cpu0, thread_cpu_s()) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    // Starting usable energy above reserve of each island node, in watt-hours (E3 disclosure):
    // microjoules / 3.6e9. Row schema 3 names it so; schema 2 called the same value "kwh".
    let usable: Vec<f64> = ep
        .layout
        .island
        .iter()
        .filter_map(|a| ep.scenario.energy.node(*a).and_then(|e| e.power.clone()))
        .map(|p| {
            let reserve = p.capacity_uj as f64 * p.payload_reserve_ppm as f64 / 1e6;
            (p.initial_uj as f64 - reserve) / 3.6e9
        })
        .collect();
    let row = json!({
        "evidence": "simulated",
        "study_status": if split == "eval" { "scored" } else { "development" },
        "split": split,
        "experiment": "E",
        "seed": parent.seed,
        "arm": arm.label(),
        "start": format!("{:?}", arm.start),
        "cooling": arm.cooling,
        "battery_factor": arm.factor,
        "illumination": ep.layout.illumination,
        "generator": ep.layout.generator,
        "placement": rule,
        "fingerprint": fp,
        "config_digest": ep.config_digest.to_string(),
        "scenario_digest": ep.scenario_digest.to_string(),
        "illumination_digest": ep.illumination_digest.to_string(),
        "exogenous": ep.exo,
        "layout": {
            "plane": ep.layout.plane,
            "first_slot": ep.layout.first_slot,
            "island": ep.layout.island,
            "island_compute": ep.layout.island_compute,
            "returner": ep.layout.returner,
            "warm_cycles": ep.layout.warm_cycles,
            "incident_start_s": ep.layout.incident_start.0 as f64 / 1e6,
            "cut_start_s": ep.layout.cut_start.0 as f64 / 1e6,
            "cut_end_s": ep.layout.cut_end.0 as f64 / 1e6,
            "deadline_s": ep.layout.deadline.0 as f64 / 1e6,
            "cohort_jobs": ep.layout.cohort.len(),
            "cohort_result_bytes": ep.layout.cohort_result_bytes,
            "reserved_bytes": ep.layout.reserved_bytes,
            "return_rate": ep.layout.return_rate,
        },
        "split_share": run.score.split_share,
        "score": run.score,
        "split_scorer": run.split_scorer,
        "diagnostics": run.diagnostics,
        "mission": run.mission,
        "convergence": {
            "first_converged": run.convergence.first_converged,
            "judged_cycles": run.convergence.judged_cycles,
            "at_incident": run.convergence.at_incident,
            "failing": run.convergence.failing,
            "reason": run.convergence.reason,
            "checks": run.convergence.checks,
        },
        "island_at_cut": run.island_at_cut,
        "island_at_cut_end": run.island_at_cut_end,
        "island_initial_usable_wh": usable,
        "digest": run.digest,
        "events": run.events,
        "records": run.records,
        "decisions": run.decisions,
    });
    let keys: Vec<&str> = row
        .as_object()
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    if sorted != ROW_KEYS {
        return Err(format!(
            "row keys {sorted:?} differ from schema {ROW_SCHEMA}"
        ));
    }
    let trajectory = json!({
        "seed": parent.seed,
        "arm": arm.label(),
        "evidence": "simulated",
        "boundaries_s": run.boundaries.iter().map(|b| b.at.0 as f64 / 1e6).collect::<Vec<_>>(),
        "ticks": run.trajectory,
    });
    let timing = json!({
        "seed": parent.seed,
        "arm": arm.label(),
        "evidence": "measured",
        "build_s": build_s,
        "wall_s": wall_s,
        "thread_cpu_s": cpu_s,
        "events": run.events,
        "records": run.records,
        "decisions": run.decisions,
        "events_per_s": run.events as f64 / wall_s.max(1e-9),
    });
    Ok(ArmOut {
        row,
        trajectory,
        timing,
    })
}

// ----- files ---------------------------------------------------------------------------------

/// Appends one JSON line with a single `write_all` of the whole serialized line (newline
/// included), never a series of small writes, so an interrupted append leaves at most one
/// final line cut short, which [`drop_partial_tail`] removes on resume.
fn append(path: &Path, v: &Value) -> Result<(), String> {
    let mut line = serde_json::to_string(v).map_err(|e| e.to_string())?;
    line.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(line.as_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Removes a final line cut short by an interrupted write (text after the last newline), as
/// the sweep does (`crates/oal-cli/src/sweep.rs`, `existing`). Returns whether it removed one.
/// With `keep` (the invocation and batch logs) the cut text is first appended, with the time
/// and its byte offset, to the side record `<path>.torn`, which is never cut, so the fragment
/// stays for audit; a fragment already kept at that offset is not kept twice.
fn drop_partial_tail(path: &Path, keep: bool) -> Result<bool, String> {
    let Ok(bytes) = std::fs::read(path) else {
        return Ok(false);
    };
    if bytes.is_empty() || bytes.ends_with(b"\n") {
        return Ok(false);
    }
    let keep_at = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    if keep {
        keep_torn(path, keep_at, &bytes[keep_at..])?;
    }
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.set_len(keep_at as u64)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!(
        "{}: removed a final line cut short by an interrupted write ({} bytes{})",
        path.display(),
        bytes.len() - keep_at,
        if keep {
            ", kept in its .torn record"
        } else {
            ""
        }
    );
    Ok(true)
}

/// Appends the cut `fragment` of `path` (from byte `offset`) to `<path>.torn` as one JSON line
/// (`oal.program.torn/1`: file, offset, the text or, when it is not UTF-8, its bytes in hex,
/// the length and the time), flushed to disk. A side line itself cut short stays on a line of
/// its own.
fn keep_torn(path: &Path, offset: usize, fragment: &[u8]) -> Result<(), String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let side = path.with_file_name(format!("{name}.torn"));
    let mut entry = json!({"schema": "oal.program.torn/1", "file": name, "offset": offset});
    match std::str::from_utf8(fragment) {
        Ok(t) => entry["fragment"] = json!(t),
        Err(_) => {
            let hex: String = fragment.iter().map(|b| format!("{b:02x}")).collect();
            entry["fragment_hex"] = json!(hex);
        }
    }
    let old = std::fs::read(&side).unwrap_or_default();
    let already = String::from_utf8_lossy(&old).lines().any(|l| {
        serde_json::from_str::<Value>(l).is_ok_and(|v| {
            entry
                .as_object()
                .is_some_and(|m| m.iter().all(|(k, x)| v.get(k) == Some(x)))
        })
    });
    if already {
        return Ok(());
    }
    entry["bytes"] = json!(fragment.len());
    entry["cut_utc"] = json!(provenance::utc_now());
    let mut line = if old.is_empty() || old.ends_with(b"\n") {
        String::new()
    } else {
        "\n".to_string()
    };
    line.push_str(&serde_json::to_string(&entry).map_err(|e| e.to_string())?);
    line.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&side)
        .map_err(|e| format!("{}: {e}", side.display()))?;
    f.write_all(line.as_bytes())
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("{}: {e}", side.display()))
}

/// Rewrites `path` (rows, trajectories or timing) with its lines in canonical (seed, arm) order,
/// every line unchanged, through a temporary file and a rename, so the file's bytes and hash do
/// not depend on the order arms finished, the worker count or an interruption. A line that is
/// not a record with a seed and an arm is refused. Returns whether the file changed.
fn canonical_order(path: &Path) -> Result<bool, String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(false);
    };
    let mut lines: Vec<((u64, String), &str)> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let at = format!("{} line {}", path.display(), i + 1);
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("{at} is not a record ({e})"))?;
        let key = (
            v["seed"].as_u64().ok_or(format!("{at}: no seed"))?,
            v["arm"]
                .as_str()
                .ok_or(format!("{at}: no arm"))?
                .to_string(),
        );
        lines.push((key, line));
    }
    lines.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = String::with_capacity(text.len());
    for (_, line) in &lines {
        out.push_str(line);
        out.push('\n');
    }
    if out == text {
        return Ok(false);
    }
    let tmp = path.with_extension("jsonl.canonical.tmp");
    std::fs::write(&tmp, out).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(true)
}

fn unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Keeps in `path` (trajectories or timing) exactly one line per finished arm of `done`, the
/// first: lines of an arm whose row was never written (the run stopped between the two) are
/// removed, so the rerun of that arm writes them once. A line that is not JSON with a seed and
/// an arm is refused, as for rows.
fn keep_finished(path: &Path, done: &BTreeSet<(u64, String)>) -> Result<usize, String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(0);
    };
    let mut seen = BTreeSet::new();
    let mut kept = String::with_capacity(text.len());
    let mut dropped = 0;
    for (i, line) in text.lines().enumerate() {
        let at = format!("{} line {}", path.display(), i + 1);
        let v: Value = serde_json::from_str(line).map_err(|e| {
            format!("{at} is not a record ({e}): remove it or use a fresh directory")
        })?;
        let key = (
            v["seed"].as_u64().ok_or(format!("{at}: no seed"))?,
            v["arm"]
                .as_str()
                .ok_or(format!("{at}: no arm"))?
                .to_string(),
        );
        if done.contains(&key) && seen.insert(key) {
            kept.push_str(line);
            kept.push('\n');
        } else {
            dropped += 1;
        }
    }
    if dropped > 0 {
        let tmp = path.with_extension("jsonl.tmp");
        std::fs::write(&tmp, kept).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!(
            "{}: removed {dropped} line(s) of arms without a finished row or repeated",
            path.display()
        );
    }
    Ok(dropped)
}

/// The finished arms of `rows.jsonl`, each checked against the current run: every line a row,
/// with this run's fingerprint, inside the selection, not repeated, and with the scenario digest
/// the generator gives its seed and arm today.
fn finished(
    path: &Path,
    fp: &Value,
    cfg: &Config,
    parents: &[Parent],
    selected: &BTreeSet<(u64, String)>,
) -> Result<BTreeSet<(u64, String)>, String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(BTreeSet::new());
    };
    let mut done = BTreeSet::new();
    for (i, line) in text.lines().enumerate() {
        let at = format!("{} line {}", path.display(), i + 1);
        let v: Value = serde_json::from_str(line)
            .map_err(|e| format!("{at} is not a row ({e}): remove it or use a fresh directory"))?;
        let key = (
            v["seed"].as_u64().ok_or(format!("{at}: no seed"))?,
            v["arm"]
                .as_str()
                .ok_or(format!("{at}: no arm"))?
                .to_string(),
        );
        let diff = differing(&v["fingerprint"], fp);
        if !diff.is_empty() {
            return Err(format!(
                "{at} ({} {}) was made by a different run (fingerprint differs in {}): \
                 refusing to mix it with this one; use a fresh directory",
                key.0,
                key.1,
                diff.join(", ")
            ));
        }
        if !selected.contains(&key) {
            return Err(format!(
                "{at} ({} {}) is outside this run's selection",
                key.0, key.1
            ));
        }
        let parent = parents
            .iter()
            .find(|p| p.seed == key.0)
            .ok_or(format!("{at}: unknown parent"))?;
        let arm = Arm::parse(&key.1).ok_or(format!("{at}: bad arm"))?;
        let want = generate(cfg, parent, arm)?.scenario_digest.to_string();
        if v["scenario_digest"].as_str() != Some(want.as_str()) {
            return Err(format!(
                "{at} ({} {}): its scenario digest is not the world this build generates",
                key.0, key.1
            ));
        }
        if !done.insert(key.clone()) {
            return Err(format!("{at} repeats {} {}", key.0, key.1));
        }
    }
    Ok(done)
}

/// Heaviest first: periodic before cold starts, tight before nominal, lower battery factor
/// first (the development measurements: tight 0.75 arms run longest and hold the most).
fn heaviness(a: &Arm) -> (u8, u8, i64) {
    let start = match a.start {
        Start::E1 => 0,
        Start::E2 | Start::E3 => 1,
    };
    let cooling = match a.cooling {
        Cooling::Tight => 0,
        Cooling::Nominal => 1,
    };
    (start, cooling, (a.factor * 1000.0).round() as i64)
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let o = opts(args)?;
    let cfg = Config::from_path(&o.config)?;
    let rule = frozen_rule(&o.frozen)?;
    if oal_policy::by_name(&rule.spec).is_none() {
        return Err(format!("frozen rule `{}` does not resolve", rule.spec));
    }
    let fp = fingerprint(&cfg, &rule, &o.split, o.scored)?;
    let (budget_mib, memory) = memory_budget_mib(o.max_rss_gb)?;
    let baseline_mib = rss_mib().unwrap_or(0.0);
    // Refuse a budget that cannot even hold the runner before any arm starts.
    if budget_mib <= baseline_mib {
        return Err(format!(
            "the memory budget of {budget_mib:.0} MiB leaves no room for an arm (runner at \
             {baseline_mib:.0} MiB; {HOST_RESERVE_MIB:.0} MiB is reserved for the host)"
        ));
    }
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let parents: Vec<Parent> = o
        .seeds
        .iter()
        .map(|s| Parent::resolve(&cfg, *s))
        .collect::<Result<_, _>>()?;
    let selection = json!({
        "seeds": o.seeds,
        "arms": o.arms.iter().map(Arm::label).collect::<Vec<_>>(),
        "tier": o.tier,
    });
    let manifest = json!({
        "experiment": "E",
        "protocol": "OAL-CPU-01 section 6",
        "evidence": "simulated",
        "split": o.split,
        "scored": o.scored,
        "tree_dirty": fp["tree_dirty"],
        "revision": fp["revision"],
        "fingerprint": fp,
        "selection": selection,
        "seeds": o.seeds,
        "arms": selection["arms"],
        "tier": o.tier,
        "illumination": ILLUMINATION_LABEL,
        "generator": GENERATOR_REVISION,
        "config": o.config.display().to_string(),
        "config_digest": cfg.digest.to_string(),
        "warm_ladder": cfg.mission.warm_ladder,
        "convergence": cfg.mission.convergence,
        "placement": rule.spec,
        "placement_source": rule.source.display().to_string(),
        "parents": parents.iter().map(|p| json!({
            "seed": p.seed,
            "plane": p.plane,
            "first_slot": p.first,
            "assets": p.slots.iter().map(|s| s.asset).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    });
    let run_json = o.out.join("run.json");
    if let Ok(text) = std::fs::read_to_string(&run_json) {
        let old: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", run_json.display()))?;
        let diff = differing(&old["fingerprint"], &fp);
        if !diff.is_empty() {
            return Err(format!(
                "{} records a different run (fingerprint differs in {}): use a fresh directory \
                 (move it aside, for example `mv {0} {0}.$(date -u +%Y%m%dT%H%M%SZ)`, and rerun \
                 run_e.sh dev on this commit's clean tree, which locks a new mask)",
                o.out.display(),
                diff.join(", ")
            ));
        }
        if old["selection"] != selection {
            return Err(format!(
                "{} records another selection of parents and arms: use a fresh directory",
                o.out.display()
            ));
        }
    }
    let selected: BTreeSet<(u64, String)> = o
        .seeds
        .iter()
        .flat_map(|s| o.arms.iter().map(move |a| (*s, a.label())))
        .collect();
    let rows = o.out.join("rows.jsonl");
    // An interrupted append leaves at most a final line cut short in each file; the arm it
    // belonged to has no finished row and runs again. The invocation and batch logs lose the
    // cut line, kept beside them in `<log>.torn`, so this invocation's lines are never glued
    // onto it.
    for (name, keep) in [
        ("rows.jsonl", false),
        ("trajectories.jsonl", false),
        ("timing.jsonl", false),
        ("invocations.jsonl", true),
        ("batches.jsonl", true),
    ] {
        drop_partial_tail(&o.out.join(name), keep)?;
    }
    let done = finished(&rows, &fp, &cfg, &parents, &selected)?;
    for name in ["trajectories.jsonl", "timing.jsonl"] {
        keep_finished(&o.out.join(name), &done)?;
    }
    provenance::write_atomic(
        &run_json,
        &serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )?;

    // Heaviest arms first, parents in order within each arm.
    let mut order: Vec<Arm> = o.arms.clone();
    order.sort_by_key(heaviness);
    let tasks: Vec<(u64, Arm)> = order
        .iter()
        .flat_map(|a| o.seeds.iter().map(move |s| (*s, *a)))
        .filter(|(s, a)| !done.contains(&(*s, a.label())))
        .collect();
    // The start of this invocation, before any arm: a killed invocation leaves a start
    // without an end.
    let started = unix_s();
    let invocation = format!("{}-{:.3}", std::process::id(), started);
    append(
        &o.out.join("invocations.jsonl"),
        &json!({
            "event": "start",
            "invocation": invocation,
            "pid": std::process::id(),
            "started_unix_s": started,
            "fingerprint": fp,
            "selection": selection,
            "arms_to_run": tasks.len(),
            "arms_done": done.len(),
            "workers_requested": o.workers,
        }),
    )?;
    eprintln!(
        "{} arms to run ({} already done), placement `{}` from {}, warm-up {} periods, up to {} \
         workers, memory budget {budget_mib:.0} MiB",
        tasks.len(),
        done.len(),
        rule.spec,
        rule.source.display(),
        cfg.mission.warm_cycles,
        o.workers
    );
    let writer = Mutex::new(());
    let write = |t: (u64, Arm), out: ArmOut, solo_peak: Option<f64>| -> Result<(), String> {
        let _g = writer.lock().expect("lock");
        let mut timing = out.timing;
        timing["solo_peak_rss_mib"] = json!(solo_peak);
        append(&o.out.join("trajectories.jsonl"), &out.trajectory)?;
        append(&o.out.join("timing.jsonl"), &timing)?;
        append(&rows, &out.row)?;
        eprintln!(
            "{} {}: share {:.4}, converged at incident {} ({}), cpu {:.1}s{}",
            t.0,
            t.1.label(),
            out.row["split_share"].as_f64().unwrap_or(f64::NAN),
            out.row["convergence"]["at_incident"],
            out.row["convergence"]["failing"],
            timing["thread_cpu_s"].as_f64().unwrap_or(f64::NAN),
            solo_peak.map_or(String::new(), |p| format!(", peak {p:.0} MiB alone"))
        );
        Ok(())
    };
    let parent_of = |s: u64| parents.iter().find(|p| p.seed == s).expect("resolved");
    // Runs one arm alone, measuring its own peak above the runner's resident set.
    let solo = |t: (u64, Arm)| -> Result<f64, String> {
        let reset = reset_peak();
        let before = rss_mib().unwrap_or(0.0);
        let out = run_one(&cfg, parent_of(t.0), t.1, &fp, &o.split, o.ledger)
            .map_err(|e| format!("{} {}: {e}", t.0, t.1.label()))?;
        let peak = (peak_rss_mib().unwrap_or(0.0) - if reset { before } else { 0.0 }).max(0.0);
        write(t, out, Some(peak))?;
        Ok(peak)
    };

    let wall = Instant::now();
    let cpu0 = process_cpu_s();
    let mut errors: Vec<String> = Vec::new();
    let mut admitted = None;
    let mut per_arm_mib = None;
    if let Some((first, rest)) = tasks.split_first() {
        let peak = solo(*first)?;
        per_arm_mib = Some(peak);
        let n = admit(o.workers, budget_mib, baseline_mib, peak)?;
        admitted = Some(n);
        if n < o.workers {
            eprintln!(
                "admitting {n} of {} workers: one arm peaks at {peak:.0} MiB, budget \
                 {budget_mib:.0} MiB",
                o.workers
            );
        }
        if n == 1 {
            for t in rest {
                if let Err(e) = solo(*t) {
                    errors.push(e);
                }
            }
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| e.to_string())?;
            let errs: Vec<String> = pool.install(|| {
                rest.par_iter()
                    .filter_map(|t| {
                        run_one(&cfg, parent_of(t.0), t.1, &fp, &o.split, o.ledger)
                            .and_then(|out| write(*t, out, None))
                            .err()
                            .map(|e| format!("{} {}: {e}", t.0, t.1.label()))
                    })
                    .collect()
            });
            errors.extend(errs);
        }
    }
    let wall_s = wall.elapsed().as_secs_f64();
    let cpu = match (cpu0, process_cpu_s()) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let summary = json!({
        "evidence": "measured",
        "arms_run": tasks.len(),
        "errors": errors.len(),
        "workers_requested": o.workers,
        "workers_admitted": admitted,
        "per_arm_peak_mib": per_arm_mib,
        "memory": memory,
        "wall_s": wall_s,
        "process_cpu_s": cpu,
        "cpu_s_per_arm": cpu.map(|c| c / tasks.len().max(1) as f64),
        "peak_rss_mib": peak_rss_mib(),
        "host_threads": std::thread::available_parallelism().map_or(0, |n| n.get()),
    });
    // Canonical (seed, arm) order, the rows last: their file is the run's record.
    for name in ["trajectories.jsonl", "timing.jsonl", "rows.jsonl"] {
        canonical_order(&o.out.join(name))?;
    }
    append(
        &o.out.join("invocations.jsonl"),
        &json!({
            "event": "end",
            "invocation": invocation,
            "pid": std::process::id(),
            "started_unix_s": started,
            "ended_unix_s": unix_s(),
            "fingerprint": fp,
            "selection": selection,
            "summary": summary,
        }),
    )?;
    append(&o.out.join("batches.jsonl"), &summary)?;
    eprintln!("{summary}");
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("error: {e}");
        }
        return Err(format!("{} arms failed", errors.len()));
    }
    Ok(())
}

fn cmd_episode(args: &[String]) -> Result<(), String> {
    let mut seed = None;
    let mut arm = "E1-nominal-1.00".to_string();
    let mut config = repo().join("scenarios/mission-e.toml");
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--seed" => seed = Some(val()?.parse::<u64>().map_err(|_| "bad --seed")?),
            "--arm" => arm = val()?,
            "--config" => config = PathBuf::from(val()?),
            x => return Err(format!("unknown option `{x}`")),
        }
    }
    let cfg = Config::from_path(&config)?;
    let parent = Parent::resolve(&cfg, seed.ok_or("--seed is required")?)?;
    let arm = Arm::parse(&arm).ok_or("bad --arm")?;
    let ep = generate(&cfg, &parent, arm)?;
    let sc = &ep.scenario;
    let mut l = serde_json::to_value(&ep.layout).map_err(|e| e.to_string())?;
    l["ticks"] = json!(ep.layout.ticks.len());
    l["cohort"] = json!(ep.layout.cohort.len());
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "name": sc.name,
            "nodes": sc.nodes.len(),
            "links": sc.links.len(),
            "jobs": sc.jobs.len(),
            "forecasts": sc.forecasts.len(),
            "illumination_steps": sc.energy.illumination.len(),
            "scenario_digest": ep.scenario_digest.to_string(),
            "exogenous": ep.exo,
            "layout": l,
        }))
        .map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("episode") => cmd_episode(&args[1..]),
        _ => Err("usage: oal-mission run|episode ... (see the source header)".into()),
    };
    if let Err(e) = r {
        eprintln!("oal-mission: {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_divides_the_budget_by_the_measured_peak() {
        // 20 GiB budget, runner at 100 MiB, 2.4 GiB per arm: eight arms fit.
        assert_eq!(admit(12, 20_480.0, 100.0, 2_457.6), Ok(8));
        assert_eq!(
            admit(3, 20_480.0, 100.0, 2_457.6),
            Ok(3),
            "never above --workers"
        );
        assert!(
            admit(4, 2_000.0, 100.0, 2_457.6).is_err(),
            "not one arm fits"
        );
        assert_eq!(admit(4, 2_600.0, 100.0, 2_457.6), Ok(1));
    }

    #[test]
    fn the_scored_tiers_are_the_drop_order() {
        let f = [0.75, 1.0, 1.25];
        assert_eq!(parse_arms("all", &f).unwrap().1, Some("all"));
        assert_eq!(parse_arms("e1", &f).unwrap().1, Some("e1"));
        let (a, t) = parse_arms("E1-nominal-1.25,E1-nominal-1.00", &f).unwrap();
        assert_eq!(t, Some("E1-nominal-1.00,E1-nominal-1.25"), "order-free");
        assert_eq!(
            a.iter().map(Arm::label).collect::<Vec<_>>(),
            ["E1-nominal-1.00", "E1-nominal-1.25"]
        );
        assert_eq!(parse_arms("E1-nominal-1.00", &f).unwrap().1, None);
        assert_eq!(
            parse_arms("E1-nominal-1.00,E1-tight-1.00", &f).unwrap().1,
            None
        );
        assert!(
            parse_arms("E1-nominal-0.50", &f).is_err(),
            "not a protocol arm"
        );
        assert!(parse_arms("E1-nominal-1.00,E1-nominal-1.00", &f).is_err());
    }

    #[test]
    fn the_heaviest_arm_runs_first() {
        let mut v = arms(&[0.75, 1.0, 1.25]);
        v.sort_by_key(heaviness);
        assert_eq!(v[0].label(), "E1-tight-0.75");
        assert_eq!(v[3].label(), "E1-nominal-0.75");
        assert!(v[6..].iter().all(|a| a.start != Start::E1));
    }
}
