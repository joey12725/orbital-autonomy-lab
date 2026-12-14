//! `oal-mission`: Experiment E (protocol OAL-CPU-01, section 6) on the 96-node parent under
//! scripted periodic illumination.
//!
//! ```text
//! oal-mission run   --seeds dev|eval|A..B|a,b,c [--arms all|e1|LABEL,..] [--workers N]
//!                   --out DIR [--config FILE] [--frozen FILE] [--warm-cycles K] [--scored]
//! oal-mission episode --seed S [--arm LABEL] [--config FILE]
//! ```
//!
//! `run` is resumable: each finished arm is appended to `DIR/rows.jsonl` (one JSON object per
//! line, no timing), its trajectory to `DIR/trajectories.jsonl` and its measured cost to
//! `DIR/timing.jsonl`; arms already in `rows.jsonl` are skipped. `DIR/run.json` records the
//! configuration digest, placement rule and its source, seeds, arms, worker count, revision and
//! host, and keeps one entry per invocation with its start and stop times. Rows depend only on
//! the inputs, never on the worker count or the order arms finish.
//!
//! Every row and E1 warm-up attempt carries a run fingerprint over the build, the configuration
//! digest, the placement rule, the warm-up override and the generator and rules revisions (see
//! `crates/oal-cli/src/provenance.rs`). A rerun refuses a directory holding any row or attempt
//! it would not have written itself.
//!
//! Held-out evaluation seeds run only with `--scored`, which also demands a clean tree, the
//! committed configuration and no warm-up override.

#[path = "../provenance.rs"]
mod provenance;

use oal_core::Scenario;
use oal_eval::mission::{run_arm, Plan};
use oal_scenario::mission_gen::{
    arms, dev_seeds, eval_seeds, generate, placement_rule, Arm, Config, Parent, Start,
};
use provenance::Build;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

struct Opts {
    seeds: Vec<u64>,
    split: String,
    arms: Vec<Arm>,
    workers: usize,
    out: PathBuf,
    config: PathBuf,
    frozen: PathBuf,
    warm: Option<u32>,
    scored: bool,
}

fn repo() -> PathBuf {
    provenance::repo()
}

/// The row schema tag of `rows.jsonl` and of the rows inside `attempts.jsonl`.
const ROW_SCHEMA: &str = "oal.mission.row/1";

/// The run fingerprint every row of this invocation carries.
fn run_fingerprint(b: &Build, cfg: &Config, rule: &str, warm: Option<u32>) -> String {
    let placement = oal_policy::Spec::parse(rule).map_or(rule.to_string(), |s| s.canonical());
    provenance::fingerprint(
        b,
        &provenance::schema_digest(ROW_SCHEMA, &()),
        &[
            ("config_digest", &cfg.digest.to_string()),
            ("placement", &placement),
            ("warm_override", &format!("{warm:?}")),
            (
                "generator_revision",
                oal_scenario::mission_gen::GENERATOR_REVISION,
            ),
            ("rules_revision", oal_policy::rules::RULES_REVISION),
        ],
    )
}

/// Refuses a file holding any row (found by `row_of` in each line) without `want`.
fn check_rows(
    path: &Path,
    want: &str,
    b: &Build,
    row_of: impl Fn(&Value) -> &Value,
) -> Result<(), String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(());
    };
    for (n, l) in text.lines().enumerate() {
        let Ok(v) = serde_json::from_str::<Value>(l) else {
            continue;
        };
        provenance::check_row(path, n + 1, row_of(&v), Ok(want.to_string()), b)?;
    }
    Ok(())
}

fn parse_seeds(s: &str) -> Result<(Vec<u64>, String), String> {
    match s {
        "dev" => Ok((dev_seeds().collect(), "dev".into())),
        "eval" => Ok((eval_seeds().collect(), "eval".into())),
        _ => {
            let v: Vec<u64> = if let Some((a, b)) = s.split_once("..") {
                let a: u64 = a.parse().map_err(|_| format!("bad seed range `{s}`"))?;
                let b: u64 = b.parse().map_err(|_| format!("bad seed range `{s}`"))?;
                (a..b).collect()
            } else {
                s.split(',')
                    .map(|x| x.trim().parse().map_err(|_| format!("bad seed `{x}`")))
                    .collect::<Result<_, _>>()?
            };
            let split = if v.iter().all(|x| dev_seeds().contains(x)) {
                "dev"
            } else if v.iter().all(|x| eval_seeds().contains(x)) {
                "eval"
            } else {
                "other"
            };
            Ok((v, split.into()))
        }
    }
}

fn parse_arms(s: &str, factors: &[f64]) -> Result<Vec<Arm>, String> {
    let all = arms(factors);
    match s {
        "all" => Ok(all),
        "e1" => Ok(all.into_iter().filter(|a| a.start == Start::E1).collect()),
        _ => s
            .split(',')
            .map(|x| Arm::parse(x.trim()).ok_or_else(|| format!("bad arm `{x}`")))
            .collect(),
    }
}

fn opts(args: &[String]) -> Result<Opts, String> {
    let mut seeds = None;
    let mut arms_s = "all".to_string();
    let mut workers = 1usize;
    let mut out = None;
    let mut config = repo().join("scenarios/mission-e.toml");
    let mut frozen = repo().join("experiments/program/frozen/rstar.json");
    let mut warm = None;
    let mut scored = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--seeds" => seeds = Some(val()?),
            "--arms" => arms_s = val()?,
            "--workers" => workers = val()?.parse().map_err(|_| "bad --workers")?,
            "--out" => out = Some(PathBuf::from(val()?)),
            "--config" => config = PathBuf::from(val()?),
            "--frozen" => frozen = PathBuf::from(val()?),
            "--warm-cycles" => warm = Some(val()?.parse().map_err(|_| "bad --warm-cycles")?),
            "--scored" => scored = true,
            x => return Err(format!("unknown option `{x}`")),
        }
    }
    let cfg = Config::from_path(&config)?;
    let (seeds, split) = parse_seeds(&seeds.ok_or("--seeds is required")?)?;
    let touches_eval = seeds.iter().any(|s| eval_seeds().contains(s));
    if touches_eval && !scored {
        return Err(
            "held-out evaluation seeds run only with --scored (the frozen scored run)".into(),
        );
    }
    if scored {
        if split != "eval" {
            return Err("--scored takes exactly the evaluation seeds".into());
        }
        if warm.is_some()
            || config != repo().join("scenarios/mission-e.toml")
            || frozen != repo().join("experiments/program/frozen/rstar.json")
        {
            return Err("the scored run uses the committed configuration unchanged".into());
        }
        if tree_dirty() {
            return Err("the scored run needs a clean, committed tree".into());
        }
    }
    Ok(Opts {
        seeds,
        split,
        arms: parse_arms(&arms_s, &cfg.mission.battery_factors)?,
        workers: workers.max(1),
        out: out.ok_or("--out is required")?,
        config,
        frozen,
        warm,
        scored,
    })
}

fn load_config(o: &Opts) -> Result<Config, String> {
    let mut cfg = Config::from_path(&o.config)?;
    if let Some(k) = o.warm {
        cfg.mission.warm_cycles = k;
        cfg.mission.warm_ladder = vec![k];
    }
    Ok(cfg)
}

/// CPU seconds this process has used (user + system), from `/proc/self/stat` at 100 ticks per
/// second; `None` off Linux.
fn process_cpu_s() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rest = &s[s.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let utime: f64 = f.get(11)?.parse().ok()?;
    let stime: f64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) / 100.0)
}

/// CPU seconds of the calling thread, from `/proc/thread-self/stat`.
fn thread_cpu_s() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
    let rest = &s[s.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let utime: f64 = f.get(11)?.parse().ok()?;
    let stime: f64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) / 100.0)
}

/// Peak resident set of this process, MiB, from `/proc/self/status`; `None` off Linux.
fn peak_rss_mib() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

/// Whether the working tree has uncommitted changes outside `out`.
fn tree_dirty() -> bool {
    std::process::Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(repo())
        .output()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(true)
}

fn git_rev() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo())
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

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
    rule: &str,
    split: &str,
) -> Result<ArmOut, String> {
    let wall = Instant::now();
    let cpu0 = thread_cpu_s();
    let ep = generate(cfg, parent, arm)?;
    let plan: Plan =
        serde_json::from_value(serde_json::to_value(&ep.layout).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let build_s = wall.elapsed().as_secs_f64();
    let sc: &Scenario = &ep.scenario;
    let spec = rule.to_string();
    let run = run_arm(sc, &plan, parent.seed, |_| {
        oal_policy::by_name(&spec).expect("placement rule resolves")
    })?;
    let wall_s = wall.elapsed().as_secs_f64();
    let cpu_s = match (cpu0, thread_cpu_s()) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let key = json!({"seed": parent.seed, "arm": arm.label()});
    let mut row = json!({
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
            "at_incident": run.convergence.at_incident,
            "reason": run.convergence.reason,
            "checks": run.convergence.checks,
        },
        "island_at_cut": run.island_at_cut,
        "island_at_cut_end": run.island_at_cut_end,
        "digest": run.digest,
        "events": run.events,
        "records": run.records,
        "decisions": run.decisions,
    });
    // Starting usable energy above reserve for the island (E3 disclosure).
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
    row["island_initial_usable_kwh"] = json!(usable);
    let trajectory = json!({
        "seed": parent.seed,
        "arm": arm.label(),
        "evidence": "simulated",
        "boundaries_s": run.boundaries.iter().map(|b| b.at.0 as f64 / 1e6).collect::<Vec<_>>(),
        "ticks": run.trajectory,
    });
    let timing = json!({
        "seed": key["seed"],
        "arm": key["arm"],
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

fn existing(path: &Path) -> BTreeSet<(u64, String)> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return BTreeSet::new();
    };
    text.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| Some((v["seed"].as_u64()?, v["arm"].as_str()?.to_string())))
        .collect()
}

fn append(path: &Path, v: &Value) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writeln!(f, "{v}").map_err(|e| e.to_string())
}

/// Reads `(seed, arm, warm) -> (row, trajectory)` from the E1 attempt file.
fn attempts(path: &Path) -> BTreeMap<(u64, String, u32), (Value, Value)> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    text.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| {
            let key = (
                v["seed"].as_u64()?,
                v["arm"].as_str()?.to_string(),
                v["warm"].as_u64()? as u32,
            );
            Some((key, (v["row"].clone(), v["trajectory"].clone())))
        })
        .collect()
}

/// One unit of work: an arm of a parent at an E1 warm-up rung (`None` for E2 and E3).
#[derive(Clone, Copy)]
struct Task {
    seed: u64,
    arm: Arm,
    warm: Option<u32>,
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let o = opts(args)?;
    let cfg = load_config(&o)?;
    let (rule, source) = placement_rule(&cfg, &o.frozen)?;
    if oal_policy::by_name(&rule).is_none() {
        return Err(format!("placement rule `{rule}` does not resolve"));
    }
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let rows = o.out.join("rows.jsonl");
    let attempt_file = o.out.join("attempts.jsonl");
    let build = Build::current();
    let fp = run_fingerprint(&build, &cfg, &rule, o.warm);
    check_rows(&rows, &fp, &build, |v| v)?;
    check_rows(&attempt_file, &fp, &build, |v| &v["row"])?;
    let done = existing(&rows);
    let ladder = cfg.mission.warm_ladder.clone();
    let e1: Vec<Arm> = o
        .arms
        .iter()
        .copied()
        .filter(|a| a.start == Start::E1)
        .collect();
    let others: Vec<Task> = o
        .seeds
        .iter()
        .flat_map(|s| o.arms.iter().map(move |a| (*s, *a)))
        .filter(|(s, a)| a.start != Start::E1 && !done.contains(&(*s, a.label())))
        .map(|(seed, arm)| Task {
            seed,
            arm,
            warm: None,
        })
        .collect();
    let mut pending: Vec<u64> = o
        .seeds
        .iter()
        .copied()
        .filter(|s| e1.iter().any(|a| !done.contains(&(*s, a.label()))))
        .collect();
    eprintln!(
        "{} E2/E3 arms and the E1 arms of {} parents to run ({} rows already done), {} workers, \
         warm-up ladder {ladder:?}, placement `{rule}` from {source}",
        others.len(),
        pending.len(),
        done.len(),
        o.workers
    );
    let parents: Vec<Parent> = o
        .seeds
        .iter()
        .map(|s| Parent::resolve(&cfg, *s))
        .collect::<Result<_, _>>()?;
    let manifest = json!({
        "experiment": "E",
        "protocol": "OAL-CPU-01 section 6",
        "evidence": "simulated",
        "split": o.split,
        "scored": o.scored,
        "tree_dirty": tree_dirty(),
        "illumination": oal_scenario::mission_gen::ILLUMINATION_LABEL,
        "generator": oal_scenario::mission_gen::GENERATOR_REVISION,
        "config": o.config.display().to_string(),
        "config_digest": cfg.digest.to_string(),
        "warm_ladder": ladder,
        "warm_override": o.warm,
        "placement": rule,
        "placement_source": source,
        "seeds": o.seeds,
        "arms": o.arms.iter().map(|a| a.label()).collect::<Vec<_>>(),
        "workers": o.workers,
        "revision": git_rev(),
        "provenance": { "build": build.json(), "row_schema": ROW_SCHEMA, "run_fingerprint": fp },
        "host_threads": std::thread::available_parallelism().map_or(0, |n| n.get()),
        "parents": parents.iter().map(|p| json!({
            "seed": p.seed,
            "plane": p.plane,
            "first_slot": p.first,
            "assets": p.slots.iter().map(|s| s.asset).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    });
    let run_json = o.out.join("run.json");
    provenance::write_manifest(
        &run_json,
        manifest,
        json!({ "start_utc": provenance::utc_now(), "workers": o.workers, "build": build.json() }),
    )?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.workers)
        .build()
        .map_err(|e| e.to_string())?;
    let lock = Mutex::new(attempts(&attempt_file));
    let wall = Instant::now();
    let cpu0 = process_cpu_s();
    let mut errors: Vec<String> = Vec::new();
    let mut ran = 0usize;
    for (rung, &k) in ladder.iter().enumerate() {
        let mut tasks: Vec<Task> = Vec::new();
        {
            let have = lock.lock().expect("lock");
            for s in &pending {
                for a in &e1 {
                    if !have.contains_key(&(*s, a.label(), k)) {
                        tasks.push(Task {
                            seed: *s,
                            arm: *a,
                            warm: Some(k),
                        });
                    }
                }
            }
        }
        if rung == 0 {
            tasks.extend(others.iter().copied());
        }
        ran += tasks.len();
        let rung_cfg = cfg.with_warm(k);
        let errs: Vec<String> = pool.install(|| {
            tasks
                .par_iter()
                .filter_map(|t| {
                    let parent = parents.iter().find(|p| p.seed == t.seed).expect("resolved");
                    let mut out = match run_one(&rung_cfg, parent, t.arm, &rule, &o.split) {
                        Ok(out) => out,
                        Err(e) => return Some(format!("{} {}: {e}", t.seed, t.arm.label())),
                    };
                    out.row["run_fingerprint"] = json!(fp);
                    let mut have = lock.lock().expect("lock");
                    let mut timing = out.timing.clone();
                    timing["warm"] = json!(t.warm);
                    let r = append(&o.out.join("timing.jsonl"), &timing).and_then(|_| {
                        if let Some(w) = t.warm {
                            have.insert(
                                (t.seed, t.arm.label(), w),
                                (out.row.clone(), out.trajectory.clone()),
                            );
                            append(
                                &attempt_file,
                                &json!({"seed": t.seed, "arm": t.arm.label(), "warm": w,
                                        "row": out.row, "trajectory": out.trajectory}),
                            )
                        } else {
                            append(&o.out.join("trajectories.jsonl"), &out.trajectory)
                                .and_then(|_| append(&rows, &out.row))
                        }
                    });
                    eprintln!(
                        "{} {} (warm {:?}): share {:.4}, converged at incident {}, wall {:.1}s",
                        t.seed,
                        t.arm.label(),
                        t.warm,
                        out.row["split_share"].as_f64().unwrap_or(f64::NAN),
                        out.row["convergence"]["at_incident"],
                        out.timing["wall_s"].as_f64().unwrap_or(0.0)
                    );
                    r.err()
                })
                .collect()
        });
        errors.extend(errs);
        // Promote every parent whose six E1 arms all converged at this rung, or that has reached
        // the last rung.
        let have = lock.lock().expect("lock");
        let last = rung + 1 == ladder.len();
        let mut next = Vec::new();
        for s in pending {
            let got: Option<Vec<&(Value, Value)>> =
                e1.iter().map(|a| have.get(&(s, a.label(), k))).collect();
            let Some(got) = got else {
                continue; // an arm failed; reported below
            };
            let converged = got
                .iter()
                .all(|(r, _)| r["convergence"]["at_incident"].as_bool() == Some(true));
            if !(converged || last) {
                next.push(s);
                continue;
            }
            for (a, (row, traj)) in e1.iter().zip(got) {
                if done.contains(&(s, a.label())) {
                    continue;
                }
                let mut row = row.clone();
                row["warm_trail"] = json!(ladder[..=rung]);
                row["warm_ladder_exhausted"] = json!(!converged);
                append(&o.out.join("trajectories.jsonl"), traj)?;
                append(&rows, &row)?;
            }
        }
        pending = next;
        if pending.is_empty() {
            break;
        }
    }
    let wall_s = wall.elapsed().as_secs_f64();
    let cpu = match (cpu0, process_cpu_s()) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let summary = json!({
        "evidence": "measured",
        "arms_run": ran,
        "errors": errors.len(),
        "workers": o.workers,
        "wall_s": wall_s,
        "process_cpu_s": cpu,
        "cpu_s_per_arm": cpu.map(|c| c / ran.max(1) as f64),
        "peak_rss_mib": peak_rss_mib(),
    });
    append(&o.out.join("batches.jsonl"), &summary)?;
    provenance::finish_invocation(
        &run_json,
        None,
        json!({ "stop_utc": provenance::utc_now(), "summary": summary }),
    )?;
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
