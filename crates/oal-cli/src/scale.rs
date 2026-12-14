//! `oal scale`: measured cost of the geometric path.
//!
//! ```text
//! oal scale [--reps N] [--seed-base S] [--cases a,b,...] [--workers W] [--out FILE]
//! ```
//!
//! Each case and repetition runs in a fresh child process (this executable with the hidden
//! `--child` option), so the peak resident set (`VmHWM` from `/proc/self/status`) belongs to
//! that one run. Engine cases resolve a manifest and run one complete episode with
//! `greedy_pull` on every node. Geometry-only cases compile a geometric parent of 1,000 or
//! 10,000 assets (topology, every inter-satellite and ground window, forecasts, role slice and
//! certificates) and also time the Earth-shadow windows of every parent asset; they build no
//! engine.
//!
//! Repetition `r` uses seed `seed_base + r`. The default base, 1,000, is the start of the
//! protocol's integration and throughput namespace. Geometric parents do not depend on the
//! seed, so repetitions differ only in run-time draws and in timing noise.
//!
//! Every line written to `--out` is one measurement on this machine at this commit, with an
//! environment header first. The summary printed on stdout is a markdown table of medians.

use oal_core::Engine;
use oal_scenario::geometry::{self, orbit, Core};
use serde_json::{json, Value};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

pub const COMMAND: &str = "scale";

const USAGE: &str = "usage: oal scale [--reps N] [--seed-base S] [--cases a,b,...] \
                     [--workers W] [--out FILE]";

/// Geometry worker threads in every case, the cap this project's runs share.
const THREADS: usize = 8;

/// An engine case: name, manifest under `scenarios/`, `--set` overrides, description.
type EngineCase = (
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static str,
);

const ENGINE_CASES: &[EngineCase] = &[
    (
        "split24",
        "split24.toml",
        &[],
        "scripted six-role split, 8 nodes, 700 s",
    ),
    (
        "shell96-roles",
        "geo-shell96-split.toml",
        &["fidelity.slice.core=roles"],
        "geometric 96-satellite parent, six-role core plus relay, stubs and stations",
    ),
    (
        "shell24-full",
        "geo-shell24-split.toml",
        &[],
        "geometric 24-satellite parent, every satellite a full node",
    ),
    (
        "shell96-full",
        "geo-shell96-split.toml",
        &[],
        "geometric 96-satellite parent, every satellite a full node",
    ),
];

/// A geometry-only case: name, planes, slots.
const GEOMETRY_CASES: &[(&str, u32, u32)] = &[("geo-1000", 25, 40), ("geo-10000", 100, 100)];

struct Opts {
    reps: u32,
    seed_base: u64,
    cases: Vec<String>,
    workers: usize,
    out: Option<PathBuf>,
    child: Option<(String, u64, u32)>,
}

fn all_cases() -> Vec<String> {
    ENGINE_CASES
        .iter()
        .map(|c| c.0)
        .chain(GEOMETRY_CASES.iter().map(|c| c.0))
        .map(String::from)
        .collect()
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        reps: 3,
        seed_base: 1000,
        cases: all_cases(),
        workers: 1,
        out: None,
        child: None,
    };
    let mut it = args.iter();
    let mut child_case = None;
    let mut seed = None;
    let mut rep = 0u32;
    while let Some(x) = it.next() {
        let mut val = |name: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match x.as_str() {
            "--reps" => o.reps = val("--reps")?.parse().map_err(|e| format!("--reps: {e}"))?,
            "--seed-base" => {
                o.seed_base = val("--seed-base")?
                    .parse()
                    .map_err(|e| format!("--seed-base: {e}"))?
            }
            "--cases" => {
                o.cases = val("--cases")?
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            }
            "--workers" => {
                o.workers = val("--workers")?
                    .parse()
                    .map_err(|e| format!("--workers: {e}"))?
            }
            "--out" => o.out = Some(PathBuf::from(val("--out")?)),
            "--child" => child_case = Some(val("--child")?),
            "--seed" => seed = Some(val("--seed")?.parse().map_err(|e| format!("--seed: {e}"))?),
            "--rep" => rep = val("--rep")?.parse().map_err(|e| format!("--rep: {e}"))?,
            s => return Err(format!("unknown argument `{s}`\n{USAGE}")),
        }
    }
    let known = all_cases();
    for c in o.cases.iter().chain(child_case.iter()) {
        if !known.contains(c) {
            return Err(format!("unknown case `{c}`; known: {}", known.join(", ")));
        }
    }
    if o.reps == 0 || o.workers == 0 {
        return Err("--reps and --workers must be positive".into());
    }
    if o.workers > THREADS {
        return Err(format!("--workers is capped at {THREADS}"));
    }
    o.child = child_case.map(|c| (c, seed.unwrap_or(o.seed_base), rep));
    Ok(o)
}

/// Peak resident set of this process in KiB.
fn peak_rss_kib() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next())
        .and_then(|v| v.parse().ok())
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn engine_case(case: &EngineCase, seed: u64) -> Result<Value, String> {
    let (name, file, sets, about) = *case;
    let path = oal_scenario::scenarios_dir().join(file);
    let t0 = Instant::now();
    let loaded = oal_scenario::load(&path, sets)?;
    let resolve_ms = ms(t0);
    let mut engine =
        Engine::new(&loaded.scenario, seed, loaded.capture).map_err(|e| e.to_string())?;
    let t1 = Instant::now();
    engine
        .run(|_| oal_policy::by_name("greedy_pull").expect("built in"))
        .map_err(|e| e.to_string())?;
    let run_ms = ms(t1);
    let sc = engine.scenario();
    let horizon_s = sc.horizon.0 as f64 / 1e6;
    let stats = engine.stats().clone();
    let summary = oal_eval::summarize(&engine);
    let run_s = run_ms / 1e3;
    Ok(json!({
        "case": name,
        "kind": "engine",
        "about": about,
        "manifest": format!("scenarios/{file}"),
        "sets": sets,
        "policy": "greedy_pull",
        "seed": seed,
        "contacts": if loaded.geometry.is_some() { "geometric" } else { "scripted" },
        "nodes": sc.nodes.len(),
        "links": sc.links.len(),
        "horizon_s": horizon_s,
        "resolve_ms": resolve_ms,
        "run_ms": run_ms,
        "events": stats.events,
        "max_round": stats.max_round,
        "decisions": stats.decisions,
        "ledger_records": engine.ledger().len(),
        "sim_s_per_wall_s": horizon_s / run_s,
        "events_per_s": stats.events as f64 / run_s,
        "split_delivered": summary.split_delivered,
        "on_time_all": summary.on_time_all,
        "digest": engine.digest().to_string(),
        "geometry_ms": loaded.geometry.as_ref().map(|g| &g.timings_ms),
    }))
}

fn geometry_case(name: &str, planes: u32, slots: u32) -> Result<Value, String> {
    let path = oal_scenario::scenarios_dir().join("geo-shell96-split.toml");
    let m = oal_scenario::Manifest::from_path(&path)?;
    let (mut spec, _, _, _, _) = geometry::spec_of(&m)?;
    let n = planes * slots;
    {
        let shell = spec
            .shells
            .first_mut()
            .ok_or("the base manifest has no shell")?;
        shell.planes = planes;
        shell.slots = slots;
    }
    // The incident is placed by the 96-satellite geometry; at other sizes its guard is not
    // meaningful, so geometry-only cases keep the chain roles and drop the incident.
    spec.incident = None;
    spec.slice.core = Core::Roles;
    spec.threads = THREADS;
    spec.name = name.into();
    let fleet_text =
        std::fs::read_to_string(oal_scenario::scenarios_dir().join("geo-fleet-96.toml"))
            .map_err(|e| e.to_string())?;
    if !fleet_text.contains("\npopulation = 96\n") {
        return Err("geo-fleet-96.toml no longer declares `population = 96`".into());
    }
    let fleet_text = fleet_text.replace("\npopulation = 96\n", &format!("\npopulation = {n}\n"));
    let fleet = fleet_sample::Fleet::parse(&fleet_text)?;

    let t0 = Instant::now();
    let compiled = geometry::compile(&spec, Some(&fleet))?;
    let compile_ms = ms(t0);

    // Earth-shadow windows of every parent asset, the illumination input a geometric power
    // model of the whole parent would need.
    let t1 = Instant::now();
    let con = orbit::Constellation::new(spec.shells.clone(), spec.irregular.clone())
        .map_err(|e| e.to_string())?;
    let assets = con.assets(spec.gravity).map_err(|e| e.to_string())?;
    let refine = orbit::Refine::new(spec.edge_tolerance_us).with_threads(THREADS);
    let shadows = orbit::shadow_windows(&assets, &spec.env, &refine, 0, spec.horizon.0)
        .map_err(|e| e.to_string())?;
    let shadow_ms = ms(t1);

    let r = &compiled.report;
    Ok(json!({
        "case": name,
        "kind": "geometry",
        "about": format!("{planes} x {slots} shell at the geo-shell96-split settings, geometry only"),
        "assets": n,
        "threads": THREADS,
        "horizon_s": spec.horizon.0 as f64 / 1e6,
        "compile_ms": compile_ms,
        "compile_stage_ms": &r.timings_ms,
        "parent_shadow_ms": shadow_ms,
        "parent_shadow_windows": shadows.len(),
        "parent_isl_windows": r.windows.get("parent_isl"),
        "parent_ground_windows": r.windows.get("parent_ground"),
        "emitted_windows": &r.windows,
        "dropped": &r.dropped,
        "nodes": r.nodes,
        "core": r.core,
        "stubs": r.stubs,
        "ghosts": r.ghosts,
        "links_isl": r.links_isl,
        "links_ground": r.links_ground,
        "certificates": &r.certificates,
        "window_digest": &r.window_digest,
    }))
}

fn child(case: &str, seed: u64, rep: u32) -> Result<String, String> {
    let t = Instant::now();
    let mut v = if let Some(c) = ENGINE_CASES.iter().find(|c| c.0 == case) {
        engine_case(c, seed)?
    } else {
        let &(name, p, s) = GEOMETRY_CASES
            .iter()
            .find(|c| c.0 == case)
            .ok_or_else(|| format!("unknown case `{case}`"))?;
        geometry_case(name, p, s)?
    };
    v["rep"] = json!(rep);
    v["wall_ms"] = json!(ms(t));
    v["peak_rss_kib"] = json!(peak_rss_kib());
    v["label"] = json!("measured");
    serde_json::to_string(&v).map_err(|e| e.to_string())
}

fn sh(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn environment() -> Value {
    let cpu = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
        s.lines()
            .find_map(|l| l.strip_prefix("model name"))
            .map(|v| v.trim_start_matches([' ', '\t', ':']).to_string())
    });
    let threads = std::thread::available_parallelism().map(|n| n.get()).ok();
    json!({
        "record": "environment",
        "label": "measured",
        "date": sh("date", &["-Iseconds"]),
        "commit": sh("git", &["rev-parse", "HEAD"]),
        "dirty": sh("git", &["status", "--porcelain"]).map(|s| !s.is_empty()),
        "rustc": sh("rustc", &["-V"]).or_else(|| {
            let home = std::env::var("HOME").ok()?;
            sh(&format!("{home}/.cargo/bin/rustc"), &["-V"])
        }),
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "cpu": cpu,
        "hardware_threads": threads,
        "loadavg_start": std::fs::read_to_string("/proc/loadavg").ok().map(|s| s.trim().to_string()),
    })
}

fn spawn(exe: &Path, case: &str, seed: u64, rep: u32) -> Result<Value, String> {
    let out = Command::new(exe)
        .args([
            COMMAND,
            "--child",
            case,
            "--seed",
            &seed.to_string(),
            "--rep",
            &rep.to_string(),
        ])
        .output()
        .map_err(|e| format!("spawn {case}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{case} rep {rep}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let line = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str(line.trim()).map_err(|e| format!("{case} rep {rep}: {e}"))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

fn table(rows: &[Value]) -> String {
    let mut s = String::from(
        "Measured, this machine, this commit (medians over repetitions).\n\n\
         | case | kind | size | reps | wall s | sim s / wall s | events / s | events | peak RSS MiB |\n\
         |---|---|---|---|---|---|---|---|---|\n",
    );
    let mut names: Vec<&str> = Vec::new();
    for r in rows {
        if let Some(c) = r["case"].as_str() {
            if !names.contains(&c) {
                names.push(c);
            }
        }
    }
    for name in names {
        let of: Vec<&Value> = rows.iter().filter(|r| r["case"] == name).collect();
        let col = |k: &str| median(of.iter().filter_map(|r| r[k].as_f64()).collect());
        let kind = of[0]["kind"].as_str().unwrap_or("");
        let size = if kind == "engine" {
            format!("{} nodes", of[0]["nodes"])
        } else {
            format!("{} assets", of[0]["assets"])
        };
        let dash = |x: f64| {
            if x.is_nan() {
                "-".to_string()
            } else {
                format!("{x:.0}")
            }
        };
        s += &format!(
            "| {name} | {kind} | {size} | {} | {:.3} | {} | {} | {} | {:.1} |\n",
            of.len(),
            col("wall_ms") / 1e3,
            dash(col("sim_s_per_wall_s")),
            dash(col("events_per_s")),
            dash(col("events")),
            col("peak_rss_kib") / 1024.0,
        );
    }
    s
}

fn parent(o: &Opts) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut jobs: Vec<(String, u64, u32)> = Vec::new();
    for c in &o.cases {
        for r in 0..o.reps {
            jobs.push((c.clone(), o.seed_base + r as u64, r));
        }
    }
    let env = environment();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<(usize, Result<Value, String>)>> = Default::default();
    std::thread::scope(|s| {
        for _ in 0..o.workers.min(jobs.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((c, seed, rep)) = jobs.get(i) else {
                    break;
                };
                let r = spawn(&exe, c, *seed, *rep);
                eprintln!(
                    "oal scale: {c} rep {rep} {}",
                    if r.is_ok() { "done" } else { "FAILED" }
                );
                results.lock().expect("no poisoning").push((i, r));
            });
        }
    });
    let mut results = results.into_inner().expect("no poisoning");
    results.sort_by_key(|r| r.0);
    let mut rows = Vec::new();
    for (_, r) in results {
        let mut v = r?;
        v["workers"] = json!(o.workers);
        rows.push(v);
    }
    let mut env = env;
    env["workers"] = json!(o.workers);
    env["loadavg_end"] = json!(std::fs::read_to_string("/proc/loadavg")
        .ok()
        .map(|s| s.trim().to_string()));
    if let Some(path) = &o.out {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for v in std::iter::once(&env).chain(&rows) {
            writeln!(f, "{v}").map_err(|e| e.to_string())?;
        }
    }
    Ok(format!(
        "{}\n{}",
        serde_json::to_string(&env).map_err(|e| e.to_string())?,
        table(&rows)
    ))
}

/// Entry point for `oal scale ...`.
pub fn cli(args: &[String]) -> Result<String, String> {
    let o = parse(args)?;
    match &o.child {
        Some((case, seed, rep)) => child(case, *seed, *rep),
        None => parent(&o),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parses_scale_options() {
        let o = parse(&args("--reps 2 --cases split24,geo-1000 --workers 4")).unwrap();
        assert_eq!((o.reps, o.seed_base, o.workers), (2, 1000, 4));
        assert_eq!(o.cases, vec!["split24", "geo-1000"]);
        assert!(o.child.is_none());
        let o = parse(&args("--child shell24-full --seed 1001 --rep 1")).unwrap();
        assert_eq!(o.child, Some(("shell24-full".into(), 1001, 1)));
        assert!(parse(&args("--cases nope")).is_err());
        assert!(parse(&args("--workers 9")).is_err());
        assert!(parse(&args("--reps 0")).is_err());
    }

    #[test]
    fn a_child_measures_one_engine_case() {
        let line = child("split24", 1000, 0).unwrap();
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["kind"], "engine");
        assert_eq!(v["contacts"], "scripted");
        assert!(v["events"].as_u64().unwrap() > 0);
        assert!(v["peak_rss_kib"].as_u64().unwrap() > 0);
    }

    #[test]
    fn medians_and_the_table() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0]), 2.5);
        let rows = vec![
            json!({"case": "a", "kind": "engine", "nodes": 8, "wall_ms": 10.0,
                   "sim_s_per_wall_s": 5.0, "events_per_s": 7.0, "events": 3, "peak_rss_kib": 2048}),
            json!({"case": "g", "kind": "geometry", "assets": 1000, "wall_ms": 20.0,
                   "peak_rss_kib": 1024}),
        ];
        let t = table(&rows);
        assert!(t.starts_with("Measured, this machine"));
        assert!(t.contains("| a | engine | 8 nodes | 1 | 0.010 | 5 | 7 | 3 | 2.0 |"));
        assert!(t.contains("| g | geometry | 1000 assets | 1 | 0.020 | - | - | - | 1.0 |"));
    }
}
