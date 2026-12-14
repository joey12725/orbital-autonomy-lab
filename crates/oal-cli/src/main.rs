//! The oal command line.
//!
//! ```text
//! oal run <manifest> [--policy NAME] [--seed N] [--set key=value]... [--trace DIR]
//! ```
//!
//! `run` resolves the manifest, runs one episode with the manifest's rule policies (or `NAME`
//! for every node), and prints a JSON summary. `--trace DIR` writes an `oal.trace/1` directory:
//! `header.json`, `events.jsonl` (one ledger record per line) and `decisions.jsonl` (record,
//! menu, choice, delay and outcome per decision).
//!
//! `sweep` and `tune` run randomized scenario families in parallel; see [`sweep`].

use oal_core::{Capture, DecisionTrace, Engine, Record, Sink};
use serde::Serialize;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

mod sweep;

const USAGE: &str =
    "usage: oal run <manifest> [--policy NAME] [--seed N] [--set key=value]... [--trace DIR]";

struct Args {
    manifest: PathBuf,
    policy: Option<String>,
    seed: u64,
    sets: Vec<String>,
    trace: Option<PathBuf>,
}

fn parse(mut it: impl Iterator<Item = String>) -> Result<Args, String> {
    match it.next().as_deref() {
        Some("run") => {}
        Some(x) => return Err(format!("unknown command `{x}`\n{USAGE}")),
        None => return Err(USAGE.into()),
    }
    let mut manifest = None;
    let mut a = Args {
        manifest: PathBuf::new(),
        policy: None,
        seed: 0,
        sets: Vec::new(),
        trace: None,
    };
    while let Some(x) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match x.as_str() {
            "--policy" => a.policy = Some(val("--policy")?),
            "--seed" => a.seed = val("--seed")?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--set" => a.sets.push(val("--set")?),
            "--trace" => a.trace = Some(PathBuf::from(val("--trace")?)),
            s if s.starts_with("--") => return Err(format!("unknown option `{s}`\n{USAGE}")),
            s if manifest.is_none() => manifest = Some(PathBuf::from(s)),
            s => return Err(format!("unexpected argument `{s}`")),
        }
    }
    a.manifest = manifest.ok_or_else(|| USAGE.to_string())?;
    Ok(a)
}

/// Writes committed records and decision traces as JSON lines.
struct TraceSink {
    out: Arc<Mutex<TraceFiles>>,
}

struct TraceFiles {
    events: BufWriter<File>,
    decisions: BufWriter<File>,
    error: Option<String>,
}

impl TraceFiles {
    fn line<T: Serialize>(w: &mut BufWriter<File>, v: &T, error: &mut Option<String>) {
        if error.is_some() {
            return;
        }
        let r = serde_json::to_writer(&mut *w, v)
            .map_err(|e| e.to_string())
            .and_then(|_| w.write_all(b"\n").map_err(|e| e.to_string()));
        if let Err(e) = r {
            *error = Some(e);
        }
    }
}

impl Sink for TraceSink {
    fn record(&mut self, r: &Record) {
        let mut f = self.out.lock().expect("trace lock");
        let f = &mut *f;
        TraceFiles::line(&mut f.events, r, &mut f.error);
    }
    fn decision(&mut self, d: &DecisionTrace) {
        let mut f = self.out.lock().expect("trace lock");
        let f = &mut *f;
        TraceFiles::line(&mut f.decisions, d, &mut f.error);
    }
}

#[derive(Serialize)]
struct Header<'a> {
    schema: &'static str,
    label: String,
    units: serde_json::Value,
    time_origin_us: i64,
    seed: u64,
    policy: &'a oal_scenario::PolicySpec,
    digests: &'a oal_scenario::Digests,
    chain_head: String,
    records: usize,
}

#[derive(Serialize)]
struct Output<'a> {
    manifest: String,
    seed: u64,
    policy: &'a oal_scenario::PolicySpec,
    digests: &'a oal_scenario::Digests,
    params: &'a std::collections::BTreeMap<String, i64>,
    summary: oal_eval::Summary,
    /// Incident scores, when the scenario has operations.
    #[serde(skip_serializing_if = "Option::is_none")]
    incident: Option<oal_eval::incident::IncidentSummary>,
}

fn open(dir: &Path, name: &str) -> Result<BufWriter<File>, String> {
    File::create(dir.join(name))
        .map(BufWriter::new)
        .map_err(|e| format!("{}: {e}", dir.join(name).display()))
}

fn run(a: Args) -> Result<String, String> {
    let mut loaded = oal_scenario::load(&a.manifest, &a.sets)?;
    if let Some(p) = &a.policy {
        oal_policy::by_name(p).ok_or_else(|| {
            format!(
                "unknown policy `{p}`; known: {}",
                oal_policy::NAMES
                    .iter()
                    .chain(&oal_policy::INCIDENT_NAMES)
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        loaded.policy = oal_scenario::PolicySpec {
            default: p.clone(),
            roles: Default::default(),
        };
    }
    let capture = if a.trace.is_some() {
        Capture::Full
    } else {
        loaded.capture
    };
    let mut engine = Engine::new(&loaded.scenario, a.seed, capture).map_err(|e| e.to_string())?;
    let files = match &a.trace {
        Some(dir) => {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let f = Arc::new(Mutex::new(TraceFiles {
                events: open(dir, "events.jsonl")?,
                decisions: open(dir, "decisions.jsonl")?,
                error: None,
            }));
            engine.set_sink(Box::new(TraceSink { out: f.clone() }));
            Some(f)
        }
        None => None,
    };
    let spec = loaded.policy.clone();
    let mut unknown = None;
    engine
        .run(|info| {
            let name = spec.for_role(&info.role);
            oal_policy::by_name(name).unwrap_or_else(|| {
                unknown.get_or_insert_with(|| name.to_string());
                oal_policy::by_name("local_only").expect("built in")
            })
        })
        .map_err(|e| e.to_string())?;
    if let Some(name) = unknown {
        return Err(format!("unknown policy `{name}` in the manifest"));
    }
    if let (Some(dir), Some(f)) = (&a.trace, files) {
        let mut f = f.lock().expect("trace lock");
        f.events.flush().map_err(|e| e.to_string())?;
        f.decisions.flush().map_err(|e| e.to_string())?;
        if let Some(e) = &f.error {
            return Err(format!("trace: {e}"));
        }
        let header = Header {
            schema: "oal.trace/1",
            label: loaded.scenario.name.clone(),
            units: serde_json::json!({ "time": "us", "bytes": "B", "work": "micro reference jobs", "energy": "uJ", "power": "mW" }),
            time_origin_us: 0,
            seed: a.seed,
            policy: &loaded.policy,
            digests: &loaded.digests,
            chain_head: engine.digest().to_string(),
            records: engine.ledger().len(),
        };
        let text = serde_json::to_string_pretty(&header).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("header.json"), text + "\n").map_err(|e| e.to_string())?;
    }
    let out = Output {
        manifest: a.manifest.display().to_string(),
        seed: a.seed,
        policy: &loaded.policy,
        digests: &loaded.digests,
        params: &loaded.params,
        summary: oal_eval::summarize(&engine),
        incident: oal_eval::incident::summarize(&engine),
    };
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1).peekable();
    if let Some(cmd) = args.next_if(|c| sweep::COMMANDS.contains(&c.as_str())) {
        return match sweep::cli(&cmd, args) {
            Ok(s) => {
                println!("{s}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("oal: {e}");
                ExitCode::FAILURE
            }
        };
    }
    match parse(args).and_then(run) {
        Ok(s) => {
            println!("{s}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("oal: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Result<Args, String> {
        parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn parses_run_options() {
        let a = args("run m.toml --policy local_only --seed 9 --set a.b=1 --set c.d=x --trace t")
            .unwrap();
        assert_eq!(a.manifest, PathBuf::from("m.toml"));
        assert_eq!(a.policy.as_deref(), Some("local_only"));
        assert_eq!(a.seed, 9);
        assert_eq!(a.sets, vec!["a.b=1", "c.d=x"]);
        assert_eq!(a.trace, Some(PathBuf::from("t")));
        assert!(args("walk m.toml").is_err());
        assert!(args("run").is_err());
        assert!(args("run m.toml --seed").is_err());
    }

    #[test]
    fn runs_the_split_fixture() {
        let manifest = oal_scenario::scenarios_dir().join("split24.toml");
        let a = Args {
            manifest,
            policy: Some("static_split".into()),
            seed: 1,
            sets: vec!["scenario.params.return_window_s=10".into()],
            trace: None,
        };
        let out: serde_json::Value = serde_json::from_str(&run(a).unwrap()).unwrap();
        assert_eq!(out["summary"]["split_delivered"], 10);
        assert_eq!(out["params"]["return_window_s"], 10);
    }

    #[test]
    fn runs_job42_with_a_hidden_case_and_reports_incident_scores() {
        let a = args("run m.toml --policy query-deadline --set hidden=late").unwrap();
        let a = Args {
            manifest: oal_scenario::scenarios_dir().join("job42.toml"),
            ..a
        };
        let out: serde_json::Value = serde_json::from_str(&run(a).unwrap()).unwrap();
        let inc = &out["incident"];
        // The deadline rule's copy to F is staged at minute 119 and credited at 02:00:26.
        assert_eq!(inc["delivery"]["first_staged_s"]["42"], 7140.0);
        assert_eq!(inc["delivery"]["credited_at_s"]["42"], 7226.0);
        assert_eq!(inc["reconciliation"]["rejected_stale_commands"], 1);
        assert_eq!(inc["operator"]["review_requests"], 1);
        // The split fixture has no operations and prints no incident block.
        let split = Args {
            manifest: oal_scenario::scenarios_dir().join("split24.toml"),
            policy: Some("greedy_pull".into()),
            seed: 1,
            sets: vec![],
            trace: None,
        };
        let out: serde_json::Value = serde_json::from_str(&run(split).unwrap()).unwrap();
        assert!(out.get("incident").is_none());
    }
}
