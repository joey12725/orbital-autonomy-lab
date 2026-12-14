//! The oal command line.
//!
//! ```text
//! oal run <manifest> [--policy NAME] [--seed N] [--set key=value]... [--trace DIR]
//! oal trace verify|window|bundle DIR ...
//! ```
//!
//! `run` resolves the manifest, runs one episode with the manifest's rule policies (or `NAME`
//! for every node), and prints a JSON summary. `--trace DIR` writes an `oal.trace/1` directory
//! (see `oal_eval::trace`). `oal trace` is in `trace_cmd.rs`.

mod trace_cmd;

use oal_core::{Capture, Engine};
use serde::Serialize;
use std::path::PathBuf;
use std::process::ExitCode;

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

#[derive(Serialize)]
struct Output<'a> {
    manifest: String,
    seed: u64,
    policy: &'a oal_scenario::PolicySpec,
    digests: &'a oal_scenario::Digests,
    params: &'a std::collections::BTreeMap<String, i64>,
    summary: oal_eval::Summary,
}

fn run(a: Args) -> Result<String, String> {
    let mut loaded = oal_scenario::load(&a.manifest, &a.sets)?;
    if let Some(p) = &a.policy {
        oal_policy::by_name(p).ok_or_else(|| {
            format!(
                "unknown policy `{p}`; known: {}",
                oal_policy::NAMES.join(", ")
            )
        })?;
        loaded.policy = oal_scenario::PolicySpec {
            default: p.clone(),
            roles: Default::default(),
        };
    }
    let mut engine =
        Engine::new(&loaded.scenario, a.seed, loaded.capture).map_err(|e| e.to_string())?;
    let recorder = match &a.trace {
        Some(_) => Some(oal_eval::trace::Recorder::attach(
            &mut engine,
            Capture::Full,
        )?),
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
    if let (Some(dir), Some(r)) = (&a.trace, recorder) {
        let meta = trace_cmd::meta(&a.manifest, &loaded, &loaded.policy);
        r.finish(&engine, &meta)?.write_dir(dir)?;
    }
    let out = Output {
        manifest: a.manifest.display().to_string(),
        seed: a.seed,
        policy: &loaded.policy,
        digests: &loaded.digests,
        params: &loaded.params,
        summary: oal_eval::summarize(&engine),
    };
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.split_first() {
        Some((cmd, rest)) if cmd == "trace" => trace_cmd::run(rest),
        _ => parse(args.into_iter()).and_then(run),
    };
    match result {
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
}
