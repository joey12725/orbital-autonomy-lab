//! `oal trace`: verify an exported trace, cut a cinematic window, bundle a trace for the viewer.
//!
//! ```text
//! oal trace verify DIR
//! oal trace window DIR --from SECONDS --to SECONDS --actors A,B,C [--out FILE]
//! oal trace bundle DIR [--name NAME]
//! ```
//!
//! `verify` recomputes the ledger chain from `events.jsonl` and compares it with `header.json`.
//! `window` writes the `window.json` format `experiments/replay/render.py` reads (to stdout
//! unless `--out` is given). `bundle` writes `DIR/trace.js`, the trace's files as JavaScript
//! strings, so `views/index.html` can open the trace from a local `<script>` without a server.

use oal_eval::trace::{self, Trace, TraceMeta, WindowRequest};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const USAGE: &str = "usage: oal trace verify DIR
       oal trace window DIR --from SECONDS --to SECONDS --actors A,B,C [--out FILE]
       oal trace bundle DIR [--name NAME]";

/// What the manifest says about the run, for `header.json`.
pub fn meta(
    manifest: &Path,
    loaded: &oal_scenario::Loaded,
    policy: &oal_scenario::PolicySpec,
) -> TraceMeta {
    let d = &loaded.digests;
    let manifest_digests = [
        ("scenario", d.scenario),
        ("population", d.population),
        ("fidelity", d.fidelity),
        ("policy", d.policy),
        ("capture", d.capture),
        ("physics", d.physics),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let parsed = oal_scenario::Manifest::from_path(manifest).ok();
    let fleet = parsed.as_ref().and_then(|m| {
        m.blocks
            .get("population")?
            .get("fleet")?
            .as_str()
            .map(|s| (s.to_string(), m.base_dir.join(s)))
    });
    let fleet_assets = fleet.as_ref().and_then(|(_, path)| {
        let text = std::fs::read_to_string(path).ok()?;
        fleet_sample::Fleet::parse(&text)
            .ok()
            .map(|f| f.count() as u64)
    });
    TraceMeta {
        manifest: manifest
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        policy: serde_json::to_value(policy).unwrap_or(serde_json::Value::Null),
        params: loaded.params.clone(),
        manifest_digests,
        fleet: fleet.map(|(s, _)| s),
        fleet_assets,
    }
}

fn flags(rest: &[String]) -> Result<(PathBuf, BTreeMap<String, String>), String> {
    let mut dir = None;
    let mut opts = BTreeMap::new();
    let mut it = rest.iter();
    while let Some(x) = it.next() {
        if let Some(name) = x.strip_prefix("--") {
            let v = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
            opts.insert(name.to_string(), v.clone());
        } else if dir.is_none() {
            dir = Some(PathBuf::from(x));
        } else {
            return Err(format!("unexpected argument `{x}`\n{USAGE}"));
        }
    }
    Ok((dir.ok_or_else(|| USAGE.to_string())?, opts))
}

fn only(opts: &BTreeMap<String, String>, allowed: &[&str]) -> Result<(), String> {
    match opts.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!("unknown option `--{k}`\n{USAGE}")),
        None => Ok(()),
    }
}

/// Runs `oal trace ...` with the arguments after `trace`.
pub fn run(args: &[String]) -> Result<String, String> {
    let (cmd, rest) = args.split_first().ok_or_else(|| USAGE.to_string())?;
    let (dir, opts) = flags(rest)?;
    match cmd.as_str() {
        "verify" => {
            only(&opts, &[])?;
            let v = trace::verify_dir(&dir)?;
            let mut out = format!(
                "records {}  decisions {}  observations {}\nchain head {}\n",
                v.records, v.decisions, v.observations, v.chain_head
            );
            if v.ok() {
                out.push_str("verified: the recomputed chain matches header.json");
                Ok(out)
            } else {
                Err(format!("{out}{}", v.problems.join("\n")))
            }
        }
        "window" => {
            only(&opts, &["from", "to", "actors", "out"])?;
            let need = |k: &str| opts.get(k).ok_or_else(|| format!("--{k} is required"));
            let req = WindowRequest {
                from: trace::parse_secs(need("from")?)?,
                to: trace::parse_secs(need("to")?)?,
                actors: need("actors")?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect(),
            };
            let t = Trace::read_dir(&dir)?;
            let w = trace::window(&t, &req)?;
            let text = serde_json::to_string_pretty(&w).map_err(|e| e.to_string())? + "\n";
            match opts.get("out") {
                Some(out) => {
                    std::fs::write(out, &text).map_err(|e| format!("{out}: {e}"))?;
                    Ok(format!(
                        "wrote {out}: {} links, {} omitted, {} cues",
                        w.links.len(),
                        w.omitted_links.len(),
                        w.cues.len()
                    ))
                }
                None => Ok(text.trim_end().to_string()),
            }
        }
        "bundle" => {
            only(&opts, &["name"])?;
            let name = match opts.get("name") {
                Some(n) => n.clone(),
                None => dir
                    .file_name()
                    .map_or_else(|| "trace".into(), |n| n.to_string_lossy().into_owned()),
            };
            let text = trace::bundle_js(&dir, &name)?;
            let out = dir.join("trace.js");
            std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
            Ok(format!("wrote {} ({} bytes)", out.display(), text.len()))
        }
        x => Err(format!("unknown trace command `{x}`\n{USAGE}")),
    }
}
