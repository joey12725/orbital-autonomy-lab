//! `oal trace`: verify an exported trace, cut a cinematic window, bundle a trace for the viewer,
//! replay a batch episode from its recorded choices.
//!
//! ```text
//! oal trace verify DIR [--expect DIGEST]
//! oal trace window DIR --from SECONDS --to SECONDS --actors A,B,C [--out FILE]
//! oal trace bundle DIR [--name NAME]
//! oal trace replay CHOICES --out DIR [--manifest FILE] [--expect DIGEST]
//! ```
//!
//! `verify` recomputes the ledger chain from `events.jsonl`, compares it with `header.json` and
//! checks every other file against it (`oal_eval::trace::verify`); with `--expect` it also
//! compares the chain with a digest from outside the trace, such as a batch result's. `window`
//! writes the `window.json` format `experiments/replay/render.py` reads (to stdout unless `--out`
//! is given). `bundle` writes `DIR/trace.js`, the trace's files as JavaScript strings, so
//! `views/index.html` can open the trace from a local `<script>` without a server. `replay`
//! re-runs a batch episode from an `oal.choices/1` file (`oal_eval::trace::replay`) with capture
//! on, requires its chain head to equal the batch digest (`--expect`, else the file's `digest`),
//! verifies the export and only then writes the trace to `DIR`.

use oal_core::{Capture, Engine};
use oal_eval::trace::{self, ChoicePlan, Recorder, Trace, TraceMeta, WindowRequest};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const USAGE: &str = "usage: oal trace verify DIR [--expect DIGEST]
       oal trace window DIR --from SECONDS --to SECONDS --actors A,B,C [--out FILE]
       oal trace bundle DIR [--name NAME]
       oal trace replay CHOICES --out DIR [--manifest FILE] [--expect DIGEST]";

/// Makes `policy` the manifest's own assignment for every node: `default = policy` and no
/// per-role entries. Applied before resolution, so the policy and physics digests cover it.
pub fn override_policy(m: &mut oal_scenario::Manifest, policy: &str) -> Result<(), String> {
    let block = m
        .blocks
        .get_mut("policy")
        .and_then(toml::Value::as_table_mut)
        .ok_or("the manifest has no policy table")?;
    block.insert("default".into(), toml::Value::String(policy.to_string()));
    block.remove("roles");
    Ok(())
}

/// Every scenario parameter after overrides: the integers as resolved and the strings that
/// select cases, which the resolved integer map leaves out.
fn all_params(
    manifest: &Path,
    loaded: &oal_scenario::Loaded,
    sets: &[String],
) -> BTreeMap<String, serde_json::Value> {
    let mut out: BTreeMap<String, serde_json::Value> = loaded
        .params
        .iter()
        .map(|(k, v)| (k.clone(), serde_json::Value::from(*v)))
        .collect();
    let mut m = match oal_scenario::Manifest::from_path(manifest) {
        Ok(m) => m,
        Err(_) => return out,
    };
    if m.apply_sets(sets).is_err() {
        return out;
    }
    if let Some(t) = m.blocks["scenario"]
        .get("params")
        .and_then(toml::Value::as_table)
    {
        for (k, v) in t {
            if let Some(s) = v.as_str() {
                out.entry(k.clone())
                    .or_insert_with(|| serde_json::Value::from(s));
            }
        }
    }
    out
}

/// What the manifest and the command line say about the run, for `header.json`. `sets` are the
/// `--set` overrides and `policy_override` the `--policy` name, both already applied to `loaded`.
pub fn meta(
    manifest: &Path,
    loaded: &oal_scenario::Loaded,
    sets: &[String],
    policy_override: Option<&str>,
) -> TraceMeta {
    let policy = &loaded.policy;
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
        params: all_params(manifest, loaded, sets),
        overrides: sets.to_vec(),
        policy_override: policy_override.map(str::to_string),
        manifest_digests,
        fleet: fleet.map(|(s, _)| s),
        fleet_assets,
        notes: Vec::new(),
    }
}

/// Checks a digest given on the command line: 64 hex digits, compared without case.
fn parse_digest(s: &str) -> Result<String, String> {
    let d = s.trim().to_ascii_lowercase();
    if d.len() != 64 || !d.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("`{s}` is not a 64-digit hex chain head"));
    }
    Ok(d)
}

/// `oal trace replay`: re-runs the recorded episode with capture on and writes its trace once
/// the chain head equals the batch digest and the export verifies.
fn replay(file: &Path, opts: &BTreeMap<String, String>) -> Result<String, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let plan = ChoicePlan::parse(&text)?;
    let out = PathBuf::from(opts.get("out").ok_or("--out DIR is required")?);
    let manifest = match opts.get("manifest") {
        Some(m) => PathBuf::from(m),
        None => {
            // As the batch driver wrote it: relative to the working directory, else to the file.
            let p = PathBuf::from(&plan.manifest);
            if p.is_relative() && !p.exists() {
                file.parent().unwrap_or(Path::new(".")).join(p)
            } else {
                p
            }
        }
    };
    let expect = match opts.get("expect").or(plan.digest.as_ref()) {
        Some(d) => Some(parse_digest(d)?),
        None => None,
    };
    let mut m = oal_scenario::Manifest::from_path(&manifest)?;
    m.apply_sets(&plan.overrides)?;
    let loaded = m.resolve()?;
    let mut engine =
        Engine::new(&loaded.scenario, plan.seed, Capture::Off).map_err(|e| e.to_string())?;
    let recorder = Recorder::attach(&mut engine, Capture::Full)?;
    let roles: BTreeMap<_, _> = loaded
        .scenario
        .nodes
        .iter()
        .map(|n| (n.asset, n.role.clone()))
        .collect();
    trace::replay(&mut engine, &plan, |node| {
        let name = loaded
            .policy
            .for_role(roles.get(&node).map_or("", String::as_str));
        oal_policy::by_name(name).ok_or_else(|| format!("unknown policy `{name}` in the manifest"))
    })?;
    let head = engine.digest().to_string();
    let compared = match &expect {
        Some(d) if *d != head => {
            return Err(format!(
                "the replay's chain head {head} differs from the batch digest {d}; no trace written"
            ))
        }
        Some(_) => "equals the batch digest",
        None => "was not compared: the file has no digest and --expect was not given",
    };
    let mut meta = meta(&manifest, &loaded, &plan.overrides, None);
    meta.notes.push(format!(
        "Replayed by `oal trace replay` from {} recorded choices ({CHOICES}) of batch slot {}, controlled {}; other nodes ran the manifest's rule policies.",
        plan.choices.len(),
        plan.episode,
        plan.controlled
            .as_ref()
            .map_or_else(|| "every node".to_string(), |r| format!("roles {}", r.join(", "))),
        CHOICES = trace::CHOICES_SCHEMA,
    ));
    let t = recorder.finish(&engine, &meta)?;
    let v = trace::verify(&t);
    if !v.ok() {
        return Err(format!(
            "the replayed trace does not verify; no trace written:\n{}",
            v.problems.join("\n")
        ));
    }
    t.write_dir(&out)?;
    Ok(format!(
        "replayed {} recorded choices: chain head {head} {compared}\nwrote {}",
        plan.choices.len(),
        out.display()
    ))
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
            only(&opts, &["expect"])?;
            let expect = opts.get("expect").map(|d| parse_digest(d)).transpose()?;
            let mut v = trace::verify_dir(&dir)?;
            if let Some(d) = &expect {
                if *d != v.chain_head.to_string() {
                    v.problems.push(format!(
                        "recomputed chain head {} differs from the expected digest {d}",
                        v.chain_head
                    ));
                }
            }
            let mut out = format!(
                "records {}  decisions {}  observations {}  decision records rebuilt {}\nchain head {}\n",
                v.records, v.decisions, v.observations, v.folded, v.chain_head
            );
            if v.partial {
                out.push_str(
                    "partial: the header marks an export taken before the episode ended\n",
                );
            }
            if v.ok() {
                out.push_str("verified: the recomputed chain matches header.json and every file agrees with it");
                if expect.is_some() {
                    out.push_str(", and the chain matches the expected digest");
                }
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
        "replay" => {
            only(&opts, &["out", "manifest", "expect"])?;
            replay(&dir, &opts)
        }
        x => Err(format!("unknown trace command `{x}`\n{USAGE}")),
    }
}
