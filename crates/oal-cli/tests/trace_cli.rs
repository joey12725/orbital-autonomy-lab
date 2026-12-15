//! The trace paths of the `oal` command: the header records the run that was made
//! (`--policy` and `--set` included, before any digest), `oal trace verify --expect` binds the
//! chain to an external digest, and `oal trace replay` re-runs recorded choices to the batch
//! digest before it writes a trace.

use oal_core::{Boundary, Capture, Engine};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn oal(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oal"))
        .args(args)
        .output()
        .unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = oal(args);
    assert!(
        o.status.success(),
        "oal {args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn tmp(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("trace-cli")
        .join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn job42() -> String {
    oal_scenario::scenarios_dir()
        .join("job42.toml")
        .to_string_lossy()
        .into_owned()
}

fn header(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("header.json")).unwrap()).unwrap()
}

/// Review finding trace-header-wrong-policy-digest-and-params: `--policy` used to replace the
/// policy after the digests were computed, so a trust run carried the manifest default's policy
/// digest, and string parameters (`hidden`) were missing from the header.
#[test]
fn the_header_records_the_policy_and_parameters_that_ran() {
    let m = job42();
    let run = |name: &str, extra: &[&str]| {
        let d = tmp(name);
        let mut a = vec!["run", m.as_str(), "--set", "hidden=late", "--trace"];
        let ds = d.to_string_lossy().into_owned();
        a.push(&ds);
        a.extend_from_slice(extra);
        ok(&a);
        header(&d)
    };
    let trust = run("trust", &["--policy", "trust"]);
    let deadline = run("deadline", &["--policy", "query_deadline"]);
    let set = run("set", &["--set", "policy.default=trust"]);
    let d = |h: &Value, k: &str| h["manifest_digests"][k].as_str().unwrap().to_string();
    assert_ne!(d(&trust, "policy"), d(&deadline, "policy"));
    assert_eq!(d(&trust, "policy"), d(&set, "policy"));
    // The policy changes what happens, so the trace's chain differs; the world does not.
    assert_eq!(d(&trust, "scenario"), d(&deadline, "scenario"));
    assert_ne!(trust["chain_head"], deadline["chain_head"]);
    assert_eq!(trust["chain_head"], set["chain_head"]);
    let run = &trust["run"];
    assert_eq!(run["policy"]["default"], "trust");
    assert_eq!(run["policy"]["roles"], json!({}));
    assert_eq!(run["policy_override"], "trust");
    assert_eq!(run["overrides"], json!(["hidden=late"]));
    assert_eq!(run["params"]["hidden"], "late");
    assert_eq!(run["params"]["fault"], "stall");
    assert_eq!(set["run"]["policy_override"], Value::Null);
    assert_eq!(
        set["run"]["overrides"],
        json!(["hidden=late", "policy.default=trust"])
    );
    // An unknown policy is refused before anything runs.
    let o = oal(&["run", m.as_str(), "--policy", "nonsense"]);
    assert!(!o.status.success());
}

#[test]
fn verify_expect_binds_the_chain_to_an_external_digest() {
    let d = tmp("expect");
    let ds = d.to_string_lossy().into_owned();
    ok(&["run", &job42(), "--policy", "trust", "--trace", &ds]);
    let head = header(&d)["chain_head"].as_str().unwrap().to_string();
    let out = ok(&["trace", "verify", &ds, "--expect", &head]);
    assert!(
        out.contains("the chain matches the expected digest"),
        "{out}"
    );
    assert!(out.contains("decision records rebuilt"), "{out}");
    let other = format!(
        "{}{}",
        &head[..63],
        if head.ends_with('0') { '1' } else { '0' }
    );
    let o = oal(&["trace", "verify", &ds, "--expect", &other]);
    assert!(!o.status.success());
    let o = oal(&["trace", "verify", &ds, "--expect", "not-hex"]);
    assert!(!o.status.success());
}

/// Rule choices recorded through the Rust API, as a batch driver records its submissions.
fn record_choices(hidden: &str, policy: &str) -> (Vec<Value>, String) {
    let loaded = oal_scenario::load(
        &oal_scenario::scenarios_dir().join("job42.toml"),
        &[format!("hidden={hidden}")],
    )
    .unwrap();
    let mut e = Engine::new(&loaded.scenario, 0, Capture::Off).unwrap();
    let mut rules = std::collections::BTreeMap::new();
    let mut choices = Vec::new();
    loop {
        match e.advance().unwrap() {
            Boundary::Terminal => break,
            Boundary::Decisions(_) => {
                let mut reqs: Vec<_> = e.pending().to_vec();
                reqs.sort_by_key(|r| (r.key.node, r.key.seq));
                let mut out = Vec::new();
                for r in &reqs {
                    let p = rules
                        .entry(r.key.node)
                        .or_insert_with(|| oal_policy::by_name(policy).unwrap());
                    let c = p.decide(&r.record);
                    choices.push(json!({"node": r.key.node, "seq": r.key.seq,
                        "choice": c.candidate.map_or(-1, i16::from)}));
                    out.push((r.key, c));
                }
                e.submit(&out).unwrap();
            }
        }
    }
    (choices, e.digest().to_string())
}

#[test]
fn replay_reproduces_the_batch_digest_before_it_writes_a_trace() {
    let (choices, digest) = record_choices("late", "trust");
    let dir = tmp("replay");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("choices.json");
    let plan = json!({"schema": "oal.choices/1", "manifest": job42(), "overrides": ["hidden=late"],
        "seed": 0, "episode": 0, "controlled": null, "digest": digest, "choices": choices});
    std::fs::write(&file, plan.to_string()).unwrap();
    let out = dir.join("trace");
    let (fs, os) = (
        file.to_string_lossy().into_owned(),
        out.to_string_lossy().into_owned(),
    );
    let text = ok(&["trace", "replay", &fs, "--out", &os]);
    assert!(text.contains("equals the batch digest"), "{text}");
    let h = header(&out);
    assert_eq!(h["chain_head"], digest.as_str());
    assert_eq!(h["run"]["overrides"], json!(["hidden=late"]));
    assert!(h["notes"].as_array().unwrap().iter().any(|n| n
        .as_str()
        .unwrap()
        .starts_with("Replayed by `oal trace replay`")));
    ok(&["trace", "verify", &os, "--expect", &digest]);
    // A digest from another run: an error, and no trace is written.
    let (_, other) = record_choices("receipt", "trust");
    assert_ne!(other, digest);
    let wrong = dir.join("wrong");
    let ws = wrong.to_string_lossy().into_owned();
    let o = oal(&["trace", "replay", &fs, "--out", &ws, "--expect", &other]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("differs from the batch digest"));
    assert!(!wrong.exists());
    // Choices that do not match the run: an error naming the decision.
    let mut short = plan.clone();
    short["choices"].as_array_mut().unwrap().pop();
    std::fs::write(&file, short.to_string()).unwrap();
    let o = oal(&["trace", "replay", &fs, "--out", &ws]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("has no recorded choice"));
}
