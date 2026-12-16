//! Whole-file records killed while they are rewritten: E's `run.json`, the sweep's and the
//! gaps run's manifests. Each is replaced whole (a temporary file renamed into place), so the
//! kill leaves the old record: the next resume neither fails on it for ever nor loses the
//! invocations and measurements it held.
//!
//! The kill is a file size limit (util-linux `prlimit --fsize`): the first write that would
//! grow a file past it is cut there and the process is killed (SIGXFSZ), as a kill partway
//! through that write would leave the file. The tests do nothing where `prlimit` is missing.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oal-torn-records-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `bin args` once whole, and once killed at the first write past `limit` bytes (None without
/// `prlimit`).
fn run(bin: &str, args: &[&str], limit: Option<u64>) -> Option<Output> {
    let mut c = match limit {
        None => Command::new(bin),
        Some(n) => {
            if Command::new("prlimit").arg("--version").output().is_err() {
                eprintln!("prlimit is not installed: the kill is not simulated");
                return None;
            }
            let mut c = Command::new("prlimit");
            c.arg(format!("--fsize={n}")).arg("--core=0").arg(bin);
            c
        }
    };
    c.env(
        "OAL_REPO",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    );
    Some(c.args(args).output().unwrap())
}

fn ok(o: &Output) {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn size(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().len()
}

#[test]
fn a_mission_run_record_cut_by_a_kill_never_stops_the_resume() {
    let out = scratch("mission");
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/mission-small.toml");
    let (config, dir) = (config.to_str().unwrap(), out.to_str().unwrap());
    let args = [
        "run",
        "--seeds",
        "1",
        "--workers",
        "1",
        "--arms",
        "E2-nominal-1.00",
        "--config",
        config,
        "--out",
        dir,
    ];
    let bin = env!("CARGO_BIN_EXE_oal-mission");
    ok(&run(bin, &args, None).unwrap());
    let rows = std::fs::read(out.join("rows.jsonl")).unwrap();
    let record = std::fs::read(out.join("run.json")).unwrap();
    // The resume rewrites run.json before anything else grows: the kill cuts that rewrite.
    let Some(o) = run(bin, &args, Some(size(&out.join("run.json")) / 2)) else {
        return;
    };
    assert!(
        !o.status.success(),
        "the size limit did not stop the resume"
    );
    let after = std::fs::read(out.join("run.json")).unwrap();
    assert!(
        after == record,
        "run.json was cut to {} of {} bytes",
        after.len(),
        record.len()
    );
    ok(&run(bin, &args, None).unwrap());
    assert_eq!(std::fs::read(out.join("rows.jsonl")).unwrap(), rows);
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn a_sweep_manifest_cut_by_a_kill_keeps_the_earlier_invocations() {
    let d = scratch("sweep");
    let out = d.join("rows.jsonl");
    let args = [
        "sweep",
        "--family",
        "controls",
        "--regime",
        "uncut",
        "--policies",
        "local_only",
        "--seeds",
        "dev:1",
        "--out",
        out.to_str().unwrap(),
    ];
    let bin = env!("CARGO_BIN_EXE_oal");
    ok(&run(bin, &args, None).unwrap());
    let manifest = d.join("rows.jsonl.run.json");
    let first = json(&manifest)["invocations"][0].clone();
    // The resume records its start in the manifest first, which then grows past its size.
    let Some(o) = run(bin, &args, Some(size(&manifest))) else {
        return;
    };
    assert!(
        !o.status.success(),
        "the size limit did not stop the resume"
    );
    ok(&run(bin, &args, None).unwrap());
    let inv = json(&manifest)["invocations"].as_array().unwrap().clone();
    assert_eq!(inv.len(), 2, "{inv:?}");
    assert_eq!(inv[0], first);
    assert_eq!(inv[1]["rows_skipped"], 1);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_gaps_manifest_cut_by_a_kill_keeps_its_measured_throughput() {
    let d = scratch("gaps");
    let out = d.join("rows.jsonl");
    let args = [
        "gaps",
        "run",
        "--seeds",
        "dev:1",
        "--placement",
        "edf_pull",
        "--workers",
        "1",
        "--out",
        out.to_str().unwrap(),
    ];
    let bin = env!("CARGO_BIN_EXE_oal");
    ok(&run(bin, &args, None).unwrap());
    let manifest = d.join("rows.jsonl.run.json");
    let measured = json(&manifest)["throughput_measured"].clone();
    assert!(measured["episodes"].as_u64().unwrap() > 0);
    // A resume with every row written grows only the manifest, at its end.
    let Some(o) = run(bin, &args, Some(size(&manifest))) else {
        return;
    };
    assert!(
        !o.status.success(),
        "the size limit did not stop the resume"
    );
    ok(&run(bin, &args, None).unwrap());
    let m = json(&manifest);
    assert_eq!(m["throughput_measured"], measured);
    assert_eq!(m["invocations"].as_array().unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(&d);
}
