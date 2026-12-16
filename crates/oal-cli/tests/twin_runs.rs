//! Ruling I before the freeze: no cross-condition twin reuse. Each requested cut condition's
//! uncut twin is executed and counted as its own engine run; only an uncut episode is its own
//! twin. Scored rows and engine invocations stay distinct counts in the run manifest.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oal-twin-runs-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// One `controls` unit of `regime` with the single policy `local_only`, returning the rows and
/// the run manifest `oal sweep` wrote.
fn sweep(regime: &str) -> (Vec<Value>, Value) {
    let dir = scratch(regime);
    let out = dir.join("rows.jsonl");
    let o = Command::new(env!("CARGO_BIN_EXE_oal"))
        .env(
            "OAL_REPO",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
        )
        .args([
            "sweep",
            "--family",
            "controls",
            "--regime",
            regime,
            "--policies",
            "local_only",
            "--seeds",
            "10000",
            "--workers",
            "1",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rows = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let manifest =
        serde_json::from_str(&std::fs::read_to_string(dir.join("rows.jsonl.run.json")).unwrap())
            .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    (rows, manifest)
}

#[test]
fn a_cut_condition_executes_its_own_uncut_twin_and_counts_it_as_an_engine_run() {
    // The policy under the cut, its executed uncut twin, and the static_split baseline the
    // score needs (run under the cut only): three engine runs behind one scored row.
    let (rows, m) = sweep("bypass");
    assert_eq!(rows.len(), 1);
    assert_eq!(m["rows_written"], 1);
    assert_eq!(
        m["engine_runs"], 3,
        "the twin is executed, never borrowed: {m}"
    );
}

#[test]
fn an_uncut_episode_is_its_own_twin_and_is_not_run_twice() {
    let (rows, m) = sweep("uncut");
    assert_eq!(rows.len(), 1);
    assert_eq!(m["rows_written"], 1);
    assert_eq!(m["engine_runs"], 2, "policy and baseline only: {m}");
}
