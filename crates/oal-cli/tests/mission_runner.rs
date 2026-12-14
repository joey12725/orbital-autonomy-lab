//! The Experiment E runner (`oal-mission run`) on the hand-checkable small parent: rows do not
//! depend on the worker count, a rerun resumes without repeating work, and held-out seeds need
//! `--scored`.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_oal-mission")
}

fn small() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/mission-small.toml")
}

fn out_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oal-mission-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn run(out: &Path, workers: usize) {
    let st = Command::new(bin())
        .args(["run", "--seeds", "1,2", "--arms", "all", "--workers"])
        .arg(workers.to_string())
        .arg("--config")
        .arg(small())
        .arg("--out")
        .arg(out)
        .status()
        .unwrap();
    assert!(st.success());
}

fn rows(out: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(out.join("rows.jsonl")).unwrap();
    let mut v: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    v.sort_by_key(|r| (r["seed"].as_u64(), r["arm"].as_str().map(String::from)));
    v
}

#[test]
fn rows_do_not_depend_on_the_worker_count_and_a_rerun_resumes() {
    let (a, b) = (out_dir("w1"), out_dir("w3"));
    run(&a, 1);
    run(&b, 3);
    let (ra, rb) = (rows(&a), rows(&b));
    assert_eq!(ra.len(), 24, "two parents x twelve arms");
    assert_eq!(ra, rb);
    assert!(ra.iter().all(|r| r["evidence"] == "simulated"));
    assert!(ra.iter().all(|r| r["study_status"] == "development"));
    // Resume: nothing left to run, nothing appended.
    run(&a, 2);
    assert_eq!(rows(&a), ra);
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn held_out_seeds_need_the_scored_flag() {
    let out = out_dir("eval");
    let o = Command::new(bin())
        .args(["run", "--seeds", "eval", "--workers", "1", "--out"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("--scored"), "{err}");
    assert!(!out.join("rows.jsonl").exists());
    // A scored run refuses any configuration override.
    let o = Command::new(bin())
        .args([
            "run",
            "--seeds",
            "eval",
            "--scored",
            "--warm-cycles",
            "8",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(!out.join("rows.jsonl").exists());
}
