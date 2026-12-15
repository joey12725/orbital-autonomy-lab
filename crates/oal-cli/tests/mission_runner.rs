//! The Experiment E runner (`oal-mission run`) on the hand-checkable small parent: rows do not
//! depend on the worker count, a rerun resumes without repeating work, a resume refuses rows of
//! another run, placement needs the frozen R*, memory admission refuses a budget that cannot
//! hold an arm, and held-out seeds need `--scored` with one tier of the drop order.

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
    // A scored run refuses any configuration override, and an arm selection that is not one
    // of the drop order's tiers.
    let small_cfg = small();
    for extra in [
        vec!["--config", small_cfg.to_str().unwrap()],
        vec!["--arms", "E1-nominal-1.00"],
        vec!["--arms", "E1-nominal-1.25,E1-tight-1.25"],
    ] {
        let o = Command::new(bin())
            .args(["run", "--seeds", "eval", "--scored", "--out"])
            .arg(&out)
            .args(&extra)
            .output()
            .unwrap();
        assert!(!o.status.success(), "{extra:?}");
        assert!(!out.join("rows.jsonl").exists());
    }
    // There is no warm-up override at all: a shortened warm-up cannot be asked for.
    let o = Command::new(bin())
        .args(["run", "--seeds", "1", "--warm-cycles", "8", "--out"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("unknown option"));
}

fn run_with(out: &Path, extra: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(["run", "--seeds", "1", "--workers", "1", "--config"])
        .arg(small())
        .arg("--out")
        .arg(out)
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn every_row_carries_the_run_fingerprint_and_a_resume_refuses_another_run() {
    let out = out_dir("fingerprint");
    let o = run_with(&out, &["--arms", "E2-nominal-1.00,E2-nominal-1.25"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rs = rows(&out);
    assert_eq!(rs.len(), 2);
    let run: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("run.json")).unwrap()).unwrap();
    for r in &rs {
        let fp = &r["fingerprint"];
        assert_eq!(fp, &run["fingerprint"]);
        for k in [
            "revision",
            "binary_sha256",
            "config_digest",
            "schema_digest",
            "policy_digest",
            "rstar_file_digest",
        ] {
            assert!(fp[k].as_str().is_some_and(|s| !s.is_empty()), "{k}");
        }
        assert!(fp["tree_dirty"].is_boolean());
        assert!(r["scenario_digest"].as_str().is_some());
        assert_eq!(r["placement"], fp["placement"]);
    }
    // The first arm ran alone and its own peak memory was measured.
    let timing = std::fs::read_to_string(out.join("timing.jsonl")).unwrap();
    let first: Value = serde_json::from_str(timing.lines().next().unwrap()).unwrap();
    assert!(first["solo_peak_rss_mib"].as_f64().is_some());
    // Another selection in the same directory is refused.
    let o = run_with(&out, &["--arms", "E2-nominal-1.00"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("selection"));
    // A row from another build (here: another revision) is refused, naming the field.
    let text = std::fs::read_to_string(out.join("rows.jsonl")).unwrap();
    let mut lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    lines[1]["fingerprint"]["revision"] = Value::from("0000000");
    let forged: String = lines.iter().map(|v| format!("{v}\n")).collect();
    std::fs::write(out.join("rows.jsonl"), &forged).unwrap();
    let o = run_with(&out, &["--arms", "E2-nominal-1.00,E2-nominal-1.25"]);
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("different run") && err.contains("revision"),
        "{err}"
    );
    // So is a row whose world is not the one this build generates.
    lines[1]["fingerprint"] = lines[0]["fingerprint"].clone();
    lines[1]["scenario_digest"] = Value::from("00");
    let forged: String = lines.iter().map(|v| format!("{v}\n")).collect();
    std::fs::write(out.join("rows.jsonl"), &forged).unwrap();
    let o = run_with(&out, &["--arms", "E2-nominal-1.00,E2-nominal-1.25"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("scenario digest"));
    // A torn line is not silently skipped.
    std::fs::write(out.join("rows.jsonl"), &text[..text.len() / 2]).unwrap();
    let o = run_with(&out, &["--arms", "E2-nominal-1.00,E2-nominal-1.25"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("not a row"));
    // The untouched rows resume with nothing to do.
    std::fs::write(out.join("rows.jsonl"), &text).unwrap();
    let o = run_with(&out, &["--arms", "E2-nominal-1.00,E2-nominal-1.25"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(rows(&out), rs);
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn placement_is_the_frozen_rule_with_no_fallback() {
    let out = out_dir("frozen");
    std::fs::create_dir_all(&out).unwrap();
    let missing = out.join("absent.json");
    let o = run_with(&out, &["--frozen", missing.to_str().unwrap()]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("no default rule"));
    let spec_only = out.join("spec.json");
    std::fs::write(
        &spec_only,
        r#"{"schema": "oal.program.a.rstar/1", "spec": "greedy_pull"}"#,
    )
    .unwrap();
    let o = run_with(&out, &["--frozen", spec_only.to_str().unwrap()]);
    assert!(!o.status.success());
    assert!(
        !out.join("rows.jsonl").exists(),
        "no row under an unfrozen rule"
    );
    // A frozen record with a parameterised rule is used verbatim.
    let spec = "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=240]";
    let good = out.join("rstar.json");
    std::fs::write(
        &good,
        format!(r#"{{"schema": "oal.program.a.rstar/1", "rstar": "{spec}"}}"#),
    )
    .unwrap();
    let o = run_with(
        &out,
        &[
            "--frozen",
            good.to_str().unwrap(),
            "--arms",
            "E2-nominal-1.00",
        ],
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rs = rows(&out);
    assert_eq!(rs[0]["placement"], spec);
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn a_memory_budget_that_cannot_hold_an_arm_is_refused() {
    let out = out_dir("memory");
    let o = run_with(&out, &["--max-rss-gb", "0.001"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("memory budget"));
    assert!(!out.join("rows.jsonl").exists());
    let _ = std::fs::remove_dir_all(&out);
}
