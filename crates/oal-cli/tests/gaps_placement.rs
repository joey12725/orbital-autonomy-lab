//! `oal gaps` through the real binary: worker placement is the rule the caller names, from the
//! frozen R* (`--rstar`) or, for development only, `--placement`. Nothing is defaulted: with
//! neither, `oal gaps run` and `oal gaps episode` exit with an error that says what to give,
//! and no row, manifest or episode is written.

use std::path::PathBuf;
use std::process::{Command, Output};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oal-gaps-place-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn oal(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oal"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn a_gaps_run_without_a_placement_rule_is_an_error_and_writes_nothing() {
    let d = scratch("run");
    let out = d.join("rows.jsonl");
    let o = oal(&[
        "gaps",
        "run",
        "--seeds",
        "dev:1",
        "--workers",
        "1",
        "--out",
        out.to_str().unwrap(),
    ]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "ran without a placement rule: {err}");
    assert!(
        err.contains("no placement rule") && err.contains("--rstar"),
        "the error names what to give: {err}"
    );
    assert_eq!(
        std::fs::read_dir(&d).unwrap().count(),
        0,
        "nothing is written"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_gaps_episode_without_a_placement_rule_is_an_error() {
    let o = oal(&["gaps", "episode", "--gap", "0"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success(),
        "printed an episode without a placement rule"
    );
    assert!(o.stdout.is_empty(), "no episode is printed");
    assert!(
        err.contains("--rstar FILE or --placement SPEC"),
        "the error names what to give: {err}"
    );
}

#[test]
fn a_frozen_record_without_its_rule_is_an_error_not_a_fallback() {
    let d = scratch("record");
    let rec = d.join("rstar.json");
    std::fs::write(
        &rec,
        r#"{"schema": "oal.program.a.rstar/1", "contenders": []}"#,
    )
    .unwrap();
    let out = d.join("rows.jsonl");
    let o = oal(&[
        "gaps",
        "run",
        "--seeds",
        "dev:1",
        "--rstar",
        rec.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "ran without the frozen rule: {err}");
    assert!(err.contains("no `rstar`"), "{err}");
    assert!(!out.exists(), "no row under an unnamed rule");
    let _ = std::fs::remove_dir_all(&d);
}
