//! `oal sweep` provenance through the real binary: the build is identified by the SHA-256 of
//! the executable that ran (the digest the program freeze record holds), never by the source
//! tree read at run time, and held-out parents run only against a freeze record that holds
//! this binary. No held-out parent is simulated here: the binary refuses each one before any
//! episode runs, the successful authorization of a held-out parent is tested through
//! `sweep::check_freeze` itself, which runs no episode, and a written row's binding to the
//! record is shown on a development parent.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

// The binary's own `check_freeze`, compiled here from its source files. A unit test inside the
// binary's sources would change the release executable's bytes (a source change moves its
// symbol names, not its code), and so the frozen build identity; this leaves it unchanged.
// Their own unit tests run here as well.
#[allow(dead_code, unused_imports)]
#[path = "../src/provenance.rs"]
mod provenance;
#[allow(dead_code, unused_imports)]
#[path = "../src/sweep.rs"]
mod sweep;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_oal")
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oal-sweep-prov-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A one-family, one-regime, one-policy sweep of `seeds` into `dir`, run from `cwd` with
/// `env` added. The binary finds the checkout's scenarios at run time, through `OAL_REPO` as
/// the program runners set it, since no build path is compiled into it; from a directory
/// outside the checkout nothing else locates them.
fn sweep(dir: &Path, seeds: &str, extra: &[&str], cwd: &Path, env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(bin());
    c.env(
        "OAL_REPO",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    );
    c.args([
        "sweep",
        "--family",
        "controls",
        "--regime",
        "uncut",
        "--policies",
        "local_only",
        "--seeds",
        seeds,
        "--out",
    ])
    .arg(dir.join("rows.jsonl"))
    .args(extra)
    .current_dir(cwd);
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().unwrap()
}

fn rows(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join("rows.jsonl"))
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// The binary's SHA-256 as an independent tool computes it (coreutils `sha256sum`, the same
/// digest as Python's `hashlib.sha256` in the freeze record).
fn sha256sum(path: &str) -> String {
    let o = Command::new("sha256sum").arg(path).output().unwrap();
    assert!(o.status.success());
    String::from_utf8_lossy(&o.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .to_string()
}

#[test]
fn the_build_is_the_binary_digest_not_the_tree_read_at_run_time() {
    let digest = sha256sum(bin());
    let (a, b) = (scratch("here"), scratch("elsewhere"));
    // Once from the repository, once from elsewhere with git pointed at nothing: before the
    // fix the second run recorded revision `unknown` and a dirty tree, and its fingerprints
    // differed from the first run's for the same binary.
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let o = sweep(&a, "dev:1", &[], &repo, &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let o = sweep(
        &b,
        "dev:1",
        &[],
        &std::env::temp_dir(),
        &[
            ("GIT_DIR", "/nonexistent"),
            ("GIT_WORK_TREE", "/nonexistent"),
        ],
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let (ra, rb) = (rows(&a), rows(&b));
    assert_eq!(ra.len(), 1);
    assert_eq!(ra[0]["run_fingerprint"], rb[0]["run_fingerprint"]);
    assert_eq!(ra[0]["binary_sha256"], digest.as_str());
    assert_eq!(rb[0]["binary_sha256"], digest.as_str());
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(a.join("rows.jsonl.run.json")).unwrap())
            .unwrap();
    assert_eq!(m["provenance"]["build"]["binary_sha256"], digest.as_str());
    assert!(m["provenance"]["build"].get("git_revision").is_none());
    assert!(m["provenance"]["build"].get("tree_dirty").is_none());
    // The run from elsewhere resumes onto the first run's rows: the same binary wrote them.
    std::fs::copy(a.join("rows.jsonl"), b.join("rows.jsonl")).unwrap();
    let o = sweep(
        &b,
        "dev:1",
        &[],
        &std::env::temp_dir(),
        &[("GIT_DIR", "/nonexistent")],
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(rows(&b), ra);
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

fn freeze_record(dir: &Path, oal: &str, mode: &str, frozen: bool) -> PathBuf {
    let p = dir.join(format!("freeze-{mode}-{}.json", &oal[..8]));
    let rec = json!({
        "schema": "oal.program.freeze/1",
        "mode": mode,
        "frozen": frozen,
        "fingerprint": "0".repeat(64),
        "git_revision": "1".repeat(40),
        "binaries_sha256": { "oal": oal },
    });
    std::fs::write(&p, rec.to_string()).unwrap();
    p
}

#[test]
fn held_out_parents_are_refused_without_a_freeze_record_that_holds_this_binary() {
    let d = scratch("freeze");
    let digest = sha256sum(bin());
    let here = std::env::temp_dir();
    // The first held-out parent of Experiment A (namespace split_eval): only ever refused.
    let held = "100000";
    let refused = |o: &Output, why: &str| {
        assert!(!o.status.success());
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(why), "{e}");
        assert!(rows(&d).is_empty(), "no row is written");
    };
    // No freeze record.
    refused(&sweep(&d, held, &[], &here, &[]), "split_eval");
    // A record of another binary (a binary built from another tree).
    let other = freeze_record(&d, &"ab".repeat(32), "eval", true);
    let o = sweep(&d, held, &["--freeze", other.to_str().unwrap()], &here, &[]);
    refused(&o, "is not the binary the freeze record holds");
    // This binary, but a development freeze.
    let dev = freeze_record(&d, &digest, "dev", false);
    let o = sweep(&d, held, &["--freeze", dev.to_str().unwrap()], &here, &[]);
    refused(&o, "need an evaluation freeze record");
    // A development parent checks the record when one is given.
    let o = sweep(
        &d,
        "dev:1",
        &["--freeze", other.to_str().unwrap()],
        &here,
        &[],
    );
    refused(&o, "is not the binary the freeze record holds");
    // The evaluation freeze of this binary: a development parent's rows are written, bound
    // to it.
    let ok = freeze_record(&d, &digest, "eval", true);
    let o = sweep(&d, "dev:1", &["--freeze", ok.to_str().unwrap()], &here, &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rs = rows(&d);
    assert_eq!(rs.len(), 1);
    assert_eq!(rs[0]["seed"], 1_000_000);
    assert_eq!(rs[0]["binary_sha256"], digest.as_str());
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("rows.jsonl.run.json")).unwrap())
            .unwrap();
    let f = &m["provenance"]["freeze"];
    assert_eq!(f["binary_sha256"], digest.as_str());
    assert_eq!(f["mode"], "eval");
    assert_eq!(f["git_revision"], "1".repeat(40));
    let _ = std::fs::remove_dir_all(&d);
}

/// The successful authorization of a held-out parent, through `check_freeze` itself: it reads
/// the record and runs no episode, so no held-out parent is simulated.
#[test]
fn an_evaluation_record_of_this_build_authorizes_a_held_out_parent() {
    let d = scratch("authorize");
    let b = provenance::Build::current();
    let record = |mode: &str, digest: &str| freeze_record(&d, digest, mode, true);
    // The first held-out parent of Experiment A (namespace split_eval).
    let held = oal_scenario::seed_registry::namespace("split_eval").start;
    let mut o = sweep::Opts {
        seeds: vec![held],
        ..sweep::Opts::default()
    };
    let e = sweep::check_freeze(&o, &b).unwrap_err();
    assert!(e.contains("split_eval"), "{e}");
    o.freeze = Some(record("eval", &"ab".repeat(32)));
    let e = sweep::check_freeze(&o, &b).unwrap_err();
    assert!(
        e.contains("is not the binary the freeze record holds"),
        "{e}"
    );
    o.freeze = Some(record("dev", &b.binary_sha256));
    let e = sweep::check_freeze(&o, &b).unwrap_err();
    assert!(e.contains("need an evaluation freeze record"), "{e}");
    let ok = record("eval", &b.binary_sha256);
    o.freeze = Some(ok.clone());
    let kept = sweep::check_freeze(&o, &b).unwrap();
    assert_eq!(kept["binary_sha256"], b.binary_sha256.as_str());
    assert_eq!(kept["mode"], "eval");
    assert_eq!(kept["frozen"], true);
    assert_eq!(kept["git_revision"], "1".repeat(40));
    assert_eq!(kept["path"], ok.display().to_string());
    let _ = std::fs::remove_dir_all(&d);
}
