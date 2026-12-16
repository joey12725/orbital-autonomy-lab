//! The viewer, run headless.
//!
//! `views/test/data-layer.test.mjs` extracts the pure data layer from `views/index.html`, runs
//! it under node against the committed sample trace and against job 42 traces exported here,
//! and checks that the page makes no network request. `views/test/ui.chromium.mjs` then opens
//! the real page in headless chromium with the job 42 traces loaded, drives its controls and
//! reads back what it shows (`views/README.md`). Each part runs when its program is installed
//! and says so when it is not. Layout, colour and legibility are not checked.

use oal_core::{Capture, Engine};
use oal_eval::trace::{bundle_js, Recorder, TraceMeta};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn root() -> PathBuf {
    oal_scenario::scenarios_dir()
        .parent()
        .expect("repository root")
        .to_path_buf()
}

/// Job 42 under the trust rule with each hidden cause (`lost-receipt.md`), seed 0, written as
/// trace directories with a `trace.js` bundle beside each: `job42-receipt`, `job42-late`,
/// `job42-lost`. Trust is the rule the three causes separate: it credits the job only when the
/// receipt arrives in time.
fn fixtures() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("view-fixtures");
        let _ = std::fs::remove_dir_all(&dir);
        for hidden in ["receipt", "late", "lost"] {
            let set = format!("hidden={hidden}");
            let loaded = oal_scenario::load(
                &oal_scenario::scenarios_dir().join("job42.toml"),
                std::slice::from_ref(&set),
            )
            .unwrap();
            let mut e = Engine::new(&loaded.scenario, 0, Capture::Off).unwrap();
            let r = Recorder::attach(&mut e, Capture::Full).unwrap();
            e.run(|_| oal_policy::by_name("trust").unwrap()).unwrap();
            let meta = TraceMeta {
                manifest: "job42.toml".into(),
                policy: serde_json::json!({ "default": "trust" }),
                overrides: vec![set.clone()],
                policy_override: Some("trust".into()),
                ..TraceMeta::default()
            };
            let t = r.finish(&e, &meta).unwrap();
            let name = format!("job42-{hidden}");
            let d = dir.join(&name);
            t.write_dir(&d).unwrap();
            std::fs::write(d.join("trace.js"), bundle_js(&d, &name).unwrap()).unwrap();
        }
        dir
    })
}

fn installed(program: &str, arg: &str) -> Option<String> {
    let out = Command::new(program).arg(arg).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn node() -> Option<String> {
    let node = std::env::var("NODE").unwrap_or_else(|_| "node".into());
    let v = installed(&node, "--version")?;
    eprintln!("node {v}");
    Some(node)
}

/// Reads the totals of node's TAP report. The default reporter differs between node versions, so
/// the tests ask for TAP by name.
fn nothing_failed_or_skipped(tap: &str) {
    for total in ["# fail 0", "# skipped 0"] {
        assert!(
            tap.lines().any(|l| l == total),
            "no line {total:?} in: {tap}"
        );
    }
}

#[test]
fn viewer_data_layer_passes_under_node() {
    let Some(node) = node() else {
        eprintln!("SKIPPED: node is not installed; the viewer's data layer was not exercised");
        return;
    };
    let out = Command::new(&node)
        .args([
            "--test",
            "--test-reporter=tap",
            "views/test/data-layer.test.mjs",
        ])
        .env("OAL_VIEW_FIXTURES", fixtures())
        .current_dir(root())
        .output()
        .expect("node runs");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    nothing_failed_or_skipped(&text);
}

/// Perspective boundary in the real page: the
/// selection, detail pane and fork note of `views/index.html` in headless chromium.
#[test]
fn viewer_interface_keeps_the_perspective_boundary_in_chromium() {
    let chromium = std::env::var("CHROMIUM").unwrap_or_else(|_| "chromium".into());
    let Some(v) = installed(&chromium, "--version") else {
        eprintln!("SKIPPED: chromium is not installed; the viewer's interface was not exercised");
        return;
    };
    eprintln!("{v}");
    let Some(node) = node() else {
        eprintln!("SKIPPED: node is not installed; the chromium driver needs it");
        return;
    };
    let out = Command::new(&node)
        .args([
            "--test",
            "--test-reporter=tap",
            "views/test/ui.chromium.mjs",
        ])
        .env("OAL_VIEW_FIXTURES", fixtures())
        .env("CHROMIUM", &chromium)
        .env("OAL_VIEW_SCRATCH", fixtures().join("ui"))
        .current_dir(root())
        .output()
        .expect("node runs");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    nothing_failed_or_skipped(&text);
}
