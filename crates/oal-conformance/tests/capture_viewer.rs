//! The viewer's data layer, run headless.
//!
//! `views/test/data-layer.test.mjs` extracts the pure data layer from `views/index.html`, runs
//! it under node against the committed sample trace and checks that the page makes no network
//! request. This test runs that suite when node is installed and says so when it is not.
//! Layout, colour and interaction in a browser are not checked here.

use std::process::Command;

#[test]
fn viewer_data_layer_passes_under_node() {
    let root = oal_scenario::scenarios_dir()
        .parent()
        .expect("repository root")
        .to_path_buf();
    let node = std::env::var("NODE").unwrap_or_else(|_| "node".into());
    let version = Command::new(&node).arg("--version").output();
    let Some(v) = version.ok().filter(|o| o.status.success()) else {
        eprintln!("SKIPPED: node is not installed; the viewer's data layer was not exercised");
        return;
    };
    eprintln!("node {}", String::from_utf8_lossy(&v.stdout).trim());
    let out = Command::new(&node)
        .args(["--test", "views/test/"])
        .current_dir(&root)
        .output()
        .expect("node runs");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("# fail 0") || text.contains("fail 0"),
        "{text}"
    );
}
