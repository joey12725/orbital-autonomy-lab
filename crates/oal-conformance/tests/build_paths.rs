//! No shipped code compiles in the path of the checkout it was built in.
//!
//! A build is identified by the SHA-256 of its binaries and of the native extension
//! (python/oal/program/freeze.py; amendment 1 of docs/amendments.md binds every run to it), and
//! committed frozen files pin it. A path compiled into a binary would make that identity depend
//! on where the repository is checked out, and a fresh clone of the frozen commit would be
//! refused as another build. The release build remaps the paths rustc writes itself
//! (`program_cargo_env` in experiments/program/common.sh); what it cannot remap is a path the
//! code asks for as a value, `env!("CARGO_MANIFEST_DIR")` above all. Shipped code finds the
//! checkout at run time instead (`oal_scenario::repo_dir`). Tests may use it.

use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn shipped_code_names_no_build_path() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&crates).unwrap() {
        let src = entry.unwrap().path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    assert!(files.len() > 50, "found only {} source files", files.len());
    let forbidden = [
        "CARGO_MANIFEST_DIR",
        "CARGO_TARGET_DIR",
        "env!(\"OUT_DIR\")",
    ];
    let mut found = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        // Unit tests sit after the first #[cfg(test)]; they are not shipped.
        let shipped = text.split("#[cfg(test)]").next().unwrap();
        for (n, line) in shipped.lines().enumerate() {
            let code = line.split("//").next().unwrap();
            for bad in forbidden {
                if code.contains(bad) {
                    found.push(format!("{}:{}: {bad}", f.display(), n + 1));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "shipped code compiles in a build path (use oal_scenario::repo_dir): {found:#?}"
    );
}
