//! The machine-readable fixtures under `fixtures/` match this crate's codecs.
//!
//! - `layout.json` is [`oal_contract::tensor::layout_json`]: the tensor layout as built.
//! - Every `records/NAME.json` parses with `from_json` and writes back byte for byte with
//!   `to_json`; `NAME.txt` is its `to_text` and `NAME.tensors.json` its tensors. The records
//!   themselves come from the engine; `oal-conformance/tests/contract_fixtures.rs` checks that
//!   they are still what the engine emits.
//!
//! To rewrite the layout and the derived files after a deliberate codec change:
//! `OAL_BLESS=1 cargo test -p oal-contract --test fixtures`.

use oal_contract::tensor::{layout_json, schema_digest, tensors_json, OBS_SCHEMA};
use oal_contract::{from_json, to_json, to_tensors, to_text, Tensors};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn bless() -> bool {
    std::env::var_os("OAL_BLESS").is_some()
}

fn check(path: &Path, want: &str) {
    if bless() {
        std::fs::write(path, want).unwrap();
        return;
    }
    let got = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}; rerun with OAL_BLESS=1", path.display()));
    assert_eq!(
        got,
        want,
        "{} is stale; rerun with OAL_BLESS=1",
        path.display()
    );
}

#[test]
fn the_layout_fixture_is_the_layout_as_built() {
    check(&fixtures().join("layout.json"), &layout_json());
    let v: serde_json::Value = serde_json::from_str(&layout_json()).unwrap();
    assert_eq!(v["schema"], OBS_SCHEMA);
    assert_eq!(v["schema_digest"], schema_digest());
    let names: Vec<_> = v["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        names,
        [
            "keys",
            "self_job",
            "peers",
            "history",
            "candidates",
            "valid"
        ]
    );
    // The column lists agree with the flat feature names.
    let flat: Vec<String> = v["blocks"].as_array().unwrap()[1..5]
        .iter()
        .flat_map(|b| {
            let block = b["name"].as_str().unwrap().to_string();
            b["columns"]
                .as_array()
                .unwrap()
                .iter()
                .map(move |c| format!("{block}.{}", c["name"].as_str().unwrap()))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(flat, oal_contract::feature_names());
}

#[test]
fn every_record_fixture_round_trips_and_its_renderings_are_current() {
    let dir = fixtures().join("records");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter_map(|n| {
            n.strip_suffix(".json")
                .filter(|s| !s.ends_with(".tensors"))
                .map(str::to_string)
        })
        .collect();
    names.sort();
    assert!(names.len() >= 6, "{names:?}");
    for name in names {
        let json = std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap();
        let r = from_json(&json).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            format!("{}\n", to_json(&r)),
            json,
            "{name}: JSON round trip"
        );
        check(&dir.join(format!("{name}.txt")), &to_text(&r));
        let t = to_tensors(&r);
        assert!(t.all_finite() && t.max_abs() <= 1.0, "{name}");
        check(&dir.join(format!("{name}.tensors.json")), &tensors_json(&t));
        // The tensors read back to the same values.
        let file = std::fs::read_to_string(dir.join(format!("{name}.tensors.json"))).unwrap();
        let back: Tensors = serde_json::from_str(&file).unwrap();
        assert_eq!(back, t, "{name}");
    }
}
