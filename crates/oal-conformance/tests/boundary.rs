//! The contract boundary: policies depend on the contract only, never on the engine.

use std::path::Path;

fn deps(krate: &str) -> Vec<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(krate)
        .join("Cargo.toml");
    let text = std::fs::read_to_string(&path).unwrap();
    let doc: toml::Table = toml::from_str(&text).unwrap();
    let mut out = Vec::new();
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(t) = doc.get(section).and_then(|v| v.as_table()) {
            out.extend(t.keys().cloned());
        }
    }
    out
}

#[test]
fn oal_policy_depends_on_the_contract_only() {
    assert_eq!(deps("oal-policy"), vec!["oal-contract".to_string()]);
}

#[test]
fn the_contract_does_not_depend_on_the_engine() {
    let d = deps("oal-contract");
    assert!(!d.iter().any(|x| x.starts_with("oal-")), "{d:?}");
}
