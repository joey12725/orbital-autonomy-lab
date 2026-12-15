//! The program's parent seed registry, `experiments/program/seeds.toml`, as the generators see
//! it.
//!
//! The registry is the one source of truth for every namespace of protocol OAL-CPU-01
//! (docs/preregistration.md, section 1.3). It is compiled into this crate, so a generator's
//! development and evaluation ranges cannot drift from the file that
//! `python -m oal.program.seeds --check` proves pairwise disjoint. Ranges are half-open.

use std::ops::Range;
use toml::Value;

/// The registry as committed.
pub const REGISTRY_TOML: &str = include_str!("../../../experiments/program/seeds.toml");

/// The half-open seed range of a `[[namespace]]` entry.
///
/// Panics if the registry has no such namespace or the entry is malformed: the registry is
/// compiled in, and the unit tests below read every name the generators use.
pub fn namespace(name: &str) -> Range<u64> {
    try_namespace(name).unwrap_or_else(|e| panic!("experiments/program/seeds.toml: {e}"))
}

/// The half-open seed range of a `[[namespace]]` entry, or why it cannot be read.
pub fn try_namespace(name: &str) -> Result<Range<u64>, String> {
    let reg: Value = toml::from_str(REGISTRY_TOML).map_err(|e| e.to_string())?;
    let entries = reg
        .get("namespace")
        .and_then(Value::as_array)
        .ok_or("no [[namespace]] entries")?;
    let mut found = entries
        .iter()
        .filter(|e| e.get("name").and_then(Value::as_str) == Some(name));
    let e = found.next().ok_or(format!("no namespace `{name}`"))?;
    if found.next().is_some() {
        return Err(format!("namespace `{name}` is declared twice"));
    }
    let int = |k: &str| {
        e.get(k)
            .and_then(Value::as_integer)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(format!("namespace `{name}` has no non-negative `{k}`"))
    };
    let (start, stop) = (int("start")?, int("stop")?);
    if stop <= start {
        return Err(format!("namespace `{name}` is empty"));
    }
    Ok(start..stop)
}

/// Whether a namespace is declared held out.
pub fn held_out(name: &str) -> bool {
    let reg: Value = toml::from_str(REGISTRY_TOML).expect("the registry parses");
    reg.get("namespace")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|e| e.get("name").and_then(Value::as_str) == Some(name))
        .and_then(|e| e.get("held_out"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| panic!("experiments/program/seeds.toml: no held_out for `{name}`"))
}

/// The held-out namespace a parent seed belongs to, if any.
pub fn held_out_namespace_of(seed: u64) -> Option<String> {
    let reg: Value = toml::from_str(REGISTRY_TOML).expect("the registry parses");
    reg.get("namespace")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|e| e.get("name").and_then(Value::as_str))
        .find(|n| held_out(n) && try_namespace(n).is_ok_and(|r| r.contains(&seed)))
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_out_seeds_name_their_namespace() {
        assert_eq!(
            held_out_namespace_of(100_000).as_deref(),
            Some("split_eval")
        );
        assert_eq!(
            held_out_namespace_of(101_023).as_deref(),
            Some("split_eval")
        );
        assert_eq!(held_out_namespace_of(101_024), None);
        assert_eq!(held_out_namespace_of(10_000), None);
        assert_eq!(held_out_namespace_of(1_000), None);
    }

    #[test]
    fn the_generators_namespaces_are_in_the_registry() {
        assert_eq!(namespace("incident_dev"), 200_000..200_030);
        assert_eq!(namespace("incident_eval"), 210_000..210_640);
        assert_eq!(namespace("mission_dev"), 500_000..500_008);
        assert_eq!(namespace("mission_eval"), 510_000..510_064);
        for (dev, eval) in [
            ("split_dev", "split_eval"),
            ("incident_dev", "incident_eval"),
            ("mission_dev", "mission_eval"),
        ] {
            assert!(!held_out(dev), "{dev}");
            assert!(held_out(eval), "{eval}");
        }
        assert!(try_namespace("no_such_namespace").is_err());
    }
}
