//! Run provenance for the resumable runners (`oal sweep`, `oal gaps`, `oal parents` and
//! `oal-mission`).
//!
//! Every row carries a run fingerprint: a hash of the row schema, the build (git revision,
//! whether the tree was dirty, the running binary's hash, the build profile) and the inputs
//! that produced the row (family digest, canonical policy spec, rules revision and the like).
//! A resumed run recomputes the fingerprint each existing row should have and refuses to
//! append to a file holding any row it would not have written itself. Each invocation appends
//! one entry, with its start and stop times, to the run manifest's `invocations` list.
//!
//! Wall-clock times appear only in manifests, never in a row, digest or fingerprint.

use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The build that is running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub git_revision: String,
    pub tree_dirty: bool,
    /// BLAKE3 of the running executable's bytes.
    pub binary_blake3: String,
    pub profile: &'static str,
}

/// The source tree this binary was built from.
pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn git(args: &[&str]) -> Option<String> {
    let o = std::process::Command::new("git")
        .args(args)
        .current_dir(repo())
        .output()
        .ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

impl Build {
    /// Reads the revision and tree state with `git`, and hashes the running executable. An
    /// unreadable revision is `unknown`, and an unreadable tree counts as dirty.
    pub fn current() -> Build {
        let binary_blake3 = std::env::current_exe()
            .and_then(std::fs::read)
            .map(|b| blake3::hash(&b).to_hex().to_string())
            .unwrap_or_else(|_| "unreadable".into());
        Build {
            git_revision: git(&["rev-parse", "HEAD"])
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".into()),
            tree_dirty: git(&["status", "--porcelain", "--untracked-files=no"])
                .is_none_or(|s| !s.trim().is_empty()),
            binary_blake3,
            profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "git_revision": self.git_revision,
            "tree_dirty": self.tree_dirty,
            "binary_blake3": self.binary_blake3,
            "build_profile": self.profile,
        })
    }
}

/// The digest of a row schema: a tag plus the sorted column names of a serialized row.
pub fn schema_digest<T: Serialize>(tag: &str, row: &T) -> String {
    let cols: BTreeSet<String> = match serde_json::to_value(row) {
        Ok(Value::Object(m)) => m.keys().cloned().collect(),
        _ => BTreeSet::new(),
    };
    let mut h = blake3::Hasher::new_derive_key("oal row schema v1");
    for s in std::iter::once(tag.to_string()).chain(cols) {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// The run fingerprint of one row: the schema, the build and the named inputs, in order.
pub fn fingerprint(build: &Build, schema: &str, inputs: &[(&str, &str)]) -> String {
    let mut h = blake3::Hasher::new_derive_key("oal run fingerprint v1");
    let dirty = if build.tree_dirty { "dirty" } else { "clean" };
    let fixed = [
        ("schema", schema),
        ("git_revision", build.git_revision.as_str()),
        ("tree", dirty),
        ("binary_blake3", build.binary_blake3.as_str()),
        ("build_profile", build.profile),
    ];
    for (k, v) in fixed.iter().chain(inputs) {
        for s in [k, v] {
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
    }
    h.finalize().to_hex().to_string()
}

/// Checks one existing row against the fingerprint this run would give it. `expected` is
/// `Err` when this run cannot produce such a row at all (an unknown family, say).
pub fn check_row(
    path: &Path,
    line: usize,
    row: &Value,
    expected: Result<String, String>,
    build: &Build,
) -> Result<(), String> {
    let refuse =
        |why: String| {
            Err(format!(
            "{}: line {line}: {why}. Refusing to resume: rows of different versions would mix. \
             This run is revision {}{} ({} build, binary {}); earlier invocations are listed in \
             the run manifest. Write to a fresh output to start over.",
            path.display(),
            build.git_revision,
            if build.tree_dirty { " with uncommitted changes" } else { "" },
            build.profile,
            &build.binary_blake3[..build.binary_blake3.len().min(16)],
        ))
        };
    let want = match expected {
        Ok(w) => w,
        Err(e) => return refuse(e),
    };
    match row.get("run_fingerprint").and_then(Value::as_str) {
        None => refuse("the row has no run fingerprint (written before fingerprints)".into()),
        Some(have) if have != want => refuse(format!(
            "the row's run fingerprint {have} differs from this run's {want} (another build, \
             family, policy, rules revision or schema wrote it)"
        )),
        Some(_) => Ok(()),
    }
}

/// The current UTC time as `YYYY-MM-DDTHH:MM:SSZ`, for manifests only.
pub fn utc_now() -> String {
    let s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    utc(s)
}

/// Seconds since the Unix epoch as a UTC timestamp (proleptic Gregorian).
fn utc(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // Civil date from a day count (H. Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        sod / 3_600,
        sod % 3_600 / 60,
        sod % 60
    )
}

/// The `invocations` list of an existing manifest, or an empty one.
pub fn invocations(manifest: &Path) -> Vec<Value> {
    std::fs::read_to_string(manifest)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("invocations").and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

/// Writes `manifest` with `this` appended to the earlier invocations already recorded there.
pub fn write_manifest(path: &Path, mut manifest: Value, this: Value) -> Result<(), String> {
    let mut all = invocations(path);
    all.push(this);
    manifest["invocations"] = Value::Array(all);
    std::fs::write(
        path,
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

/// Merges `extra` into the last recorded invocation of `path`, for a runner that records its
/// invocation when it starts (so an interrupted or refused run still leaves its start time)
/// and completes it when it stops. `manifest`, when given, replaces the other top-level fields.
pub fn finish_invocation(path: &Path, manifest: Option<Value>, extra: Value) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut m: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(mut top) = manifest {
        top["invocations"] = m["invocations"].take();
        m = top;
    }
    let last = m
        .get_mut("invocations")
        .and_then(Value::as_array_mut)
        .and_then(|a| a.last_mut())
        .ok_or_else(|| format!("{}: no invocation to finish", path.display()))?;
    if let (Some(dst), Value::Object(src)) = (last.as_object_mut(), extra) {
        dst.extend(src);
    }
    std::fs::write(
        path,
        serde_json::to_string_pretty(&m).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> Build {
        Build {
            git_revision: "abc".into(),
            tree_dirty: false,
            binary_blake3: "00".repeat(32),
            profile: "release",
        }
    }

    #[test]
    fn utc_timestamps_match_known_dates() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(1_797_208_496), "2026-12-14T00:34:56Z");
    }

    #[test]
    fn every_component_moves_the_fingerprint() {
        let b = build();
        let base = fingerprint(&b, "s", &[("family", "f"), ("policy", "p")]);
        assert_eq!(
            base,
            fingerprint(&b, "s", &[("family", "f"), ("policy", "p")])
        );
        let mut variants = vec![
            fingerprint(&b, "s2", &[("family", "f"), ("policy", "p")]),
            fingerprint(&b, "s", &[("family", "g"), ("policy", "p")]),
            fingerprint(&b, "s", &[("family", "f"), ("policy", "q")]),
        ];
        for edit in [
            |b: &mut Build| b.git_revision = "abd".into(),
            |b: &mut Build| b.tree_dirty = true,
            |b: &mut Build| b.binary_blake3 = "11".repeat(32),
            |b: &mut Build| b.profile = "debug",
        ] {
            let mut c = b.clone();
            edit(&mut c);
            variants.push(fingerprint(&c, "s", &[("family", "f"), ("policy", "p")]));
        }
        for v in &variants {
            assert_ne!(v, &base);
        }
    }

    #[test]
    fn a_row_without_or_with_another_fingerprint_is_refused() {
        let b = build();
        let p = Path::new("rows.jsonl");
        let ok = json!({"run_fingerprint": "x"});
        assert!(check_row(p, 1, &ok, Ok("x".into()), &b).is_ok());
        let e = check_row(p, 2, &ok, Ok("y".into()), &b).unwrap_err();
        assert!(
            e.contains("line 2") && e.contains("Refusing to resume"),
            "{e}"
        );
        let e = check_row(p, 3, &json!({}), Ok("x".into()), &b).unwrap_err();
        assert!(e.contains("no run fingerprint"), "{e}");
        let e = check_row(p, 4, &ok, Err("unknown family `z`".into()), &b).unwrap_err();
        assert!(e.contains("unknown family"), "{e}");
    }

    #[test]
    fn manifests_keep_every_invocation() {
        let dir = std::env::temp_dir().join(format!("oal-prov-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let m = dir.join("run.json");
        let _ = std::fs::remove_file(&m);
        write_manifest(&m, json!({"schema": "t"}), json!({"n": 1})).unwrap();
        write_manifest(&m, json!({"schema": "t"}), json!({"n": 2})).unwrap();
        let inv = invocations(&m);
        assert_eq!(inv, vec![json!({"n": 1}), json!({"n": 2})]);
        finish_invocation(&m, Some(json!({"schema": "u"})), json!({"stop_utc": "t"})).unwrap();
        let inv = invocations(&m);
        assert_eq!(inv, vec![json!({"n": 1}), json!({"n": 2, "stop_utc": "t"})]);
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&m).unwrap()).unwrap();
        assert_eq!(v["schema"], "u");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
