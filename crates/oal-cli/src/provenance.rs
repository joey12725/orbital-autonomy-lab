//! Run provenance for the resumable runners (`oal sweep`, `oal gaps`, `oal parents` and
//! `oal-mission`).
//!
//! **Build identity.** A build is identified by one value: the SHA-256 of the bytes of the
//! executable that ran ([`Build::binary_sha256`]). It is the same digest the program freeze
//! record holds for each binary (`binaries_sha256` in `python/oal/program/freeze.py`, which
//! hashes the files with Python's `hashlib.sha256`), so a row, a run manifest and the freeze
//! record name a build the same way. Nothing about the source tree is read at run time: the
//! git revision and whether the tree was clean are recorded once, by the freeze record, and
//! an evaluation run checks its binary against that record (`oal sweep --freeze`).
//!
//! **Run fingerprint.** Every row carries a hash of the row schema, the build identity and the
//! inputs that produced the row (family digest, canonical policy spec, rules revision and the
//! like). A resumed run recomputes the fingerprint each existing row should have and refuses
//! to append to a file holding any row it would not have written itself. Each invocation
//! appends one entry, with its start and stop times, to the run manifest's `invocations` list.
//!
//! Wall-clock times appear only in manifests, never in a row, digest or fingerprint.

use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// The build that is running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    /// SHA-256 of the running executable's bytes, lower-case hex: the build's identity.
    pub binary_sha256: String,
    /// The build profile, a property of the binary (descriptive; the digest already fixes it).
    pub profile: &'static str,
}

impl Build {
    /// Hashes the running executable. An unreadable executable has the identity
    /// `unreadable`, which matches no freeze record.
    pub fn current() -> Build {
        Build {
            binary_sha256: std::env::current_exe()
                .and_then(std::fs::read)
                .map(|b| sha256_hex(&b))
                .unwrap_or_else(|_| "unreadable".into()),
            profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "binary_sha256": self.binary_sha256,
            "build_profile": self.profile,
            "identity": "sha256 of the executable that ran",
        })
    }

    /// Refuses unless `record` (a program freeze record, `oal.program.freeze/1`) holds this
    /// binary's digest under `binaries_sha256[name]`. With `held_out`, the record must also be
    /// an evaluation freeze (`mode = "eval"`); one taken from a dirty tree under the explicit
    /// `OAL_ALLOW_DIRTY=1` override says `frozen = false`, which the analysis refuses to call
    /// confirmatory. Returns the part of the record a run manifest keeps.
    pub fn check_freeze(
        &self,
        record: &Value,
        name: &str,
        held_out: bool,
    ) -> Result<Value, String> {
        if record["schema"] != "oal.program.freeze/1" {
            return Err(format!(
                "the freeze record has schema {}, not oal.program.freeze/1",
                record["schema"]
            ));
        }
        let want = record["binaries_sha256"][name].as_str().ok_or_else(|| {
            format!(
                "the freeze record holds no digest for `{name}` (binaries_sha256.{name}): it \
                 was written without --oal-bin"
            )
        })?;
        if want != self.binary_sha256 {
            return Err(format!(
                "this `{name}` binary (sha256 {}) is not the binary the freeze record holds \
                 (sha256 {want}); run the frozen build, or freeze again from a clean tree",
                self.binary_sha256
            ));
        }
        if held_out && record["mode"] != "eval" {
            return Err(format!(
                "held-out parents need an evaluation freeze record; this one has mode {}",
                record["mode"]
            ));
        }
        Ok(json!({
            "fingerprint": record["fingerprint"],
            "mode": record["mode"],
            "frozen": record["frozen"],
            "git_revision": record["git_revision"],
            "binary_sha256": self.binary_sha256,
        }))
    }
}

/// Reads a program freeze record.
pub fn read_freeze(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// SHA-256 (FIPS 180-4) of `bytes`, lower-case hex: the digest `hashlib.sha256` gives.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let full = bytes.len() / 64 * 64;
    let mut tail = bytes[full..].to_vec();
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&((bytes.len() as u64).wrapping_mul(8)).to_be_bytes());
    let mut w = [0u32; 64];
    for block in bytes[..full].chunks_exact(64).chain(tail.chunks_exact(64)) {
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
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

/// The run fingerprint of one row: the schema, the build identity and the named inputs, in
/// order.
pub fn fingerprint(build: &Build, schema: &str, inputs: &[(&str, &str)]) -> String {
    let mut h = blake3::Hasher::new_derive_key("oal run fingerprint v2");
    let fixed = [
        ("schema", schema),
        ("binary_sha256", build.binary_sha256.as_str()),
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
    let refuse = |why: String| {
        Err(format!(
            "{}: line {line}: {why}. Refusing to resume: rows of different versions would mix. \
             This run is the {} build with binary sha256 {}; earlier invocations are listed in \
             the run manifest. Write to a fresh output to start over.",
            path.display(),
            build.profile,
            &build.binary_sha256[..build.binary_sha256.len().min(16)],
        ))
    };
    let want = match expected {
        Ok(w) => w,
        Err(e) => return refuse(e),
    };
    match row.get("run_fingerprint").and_then(Value::as_str) {
        None => refuse("the row has no run fingerprint (written before fingerprints)".into()),
        Some(have) if have != want => refuse(format!(
            "the row's run fingerprint {have} differs from this run's {want} (another binary, \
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

/// Writes the whole file `path` through a temporary file beside it, flushed to disk, and a
/// rename, so a kill leaves the old file or the new one, never one cut short or empty.
pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let mut f = std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    f.write_all(text.as_bytes())
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes `manifest` with `this` appended to the earlier invocations already recorded there.
pub fn write_manifest(path: &Path, mut manifest: Value, this: Value) -> Result<(), String> {
    let mut all = invocations(path);
    all.push(this);
    manifest["invocations"] = Value::Array(all);
    write_atomic(
        path,
        &(serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())? + "\n"),
    )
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
    write_atomic(
        path,
        &(serde_json::to_string_pretty(&m).map_err(|e| e.to_string())? + "\n"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> Build {
        Build {
            binary_sha256: "00".repeat(32),
            profile: "release",
        }
    }

    #[test]
    fn sha256_matches_the_fips_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        // Lengths around the padding boundary (55, 56, 63, 64 bytes) all hash.
        for n in [55, 56, 63, 64, 65] {
            assert_eq!(sha256_hex(&vec![0u8; n]).len(), 64);
        }
    }

    #[test]
    fn the_build_identity_is_the_digest_of_the_running_binary() {
        let b = Build::current();
        let exe = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        assert_eq!(b.binary_sha256, sha256_hex(&exe));
        assert_eq!(Build::current(), b);
    }

    #[test]
    fn the_freeze_record_must_hold_this_binary() {
        let b = build();
        let rec = |digest: &str, mode: &str, frozen: bool| {
            json!({
                "schema": "oal.program.freeze/1",
                "mode": mode,
                "frozen": frozen,
                "fingerprint": "f",
                "git_revision": "r",
                "binaries_sha256": { "oal": digest },
            })
        };
        let ok = b
            .check_freeze(&rec(&b.binary_sha256, "eval", true), "oal", true)
            .unwrap();
        assert_eq!(ok["binary_sha256"], b.binary_sha256);
        assert!(b
            .check_freeze(&rec(&b.binary_sha256, "dev", false), "oal", false)
            .is_ok());
        let e = b
            .check_freeze(&rec(&"11".repeat(32), "eval", true), "oal", true)
            .unwrap_err();
        assert!(
            e.contains("is not the binary the freeze record holds"),
            "{e}"
        );
        let e = b
            .check_freeze(&rec(&b.binary_sha256, "dev", false), "oal", true)
            .unwrap_err();
        assert!(e.contains("need an evaluation freeze record"), "{e}");
        let e = b
            .check_freeze(&rec(&b.binary_sha256, "eval", true), "oal-mission", true)
            .unwrap_err();
        assert!(e.contains("no digest for `oal-mission`"), "{e}");
        let e = b
            .check_freeze(&json!({"schema": "x"}), "oal", false)
            .unwrap_err();
        assert!(e.contains("oal.program.freeze/1"), "{e}");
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
        let mut c = b.clone();
        c.binary_sha256 = "11".repeat(32);
        variants.push(fingerprint(&c, "s", &[("family", "f"), ("policy", "p")]));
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
