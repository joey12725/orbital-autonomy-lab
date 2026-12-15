//! `oal parents`: the resolved parent manifest of a sweep, without running any episode.
//!
//! ```text
//! oal parents --families DIR|FILE[,FILE...] [--family NAME]... [--seeds dev:N|S[,S...]|A..B]
//!             [--out parents.jsonl]
//! ```
//!
//! One JSON line per `(family, regime, parent seed)`: the role map (holders, bridge, returner,
//! derated worker, interrupted link, combined configuration, parent asset IDs), every drawn
//! generator value, the five exogenous digests, the manifest digests and the cohort size. It
//! generates scenarios and runs no engine, so it reveals no outcome. The experiment program
//! archives it beside the result rows (protocol OAL-CPU-01, section 1.3: parent ID mappings,
//! resolved hardware and exogenous intervention hashes) and counts role frequencies from it.
//! `A..B` is the half-open integer range of parent seeds.
//!
//! Each line carries a run fingerprint over the build, the line schema and the family digest
//! (see [`crate::provenance`]). With `--out FILE` the file is rewritten whole, and
//! `FILE.run.json` records the build and appends one entry per invocation.

use crate::provenance::{self, Build};
use crate::sweep::{load_families, parse_seeds, units, Opts};
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;

/// Subcommands this module handles.
pub const COMMANDS: [&str; 1] = ["parents"];

const USAGE: &str = "usage: oal parents --families DIR|FILE[,FILE...] [--family NAME]... \
[--seeds dev:N|S[,S...]|A..B] [--out parents.jsonl]";

/// Parses a seed list, adding the half-open integer range `A..B`.
pub fn seeds_arg(s: &str) -> Result<Vec<u64>, String> {
    if !s.contains(':') {
        if let Some((a, b)) = s.split_once("..") {
            let a: u64 = a.trim().parse().map_err(|e| format!("seeds `{s}`: {e}"))?;
            let b: u64 = b.trim().parse().map_err(|e| format!("seeds `{s}`: {e}"))?;
            if b <= a {
                return Err(format!("seeds `{s}`: empty range"));
            }
            return Ok((a..b).collect());
        }
    }
    parse_seeds(s)
}

/// The line schema tag.
pub const LINE_SCHEMA: &str = "oal.parents.line/1";

/// The parent lines for the selected families, regimes and seeds, in sweep unit order, each
/// bound to `build`.
pub fn parents(o: &Opts, build: &Build) -> Result<Vec<serde_json::Value>, String> {
    let fams = load_families(o)?;
    let schema = provenance::schema_digest(LINE_SCHEMA, &());
    let mut out = Vec::new();
    for u in units(&fams, &o.regimes, &o.seeds) {
        let f = &fams[u.family];
        let digest = f.digest.to_string();
        let fp = provenance::fingerprint(build, &schema, &[("family_digest", &digest)]);
        let mut line = match f.episode_direct(&u.regime, u.seed) {
            Ok(ep) => {
                let d = &ep.loaded.digests;
                json!({
                    "scenario_family": f.name,
                    "family_digest": f.digest.to_string(),
                    "regime": u.regime,
                    "seed": u.seed,
                    "scenario": ep.loaded.scenario.name,
                    "cut": ep.cut,
                    "outage_s": ep.outage_s,
                    "cohort_jobs": ep.jobs,
                    "roles": ep.roles,
                    "draws": ep.draws,
                    "exogenous": ep.exo,
                    "physics_digest": d.physics.to_string(),
                    "scenario_digest": d.scenario.to_string(),
                    "population_digest": d.population.to_string(),
                })
            }
            Err(r) => json!({
                "scenario_family": f.name,
                "regime": u.regime,
                "seed": u.seed,
                "rejected": r.reason,
            }),
        };
        line["run_fingerprint"] = fp.into();
        out.push(line);
    }
    Ok(out)
}

/// `oal parents`: writes the lines to `--out`, or returns them.
pub fn cli(args: impl Iterator<Item = String>) -> Result<String, String> {
    let mut o = Opts::default();
    let mut out: Option<PathBuf> = None;
    let mut it = args;
    while let Some(x) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match x.as_str() {
            "--families" => o.families = val("--families")?.split(',').map(PathBuf::from).collect(),
            "--family" => o.family_names.push(val("--family")?),
            "--regime" => o.regimes.push(val("--regime")?),
            "--seeds" => o.seeds = seeds_arg(&val("--seeds")?)?,
            "--out" => out = Some(PathBuf::from(val("--out")?)),
            s => return Err(format!("unknown option `{s}`\n{USAGE}")),
        }
    }
    let start = provenance::utc_now();
    let build = Build::current();
    let lines = parents(&o, &build)?;
    let mut buf = Vec::new();
    for l in &lines {
        serde_json::to_writer(&mut buf, l).map_err(|e| e.to_string())?;
        buf.push(b'\n');
    }
    match out {
        Some(p) => {
            let mut f = std::fs::File::create(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            f.write_all(&buf)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            let mpath = PathBuf::from(format!("{}.run.json", p.display()));
            let manifest = json!({
                "schema": "oal.parents/1",
                "evidence": "simulated",
                "provenance": { "build": build.json(), "line_schema": LINE_SCHEMA },
                "seeds": o.seeds,
                "lines": lines.len(),
            });
            let this = json!({
                "start_utc": start,
                "stop_utc": provenance::utc_now(),
                "lines": lines.len(),
                "build": build.json(),
            });
            provenance::write_manifest(&mpath, manifest, this)?;
            Ok(format!(
                "wrote {} parent lines to {}",
                lines.len(),
                p.display()
            ))
        }
        None => String::from_utf8(buf)
            .map(|s| s.trim_end().to_string())
            .map_err(|e| e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_ranges_are_half_open() {
        assert_eq!(seeds_arg("10..13").unwrap(), vec![10, 11, 12]);
        assert!(seeds_arg("5..5").is_err());
        assert_eq!(seeds_arg("4,9").unwrap(), vec![4, 9]);
        assert_eq!(seeds_arg("dev:2").unwrap().len(), 2);
    }

    #[test]
    fn parent_lines_carry_roles_and_digests_without_running() {
        let o = Opts {
            families: vec![oal_scenario::families::families_dir().join("prereg-a")],
            family_names: vec!["prereg_a2".into()],
            regimes: vec!["c02_ample".into()],
            seeds: vec![1000, 1001],
            ..Opts::default()
        };
        let lines = parents(&o, &Build::current()).unwrap();
        assert_eq!(lines.len(), 2);
        for l in &lines {
            assert_eq!(l["run_fingerprint"].as_str().unwrap().len(), 64);
            assert!(l["roles"]["derated"].is_string(), "{l}");
            assert_eq!(l["cohort_jobs"], 6);
            assert!(l["exogenous"]["all"].is_string());
        }
    }
}
