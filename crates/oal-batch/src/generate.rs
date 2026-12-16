//! Split-family and judgment parents generated in process: the text `oal episode` (or
//! `oal-judgment manifest`) prints, without a subprocess and without re-reading the family files
//! for every parent.
//!
//! These episodes are built through the generators' TOML text path, not the direct one:
//! [`Family::episode_with`] renders the drawn episode as TOML text and parses it back
//! (`split_gen::generate`: `to_toml_text`, `manifest_from_text`, `resolve`), and
//! [`SplitFamilies::episode_with_text`] serializes the blocks once more for the exact text. What is
//! saved is the subprocess and the second parse of that text by the engine (the episode reaches
//! `BatchEnv` already resolved). [`Family::episode_direct_with`], which `oal sweep` and `oal
//! parents` use, is a separate builder that never renders TOML; Experiment F's generator and
//! Experiment D's mixture environment do not use it. The two builders agree on the resolved
//! scenario and its digests over 500 development parents of every split family
//! (`direct_and_text_episode_paths_match_over_500_dev_parents_of_every_family` in
//! oal-conformance).
//!
//! [`SplitFamilies::manifest_text`] must stay byte-identical to `oal episode --families DIR
//! --family F --regime R --seed S` (`oal_cli::sweep::cli_episode` without `--uncut`): the same
//! generator call, the same absolute fleet path and the same two header lines. The Python
//! suite compares the two over 208 parents of every primary Experiment D condition
//! (`test_native_generator_matches_oal_episode`). The absolute fleet path is for loading only:
//! the digests hash it as the scenarios-relative path the family files write
//! (`oal_scenario::Manifest::digests`), so they do not depend on the checkout's location.
//! Experiment F's audit regenerates its sample from the binaries' text instead of these
//! episodes (`f_audit.reference_parent`).

use oal_scenario::families::Family;
use oal_scenario::judgment_gen::{self, Cell, JudgmentFamily};
use oal_scenario::{Loaded, Manifest};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// One resolved split or judgment episode generated in process through the generator's TOML
/// text path (rendered and parsed once inside the generator; the engine does not parse it again).
#[derive(Clone)]
pub struct GeneratedEpisode {
    pub loaded: Arc<Loaded>,
    /// Island roles from the split generator (empty for judgment episodes).
    pub roles: BTreeMap<String, u32>,
    /// All scenario role -> asset ID pairs (matches `[population].roles`).
    pub all_assets: BTreeMap<String, u32>,
    /// Optional exact manifest text (present when requested for hashing/provenance).
    pub text: Option<String>,
}

impl GeneratedEpisode {
    /// Looks up a single job by `job_id` in the resolved scenario, returning
    /// `(holder_role, release_time_us, value)` if unique.
    pub fn focal_job(&self, job_id: u64) -> Result<(String, i64, u32), String> {
        let sc = &self.loaded.scenario;
        let mut found = None;
        let mut count = 0usize;
        for j in &sc.jobs {
            if j.id.0 == job_id {
                count += 1;
                found = Some(j);
            }
        }
        if count != 1 {
            return Err(format!(
                "the manifest has {count} job blocks with id {job_id}"
            ));
        }
        let j = found.expect("checked");
        let holder = sc
            .nodes
            .iter()
            .find(|n| n.asset == j.holder)
            .map(|n| n.role.clone())
            .ok_or_else(|| format!("job {job_id} holder {:?} not in nodes", j.holder))?;
        Ok((holder, j.release.0, j.value))
    }
}

fn all_role_assets(loaded: &Loaded) -> BTreeMap<String, u32> {
    loaded
        .scenario
        .nodes
        .iter()
        .map(|n| (n.role.clone(), n.asset.0))
        .collect()
}

fn apply_overrides_fast<S: AsRef<str>>(
    manifest: &mut Manifest,
    mut loaded: Loaded,
    overrides: &[S],
) -> Result<Loaded, String> {
    if overrides.is_empty() {
        loaded.digests = manifest.digests();
        return Ok(loaded);
    }
    manifest.apply_sets(overrides)?;
    let only_policy_default = overrides.iter().all(|s| {
        s.as_ref()
            .split_once('=')
            .is_some_and(|(k, _)| k.trim() == "policy.default")
    });
    if only_policy_default {
        if let Some(default) = manifest
            .blocks
            .get("policy")
            .and_then(|v| v.get("default"))
            .and_then(toml::Value::as_str)
        {
            loaded.policy.default = default.to_string();
        }
        loaded.digests = manifest.digests();
        Ok(loaded)
    } else {
        manifest.resolve()
    }
}

/// The split families of one directory, loaded once.
pub struct SplitFamilies {
    families: Vec<Family>,
}

fn absolutize_fleet(blocks: &mut BTreeMap<String, toml::Value>, base_dir: &Path) {
    if let Some(p) = blocks
        .get_mut("population")
        .and_then(toml::Value::as_table_mut)
    {
        let rel = p
            .get("fleet")
            .and_then(toml::Value::as_str)
            .unwrap_or("../experiments/fleet/mixed.toml")
            .to_string();
        let abs = base_dir.join(rel);
        let abs = abs.canonicalize().unwrap_or(abs);
        p.insert(
            "fleet".into(),
            toml::Value::String(abs.display().to_string()),
        );
    }
}

impl SplitFamilies {
    /// Every split family of `dir`, as [`Family::load_dir`] reads them.
    pub fn load(dir: &Path) -> Result<SplitFamilies, String> {
        Ok(SplitFamilies {
            families: Family::load_dir(dir)?,
        })
    }

    /// Generates and resolves one episode in process (through the generator's TOML text path),
    /// with the fleet path made absolute and `overrides` applied identically to
    /// [`crate::load_manifest`] over [`Self::manifest_text`].
    pub fn episode_loaded<S: AsRef<str>>(
        &self,
        name: &str,
        regime: &str,
        seed: u64,
        overrides: &[S],
    ) -> Result<GeneratedEpisode, String> {
        self.build_episode(name, regime, seed, overrides, false)
    }

    /// Like [`Self::episode_loaded`], also returning the exact `oal episode` manifest text.
    pub fn episode_with_text<S: AsRef<str>>(
        &self,
        name: &str,
        regime: &str,
        seed: u64,
        overrides: &[S],
    ) -> Result<GeneratedEpisode, String> {
        self.build_episode(name, regime, seed, overrides, true)
    }

    fn build_episode<S: AsRef<str>>(
        &self,
        name: &str,
        regime: &str,
        seed: u64,
        overrides: &[S],
        with_text: bool,
    ) -> Result<GeneratedEpisode, String> {
        let f = self
            .families
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("no family named `{name}`"))?;
        let mut ep = f
            .episode_with(regime, seed, &[])
            .map_err(|r| r.to_string())?;
        absolutize_fleet(&mut ep.manifest.blocks, &ep.manifest.base_dir);
        let text = if with_text {
            let body = toml::to_string(&ep.manifest.blocks).map_err(|e| e.to_string())?;
            Some(format!(
                "# {name}/{regime}, parent seed {seed}. Generated; fleet path made absolute.\n# roles: {}\n{body}\n",
                serde_json::to_string(&ep.roles).map_err(|e| e.to_string())?
            ))
        } else {
            None
        };
        let loaded = apply_overrides_fast(&mut ep.manifest, ep.loaded, overrides)?;
        let all_assets = all_role_assets(&loaded);
        Ok(GeneratedEpisode {
            loaded: Arc::new(loaded),
            roles: ep.roles.assets,
            all_assets,
            text,
        })
    }

    /// The generated manifest of one parent, with the fleet path made absolute and the
    /// `# roles:` header, exactly as `oal episode` prints it (with its final line break).
    pub fn manifest_text(&self, name: &str, regime: &str, seed: u64) -> Result<String, String> {
        let f = self
            .families
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("no family named `{name}`"))?;
        let ep = f
            .episode_with(regime, seed, &[])
            .map_err(|r| r.to_string())?;
        let mut blocks = ep.manifest.blocks.clone();
        absolutize_fleet(&mut blocks, &ep.manifest.base_dir);
        let text = toml::to_string(&blocks).map_err(|e| e.to_string())?;
        Ok(format!(
            "# {name}/{regime}, parent seed {seed}. Generated; fleet path made absolute.\n# roles: {}\n{text}\n",
            serde_json::to_string(&ep.roles).map_err(|e| e.to_string())?
        ))
    }
}

/// One judgment family file loaded once, generating cells in process identically to
/// `oal-judgment manifest`.
pub struct JudgmentFamilies {
    family: JudgmentFamily,
}

impl JudgmentFamilies {
    pub fn load(path: &Path) -> Result<JudgmentFamilies, String> {
        Ok(JudgmentFamilies {
            family: JudgmentFamily::from_path(path)?,
        })
    }

    pub fn manifest_text(&self, cell: &str, parent: u64) -> Result<String, String> {
        let c = Cell::parse(cell).ok_or_else(|| format!("bad cell `{cell}`"))?;
        let ep = judgment_gen::generate(&self.family, parent, c).map_err(|r| r.reason)?;
        Ok(ep.text)
    }

    pub fn episode_with_text<S: AsRef<str>>(
        &self,
        cell: &str,
        parent: u64,
        overrides: &[S],
    ) -> Result<GeneratedEpisode, String> {
        let c = Cell::parse(cell).ok_or_else(|| format!("bad cell `{cell}`"))?;
        let mut ep = judgment_gen::generate(&self.family, parent, c).map_err(|r| r.reason)?;
        let loaded = apply_overrides_fast(&mut ep.manifest, ep.loaded, overrides)?;
        let all_assets = all_role_assets(&loaded);
        Ok(GeneratedEpisode {
            loaded: Arc::new(loaded),
            roles: ep.plan.assets,
            all_assets,
            text: Some(ep.text),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episode_loaded_matches_manifest_text_roundtrip() {
        let dir = oal_scenario::scenarios_dir().join("families/prereg-a");
        let sf = SplitFamilies::load(&dir).expect("families load");
        for fam in ["prereg_a1", "prereg_a2", "prereg_a3"] {
            for regime in ["c02_ample", "c10_ample", "c30_ample"] {
                let text = sf.manifest_text(fam, regime, 1001).expect("text");
                let via_text =
                    crate::load_manifest(&text, &["policy.default=edf_pull"]).expect("parse");
                let direct = sf
                    .episode_with_text(fam, regime, 1001, &["policy.default=edf_pull"])
                    .expect("direct");
                assert_eq!(direct.text.as_deref(), Some(text.as_str()));
                assert_eq!(
                    direct.loaded.digests.physics, via_text.digests.physics,
                    "{fam}/{regime}"
                );
                assert_eq!(direct.loaded.policy, via_text.policy);
                assert_eq!(direct.loaded.scenario.nodes, via_text.scenario.nodes);
            }
        }
    }

    #[test]
    fn judgment_episode_matches_manifest_text_roundtrip() {
        let path = oal_scenario::scenarios_dir().join("families/prereg-c-judgment.toml");
        let jf = JudgmentFamilies::load(&path).expect("judgment family loads");
        for cell in ["age2-adv_empty-act_empty", "age90-adv_busy-act_empty"] {
            let text = jf.manifest_text(cell, 1000).expect("text");
            let mut m = Manifest::parse(&text, &oal_scenario::scenarios_dir()).expect("parse");
            m.apply_sets(&["policy.default=edf_pull"]).expect("sets");
            let via_text = m.resolve().expect("resolve");
            let direct = jf
                .episode_with_text(cell, 1000, &["policy.default=edf_pull"])
                .expect("direct");
            assert_eq!(direct.text.as_deref(), Some(text.as_str()));
            assert_eq!(direct.loaded.digests.physics, via_text.digests.physics);
            assert_eq!(direct.loaded.policy, via_text.policy);
            assert_eq!(direct.loaded.scenario.nodes, via_text.scenario.nodes);
            let (holder, _rel, _val) = direct.focal_job(1).expect("focal job 1");
            assert_eq!(holder, "E");
        }
    }
}
