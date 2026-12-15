//! Split-family parents generated in process: the text `oal episode` prints, without a
//! subprocess and without re-reading the family files for every parent.
//!
//! [`SplitFamilies::manifest_text`] must stay byte-identical to `oal episode --families DIR
//! --family F --regime R --seed S` (`oal_cli::sweep::cli_episode` without `--uncut`): the same
//! generator call, the same absolute fleet path and the same two header lines. The Python
//! suite compares the two over 208 parents of every primary Experiment D condition
//! (`test_native_generator_matches_oal_episode`).

use oal_scenario::families::Family;
use oal_scenario::Loaded;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// One resolved split episode generated directly in memory (without a TOML round-trip).
#[derive(Clone)]
pub struct GeneratedEpisode {
    pub loaded: Arc<Loaded>,
    pub roles: BTreeMap<String, u32>,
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

    /// Generates and resolves one episode directly in memory, with the fleet path made absolute
    /// and `overrides` applied identically to [`crate::load_manifest`] over [`Self::manifest_text`].
    pub fn episode_loaded<S: AsRef<str>>(
        &self,
        name: &str,
        regime: &str,
        seed: u64,
        overrides: &[S],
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
        if overrides.is_empty() {
            ep.loaded.digests = ep.manifest.digests();
            return Ok(GeneratedEpisode {
                loaded: Arc::new(ep.loaded),
                roles: ep.roles.assets,
            });
        }
        ep.manifest.apply_sets(overrides)?;
        // Fast path: policy.default only changes Loaded.policy.default and digests, never the
        // resolved Scenario (nodes, hardware, links, jobs, faults, decision profile).
        let only_policy_default = overrides.iter().all(|s| {
            s.as_ref()
                .split_once('=')
                .is_some_and(|(k, _)| k.trim() == "policy.default")
        });
        let loaded = if only_policy_default {
            if let Some(default) = ep
                .manifest
                .blocks
                .get("policy")
                .and_then(|v| v.get("default"))
                .and_then(toml::Value::as_str)
            {
                ep.loaded.policy.default = default.to_string();
            }
            ep.loaded.digests = ep.manifest.digests();
            ep.loaded
        } else {
            ep.manifest.resolve()?
        };
        Ok(GeneratedEpisode {
            loaded: Arc::new(loaded),
            roles: ep.roles.assets,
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
                    .episode_loaded(fam, regime, 1001, &["policy.default=edf_pull"])
                    .expect("direct");
                assert_eq!(
                    direct.loaded.digests.physics, via_text.digests.physics,
                    "{fam}/{regime}"
                );
                assert_eq!(direct.loaded.policy, via_text.policy);
                assert_eq!(direct.loaded.scenario.nodes, via_text.scenario.nodes);
            }
        }
    }
}
