//! Split-family parents generated in process: the text `oal episode` prints, without a
//! subprocess and without re-reading the family files for every parent.
//!
//! [`SplitFamilies::manifest_text`] must stay byte-identical to `oal episode --families DIR
//! --family F --regime R --seed S` (`oal_cli::sweep::cli_episode` without `--uncut`): the same
//! generator call, the same absolute fleet path and the same two header lines. The Python
//! suite compares the two over 208 parents of every primary Experiment D condition
//! (`test_native_generator_matches_oal_episode`).

use oal_scenario::families::Family;
use std::path::Path;

/// The split families of one directory, loaded once.
pub struct SplitFamilies {
    families: Vec<Family>,
}

impl SplitFamilies {
    /// Every split family of `dir`, as [`Family::load_dir`] reads them.
    pub fn load(dir: &Path) -> Result<SplitFamilies, String> {
        Ok(SplitFamilies {
            families: Family::load_dir(dir)?,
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
        if let Some(p) = blocks
            .get_mut("population")
            .and_then(toml::Value::as_table_mut)
        {
            let rel = p
                .get("fleet")
                .and_then(toml::Value::as_str)
                .unwrap_or("../experiments/fleet/mixed.toml")
                .to_string();
            let abs = ep.manifest.base_dir.join(rel);
            let abs = abs.canonicalize().unwrap_or(abs);
            p.insert(
                "fleet".into(),
                toml::Value::String(abs.display().to_string()),
            );
        }
        let text = toml::to_string(&blocks).map_err(|e| e.to_string())?;
        Ok(format!(
            "# {name}/{regime}, parent seed {seed}. Generated; fleet path made absolute.\n# roles: {}\n{text}\n",
            serde_json::to_string(&ep.roles).map_err(|e| e.to_string())?
        ))
    }
}
