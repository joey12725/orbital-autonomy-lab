//! Randomized scenario families: manifests, keyed draws, held-out seeds and exogenous digests.
//!
//! A family manifest (`scenarios/families/*.toml`) names a generator, a base parameter set and a
//! list of regimes. Each regime has a label, an inclusion probability (its predeclared weight in
//! the family aggregate) and parameter overrides. A parameter is a fixed value or a distribution:
//!
//! | TOML | Meaning |
//! |---|---|
//! | `600`, `"spread"`, `true` | fixed |
//! | `{ min = 80, max = 150 }` | uniform integer, both ends inclusive |
//! | `{ choice = ["D", "E", "F"] }` | uniform choice |
//! | `{ p = 0.25 }` | true with probability 0.25 |
//!
//! **Pairing.** Every draw is a pure function of `(parent seed, parameter name, index)` and
//! nothing else: not the family, the regime, the policy or any other draw. Two regimes that
//! share a parameter's distribution therefore share its value, and a run under any policy sees
//! the same orbit and contact schedule, arrivals, placement, fault process and capacity traces.
//! Endogenous quantities (queues, loads, temperatures) are recomputed by the engine.
//!
//! **Held-out seeds.** Parent seeds come in two disjoint lists, [`Split::Dev`] and
//! [`Split::Test`]. Tuning reads development seeds only; [`split_of`] classifies any seed.
//!
//! The only generator is `split`, the network-split episode of `docs/network-split.md`, built
//! by [`crate::split_gen`].

use crate::Manifest;
use oal_core::{Digest, Scenario};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use toml::Value;

/// The family manifest schema this module reads.
pub const FAMILY_SCHEMA: i64 = 1;

/// Which held-out list a parent seed belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Development seeds: piloting, tuning and variance estimates.
    Dev,
    /// Held-out test seeds: never used to choose a policy or a knob.
    Test,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Test => "test",
        }
    }

    pub fn parse(s: &str) -> Option<Split> {
        match s {
            "dev" => Some(Split::Dev),
            "test" => Some(Split::Test),
            _ => None,
        }
    }

    fn base(self) -> u64 {
        match self {
            Split::Dev => DEV_BASE,
            Split::Test => TEST_BASE,
        }
    }
}

const DEV_BASE: u64 = 1_000_000;
const TEST_BASE: u64 = 9_000_000;
/// Seeds per list.
pub const SEEDS_PER_SPLIT: u64 = 1_000_000;

/// The first `n` parent seeds of a list, in order. Deterministic and disjoint between lists.
pub fn seeds(split: Split, n: u64) -> Vec<u64> {
    let n = n.min(SEEDS_PER_SPLIT);
    (0..n).map(|k| split.base() + k).collect()
}

/// The list a parent seed belongs to, or `None` for a seed outside both.
pub fn split_of(seed: u64) -> Option<Split> {
    [Split::Dev, Split::Test]
        .into_iter()
        .find(|s| (s.base()..s.base() + SEEDS_PER_SPLIT).contains(&seed))
}

// ----- keyed draws -------------------------------------------------------------------------

/// A 64-bit draw for `(seed, name, index)`.
pub fn draw(seed: u64, name: &str, index: u64) -> u64 {
    let mut h = blake3::Hasher::new_derive_key("oal-scenario family draw v1");
    h.update(&seed.to_le_bytes());
    h.update(&(name.len() as u64).to_le_bytes());
    h.update(name.as_bytes());
    h.update(&index.to_le_bytes());
    let mut x = [0u8; 8];
    x.copy_from_slice(&h.finalize().as_bytes()[..8]);
    u64::from_le_bytes(x)
}

/// A uniform integer in `min..=max` from a draw. Uses rejection on the top of the range, so it
/// is exactly uniform; the rejection loop advances a sub-index, never another stream.
pub fn uniform(seed: u64, name: &str, index: u64, min: i64, max: i64) -> i64 {
    if max <= min {
        return min;
    }
    let span = (max - min) as u64 + 1;
    let zone = u64::MAX - u64::MAX % span;
    let mut sub = 0u64;
    loop {
        let x = draw(seed, name, index.wrapping_add(sub << 32));
        if x < zone {
            return min + (x % span) as i64;
        }
        sub += 1;
    }
}

/// A parameter distribution.
#[derive(Clone, Debug, PartialEq)]
pub enum Dist {
    Fixed(Value),
    Range { min: i64, max: i64 },
    Choice(Vec<Value>),
    Bernoulli { ppm: u32 },
}

impl Dist {
    fn parse(name: &str, v: &Value) -> Result<Dist, String> {
        match v {
            Value::Table(t) => {
                if let (Some(a), Some(b)) = (t.get("min"), t.get("max")) {
                    let (Some(a), Some(b)) = (a.as_integer(), b.as_integer()) else {
                        return Err(format!("`{name}`: min and max must be integers"));
                    };
                    if t.len() != 2 || b < a {
                        return Err(format!(
                            "`{name}`: a range is {{ min, max }} with min <= max"
                        ));
                    }
                    Ok(Dist::Range { min: a, max: b })
                } else if let Some(c) = t.get("choice") {
                    let c = c
                        .as_array()
                        .filter(|c| !c.is_empty() && t.len() == 1)
                        .ok_or_else(|| format!("`{name}`: choice must be a nonempty array"))?;
                    Ok(Dist::Choice(c.clone()))
                } else if let Some(p) = t.get("p") {
                    let p = p
                        .as_float()
                        .or_else(|| p.as_integer().map(|i| i as f64))
                        .filter(|p| (0.0..=1.0).contains(p) && t.len() == 1)
                        .ok_or_else(|| format!("`{name}`: p must be a number in [0, 1]"))?;
                    Ok(Dist::Bernoulli {
                        ppm: (p * 1e6).round() as u32,
                    })
                } else {
                    Err(format!("`{name}`: unknown distribution table"))
                }
            }
            Value::Integer(_) | Value::String(_) | Value::Boolean(_) => Ok(Dist::Fixed(v.clone())),
            _ => Err(format!(
                "`{name}`: a parameter is an integer, string, boolean or distribution"
            )),
        }
    }

    /// The value for `(seed, name, index)`.
    pub fn sample(&self, seed: u64, name: &str, index: u64) -> Value {
        match self {
            Dist::Fixed(v) => v.clone(),
            Dist::Range { min, max } => Value::Integer(uniform(seed, name, index, *min, *max)),
            Dist::Choice(c) => {
                c[uniform(seed, name, index, 0, c.len() as i64 - 1) as usize].clone()
            }
            Dist::Bernoulli { ppm } => {
                Value::Boolean(uniform(seed, name, index, 0, 999_999) < *ppm as i64)
            }
        }
    }
}

/// Parameter values for one episode, drawn lazily and remembered.
#[derive(Clone, Debug)]
pub struct Draws {
    seed: u64,
    params: BTreeMap<String, Dist>,
    /// Every value read so far, by `name` or `name#index`.
    pub drawn: BTreeMap<String, Value>,
}

impl Draws {
    pub fn new(seed: u64, params: BTreeMap<String, Dist>) -> Draws {
        Draws {
            seed,
            params,
            drawn: BTreeMap::new(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    fn value(&mut self, name: &str, index: Option<u64>) -> Value {
        let d = self
            .params
            .get(name)
            .unwrap_or_else(|| panic!("parameter `{name}` has no default"));
        let v = d.sample(self.seed, name, index.unwrap_or(0));
        let key = match index {
            Some(i) => format!("{name}#{i}"),
            None => name.to_string(),
        };
        self.drawn.insert(key, v.clone());
        v
    }

    pub fn int(&mut self, name: &str) -> i64 {
        let v = self.value(name, None);
        v.as_integer()
            .unwrap_or_else(|| panic!("parameter `{name}` is not an integer: {v}"))
    }

    /// The `index`-th independent draw of an integer parameter.
    pub fn int_at(&mut self, name: &str, index: u64) -> i64 {
        let v = self.value(name, Some(index));
        v.as_integer()
            .unwrap_or_else(|| panic!("parameter `{name}` is not an integer: {v}"))
    }

    pub fn str(&mut self, name: &str) -> String {
        let v = self.value(name, None);
        v.as_str()
            .map(str::to_string)
            .unwrap_or_else(|| panic!("parameter `{name}` is not a string: {v}"))
    }

    pub fn str_at(&mut self, name: &str, index: u64) -> String {
        let v = self.value(name, Some(index));
        v.as_str()
            .map(str::to_string)
            .unwrap_or_else(|| panic!("parameter `{name}` is not a string: {v}"))
    }

    pub fn flag(&mut self, name: &str) -> bool {
        let v = self.value(name, None);
        v.as_bool()
            .unwrap_or_else(|| panic!("parameter `{name}` is not a boolean: {v}"))
    }

    /// The drawn values as a JSON object, for the run record.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(&self.drawn).expect("TOML values serialize")
    }
}

// ----- family manifests --------------------------------------------------------------------

/// One regime of a family.
#[derive(Clone, Debug)]
pub struct Regime {
    pub label: String,
    /// Inclusion probability: the regime's predeclared weight in the family aggregate.
    pub probability: f64,
    /// Overrides of the family's base parameters.
    pub set: BTreeMap<String, Dist>,
}

/// A family manifest.
#[derive(Clone, Debug)]
pub struct Family {
    pub name: String,
    pub description: String,
    pub generator: String,
    /// The predeclared service floor for `success`, as a fraction of offered value in ppm.
    pub success_floor_ppm: u32,
    /// Base parameters, before regime overrides.
    pub base: BTreeMap<String, Dist>,
    pub regimes: Vec<Regime>,
    /// BLAKE3 of the manifest's canonical JSON form.
    pub digest: Digest,
    pub path: Option<PathBuf>,
}

fn dists(name: &str, v: Option<&Value>) -> Result<BTreeMap<String, Dist>, String> {
    let mut out = BTreeMap::new();
    let Some(v) = v else { return Ok(out) };
    let t = v
        .as_table()
        .ok_or_else(|| format!("`{name}` must be a table"))?;
    for (k, x) in t {
        if !crate::split_gen::PARAMS.iter().any(|(p, _)| p == k) {
            return Err(format!("`{name}.{k}` is not a split generator parameter"));
        }
        out.insert(k.clone(), Dist::parse(k, x)?);
    }
    Ok(out)
}

impl Family {
    /// Parses a family manifest.
    pub fn parse(text: &str) -> Result<Family, String> {
        let root: toml::Table = toml::from_str(text).map_err(|e| format!("family: {e}"))?;
        for k in root.keys() {
            if !["family", "base", "regimes"].contains(&k.as_str()) {
                return Err(format!("unknown family block `{k}`"));
            }
        }
        let f = root
            .get("family")
            .and_then(Value::as_table)
            .ok_or("a family manifest needs a [family] table")?;
        if f.get("version").and_then(Value::as_integer) != Some(FAMILY_SCHEMA) {
            return Err(format!("[family] needs `version = {FAMILY_SCHEMA}`"));
        }
        let s = |k: &str| f.get(k).and_then(Value::as_str).map(str::to_string);
        let name = s("name").ok_or("[family] needs a name")?;
        let generator = s("generator").unwrap_or_else(|| "split".into());
        if generator != "split" {
            return Err(format!("generator `{generator}` is not `split`"));
        }
        let floor = f
            .get("success_floor")
            .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
            .unwrap_or(0.5);
        if !(0.0..=1.0).contains(&floor) {
            return Err("success_floor must lie in [0, 1]".into());
        }
        let base = dists("base", root.get("base"))?;
        let mut regimes = Vec::new();
        let rs = root
            .get("regimes")
            .and_then(Value::as_array)
            .ok_or("a family needs at least one [[regimes]] entry")?;
        for r in rs {
            let t = r.as_table().ok_or("each regime is a table")?;
            for k in t.keys() {
                if !["label", "probability", "set"].contains(&k.as_str()) {
                    return Err(format!("unknown regime key `{k}`"));
                }
            }
            let label = t
                .get("label")
                .and_then(Value::as_str)
                .ok_or("each regime needs a label")?
                .to_string();
            let probability = t
                .get("probability")
                .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
                .ok_or_else(|| format!("regime `{label}` needs a probability"))?;
            if !(probability > 0.0 && probability <= 1.0) {
                return Err(format!("regime `{label}`: probability must lie in (0, 1]"));
            }
            let set = dists(&format!("regimes.{label}.set"), t.get("set"))?;
            if regimes.iter().any(|x: &Regime| x.label == label) {
                return Err(format!("regime `{label}` is listed twice"));
            }
            regimes.push(Regime {
                label,
                probability,
                set,
            });
        }
        let total: f64 = regimes.iter().map(|r| r.probability).sum();
        if (total - 1.0).abs() > 1e-6 {
            return Err(format!(
                "regime probabilities of `{name}` sum to {total}, not 1"
            ));
        }
        let canon = serde_json::to_vec(&root).map_err(|e| e.to_string())?;
        Ok(Family {
            name,
            description: s("description").unwrap_or_default(),
            generator,
            success_floor_ppm: (floor * 1e6).round() as u32,
            base,
            regimes,
            digest: Digest(*blake3::hash(&canon).as_bytes()),
            path: None,
        })
    }

    pub fn from_path(path: &Path) -> Result<Family, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut f = Family::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        f.path = Some(path.to_path_buf());
        Ok(f)
    }

    /// Every `*.toml` family in a directory, by file name.
    pub fn load_dir(dir: &Path) -> Result<Vec<Family>, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "toml"))
            .filter(|p| !names_other_generator(p))
            .collect();
        paths.sort();
        let fams: Vec<Family> = paths
            .iter()
            .map(|p| Family::from_path(p))
            .collect::<Result<_, _>>()?;
        let mut names = std::collections::BTreeSet::new();
        for f in &fams {
            if !names.insert(f.name.clone()) {
                return Err(format!("family `{}` is defined twice", f.name));
            }
        }
        Ok(fams)
    }

    pub fn regime(&self, label: &str) -> Option<&Regime> {
        self.regimes.iter().find(|r| r.label == label)
    }

    /// The full parameter set for a regime: generator defaults, then base, then the regime.
    pub fn params(&self, regime: &str) -> Result<BTreeMap<String, Dist>, String> {
        let r = self
            .regime(regime)
            .ok_or_else(|| format!("family `{}` has no regime `{regime}`", self.name))?;
        let mut p = crate::split_gen::defaults();
        p.extend(self.base.clone());
        p.extend(r.set.clone());
        Ok(p)
    }

    /// Generates one episode through the TOML text path, including its parsed [`Manifest`].
    pub fn episode(&self, regime: &str, seed: u64) -> Result<crate::split_gen::Episode, Rejected> {
        self.episode_with(regime, seed, &[])
    }

    /// Generates one episode through the TOML text path with fixed parameter overrides applied
    /// last. Use [`Family::episode_direct`] / [`Family::episode_direct_with`] unless the manifest
    /// text itself is needed.
    pub fn episode_with(
        &self,
        regime: &str,
        seed: u64,
        overrides: &[(&str, Value)],
    ) -> Result<crate::split_gen::Episode, Rejected> {
        let mut p = self.params(regime).map_err(|reason| Rejected { reason })?;
        for (k, v) in overrides {
            p.insert(k.to_string(), Dist::Fixed(v.clone()));
        }
        crate::split_gen::generate(self, regime, Draws::new(seed, p))
    }

    /// Generates one episode directly without rendering or parsing TOML text.
    pub fn episode_direct(
        &self,
        regime: &str,
        seed: u64,
    ) -> Result<crate::split_gen::DirectEpisode, Rejected> {
        self.episode_direct_with(regime, seed, &[])
    }

    /// Generates one episode directly with fixed parameter overrides applied last.
    pub fn episode_direct_with(
        &self,
        regime: &str,
        seed: u64,
        overrides: &[(&str, Value)],
    ) -> Result<crate::split_gen::DirectEpisode, Rejected> {
        let mut p = self.params(regime).map_err(|reason| Rejected { reason })?;
        for (k, v) in overrides {
            p.insert(k.to_string(), Dist::Fixed(v.clone()));
        }
        crate::split_gen::generate_direct(self, regime, Draws::new(seed, p))
    }

    /// Generates only the validated [`Scenario`] directly, skipping manifest and exogenous
    /// digests.
    pub fn scenario_with(
        &self,
        regime: &str,
        seed: u64,
        overrides: &[(&str, Value)],
    ) -> Result<Scenario, Rejected> {
        let mut p = self.params(regime).map_err(|reason| Rejected { reason })?;
        for (k, v) in overrides {
            p.insert(k.to_string(), Dist::Fixed(v.clone()));
        }
        crate::split_gen::generate_scenario(self, regime, Draws::new(seed, p))
    }

    /// The scenarios directory families resolve fleet paths against.
    pub fn base_dir(&self) -> PathBuf {
        crate::scenarios_dir()
    }
}

/// True when a manifest declares `[family] generator` other than `split`, for example the
/// Experiment B `incident` families, which [`crate::incident_gen`] reads instead.
fn names_other_generator(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(root) = toml::from_str::<toml::Table>(&text) else {
        return false;
    };
    root.get("family")
        .and_then(|f| f.get("generator"))
        .and_then(Value::as_str)
        .is_some_and(|g| g != "split")
}

/// The repository's `scenarios/families/` directory.
pub fn families_dir() -> PathBuf {
    crate::scenarios_dir().join("families")
}

/// An episode the generator declined to build, with the reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejected {
    pub reason: String,
}

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rejected: {}", self.reason)
    }
}

// ----- exogenous digests -------------------------------------------------------------------

/// Digests of the exogenous parts of a resolved scenario. Two runs are paired when these match.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoDigests {
    /// Horizon, link endpoints, contact windows and forecasts.
    pub schedule: Digest,
    /// Job IDs, release times, deadlines, sizes, work, value and model version.
    pub arrivals: Digest,
    /// Initial job holders and the role-to-asset mapping.
    pub placement: Digest,
    /// Private faults and message injections.
    pub faults: Digest,
    /// Link rates and delays, node workers, service rates, buffers, storage and hardware.
    pub capacity: Digest,
    /// Over the five above, in that order.
    pub all: Digest,
}

fn hash_json<T: Serialize>(label: &str, v: &T) -> Digest {
    let mut h = blake3::Hasher::new_derive_key("oal-scenario exogenous digest v1");
    h.update(label.as_bytes());
    h.update(&serde_json::to_vec(v).expect("scenario parts serialize"));
    Digest(*h.finalize().as_bytes())
}

/// Exogenous digests of a resolved scenario. Policy, treatments, protocol and capture are not
/// part of them.
pub fn exogenous_digests(sc: &Scenario) -> ExoDigests {
    let schedule = hash_json(
        "schedule",
        &(
            sc.horizon,
            sc.links.iter().map(|l| (l.a, l.b)).collect::<Vec<_>>(),
            &sc.contacts,
            &sc.forecasts,
        ),
    );
    let arrivals = hash_json(
        "arrivals",
        &sc.jobs
            .iter()
            .map(|j| {
                (
                    j.id,
                    j.release,
                    j.deadline,
                    j.input_bytes,
                    j.result_bytes,
                    j.work,
                    j.value,
                    j.model_version,
                )
            })
            .collect::<Vec<_>>(),
    );
    let placement = hash_json(
        "placement",
        &(
            sc.jobs.iter().map(|j| (j.id, j.holder)).collect::<Vec<_>>(),
            sc.nodes
                .iter()
                .map(|n| (n.role.clone(), n.asset, n.kind))
                .collect::<Vec<_>>(),
        ),
    );
    let faults = hash_json("faults", &sc.private);
    let capacity = hash_json(
        "capacity",
        &(
            sc.links
                .iter()
                .map(|l| (l.ab, l.ba, l.acquisition))
                .collect::<Vec<_>>(),
            sc.nodes
                .iter()
                .map(|n| {
                    (
                        n.workers,
                        n.service,
                        n.buffer_slots,
                        n.storage_bytes,
                        n.terminals,
                        &n.hardware,
                    )
                })
                .collect::<Vec<_>>(),
        ),
    );
    let mut h = blake3::Hasher::new();
    for d in [&schedule, &arrivals, &placement, &faults, &capacity] {
        h.update(&d.0);
    }
    ExoDigests {
        schedule,
        arrivals,
        placement,
        faults,
        capacity,
        all: Digest(*h.finalize().as_bytes()),
    }
}

/// Parses a manifest built in memory against the scenarios directory.
pub(crate) fn manifest_from_text(text: &str) -> Result<Manifest, String> {
    Manifest::parse(text, &crate::scenarios_dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_lists_are_disjoint_and_classified() {
        let d = seeds(Split::Dev, 50);
        let t = seeds(Split::Test, 50);
        assert_eq!(d.len(), 50);
        assert!(d.iter().all(|s| split_of(*s) == Some(Split::Dev)));
        assert!(t.iter().all(|s| split_of(*s) == Some(Split::Test)));
        assert!(d.iter().all(|s| !t.contains(s)));
        assert_eq!(split_of(7), None);
    }

    #[test]
    fn draws_depend_only_on_seed_name_and_index() {
        assert_eq!(draw(1, "a", 0), draw(1, "a", 0));
        assert_ne!(draw(1, "a", 0), draw(1, "b", 0));
        assert_ne!(draw(1, "a", 0), draw(1, "a", 1));
        assert_ne!(draw(1, "a", 0), draw(2, "a", 0));
        for s in 0..200 {
            let x = uniform(s, "u", 0, 3, 5);
            assert!((3..=5).contains(&x));
        }
        // Every value of a small range appears.
        let seen: std::collections::BTreeSet<i64> =
            (0..200).map(|s| uniform(s, "u", 0, 0, 2)).collect();
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn family_manifests_parse_and_reject_errors() {
        let f = Family::parse(
            r#"
            [family]
            version = 1
            name = "t"
            [base]
            outage_s = { min = 100, max = 200 }
            [[regimes]]
            label = "a"
            probability = 0.5
            [[regimes]]
            label = "b"
            probability = 0.5
            set = { holder_role = { choice = ["D", "E"] } }
            "#,
        )
        .unwrap();
        assert_eq!(f.regimes.len(), 2);
        assert_eq!(f.success_floor_ppm, 500_000);
        assert!(Family::parse("[family]\nversion = 1\nname = \"x\"\n").is_err());
        let bad_sum = r#"
            [family]
            version = 1
            name = "t"
            [[regimes]]
            label = "a"
            probability = 0.4
        "#;
        assert!(Family::parse(bad_sum).unwrap_err().contains("sum"));
        let bad_param = r#"
            [family]
            version = 1
            name = "t"
            [base]
            warp_drive = 1
            [[regimes]]
            label = "a"
            probability = 1.0
        "#;
        assert!(Family::parse(bad_param).unwrap_err().contains("warp_drive"));
    }
}
