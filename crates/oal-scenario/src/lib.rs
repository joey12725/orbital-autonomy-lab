//! Scenario manifests, population binding and fixtures.
//!
//! A manifest is a TOML file with five blocks, each versioned and digested on its own:
//!
//! | Block | Contents |
//! |---|---|
//! | `scenario` | Mission: parameters, horizon, links and contact windows, jobs, forecasts, treatments, protocol, the private section (faults, message injections) and scoring |
//! | `population` | The parent fleet file and the role-to-asset mapping, with per-role compute, buffers, terminals and storage |
//! | `fidelity` | How the scenario is simulated: contact source and loop limits |
//! | `policy` | Default rule policy, per-role overrides, decision delay, timeout, cost and fallback |
//! | `capture` | What is handed to sinks. Excluded from the physics digest |
//!
//! Any string value in the first four blocks may be an integer expression over
//! `scenario.params`: `"$return_window_s"`, `"600 + $return_window_s"`, with `+`, `-`, `*` and
//! parentheses. Overrides (`--set scenario.params.return_window_s=12`) apply before digests and
//! substitution. Hardware comes from the parent fleet by asset ID through
//! [`fleet_sample::Fleet::sample`]; assets at and above `0xF000_0000` are external (ground
//! stations, gateways, external relays) and have no fleet entry.

use oal_contract::{AssetId, Dur, Fallback, Mode, Time, PPM, REFERENCE_JOB_WORK};
use oal_core::{
    Capture, Constraint, ContactWindow, DecisionProfile, Digest, DirSpec, FaultEffect, FaultSpec,
    ForecastSpec, Hardware, Injection, InjectionEffect, JobId, JobSpec, Limits, LinkSpec, MsgIdent,
    NodeKind, NodeSpec, Private, ProtocolParams, Scenario, Scoring, ScriptedContacts, ServiceRate,
    Treatments,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use toml::Value;

pub mod cases;
pub mod energy;
pub mod families;
pub mod geometry;
pub mod incident_gen;
pub mod judgment_gen;
pub mod knowledge;
pub mod mission_gen;
mod ops;
pub mod seed_registry;
pub mod split_gen;

/// The five block names, in order.
pub const BLOCKS: [&str; 5] = ["scenario", "population", "fidelity", "policy", "capture"];

/// A parsed manifest before resolution.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub blocks: BTreeMap<String, Value>,
    /// Directory relative paths are resolved against.
    pub base_dir: PathBuf,
}

/// BLAKE3 digests of each block and of the four physics blocks together.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Digests {
    pub scenario: Digest,
    pub population: Digest,
    pub fidelity: Digest,
    pub policy: Digest,
    pub capture: Digest,
    /// Over the scenario, population, fidelity and policy digests, in that order.
    pub physics: Digest,
}

/// Which rule policy decides for which role.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicySpec {
    pub default: String,
    pub roles: BTreeMap<String, String>,
}

impl PolicySpec {
    /// The policy name for a role.
    pub fn for_role(&self, role: &str) -> &str {
        self.roles
            .get(role)
            .map_or(self.default.as_str(), String::as_str)
    }
}

/// A resolved manifest.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub scenario: Scenario,
    pub policy: PolicySpec,
    pub capture: Capture,
    pub digests: Digests,
    /// Scenario parameters after overrides.
    pub params: BTreeMap<String, i64>,
    /// What the geometric compiler resolved, for `[fidelity] contacts = "geometric"`.
    pub geometry: Option<geometry::GeoReport>,
}

fn digest_of(v: &Value) -> Digest {
    let bytes = serde_json::to_vec(v).expect("TOML values serialize to JSON");
    Digest(*blake3::hash(&bytes).as_bytes())
}

/// The population block as [`Manifest::digests`] hashes it. A fleet path that a generator made
/// absolute (`oal episode`, the in-process episodes of `oal_batch::generate`, the gap
/// generator) is hashed as the path relative to the scenarios directory ([`scenarios_dir`]),
/// which is how the family files and the direct generator write it. The same episode then has
/// the same population and physics digests wherever the checkout is, and whether its manifest
/// names the fleet relatively or absolutely. A relative path, and an absolute path outside the
/// repository, is hashed as written, so no manifest that never named an absolute fleet changes
/// its digests.
fn portable_population(pop: &Value) -> std::borrow::Cow<'_, Value> {
    use std::borrow::Cow;
    let Some(fleet) = pop.get("fleet").and_then(Value::as_str) else {
        return Cow::Borrowed(pop);
    };
    let path = Path::new(fleet);
    if !path.is_absolute() {
        return Cow::Borrowed(pop);
    }
    let canon = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    let (path, repo, base) = (canon(path), canon(&repo_dir()), canon(&scenarios_dir()));
    if !repo.is_absolute() || !path.starts_with(&repo) || !base.starts_with(&repo) {
        return Cow::Borrowed(pop);
    }
    let Some(rel) = relative_path(&path, &base) else {
        return Cow::Borrowed(pop);
    };
    let mut out = pop.clone();
    if let Some(t) = out.as_table_mut() {
        t.insert("fleet".into(), Value::String(rel));
    }
    Cow::Owned(out)
}

/// `path` relative to `base` (both absolute and free of `.` and `..`), with `/` separators.
fn relative_path(path: &Path, base: &Path) -> Option<String> {
    use std::path::Component;
    let p: Vec<Component> = path.components().collect();
    let b: Vec<Component> = base.components().collect();
    let common = p.iter().zip(&b).take_while(|(x, y)| x == y).count();
    if common == 0 {
        return None;
    }
    let mut parts: Vec<String> = vec!["..".into(); b.len() - common];
    for c in &p[common..] {
        match c {
            Component::Normal(s) => parts.push(s.to_str()?.to_string()),
            _ => return None,
        }
    }
    Some(parts.join("/"))
}

/// Parses an override value: integer, float, boolean, else string.
fn parse_value(s: &str) -> Value {
    if let Ok(i) = s.parse::<i64>() {
        Value::Integer(i)
    } else if let Ok(f) = s.parse::<f64>() {
        Value::Float(f)
    } else if let Ok(b) = s.parse::<bool>() {
        Value::Boolean(b)
    } else {
        Value::String(s.to_string())
    }
}

impl Manifest {
    /// Parses manifest text. Relative paths resolve against `base_dir`.
    pub fn parse(text: &str, base_dir: &Path) -> Result<Manifest, String> {
        let root: toml::Table = toml::from_str(text).map_err(|e| format!("manifest: {e}"))?;
        let mut blocks = BTreeMap::new();
        for (k, v) in root {
            if !BLOCKS.contains(&k.as_str()) {
                return Err(format!("unknown manifest block `{k}`"));
            }
            if !v.is_table() {
                return Err(format!("block `{k}` must be a table"));
            }
            blocks.insert(k, v);
        }
        for b in BLOCKS {
            let v = blocks
                .entry(b.to_string())
                .or_insert_with(|| Value::Table(toml::Table::new()));
            if b != "scenario" && b != "population" && v.get("version").is_none() {
                v.as_table_mut()
                    .expect("table")
                    .insert("version".into(), Value::Integer(1));
            }
        }
        for b in ["scenario", "population"] {
            if blocks[b].get("version").and_then(Value::as_integer) != Some(1) {
                return Err(format!("block `{b}` needs `version = 1`"));
            }
        }
        Ok(Manifest {
            blocks,
            base_dir: base_dir.to_path_buf(),
        })
    }

    /// Reads and parses a manifest file.
    pub fn from_path(path: &Path) -> Result<Manifest, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        Manifest::parse(&text, dir)
    }

    /// Sets a dotted key, for example `scenario.params.return_window_s`, to a parsed value.
    /// A bare key with no dot, for example `hidden`, means `scenario.params.hidden`.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let bare = format!("scenario.params.{key}");
        let key = if key.contains('.') {
            key
        } else {
            bare.as_str()
        };
        let parts: Vec<&str> = key.split('.').collect();
        if parts.len() < 2 || !BLOCKS.contains(&parts[0]) {
            return Err(format!(
                "override `{key}` must start with a block name and name a key"
            ));
        }
        let mut cur = self.blocks.get_mut(parts[0]).expect("all blocks exist");
        for p in &parts[1..parts.len() - 1] {
            let t = cur
                .as_table_mut()
                .ok_or_else(|| format!("`{key}` crosses a non-table"))?;
            cur = t
                .entry(p.to_string())
                .or_insert_with(|| Value::Table(toml::Table::new()));
        }
        let t = cur
            .as_table_mut()
            .ok_or_else(|| format!("`{key}` crosses a non-table"))?;
        t.insert(parts[parts.len() - 1].to_string(), parse_value(value));
        Ok(())
    }

    /// Applies `key=value` overrides.
    pub fn apply_sets<S: AsRef<str>>(&mut self, sets: &[S]) -> Result<(), String> {
        for s in sets {
            let (k, v) = s
                .as_ref()
                .split_once('=')
                .ok_or_else(|| format!("override `{}` needs key=value", s.as_ref()))?;
            self.set(k.trim(), v.trim())?;
        }
        Ok(())
    }

    pub fn digests(&self) -> Digests {
        let d = |b: &str| digest_of(&self.blocks[b]);
        let (s, p, f, o, c) = (
            d("scenario"),
            digest_of(&portable_population(&self.blocks["population"])),
            d("fidelity"),
            d("policy"),
            d("capture"),
        );
        let mut h = blake3::Hasher::new();
        for x in [s, p, f, o] {
            h.update(&x.0);
        }
        Digests {
            scenario: s,
            population: p,
            fidelity: f,
            policy: o,
            capture: c,
            physics: Digest(*h.finalize().as_bytes()),
        }
    }

    /// Resolves the manifest into a scenario the engine can run.
    pub fn resolve(&self) -> Result<Loaded, String> {
        let digests = self.digests();
        if geometry::is_geometric(&self.blocks["fidelity"]) {
            return geometry::resolve(self, digests);
        }
        let scenario_block = cases::apply(&self.blocks["scenario"])?;
        let params = params_of(&scenario_block)?;
        let sub = |b: &str| {
            let v = if b == "scenario" {
                &scenario_block
            } else {
                &self.blocks[b]
            };
            substitute(v, &params)
        };
        let sc: ScenarioBlock = sub("scenario")?
            .try_into()
            .map_err(|e| format!("scenario: {e}"))?;
        let pop: PopulationBlock = sub("population")?
            .try_into()
            .map_err(|e| format!("population: {e}"))?;
        let fid: FidelityBlock = sub("fidelity")?
            .try_into()
            .map_err(|e| format!("fidelity: {e}"))?;
        let pol: PolicyBlock = sub("policy")?
            .try_into()
            .map_err(|e| format!("policy: {e}"))?;
        let cap: CaptureBlock = self.blocks["capture"]
            .clone()
            .try_into()
            .map_err(|e| format!("capture: {e}"))?;
        let scenario = build(&sc, &pop, &fid, &pol, &self.base_dir)?;
        scenario.validate()?;
        let capture = match cap.level.as_str() {
            "off" => Capture::Off,
            "records" => Capture::Records,
            "full" => Capture::Full,
            x => return Err(format!("capture level `{x}` is not off, records or full")),
        };
        let policy = PolicySpec {
            default: pol.default.clone(),
            roles: pol.roles.clone(),
        };
        Ok(Loaded {
            scenario,
            policy,
            capture,
            digests,
            params,
            geometry: None,
        })
    }
}

/// Loads a manifest file, applies overrides and resolves it.
pub fn load<S: AsRef<str>>(path: &Path, sets: &[S]) -> Result<Loaded, String> {
    let mut m = Manifest::from_path(path)?;
    m.apply_sets(sets)?;
    m.resolve()
}

// ----- parameter expressions ---------------------------------------------------------------

fn params_of(scenario: &Value) -> Result<BTreeMap<String, i64>, String> {
    let mut out = BTreeMap::new();
    if let Some(t) = scenario.get("params").and_then(Value::as_table) {
        // String parameters select cases; see [`cases`].
        for (k, v) in t.iter().filter(|(_, v)| !v.is_str()) {
            let i = v
                .as_integer()
                .ok_or_else(|| format!("parameter `{k}` must be an integer"))?;
            out.insert(k.clone(), i);
        }
    }
    Ok(out)
}

/// Replaces every string containing `$` by the integer its expression evaluates to.
fn substitute(v: &Value, params: &BTreeMap<String, i64>) -> Result<Value, String> {
    Ok(match v {
        Value::String(s) if s.contains('$') => Value::Integer(eval(s, params)?),
        Value::Array(a) => Value::Array(
            a.iter()
                .map(|x| substitute(x, params))
                .collect::<Result<_, _>>()?,
        ),
        Value::Table(t) => {
            let mut o = toml::Table::new();
            for (k, x) in t {
                o.insert(k.clone(), substitute(x, params)?);
            }
            Value::Table(o)
        }
        x => x.clone(),
    })
}

/// Evaluates an integer expression with `+ - *`, parentheses, literals and `$name`.
pub fn eval(expr: &str, params: &BTreeMap<String, i64>) -> Result<i64, String> {
    let toks = tokenize(expr)?;
    let mut p = Parser {
        toks: &toks,
        i: 0,
        params,
    };
    let v = p.sum()?;
    if p.i != toks.len() {
        return Err(format!("trailing input in `{expr}`"));
    }
    Ok(v)
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(i64),
    Var(String),
    Op(char),
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            ' ' | '\t' => i += 1,
            '+' | '-' | '*' | '(' | ')' => {
                out.push(Tok::Op(c[i]));
                i += 1;
            }
            '$' => {
                let j = i + 1;
                let mut k = j;
                while k < c.len() && (c[k].is_ascii_alphanumeric() || c[k] == '_') {
                    k += 1;
                }
                if k == j {
                    return Err(format!("empty parameter name in `{s}`"));
                }
                out.push(Tok::Var(c[j..k].iter().collect()));
                i = k;
            }
            d if d.is_ascii_digit() => {
                let mut k = i;
                while k < c.len() && (c[k].is_ascii_digit() || c[k] == '_') {
                    k += 1;
                }
                let n: String = c[i..k].iter().filter(|x| **x != '_').collect();
                out.push(Tok::Num(n.parse().map_err(|e| format!("`{s}`: {e}"))?));
                i = k;
            }
            x => return Err(format!("unexpected `{x}` in `{s}`")),
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: &'a [Tok],
    i: usize,
    params: &'a BTreeMap<String, i64>,
}

impl Parser<'_> {
    fn sum(&mut self) -> Result<i64, String> {
        let mut v = self.product()?;
        while let Some(Tok::Op(o @ ('+' | '-'))) = self.toks.get(self.i) {
            self.i += 1;
            let r = self.product()?;
            v = if *o == '+' {
                v.checked_add(r)
            } else {
                v.checked_sub(r)
            }
            .ok_or("overflow")?;
        }
        Ok(v)
    }
    fn product(&mut self) -> Result<i64, String> {
        let mut v = self.atom()?;
        while let Some(Tok::Op('*')) = self.toks.get(self.i) {
            self.i += 1;
            v = v.checked_mul(self.atom()?).ok_or("overflow")?;
        }
        Ok(v)
    }
    fn atom(&mut self) -> Result<i64, String> {
        let t = self
            .toks
            .get(self.i)
            .cloned()
            .ok_or("expression ends early")?;
        self.i += 1;
        match t {
            Tok::Num(n) => Ok(n),
            Tok::Var(name) => self
                .params
                .get(&name)
                .copied()
                .ok_or_else(|| format!("unknown parameter `${name}`")),
            Tok::Op('-') => Ok(-self.atom()?),
            Tok::Op('(') => {
                let v = self.sum()?;
                match self.toks.get(self.i) {
                    Some(Tok::Op(')')) => {
                        self.i += 1;
                        Ok(v)
                    }
                    _ => Err("missing `)`".into()),
                }
            }
            Tok::Op(o) => Err(format!("unexpected `{o}`")),
        }
    }
}

// ----- typed blocks ------------------------------------------------------------------------

/// Seconds, integer or decimal.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
enum Secs {
    I(i64),
    F(f64),
}

impl Secs {
    fn dur(self) -> Dur {
        match self {
            Secs::I(s) => Dur::secs(s),
            Secs::F(f) => Dur((f * 1e6).round() as i64),
        }
    }
    fn time(self) -> Time {
        Time(self.dur().0)
    }
}

impl Default for Secs {
    fn default() -> Self {
        Secs::I(0)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioBlock {
    #[allow(dead_code)]
    version: u32,
    name: String,
    horizon_s: Secs,
    #[serde(default)]
    #[allow(dead_code)]
    params: BTreeMap<String, Value>,
    #[serde(default)]
    treatments: TreatmentsBlock,
    #[serde(default)]
    protocol: ProtocolBlock,
    #[serde(default)]
    links: Vec<LinkBlock>,
    #[serde(default)]
    jobs: Vec<JobGroup>,
    #[serde(default)]
    forecasts: Vec<ForecastBlock>,
    /// Adverts held at the epoch, sampled at `sampled_s` (zero or negative).
    #[serde(default)]
    epoch_adverts: Vec<EpochAdvertBlock>,
    #[serde(default)]
    private: PrivateBlock,
    #[serde(default)]
    scoring: Option<ScoringBlock>,
    #[serde(default)]
    ops: ops::OpsBlock,
    /// Power and thermal binding and illumination; see [`energy`].
    #[serde(default)]
    energy: Option<energy::EnergyBlock>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TreatmentsBlock {
    #[serde(default)]
    power: Option<String>,
    #[serde(default)]
    thermal: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProtocolBlock {
    control_bytes: Option<u64>,
    advert_ttl_s: Option<Secs>,
    advert_refresh_s: Option<Secs>,
    receipt_timeout_s: Option<Secs>,
    query_timeout_s: Option<Secs>,
    lease: Option<u8>,
    resume: Option<bool>,
    retry_margin_s: Option<Secs>,
    history: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LinkBlock {
    a: String,
    b: String,
    /// Usable bytes per second, both directions unless `rate_ba` is given.
    rate: u64,
    rate_ba: Option<u64>,
    #[serde(default)]
    delay_s: Secs,
    control_airtime_s: Option<Secs>,
    #[serde(default)]
    acquisition_s: Secs,
    #[serde(default)]
    windows: Vec<[Secs; 2]>,
    /// Half-duplex slots for every window of the link.
    #[serde(default)]
    slots: Vec<ops::SlotBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JobGroup {
    holder: String,
    first_id: u64,
    #[serde(default = "one")]
    count: u64,
    #[serde(default)]
    release_s: Secs,
    deadline_s: Secs,
    input_bytes: u64,
    result_bytes: u64,
    /// Work in reference jobs.
    #[serde(default = "one_f")]
    work: f64,
    #[serde(default = "one_u32")]
    value: u32,
    #[serde(default = "one_u32")]
    model_version: u32,
}

fn one() -> u64 {
    1
}
fn one_f() -> f64 {
    1.0
}
fn one_u32() -> u32 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ForecastBlock {
    node: String,
    station: String,
    #[serde(default)]
    issued_s: Secs,
    opens_s: Secs,
    closes_s: Secs,
    rate: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EpochAdvertBlock {
    sender: String,
    to: String,
    sampled_s: Secs,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrivateBlock {
    #[serde(default)]
    faults: Vec<FaultBlock>,
    #[serde(default)]
    injections: Vec<InjectionBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FaultBlock {
    at_s: Secs,
    node: String,
    throttle_ppm: Option<u32>,
    link_peer: Option<String>,
    link_enabled: Option<bool>,
    mode: Option<String>,
    config_gen: Option<u32>,
    /// `transient` or `persistent`: the payload worker stops progressing.
    stall: Option<String>,
    /// The payload computer reboots and is down this long.
    reboot_down_s: Option<Secs>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InjectionBlock {
    sender: String,
    to: String,
    kind: String,
    job: Option<u64>,
    attempt_issuer: Option<String>,
    attempt_ordinal: Option<u16>,
    #[serde(default)]
    nth: u32,
    /// For a receipt: `input` or `result`, the custody it acknowledges. Named, it covers every
    /// attempt and occurrence (see `oal_core::MsgIdent::custody`).
    custody: Option<String>,
    effect: String,
    delay_s: Option<Secs>,
    probability_ppm: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoringBlock {
    cut_s: [Secs; 2],
    island: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PopulationBlock {
    #[allow(dead_code)]
    version: u32,
    /// Parent fleet file, relative to the manifest.
    fleet: Option<String>,
    roles: Vec<RoleBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoleBlock {
    role: String,
    asset: u32,
    kind: String,
    #[serde(default)]
    workers: Option<u8>,
    seconds_per_job: Option<Secs>,
    #[serde(default)]
    buffer_slots: u8,
    #[serde(default = "four")]
    terminals: u8,
    #[serde(default = "storage")]
    storage_bytes: u64,
    #[serde(default)]
    radio_mw: u32,
    #[serde(default)]
    hot_limit_mk: i32,
    mode: Option<String>,
    #[serde(default = "one_u32")]
    config_gen: u32,
}

fn four() -> u8 {
    4
}
fn storage() -> u64 {
    100_000_000_000
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FidelityBlock {
    #[allow(dead_code)]
    version: u32,
    #[serde(default)]
    contacts: Option<String>,
    round_ceiling: Option<u32>,
    cycle_check_after: Option<u32>,
    stabilize_passes: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyBlock {
    #[allow(dead_code)]
    version: u32,
    #[serde(default = "greedy")]
    default: String,
    #[serde(default)]
    roles: BTreeMap<String, String>,
    #[serde(default)]
    delay_s: Secs,
    timeout_s: Option<Secs>,
    #[serde(default)]
    cost_mw: u32,
    #[serde(default = "defer")]
    fallback: String,
}

fn greedy() -> String {
    "greedy_pull".into()
}
fn defer() -> String {
    "defer".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaptureBlock {
    #[allow(dead_code)]
    version: u32,
    #[serde(default = "off")]
    level: String,
}

fn off() -> String {
    "off".into()
}

fn mode_of(s: &str) -> Result<Mode, String> {
    match s {
        "nominal" => Ok(Mode::Nominal),
        "limited" => Ok(Mode::Limited),
        "safe" => Ok(Mode::Safe),
        x => Err(format!("mode `{x}` is not nominal, limited or safe")),
    }
}

fn constraint_of(s: Option<&str>) -> Result<Constraint, String> {
    match s.unwrap_or("unconstrained") {
        "unconstrained" => Ok(Constraint::Unconstrained),
        "modelled" | "modeled" => Ok(Constraint::Modelled),
        x => Err(format!("treatment `{x}` is not unconstrained or modelled")),
    }
}

/// Hardware for a fleet satellite, in the engine's integer units.
pub fn hardware_of(s: &fleet_sample::Satellite<'_>) -> Hardware {
    let r = |x: f64| x.round().max(0.0) as u64;
    Hardware {
        altitude_m: r(s.altitude_km * 1e3) as u32,
        link_bps: r(s.link_mbps * 1e6),
        solar_mw: r(s.solar_kw * 1e6),
        battery_uj: r(s.battery_kwh * 3.6e12),
        cooling_mw: r(s.cooling_kw * 1e6),
        bus_mw: r(s.bus_kw * 1e6) as u32,
        payload_mw: r(s.payload_kw * 1e6) as u32,
        radio_mw: 0,
        reserve_ppm: r(s.reserve_fraction * PPM as f64) as u32,
        hot_limit_mk: 0,
    }
}

fn service_of(s: Secs) -> Result<ServiceRate, String> {
    match s {
        Secs::I(i) if i > 0 => Ok(ServiceRate::secs_per_job(i as u64)),
        Secs::F(f) if f > 0.0 => Ok(ServiceRate {
            num: (f * 1e6).round() as u64,
            den: 1_000_000,
        }),
        _ => Err("seconds_per_job must be positive".into()),
    }
}

fn build(
    sb: &ScenarioBlock,
    pop: &PopulationBlock,
    fid: &FidelityBlock,
    pol: &PolicyBlock,
    base: &Path,
) -> Result<Scenario, String> {
    let fleet = match &pop.fleet {
        Some(f) => {
            let path = base.join(f);
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            Some(fleet_sample::Fleet::parse(&text)?)
        }
        None => None,
    };
    let mut sc = Scenario::new(&sb.name, sb.horizon_s.time());
    let mut roles: BTreeMap<String, AssetId> = BTreeMap::new();
    for r in &pop.roles {
        let asset = AssetId(r.asset);
        if roles.insert(r.role.clone(), asset).is_some() {
            return Err(format!("role `{}` is listed twice", r.role));
        }
        let kind = match r.kind.as_str() {
            "compute" => NodeKind::Compute,
            "relay" => NodeKind::Relay,
            "ground" => NodeKind::Ground,
            x => return Err(format!("role `{}` has unknown kind `{x}`", r.role)),
        };
        let mut hardware = Hardware::default();
        if !asset.is_external() {
            let f = fleet.as_ref().ok_or_else(|| {
                format!(
                    "role `{}` names a fleet asset but no fleet is given",
                    r.role
                )
            })?;
            let s = f
                .sample(r.asset)
                .map_err(|e| format!("role `{}`: {e}", r.role))?;
            let fleet_kind = if s.kind == "compute" {
                NodeKind::Compute
            } else {
                NodeKind::Relay
            };
            if fleet_kind != kind {
                return Err(format!(
                    "role `{}` is {} but fleet asset {} is {}",
                    r.role, r.kind, r.asset, s.kind
                ));
            }
            hardware = hardware_of(&s);
        }
        hardware.radio_mw = r.radio_mw;
        hardware.hot_limit_mk = r.hot_limit_mk;
        let workers = match kind {
            NodeKind::Compute => r.workers.unwrap_or(1),
            _ => r.workers.unwrap_or(0),
        };
        let service = match (kind, r.seconds_per_job) {
            (NodeKind::Compute, Some(s)) => service_of(s)?,
            (NodeKind::Compute, None) => {
                return Err(format!("compute role `{}` needs seconds_per_job", r.role))
            }
            _ => ServiceRate::secs_per_job(1),
        };
        sc.nodes.push(NodeSpec {
            asset,
            role: r.role.clone(),
            kind,
            hardware,
            workers,
            service,
            buffer_slots: r.buffer_slots,
            storage_bytes: r.storage_bytes,
            terminals: r.terminals,
            mode: mode_of(r.mode.as_deref().unwrap_or("nominal"))?,
            config_gen: r.config_gen,
        });
    }
    let role = |name: &str| {
        roles
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown role `{name}`"))
    };
    let ops_spec = ops::ops_spec(&sb.ops, &role, mode_of)?;
    let mut contacts = ScriptedContacts::default();
    for l in &sb.links {
        let (a, b) = (role(&l.a)?, role(&l.b)?);
        let air = l.control_airtime_s.map(Secs::dur);
        let ab = DirSpec {
            rate: l.rate,
            delay: l.delay_s.dur(),
            control_airtime: air,
        };
        let ba = DirSpec {
            rate: l.rate_ba.unwrap_or(l.rate),
            ..ab
        };
        sc.links.push(LinkSpec {
            a,
            b,
            ab,
            ba,
            acquisition: l.acquisition_s.dur(),
        });
        let mut slots = ops::link_slots(&l.slots)?;
        slots.extend(ops::plan_slots(&ops_spec, a, b));
        contacts.add(
            a,
            b,
            l.windows
                .iter()
                .map(|[s, e]| ContactWindow {
                    slots: slots.clone(),
                    ..ContactWindow::new(s.time(), e.time())
                })
                .collect(),
        );
    }
    match fid.contacts.as_deref().unwrap_or("scripted") {
        "scripted" => sc.contacts = contacts,
        x => {
            return Err(format!(
                "contact source `{x}` is not available here; pass one to Engine::with_contacts"
            ))
        }
    }
    for g in &sb.jobs {
        let holder = role(&g.holder)?;
        for k in 0..g.count {
            sc.jobs.push(JobSpec {
                id: JobId(g.first_id + k),
                input_bytes: g.input_bytes,
                result_bytes: g.result_bytes,
                work: (g.work * REFERENCE_JOB_WORK as f64).round() as u64,
                release: g.release_s.time(),
                deadline: g.deadline_s.time(),
                value: g.value,
                holder,
                model_version: g.model_version,
            });
        }
    }
    for f in &sb.forecasts {
        sc.forecasts.push(ForecastSpec {
            node: role(&f.node)?,
            station: role(&f.station)?,
            issued: f.issued_s.time(),
            opens: f.opens_s.time(),
            closes: f.closes_s.time(),
            rate: f.rate,
        });
    }
    for a in &sb.epoch_adverts {
        sc.epoch_adverts.push(oal_core::EpochAdvert {
            sender: role(&a.sender)?,
            to: role(&a.to)?,
            sampled: a.sampled_s.time(),
        });
    }
    let d = ProtocolParams::default();
    let p = &sb.protocol;
    sc.protocol = ProtocolParams {
        control_bytes: p.control_bytes.unwrap_or(d.control_bytes),
        advert_ttl: p.advert_ttl_s.map_or(d.advert_ttl, Secs::dur),
        advert_refresh: p.advert_refresh_s.map_or(d.advert_refresh, Secs::dur),
        receipt_timeout: p.receipt_timeout_s.map_or(d.receipt_timeout, Secs::dur),
        query_timeout: p.query_timeout_s.map_or(d.query_timeout, Secs::dur),
        lease: p.lease.unwrap_or(d.lease),
        resume: p.resume.unwrap_or(d.resume),
        retry_margin: p.retry_margin_s.map_or(d.retry_margin, Secs::dur),
        history: p.history.unwrap_or(d.history),
    };
    sc.treatments = Treatments {
        power: constraint_of(sb.treatments.power.as_deref())?,
        thermal: constraint_of(sb.treatments.thermal.as_deref())?,
    };
    let mut private = Private::default();
    for f in &sb.private.faults {
        let effect = if let Some(ppm) = f.throttle_ppm {
            FaultEffect::Throttle { ppm }
        } else if let Some(peer) = &f.link_peer {
            FaultEffect::LinkEnable {
                peer: role(peer)?,
                enabled: f.link_enabled.unwrap_or(false),
            }
        } else if let Some(m) = &f.mode {
            FaultEffect::Mode {
                mode: mode_of(m)?,
                config_gen: f.config_gen.unwrap_or(1),
            }
        } else if let Some(s) = &f.stall {
            FaultEffect::Stall {
                persistent: match s.as_str() {
                    "transient" => false,
                    "persistent" => true,
                    x => return Err(format!("stall `{x}` is not transient or persistent")),
                },
            }
        } else if let Some(d) = f.reboot_down_s {
            FaultEffect::Reboot { down: d.dur() }
        } else {
            return Err(
                "a fault needs throttle_ppm, link_peer, mode, stall or reboot_down_s".into(),
            );
        };
        private.faults.push(FaultSpec {
            at: f.at_s.time(),
            node: role(&f.node)?,
            effect,
        });
    }
    for i in &sb.private.injections {
        let kind: oal_core::message::MsgKind =
            serde_json::from_value(serde_json::Value::String(i.kind.clone()))
                .map_err(|_| format!("unknown message kind `{}`", i.kind))?;
        let attempt = match (&i.attempt_issuer, i.attempt_ordinal) {
            (Some(r), Some(o)) => Some((role(r)?, o)),
            (None, None) => None,
            _ => {
                return Err(
                    "an injection names both attempt_issuer and attempt_ordinal, or neither".into(),
                )
            }
        };
        let effect = match i.effect.as_str() {
            "drop" => InjectionEffect::Drop,
            "delay" => {
                InjectionEffect::Delay(i.delay_s.ok_or("a delay injection needs delay_s")?.dur())
            }
            "duplicate" => InjectionEffect::Duplicate(i.delay_s.map_or(Dur::ZERO, Secs::dur)),
            x => {
                return Err(format!(
                    "injection effect `{x}` is not drop, delay or duplicate"
                ))
            }
        };
        let custody = match i.custody.as_deref() {
            None => None,
            Some("input") => Some(oal_core::message::CustodyKind::Input),
            Some("result") => Some(oal_core::message::CustodyKind::Result),
            Some(x) => return Err(format!("injection custody `{x}` is not input or result")),
        };
        private.injections.push(Injection {
            sender: role(&i.sender)?,
            ident: MsgIdent {
                kind,
                to: role(&i.to)?,
                job: i.job.map(JobId),
                attempt,
                nth: i.nth,
                custody,
            },
            effect,
            probability_ppm: i.probability_ppm.unwrap_or(PPM),
        });
    }
    sc.private = private;
    sc.ops = ops_spec;
    if let Some(s) = &sb.scoring {
        sc.scoring = Scoring {
            cut_start: s.cut_s[0].time(),
            cut_end: s.cut_s[1].time(),
            island: s.island.iter().map(|r| role(r)).collect::<Result<_, _>>()?,
        };
    }
    sc.decision = DecisionProfile {
        delay: pol.delay_s.dur(),
        timeout: pol.timeout_s.map(Secs::dur),
        cost_mw: pol.cost_mw,
        fallback: Fallback::parse(&pol.fallback)
            .ok_or_else(|| format!("fallback `{}` is not defer or run_local", pol.fallback))?,
    };
    energy::bind(
        &mut sc,
        sb.energy.as_ref(),
        fleet.as_ref().map(|f| f.eclipse().initial_soc),
        &role,
    )?;
    let dl = Limits::default();
    sc.limits = Limits {
        round_ceiling: fid.round_ceiling.unwrap_or(dl.round_ceiling),
        cycle_check_after: fid.cycle_check_after.unwrap_or(dl.cycle_check_after),
        stabilize_passes: fid.stabilize_passes.unwrap_or(dl.stabilize_passes),
    };
    Ok(sc)
}

/// The repository checkout whose `scenarios/` and `experiments/` files this process reads,
/// found at run time so that no build path is compiled into a binary: a build is identified by
/// the SHA-256 of its bytes, which must not depend on where the checkout is (docs/amendments.md,
/// amendment 1). `OAL_REPO` when set (the experiment runners and the Python package set it to
/// their own checkout); otherwise the nearest ancestor of the current directory, then of the
/// running executable, that holds `scenarios/` beside a `Cargo.toml`; otherwise the current
/// directory.
pub fn repo_dir() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    find_repo(
        std::env::var_os("OAL_REPO"),
        &[std::env::current_dir().ok(), exe_dir],
    )
}

/// [`repo_dir`] given the `OAL_REPO` value and the directories to search up from.
fn find_repo(given: Option<std::ffi::OsString>, starts: &[Option<PathBuf>]) -> PathBuf {
    if let Some(d) = given.filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    starts
        .iter()
        .flatten()
        .find_map(|start| {
            start
                .ancestors()
                .find(|d| d.join("Cargo.toml").is_file() && d.join("scenarios").is_dir())
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The repository's `scenarios/` directory (of [`repo_dir`]).
pub fn scenarios_dir() -> PathBuf {
    repo_dir().join("scenarios")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkout is found at run time: `OAL_REPO` first, then the nearest ancestor of each
    /// start directory in turn that holds `scenarios/` beside a `Cargo.toml` (a crate directory
    /// without `scenarios/` is passed over), then the current directory.
    #[test]
    fn the_checkout_is_found_at_run_time_not_compiled_in() {
        let base = std::env::temp_dir().join(format!("oal-find-repo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let a = base.join("a");
        let crate_dir = a.join("crates").join("x");
        std::fs::create_dir_all(a.join("scenarios")).unwrap();
        std::fs::create_dir_all(crate_dir.join("src")).unwrap();
        std::fs::write(a.join("Cargo.toml"), "").unwrap();
        std::fs::write(crate_dir.join("Cargo.toml"), "").unwrap();
        // No checkout above it. Not under the temporary directory: the gate's default is inside
        // the checkout's own target/, where the search rightly finds the checkout.
        let b = PathBuf::from("/oal-no-such-directory/elsewhere/deeper");
        let some = |p: &Path| Some(p.to_path_buf());
        assert_eq!(find_repo(None, &[some(&crate_dir.join("src"))]), a);
        assert_eq!(find_repo(None, &[some(&b), some(&crate_dir)]), a);
        assert_eq!(find_repo(None, &[some(&b), None]), PathBuf::from("."));
        let given = Some(std::ffi::OsString::from("/given/checkout"));
        assert_eq!(
            find_repo(given, &[some(&crate_dir)]),
            PathBuf::from("/given/checkout")
        );
        assert_eq!(find_repo(Some(Default::default()), &[some(&crate_dir)]), a);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn expressions_evaluate() {
        let p = BTreeMap::from([("w".to_string(), 12i64), ("open".to_string(), 600)]);
        assert_eq!(eval("$w", &p), Ok(12));
        assert_eq!(eval("600 + $w", &p), Ok(612));
        assert_eq!(eval("($open - 10) * 2", &p), Ok(1180));
        assert!(eval("$nope", &p).is_err());
        assert!(eval("1 +", &p).is_err());
    }

    #[test]
    fn overrides_change_one_block_digest() {
        let dir = scenarios_dir();
        let mut m = Manifest::from_path(&dir.join("split24.toml")).unwrap();
        let before = m.digests();
        m.set("scenario.params.return_window_s", "12").unwrap();
        let after = m.digests();
        assert_ne!(before.scenario, after.scenario);
        assert_eq!(before.population, after.population);
        assert_ne!(before.physics, after.physics);
        m.set("capture.level", "full").unwrap();
        assert_eq!(m.digests().physics, after.physics);
        assert_ne!(m.digests().capture, after.capture);
    }

    #[test]
    fn job42_cases_resolve_from_bare_overrides() {
        use oal_core::ContactSource;
        let path = scenarios_dir().join("job42.toml");
        let base = Manifest::from_path(&path).unwrap().digests();
        let mut m = Manifest::from_path(&path).unwrap();
        m.apply_sets(&["hidden=late"]).unwrap();
        assert_ne!(m.digests().scenario, base.scenario);
        let l = m.resolve().unwrap();
        let sc = &l.scenario;
        // The late case drops the input and delays the reply; the stall is the default fault.
        assert_eq!(sc.private.injections.len(), 2);
        assert_eq!(
            sc.private.injections[1].effect,
            InjectionEffect::Delay(Dur::secs(1440))
        );
        assert_eq!(sc.private.faults.len(), 1);
        assert_eq!(sc.ops.commands[0].requires_gen, Some(17));
        assert_eq!(sc.ops.return_plans[0].slots.len(), 4);
        // The return plan becomes the slots of the E-G windows; D-E has its own slots.
        let eg = sc.contacts.windows(AssetId(42), AssetId(0xF000_0000));
        assert_eq!(eg[0].slots.len(), 4);
        assert_eq!(eg[0].start, Time::secs(7200));
        let ed = sc.contacts.windows(AssetId(42), AssetId(999));
        assert_eq!(ed[0].slots.len(), 3);
        // No case selected for an undefined value.
        let mut bad = Manifest::from_path(&path).unwrap();
        bad.apply_sets(&["hidden=nowhere"]).unwrap();
        assert!(bad.resolve().is_err());
        let none = load(&path, &["fault=none"]).unwrap();
        assert!(none.scenario.private.faults.is_empty());
    }

    #[test]
    fn split24_resolves_with_fleet_hardware() {
        let l = load(
            &scenarios_dir().join("split24.toml"),
            &["scenario.params.return_window_s=7"],
        )
        .unwrap();
        let sc = &l.scenario;
        assert_eq!(sc.nodes.len(), 8);
        assert_eq!(
            sc.jobs.iter().filter(|j| j.holder == AssetId(42)).count(),
            24
        );
        let e = sc.node(AssetId(42)).unwrap();
        assert_eq!(e.role, "E");
        assert!(e.hardware.solar_mw > 0);
        assert_eq!(e.service, ServiceRate::secs_per_job(95));
        let f = sc.forecasts.iter().find(|f| f.node == AssetId(42)).unwrap();
        assert_eq!((f.opens, f.closes), (Time::secs(600), Time::secs(607)));
        assert_eq!(sc.treatments.power, Constraint::Unconstrained);
        assert_eq!(l.params["return_window_s"], 7);
    }

    /// A fleet path made absolute hashes as the scenarios-relative path the family files and
    /// the direct generator write, so digests do not depend on where the checkout is; relative
    /// paths and paths outside the repository hash as written.
    #[test]
    fn an_absolute_fleet_path_inside_the_repository_hashes_as_the_relative_one() {
        let rel = "../experiments/fleet/mixed.toml";
        let text = std::fs::read_to_string(scenarios_dir().join("split24.toml")).unwrap();
        assert!(text.contains(&format!("fleet = \"{rel}\"")));
        let base = scenarios_dir();
        let relative = Manifest::parse(&text, &base).unwrap();
        let abs = base.join(rel).canonicalize().unwrap();
        let abs_text = text.replace(rel, &abs.display().to_string());
        // Parsed from elsewhere, as a text manifest from `oal episode` is.
        let absolute = Manifest::parse(&abs_text, Path::new("/")).unwrap();
        assert_eq!(relative.digests(), absolute.digests());
        assert_eq!(
            relative.resolve().unwrap().scenario.nodes,
            absolute.resolve().unwrap().scenario.nodes
        );
        // The same fleet reached through a symbolic link to the repository hashes the same.
        let link = std::env::temp_dir().join(format!("oal-digest-link-{}", std::process::id()));
        let _ = std::fs::remove_file(&link);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(repo_dir().canonicalize().unwrap(), &link).unwrap();
            let via = link.join("experiments/fleet/mixed.toml");
            let linked = Manifest::parse(&text.replace(rel, &via.display().to_string()), &base);
            assert_eq!(relative.digests(), linked.unwrap().digests());
            std::fs::remove_file(&link).unwrap();
        }
        // A fleet outside the repository is hashed as written.
        let outside = text.replace(rel, "/nonexistent/fleet/mixed.toml");
        let outside = Manifest::parse(&outside, &base).unwrap().digests();
        assert_ne!(outside.population, relative.digests().population);
        assert_eq!(
            relative_path(
                Path::new("/r/experiments/f.toml"),
                Path::new("/r/scenarios")
            ),
            Some("../experiments/f.toml".into())
        );
    }
}
