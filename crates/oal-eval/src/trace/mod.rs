//! Trace export `oal.trace/1`: one recorded episode as a directory the views read.
//!
//! | File | Contents |
//! |---|---|
//! | `header.json` | Schema, label `simulated`, units, time origin, manifest block digests, chain head, counts, capture level, role-to-asset map, the population outside the slice |
//! | `events.jsonl` | Every ledger record in sequence order. A field equal to its default (`null`, `0`, `"ok"`, `[]`, zero deltas) is omitted. |
//! | `decisions.jsonl` | Per decision: key, engine job ID, the ledger records that raised and applied it, the canonical local record (its menu is `record.candidates`), its BLAKE3 hash, the response, the action applied, and applied, fallback or stale with the reason |
//! | `observations.jsonl` | Every observation folded into a node's knowledge, with the node, the time and its position between ledger records |
//! | `provision.json` | Each node's knowledge store before the first event, and for a ground station with an operator the satellite reports it holds then |
//! | `jobs.json` | The scenario's job plan as ground issued it: ID, holder, release, deadline, value, sizes, work |
//! | `kinds.json` | Record kinds with their canonical code and what `bytes` and `delta` mean for each |
//! | `topology.json` | Scripted-contact runs: nodes, links, rates, delays and windows, and provisioned forecasts |
//!
//! The capture side is [`Recorder`], a passive [`oal_core::Sink`]. [`verify()`] recomputes the
//! ledger chain from the exported records, compares it with the header and ties every other file
//! to it (see `verify.rs`). [`fold_node`] rebuilds one node's local decision records from that
//! node's observation stream alone. [`window()`] cuts a time window into the `window.json` format
//! of `experiments/replay/render.py`. [`replay()`] re-runs an episode from a recorded list of
//! choices with capture on, so a batch episode driven by a learned policy can be exported.

mod capture;
mod fold;
pub mod gzip;
mod kinds;
mod replay;
mod verify;
mod window;

pub use capture::{Recorder, TraceMeta};
pub use fold::{fold_node, sensors_of, FoldCheck};
pub use kinds::{kind_info, KindInfo, STORAGE_DELTA_NOTE};
pub use replay::{replay, ChoiceLine, ChoicePlan, CHOICES_SCHEMA};
pub use verify::{verify, verify_dir, Verified};
pub use window::{window, LinkNote, TimeMapping, Window, WindowRequest};

use oal_contract::{Action, AssetId, Choice, DecisionKey, Dur, LocalRecord, Mode, Time};
use oal_core::knowledge::{Knowledge, Obs};
use oal_core::{Capture, FallbackReason, NodeKind, Outcome, Record, RecordKind, Subject};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

/// The schema name written in every header.
pub const SCHEMA: &str = "oal.trace/1";
/// Every exported run is a simulation.
pub const LABEL: &str = "simulated";

/// File names, in the order they are written.
pub const FILES: [&str; 8] = [
    "header.json",
    "events.jsonl",
    "decisions.jsonl",
    "observations.jsonl",
    "provision.json",
    "jobs.json",
    "kinds.json",
    "topology.json",
];

/// What run produced the trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunInfo {
    pub scenario: String,
    /// Manifest file name. The digests identify its content.
    pub manifest: String,
    pub seed: u64,
    pub episode: u32,
    /// Policy assignment as the manifest or command line resolved it.
    pub policy: serde_json::Value,
    /// Every scenario parameter after overrides: integers, and the strings that select cases
    /// (for example `hidden = "late"`).
    pub params: BTreeMap<String, serde_json::Value>,
    /// The `key=value` manifest overrides of the run, in the order given.
    #[serde(default)]
    pub overrides: Vec<String>,
    /// The policy named on the command line for every node, applied to the manifest's policy
    /// block before its digest was taken; `None` when the manifest's own assignment ran.
    #[serde(default)]
    pub policy_override: Option<String>,
    /// `oal-eval` crate version that wrote the trace.
    pub exporter: String,
}

/// Where time zero is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeOrigin {
    pub epoch: String,
    pub us: i64,
}

/// One simulated node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeEntry {
    pub asset: AssetId,
    pub role: String,
    pub kind: NodeKind,
}

/// What the slice leaves out.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Population {
    pub description: String,
    /// Parent fleet file as the manifest names it.
    pub fleet: Option<String>,
    /// Assets in the parent fleet, when the fleet file could be read.
    pub fleet_assets: Option<u64>,
    /// Parent-fleet assets simulated in detail, by parent ID.
    pub simulated_fleet_assets: Vec<AssetId>,
    /// Ground stations, gateways and external relays, which have no fleet entry.
    pub external_nodes: Vec<AssetId>,
}

/// `header.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub schema: String,
    pub label: String,
    pub run: RunInfo,
    pub units: BTreeMap<String, String>,
    pub time_origin: TimeOrigin,
    pub horizon_us: i64,
    /// Manifest block digests: scenario, population, fidelity, policy, capture and physics.
    pub manifest_digests: BTreeMap<String, String>,
    /// BLAKE3 chain head over the canonical bytes of every record.
    pub chain_head: String,
    pub records: u64,
    pub decisions: u64,
    pub observations: u64,
    pub capture: Capture,
    /// Role name to asset ID.
    pub roles: BTreeMap<String, AssetId>,
    pub nodes: Vec<NodeEntry>,
    pub population: Population,
    pub files: Vec<String>,
    pub notes: Vec<String>,
    /// The export was taken before the episode ended, so the last record is not `episode_end`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub partial: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// How a decision ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionStatus {
    /// The response's action was applied.
    Applied,
    /// The manifest fallback replaced the response.
    Fallback,
    /// The action no longer fitted the state and was rejected.
    Stale,
}

/// One line of `decisions.jsonl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionLine {
    pub key: DecisionKey,
    /// Engine job ID. The record names the job only by its local alias.
    pub job: Option<u64>,
    /// Sequence of the `decision_raised` record.
    pub raised_record: Option<u64>,
    /// Sequence of the `decision_applied` record.
    pub applied_record: Option<u64>,
    pub raised: Time,
    pub applied_at: Time,
    pub delay: Dur,
    pub choice: Option<Choice>,
    /// The menu entry the response named, when it is on the menu.
    pub chosen: Option<Action>,
    /// The action applied, or rejected when stale.
    pub action: Action,
    pub status: DecisionStatus,
    pub reason: Option<FallbackReason>,
    pub outcome: Outcome,
    /// BLAKE3 of the record's canonical bytes, lowercase hex.
    pub record_blake3: String,
    /// The local decision record exactly as the policy received it. Its menu is `candidates`.
    pub record: LocalRecord,
}

/// One line of `observations.jsonl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationLine {
    pub node: AssetId,
    pub at: Time,
    /// Ledger length when the observation was folded.
    pub after: u64,
    pub obs: Obs,
}

/// One entry of `provision.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provisioned {
    pub node: AssetId,
    pub knowledge: Knowledge,
    /// A ground station's operator records at episode start, for scenarios with operations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<OperatorProvision>,
}

/// What a ground station's operator holds before the first event.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorProvision {
    /// A report older than this leaves a satellite's health unknown.
    pub stale_after: Dur,
    /// The last report held per satellite, in asset order.
    pub reports: Vec<ReportLine>,
}

/// One satellite report an operator holds at episode start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportLine {
    pub node: AssetId,
    /// When the satellite took the measurement.
    pub sampled: Time,
    /// When ground received it: at or before episode start.
    pub received: Time,
    pub mode: Mode,
    pub config_gen: u32,
}

/// One job of `jobs.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobEntry {
    pub id: u64,
    pub holder: AssetId,
    pub release_us: i64,
    /// Ground receipt deadline, inclusive.
    pub deadline_us: i64,
    pub value: u32,
    pub input_bytes: u64,
    pub result_bytes: u64,
    /// Micro reference jobs.
    pub work: u64,
}

/// One direction of a link in `topology.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirEntry {
    /// Bytes per second.
    pub rate: u64,
    pub delay_us: i64,
}

/// One link in `topology.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkEntry {
    pub a: AssetId,
    pub b: AssetId,
    pub ab: DirEntry,
    pub ba: DirEntry,
    pub acquisition_us: i64,
    /// Contact windows `[start, end]` in microseconds.
    pub windows: Vec<[i64; 2]>,
}

/// One provisioned ground-contact forecast in `topology.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecastEntry {
    pub node: AssetId,
    pub station: AssetId,
    pub issued_us: i64,
    pub opens_us: i64,
    pub closes_us: i64,
    pub rate: u64,
}

/// `topology.json`. Present for scripted-contact runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Topology {
    pub contacts: String,
    pub nodes: Vec<NodeEntry>,
    pub links: Vec<LinkEntry>,
    pub forecasts: Vec<ForecastEntry>,
}

/// A whole trace in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub header: Header,
    pub events: Vec<Record>,
    pub decisions: Vec<DecisionLine>,
    pub observations: Vec<ObservationLine>,
    pub provision: Vec<Provisioned>,
    pub jobs: Vec<JobEntry>,
    pub kinds: Vec<KindInfo>,
    pub topology: Option<Topology>,
}

impl Trace {
    /// The asset a role names, or the asset a decimal ID names.
    pub fn asset_of(&self, name: &str) -> Option<AssetId> {
        if let Some(a) = self.header.roles.get(name) {
            return Some(*a);
        }
        let id: u32 = name.parse().ok()?;
        self.header
            .nodes
            .iter()
            .find(|n| n.asset.0 == id)
            .map(|n| n.asset)
    }

    /// The role of an asset, or its decimal ID.
    pub fn role_of(&self, a: AssetId) -> String {
        self.header
            .nodes
            .iter()
            .find(|n| n.asset == a)
            .map_or_else(|| a.0.to_string(), |n| n.role.clone())
    }

    /// Writes the trace as a directory, one buffered write per file.
    pub fn write_dir(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let put = |name: &str, bytes: Vec<u8>| {
            let p = dir.join(name);
            fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))
        };
        put("header.json", pretty(&self.header)?)?;
        let mut ev = Vec::new();
        for r in &self.events {
            ev.extend_from_slice(event_line(r)?.as_bytes());
            ev.push(b'\n');
        }
        put("events.jsonl", ev)?;
        put("decisions.jsonl", lines(&self.decisions)?)?;
        put("observations.jsonl", lines(&self.observations)?)?;
        put("provision.json", pretty(&self.provision)?)?;
        put("jobs.json", pretty(&self.jobs)?)?;
        put("kinds.json", pretty(&self.kinds)?)?;
        match &self.topology {
            Some(t) => put("topology.json", pretty(t)?)?,
            None => {
                let p = dir.join("topology.json");
                if p.exists() {
                    fs::remove_file(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                }
            }
        }
        Ok(())
    }

    /// Reads a trace directory, or the `trace.js` bundle in it when the directory holds no
    /// `events.jsonl`.
    pub fn read_dir(dir: &Path) -> Result<Trace, String> {
        if !dir.join("events.jsonl").exists() && dir.join("trace.js").exists() {
            let (_, files) = read_bundle(&dir.join("trace.js"))?;
            return Trace::from_files(|name| Ok(files.get(name).cloned()));
        }
        Trace::from_files(|name| {
            let p = dir.join(name);
            if !p.exists() {
                return Ok(None);
            }
            fs::read_to_string(&p)
                .map(Some)
                .map_err(|e| format!("{}: {e}", p.display()))
        })
    }

    /// Parses a trace from its files' texts.
    pub fn from_files(
        get: impl Fn(&str) -> Result<Option<String>, String>,
    ) -> Result<Trace, String> {
        let text = |name: &str| get(name)?.ok_or_else(|| format!("{name} is missing"));
        let header: Header =
            serde_json::from_str(&text("header.json")?).map_err(|e| format!("header.json: {e}"))?;
        let mut events = Vec::new();
        for (i, l) in text("events.jsonl")?.lines().enumerate() {
            events.push(parse_event(l).map_err(|e| format!("events.jsonl:{}: {e}", i + 1))?);
        }
        let decisions = parse_lines(&text("decisions.jsonl")?, "decisions.jsonl")?;
        let observations = parse_lines(&text("observations.jsonl")?, "observations.jsonl")?;
        let provision = serde_json::from_str(&text("provision.json")?)
            .map_err(|e| format!("provision.json: {e}"))?;
        let jobs =
            serde_json::from_str(&text("jobs.json")?).map_err(|e| format!("jobs.json: {e}"))?;
        let kinds =
            serde_json::from_str(&text("kinds.json")?).map_err(|e| format!("kinds.json: {e}"))?;
        let topology = match get("topology.json")? {
            Some(t) => Some(serde_json::from_str(&t).map_err(|e| format!("topology.json: {e}"))?),
            None => None,
        };
        Ok(Trace {
            header,
            events,
            decisions,
            observations,
            provision,
            jobs,
            kinds,
            topology,
        })
    }
}

fn pretty<T: Serialize>(v: &T) -> Result<Vec<u8>, String> {
    let mut s = serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?;
    s.push(b'\n');
    Ok(s)
}

fn lines<T: Serialize>(items: &[T]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for x in items {
        serde_json::to_writer(&mut out, x).map_err(|e| e.to_string())?;
        out.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    Ok(out)
}

fn parse_lines<T: for<'de> Deserialize<'de>>(text: &str, name: &str) -> Result<Vec<T>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| serde_json::from_str(l).map_err(|e| format!("{name}:{}: {e}", i + 1)))
        .collect()
}

/// Fields of an event line that are always written.
const KEPT: [&str; 5] = ["seq", "time", "phase", "kind", "subject"];

/// A record with every optional field at its default, as JSON.
fn template() -> serde_json::Map<String, serde_json::Value> {
    match serde_json::to_value(Record::new(RecordKind::EpisodeStart, Subject::None)) {
        Ok(serde_json::Value::Object(m)) => m,
        _ => serde_json::Map::new(),
    }
}

/// One `events.jsonl` line: the record as JSON without fields equal to their default.
pub fn event_line(r: &Record) -> Result<String, String> {
    let serde_json::Value::Object(mut m) = serde_json::to_value(r).map_err(|e| e.to_string())?
    else {
        return Err("a record serializes as an object".into());
    };
    for (k, v) in template() {
        if !KEPT.contains(&k.as_str()) && m.get(&k) == Some(&v) {
            m.remove(&k);
        }
    }
    serde_json::to_string(&m).map_err(|e| e.to_string())
}

/// Decodes one `events.jsonl` line, restoring omitted fields to their defaults.
pub fn parse_event(line: &str) -> Result<Record, String> {
    let serde_json::Value::Object(m) =
        serde_json::from_str::<serde_json::Value>(line).map_err(|e| e.to_string())?
    else {
        return Err("an event line is a JSON object".into());
    };
    let mut full = template();
    for (k, v) in m {
        full.insert(k, v);
    }
    serde_json::from_value(serde_json::Value::Object(full)).map_err(|e| e.to_string())
}

/// The encoding of every file in a bundle.
pub const BUNDLE_ENCODING: &str = "gzip-base64";

/// The trace files of `dir` as one JavaScript statement that appends
/// `{name, encoding, files: {file name: base64 of gzip of text}}` to `window.OAL_TRACES`. A
/// page opened from disk can load it with a local `<script>`, where `fetch` of a sibling file
/// is refused. The bytes are a pure function of the files.
pub fn bundle_js(dir: &Path, name: &str) -> Result<String, String> {
    let mut files = BTreeMap::new();
    for f in FILES {
        let p = dir.join(f);
        if p.exists() {
            let bytes = fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            files.insert(f.to_string(), gzip::base64(&gzip::gzip(&bytes)));
        }
    }
    if !files.contains_key("header.json") {
        return Err(format!("{} has no header.json", dir.display()));
    }
    #[derive(Serialize)]
    struct Bundle<'a> {
        name: &'a str,
        encoding: &'a str,
        files: BTreeMap<String, String>,
    }
    let body = serde_json::to_string(&Bundle {
        name,
        encoding: BUNDLE_ENCODING,
        files,
    })
    .map_err(|e| e.to_string())?;
    Ok(format!(
        "// {SCHEMA} trace `{name}`, bundled by `oal trace bundle` for views/index.html. Generated; do not edit.\n\
         (window.OAL_TRACES = window.OAL_TRACES || []).push({body});\n"
    ))
}

/// Reads a bundle written by [`bundle_js`]: its name and its files' texts.
pub fn read_bundle(path: &Path) -> Result<(String, BTreeMap<String, String>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let start = text
        .find(".push(")
        .ok_or_else(|| format!("{} is not a trace bundle", path.display()))?;
    let end = text
        .rfind(");")
        .filter(|e| *e > start)
        .ok_or_else(|| format!("{} is not a trace bundle", path.display()))?;
    #[derive(Deserialize)]
    struct Bundle {
        name: String,
        encoding: String,
        files: BTreeMap<String, String>,
    }
    let b: Bundle = serde_json::from_str(&text[start + 6..end])
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if b.encoding != BUNDLE_ENCODING {
        return Err(format!("unknown bundle encoding `{}`", b.encoding));
    }
    let mut files = BTreeMap::new();
    for (k, v) in b.files {
        let raw = gzip::gunzip(&gzip::unbase64(&v)?).map_err(|e| format!("{k}: {e}"))?;
        files.insert(k, String::from_utf8(raw).map_err(|e| e.to_string())?);
    }
    Ok((b.name, files))
}

/// Parses seconds written as a decimal (`25`, `25.5`, `-3`) into exact microseconds.
pub fn parse_secs(s: &str) -> Result<Time, String> {
    let bad = || format!("`{s}` is not a time in seconds");
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, s),
    };
    let (whole, frac) = body.split_once('.').unwrap_or((body, ""));
    if whole.is_empty() && frac.is_empty() || frac.len() > 6 {
        return Err(bad());
    }
    let digits = |x: &str| x.is_empty() || x.bytes().all(|b| b.is_ascii_digit());
    if !digits(whole) || !digits(frac) {
        return Err(bad());
    }
    let w: i64 = if whole.is_empty() {
        0
    } else {
        whole.parse().map_err(|_| bad())?
    };
    let f: i64 = if frac.is_empty() {
        0
    } else {
        format!("{frac:0<6}").parse().map_err(|_| bad())?
    };
    let us = w
        .checked_mul(1_000_000)
        .and_then(|x| x.checked_add(f))
        .ok_or_else(bad)?;
    Ok(Time(if neg { -us } else { us }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_lines_omit_defaults_and_round_trip() {
        let mut r = Record::new(RecordKind::JobReleased, Subject::Job(oal_core::JobId(7)));
        r.seq = 3;
        r.time = Time::secs(2);
        r.actor = Some(AssetId(42));
        r.bytes = 5;
        r.observers = vec![AssetId(42)];
        let line = event_line(&r).unwrap();
        assert!(!line.contains("cause"));
        assert!(!line.contains("delta"));
        assert!(line.contains("\"observers\":[42]"));
        assert_eq!(parse_event(&line).unwrap(), r);
        let bare = Record::new(RecordKind::EpisodeEnd, Subject::None);
        assert_eq!(parse_event(&event_line(&bare).unwrap()).unwrap(), bare);
    }

    #[test]
    fn seconds_parse_exactly() {
        assert_eq!(parse_secs("25").unwrap(), Time::secs(25));
        assert_eq!(parse_secs("25.5").unwrap(), Time(25_500_000));
        assert_eq!(parse_secs("0.000001").unwrap(), Time(1));
        assert_eq!(parse_secs("-3").unwrap(), Time::secs(-3));
        assert!(parse_secs("1e3").is_err());
        assert!(parse_secs("").is_err());
        assert!(parse_secs("1.0000001").is_err());
    }
}
