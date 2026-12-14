//! Tensor layout `oal.obs/2`: fixed arrays per decision, every value a finite `f32` in [-1, 1].
//!
//! Every column is described by a [`Column`]: its name, a one-line meaning and its [`Scale`].
//! The encoder writes raw values in column order and the scale of the column they land in turns
//! each into a number, so a name, its description and its value cannot drift apart. Times are
//! written relative to the decision time `now`, so the layout carries no absolute clock beyond
//! the squashed `clock` column. Every optional fact has an explicit presence column beside it,
//! and an unbounded span (a paused worker's `Dur::MAX` service or backlog) has a `*_bounded`
//! column; the value column is 0 whenever its presence column is 0. Padding rows and absent
//! slots are all zeros, and a row's `present` column is 1 exactly when the row holds a fact.
//!
//! The encoder destructures every record struct with every field named, so a field added to the
//! record is a compile error here until it is given a column or an explicit exclusion. The table
//! of every record field against the JSON, text and tensor codecs is in `crates/README.md`, and
//! `tests/codec_parity.rs` checks it against the code. Learners must treat columns as opaque;
//! the names are for inspection and for the exported layout.

use crate::canonical::fnv1a64;
use crate::decision::{Action, Candidate, Estimate};
use crate::ids::PeerAlias;
use crate::record::*;
use crate::time::{Dur, Time};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Layout name. Version 2 widened every block so the tensors carry the facts the record's JSON
/// and text carry, and bounded every value to [-1, 1].
pub const OBS_SCHEMA: &str = "oal.obs/2";

/// How a raw value becomes a column value. Every scale maps into [-1, 1].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    /// 0 or 1.
    Flag,
    /// A signed quantity `x` in `unit`, as `x / (|x| + k)`: odd, increasing, in (-1, 1).
    Signed { k: i64, unit: &'static str },
    /// A non-negative quantity `n` in `unit`, as `n / (n + k)`: increasing, in [0, 1).
    Count { k: u64, unit: &'static str },
    /// Parts per million as a fraction, clamped to [0, 1].
    Ppm,
    /// A peer alias `a` as `(a + 1) / MAX_PEERS`, in (0, 1]; 0 for none.
    Alias,
}

impl Scale {
    /// A one-line statement of the scale, for the exported layout.
    pub fn describe(&self) -> String {
        match *self {
            Scale::Flag => "0 or 1".into(),
            Scale::Signed { k, unit } => format!("x/(|x|+k), x in {unit}, k = {k} {unit}"),
            Scale::Count { k, unit } => format!("n/(n+k), n in {unit}, k = {k} {unit}"),
            Scale::Ppm => "ppm/1e6, clamped to [0, 1]".into(),
            Scale::Alias => format!("(alias+1)/{MAX_PEERS}; 0 when absent"),
        }
    }

    fn encode(&self, v: Raw, name: &str) -> f32 {
        let x = match (*self, v) {
            (Scale::Flag, Raw::Flag(b)) => f64::from(u8::from(b)),
            (Scale::Signed { k, .. }, Raw::Signed(x)) => {
                let x = x as f64;
                x / (x.abs() + k as f64)
            }
            (Scale::Count { k, .. }, Raw::Count(n)) => {
                let n = n as f64;
                n / (n + k as f64)
            }
            (Scale::Ppm, Raw::Ppm(p)) => (f64::from(p) / f64::from(PPM)).clamp(0.0, 1.0),
            (Scale::Alias, Raw::Alias(a)) => a.map_or(0.0, |a| {
                (f64::from(a.0) + 1.0).min(MAX_PEERS as f64) / MAX_PEERS as f64
            }),
            (s, v) => panic!("column {name}: a {v:?} value written to a {s:?} column"),
        };
        x as f32
    }
}

/// One column of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Column {
    pub name: &'static str,
    pub meaning: &'static str,
    pub scale: Scale,
}

/// A raw value as the encoder writes it, before scaling.
#[derive(Clone, Copy, Debug)]
enum Raw {
    Flag(bool),
    Signed(i64),
    Count(u64),
    Ppm(u32),
    Alias(Option<PeerAlias>),
}

const MIN_US: i64 = 60_000_000;
const TEN_MIN_US: i64 = 600_000_000;

const fn col(name: &'static str, meaning: &'static str, scale: Scale) -> Column {
    Column {
        name,
        meaning,
        scale,
    }
}
const fn flag(name: &'static str, meaning: &'static str) -> Column {
    col(name, meaning, Scale::Flag)
}
const fn span(name: &'static str, meaning: &'static str, k: i64) -> Column {
    col(name, meaning, Scale::Signed { k, unit: "us" })
}
const fn count(name: &'static str, meaning: &'static str, k: u64, unit: &'static str) -> Column {
    col(name, meaning, Scale::Count { k, unit })
}
const fn ppm(name: &'static str, meaning: &'static str) -> Column {
    col(name, meaning, Scale::Ppm)
}
const fn alias(name: &'static str, meaning: &'static str) -> Column {
    col(name, meaning, Scale::Alias)
}

/// Joins two column tables at compile time. `C` must be `A + B`.
const fn join<const A: usize, const B: usize, const C: usize>(
    a: [Column; A],
    b: [Column; B],
) -> [Column; C] {
    assert!(A + B == C, "joined width must be the sum of the parts");
    let mut out = [a[0]; C];
    let mut i = 0;
    while i < A {
        out[i] = a[i];
        i += 1;
    }
    while i < C {
        out[i] = b[i - A];
        i += 1;
    }
    out
}

/// The fixed part of `self_job`: the decision, the node's own state, its route and the job.
const SELF_BASE: [Column; 49] = [
    span(
        "clock",
        "decision time from the scenario epoch",
        3_600_000_000,
    ),
    span(
        "due_in",
        "time left to answer before the fallback applies",
        MIN_US,
    ),
    flag(
        "trigger_release",
        "trigger: a job was released into this node's hands",
    ),
    flag("trigger_advert", "trigger: a neighbour's advert arrived"),
    flag("trigger_worker_idle", "trigger: a local worker became idle"),
    flag("trigger_deny", "trigger: a peer declined an offer"),
    flag(
        "trigger_receipt_timeout",
        "trigger: an expected receipt did not arrive",
    ),
    flag("trigger_status_reply", "trigger: a status reply arrived"),
    flag(
        "trigger_query_timeout",
        "trigger: a status query went unanswered",
    ),
    flag(
        "trigger_retry_deadline",
        "trigger: the last feasible retry time is near",
    ),
    flag(
        "trigger_link_change",
        "trigger: a link came up or went down",
    ),
    flag(
        "trigger_continue",
        "trigger: the previous choice applied and more jobs wait",
    ),
    flag(
        "trigger_revalidate",
        "trigger: the previous choice could not be applied",
    ),
    flag("mode_nominal", "own mode is nominal"),
    flag("mode_limited", "own mode is limited"),
    flag("mode_safe", "own mode is safe"),
    count(
        "config_gen",
        "configuration generation the node runs",
        16,
        "generations",
    ),
    count("workers", "own workers", 4, "workers"),
    count("busy", "own busy workers", 4, "workers"),
    count(
        "queue_len",
        "jobs in the local queue not yet started",
        16,
        "jobs",
    ),
    flag(
        "backlog_bounded",
        "1 when own backlog is finite; 0 when the worker is paused",
    ),
    span(
        "backlog",
        "own remaining committed work at current speed; 0 when unbounded",
        TEN_MIN_US,
    ),
    flag(
        "service_bounded",
        "1 when own service time is finite; 0 when the worker is paused",
    ),
    span(
        "service",
        "own service time for the job in hand; 0 when unbounded",
        TEN_MIN_US,
    ),
    ppm("throttle", "own compute speed relative to nominal"),
    flag("soc_present", "1 when state of charge is sensed"),
    ppm("soc", "state of charge; 0 when not sensed"),
    ppm("reserve", "provisioned energy reserve"),
    flag("temp_present", "1 when heat-store temperature is sensed"),
    col(
        "temp_margin",
        "hot limit minus heat-store temperature; 0 when not sensed",
        Scale::Signed {
            k: 10_000,
            unit: "mK",
        },
    ),
    col(
        "hot_limit",
        "provisioned hot limit, absolute",
        Scale::Signed {
            k: 300_000,
            unit: "mK",
        },
    ),
    count("storage_free", "free storage", 1_000_000_000, "B"),
    count(
        "terminals_free",
        "free communication terminals",
        4,
        "terminals",
    ),
    count(
        "staged_results",
        "results in custody awaiting return or forwarding",
        16,
        "results",
    ),
    count(
        "unplaced",
        "jobs in hand awaiting placement, this one included",
        32,
        "jobs",
    ),
    count(
        "lease",
        "most copies of one job this node may have outstanding",
        4,
        "copies",
    ),
    count(
        "payload_power",
        "payload draw of one busy worker",
        100_000,
        "mW",
    ),
    count(
        "radio_power",
        "radio draw of one active transfer",
        10_000,
        "mW",
    ),
    flag(
        "route_known",
        "1 when a ground return is known (derived from forecasts and adverts)",
    ),
    flag(
        "route_via_peer",
        "1 when the best known return goes through a neighbour",
    ),
    count(
        "route_hops",
        "hops to the best known return; 0 for own contact",
        4,
        "hops",
    ),
    span(
        "route_eta_in",
        "opening of the best known return, from now; 0 when none",
        TEN_MIN_US,
    ),
    count("job_value", "value of the job in hand", 10, "value units"),
    span(
        "deadline_in",
        "ground receipt deadline, from now",
        TEN_MIN_US,
    ),
    count("input_bytes", "input size", 10_000_000, "B"),
    count("result_bytes", "result size", 10_000_000, "B"),
    count(
        "work",
        "work in micro-units of reference service",
        1_000_000,
        "micro-units",
    ),
    span(
        "held_age",
        "time since this node took custody of the input",
        TEN_MIN_US,
    ),
    count(
        "copies_outstanding",
        "attempts neither denied nor complete",
        4,
        "copies",
    ),
];

macro_rules! forecast_slot {
    ($i:literal) => {
        [
            flag(
                concat!("forecast", $i, "_present"),
                "1 when this forecast slot holds a contact",
            ),
            span(
                concat!("forecast", $i, "_opens_in"),
                "contact opening, from now",
                TEN_MIN_US,
            ),
            span(
                concat!("forecast", $i, "_closes_in"),
                "contact close, from now",
                TEN_MIN_US,
            ),
            span(
                concat!("forecast", $i, "_length"),
                "contact length, close minus opening",
                MIN_US,
            ),
            count(
                concat!("forecast", $i, "_rate"),
                "expected usable rate",
                1_000_000,
                "B/s",
            ),
            span(
                concat!("forecast", $i, "_issued_age"),
                "time since the forecast was issued",
                TEN_MIN_US,
            ),
        ]
    };
}

macro_rules! attempt_slot {
    ($i:literal) => {
        [
            flag(
                concat!("attempt", $i, "_present"),
                "1 when this attempt slot holds an attempt",
            ),
            flag(
                concat!("attempt", $i, "_local"),
                "1 for an attempt on this node's own worker",
            ),
            alias(
                concat!("attempt", $i, "_peer"),
                "the worker's alias; 0 for a local attempt",
            ),
            span(
                concat!("attempt", $i, "_sent_age"),
                "time since the attempt was issued",
                TEN_MIN_US,
            ),
            flag(
                concat!("attempt", $i, "_unknown"),
                "state: no evidence either way yet",
            ),
            flag(
                concat!("attempt", $i, "_confirmed"),
                "state: the worker reported the input committed",
            ),
            flag(
                concat!("attempt", $i, "_denied"),
                "state: declined, input missing or transfer failed",
            ),
            flag(
                concat!("attempt", $i, "_completed"),
                "state: a result exists",
            ),
            flag(
                concat!("attempt", $i, "_evidence_present"),
                "1 when any evidence has arrived",
            ),
            span(
                concat!("attempt", $i, "_evidence_age"),
                "time since the last evidence; 0 when none",
                TEN_MIN_US,
            ),
            flag(
                concat!("attempt", $i, "_query_pending"),
                "1 when a status query is outstanding",
            ),
        ]
    };
}

const FORECAST_SLOT_WIDTH: usize = 6;
const ATTEMPT_SLOT_WIDTH: usize = 11;
const FORECASTS: [Column; MAX_FORECASTS * FORECAST_SLOT_WIDTH] =
    join::<6, 6, 12>(forecast_slot!(0), forecast_slot!(1));
const ATTEMPTS: [Column; MAX_ATTEMPTS * ATTEMPT_SLOT_WIDTH] = join::<22, 22, 44>(
    join::<11, 11, 22>(attempt_slot!(0), attempt_slot!(1)),
    join::<11, 11, 22>(attempt_slot!(2), attempt_slot!(3)),
);

/// Columns of `self_job`: the fixed part, then two forecast slots, then four attempt slots
/// (oldest first).
pub const SELF_JOB_COLUMNS: [Column; SELF_JOB_WIDTH] =
    join::<49, 56, SELF_JOB_WIDTH>(SELF_BASE, join::<12, 44, 56>(FORECASTS, ATTEMPTS));
pub const SELF_JOB_WIDTH: usize = 105;

/// Columns of each `peers` row. Row `i` is the neighbour with alias `i`.
pub const PEER_COLUMNS: [Column; PEER_WIDTH] = [
    flag("present", "1 when this alias is a neighbour in the record"),
    flag("link_down", "link state: down"),
    flag("link_acquiring", "link state: acquiring"),
    flag("link_up", "link state: up"),
    count("rate_out", "provisioned rate to the peer", 1_000_000, "B/s"),
    count(
        "rate_in",
        "provisioned rate from the peer",
        1_000_000,
        "B/s",
    ),
    span("delay", "provisioned one-way propagation delay", 1_000_000),
    count(
        "out_queue_bytes",
        "bytes still to send on accepted transfers",
        10_000_000,
        "B",
    ),
    count(
        "inflight",
        "accepted transfers not yet receipted",
        4,
        "transfers",
    ),
    count(
        "pending",
        "jobs assigned to the peer and not yet accepted",
        4,
        "jobs",
    ),
    count(
        "pending_bytes",
        "input bytes of those pending jobs",
        10_000_000,
        "B",
    ),
    flag(
        "heard_present",
        "1 when anything has been heard from the peer",
    ),
    span(
        "heard_age",
        "time since the peer was last heard; 0 when never",
        MIN_US,
    ),
    flag(
        "advert_present",
        "1 when a valid advert from the peer is held",
    ),
    span(
        "advert_age",
        "time since the advert was sampled at the peer",
        MIN_US,
    ),
    span(
        "advert_received_age",
        "time since the advert arrived here",
        MIN_US,
    ),
    count("workers", "advertised workers", 4, "workers"),
    count("spare_slots", "advertised free input positions", 4, "slots"),
    count(
        "queue",
        "advertised committed inputs waiting for a worker",
        16,
        "jobs",
    ),
    count(
        "reserved",
        "advertised accepted offers not yet committed",
        4,
        "offers",
    ),
    flag(
        "backlog_bounded",
        "1 when the advertised backlog is finite; 0 when paused",
    ),
    span(
        "backlog",
        "advertised remaining work at sample time; 0 when unbounded",
        TEN_MIN_US,
    ),
    flag(
        "service_bounded",
        "1 when the advertised service time is finite; 0 when paused",
    ),
    span(
        "service",
        "advertised service time per reference job; 0 when unbounded",
        TEN_MIN_US,
    ),
    flag("eta_present", "1 when the advert names a ground return"),
    span(
        "eta_in",
        "advertised ground return opening, from now; 0 when none",
        TEN_MIN_US,
    ),
    count(
        "hops",
        "advertised hops to that return; 0 when the peer has the contact",
        4,
        "hops",
    ),
];
pub const PEER_WIDTH: usize = 27;
/// Index of the first advert column (`advert_present`) in a `peers` row.
const PEER_ADVERT_FROM: usize = 13;

macro_rules! event_kinds {
    ($($name:literal),* $(,)?) => {
        [$(flag(concat!("kind_", $name), concat!("event kind: ", $name))),*]
    };
}

const HISTORY_HEAD: [Column; 2] = [
    flag("present", "1 when this row holds an event"),
    span("age", "time since the event", MIN_US),
];
const HISTORY_KINDS: [Column; LocalEventKind::COUNT as usize] = event_kinds!(
    "released",
    "started",
    "finished",
    "offer_sent",
    "accepted",
    "denied",
    "input_sent",
    "input_committed",
    "receipt",
    "receipt_timeout",
    "query_sent",
    "status_reply",
    "query_timeout",
    "retry_deadline",
    "result_staged",
    "result_sent",
    "result_received",
    "link_up",
    "link_down",
    "advert",
    "mode_change",
    "throttle",
    "decided",
);
const HISTORY_TAIL: [Column; 4] = [
    flag("has_peer", "1 when the event names a neighbour"),
    alias("peer", "that neighbour's alias; 0 when none"),
    flag("has_job", "1 when the event names a job"),
    flag("is_job_in_hand", "1 when that job is the job in hand"),
];

/// Columns of each `history` row. Newest event last; padding at the front.
pub const HISTORY_COLUMNS: [Column; HISTORY_WIDTH] =
    join::<2, 27, HISTORY_WIDTH>(HISTORY_HEAD, join::<23, 4, 27>(HISTORY_KINDS, HISTORY_TAIL));
pub const HISTORY_WIDTH: usize = 29;

/// Columns of each `candidates` row. Row `i` is menu entry `i`.
pub const CANDIDATE_COLUMNS: [Column; CANDIDATE_WIDTH] = [
    flag("run_local", "action: commit the job to the local queue"),
    flag("offer", "action: offer the job to a peer"),
    flag("query", "action: ask a peer for an attempt's status"),
    flag("defer", "action: keep the job unplaced"),
    flag("procedure", "action: an approved procedure"),
    alias("target", "the peer the action targets; 0 when none"),
    flag(
        "duplicate",
        "1 for an offer made while another attempt is outstanding",
    ),
    count(
        "procedure_id",
        "the procedure number; 0 when not a procedure",
        16,
        "procedures",
    ),
    flag("finish_present", "1 when a finish time is estimated"),
    span(
        "finish_in",
        "estimated compute finish, from now; 0 when absent",
        TEN_MIN_US,
    ),
    flag("staged_present", "1 when a staging time is estimated"),
    span(
        "staged_in",
        "estimated staging at the returning node, from now; 0 when absent",
        TEN_MIN_US,
    ),
    flag(
        "slack_present",
        "1 when the result is deliverable on current knowledge",
    ),
    span(
        "slack",
        "deadline minus estimated ground receipt; 0 when absent",
        TEN_MIN_US,
    ),
    flag(
        "info_age_present",
        "1 when the estimate used dated information",
    ),
    span(
        "info_age",
        "age of the oldest dated input the estimate used",
        MIN_US,
    ),
    count(
        "energy",
        "energy this node spends on the action",
        1_000_000_000,
        "uJ",
    ),
    flag(
        "displaces_local",
        "1 when the action takes a local resource other work waits for",
    ),
];
pub const CANDIDATE_WIDTH: usize = 18;

/// The `keys` block. Not written by [`to_tensors`]: the engine fills it from the
/// [`crate::DecisionKey`] that travels beside the record. Routing only, never model input.
pub const KEY_COLUMNS: [&str; 3] = ["episode", "node", "seq"];

/// One decision as fixed arrays. Serializes as an object of nested lists with the block names
/// as keys.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensors {
    pub self_job: [f32; SELF_JOB_WIDTH],
    pub peers: [[f32; PEER_WIDTH]; MAX_PEERS],
    pub history: [[f32; HISTORY_WIDTH]; MAX_HISTORY],
    pub candidates: [[f32; CANDIDATE_WIDTH]; MAX_CANDIDATES],
    pub valid: [bool; MAX_CANDIDATES],
}

/// The serialized form of [`Tensors`]. serde derives arrays only up to 32 elements, so the
/// blocks travel as lists and are checked against the layout on the way back.
#[derive(Serialize, Deserialize)]
struct TensorLists {
    self_job: Vec<f32>,
    peers: Vec<Vec<f32>>,
    history: Vec<Vec<f32>>,
    candidates: Vec<Vec<f32>>,
    valid: Vec<bool>,
}

impl Serialize for Tensors {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        TensorLists {
            self_job: self.self_job.to_vec(),
            peers: self.peers.iter().map(|r| r.to_vec()).collect(),
            history: self.history.iter().map(|r| r.to_vec()).collect(),
            candidates: self.candidates.iter().map(|r| r.to_vec()).collect(),
            valid: self.valid.to_vec(),
        }
        .serialize(s)
    }
}

fn fixed<T: Copy, const N: usize, E: serde::de::Error>(v: Vec<T>, what: &str) -> Result<[T; N], E> {
    let n = v.len();
    v.try_into()
        .map_err(|_| E::custom(format!("{what}: {n} values, the layout has {N}")))
}

impl<'de> Deserialize<'de> for Tensors {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let l = TensorLists::deserialize(d)?;
        fn block<const R: usize, const W: usize, E: serde::de::Error>(
            rows: Vec<Vec<f32>>,
            what: &str,
        ) -> Result<[[f32; W]; R], E> {
            let rows = rows
                .into_iter()
                .map(|r| fixed::<f32, W, E>(r, what))
                .collect::<Result<Vec<_>, E>>()?;
            fixed::<[f32; W], R, E>(rows, what)
        }
        Ok(Tensors {
            self_job: fixed(l.self_job, "self_job")?,
            peers: block(l.peers, "peers")?,
            history: block(l.history, "history")?,
            candidates: block(l.candidates, "candidates")?,
            valid: fixed(l.valid, "valid")?,
        })
    }
}

/// The model-input blocks in layout order, with the shape of one row of the batch.
fn blocks() -> [(&'static str, Vec<usize>, &'static [Column]); 4] {
    [
        ("self_job", vec![SELF_JOB_WIDTH], &SELF_JOB_COLUMNS),
        ("peers", vec![MAX_PEERS, PEER_WIDTH], &PEER_COLUMNS),
        (
            "history",
            vec![MAX_HISTORY, HISTORY_WIDTH],
            &HISTORY_COLUMNS,
        ),
        (
            "candidates",
            vec![MAX_CANDIDATES, CANDIDATE_WIDTH],
            &CANDIDATE_COLUMNS,
        ),
    ]
}

/// A digest of the layout: name, every block's shape, and every column's name and scale.
pub fn schema_digest() -> String {
    let mut text = format!("{OBS_SCHEMA};keys[3];valid[{MAX_CANDIDATES}]");
    for (name, shape, cols) in blocks() {
        let _ = write!(text, ";{name}{shape:?}");
        for c in cols {
            let _ = write!(text, ";{}={}", c.name, c.scale.describe());
        }
    }
    format!("{OBS_SCHEMA}:{:016x}", fnv1a64(text.as_bytes()))
}

/// All model-input column names, prefixed by block, in layout order. Row-indexed blocks name
/// their columns once.
pub fn feature_names() -> Vec<String> {
    blocks()
        .iter()
        .flat_map(|(name, _, cols)| cols.iter().map(move |c| format!("{name}.{}", c.name)))
        .collect()
}

#[derive(Serialize)]
struct LayoutDoc {
    schema: &'static str,
    schema_digest: String,
    value_range: [f32; 2],
    blocks: Vec<BlockDoc>,
}

#[derive(Serialize)]
struct BlockDoc {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'static str>,
    columns: Vec<ColumnDoc>,
}

#[derive(Serialize)]
struct ColumnDoc {
    name: &'static str,
    meaning: &'static str,
    scale: String,
}

/// The layout as built, as pretty JSON: schema, digest, and for every block its name, dtype,
/// shape without the batch axis, and ordered columns with their meaning and scale.
pub fn layout_json() -> String {
    let raw = |name, meaning| ColumnDoc {
        name,
        meaning,
        scale: "raw".into(),
    };
    let mut blocks_doc = vec![BlockDoc {
        name: "keys",
        dtype: "u64",
        shape: vec![KEY_COLUMNS.len()],
        note: Some(
            "routing only, never model input; filled from the DecisionKey beside the record",
        ),
        columns: vec![
            raw(KEY_COLUMNS[0], "episode index"),
            raw(KEY_COLUMNS[1], "the deciding node's asset ID"),
            raw(KEY_COLUMNS[2], "node-local decision sequence number"),
        ],
    }];
    for (name, shape, cols) in blocks() {
        blocks_doc.push(BlockDoc {
            name,
            dtype: "f32",
            shape,
            note: None,
            columns: cols
                .iter()
                .map(|c| ColumnDoc {
                    name: c.name,
                    meaning: c.meaning,
                    scale: c.scale.describe(),
                })
                .collect(),
        });
    }
    blocks_doc.push(BlockDoc {
        name: "valid",
        dtype: "bool",
        shape: vec![MAX_CANDIDATES],
        note: Some("true for each menu entry present; padding is false"),
        columns: Vec::new(),
    });
    let doc = LayoutDoc {
        schema: OBS_SCHEMA,
        schema_digest: schema_digest(),
        value_range: [-1.0, 1.0],
        blocks: blocks_doc,
    };
    let mut s = serde_json::to_string_pretty(&doc).expect("the layout serializes");
    s.push('\n');
    s
}

/// Writes one row in column order through each column's scale.
struct Row<'a> {
    cols: &'static [Column],
    out: &'a mut [f32],
    at: usize,
}

impl<'a> Row<'a> {
    fn new(cols: &'static [Column], out: &'a mut [f32]) -> Row<'a> {
        Row { cols, out, at: 0 }
    }
    fn put(&mut self, v: Raw) {
        let c = &self.cols[self.at];
        self.out[self.at] = c.scale.encode(v, c.name);
        self.at += 1;
    }
    fn flag(&mut self, b: bool) {
        self.put(Raw::Flag(b));
    }
    fn signed(&mut self, x: i64) {
        self.put(Raw::Signed(x));
    }
    fn span(&mut self, d: Dur) {
        self.signed(d.0);
    }
    fn count(&mut self, n: u64) {
        self.put(Raw::Count(n));
    }
    fn ppm(&mut self, p: u32) {
        self.put(Raw::Ppm(p));
    }
    fn alias(&mut self, a: Option<PeerAlias>) {
        self.put(Raw::Alias(a));
    }
    /// `t` relative to `now`, with its presence column first.
    fn time_from(&mut self, now: Time, t: Option<Time>) {
        self.flag(t.is_some());
        self.span(t.map_or(Dur::ZERO, |t| t.saturating_since(now)));
    }
    /// The age of `t` at `now`, with its presence column first.
    fn age_of(&mut self, now: Time, t: Option<Time>) {
        self.flag(t.is_some());
        self.span(t.map_or(Dur::ZERO, |t| now.saturating_since(t)));
    }
    /// A span that is `Dur::MAX` when unbounded, with its `*_bounded` column first.
    fn bounded(&mut self, d: Dur) {
        let finite = d != Dur::MAX;
        self.flag(finite);
        self.span(if finite { d } else { Dur::ZERO });
    }
    /// Leaves `n` columns at zero: an absent slot.
    fn skip(&mut self, n: usize) {
        self.at += n;
    }
    fn done(self) {
        assert_eq!(self.at, self.cols.len(), "every column written once");
    }
}

/// The record as `oal.obs/2` arrays. Total: every record, including one with extreme or
/// unbounded values, encodes to finite values in [-1, 1].
pub fn to_tensors(r: &LocalRecord) -> Tensors {
    // Every field is named: a new field is a compile error until it has a decision here.
    let LocalRecord {
        schema: _, // fixed by the layout version
        kind,
        trigger,
        now,
        due,
        own,
        job,
        attempts,
        peers: peer_views,
        forecasts,
        history: events,
        candidates: menu,
    } = r;
    let now = *now;
    // A second decision kind needs its own layout.
    match kind {
        DecisionKind::Placement => {}
    }
    let OwnState {
        mode,
        config_gen,
        workers,
        busy,
        queue_len,
        backlog,
        service,
        throttle_ppm,
        soc_ppm,
        reserve_ppm,
        temp_mk,
        hot_limit_mk,
        storage_free,
        terminals_free,
        staged_results,
        unplaced,
        lease,
        payload_mw,
        radio_mw,
    } = own;
    let JobInHand {
        alias: job_alias,
        value,
        deadline,
        input_bytes,
        result_bytes,
        work,
        held_since,
        copies_outstanding,
    } = job;

    let mut self_job = [0f32; SELF_JOB_WIDTH];
    let mut s = Row::new(&SELF_JOB_COLUMNS, &mut self_job);
    s.span(now.saturating_since(Time::ZERO));
    s.span(due.saturating_since(now));
    for t in Trigger::ALL {
        s.flag(*trigger == t);
    }
    for m in [Mode::Nominal, Mode::Limited, Mode::Safe] {
        s.flag(*mode == m);
    }
    s.count(u64::from(*config_gen));
    s.count(u64::from(*workers));
    s.count(u64::from(*busy));
    s.count(u64::from(*queue_len));
    s.bounded(*backlog);
    s.bounded(*service);
    s.ppm(*throttle_ppm);
    s.flag(soc_ppm.is_some());
    s.ppm(soc_ppm.unwrap_or(0));
    s.ppm(*reserve_ppm);
    s.flag(temp_mk.is_some());
    s.signed(temp_mk.map_or(0, |t| i64::from(*hot_limit_mk) - i64::from(t)));
    s.signed(i64::from(*hot_limit_mk));
    s.count(*storage_free);
    s.count(u64::from(*terminals_free));
    s.count(u64::from(*staged_results));
    s.count(u64::from(*unplaced));
    s.count(u64::from(*lease));
    s.count(u64::from(*payload_mw));
    s.count(u64::from(*radio_mw));
    let route = crate::estimate::route(r);
    s.flag(route.eta().is_some());
    s.flag(matches!(route, crate::estimate::Route::Peer { .. }));
    s.count(match route {
        crate::estimate::Route::Peer { hops, .. } => u64::from(hops),
        _ => 0,
    });
    s.span(route.eta().map_or(Dur::ZERO, |t| t.saturating_since(now)));
    s.count(u64::from(*value));
    s.span(deadline.saturating_since(now));
    s.count(*input_bytes);
    s.count(*result_bytes);
    s.count(*work);
    s.span(now.saturating_since(*held_since));
    s.count(u64::from(*copies_outstanding));
    for i in 0..MAX_FORECASTS {
        let Some(f) = forecasts.get(i) else {
            s.skip(FORECAST_SLOT_WIDTH);
            continue;
        };
        let ContactForecast {
            issued,
            opens,
            closes,
            rate,
        } = f;
        s.flag(true);
        s.span(opens.saturating_since(now));
        s.span(closes.saturating_since(now));
        s.span(closes.saturating_since(*opens));
        s.count(*rate);
        s.span(now.saturating_since(*issued));
    }
    for i in 0..MAX_ATTEMPTS {
        let Some(a) = attempts.get(i) else {
            s.skip(ATTEMPT_SLOT_WIDTH);
            continue;
        };
        let AttemptView {
            peer,
            sent,
            state,
            evidence_at,
            query_pending,
        } = a;
        s.flag(true);
        s.flag(peer.is_none());
        s.alias(*peer);
        s.span(now.saturating_since(*sent));
        for st in [
            AttemptState::Unknown,
            AttemptState::Confirmed,
            AttemptState::Denied,
            AttemptState::Completed,
        ] {
            s.flag(*state == st);
        }
        s.age_of(now, *evidence_at);
        s.flag(*query_pending);
    }
    s.done();

    let mut peers = [[0f32; PEER_WIDTH]; MAX_PEERS];
    for p in peer_views {
        let PeerView {
            alias: peer_alias,
            link,
            rate_out,
            rate_in,
            delay,
            out_queue_bytes,
            inflight,
            pending,
            pending_bytes,
            advert,
            last_heard,
        } = p;
        // The row index is the alias; `validate` keeps aliases inside the record.
        let Some(out) = peers.get_mut(peer_alias.0 as usize) else {
            continue;
        };
        let mut w = Row::new(&PEER_COLUMNS, out);
        w.flag(true);
        for l in [LinkState::Down, LinkState::Acquiring, LinkState::Up] {
            w.flag(*link == l);
        }
        w.count(*rate_out);
        w.count(*rate_in);
        w.span(*delay);
        w.count(*out_queue_bytes);
        w.count(u64::from(*inflight));
        w.count(u64::from(*pending));
        w.count(*pending_bytes);
        w.age_of(now, *last_heard);
        match advert {
            None => w.skip(PEER_WIDTH - PEER_ADVERT_FROM),
            Some(a) => {
                let Advert {
                    sampled,
                    received,
                    workers,
                    spare_slots,
                    queue,
                    reserved,
                    backlog,
                    service,
                    ground_eta,
                    ground_hops,
                } = a;
                w.flag(true);
                w.span(now.saturating_since(*sampled));
                w.span(now.saturating_since(*received));
                w.count(u64::from(*workers));
                w.count(u64::from(*spare_slots));
                w.count(u64::from(*queue));
                w.count(u64::from(*reserved));
                w.bounded(*backlog);
                w.bounded(*service);
                w.time_from(now, *ground_eta);
                w.count(u64::from(*ground_hops));
            }
        }
        w.done();
    }

    let mut history = [[0f32; HISTORY_WIDTH]; MAX_HISTORY];
    let shown = &events[events.len().saturating_sub(MAX_HISTORY)..];
    let pad = MAX_HISTORY - shown.len();
    for (i, e) in shown.iter().enumerate() {
        let LocalEvent {
            at,
            kind,
            peer,
            job,
        } = e;
        let mut w = Row::new(&HISTORY_COLUMNS, &mut history[pad + i]);
        w.flag(true);
        w.span(now.saturating_since(*at));
        for k in LocalEventKind::ALL {
            w.flag(*kind == k);
        }
        w.flag(peer.is_some());
        w.alias(*peer);
        w.flag(job.is_some());
        w.flag(*job == Some(*job_alias));
        w.done();
    }

    let mut candidates = [[0f32; CANDIDATE_WIDTH]; MAX_CANDIDATES];
    let mut valid = [false; MAX_CANDIDATES];
    for (i, c) in menu.iter().take(MAX_CANDIDATES).enumerate() {
        // `id` equals the row index; `validate` enforces it.
        let Candidate {
            id: _,
            action,
            estimate,
        } = c;
        let Estimate {
            finish,
            staged,
            slack,
            info_age,
            energy_uj,
            displaces_local,
        } = estimate;
        valid[i] = true;
        let mut w = Row::new(&CANDIDATE_COLUMNS, &mut candidates[i]);
        let (duplicate, procedure) = match *action {
            Action::Offer { duplicate, .. } => (duplicate, None),
            Action::Procedure(n) => (false, Some(n)),
            Action::RunLocal | Action::Query { .. } | Action::Defer => (false, None),
        };
        w.flag(*action == Action::RunLocal);
        w.flag(matches!(action, Action::Offer { .. }));
        w.flag(matches!(action, Action::Query { .. }));
        w.flag(*action == Action::Defer);
        w.flag(procedure.is_some());
        w.alias(action.peer());
        w.flag(duplicate);
        w.count(procedure.map_or(0, u64::from));
        w.time_from(now, *finish);
        w.time_from(now, *staged);
        w.flag(slack.is_some());
        w.span(slack.unwrap_or(Dur::ZERO));
        w.flag(info_age.is_some());
        w.span(info_age.unwrap_or(Dur::ZERO));
        w.count(*energy_uj);
        w.flag(*displaces_local);
        w.done();
    }

    Tensors {
        self_job,
        peers,
        history,
        candidates,
        valid,
    }
}

/// The tensors as compact JSON, one object with the four model-input blocks and `valid`. Each
/// `f32` is written in its shortest form that reads back to the same `f32`.
pub fn tensors_json(t: &Tensors) -> String {
    let mut s = serde_json::to_string(t).expect("tensors serialize");
    s.push('\n');
    s
}

impl Tensors {
    /// True when every value is finite.
    pub fn all_finite(&self) -> bool {
        self.values().all(|v| v.is_finite())
    }

    /// Largest absolute value in any array. At most 1 for every record.
    pub fn max_abs(&self) -> f32 {
        self.values().fold(0f32, |m, v| m.max(v.abs()))
    }

    fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.self_job
            .iter()
            .chain(self.peers.iter().flatten())
            .chain(self.history.iter().flatten())
            .chain(self.candidates.iter().flatten())
            .copied()
    }

    /// The value of a named column in row `row` (0 for `self_job`), for inspection and tests.
    pub fn get(&self, block: &str, row: usize, column: &str) -> Option<f32> {
        let find = |cols: &[Column]| cols.iter().position(|c| c.name == column);
        match block {
            "self_job" if row == 0 => Some(self.self_job[find(&SELF_JOB_COLUMNS)?]),
            "peers" => Some(self.peers.get(row)?[find(&PEER_COLUMNS)?]),
            "history" => Some(self.history.get(row)?[find(&HISTORY_COLUMNS)?]),
            "candidates" => Some(self.candidates.get(row)?[find(&CANDIDATE_COLUMNS)?]),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::sample_record;

    #[test]
    fn shapes_names_and_finiteness() {
        let r = sample_record();
        let t = to_tensors(&r);
        assert!(t.all_finite());
        assert!(t.max_abs() <= 1.0);
        assert_eq!(
            feature_names().len(),
            SELF_JOB_WIDTH + PEER_WIDTH + HISTORY_WIDTH + CANDIDATE_WIDTH
        );
        assert_eq!(
            t.valid,
            [true, true, true, true, false, false, false, false]
        );
        // Two peers present, two padding rows.
        assert_eq!(t.get("peers", 0, "present"), Some(1.0));
        assert_eq!(t.peers[2], [0.0; PEER_WIDTH]);
        // Three history events, padded at the front so the newest is the last row.
        assert_eq!(t.history[4][0], 0.0);
        assert_eq!(t.history[7][0], 1.0);
        assert!(schema_digest().starts_with("oal.obs/2:"));
        assert_eq!(schema_digest(), schema_digest());
    }

    #[test]
    fn the_advert_columns_end_the_peer_row() {
        assert_eq!(PEER_COLUMNS[PEER_ADVERT_FROM].name, "advert_present");
        let mut r = sample_record();
        r.peers[0].advert = None;
        let t = to_tensors(&r);
        assert!(t.peers[0][PEER_ADVERT_FROM..].iter().all(|v| *v == 0.0));
        assert_eq!(t.get("peers", 0, "heard_present"), Some(1.0));
    }

    #[test]
    fn column_names_are_unique_within_each_block() {
        for (name, _, cols) in blocks() {
            let mut names: Vec<_> = cols.iter().map(|c| c.name).collect();
            names.sort_unstable();
            let before = names.len();
            names.dedup();
            assert_eq!(names.len(), before, "{name}");
        }
    }

    #[test]
    fn one_hot_names_follow_the_record_enums() {
        let snake = |v: serde_json::Value| v.as_str().unwrap().to_string();
        for t in Trigger::ALL {
            let name = format!("trigger_{}", snake(serde_json::to_value(t).unwrap()));
            assert!(SELF_JOB_COLUMNS.iter().any(|c| c.name == name), "{name}");
        }
        for (i, k) in LocalEventKind::ALL.iter().enumerate() {
            let name = format!("kind_{}", snake(serde_json::to_value(k).unwrap()));
            assert_eq!(HISTORY_KINDS[i].name, name);
        }
    }

    #[test]
    fn slack_absent_and_slack_zero_encode_differently() {
        // "Undeliverable" and "exactly on time" must not collide.
        let mut a = sample_record();
        a.candidates[0].estimate.slack = Some(Dur::ZERO);
        let mut b = a.clone();
        b.candidates[0].estimate.slack = None;
        let (ta, tb) = (to_tensors(&a), to_tensors(&b));
        assert_eq!(ta.get("candidates", 0, "slack_present"), Some(1.0));
        assert_eq!(tb.get("candidates", 0, "slack_present"), Some(0.0));
        assert_ne!(ta, tb);
        // The same holds for every optional estimate.
        let mut c = sample_record();
        c.candidates[1].estimate.finish = Some(c.now);
        c.candidates[1].estimate.staged = Some(c.now);
        c.candidates[1].estimate.info_age = Some(Dur::ZERO);
        let mut d = c.clone();
        d.candidates[1].estimate.finish = None;
        d.candidates[1].estimate.staged = None;
        d.candidates[1].estimate.info_age = None;
        let (tc, td) = (to_tensors(&c), to_tensors(&d));
        for col in ["finish_present", "staged_present", "info_age_present"] {
            assert_eq!(tc.get("candidates", 1, col), Some(1.0), "{col}");
            assert_eq!(td.get("candidates", 1, col), Some(0.0), "{col}");
        }
    }

    #[test]
    fn every_value_is_bounded_on_long_horizons() {
        // Two days in: the clock column is squashed, not hours since the epoch.
        let mut r = sample_record();
        let shift = Dur::secs(48 * 3600);
        r.now = r.now.saturating_add(shift);
        r.due = r.now;
        r.job.deadline = r.job.deadline.saturating_add(shift);
        for f in &mut r.forecasts {
            f.opens = f.opens.saturating_add(shift);
            f.closes = f.closes.saturating_add(shift);
        }
        r.candidates = crate::estimate::placement_menu(&r).0;
        let t = to_tensors(&r);
        assert!(t.all_finite());
        assert!(t.max_abs() <= 1.0, "max_abs {}", t.max_abs());
        let clock = t.get("self_job", 0, "clock").unwrap();
        assert!(clock > 0.97 && clock < 1.0, "{clock}");
    }

    #[test]
    fn extreme_records_encode_to_finite_values_in_range() {
        let times = [
            Time(i64::MIN),
            Time(-1),
            Time::ZERO,
            Time(i64::MAX - 1),
            Time::MAX,
        ];
        let spans = [Dur(i64::MIN), Dur::ZERO, Dur(i64::MAX - 1), Dur::MAX];
        for &now in &times {
            for &d in &spans {
                for full in [false, true] {
                    let mut r = sample_record();
                    r.now = now;
                    r.due = Time(d.0);
                    r.own.backlog = d;
                    r.own.service = d;
                    r.own.soc_ppm = Some(u32::MAX);
                    r.own.temp_mk = Some(i32::MIN);
                    r.own.hot_limit_mk = i32::MAX;
                    r.own.storage_free = u64::MAX;
                    r.own.throttle_ppm = u32::MAX;
                    r.own.payload_mw = u32::MAX;
                    r.job.input_bytes = u64::MAX;
                    r.job.work = u64::MAX;
                    r.job.deadline = Time(i64::MIN);
                    r.job.held_since = Time::MAX;
                    for p in &mut r.peers {
                        p.out_queue_bytes = u64::MAX;
                        p.pending_bytes = u64::MAX;
                        p.rate_out = u64::MAX;
                        p.delay = d;
                        p.last_heard = Some(Time(i64::MIN));
                        let a = p.advert.as_mut().unwrap();
                        a.sampled = Time::MAX;
                        a.backlog = d;
                        a.service = d;
                        a.ground_eta = Some(Time(i64::MIN));
                    }
                    r.forecasts[0].opens = Time(i64::MIN);
                    r.forecasts[0].closes = Time::MAX;
                    r.forecasts[0].rate = u64::MAX;
                    if full {
                        // Every slot and row filled to its bound.
                        for i in r.peers.len()..MAX_PEERS {
                            let mut p = r.peers[0].clone();
                            p.alias = PeerAlias(i as u8);
                            r.peers.push(p);
                        }
                        r.forecasts.push(r.forecasts[0].clone());
                        for i in 0..MAX_ATTEMPTS {
                            r.attempts.push(AttemptView {
                                peer: i.checked_sub(1).map(|a| PeerAlias(a as u8)),
                                sent: Time(i64::MIN),
                                state: AttemptState::Unknown,
                                evidence_at: Some(Time::MAX),
                                query_pending: true,
                            });
                        }
                        while r.history.len() < MAX_HISTORY {
                            let e = r.history[1].clone();
                            r.history.push(e);
                        }
                        r.candidates = crate::estimate::placement_menu(&r).0;
                        while r.candidates.len() < MAX_CANDIDATES {
                            let id = r.candidates.len() as u8;
                            r.candidates.push(Candidate {
                                id,
                                action: Action::Procedure(u16::MAX),
                                estimate: Estimate {
                                    finish: Some(Time(i64::MIN)),
                                    staged: Some(Time::MAX),
                                    slack: Some(Dur(i64::MIN)),
                                    info_age: Some(Dur::MAX),
                                    energy_uj: u64::MAX,
                                    displaces_local: true,
                                },
                            });
                        }
                    } else {
                        r.peers.clear();
                        r.forecasts.clear();
                        r.history.clear();
                        r.candidates.clear();
                    }
                    let t = to_tensors(&r);
                    assert!(t.all_finite(), "{now:?} {d:?} {full}");
                    assert!(t.max_abs() <= 1.0, "{now:?} {d:?} {full}: {}", t.max_abs());
                    if full {
                        assert_eq!(t.valid, [true; MAX_CANDIDATES]);
                        assert!(t.peers.iter().all(|row| row[0] == 1.0));
                        assert!(t.history.iter().all(|row| row[0] == 1.0));
                    }
                }
            }
        }
    }

    #[test]
    fn a_paused_worker_is_marked_unbounded_not_slow() {
        // A paused worker and one that needs 160 minutes are different facts.
        let mut slow = sample_record();
        slow.own.service = Dur::mins(160);
        let mut paused = sample_record();
        paused.own.service = Dur::MAX;
        let (ts, tp) = (to_tensors(&slow), to_tensors(&paused));
        assert_eq!(ts.get("self_job", 0, "service_bounded"), Some(1.0));
        assert_eq!(tp.get("self_job", 0, "service_bounded"), Some(0.0));
        assert_eq!(tp.get("self_job", 0, "service"), Some(0.0));
        let mut peer = sample_record();
        peer.peers[1].advert.as_mut().unwrap().backlog = Dur::MAX;
        let t = to_tensors(&peer);
        assert_eq!(t.get("peers", 1, "backlog_bounded"), Some(0.0));
        assert_eq!(t.get("peers", 0, "backlog_bounded"), Some(1.0));
    }
}
