//! Tensor layout `oal.obs/1`: fixed arrays per decision, finite `f32` values of order one.
//!
//! Spans are scaled by ten minutes. Counts are divided by a small typical capacity. Unbounded
//! sizes and rates use `x / (x + k)`. Times ahead use `1 / (1 + dt / 600 s)` and ages use
//! `1 / (1 + age / 60 s)`, so `0` means absent and values near `1` mean soon or fresh. Every
//! optional block also has an explicit presence column. Learners must treat columns as opaque;
//! the names are for inspection only.

use crate::canonical::fnv1a64;
use crate::decision::Action;
use crate::record::*;
use crate::time::{Dur, Time};
use serde::{Deserialize, Serialize};

/// Layout name.
pub const OBS_SCHEMA: &str = "oal.obs/1";
pub const SELF_JOB_WIDTH: usize = 32;
pub const PEER_WIDTH: usize = 12;
pub const HISTORY_WIDTH: usize = 8;
pub const CANDIDATE_WIDTH: usize = 12;

/// Columns of `self_job`.
pub const SELF_JOB_COLUMNS: [&str; SELF_JOB_WIDTH] = [
    "clock_hours",
    "due_in",
    "mode_nominal",
    "mode_limited",
    "mode_safe",
    "config_gen",
    "workers",
    "busy",
    "queue_len",
    "backlog",
    "service",
    "throttle",
    "soc_present",
    "soc",
    "reserve",
    "temp_present",
    "temp_margin",
    "storage_free",
    "terminals_free",
    "staged_results",
    "unplaced",
    "ground_eta_soon",
    "lease",
    "job_value",
    "deadline_slack",
    "input_bytes",
    "result_bytes",
    "work",
    "held_age",
    "copies_outstanding",
    "attempts_unknown",
    "attempts_denied",
];

/// Columns of each `peers` row.
pub const PEER_COLUMNS: [&str; PEER_WIDTH] = [
    "present",
    "link",
    "rate_out",
    "rate_in",
    "queued_time",
    "outstanding",
    "advert_present",
    "advert_recency",
    "spare_slots",
    "backlog",
    "service",
    "ground_eta_soon",
];

/// Columns of each `history` row.
pub const HISTORY_COLUMNS: [&str; HISTORY_WIDTH] = [
    "present",
    "recency",
    "kind_code",
    "is_compute",
    "is_negative",
    "peer",
    "is_job_in_hand",
    "has_job",
];

/// Columns of each `candidates` row.
pub const CANDIDATE_COLUMNS: [&str; CANDIDATE_WIDTH] = [
    "run_local",
    "offer",
    "query",
    "defer",
    "procedure",
    "target",
    "duplicate",
    "finish_soon",
    "staged_soon",
    "slack",
    "info_recency",
    "energy",
];

/// One decision as fixed arrays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tensors {
    pub self_job: [f32; SELF_JOB_WIDTH],
    pub peers: [[f32; PEER_WIDTH]; MAX_PEERS],
    pub history: [[f32; HISTORY_WIDTH]; MAX_HISTORY],
    pub candidates: [[f32; CANDIDATE_WIDTH]; MAX_CANDIDATES],
    pub valid: [bool; MAX_CANDIDATES],
}

/// A digest of the layout: name, shapes and every column name.
pub fn schema_digest() -> String {
    let mut text = format!(
        "{OBS_SCHEMA};self_job[{SELF_JOB_WIDTH}];peers[{MAX_PEERS}][{PEER_WIDTH}];history[{MAX_HISTORY}][{HISTORY_WIDTH}];candidates[{MAX_CANDIDATES}][{CANDIDATE_WIDTH}];valid[{MAX_CANDIDATES}]"
    );
    for c in SELF_JOB_COLUMNS
        .iter()
        .chain(&PEER_COLUMNS)
        .chain(&HISTORY_COLUMNS)
        .chain(&CANDIDATE_COLUMNS)
    {
        text.push(';');
        text.push_str(c);
    }
    format!("{OBS_SCHEMA}:{:016x}", fnv1a64(text.as_bytes()))
}

/// All column names, prefixed by array, in layout order.
pub fn feature_names() -> Vec<String> {
    let mut v = Vec::new();
    v.extend(SELF_JOB_COLUMNS.iter().map(|c| format!("self_job.{c}")));
    v.extend(PEER_COLUMNS.iter().map(|c| format!("peers.{c}")));
    v.extend(HISTORY_COLUMNS.iter().map(|c| format!("history.{c}")));
    v.extend(CANDIDATE_COLUMNS.iter().map(|c| format!("candidates.{c}")));
    v
}

const TEN_MIN: f64 = 600_000_000.0;
const ONE_MIN: f64 = 60_000_000.0;

fn span(d: Dur, clip: f64) -> f32 {
    ((d.0 as f64) / TEN_MIN).clamp(-clip, clip) as f32
}

fn soon(now: Time, t: Option<Time>) -> f32 {
    match t {
        None => 0.0,
        Some(t) => (1.0 / (1.0 + (t.saturating_since(now).0.max(0) as f64) / TEN_MIN)) as f32,
    }
}

fn recency(age: Option<Dur>) -> f32 {
    match age {
        None => 0.0,
        Some(a) => (1.0 / (1.0 + (a.0.max(0) as f64) / ONE_MIN)) as f32,
    }
}

fn sat(x: u64, k: f64) -> f32 {
    let x = x as f64;
    (x / (x + k)) as f32
}

fn frac(n: u64, d: f64) -> f32 {
    ((n as f64) / d).min(16.0) as f32
}

fn flag(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

/// The record as `oal.obs/1` arrays.
pub fn to_tensors(r: &LocalRecord) -> Tensors {
    let now = r.now;
    let o = &r.own;
    let j = &r.job;
    let mut s = [0f32; SELF_JOB_WIDTH];
    s[0] = ((now.0 as f64) / 3_600_000_000.0) as f32;
    s[1] = ((r.due.saturating_since(now).0 as f64) / ONE_MIN).clamp(-16.0, 16.0) as f32;
    s[2] = flag(o.mode == Mode::Nominal);
    s[3] = flag(o.mode == Mode::Limited);
    s[4] = flag(o.mode == Mode::Safe);
    s[5] = frac(o.config_gen as u64, 100.0);
    s[6] = frac(o.workers as u64, 4.0);
    s[7] = frac(o.busy as u64, 4.0);
    s[8] = frac(o.queue_len as u64, 16.0);
    s[9] = span(o.backlog, 16.0);
    s[10] = span(o.service, 16.0);
    s[11] = (o.throttle_ppm as f64 / PPM as f64) as f32;
    s[12] = flag(o.soc_ppm.is_some());
    s[13] = o.soc_ppm.map_or(0.0, |v| (v as f64 / PPM as f64) as f32);
    s[14] = (o.reserve_ppm as f64 / PPM as f64) as f32;
    s[15] = flag(o.temp_mk.is_some());
    s[16] = o.temp_mk.map_or(0.0, |t| {
        ((o.hot_limit_mk as f64 - t as f64) / 10_000.0).clamp(-16.0, 16.0) as f32
    });
    s[17] = sat(o.storage_free, 1e9);
    s[18] = frac(o.terminals_free as u64, 4.0);
    s[19] = frac(o.staged_results as u64, 16.0);
    s[20] = frac(o.unplaced as u64, 32.0);
    s[21] = soon(now, crate::estimate::route(r).eta());
    s[22] = frac(o.lease as u64, 4.0);
    s[23] = sat(j.value as u64, 10.0);
    s[24] = span(j.deadline.saturating_since(now), 16.0);
    s[25] = sat(j.input_bytes, 1e7);
    s[26] = sat(j.result_bytes, 1e7);
    s[27] = frac(j.work, REFERENCE_JOB_WORK as f64);
    s[28] = span(now.saturating_since(j.held_since), 16.0);
    s[29] = frac(j.copies_outstanding as u64, 4.0);
    s[30] = frac(
        r.attempts
            .iter()
            .filter(|a| a.state == AttemptState::Unknown)
            .count() as u64,
        4.0,
    );
    s[31] = frac(
        r.attempts
            .iter()
            .filter(|a| a.state == AttemptState::Denied)
            .count() as u64,
        4.0,
    );

    let mut peers = [[0f32; PEER_WIDTH]; MAX_PEERS];
    for p in &r.peers {
        let Some(row) = peers.get_mut(p.alias.0 as usize) else {
            continue;
        };
        row[0] = 1.0;
        row[1] = match p.link {
            LinkState::Up => 1.0,
            LinkState::Acquiring => 0.5,
            LinkState::Down => 0.0,
        };
        row[2] = sat(p.rate_out, 1e6);
        row[3] = sat(p.rate_in, 1e6);
        row[4] = Dur::for_bytes(p.out_queue_bytes + p.pending_bytes, p.rate_out)
            .map_or(0.0, |d| span(d, 16.0));
        row[5] = frac(p.inflight as u64 + p.pending as u64, 4.0);
        if let Some(a) = &p.advert {
            row[6] = 1.0;
            row[7] = recency(Some(now.saturating_since(a.sampled)));
            row[8] = frac(a.spare_slots as u64, 4.0);
            row[9] = span(a.backlog, 16.0);
            row[10] = span(a.service, 16.0);
            row[11] = soon(now, a.ground_eta);
        }
    }

    let mut history = [[0f32; HISTORY_WIDTH]; MAX_HISTORY];
    let pad = MAX_HISTORY.saturating_sub(r.history.len());
    for (i, e) in r.history.iter().take(MAX_HISTORY).enumerate() {
        let row = &mut history[pad + i];
        row[0] = 1.0;
        row[1] = recency(Some(now.saturating_since(e.at)));
        row[2] = e.kind.code() as f32 / LocalEventKind::COUNT as f32;
        row[3] = flag(e.kind.is_compute());
        row[4] = flag(e.kind.is_negative());
        row[5] = e
            .peer
            .map_or(0.0, |p| (p.0 as f32 + 1.0) / MAX_PEERS as f32);
        row[6] = flag(e.job == Some(j.alias));
        row[7] = flag(e.job.is_some());
    }

    let mut candidates = [[0f32; CANDIDATE_WIDTH]; MAX_CANDIDATES];
    let mut valid = [false; MAX_CANDIDATES];
    for (i, c) in r.candidates.iter().take(MAX_CANDIDATES).enumerate() {
        let row = &mut candidates[i];
        valid[i] = true;
        match c.action {
            Action::RunLocal => row[0] = 1.0,
            Action::Offer { duplicate, .. } => {
                row[1] = 1.0;
                row[6] = flag(duplicate);
            }
            Action::Query { .. } => row[2] = 1.0,
            Action::Defer => row[3] = 1.0,
            Action::Procedure(_) => row[4] = 1.0,
        }
        row[5] = c
            .action
            .peer()
            .map_or(0.0, |p| (p.0 as f32 + 1.0) / MAX_PEERS as f32);
        let e = &c.estimate;
        row[7] = soon(now, e.finish);
        row[8] = soon(now, e.staged);
        row[9] = e.slack.map_or(0.0, |d| {
            let x = d.0 as f64;
            (x / (x.abs() + TEN_MIN)) as f32
        });
        row[10] = recency(e.info_age);
        row[11] = sat(e.energy_uj, 1e9);
    }

    Tensors {
        self_job: s,
        peers,
        history,
        candidates,
        valid,
    }
}

impl Tensors {
    /// True when every value is finite.
    pub fn all_finite(&self) -> bool {
        self.self_job.iter().all(|v| v.is_finite())
            && self.peers.iter().flatten().all(|v| v.is_finite())
            && self.history.iter().flatten().all(|v| v.is_finite())
            && self.candidates.iter().flatten().all(|v| v.is_finite())
    }

    /// Largest absolute value in any array.
    pub fn max_abs(&self) -> f32 {
        self.self_job
            .iter()
            .chain(self.peers.iter().flatten())
            .chain(self.history.iter().flatten())
            .chain(self.candidates.iter().flatten())
            .fold(0f32, |m, v| m.max(v.abs()))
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
        assert!(t.max_abs() <= 16.0);
        assert_eq!(
            feature_names().len(),
            SELF_JOB_WIDTH + PEER_WIDTH + HISTORY_WIDTH + CANDIDATE_WIDTH
        );
        assert_eq!(
            t.valid,
            [true, true, true, true, false, false, false, false]
        );
        // Two peers present, two padding rows.
        assert_eq!(t.peers[0][0], 1.0);
        assert_eq!(t.peers[2], [0.0; PEER_WIDTH]);
        // Three history events, padded at the front so the newest is the last row.
        assert_eq!(t.history[4][0], 0.0);
        assert_eq!(t.history[7][0], 1.0);
        assert!(schema_digest().starts_with("oal.obs/1:"));
        assert_eq!(schema_digest(), schema_digest());
    }

    #[test]
    fn extreme_values_stay_finite() {
        let mut r = sample_record();
        r.now = Time(i64::MAX / 4);
        r.own.backlog = Dur::MAX;
        r.job.input_bytes = u64::MAX;
        r.job.deadline = Time(i64::MIN / 4);
        r.own.soc_ppm = Some(u32::MAX);
        r.own.temp_mk = Some(i32::MIN);
        let t = to_tensors(&r);
        assert!(t.all_finite());
    }
}
