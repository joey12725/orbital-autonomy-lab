//! The `oal.obs/1` batch layout: block shapes, column names, and the one fill from records into
//! flat row-major buffers.
//!
//! Every dimension comes from the contract's tensor constants, so a wider layout in
//! `oal-contract` changes these buffers without an edit here.

use oal_contract::record::{MAX_CANDIDATES, MAX_HISTORY, MAX_PEERS};
use oal_contract::tensor::{CANDIDATE_WIDTH, HISTORY_WIDTH, PEER_WIDTH, SELF_JOB_WIDTH};
use oal_contract::{to_tensors, DecisionRequest};

/// Columns of `keys`: episode slot, node asset ID, node-local decision sequence.
pub const KEY_WIDTH: usize = 3;
/// Floats per row of `self_job`.
pub const SELF_LEN: usize = SELF_JOB_WIDTH;
/// Floats per row of `peers`.
pub const PEERS_LEN: usize = MAX_PEERS * PEER_WIDTH;
/// Floats per row of `history`.
pub const HISTORY_LEN: usize = MAX_HISTORY * HISTORY_WIDTH;
/// Floats per row of `candidates`.
pub const CANDIDATES_LEN: usize = MAX_CANDIDATES * CANDIDATE_WIDTH;
/// Flags per row of `valid`.
pub const VALID_LEN: usize = MAX_CANDIDATES;

/// Block name and shape of one row, without the batch axis, in layout order.
pub fn shapes() -> Vec<(&'static str, Vec<usize>)> {
    vec![
        ("keys", vec![KEY_WIDTH]),
        ("self_job", vec![SELF_JOB_WIDTH]),
        ("peers", vec![MAX_PEERS, PEER_WIDTH]),
        ("history", vec![MAX_HISTORY, HISTORY_WIDTH]),
        ("candidates", vec![MAX_CANDIDATES, CANDIDATE_WIDTH]),
        ("valid", vec![MAX_CANDIDATES]),
    ]
}

/// Column names per float block, in layout order, from the contract's flat `array.column` list.
pub fn feature_names() -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for name in oal_contract::feature_names() {
        let (block, col) = name.split_once('.').unwrap_or(("", name.as_str()));
        match out.last_mut() {
            Some((b, cols)) if b == block => cols.push(col.to_string()),
            _ => out.push((block.to_string(), vec![col.to_string()])),
        }
    }
    out
}

/// Eligible menu entries of a request: indices `0..valid_count`.
pub fn valid_count(r: &DecisionRequest) -> usize {
    r.record.candidates.len().min(MAX_CANDIDATES)
}

/// Rows of one decision batch in flat row-major buffers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub rows: usize,
    pub keys: Vec<u64>,
    pub self_job: Vec<f32>,
    pub peers: Vec<f32>,
    pub history: Vec<f32>,
    pub candidates: Vec<f32>,
    pub valid: Vec<bool>,
    /// Node-local observation time of each row, microseconds. Harness metadata, not model input.
    pub time_us: Vec<i64>,
}

/// One episode's share of the batch buffers.
pub(crate) struct RowsOut<'a> {
    pub keys: &'a mut [u64],
    pub self_job: &'a mut [f32],
    pub peers: &'a mut [f32],
    pub history: &'a mut [f32],
    pub candidates: &'a mut [f32],
    pub valid: &'a mut [bool],
    pub time_us: &'a mut [i64],
}

fn split<'a, T>(mut buf: &'a mut [T], counts: &[usize], width: usize) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(counts.len());
    for &n in counts {
        let (head, tail) = std::mem::take(&mut buf).split_at_mut(n * width);
        out.push(head);
        buf = tail;
    }
    out
}

impl Batch {
    /// Zeroed buffers for `rows` rows.
    pub(crate) fn zeroed(rows: usize) -> Batch {
        Batch {
            rows,
            keys: vec![0; rows * KEY_WIDTH],
            self_job: vec![0.0; rows * SELF_LEN],
            peers: vec![0.0; rows * PEERS_LEN],
            history: vec![0.0; rows * HISTORY_LEN],
            candidates: vec![0.0; rows * CANDIDATES_LEN],
            valid: vec![false; rows * VALID_LEN],
            time_us: vec![0; rows],
        }
    }

    /// Disjoint per-episode views, `counts[i]` rows each, in order.
    pub(crate) fn split_by(&mut self, counts: &[usize]) -> Vec<RowsOut<'_>> {
        let keys = split(&mut self.keys, counts, KEY_WIDTH);
        let s = split(&mut self.self_job, counts, SELF_LEN);
        let p = split(&mut self.peers, counts, PEERS_LEN);
        let h = split(&mut self.history, counts, HISTORY_LEN);
        let c = split(&mut self.candidates, counts, CANDIDATES_LEN);
        let v = split(&mut self.valid, counts, VALID_LEN);
        let t = split(&mut self.time_us, counts, 1);
        keys.into_iter()
            .zip(s)
            .zip(p)
            .zip(h)
            .zip(c)
            .zip(v)
            .zip(t)
            .map(
                |((((((keys, self_job), peers), history), candidates), valid), time_us)| RowsOut {
                    keys,
                    self_job,
                    peers,
                    history,
                    candidates,
                    valid,
                    time_us,
                },
            )
            .collect()
    }
}

impl RowsOut<'_> {
    /// Writes row `j` from one request: `to_tensors` straight into the buffers.
    pub(crate) fn fill(&mut self, j: usize, slot: usize, r: &DecisionRequest) {
        let t = to_tensors(&r.record);
        self.keys[j * KEY_WIDTH..(j + 1) * KEY_WIDTH].copy_from_slice(&[
            slot as u64,
            r.key.node.0 as u64,
            r.key.seq as u64,
        ]);
        self.self_job[j * SELF_LEN..(j + 1) * SELF_LEN].copy_from_slice(&t.self_job);
        self.peers[j * PEERS_LEN..(j + 1) * PEERS_LEN].copy_from_slice(t.peers.as_flattened());
        self.history[j * HISTORY_LEN..(j + 1) * HISTORY_LEN]
            .copy_from_slice(t.history.as_flattened());
        self.candidates[j * CANDIDATES_LEN..(j + 1) * CANDIDATES_LEN]
            .copy_from_slice(t.candidates.as_flattened());
        self.valid[j * VALID_LEN..(j + 1) * VALID_LEN].copy_from_slice(&t.valid);
        self.time_us[j] = r.record.now.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_contract_layout() {
        let names = feature_names();
        let blocks: Vec<&str> = names.iter().map(|(b, _)| b.as_str()).collect();
        assert_eq!(blocks, ["self_job", "peers", "history", "candidates"]);
        let width = |b: &str| shapes().into_iter().find(|(n, _)| *n == b).unwrap().1;
        for (b, cols) in &names {
            assert_eq!(cols.len(), *width(b).last().unwrap(), "{b}");
        }
        assert!(names[2].1.iter().any(|c| c == "present"));
    }

    #[test]
    fn split_covers_the_buffer_in_order() {
        let mut b = Batch::zeroed(5);
        let outs = b.split_by(&[2, 0, 3]);
        assert_eq!(
            outs.iter().map(|o| o.time_us.len()).collect::<Vec<_>>(),
            [2, 0, 3]
        );
        assert_eq!(outs[2].self_job.len(), 3 * SELF_LEN);
        assert_eq!(outs[0].valid.len(), 2 * VALID_LEN);
    }
}
