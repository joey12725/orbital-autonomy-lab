//! The perspective fold: rebuild one node's decision records from its own stream.
//!
//! A local decision record is `build_record(knowledge, sensors, ...)`. The knowledge half is
//! the node's provisioned store with its own observations folded in by
//! [`Knowledge::observe`]; the sensor half is the node's reading of its own compute, storage,
//! terminals and transmit queues at that instant. [`fold_node`] starts from `provision.json`,
//! folds only the observations whose `node` is this node, takes the sensor half from the
//! exported record ([`sensors_of`]), and calls the engine's own record builder. If the bytes
//! match the record the policy received, that record held nothing outside the node's own
//! observation stream and its own sensing: the perspective filter is the information boundary.

use super::Trace;
use oal_contract::{canonical_bytes, AssetId, DecisionKey, LocalRecord};
use oal_core::knowledge::Knowledge;
use oal_core::record::{build_record, LocalSensors, PeerLocal};
use oal_core::JobId;

/// The result of rebuilding one decision record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldCheck {
    pub key: DecisionKey,
    /// Observations of this node folded before the decision was raised.
    pub folded: usize,
    /// The rebuilt record's canonical bytes equal the exported record's.
    pub matches: bool,
}

/// The sensor half of a record: every field `build_record` copies from [`LocalSensors`].
pub fn sensors_of(r: &LocalRecord) -> LocalSensors {
    let o = &r.own;
    LocalSensors {
        mode: o.mode,
        config_gen: o.config_gen,
        workers: o.workers,
        busy: o.busy,
        queue_len: o.queue_len,
        backlog: o.backlog,
        service: o.service,
        throttle_ppm: o.throttle_ppm,
        soc_ppm: o.soc_ppm,
        reserve_ppm: o.reserve_ppm,
        temp_mk: o.temp_mk,
        hot_limit_mk: o.hot_limit_mk,
        storage_free: o.storage_free,
        terminals_free: o.terminals_free,
        staged_results: o.staged_results,
        unplaced: o.unplaced,
        lease: o.lease,
        payload_mw: o.payload_mw,
        radio_mw: o.radio_mw,
        held_since: r.job.held_since,
        copies_outstanding: r.job.copies_outstanding,
        peers: r
            .peers
            .iter()
            .map(|p| PeerLocal {
                out_queue_bytes: p.out_queue_bytes,
                inflight: p.inflight,
                pending: p.pending,
                pending_bytes: p.pending_bytes,
            })
            .collect(),
    }
}

/// Rebuilds every decision record of `node` from its provisioned knowledge and its own
/// observations, in decision order.
pub fn fold_node(t: &Trace, node: AssetId) -> Result<Vec<FoldCheck>, String> {
    let mut know: Knowledge = t
        .provision
        .iter()
        .find(|p| p.node == node)
        .map(|p| p.knowledge.clone())
        .ok_or_else(|| format!("no provisioned knowledge for node {node}"))?;
    let mut stream = t.observations.iter().filter(|o| o.node == node).peekable();
    let mut decisions: Vec<_> = t.decisions.iter().filter(|d| d.key.node == node).collect();
    decisions.sort_by_key(|d| d.raised_record);
    let mut folded = 0;
    let mut out = Vec::with_capacity(decisions.len());
    for d in decisions {
        let raised = d
            .raised_record
            .ok_or_else(|| format!("decision {}/{} has no raised record", node, d.key.seq))?;
        while let Some(o) = stream.next_if(|o| o.after <= raised) {
            know.observe(o.at, o.obs.clone());
            folded += 1;
        }
        let job = d
            .job
            .ok_or_else(|| format!("decision {}/{} has no job", node, d.key.seq))?;
        let r = &d.record;
        let rebuilt = build_record(&know, &sensors_of(r), JobId(job), r.trigger, r.now, r.due);
        let matches =
            rebuilt.is_some_and(|(x, _)| canonical_bytes(&x) == canonical_bytes(r) && x == *r);
        out.push(FoldCheck {
            key: d.key,
            folded,
            matches,
        });
    }
    Ok(out)
}
