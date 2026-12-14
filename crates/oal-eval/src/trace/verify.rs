//! `oal trace verify`: recompute the ledger chain from the exported records.
//!
//! The chain is `head = BLAKE3(head || canonical(record))` from a zero head, the same rule the
//! ledger applies before any sink sees a record. Each exported line is decoded back into a
//! [`oal_core::Record`] and re-encoded canonically, so a lossy export fails here.

use super::{Trace, LABEL, SCHEMA};
use oal_contract::canonical_bytes;
use oal_core::{Digest, RecordKind, Subject};
use std::path::Path;

/// What verification found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub records: u64,
    pub decisions: u64,
    pub observations: u64,
    /// The recomputed chain head.
    pub chain_head: Digest,
    /// Every disagreement found; empty when the trace verifies.
    pub problems: Vec<String>,
}

impl Verified {
    pub fn ok(&self) -> bool {
        self.problems.is_empty()
    }
}

/// Reads and verifies a trace directory.
pub fn verify_dir(dir: &Path) -> Result<Verified, String> {
    Ok(verify(&Trace::read_dir(dir)?))
}

/// Recomputes the chain and checks the header, decision and observation cross-references.
pub fn verify(t: &Trace) -> Verified {
    let mut problems = Vec::new();
    let h = &t.header;
    if h.schema != SCHEMA {
        problems.push(format!("schema is `{}`, expected `{SCHEMA}`", h.schema));
    }
    if h.label != LABEL {
        problems.push(format!("label is `{}`, expected `{LABEL}`", h.label));
    }
    let mut head = Digest::default();
    for (i, r) in t.events.iter().enumerate() {
        if r.seq != i as u64 {
            problems.push(format!("line {} has seq {}", i + 1, r.seq));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&head.0);
        hasher.update(&r.canonical());
        head = Digest(*hasher.finalize().as_bytes());
    }
    if h.records != t.events.len() as u64 {
        problems.push(format!(
            "header counts {} records, events.jsonl has {}",
            h.records,
            t.events.len()
        ));
    }
    if head.to_string() != h.chain_head {
        problems.push(format!(
            "recomputed chain head {head} differs from header {}",
            h.chain_head
        ));
    }
    if h.decisions != t.decisions.len() as u64 {
        problems.push(format!(
            "header counts {} decisions, decisions.jsonl has {}",
            h.decisions,
            t.decisions.len()
        ));
    }
    if h.observations != t.observations.len() as u64 {
        problems.push(format!(
            "header counts {} observations, observations.jsonl has {}",
            h.observations,
            t.observations.len()
        ));
    }
    for d in &t.decisions {
        let k = d.key;
        let name = format!("decision {}/{}", k.node, k.seq);
        if let Err(e) = d.record.validate() {
            problems.push(format!("{name}: record out of bounds: {e}"));
        }
        let hash = blake3::hash(&canonical_bytes(&d.record))
            .to_hex()
            .to_string();
        if hash != d.record_blake3 {
            problems.push(format!(
                "{name}: record hash differs from its canonical bytes"
            ));
        }
        let raised = d.raised_record.and_then(|s| t.events.get(s as usize));
        match raised {
            Some(r)
                if r.kind == RecordKind::DecisionRaised
                    && r.actor == Some(k.node)
                    && r.time == d.raised
                    && matches!(r.subject, Subject::Decision { seq, job }
                        if seq == k.seq && Some(job.0) == d.job) => {}
            _ => problems.push(format!(
                "{name}: raised_record does not name its decision_raised record"
            )),
        }
        let applied = d.applied_record.and_then(|s| t.events.get(s as usize));
        match applied {
            Some(r)
                if r.kind == RecordKind::DecisionApplied
                    && r.actor == Some(k.node)
                    && r.time == d.applied_at
                    && r.outcome == d.outcome
                    && matches!(r.subject, Subject::Decision { seq, .. } if seq == k.seq) => {}
            _ => problems.push(format!(
                "{name}: applied_record does not name its decision_applied record"
            )),
        }
    }
    let mut last = 0;
    for (i, o) in t.observations.iter().enumerate() {
        if o.after < last || o.after > t.events.len() as u64 {
            problems.push(format!("observation {} is out of ledger order", i + 1));
        }
        last = o.after;
        if !h.nodes.iter().any(|n| n.asset == o.node) {
            problems.push(format!(
                "observation {} names unknown node {}",
                i + 1,
                o.node
            ));
        }
    }
    Verified {
        records: t.events.len() as u64,
        decisions: t.decisions.len() as u64,
        observations: t.observations.len() as u64,
        chain_head: head,
        problems,
    }
}
