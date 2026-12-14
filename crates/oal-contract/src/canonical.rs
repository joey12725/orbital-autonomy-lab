//! Canonical bytes of a record: a fixed little-endian layout in declaration order.
//!
//! Integers are fixed width. An `Option` is a tag byte (0 or 1) and the value. A sequence is a
//! `u16` length and its items. An enum is a `u8` code, then its fields. The layout begins with
//! the magic `OALR` and the schema number. Two records are equal exactly when their canonical
//! bytes are equal, so the bytes serve for byte-identity tests and hashing.

use crate::decision::{Action, Candidate, Estimate};
use crate::ids::{AssetId, JobAlias, PeerAlias};
use crate::record::*;
use crate::time::{Dur, Time};

/// Something with a canonical byte encoding.
pub trait Canon {
    fn canon(&self, out: &mut Vec<u8>);
}

/// The canonical bytes of a record.
pub fn canonical_bytes(r: &LocalRecord) -> Vec<u8> {
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(b"OALR");
    r.canon(&mut out);
    out
}

macro_rules! canon_int {
    ($($t:ty),*) => {$(
        impl Canon for $t {
            fn canon(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
canon_int!(u8, u16, u32, u64, i32, i64);

impl Canon for bool {
    fn canon(&self, out: &mut Vec<u8>) {
        out.push(*self as u8);
    }
}

impl<T: Canon> Canon for Option<T> {
    fn canon(&self, out: &mut Vec<u8>) {
        match self {
            None => out.push(0),
            Some(v) => {
                out.push(1);
                v.canon(out);
            }
        }
    }
}

impl<T: Canon> Canon for Vec<T> {
    fn canon(&self, out: &mut Vec<u8>) {
        (self.len() as u16).canon(out);
        for v in self {
            v.canon(out);
        }
    }
}

impl Canon for Time {
    fn canon(&self, out: &mut Vec<u8>) {
        self.0.canon(out)
    }
}
impl Canon for Dur {
    fn canon(&self, out: &mut Vec<u8>) {
        self.0.canon(out)
    }
}
impl Canon for AssetId {
    fn canon(&self, out: &mut Vec<u8>) {
        self.0.canon(out)
    }
}
impl Canon for PeerAlias {
    fn canon(&self, out: &mut Vec<u8>) {
        self.0.canon(out)
    }
}
impl Canon for JobAlias {
    fn canon(&self, out: &mut Vec<u8>) {
        self.0.canon(out)
    }
}

macro_rules! canon_unit_enum {
    ($($t:ty),*) => {$(
        impl Canon for $t {
            fn canon(&self, out: &mut Vec<u8>) {
                out.push(*self as u8);
            }
        }
    )*};
}
canon_unit_enum!(
    DecisionKind,
    Trigger,
    Mode,
    AttemptState,
    LinkState,
    LocalEventKind
);

impl Canon for OwnState {
    fn canon(&self, out: &mut Vec<u8>) {
        self.mode.canon(out);
        self.config_gen.canon(out);
        self.workers.canon(out);
        self.busy.canon(out);
        self.queue_len.canon(out);
        self.backlog.canon(out);
        self.service.canon(out);
        self.throttle_ppm.canon(out);
        self.soc_ppm.canon(out);
        self.reserve_ppm.canon(out);
        self.temp_mk.canon(out);
        self.hot_limit_mk.canon(out);
        self.storage_free.canon(out);
        self.terminals_free.canon(out);
        self.staged_results.canon(out);
        self.unplaced.canon(out);
        self.lease.canon(out);
        self.payload_mw.canon(out);
        self.radio_mw.canon(out);
    }
}

impl Canon for JobInHand {
    fn canon(&self, out: &mut Vec<u8>) {
        self.alias.canon(out);
        self.value.canon(out);
        self.deadline.canon(out);
        self.input_bytes.canon(out);
        self.result_bytes.canon(out);
        self.work.canon(out);
        self.held_since.canon(out);
        self.copies_outstanding.canon(out);
    }
}

impl Canon for AttemptView {
    fn canon(&self, out: &mut Vec<u8>) {
        self.peer.canon(out);
        self.sent.canon(out);
        self.state.canon(out);
        self.evidence_at.canon(out);
        self.query_pending.canon(out);
    }
}

impl Canon for Advert {
    fn canon(&self, out: &mut Vec<u8>) {
        self.sampled.canon(out);
        self.received.canon(out);
        self.workers.canon(out);
        self.spare_slots.canon(out);
        self.queue.canon(out);
        self.reserved.canon(out);
        self.backlog.canon(out);
        self.service.canon(out);
        self.ground_eta.canon(out);
        self.ground_hops.canon(out);
    }
}

impl Canon for PeerView {
    fn canon(&self, out: &mut Vec<u8>) {
        self.alias.canon(out);
        self.link.canon(out);
        self.rate_out.canon(out);
        self.rate_in.canon(out);
        self.delay.canon(out);
        self.out_queue_bytes.canon(out);
        self.inflight.canon(out);
        self.pending.canon(out);
        self.pending_bytes.canon(out);
        self.advert.canon(out);
        self.last_heard.canon(out);
    }
}

impl Canon for ContactForecast {
    fn canon(&self, out: &mut Vec<u8>) {
        self.issued.canon(out);
        self.opens.canon(out);
        self.closes.canon(out);
        self.rate.canon(out);
    }
}

impl Canon for LocalEvent {
    fn canon(&self, out: &mut Vec<u8>) {
        self.at.canon(out);
        self.kind.canon(out);
        self.peer.canon(out);
        self.job.canon(out);
    }
}

impl Canon for Action {
    fn canon(&self, out: &mut Vec<u8>) {
        match *self {
            Action::RunLocal => out.push(0),
            Action::Offer { peer, duplicate } => {
                out.push(1);
                peer.canon(out);
                duplicate.canon(out);
            }
            Action::Query { peer } => {
                out.push(2);
                peer.canon(out);
            }
            Action::Defer => out.push(3),
            Action::Procedure(n) => {
                out.push(4);
                n.canon(out);
            }
        }
    }
}

impl Canon for Estimate {
    fn canon(&self, out: &mut Vec<u8>) {
        self.finish.canon(out);
        self.staged.canon(out);
        self.slack.canon(out);
        self.info_age.canon(out);
        self.energy_uj.canon(out);
        self.displaces_local.canon(out);
    }
}

impl Canon for Candidate {
    fn canon(&self, out: &mut Vec<u8>) {
        self.id.canon(out);
        self.action.canon(out);
        self.estimate.canon(out);
    }
}

impl Canon for LocalRecord {
    fn canon(&self, out: &mut Vec<u8>) {
        self.schema.canon(out);
        self.kind.canon(out);
        self.trigger.canon(out);
        self.now.canon(out);
        self.due.canon(out);
        self.own.canon(out);
        self.job.canon(out);
        self.attempts.canon(out);
        self.peers.canon(out);
        self.forecasts.canon(out);
        self.history.canon(out);
        self.candidates.canon(out);
    }
}

/// 64-bit FNV-1a. Small, portable and dependency-free; used for schema digests and as a
/// convenience fingerprint of canonical bytes. Not a cryptographic hash.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::sample_record;

    #[test]
    fn bytes_are_stable_and_distinguish_changes() {
        let r = sample_record();
        let a = canonical_bytes(&r);
        let b = canonical_bytes(&r.clone());
        assert_eq!(a, b);
        assert_eq!(&a[..4], b"OALR");
        let mut r2 = r.clone();
        r2.peers[1].advert.as_mut().unwrap().sampled = Time(1);
        assert_ne!(canonical_bytes(&r2), a);
    }

    #[test]
    fn layout_is_pinned() {
        // A change to this value means the canonical layout changed: bump RECORD_SCHEMA.
        let r = sample_record();
        let bytes = canonical_bytes(&r);
        assert_eq!(bytes.len(), 558);
        assert_eq!(format!("{:016x}", fnv1a64(&bytes)), PINNED_SAMPLE_HASH);
    }

    const PINNED_SAMPLE_HASH: &str = "dcea8badfd587c18";
}
