//! Canonical bytes of a record: a fixed little-endian layout in declaration order.
//!
//! Integers are fixed width. An `Option` is a tag byte (0 or 1) and the value. A sequence is a
//! `u16` length and its items. An enum is a `u8` code, then its fields. The layout begins with
//! the magic `OALR` and the schema number. Two records are equal exactly when their canonical
//! bytes are equal, so the bytes serve for byte-identity tests and hashing. Every struct is
//! destructured with every field named, so a field added to the record is a compile error here
//! until it has a place in the layout.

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
        } = self;
        mode.canon(out);
        config_gen.canon(out);
        workers.canon(out);
        busy.canon(out);
        queue_len.canon(out);
        backlog.canon(out);
        service.canon(out);
        throttle_ppm.canon(out);
        soc_ppm.canon(out);
        reserve_ppm.canon(out);
        temp_mk.canon(out);
        hot_limit_mk.canon(out);
        storage_free.canon(out);
        terminals_free.canon(out);
        staged_results.canon(out);
        unplaced.canon(out);
        lease.canon(out);
        payload_mw.canon(out);
        radio_mw.canon(out);
    }
}

impl Canon for JobInHand {
    fn canon(&self, out: &mut Vec<u8>) {
        let JobInHand {
            alias,
            value,
            deadline,
            input_bytes,
            result_bytes,
            work,
            held_since,
            copies_outstanding,
        } = self;
        alias.canon(out);
        value.canon(out);
        deadline.canon(out);
        input_bytes.canon(out);
        result_bytes.canon(out);
        work.canon(out);
        held_since.canon(out);
        copies_outstanding.canon(out);
    }
}

impl Canon for AttemptView {
    fn canon(&self, out: &mut Vec<u8>) {
        let AttemptView {
            peer,
            sent,
            state,
            evidence_at,
            query_pending,
        } = self;
        peer.canon(out);
        sent.canon(out);
        state.canon(out);
        evidence_at.canon(out);
        query_pending.canon(out);
    }
}

impl Canon for Advert {
    fn canon(&self, out: &mut Vec<u8>) {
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
        } = self;
        sampled.canon(out);
        received.canon(out);
        workers.canon(out);
        spare_slots.canon(out);
        queue.canon(out);
        reserved.canon(out);
        backlog.canon(out);
        service.canon(out);
        ground_eta.canon(out);
        ground_hops.canon(out);
    }
}

impl Canon for PeerView {
    fn canon(&self, out: &mut Vec<u8>) {
        let PeerView {
            alias,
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
        } = self;
        alias.canon(out);
        link.canon(out);
        rate_out.canon(out);
        rate_in.canon(out);
        delay.canon(out);
        out_queue_bytes.canon(out);
        inflight.canon(out);
        pending.canon(out);
        pending_bytes.canon(out);
        advert.canon(out);
        last_heard.canon(out);
    }
}

impl Canon for ContactForecast {
    fn canon(&self, out: &mut Vec<u8>) {
        let ContactForecast {
            issued,
            opens,
            closes,
            rate,
        } = self;
        issued.canon(out);
        opens.canon(out);
        closes.canon(out);
        rate.canon(out);
    }
}

impl Canon for LocalEvent {
    fn canon(&self, out: &mut Vec<u8>) {
        let LocalEvent {
            at,
            kind,
            peer,
            job,
        } = self;
        at.canon(out);
        kind.canon(out);
        peer.canon(out);
        job.canon(out);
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
        let Estimate {
            finish,
            staged,
            slack,
            info_age,
            energy_uj,
            displaces_local,
        } = self;
        finish.canon(out);
        staged.canon(out);
        slack.canon(out);
        info_age.canon(out);
        energy_uj.canon(out);
        displaces_local.canon(out);
    }
}

impl Canon for Candidate {
    fn canon(&self, out: &mut Vec<u8>) {
        let Candidate {
            id,
            action,
            estimate,
        } = self;
        id.canon(out);
        action.canon(out);
        estimate.canon(out);
    }
}

impl Canon for LocalRecord {
    fn canon(&self, out: &mut Vec<u8>) {
        let LocalRecord {
            schema,
            kind,
            trigger,
            now,
            due,
            own,
            job,
            attempts,
            peers,
            forecasts,
            history,
            candidates,
        } = self;
        schema.canon(out);
        kind.canon(out);
        trigger.canon(out);
        now.canon(out);
        due.canon(out);
        own.canon(out);
        job.canon(out);
        attempts.canon(out);
        peers.canon(out);
        forecasts.canon(out);
        history.canon(out);
        candidates.canon(out);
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
