//! A hand-built record for tests in this crate and in policy crates.
//!
//! The record is node E of the 24-job fixture just after it started its first job: busy until
//! 95 s, two idle peers advertising two free slots and 60 s per job, and a return contact
//! forecast for 600 s to 630 s.

use crate::decision::{Action, Choice};
use crate::estimate::placement_menu;
use crate::ids::{JobAlias, PeerAlias};
use crate::record::*;
use crate::time::{Dur, Time};

/// The fixture record described in the module documentation, with its menu filled in.
pub fn sample_record() -> LocalRecord {
    let advert = Advert {
        sampled: Time::ZERO,
        received: Time::ZERO,
        workers: 1,
        spare_slots: 2,
        queue: 0,
        reserved: 0,
        backlog: Dur::ZERO,
        service: Dur::secs(60),
        ground_eta: None,
        ground_hops: 0,
    };
    let peer = |a: u8| PeerView {
        alias: PeerAlias(a),
        link: LinkState::Up,
        rate_out: 1_000_000,
        rate_in: 1_000_000,
        delay: Dur::ZERO,
        out_queue_bytes: 0,
        inflight: 0,
        pending: 0,
        pending_bytes: 0,
        advert: Some(advert.clone()),
        last_heard: Some(Time::ZERO),
    };
    let mut r = LocalRecord {
        schema: RECORD_SCHEMA,
        kind: DecisionKind::Placement,
        trigger: Trigger::Continue,
        now: Time::ZERO,
        due: Time::ZERO,
        own: OwnState {
            mode: Mode::Nominal,
            config_gen: 0,
            workers: 1,
            busy: 1,
            queue_len: 0,
            backlog: Dur::secs(95),
            service: Dur::secs(95),
            throttle_ppm: PPM,
            soc_ppm: None,
            reserve_ppm: 200_000,
            temp_mk: None,
            hot_limit_mk: 358_150,
            storage_free: 1_000_000_000,
            terminals_free: 0,
            staged_results: 0,
            unplaced: 23,
            lease: 2,
            payload_mw: 120_000,
            radio_mw: 10_000,
        },
        job: JobInHand {
            alias: JobAlias(1),
            value: 1,
            deadline: Time::secs(630),
            input_bytes: 5_000_000,
            result_bytes: 1_000_000,
            work: REFERENCE_JOB_WORK,
            held_since: Time::ZERO,
            copies_outstanding: 0,
        },
        attempts: vec![],
        peers: vec![peer(0), peer(1)],
        forecasts: vec![ContactForecast {
            issued: Time::ZERO,
            opens: Time::secs(600),
            closes: Time::secs(630),
            rate: 1_000_000,
        }],
        history: vec![
            LocalEvent {
                at: Time::ZERO,
                kind: LocalEventKind::Released,
                peer: None,
                job: Some(JobAlias(0)),
            },
            LocalEvent {
                at: Time::ZERO,
                kind: LocalEventKind::Advert,
                peer: Some(PeerAlias(0)),
                job: None,
            },
            LocalEvent {
                at: Time::ZERO,
                kind: LocalEventKind::Started,
                peer: None,
                job: Some(JobAlias(0)),
            },
        ],
        candidates: vec![],
    };
    r.candidates = placement_menu(&r).0;
    r
}

/// The menu index of `action` in `r`, for assertions.
pub fn index_of(r: &LocalRecord, action: Action) -> Option<u8> {
    r.candidates
        .iter()
        .find(|c| c.action == action)
        .map(|c| c.id)
}

/// The action a choice selects in `r`.
pub fn chosen(r: &LocalRecord, c: Choice) -> Option<Action> {
    c.candidate
        .and_then(|i| r.candidates.get(i as usize))
        .map(|c| c.action)
}
