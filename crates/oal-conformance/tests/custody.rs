//! Custody of results: a finished result is never lost while any route to ground exists.
//!
//! Every test checks the custody census (`Engine::check_invariants`): at every barrier each
//! finished result is received by ground, held by a node, carried on a link, or a logged
//! discard of a copy whose job's result is still in one of those places.

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Policy, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::protocol::CustodyState;
use oal_core::{
    AttemptId, Boundary, Capture, ContactWindow, Engine, Injection, InjectionEffect, JobId,
    MsgIdent, Outcome, RecordKind, Scenario, Slot, SlotDir, Subject,
};

const G: u32 = 0xF000_0000;
const P: u32 = 10;
const Q: u32 = 20;
const Z: u32 = 30;

fn run_local() -> Box<dyn Policy> {
    Box::new(FnPolicy(|r: &LocalRecord| {
        r.candidates
            .iter()
            .find(|c| c.action == Action::RunLocal)
            .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer))
            .map(|c| Choice::pick(c.id))
            .unwrap_or_else(Choice::abstain)
    }))
}

fn offer_first() -> Box<dyn Policy> {
    Box::new(FnPolicy(|r: &LocalRecord| {
        r.candidates
            .iter()
            .find(|c| matches!(c.action, Action::Offer { .. }))
            .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer))
            .map(|c| Choice::pick(c.id))
            .unwrap_or_else(Choice::abstain)
    }))
}

/// Runs to the end, checking every invariant, the custody census included, at every barrier.
fn run_checked(sc: &Scenario, seed: u64, mk: impl Fn() -> Box<dyn Policy>) -> Engine {
    let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
    loop {
        e.check_invariants().unwrap();
        match e.advance().unwrap() {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                let out: Vec<_> = reqs
                    .iter()
                    .map(|r| (r.key, mk().decide(&r.record)))
                    .collect();
                e.submit(&out).unwrap();
            }
        }
    }
    e.check_invariants().unwrap();
    assert!(e.byte_balance().holds(), "{:?}", e.byte_balance());
    e
}

fn attempt(job: u64, issuer: u32, ordinal: u16) -> AttemptId {
    AttemptId {
        job: JobId(job),
        issuer: AssetId(issuer),
        ordinal,
    }
}

fn at(e: &Engine, kind: RecordKind, actor: u32) -> Vec<Time> {
    e.ledger()
        .of_kind(kind)
        .filter(|r| r.actor == Some(AssetId(actor)))
        .map(|r| r.time)
        .collect()
}

/// Regression: the P, Q, Z case. P routes its 30 MB result to Q; while it is on the air a
/// better route via Z appears and Q switches to routing via P, so the result comes back to P
/// at 70 s. P released its copy when Q acknowledged it, so it takes custody again and sends the
/// result on via Z. Before the fix P discarded it as a duplicate after acknowledging it, and
/// the only copy was destroyed.
fn bounce(receipt_delay: Option<Dur>) -> Scenario {
    let h = Time::secs(1000);
    let mut b = Builder::new("bounce", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 10, 1, 4)
        .compute(Z, "Z", 10, 1, 4)
        .ground(G, "G", 4);
    b.link(P, Q, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(P, Z, 1_000_000, Dur::ZERO, &[(Time::secs(20), h)]);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::secs(100), h)]);
    b.link(Z, G, 1_000_000, Dur::ZERO, &[(Time::secs(50), h)]);
    b.forecast(Q, G, Time::secs(100), h, 1_000_000)
        .forecast(Z, G, Time::secs(50), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 30_000_000);
    let mut sc = b.build();
    if let Some(d) = receipt_delay {
        sc.private.injections.push(Injection {
            sender: AssetId(Q),
            ident: MsgIdent {
                kind: MsgKind::Receipt,
                to: AssetId(P),
                job: Some(JobId(1)),
                attempt: Some((AssetId(P), 1)),
                nth: 0,
                custody: None,
            },
            effect: InjectionEffect::Delay(d),
            probability_ppm: 1_000_000,
        });
    }
    sc
}

#[test]
fn a_result_routed_back_to_a_node_that_released_it_is_taken_into_custody_again() {
    let e = run_checked(&bounce(None), 7, run_local);
    let a = attempt(1, P, 1);
    assert_eq!(at(&e, RecordKind::ResultReceived, P), vec![Time::secs(70)]);
    assert!(at(&e, RecordKind::ResultDiscarded, P).is_empty());
    let fwd: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ResultForwarded)
        .map(|r| (r.time, r.actor, r.peer))
        .collect();
    assert_eq!(
        fwd,
        vec![
            (Time::secs(10), Some(AssetId(P)), Some(AssetId(Q))),
            (Time::secs(40), Some(AssetId(Q)), Some(AssetId(P))),
            (Time::secs(70), Some(AssetId(P)), Some(AssetId(Z))),
        ]
    );
    let credits: Vec<_> = e.credits().map(|c| (c.job, c.at, c.on_time)).collect();
    assert_eq!(credits, vec![(JobId(1), Time::secs(130), true)]);
    assert_eq!(e.custody().unwrap(), vec![(a, CustodyState::Ground)]);
}

/// Q's custody receipt for P's first transfer is delayed past the moment the result comes back
/// to P. P still holds its copy as sent, so the returning copy is the same result: P
/// acknowledges it, takes its own copy back to waiting and routes it via Z. The late receipt
/// names the old transfer and releases nothing.
#[test]
fn a_receipt_for_an_earlier_transfer_releases_nothing() {
    let e = run_checked(&bounce(Some(Dur::secs(100))), 7, run_local);
    assert_eq!(at(&e, RecordKind::MsgDelayed, Q), vec![Time::secs(40)]);
    // The returning copy is merged into the one P holds, and Q releases its copy on P's
    // receipt. P's copy, transmitted once already, goes out again via Z.
    assert_eq!(at(&e, RecordKind::ResultDiscarded, P), vec![Time::secs(70)]);
    assert_eq!(at(&e, RecordKind::CustodyReleased, Q), vec![Time::secs(70)]);
    let to_z: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ResultRetransmitted)
        .map(|r| (r.time, r.actor, r.peer))
        .collect();
    assert_eq!(
        to_z,
        vec![(Time::secs(70), Some(AssetId(P)), Some(AssetId(Z)))]
    );
    // P's copy is released by Z's receipt, never by Q's late one at 140 s.
    let released: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::CustodyReleased)
        .filter(|r| r.actor == Some(AssetId(P)))
        .map(|r| (r.time, r.peer))
        .collect();
    assert_eq!(released, vec![(Time::secs(100), Some(AssetId(Z)))]);
    assert_eq!(e.credits().count(), 1);
}

/// Regression: the dead-link case. P's link to Q closes at 5 s while Q's advert stays valid for
/// 600 s. P finishes at 10 s and routes over the link that is up, to Z, instead of queueing the
/// result on the dead link to Q forever.
#[test]
fn routing_skips_a_neighbour_whose_link_is_down() {
    let h = Time::secs(1000);
    let mut b = Builder::new("dead-link", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 10, 1, 4)
        .compute(Z, "Z", 10, 1, 4)
        .ground(G, "G", 4);
    b.link(P, Q, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(5))]);
    b.link(P, Z, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::secs(100), h)]);
    b.link(Z, G, 1_000_000, Dur::ZERO, &[(Time::secs(200), h)]);
    b.forecast(Q, G, Time::secs(100), h, 1_000_000)
        .forecast(Z, G, Time::secs(200), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 1_000_000);
    let e = run_checked(&b.build(), 7, run_local);
    let fwd: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ResultForwarded)
        .map(|r| (r.time, r.actor, r.peer))
        .collect();
    assert_eq!(
        fwd,
        vec![(Time::secs(10), Some(AssetId(P)), Some(AssetId(Z)))]
    );
    let credits: Vec<_> = e.credits().map(|c| (c.at, c.on_time)).collect();
    assert_eq!(credits, vec![(Time::secs(201), true)]);
}

/// A result queued behind a half-duplex slot, not yet on the air, goes back to waiting when the
/// route changes, and leaves by the new route. Nothing of it is ever sent on the old link.
#[test]
fn a_queued_result_is_pulled_back_when_the_route_changes() {
    let h = Time::secs(1000);
    let mut b = Builder::new("pull-back", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 10, 1, 4)
        .compute(Z, "Z", 10, 1, 4)
        .ground(G, "G", 4);
    b.link(P, Q, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(P, Z, 1_000_000, Dur::ZERO, &[(Time::secs(20), h)]);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::secs(100), h)]);
    b.link(Z, G, 1_000_000, Dur::ZERO, &[(Time::secs(50), h)]);
    b.forecast(Q, G, Time::secs(100), h, 1_000_000)
        .forecast(Z, G, Time::secs(50), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 1_000_000);
    let mut sc = b.build();
    // P to Q carries control from the start but bulk only from 500 s.
    let w = &mut sc.contacts.pairs[0].windows[0];
    *w = ContactWindow {
        slots: vec![
            Slot {
                from: Dur::ZERO,
                to: Dur::secs(1000),
                dir: SlotDir::Both,
                class: Some(oal_core::message::Class::Control),
            },
            Slot {
                from: Dur::secs(500),
                to: Dur::secs(1000),
                dir: SlotDir::Both,
                class: None,
            },
        ],
        ..w.clone()
    };
    let e = run_checked(&sc, 7, run_local);
    let a = attempt(1, P, 1);
    let withdrawn: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::MsgWithdrawn)
        .map(|r| (r.time, r.actor, r.peer, r.bytes, r.subject))
        .collect();
    assert_eq!(withdrawn.len(), 1);
    let (t, actor, peer, bytes, subject) = withdrawn[0];
    assert_eq!(
        (t, actor, peer, bytes),
        (Time::secs(20), Some(AssetId(P)), Some(AssetId(Q)), 0)
    );
    assert!(matches!(
        subject,
        Subject::Message { kind: MsgKind::Result, attempt: Some(x), .. } if x == a
    ));
    let fwd: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ResultForwarded)
        .filter(|r| r.actor == Some(AssetId(P)))
        .map(|r| (r.time, r.peer))
        .collect();
    assert_eq!(
        fwd,
        vec![
            (Time::secs(10), Some(AssetId(Q))),
            (Time::secs(20), Some(AssetId(Z)))
        ]
    );
    // No result byte ever left on the P-Q link.
    assert!(!e.ledger().of_kind(RecordKind::TxStarted).any(|r| {
        r.peer == Some(AssetId(Q))
            && matches!(
                r.subject,
                Subject::Message {
                    kind: MsgKind::Result,
                    ..
                }
            )
    }));
    assert_eq!(e.credits().count(), 1);
}

/// Regression: the lost-result case. D's result message to E is dropped. D keeps custody, its
/// custody timer runs out 60 s after the last byte left, and it sends the result again; E
/// stages it and ground credits it.
#[test]
fn a_lost_result_message_is_sent_again_when_its_receipt_is_overdue() {
    let (e_id, d_id) = (42u32, 999u32);
    let h = Time::secs(1000);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("lost-result", h);
    b.compute(e_id, "E", 1000, 1, 4)
        .compute(d_id, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(e_id, d_id, 1_000_000, Dur::ZERO, &all);
    b.link(e_id, G, 1_000_000, Dur::ZERO, &[(Time::secs(300), h)]);
    b.forecast(e_id, G, Time::secs(300), h, 1_000_000);
    b.job(1, e_id, Time::ZERO, Time::secs(900), 5_000_000, 1_000_000);
    let mut sc = b.build();
    sc.private.injections.push(Injection {
        sender: AssetId(d_id),
        ident: MsgIdent {
            kind: MsgKind::Result,
            to: AssetId(e_id),
            job: Some(JobId(1)),
            attempt: Some((AssetId(e_id), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    });
    let e = run_checked(&sc, 7, offer_first);
    assert_eq!(at(&e, RecordKind::MsgLost, d_id), vec![Time::secs(66)]);
    let resent: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::ResultRetransmitted)
        .map(|r| (r.time, r.actor, r.peer, r.bytes))
        .collect();
    assert_eq!(
        resent,
        vec![(
            Time::secs(126),
            Some(AssetId(d_id)),
            Some(AssetId(e_id)),
            1_000_000
        )]
    );
    // The retransmission is its own message, so its bytes are counted.
    let result_tx = e
        .ledger()
        .of_kind(RecordKind::TxFinished)
        .filter(|r| {
            r.actor == Some(AssetId(d_id))
                && matches!(
                    r.subject,
                    Subject::Message {
                        kind: MsgKind::Result,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(result_tx, 2);
    assert_eq!(
        at(&e, RecordKind::ResultReceived, e_id),
        vec![Time::secs(127)]
    );
    let credits: Vec<_> = e.credits().map(|c| (c.at, c.on_time)).collect();
    assert_eq!(credits, vec![(Time::secs(301), true)]);
}

/// A repeated result is acknowledged again and changes nothing: E's receipt for D's result is
/// dropped, D sends the result again, and E, which already holds it, acknowledges the repeat
/// and keeps one copy.
#[test]
fn a_repeated_result_is_acknowledged_idempotently() {
    let (e_id, d_id) = (42u32, 999u32);
    let h = Time::secs(1000);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("repeat", h);
    b.compute(e_id, "E", 1000, 1, 4)
        .compute(d_id, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(e_id, d_id, 1_000_000, Dur::ZERO, &all);
    b.link(e_id, G, 1_000_000, Dur::ZERO, &[(Time::secs(300), h)]);
    b.forecast(e_id, G, Time::secs(300), h, 1_000_000);
    b.job(1, e_id, Time::ZERO, Time::secs(900), 5_000_000, 1_000_000);
    let mut sc = b.build();
    // E's custody receipt for D's result. Its input receipt to D's offer is a different
    // message kind direction (D to E), so only the result receipt matches.
    sc.private.injections.push(Injection {
        sender: AssetId(e_id),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(d_id),
            job: Some(JobId(1)),
            attempt: Some((AssetId(e_id), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    });
    let e = run_checked(&sc, 7, offer_first);
    assert_eq!(
        at(&e, RecordKind::ResultRetransmitted, d_id),
        vec![Time::secs(126)]
    );
    assert_eq!(
        at(&e, RecordKind::ResultReceived, e_id),
        vec![Time::secs(66), Time::secs(127)]
    );
    assert_eq!(
        at(&e, RecordKind::ResultDiscarded, e_id),
        vec![Time::secs(127)]
    );
    assert_eq!(
        at(&e, RecordKind::CustodyReleased, d_id),
        vec![Time::secs(127)]
    );
    assert_eq!(e.credits().count(), 1);
    assert_eq!(e.duplicate_receipts(), 0);
}

/// Regression: the storage case. Relay R holds 1 MB and already has P's first result when the
/// second arrives at 21 s. R refuses custody instead of overflowing; P keeps the result and
/// offers it again after the back-off, until R has delivered the first and has room.
#[test]
fn a_node_short_of_storage_refuses_custody_and_the_sender_keeps_the_result() {
    let r_id = 0xF000_0001u32;
    let h = Time::secs(1000);
    let mut b = Builder::new("storage", h);
    b.compute(P, "P", 10, 4, 4)
        .relay(r_id, "R", 4)
        .ground(G, "G", 4);
    b.link(P, r_id, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(r_id, G, 1_000_000, Dur::ZERO, &[(Time::secs(500), h)]);
    b.forecast(r_id, G, Time::secs(500), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 1_000_000);
    b.job(2, P, Time::ZERO, Time::secs(900), 1_000_000, 1_000_000);
    let mut sc = b.build();
    sc.nodes
        .iter_mut()
        .find(|n| n.asset == AssetId(r_id))
        .unwrap()
        .storage_bytes = 1_000_000;
    let e = run_checked(&sc, 7, run_local);
    assert_eq!(e.ledger().of_kind(RecordKind::StorageOverflow).count(), 0);
    let refused = at(&e, RecordKind::CustodyRefused, r_id);
    assert_eq!(refused.first(), Some(&Time::secs(21)));
    assert!(e
        .ledger()
        .of_kind(RecordKind::CustodyRefused)
        .all(|r| r.subject == Subject::Attempt(attempt(2, P, 1)) && r.bytes == 1_000_000));
    // Every refusal before R's contact is followed by a retry after the 60 s back-off.
    assert_eq!(
        refused,
        (0..8).map(|k| Time::secs(21 + 61 * k)).collect::<Vec<_>>()
    );
    let mut credits: Vec<_> = e.credits().map(|c| (c.job, c.on_time)).collect();
    credits.sort();
    assert_eq!(credits, vec![(JobId(1), true), (JobId(2), true)]);
}

/// A small deterministic generator for the property test.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// Five satellites, every pair linked by a few random windows that flap during the first
/// 1500 s, random ground contacts with matching forecasts, and a 30 % loss on the first copy of
/// every result and receipt. From 2000 s every link and every ground contact is open.
fn flapping(seed: u64) -> Scenario {
    let mut g = Lcg(seed ^ 0x9E37_79B9_7F4A_7C15);
    let h = Time::secs(3000);
    let sats = [1u32, 2, 3, 4, 5];
    let mut b = Builder::new("flap", h);
    for s in sats {
        b.compute(s, &format!("S{s}"), 20 + g.below(60), 1, 8);
    }
    b.ground(G, "G", 8);
    let tail = (Time::secs(2000), h);
    for (i, &x) in sats.iter().enumerate() {
        for &y in &sats[i + 1..] {
            let mut w = Vec::new();
            let mut t = g.below(100) as i64;
            while t < 1500 {
                let len = 5 + g.below(200) as i64;
                w.push((Time::secs(t), Time::secs(t + len)));
                t += len + 1 + g.below(300) as i64;
            }
            w.push(tail);
            b.link(x, y, 1_000_000, Dur::secs(g.below(3) as i64), &w);
        }
    }
    for &x in &sats {
        let mut w = Vec::new();
        if g.below(2) == 0 {
            let s = 100 + g.below(1200) as i64;
            w.push((Time::secs(s), Time::secs(s + 30 + g.below(120) as i64)));
        }
        w.push(tail);
        for &(o, c) in &w {
            b.forecast(x, G, o, c, 1_000_000);
        }
        b.link(x, G, 1_000_000, Dur::ZERO, &w);
    }
    let mut id = 1;
    for &x in &sats[..3] {
        for _ in 0..2 {
            let release = Time::secs(g.below(400) as i64);
            b.job(
                id,
                x,
                release,
                Time::secs(2900),
                1_000_000,
                2_000_000 + 1_000_000 * g.below(20),
            );
            id += 1;
        }
    }
    let mut sc = b.build();
    for j in 1..id {
        let holder = sc.jobs[(j - 1) as usize].holder;
        for &from in &sats {
            for to in sats.iter().copied().chain([G]) {
                if from == to {
                    continue;
                }
                for kind in [MsgKind::Result, MsgKind::Receipt] {
                    sc.private.injections.push(Injection {
                        sender: AssetId(from),
                        ident: MsgIdent {
                            kind,
                            to: AssetId(to),
                            job: Some(JobId(j)),
                            attempt: Some((holder, 1)),
                            nth: 0,
                            custody: None,
                        },
                        effect: InjectionEffect::Drop,
                        probability_ppm: 300_000,
                    });
                }
            }
        }
    }
    sc
}

/// Custody is conserved under random route flaps and message loss: at every barrier of every
/// seed no finished result is lost, and once every link stays open every job is credited.
#[test]
fn custody_is_conserved_under_random_route_flaps() {
    let mut lost_messages = 0;
    let mut resent = 0;
    let mut pulled_back = 0;
    for seed in 0..24u64 {
        let sc = flapping(seed);
        let e = run_checked(&sc, seed, run_local);
        let jobs = sc.jobs.len();
        assert_eq!(
            e.credits().count(),
            jobs,
            "seed {seed}: every job is credited"
        );
        assert!(e.credits().all(|c| c.on_time), "seed {seed}");
        let census = e.custody().unwrap();
        assert_eq!(
            census.len(),
            jobs,
            "seed {seed}: one finished attempt per job"
        );
        assert!(
            census.iter().all(|(_, s)| *s == CustodyState::Ground),
            "seed {seed}: {census:?}"
        );
        lost_messages += e.ledger().of_kind(RecordKind::MsgLost).count();
        resent += e.ledger().of_kind(RecordKind::ResultRetransmitted).count();
        pulled_back += e.ledger().of_kind(RecordKind::MsgWithdrawn).count();
    }
    // The property is exercised: messages were lost, results were sent again and moved.
    assert!(lost_messages > 20, "{lost_messages}");
    assert!(resent > 10, "{resent}");
    assert!(pulled_back > 0, "{pulled_back}");
}

/// In the split fixture every finished attempt ends the episode received by ground once, or
/// held by the node that has no contact left to send it on.
#[test]
fn every_split24_result_ends_at_ground_or_held() {
    for p in ["local_only", "static_split", "greedy_pull"] {
        let e = oal_conformance::run(&oal_conformance::split24_with(30, 95, 600), p);
        let census = e.custody().unwrap();
        assert_eq!(
            census.len(),
            e.ledger().of_kind(RecordKind::WorkFinished).count(),
            "{p}"
        );
        let at_ground = census
            .iter()
            .filter(|(_, s)| *s == CustodyState::Ground)
            .count();
        assert_eq!(
            at_ground,
            e.ledger().of_kind(RecordKind::GroundReceived).count(),
            "{p}"
        );
        assert_eq!(at_ground, e.credits().count(), "{p}: one receipt per job");
        assert!(
            census
                .iter()
                .all(|(_, s)| matches!(s, CustodyState::Ground | CustodyState::Held)),
            "{p}: {census:?}"
        );
        assert!(
            e.ledger()
                .of_kind(RecordKind::GroundReceived)
                .all(|r| r.outcome == Outcome::Credited),
            "{p}"
        );
    }
}

/// The reviewer's three-node loop. P sends its result to Q (transfer 1) and holds it as sent
/// to Q; Q's custody receipt for that transfer is 20 s late. Q forwards the result to W, W's
/// link to Q drops and W routes it on to P: the copy has come back to P round a loop of three.
/// P acknowledges it because it holds its own copy, and W releases. Before the fix P kept its
/// own copy as sent to Q, Q's late receipt (still for the current transfer) released it, and no
/// copy was left anywhere. Now P takes its own copy back whatever hop it was sent to, so the
/// late receipt names a forgotten transfer and releases nothing.
fn three_node_loop() -> Scenario {
    const W: u32 = 40;
    let h = Time::secs(1000);
    let mut b = Builder::new("loop3", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 1000, 1, 4)
        .compute(W, "W", 1000, 1, 4)
        .ground(G, "G", 4);
    b.link(P, Q, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    // Q to W closes just after W has received the result, while W's copy is still queued
    // back toward Q; W then routes it to P.
    b.link(
        Q,
        W,
        1_000_000,
        Dur::ZERO,
        &[(Time::ZERO, Time(20_200_000))],
    );
    b.link(W, P, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::secs(30), h)]);
    b.link(
        W,
        G,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(16), Time::secs(17))],
    );
    b.forecast(Q, G, Time::secs(30), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 5_000_000);
    let mut sc = b.build();
    // W learns of a short contact at 12 s, so for a while it advertises the best route.
    sc.forecasts.push(oal_core::scenario::ForecastSpec {
        node: AssetId(W),
        station: AssetId(G),
        issued: Time::secs(12),
        opens: Time::secs(16),
        closes: Time::secs(17),
        rate: 1_000_000,
    });
    sc.private.injections.push(Injection {
        sender: AssetId(Q),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(P),
            job: Some(JobId(1)),
            attempt: Some((AssetId(P), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Delay(Dur::secs(20)),
        probability_ppm: 1_000_000,
    });
    sc
}

#[test]
fn a_result_that_returns_round_a_loop_of_three_is_never_released_by_a_late_receipt() {
    const W: u32 = 40;
    let e = run_checked(&three_node_loop(), 7, run_local);
    let a = attempt(1, P, 1);
    // The copy that came back from W is merged into P's own, which P takes back from Q.
    assert_eq!(
        at(&e, RecordKind::ResultDiscarded, P),
        vec![Time(25_200_000)]
    );
    assert_eq!(
        at(&e, RecordKind::CustodyReleased, W),
        vec![Time(25_200_000)]
    );
    // Q's late receipt at 35 s releases nothing at P: P's copy is released by the hop it
    // was sent on afterwards.
    assert!(e
        .ledger()
        .of_kind(RecordKind::CustodyReleased)
        .filter(|r| r.actor == Some(AssetId(P)))
        .all(|r| r.time != Time::secs(35)));
    let credits: Vec<_> = e.credits().map(|c| (c.job, c.on_time)).collect();
    assert_eq!(credits, vec![(JobId(1), true)]);
    assert_eq!(e.custody().unwrap(), vec![(a, CustodyState::Ground)]);
}

/// The job-42 return plan as half-duplex slots on every E-G window: command (G to E, control)
/// 0-2 s, health 2-6 s, result (E to G, bulk) 6-26 s, incident 26-30 s. Nothing travels from
/// G to E after the result slot, so ground's custody receipt for a result sent in one window
/// crosses in the next window's command slot, after E's custody timer has fired.
fn half_duplex_return(windows: &[i64]) -> Scenario {
    use oal_core::message::Class;
    const E: u32 = 42;
    let h = Time::secs(2000);
    let mut b = Builder::new("hd-return", h);
    b.compute(E, "E", 10, 1, 4).ground(G, "G", 4);
    let w: Vec<(Time, Time)> = windows
        .iter()
        .map(|s| (Time::secs(*s), Time::secs(*s + 30)))
        .collect();
    b.link(E, G, 3_000_000, Dur::ZERO, &w);
    for (o, c) in &w {
        b.forecast(E, G, *o, *c, 3_000_000);
    }
    // Job 1: done at 10 s, 60 MB fills a 20 s result slot; returned in the first window.
    b.job(
        1,
        E,
        Time::ZERO,
        Time::secs(windows[0] + 30),
        1_000_000,
        60_000_000,
    );
    // Job 2: released after the first window, due by the end of the second.
    b.job(
        2,
        E,
        Time::secs(windows[0] + 100),
        Time::secs(windows[1] + 30),
        1_000_000,
        60_000_000,
    );
    let mut sc = b.build();
    let slot = |from: i64, to: i64, dir: SlotDir, class: Class| Slot {
        from: Dur::secs(from),
        to: Dur::secs(to),
        dir,
        class: Some(class),
    };
    // Pairs are added as (E, G): Forward is E to G.
    for cw in sc.contacts.pairs[0].windows.iter_mut() {
        cw.slots = vec![
            slot(0, 2, SlotDir::Reverse, Class::Control),
            slot(2, 6, SlotDir::Forward, Class::Control),
            slot(6, 26, SlotDir::Forward, Class::Bulk),
            slot(26, 30, SlotDir::Forward, Class::Control),
        ];
    }
    sc
}

/// The reviewer's credited-resend case on the job-42 slot plan. Before ground receipts counted
/// across transfers, E sent job 1's credited result to ground again every other window and job
/// 2 missed its window. Now the receipt that crosses at 400 s withdraws the queued resend.
#[test]
fn a_ground_receipt_for_an_earlier_transfer_proves_delivery_on_a_half_duplex_plan() {
    let e = run_checked(&half_duplex_return(&[100, 400, 700, 1000]), 7, run_local);
    let ground: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::GroundReceived)
        .map(|r| (r.time, r.subject, r.outcome))
        .collect();
    assert_eq!(
        ground,
        vec![
            (
                Time::secs(126),
                Subject::Attempt(attempt(1, 42, 1)),
                Outcome::Credited
            ),
            (
                Time::secs(426),
                Subject::Attempt(attempt(2, 42, 1)),
                Outcome::Credited
            ),
        ]
    );
    assert_eq!(e.duplicate_receipts(), 0);
    assert!(e.credits().all(|c| c.on_time));
}

/// A ground receipt that crosses while a resend of the same result is on the air. E's link to
/// G is always up, but every custody receipt from G is 120 s late, past E's 60 s custody timer.
/// Job 1's 100 MB result goes at 10-110 s and is credited; at 170 s the timer resends it
/// (on the air until 270 s); at 230 s ground's receipt for the first transfer arrives, while the
/// resend is on the air, so the copy cannot be withdrawn. The receipt still marks job 1
/// delivered at E, so when the resend's own receipt is late too, E releases its copy at the
/// custody timer instead of sending it a third time. Before the fix E sent it at every timer.
#[test]
fn a_ground_receipt_marks_the_job_delivered_even_while_a_resend_is_on_the_air() {
    const E: u32 = 42;
    let h = Time::secs(1200);
    let mut b = Builder::new("late-ground-receipts", h);
    b.compute(E, "E", 10, 1, 4).ground(G, "G", 4);
    b.link(E, G, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.forecast(E, G, Time::ZERO, h, 1_000_000);
    b.job(1, E, Time::ZERO, Time::secs(600), 1_000_000, 100_000_000);
    b.job(
        2,
        E,
        Time::secs(300),
        Time::secs(1100),
        1_000_000,
        100_000_000,
    );
    let mut sc = b.build();
    for job in [1, 2] {
        for nth in 0..4 {
            sc.private.injections.push(Injection {
                sender: AssetId(G),
                ident: MsgIdent {
                    kind: MsgKind::Receipt,
                    to: AssetId(E),
                    job: Some(JobId(job)),
                    attempt: Some((AssetId(E), 1)),
                    nth,
                    custody: None,
                },
                effect: InjectionEffect::Delay(Dur::secs(120)),
                probability_ppm: 1_000_000,
            });
        }
    }
    let e = run_checked(&sc, 7, run_local);
    let received = |job: u64| -> Vec<(Time, Outcome)> {
        e.ledger()
            .of_kind(RecordKind::GroundReceived)
            .filter(|r| r.subject == Subject::Attempt(attempt(job, E, 1)))
            .map(|r| (r.time, r.outcome))
            .collect()
    };
    // The resend already on the air when the first receipt crossed arrives once more; no
    // later path sends it again.
    assert_eq!(
        received(1),
        vec![
            (Time::secs(110), Outcome::Credited),
            (Time::secs(270), Outcome::Duplicate)
        ]
    );
    assert_eq!(
        at(&e, RecordKind::ResultRetransmitted, E)
            .into_iter()
            .filter(|t| *t < Time::secs(300))
            .collect::<Vec<_>>(),
        vec![Time::secs(170)]
    );
    // Job 2 is not pushed late by resends of job 1.
    assert_eq!(received(2).first().map(|r| r.1), Some(Outcome::Credited));
    assert!(e.credits().all(|c| c.on_time));
    assert_eq!(e.duplicate_receipts(), 2);
}

/// The reviewer's flapping hop. P's only route to ground is via Q, over a link up 6 s in every
/// 10 s; P's 10 MB result needs 10 s of airtime and the protocol declares `resume`. When the
/// link drops, the result stays queued on it with the 6 MB already sent (the hop is unchanged,
/// only down for now), and the next window finishes it. Before the fix every drop pulled the
/// copy back, threw its progress away, and the result never crossed in 30 windows.
#[test]
fn an_interrupted_result_keeps_its_progress_while_its_next_hop_is_only_down() {
    let h = Time::secs(400);
    let mut b = Builder::new("flap-hop", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 1000, 1, 4)
        .ground(G, "G", 4);
    let w: Vec<(Time, Time)> = (0..30)
        .map(|k| (Time::secs(10 * k + 12), Time::secs(10 * k + 18)))
        .collect();
    b.link(P, Q, 1_000_000, Dur::ZERO, &w);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.forecast(Q, G, Time::ZERO, h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(390), 1_000_000, 10_000_000);
    let sc = b.build();
    assert!(sc.protocol.resume);
    let e = run_checked(&sc, 7, run_local);
    assert!(e
        .ledger()
        .of_kind(RecordKind::MsgWithdrawn)
        .next()
        .is_none());
    let kept: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::TxInterrupted)
        .map(|r| (r.time, r.bytes, r.outcome))
        .collect();
    assert_eq!(kept, vec![(Time::secs(18), 6_000_000, Outcome::Kept)]);
    // Q receives the whole result at 26 s, 4 s into the second window, and sends it on.
    assert_eq!(at(&e, RecordKind::ResultReceived, Q), vec![Time::secs(26)]);
    assert_eq!(e.bytes().dropped, 0);
    let credits: Vec<_> = e.credits().map(|c| (c.at, c.on_time)).collect();
    assert_eq!(credits, vec![(Time::secs(36), true)]);
    let s = oal_eval::diagnose(&e, &oal_eval::Observed::default());
    assert_eq!(s.discarded_partial_bytes, 0);
}

/// A partly sent result that moves to a different next hop loses its progress, and the
/// diagnostic counts those bytes. P sends its 10 MB result to Q over a link that closes at
/// 16 s, 6 MB in; Z's better route appears at 20 s and the copy moves to Z from byte 0.
#[test]
fn partial_bytes_withdrawn_from_a_link_are_counted_as_discarded() {
    let h = Time::secs(1000);
    let mut b = Builder::new("withdrawn-partial", h);
    b.compute(P, "P", 10, 1, 4)
        .compute(Q, "Q", 10, 1, 4)
        .compute(Z, "Z", 10, 1, 4)
        .ground(G, "G", 4);
    b.link(
        P,
        Q,
        1_000_000,
        Dur::ZERO,
        &[(Time::ZERO, Time::secs(16)), (Time::secs(300), h)],
    );
    b.link(P, Z, 1_000_000, Dur::ZERO, &[(Time::secs(20), h)]);
    b.link(Q, G, 1_000_000, Dur::ZERO, &[(Time::secs(100), h)]);
    b.link(Z, G, 1_000_000, Dur::ZERO, &[(Time::secs(50), h)]);
    b.forecast(Q, G, Time::secs(100), h, 1_000_000)
        .forecast(Z, G, Time::secs(50), h, 1_000_000);
    b.job(1, P, Time::ZERO, Time::secs(900), 1_000_000, 10_000_000);
    let e = run_checked(&b.build(), 7, run_local);
    let withdrawn: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::MsgWithdrawn)
        .map(|r| (r.time, r.peer, r.bytes))
        .collect();
    assert_eq!(
        withdrawn,
        vec![(Time::secs(20), Some(AssetId(Q)), 6_000_000)]
    );
    let s = oal_eval::diagnose(&e, &oal_eval::Observed::default());
    assert_eq!(s.discarded_partial_bytes, 6_000_000);
    assert_eq!(e.credits().count(), 1);
}

/// Offers to the first peer whose advert shows a spare slot and that has not denied this job;
/// otherwise runs the job locally. Records (time, spare slots) of every advert it sees.
fn offer_where_spare(
    seen: std::sync::Arc<std::sync::Mutex<Vec<(Time, u8)>>>,
) -> impl Fn() -> Box<dyn Policy> {
    move || {
        let seen = seen.clone();
        Box::new(FnPolicy(move |r: &LocalRecord| {
            let spare = |alias| {
                r.peers
                    .iter()
                    .find(|p| p.alias == alias)
                    .and_then(|p| p.advert.as_ref())
                    .map_or(0, |a| a.spare_slots)
            };
            for p in &r.peers {
                if let Some(a) = &p.advert {
                    seen.lock().unwrap().push((r.now, a.spare_slots));
                }
            }
            let denied = |alias| {
                r.attempts
                    .iter()
                    .any(|a| a.peer == Some(alias) && a.state == oal_contract::AttemptState::Denied)
            };
            r.candidates
                .iter()
                .find(|c| {
                    matches!(c.action, Action::Offer { peer, duplicate: false }
                        if spare(peer) > 0 && !denied(peer))
                })
                .or_else(|| r.candidates.iter().find(|c| c.action == Action::RunLocal))
                .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer))
                .map(|c| Choice::pick(c.id))
                .unwrap_or_else(Choice::abstain)
        }))
    }
}

/// A worker whose free storage cannot take the smallest input it has been offered advertises
/// no spare slots. Worker D holds 1 MB; E's four jobs carry 5 MB inputs over a zero-delay link,
/// and E offers to a peer only while its advert shows a spare slot. Before the fix D kept
/// advertising its free slots, so E offered it every job and D denied every one (at 5, 10, 15
/// and 20 s). With a policy that offers the same job again after a denial, the same advert
/// gave the zero-time offer-deny cycles the custody stress test found (seeds 247, 289, 336,
/// 512 and 566 of its first 600).
#[test]
fn a_worker_short_of_storage_advertises_no_spare_slots() {
    const E: u32 = 42;
    const D: u32 = 1;
    let h = Time::secs(600);
    let mut b = Builder::new("deny-storage", h);
    b.compute(E, "E", 10, 1, 4)
        .compute(D, "D", 1000, 2, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(E, G, 1_000_000, Dur::ZERO, &[(Time::secs(400), h)]);
    b.forecast(E, G, Time::secs(400), h, 1_000_000);
    for j in 1..=4 {
        b.job(
            j,
            E,
            Time::secs(5 * j as i64),
            Time::secs(590),
            5_000_000,
            1_000,
        );
    }
    let mut sc = b.build();
    sc.nodes
        .iter_mut()
        .find(|n| n.asset == AssetId(D))
        .unwrap()
        .storage_bytes = 1_000_000;
    let seen = std::sync::Arc::default();
    let e = run_checked(&sc, 7, offer_where_spare(std::sync::Arc::clone(&seen)));
    assert_eq!(at(&e, RecordKind::OfferDenied, D), vec![Time::secs(5)]);
    // Once D has been offered a 5 MB input, it advertises no spare slots.
    let seen = seen.lock().unwrap();
    assert!(seen.iter().any(|(t, s)| *t >= Time::secs(10) && *s == 0));
    assert!(seen.iter().all(|(t, s)| *t <= Time::secs(5) || *s == 0));
    let mut credits: Vec<_> = e.credits().map(|c| (c.job, c.on_time)).collect();
    credits.sort();
    assert_eq!(
        credits,
        (1..=4).map(|j| (JobId(j), true)).collect::<Vec<_>>()
    );
}

/// A holder that a worker denied while advertising a spare slot waits out a back-off before
/// offering to it again. D holds 3 MB and accepts job 1's 1 MB input at 5 s; it still has room
/// for a 1 MB input, so it advertises a spare slot, but denies job 2's 5 MB input at 10 s. Job 3
/// (1 MB), assigned to D at 20 s, is offered only when the back-off ends at 70 s.
#[test]
fn a_holder_backs_off_from_a_worker_that_denied_it_for_storage() {
    const E: u32 = 42;
    const D: u32 = 1;
    let h = Time::secs(3000);
    let mut b = Builder::new("deny-backoff", h);
    b.compute(E, "E", 10, 1, 4)
        .compute(D, "D", 100, 2, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(E, G, 1_000_000, Dur::ZERO, &[(Time::secs(400), h)]);
    b.forecast(E, G, Time::secs(400), h, 1_000_000);
    b.job(1, E, Time::secs(5), Time::secs(2900), 1_000_000, 1_000)
        .job(2, E, Time::secs(10), Time::secs(2900), 5_000_000, 1_000)
        .job(3, E, Time::secs(20), Time::secs(2900), 1_000_000, 1_000);
    let mut sc = b.build();
    sc.nodes
        .iter_mut()
        .find(|n| n.asset == AssetId(D))
        .unwrap()
        .storage_bytes = 3_000_000;
    let e = run_checked(&sc, 7, offer_where_spare(std::sync::Arc::default()));
    let answered = |kind| -> Vec<(Time, Subject)> {
        e.ledger()
            .of_kind(kind)
            .filter(|r| r.actor == Some(AssetId(D)))
            .map(|r| (r.time, r.subject))
            .collect()
    };
    assert_eq!(
        answered(RecordKind::OfferDenied),
        vec![(Time::secs(10), Subject::Attempt(attempt(2, E, 1)))]
    );
    assert_eq!(
        answered(RecordKind::OfferAccepted),
        vec![
            (Time::secs(5), Subject::Attempt(attempt(1, E, 1))),
            (Time::secs(70), Subject::Attempt(attempt(3, E, 1))),
        ]
    );
    assert_eq!(e.credits().count(), 3);
}
