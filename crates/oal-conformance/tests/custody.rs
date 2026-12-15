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
