//! The link layer: degenerate windows, acquisition cut short by a window close, and the keys
//! of private injection draws.

use oal_contract::{Action, AssetId, Choice, Dur, LinkState, LocalRecord, Policy, Time, Trigger};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Engine, Injection, InjectionEffect, JobId, MsgIdent, RecordKind, Scenario, Subject,
};
use std::sync::{Arc, Mutex};

const E: u32 = 42;
const D: u32 = 999;
const F: u32 = 1;
const G: u32 = 0xF000_0000;

struct FnPolicy<P>(P);

impl<P: FnMut(&LocalRecord) -> Choice + Send> Policy for FnPolicy<P> {
    fn name(&self) -> &str {
        "fn"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        (self.0)(r)
    }
}

fn pick(r: &LocalRecord, f: impl Fn(&Action) -> bool) -> Option<Choice> {
    r.candidates
        .iter()
        .find(|c| f(&c.action))
        .map(|c| Choice::pick(c.id))
}

fn run_greedy(sc: &Scenario) -> Engine {
    let mut e = Engine::new(sc, 1, Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    e.check_invariants().unwrap();
    e
}

/// The reviewer's zero-length window: E and D's only contact is the instant [10 s, 10 s]. The
/// window is skipped, so no advert, offer or receipt crosses it.
#[test]
fn a_zero_length_window_carries_nothing() {
    let h = Time::secs(700);
    let mut b = Builder::new("zero", h);
    b.compute(E, "E", 95, 1, 4).compute(D, "D", 60, 1, 4);
    b.link(
        E,
        D,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(10), Time::secs(10))],
    );
    let e = run_greedy(&b.build());
    assert_eq!(e.ledger().of_kind(RecordKind::MsgDelivered).count(), 0);
    assert_eq!(e.ledger().of_kind(RecordKind::WindowOpened).count(), 0);
    assert_eq!(e.ledger().of_kind(RecordKind::LinkUp).count(), 0);
    let skipped: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WindowSkipped)
        .map(|r| (r.time, r.bytes, r.subject))
        .collect();
    assert_eq!(
        skipped,
        vec![(Time::secs(10), 0, Subject::Link(AssetId(E), AssetId(D)))]
    );
}

/// A window lying wholly before the epoch is skipped at time zero, and the next window opens
/// on time.
#[test]
fn a_window_before_the_epoch_is_skipped_and_the_next_one_opens() {
    let h = Time::secs(700);
    let mut b = Builder::new("before", h);
    b.compute(E, "E", 95, 1, 4).compute(D, "D", 60, 1, 4);
    b.link(
        E,
        D,
        1_000_000,
        Dur::ZERO,
        &[
            (Time::secs(-20), Time::secs(-10)),
            (Time::secs(100), Time::secs(200)),
        ],
    );
    let e = run_greedy(&b.build());
    let skipped: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WindowSkipped)
        .map(|r| (r.time, r.bytes))
        .collect();
    assert_eq!(skipped, vec![(Time::ZERO, 0)]);
    let opened: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WindowOpened)
        .map(|r| (r.time, r.bytes))
        .collect();
    assert_eq!(opened, vec![(Time::secs(100), 1)]);
    assert!(e
        .ledger()
        .of_kind(RecordKind::MsgDelivered)
        .all(|r| r.time >= Time::secs(100) && r.time <= Time::secs(200)));
}

/// The reviewer's case: E and D's window [0, 5 s] closes during a 10 s acquisition. Both ends
/// sensed the link acquiring; when the window closes they sense it down and decide again.
#[test]
fn a_window_that_closes_during_acquisition_leaves_the_link_down() {
    let h = Time::secs(700);
    let mut b = Builder::new("acq", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &[(Time::ZERO, Time::secs(5))]);
    b.sc.links[0].acquisition = Dur::secs(10);
    b.link(
        E,
        G,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(600), Time::secs(630))],
    );
    b.forecast(E, G, Time::secs(600), Time::secs(630), 1_000_000);
    b.job(1, E, Time::secs(100), Time::secs(630), 5_000_000, 1_000_000);
    let seen: Arc<Mutex<Vec<(Time, Trigger, LinkState)>>> = Arc::default();
    let s = seen.clone();
    let mut e = Engine::new(&b.build(), 3, Capture::Off).unwrap();
    e.run(move |info| {
        let s = s.clone();
        let me = info.asset;
        Box::new(FnPolicy(move |r: &LocalRecord| {
            if me == AssetId(E) {
                s.lock().unwrap().push((r.now, r.trigger, r.peers[0].link));
            }
            pick(r, |a| *a == Action::Defer).unwrap_or_else(Choice::abstain)
        }))
    })
    .unwrap();
    e.check_invariants().unwrap();
    let seen = seen.lock().unwrap();
    // The job released at 100 s is decided with D's link sensed down, not still acquiring.
    assert_eq!(
        seen.first().copied(),
        Some((Time::secs(100), Trigger::Release, LinkState::Down)),
        "{seen:?}"
    );
    assert!(
        seen.iter().all(|(_, _, l)| *l == LinkState::Down),
        "{seen:?}"
    );
    let k = e.knowledge(AssetId(E)).unwrap();
    assert_eq!(k.peers[0].state, LinkState::Down);
    let k = e.knowledge(AssetId(D)).unwrap();
    assert_eq!(k.peers[0].state, LinkState::Down);
    assert_eq!(
        e.ledger()
            .of_kind(RecordKind::LinkUp)
            .filter(|r| r.subject == Subject::Link(AssetId(E), AssetId(D)))
            .count(),
        0
    );
}

/// Whether D's receipt to E is lost, for one seed.
fn receipt_lost(sc: &Scenario, seed: u64) -> bool {
    receipt_lost_salted(sc, seed, None)
}

/// Whether D's receipt to E is lost, for one seed, with the future salted from the start.
fn receipt_lost_salted(sc: &Scenario, seed: u64, salt: Option<u64>) -> bool {
    let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
    if let Some(s) = salt {
        e.reseed_future(s);
    }
    e.run(|_| {
        Box::new(FnPolicy(|r: &LocalRecord| {
            if r.attempts.is_empty() {
                pick(r, |a| matches!(a, Action::Offer { .. })).unwrap_or_else(Choice::abstain)
            } else {
                Choice::abstain()
            }
        }))
    })
    .unwrap();
    e.ledger().of_kind(RecordKind::MsgLost).count() > 0
}

/// The reviewer's probe. A 50 % loss of D's receipt meets the same fate on each of 32 seeds
/// whether or not an unrelated injection, which never matches any message, is listed before
/// it. Draws are keyed by the message and the injection's content, never by list position.
#[test]
fn an_unrelated_injection_does_not_change_another_injections_draws() {
    let (alone, behind, after) = probe_scenarios();
    let mut changed = Vec::new();
    let mut lost = 0;
    for seed in 0..32u64 {
        let a = receipt_lost(&alone, seed);
        lost += usize::from(a);
        for sc in [&behind, &after] {
            if receipt_lost(sc, seed) != a {
                changed.push(seed);
            }
        }
    }
    assert!(changed.is_empty(), "fates changed for seeds {changed:?}");
    // The draw is still a draw: some seeds lose the receipt and some do not.
    assert!((4..=28).contains(&lost), "{lost} of 32 lost");
}

/// The future salt (`Engine::reseed_future`) enters the injection draws without changing their
/// keying. On the reviewer's 32-seed probe: salt 0 is the identity; a salt gives the same fates
/// every time; a salt moves some fates; and under a salt an unrelated injection, before or after
/// the target in the list, still changes no fate.
#[test]
fn the_future_salt_rekeys_injection_draws_and_keeps_their_keying() {
    let (alone, behind, after) = probe_scenarios();
    for salt in [5u64, 0xDEAD_BEEF] {
        let mut changed = Vec::new();
        let mut moved = 0;
        for seed in 0..32u64 {
            let own = receipt_lost(&alone, seed);
            assert_eq!(
                receipt_lost_salted(&alone, seed, Some(0)),
                own,
                "salt 0 is the identity (seed {seed})"
            );
            let salted = receipt_lost_salted(&alone, seed, Some(salt));
            assert_eq!(
                receipt_lost_salted(&alone, seed, Some(salt)),
                salted,
                "the same salt gives the same future (seed {seed})"
            );
            moved += usize::from(salted != own);
            for sc in [&behind, &after] {
                if receipt_lost_salted(sc, seed, Some(salt)) != salted {
                    changed.push(seed);
                }
            }
        }
        assert!(
            changed.is_empty(),
            "salt {salt}: fates changed for seeds {changed:?}"
        );
        assert!(moved > 0, "salt {salt} enters the draw");
    }
}

/// The probe's three scenario lists: the target injection alone, an unrelated one listed before
/// it, and the unrelated one listed after it.
fn probe_scenarios() -> (Scenario, Scenario, Scenario) {
    let h = Time::secs(700);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("pair", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all);
    b.link(E, G, 1_000_000, Dur::ZERO, &all);
    b.forecast(E, G, Time::ZERO, h, 1_000_000);
    b.job(1, E, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    let mut alone = b.build();
    let target = Injection {
        sender: AssetId(D),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(E),
            job: Some(JobId(1)),
            attempt: Some((AssetId(E), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 500_000,
    };
    let unrelated = Injection {
        sender: AssetId(F),
        ident: MsgIdent {
            kind: MsgKind::Advert,
            to: AssetId(12345),
            job: None,
            attempt: None,
            nth: 7,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 500_000,
    };
    alone.private.injections = vec![target.clone()];
    let mut behind = alone.clone();
    behind.private.injections = vec![unrelated.clone(), target.clone()];
    let mut after = alone.clone();
    after.private.injections = vec![target, unrelated];
    (alone, behind, after)
}
