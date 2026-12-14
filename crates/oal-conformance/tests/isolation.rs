//! Hidden truth never reaches a record before information about it could have arrived: hidden
//! changes on the far side of the cut leave the island's records and choices identical, and
//! hidden truth on the island itself (a neighbour's true queue, a hidden fault on a neighbour, the
//! realized versus forecast contact, whether a message was dropped) leaves an observing node's
//! records byte-identical until a message or a sensed edge could carry it.

use oal_conformance::{split24_with, FnPolicy};
use oal_contract::Mode;
use oal_contract::{canonical_bytes, Action, AssetId, Dur, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Engine, FaultEffect, FaultSpec, Injection, InjectionEffect, JobId, MsgIdent,
    RecordKind, Scenario, Subject,
};
use std::sync::{Arc, Mutex};

const ISLAND: [AssetId; 3] = [AssetId(999), AssetId(42), AssetId(1)];

type Seen = Arc<Mutex<Vec<(AssetId, LocalRecord)>>>;

struct Spy {
    asset: AssetId,
    inner: Box<dyn oal_contract::Policy>,
    seen: Seen,
}

impl oal_contract::Policy for Spy {
    fn name(&self) -> &str {
        "spy"
    }
    fn decide(&mut self, r: &LocalRecord) -> oal_contract::Choice {
        let c = self.inner.decide(r);
        self.seen.lock().unwrap().push((self.asset, r.clone()));
        c
    }
}

/// Island records without the global sequence and cause numbers, plus island decisions.
fn island_view(
    sc: &Scenario,
    policy: &str,
) -> (Vec<String>, Vec<(AssetId, LocalRecord)>, oal_core::Digest) {
    let seen: Seen = Arc::default();
    let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
    e.run(|info| {
        let inner = oal_policy::by_name(policy).unwrap();
        if ISLAND.contains(&info.asset) {
            Box::new(Spy {
                asset: info.asset,
                inner,
                seen: seen.clone(),
            })
        } else {
            inner
        }
    })
    .unwrap();
    let recs = e
        .ledger()
        .records()
        .iter()
        .filter(|r| r.actor.is_some_and(|a| ISLAND.contains(&a)))
        .map(|r| {
            let mut r = r.clone();
            r.seq = 0;
            r.cause = None;
            serde_json::to_string(&r).unwrap()
        })
        .collect();
    let d = seen.lock().unwrap().clone();
    (recs, d, e.digest())
}

#[test]
fn far_side_changes_leave_the_island_unchanged() {
    let base = split24_with(30, 95, 600);
    let mut changed = base.clone();
    let (a, b, r) = (AssetId(0), AssetId(7), AssetId(0xF000_0001));
    changed.private.faults = vec![
        FaultSpec {
            at: Time::secs(50),
            node: b,
            effect: FaultEffect::Throttle { ppm: 500_000 },
        },
        FaultSpec {
            at: Time::secs(30),
            node: a,
            effect: FaultEffect::LinkEnable {
                peer: b,
                enabled: false,
            },
        },
        FaultSpec {
            at: Time::secs(100),
            node: a,
            effect: FaultEffect::Mode {
                mode: Mode::Safe,
                config_gen: 2,
            },
        },
    ];
    changed.private.injections = vec![Injection {
        sender: a,
        ident: MsgIdent {
            kind: MsgKind::Result,
            to: r,
            job: Some(JobId(101)),
            attempt: Some((a, 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    }];
    for p in ["local_only", "static_split", "greedy_pull"] {
        let (r0, d0, g0) = island_view(&base, p);
        let (r1, d1, g1) = island_view(&changed, p);
        assert!(!r0.is_empty() && !d0.is_empty());
        assert_ne!(g0, g1, "{p}: the far-side changes must change the run");
        assert_eq!(r0, r1, "{p}: island records differ");
        assert_eq!(d0, d1, "{p}: island decisions differ");
    }
}

// ----- Hidden truth on the island itself -------------------------------------------------------

const E: u32 = 42;
const D: u32 = 999;
const G: u32 = 0xF000_0000;

/// E observes; D is its neighbour; G is ground. The E-D link is down from 50 to 400 s, and the
/// ground contact is forecast for 600 to 630 s. Both satellites hold jobs released over time.
fn island() -> Scenario {
    let h = Time::secs(700);
    let mut b = Builder::new("island", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(
        E,
        D,
        1_000_000,
        Dur::ZERO,
        &[(Time::ZERO, Time::secs(50)), (Time::secs(400), h)],
    );
    b.link(
        E,
        G,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(600), Time::secs(630))],
    );
    b.forecast(E, G, Time::secs(600), Time::secs(630), 1_000_000);
    b.job(1, D, Time::secs(10), Time::secs(630), 5_000_000, 1_000_000);
    for (id, at) in [
        (2, 0),
        (3, 60),
        (4, 120),
        (5, 200),
        (6, 300),
        (7, 450),
        (8, 520),
    ] {
        b.job(id, E, Time::secs(at), Time::secs(630), 5_000_000, 1_000_000);
    }
    b.build()
}

/// Offer to a peer while the job has no attempt and one is on the menu, else run locally.
fn offer_or_run(r: &LocalRecord) -> oal_contract::Choice {
    let pick = |f: &dyn Fn(&Action) -> bool| {
        r.candidates
            .iter()
            .find(|c| f(&c.action))
            .map(|c| oal_contract::Choice::pick(c.id))
    };
    if r.attempts.is_empty() {
        if let Some(c) = pick(&|a| matches!(a, Action::Offer { .. })) {
            return c;
        }
    }
    pick(&|a| *a == Action::RunLocal)
        .or_else(|| pick(&|a| *a == Action::Defer))
        .unwrap_or_else(oal_contract::Choice::abstain)
}

/// Every record E was shown, as canonical bytes with its time, and the run digest.
fn observed_by_e(sc: &Scenario) -> (Vec<(Time, Vec<u8>)>, oal_core::Digest) {
    let seen: Seen = Arc::default();
    let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
    e.run(|info| {
        let inner: Box<dyn oal_contract::Policy> = Box::new(FnPolicy(offer_or_run));
        if info.asset == AssetId(E) {
            Box::new(Spy {
                asset: info.asset,
                inner,
                seen: seen.clone(),
            })
        } else {
            inner
        }
    })
    .unwrap();
    e.check_invariants().unwrap();
    let v = seen
        .lock()
        .unwrap()
        .iter()
        .map(|(_, r)| (r.now, canonical_bytes(r)))
        .collect();
    (v, e.digest())
}

/// The first receipt D sends E in `sc`'s run: the attempt, when D committed the input (and
/// sent the receipt) and when the receipt reached E.
fn first_receipt(sc: &Scenario) -> (oal_core::AttemptId, Time, Time) {
    let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
    e.run(|_| Box::new(FnPolicy(offer_or_run))).unwrap();
    let l = e.ledger();
    let (attempt, delivered) = l
        .of_kind(RecordKind::MsgDelivered)
        .find_map(|r| match r.subject {
            Subject::Message {
                sender,
                kind: MsgKind::Receipt,
                attempt: Some(a),
                ..
            } if sender == AssetId(D) && r.actor == Some(AssetId(E)) => Some((a, r.time)),
            _ => None,
        })
        .expect("a receipt in the base run");
    let committed = l
        .of_kind(RecordKind::InputCommitted)
        .find(|r| r.subject == Subject::Attempt(attempt))
        .map(|r| r.time)
        .expect("the input was committed");
    (attempt, committed, delivered)
}

/// The base and a variant differ only in hidden truth E cannot sense before `informed`: E's
/// records strictly before then are byte-identical, at least `min_blind` of them fall in the
/// blind interval from `hidden`, and the variant does change the run.
fn blind_until(
    what: &str,
    base: &Scenario,
    variant: &Scenario,
    hidden: Time,
    informed: Time,
    min_blind: usize,
) {
    let (r0, g0) = observed_by_e(base);
    let (r1, g1) = observed_by_e(variant);
    assert_ne!(g0, g1, "{what}: the hidden change must change the run");
    let early = |v: &[(Time, Vec<u8>)]| -> Vec<(Time, Vec<u8>)> {
        v.iter().filter(|(t, _)| *t < informed).cloned().collect()
    };
    let (a, b) = (early(&r0), early(&r1));
    let blind = a.iter().filter(|(t, _)| *t >= hidden).count();
    assert!(
        blind >= min_blind,
        "{what}: only {blind} records between {hidden} and {informed}"
    );
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x, y, "{what}: E's record at {} reveals hidden truth", x.0);
    }
    assert_eq!(a.len(), b.len(), "{what}: E decided differently");
}

#[test]
fn hidden_truth_on_the_island_is_invisible_until_information_can_arrive() {
    let base = island();
    let reopen = Time::secs(400);

    // A peer's true queue: D receives three more jobs of its own while the link is down.
    let mut queue = base.clone();
    for id in 20..23 {
        queue.jobs.push(oal_core::JobSpec {
            id: JobId(id),
            holder: AssetId(D),
            release: Time::secs(100),
            ..base.jobs[0].clone()
        });
    }
    blind_until("peer queue", &base, &queue, Time::secs(100), reopen, 3);

    // A hidden fault on the neighbour: D's worker is throttled to a tenth, then stalls.
    let mut fault = base.clone();
    fault.private.faults = vec![
        FaultSpec {
            at: Time::secs(70),
            node: AssetId(D),
            effect: FaultEffect::Throttle { ppm: 100_000 },
        },
        FaultSpec {
            at: Time::secs(150),
            node: AssetId(D),
            effect: FaultEffect::Mode {
                mode: Mode::Safe,
                config_gen: 2,
            },
        },
    ];
    blind_until("neighbour fault", &base, &fault, Time::secs(70), reopen, 3);

    // The realized contact differs from the forecast E holds: it opens 10 s late.
    let mut realized = base.clone();
    realized.contacts.pairs.retain(|p| p.b != AssetId(G));
    realized.contacts.add(
        AssetId(E),
        AssetId(G),
        vec![oal_core::ContactWindow::new(
            Time::secs(610),
            Time::secs(640),
        )],
    );
    blind_until(
        "realized contact",
        &base,
        &realized,
        Time::ZERO,
        Time::secs(600),
        5,
    );

    // Whether a dropped message was dropped: D's receipt for an input E offered it is lost. E
    // cannot tell until the receipt would have arrived. A long propagation delay keeps the
    // receipt in flight while E decides on later jobs.
    let mut slow = base.clone();
    for l in &mut slow.links {
        if l.b == AssetId(D) || l.a == AssetId(D) {
            l.ab.delay = Dur::secs(20);
            l.ba.delay = Dur::secs(20);
        }
    }
    slow.contacts.pairs.retain(|p| p.b != AssetId(D));
    slow.contacts.add(
        AssetId(E),
        AssetId(D),
        vec![oal_core::ContactWindow::new(Time::ZERO, Time::secs(700))],
    );
    slow.jobs.retain(|j| j.holder == AssetId(E));
    for k in 0..45 {
        slow.jobs.push(oal_core::JobSpec {
            id: JobId(30 + k),
            holder: AssetId(E),
            release: Time::secs(21 + 3 * k as i64),
            ..base.jobs[1].clone()
        });
    }
    let (attempt, sent, receipt) = first_receipt(&slow);
    let mut dropped = slow.clone();
    dropped.private.injections = vec![Injection {
        sender: AssetId(D),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(E),
            job: Some(attempt.job),
            attempt: Some((attempt.issuer, attempt.ordinal)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    }];
    assert_eq!(receipt.saturating_since(sent), Dur::secs(20));
    blind_until("dropped receipt", &slow, &dropped, sent, receipt, 3);
}

/// Hidden activity on a node with no link to another leaves that node's records and heat store
/// bit-identical, even on a throttle crossing 0.5 µK deep where the last bits of the `f64`
/// state decide the microsecond. A node's stores are settled only at its own events, so the
/// other node's events cannot subdivide its closed-form heat steps. Synthetic values: A draws
/// cooling plus 1 mW (`T_inf` 0.5 µK above the hot limit, `τ` = 1000 s); B runs a stream of
/// short jobs.
#[test]
fn an_unlinked_nodes_activity_never_reaches_a_heat_store() {
    use oal_core::{Constraint, NodeEnergy, ThermalParams, Treatments};
    let build = |with_b: bool| {
        let h = Time::secs(30_000);
        let mut b = Builder::new("heat-isolation", h);
        b.compute(1, "A", 60, 1, 1).compute(2, "B", 60, 1, 1);
        b.job(1, 1, Time::ZERO, h, 1_000, 1_000);
        let mut id = 2;
        if with_b {
            let mut t = 0i64;
            while t < 29_000 {
                t += 1 + (id * 7_919 % 23) as i64;
                b.job(id, 2, Time::secs(t), h, 1_000, 1_000);
                id += 1;
            }
        }
        let mut sc = b.build();
        sc.jobs[0].work *= 1_000;
        sc.treatments = Treatments {
            power: Constraint::Unconstrained,
            thermal: Constraint::Modelled,
        };
        for n in &mut sc.nodes {
            let hw = &mut n.hardware;
            hw.bus_mw = 10_000_000;
            hw.cooling_mw = 160_000_000;
            hw.payload_mw = 150_000_001;
            hw.hot_limit_mk = 330_000;
            sc.energy.nodes.push(NodeEnergy {
                asset: n.asset,
                power: None,
                thermal: Some(ThermalParams {
                    heat_capacity_j_per_k: 2_000_000,
                    sink_mk: 250_000,
                    hot_mk: 330_000,
                    recover_mk: 320_000,
                    crit_mk: 345_000,
                    initial_mk: 293_150,
                    external_mw: 0,
                    throttle_ppm: 500_000,
                }),
            });
        }
        sc
    };
    let run = |sc: &Scenario| {
        let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
        e.run(|_| {
            Box::new(FnPolicy(|r: &LocalRecord| {
                r.candidates
                    .iter()
                    .find(|c| c.action == Action::RunLocal)
                    .map_or_else(oal_contract::Choice::abstain, |c| {
                        oal_contract::Choice::pick(c.id)
                    })
            }))
        })
        .unwrap();
        e
    };
    let (alone, with) = (run(&build(false)), run(&build(true)));
    let a = AssetId(1);
    let mine = |e: &Engine| -> Vec<(Time, u32, RecordKind, u64)> {
        e.ledger()
            .records()
            .iter()
            .filter(|r| r.actor == Some(a))
            .map(|r| (r.time, r.round, r.kind, r.bytes))
            .collect()
    };
    let throttled = mine(&alone)
        .iter()
        .filter(|r| r.2 == RecordKind::ThermalThrottled)
        .count();
    assert!(throttled > 0, "the crossing is reached");
    assert!(with.stats().events > 10 * alone.stats().events);
    assert_eq!(mine(&alone), mine(&with));
    let bits = |e: &Engine| {
        let t = e.thermal(a).unwrap();
        (
            t.temp_k.0.to_bits(),
            t.heat_in_j.0.to_bits(),
            t.heat_out_j.0.to_bits(),
        )
    };
    assert_eq!(bits(&alone), bits(&with));
}
