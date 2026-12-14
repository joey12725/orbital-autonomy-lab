//! Conservation and exclusivity: bytes, terminals, one completion per attempt, one credit per job.

use oal_conformance::{answer, split24_with, FnPolicy};
use oal_contract::AssetId;
use oal_contract::{Action, Choice, Dur, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::{Boundary, JobId};
use oal_core::{Capture, Engine, Injection, InjectionEffect, MsgIdent, Outcome, RecordKind};

#[test]
fn invariants_hold_at_every_barrier() {
    for p in ["local_only", "static_split", "greedy_pull"] {
        let mut e = Engine::new(&split24_with(12, 95, 600), 7, Capture::Off).unwrap();
        loop {
            e.check_invariants().unwrap();
            match e.advance().unwrap() {
                Boundary::Terminal => break,
                Boundary::Decisions(_) => answer(&mut e, p),
            }
        }
        e.check_invariants().unwrap();
        let b = e.byte_balance();
        assert!(b.holds(), "{b:?}");
        assert!(b.sent > 0 && b.delivered > 0);
    }
}

/// E offers its job to D; D's input receipt is lost. E's receipt timer fires, the job reopens
/// and E runs a duplicate. Both results reach ground by separate links: ground credits one.
#[test]
fn a_duplicate_earns_one_credit() {
    let (e_id, d_id, g_id) = (42u32, 999u32, 0xF000_0000u32);
    let h = Time::secs(400);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("duplicate", h);
    b.compute(e_id, "E", 95, 1, 4)
        .compute(d_id, "D", 60, 1, 4)
        .ground(g_id, "G", 4);
    b.link(e_id, d_id, 1_000_000, Dur::ZERO, &all);
    b.link(e_id, g_id, 1_000_000, Dur::ZERO, &all)
        .link(d_id, g_id, 1_000_000, Dur::ZERO, &all);
    b.forecast(e_id, g_id, Time::ZERO, h, 1_000_000)
        .forecast(d_id, g_id, Time::ZERO, h, 1_000_000);
    b.job(1, e_id, Time::ZERO, Time::secs(390), 5_000_000, 1_000_000);
    let mut sc = b.build();
    sc.private.injections.push(Injection {
        sender: AssetId(d_id),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(e_id),
            job: Some(JobId(1)),
            attempt: Some((AssetId(e_id), 1)),
            nth: 0,
            custody: None,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    });
    let mut e = Engine::new(&sc, 7, Capture::Off).unwrap();
    e.run(|_| {
        Box::new(FnPolicy(|r: &oal_contract::LocalRecord| {
            let pick = |a: fn(&Action) -> bool| {
                r.candidates
                    .iter()
                    .find(|c| a(&c.action))
                    .map(|c| Choice::pick(c.id))
            };
            // First place the job at the peer (waiting for its advert), then run it here.
            if r.attempts.is_empty() {
                return pick(|a| matches!(a, Action::Offer { .. })).unwrap_or_else(Choice::abstain);
            }
            pick(|a| *a == Action::RunLocal).unwrap_or_else(Choice::abstain)
        }))
    })
    .unwrap();
    e.check_invariants().unwrap();
    let finished: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::WorkFinished)
        .map(|r| (r.actor, r.time))
        .collect();
    assert_eq!(
        finished,
        vec![
            (Some(AssetId(d_id)), Time::secs(65)),
            (Some(AssetId(e_id)), Time::secs(160))
        ]
    );
    assert_eq!(e.ledger().of_kind(RecordKind::MsgLost).count(), 1);
    assert_eq!(e.ledger().of_kind(RecordKind::ReceiptTimeout).count(), 1);
    assert_eq!(e.credits().count(), 1);
    assert_eq!(e.duplicate_receipts(), 1);
    let outcomes: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::GroundReceived)
        .map(|r| r.outcome)
        .collect();
    assert_eq!(outcomes, vec![Outcome::Credited, Outcome::Duplicate]);
    let s = oal_eval::summarize(&e);
    assert_eq!(s.duplicate_compute_s, 95.0);
}
