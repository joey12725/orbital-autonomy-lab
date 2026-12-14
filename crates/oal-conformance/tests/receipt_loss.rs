//! Receipt loss is the same exogenous process under every policy.
//!
//! A receipt's semantic identity carries the custody it acknowledges, so an input receipt and
//! a result-custody receipt for the same attempt are different messages. The split families'
//! receipt loss names the input custody and no attempt: every input receipt from a worker to the
//! holder for a job draws its own keyed coin by occurrence, whatever attempt ordinal the
//! policy's choices gave it, and no result-custody receipt is ever lost to it. These tests
//! extend the paired-exogenous check in `families.rs` from scenario events to the coins drawn
//! for each common message identity. All numbers are simulated.

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::ledger::{Record, RecordKind, Subject};
use oal_core::message::{CustodyKind, MsgKind};
use oal_core::{Capture, Engine, Injection, InjectionEffect, JobId, MsgIdent, Scenario};
use oal_eval::run_observed;
use oal_policy::rules::RULES;
use oal_policy::Spec;
use oal_scenario::families::{families_dir, seeds, Family, Split};
use std::collections::BTreeMap;

/// A receipt's identity: sender, recipient, job, custody kind and its occurrence among the
/// receipts with those four, counted from 0.
type Ident = (u32, u32, u64, CustodyKind, u32);

fn family(name: &str) -> Family {
    Family::load_dir(&families_dir())
        .expect("families load")
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("family `{name}` exists"))
}

/// The custody a queued receipt acknowledges, from the record that caused it: a committed
/// input (or a repeated input's delivery) for an input receipt, a received result for a
/// result-custody receipt.
fn custody_of(by_seq: &BTreeMap<u64, &Record>, queued: &Record) -> CustodyKind {
    let cause = queued
        .cause
        .and_then(|c| by_seq.get(&c))
        .expect("a receipt has a cause");
    match (cause.kind, cause.subject) {
        (RecordKind::InputCommitted, _) => CustodyKind::Input,
        (
            RecordKind::MsgDelivered,
            Subject::Message {
                kind: MsgKind::Input,
                ..
            },
        ) => CustodyKind::Input,
        (RecordKind::ResultReceived | RecordKind::GroundReceived, _) => CustodyKind::Result,
        (
            RecordKind::MsgDelivered,
            Subject::Message {
                kind: MsgKind::Result,
                ..
            },
        ) => CustodyKind::Result,
        other => panic!("a receipt caused by {other:?}"),
    }
}

/// Every receipt one run sent, by identity, and whether it was lost.
fn receipt_fates(e: &Engine) -> BTreeMap<Ident, bool> {
    let records = e.ledger().records();
    let by_seq: BTreeMap<u64, &Record> = records.iter().map(|r| (r.seq, r)).collect();
    let lost: Vec<(AssetId, u64)> = e
        .ledger()
        .of_kind(RecordKind::MsgLost)
        .filter_map(|r| match r.subject {
            Subject::Message { sender, seq, .. } => Some((sender, seq)),
            _ => None,
        })
        .collect();
    let mut count: BTreeMap<(u32, u32, u64, CustodyKind), u32> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for r in e.ledger().of_kind(RecordKind::MsgQueued) {
        let Subject::Message {
            sender,
            seq,
            kind: MsgKind::Receipt,
            attempt: Some(a),
            ..
        } = r.subject
        else {
            continue;
        };
        let to = r.peer.expect("a queued message names its recipient");
        let c = custody_of(&by_seq, r);
        let k = count.entry((sender.0, to.0, a.job.0, c)).or_default();
        out.insert(
            (sender.0, to.0, a.job.0, c, *k),
            lost.contains(&(sender, seq)),
        );
        *k += 1;
    }
    out
}

fn run_rule(sc: &Scenario, rule: &str, seed: u64) -> Engine {
    let spec = Spec::parse(rule).expect("spec parses");
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    run_observed(&mut e, |_| spec.build()).expect("episode runs");
    e.check_invariants().unwrap();
    e
}

/// The lost-receipts family under every rule: no result-custody receipt is lost, a run-local
/// policy (which moves no inputs) loses no receipt at all, and every receipt identity two
/// policies share meets the same coin under both.
#[test]
fn receipt_loss_hits_input_receipts_only_with_one_coin_per_receipt_across_policies() {
    let f = family("lost_receipts");
    let n = if cfg!(debug_assertions) { 4 } else { 30 };
    let (mut lost_inputs, mut shared_lost, mut shared) = (0, 0, 0);
    for regime in ["loss_10", "loss_30"] {
        for seed in seeds(Split::Dev, n) {
            let ep = f.episode(regime, seed).unwrap();
            let sc = &ep.loaded.scenario;
            assert!(sc
                .private
                .injections
                .iter()
                .any(|i| i.ident.kind == MsgKind::Receipt
                    && i.ident.custody == Some(CustodyKind::Input)
                    && i.ident.attempt.is_none()));
            let fates: Vec<(&str, BTreeMap<Ident, bool>)> = RULES
                .iter()
                .map(|p| (*p, receipt_fates(&run_rule(sc, p, seed))))
                .collect();
            for (p, f) in &fates {
                let lost_results: Vec<_> = f
                    .iter()
                    .filter(|(k, lost)| k.3 == CustodyKind::Result && **lost)
                    .collect();
                assert!(
                    lost_results.is_empty(),
                    "{regime} seed {seed} {p}: result-custody receipts lost {lost_results:?}"
                );
                if *p == "local_only" {
                    assert!(f.values().all(|lost| !lost), "{regime} seed {seed}");
                }
                lost_inputs += f.values().filter(|l| **l).count();
            }
            for (i, (p, a)) in fates.iter().enumerate() {
                for (q, b) in &fates[i + 1..] {
                    for (k, lost) in a {
                        if let Some(other) = b.get(k) {
                            assert_eq!(
                                lost, other,
                                "{regime} seed {seed}: receipt {k:?} lost under {p}: {lost}, \
                                 under {q}: {other}"
                            );
                            shared += 1;
                            shared_lost += usize::from(*lost);
                        }
                    }
                }
            }
        }
    }
    // The property is exercised: inputs were lost, and policies shared lost receipts.
    assert!(lost_inputs > 0 && shared > 0 && shared_lost > 0);
    eprintln!("input receipts lost {lost_inputs}; shared identities {shared}, lost {shared_lost}");
}

/// No attempt ordinal escapes the coin. Holder E offers job 1 to one untried peer after another
/// (in its peer-alias order, which at seed 7 is D2, D3, D1); D2 and D3 deny it for lack of
/// storage and D1 takes it as attempt ordinal 3. An injection that names the input custody and
/// no attempt drops D1's input receipt; the old ordinal-keyed form (ordinals 1 and 2) did not
/// cover it.
#[test]
fn an_injection_naming_the_input_custody_covers_every_attempt_ordinal() {
    const E: u32 = 42;
    const G: u32 = 0xF000_0000;
    let workers = [1u32, 2, 3];
    let h = Time::secs(2000);
    let mut b = Builder::new("ordinal3", h);
    b.compute(E, "E", 1000, 1, 4).ground(G, "G", 4);
    for (k, w) in workers.iter().enumerate() {
        b.compute(*w, &format!("D{}", k + 1), 60, 1, 4);
        b.link(E, *w, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    }
    b.link(E, G, 1_000_000, Dur::ZERO, &[(Time::secs(1000), h)]);
    b.forecast(E, G, Time::secs(1000), h, 1_000_000);
    b.job(1, E, Time::secs(5), Time::secs(1900), 5_000_000, 1_000_000);
    let mut sc = b.build();
    for n in sc.nodes.iter_mut() {
        if n.asset == AssetId(2) || n.asset == AssetId(3) {
            n.storage_bytes = 1_000_000;
        }
    }
    sc.private.injections.push(Injection {
        sender: AssetId(1),
        ident: MsgIdent {
            kind: MsgKind::Receipt,
            to: AssetId(E),
            job: Some(JobId(1)),
            attempt: None,
            nth: 0,
            custody: Some(CustodyKind::Input),
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    });
    // Offer to the first peer, in alias order, this node has not tried yet, else defer.
    let policy = || {
        Box::new(FnPolicy(|r: &LocalRecord| {
            let tried = |p| r.attempts.iter().any(|a| a.peer == Some(p));
            r.candidates
                .iter()
                .find(|c| matches!(c.action, Action::Offer { peer, .. } if !tried(peer)))
                .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer))
                .map(|c| Choice::pick(c.id))
                .unwrap_or_else(Choice::abstain)
        })) as Box<dyn oal_contract::Policy>
    };
    let mut e = Engine::new(&sc, 7, Capture::Off).unwrap();
    e.run(|_| policy()).unwrap();
    e.check_invariants().unwrap();
    let lost: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::MsgLost)
        .filter_map(|r| match r.subject {
            Subject::Message {
                sender,
                kind: MsgKind::Receipt,
                attempt: Some(a),
                ..
            } => Some((sender, a.ordinal)),
            _ => None,
        })
        .collect();
    let offered: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::AttemptAssigned)
        .filter_map(|r| r.peer)
        .collect();
    assert_eq!(offered, vec![AssetId(2), AssetId(3), AssetId(1)]);
    assert_eq!(lost, vec![(AssetId(1), 3)]);
    // The result came back to E and was credited; E's custody receipt to D1 was not lost.
    assert_eq!(e.credits().count(), 1);
}
