//! The contract boundary: policies depend on the contract only, never on the engine; a node
//! learns a forecast only once it is issued; and a peer's facts never appear under another
//! peer's alias.

use oal_conformance::FnPolicy;
use oal_contract::{canonical_bytes, Action, AssetId, Choice, Dur, LinkState, LocalRecord, Time};
use oal_core::fixture::Builder;
use oal_core::{Boundary, Capture, Engine, ForecastSpec, Record, RecordKind, Scenario};
use std::path::Path;
use std::sync::{Arc, Mutex};

fn deps(krate: &str) -> Vec<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(krate)
        .join("Cargo.toml");
    let text = std::fs::read_to_string(&path).unwrap();
    let doc: toml::Table = toml::from_str(&text).unwrap();
    let mut out = Vec::new();
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(t) = doc.get(section).and_then(|v| v.as_table()) {
            out.extend(t.keys().cloned());
        }
    }
    out
}

#[test]
fn oal_policy_depends_on_the_contract_only() {
    assert_eq!(deps("oal-policy"), vec!["oal-contract".to_string()]);
}

#[test]
fn the_contract_does_not_depend_on_the_engine() {
    let d = deps("oal-contract");
    assert!(!d.iter().any(|x| x.starts_with("oal-")), "{d:?}");
}

type Seen = Arc<Mutex<Vec<(AssetId, LocalRecord)>>>;

/// Runs with every node running its jobs locally, and returns every record each node was shown
/// with the ledger.
fn records_and_ledger(sc: &Scenario) -> (Vec<(AssetId, LocalRecord)>, Vec<Record>) {
    let seen: Seen = Arc::default();
    let mut e = Engine::new(sc, 3, Capture::Off).unwrap();
    e.run(|info| {
        let (asset, seen) = (info.asset, seen.clone());
        Box::new(FnPolicy(move |r: &LocalRecord| {
            seen.lock().unwrap().push((asset, r.clone()));
            r.candidates
                .iter()
                .find(|c| c.action == Action::RunLocal)
                .map_or_else(Choice::abstain, |c| Choice::pick(c.id))
        }))
    })
    .unwrap();
    let recs = e.ledger().records().to_vec();
    let v = seen.lock().unwrap().clone();
    (v, recs)
}

/// E reaches ground through G at 600 s and has a neighbour D; both hold jobs released over time.
fn forecast_base() -> Scenario {
    let (e, d, g) = (42, 999, 0xF000_0000);
    let h = Time::secs(700);
    let mut b = Builder::new("forecast", h);
    b.compute(e, "E", 95, 1, 4)
        .compute(d, "D", 60, 1, 4)
        .ground(g, "G", 4);
    b.link(e, d, 1_000_000, Dur::ZERO, &[(Time::ZERO, h)]);
    b.link(
        e,
        g,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(600), Time::secs(630))],
    );
    b.forecast(e, g, Time::secs(600), Time::secs(630), 1_000_000);
    for (id, holder, at) in [(1, e, 0), (2, d, 50), (3, e, 100), (4, d, 150), (5, e, 250)] {
        b.job(
            id,
            holder,
            Time::secs(at),
            Time::secs(630),
            5_000_000,
            1_000_000,
        );
    }
    b.job(6, e, Time::secs(350), Time::secs(630), 5_000_000, 1_000_000);
    b.build()
}

#[test]
fn a_forecast_is_unknown_until_it_is_issued() {
    let (e, g) = (AssetId(42), AssetId(0xF000_0000));
    let base = forecast_base();
    // Ground rebooks E's contact at 300 s: it moves earlier, to 400 s.
    let mut rebooked = base.clone();
    rebooked.forecasts.push(ForecastSpec {
        node: e,
        station: g,
        issued: Time::secs(300),
        opens: Time::secs(400),
        closes: Time::secs(430),
        rate: 1_000_000,
    });
    let (r0, l0) = records_and_ledger(&base);
    let (r1, l1) = records_and_ledger(&rebooked);
    let before = |v: &[(AssetId, LocalRecord)]| -> Vec<(AssetId, Vec<u8>)> {
        v.iter()
            .filter(|(_, r)| r.now < Time::secs(300))
            .map(|(a, r)| (*a, canonical_bytes(r)))
            .collect()
    };
    let b0 = before(&r0);
    assert!(b0.iter().any(|(a, _)| *a == e) && b0.iter().any(|(a, _)| *a != e));
    // Every record before the issue time is byte-identical, E's and its neighbour's.
    assert_eq!(b0, before(&r1));
    // So is the whole ledger: nothing physical depended on the unissued forecast.
    let early = |l: &[Record]| -> Vec<Record> {
        l.iter()
            .filter(|r| r.time < Time::secs(300))
            .cloned()
            .collect()
    };
    assert_eq!(early(&l0), early(&l1));
    // At the issue time E learns it, and the rebooking replaces the earlier issue.
    let got = l1
        .iter()
        .find(|r| r.kind == RecordKind::ForecastReceived)
        .expect("the forecast is delivered");
    assert_eq!(
        (got.time, got.actor, got.peer),
        (Time::secs(300), Some(e), Some(g))
    );
    let later = r1
        .iter()
        .find(|(a, r)| *a == e && r.now >= Time::secs(300))
        .map(|(_, r)| r)
        .expect("E decides after the issue");
    let opens: Vec<Time> = later.forecasts.iter().map(|f| f.opens).collect();
    assert_eq!(opens, vec![Time::secs(400)]);
    assert_eq!(later.forecasts[0].issued, Time::secs(300));
}

#[test]
fn a_forecast_issued_at_or_before_the_epoch_is_provisioned() {
    let (e, g) = (AssetId(42), AssetId(0xF000_0000));
    let mut sc = forecast_base();
    sc.forecasts[0].issued = Time::secs(-60);
    let eng = Engine::new(&sc, 3, Capture::Off).unwrap();
    let k = eng.knowledge(e).unwrap();
    assert_eq!(k.forecasts.len(), 1);
    assert_eq!(k.forecasts[0].station, g);
    // A forecast issued after the contact it forecasts has opened is not a forecast.
    sc.forecasts[0].issued = Time::secs(601);
    let err = sc.validate().unwrap_err();
    assert!(err.contains("issued after"), "{err}");
}

#[test]
fn peer_aliases_are_bounded_and_never_wrap_onto_another_peer() {
    let (e, g) = (42u32, 0xF000_0000u32);
    let h = Time::secs(700);
    let mut b = Builder::new("wide", h);
    b.compute(e, "E", 95, 1, 4).ground(g, "G", 4);
    // 300 neighbours; only one has a window. An alias space of u8 holds 256 of them.
    let lit = 10_000 + 290;
    for i in 0..300u32 {
        let p = 10_000 + i;
        b.compute(p, &format!("P{i}"), 60, 1, 4);
        let w: Vec<(Time, Time)> = if p == lit {
            vec![(Time::ZERO, h)]
        } else {
            vec![]
        };
        b.link(e, p, 1_000_000, Dur::ZERO, &w);
    }
    b.link(
        e,
        g,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(600), Time::secs(630))],
    );
    b.forecast(e, g, Time::secs(600), Time::secs(630), 1_000_000);
    b.job(1, e, Time::ZERO, Time::secs(630), 5_000_000, 1_000_000);
    let sc = b.build();
    let mut eng = Engine::new(&sc, 3, Capture::Off).unwrap();
    let k = eng.knowledge(AssetId(e)).unwrap();
    assert_eq!(k.peers.len(), 256);
    let distinct: std::collections::BTreeSet<AssetId> = k.peers.iter().map(|p| p.asset).collect();
    assert_eq!(distinct.len(), 256);
    let mut barriers = 0;
    loop {
        // Whatever E knows about a peer is about that peer: only the lit one is ever up.
        let k = eng.knowledge(AssetId(e)).unwrap();
        for p in &k.peers {
            if p.state != LinkState::Down || p.advert.is_some() {
                assert_eq!(p.asset, AssetId(lit), "facts of {lit} under another peer");
            }
        }
        match eng.advance().unwrap() {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                barriers += 1;
                let out: Vec<_> = reqs.iter().map(|r| (r.key, Choice::abstain())).collect();
                eng.submit(&out).unwrap();
            }
        }
    }
    assert!(barriers > 0);
    // The overflow is logged: beyond the record's four, and beyond the alias space.
    let l = eng.ledger();
    let over = l
        .of_kind(RecordKind::PeerOverflow)
        .find(|r| r.actor == Some(AssetId(e)))
        .unwrap();
    assert_eq!(over.bytes, 300 - oal_contract::MAX_PEERS as u64);
    let unaliased = l
        .of_kind(RecordKind::PeerUnaliased)
        .find(|r| r.actor == Some(AssetId(e)))
        .unwrap();
    assert_eq!(unaliased.bytes, 300 - 256);
}
