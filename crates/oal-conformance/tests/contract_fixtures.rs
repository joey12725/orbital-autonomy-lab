//! The record fixtures under `crates/oal-contract/fixtures/records/` are real records emitted
//! by the engine, and are current.
//!
//! Each fixture is one `LocalRecord` a node was shown, as `to_json` writes it (`NAME.json`), with
//! its `to_text` rendering (`NAME.txt`) and its tensors (`NAME.tensors.json`) beside it. A
//! consumer outside Rust (the Python package) reads them to check its parsing and rendering
//! against the contract. The contract crate's own `tests/fixtures.rs` checks the text and
//! tensor files against the JSON; this test checks the JSON against the engine.
//!
//! To rewrite them after a deliberate change: `OAL_BLESS=1 cargo test -p oal-conformance --test
//! contract_fixtures`.

use oal_conformance::FnPolicy;
use oal_contract::tensor::tensors_json;
use oal_contract::{
    to_json, to_tensors, to_text, Action, AssetId, Choice, Dur, LocalRecord, Mode, Policy, Time,
};
use oal_core::fixture::Builder;
use oal_core::{Capture, Engine, FaultEffect, FaultSpec, Scenario};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const E: u32 = 42;
const D: u32 = 999;
const G: u32 = 0xF000_0000;

type Pick = fn(&LocalRecord) -> Choice;

/// Runs to the end; `decide` answers for every node, and every record `node` is shown is kept.
fn records_of(
    sc: &Scenario,
    node: u32,
    decide: impl Fn(&str) -> Box<dyn Policy>,
) -> Vec<LocalRecord> {
    let seen: Arc<Mutex<Vec<LocalRecord>>> = Arc::default();
    let mut e = Engine::new(sc, 7, Capture::Off).expect("valid scenario");
    e.run(|info| {
        let mut inner = decide(&info.role);
        let seen = seen.clone();
        let keep = info.asset == AssetId(node);
        Box::new(FnPolicy(move |r: &LocalRecord| {
            if keep {
                seen.lock().unwrap().push(r.clone());
            }
            inner.decide(r)
        })) as Box<dyn Policy>
    })
    .expect("the run completes");
    e.check_invariants().expect("invariants hold");
    let recs = seen.lock().unwrap().clone();
    recs
}

fn named(policy: &str) -> impl Fn(&str) -> Box<dyn Policy> + '_ {
    move |_| oal_policy::by_name(policy).expect("known policy")
}

fn by_rule(rule: Pick) -> impl Fn(&str) -> Box<dyn Policy> {
    move |_| Box::new(FnPolicy(rule)) as Box<dyn Policy>
}

fn first_action(r: &LocalRecord, f: impl Fn(&Action) -> bool) -> Option<Choice> {
    r.candidates
        .iter()
        .find(|c| f(&c.action))
        .map(|c| Choice::pick(c.id))
}

/// E (95 s per job) linked to D (60 s per job) for the whole run, and job 1 on E released at
/// `release`. E's return contact with G is at 600-630 s when `contact` is set.
fn pair(release: Time, contact: bool) -> Builder {
    let h = Time::secs(700);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("pair", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all);
    if contact {
        b.link(
            E,
            G,
            1_000_000,
            Dur::ZERO,
            &[(Time::secs(600), Time::secs(630))],
        );
        b.forecast(E, G, Time::secs(600), Time::secs(630), 1_000_000);
    }
    b.job(1, E, release, Time::secs(630), 5_000_000, 1_000_000);
    b
}

fn fault(at: Time, node: u32, effect: FaultEffect) -> FaultSpec {
    FaultSpec {
        at,
        node: AssetId(node),
        effect,
    }
}

/// The fixtures, by name, each with the record it pins.
fn fixtures() -> Vec<(&'static str, LocalRecord)> {
    let mut out = Vec::new();

    // 1. The 24-job split under greedy pull: E's first decision with an offer on its menu.
    let sc = oal_conformance::split24(&[]);
    let recs = records_of(&sc, E, named("greedy_pull"));
    let r = recs
        .iter()
        .find(|r| {
            r.candidates
                .iter()
                .any(|c| matches!(c.action, Action::Offer { .. }))
        })
        .expect("E is offered a neighbour");
    out.push(("split24_first_offer", r.clone()));

    // 2. Job 42, receipt lost, retry-immediately rule: E's second decision at minute 25, raised
    //    by F's advert, with a copy to F, a query to D, and defer on the menu.
    let sc = oal_scenario::load(
        &oal_scenario::scenarios_dir().join("job42.toml"),
        &["hidden=receipt".to_string()],
    )
    .expect("job42 resolves")
    .scenario;
    let recs = records_of(&sc, E, named("retry_immediately"));
    let at25: Vec<_> = recs.iter().filter(|r| r.now == Time::mins(25)).collect();
    out.push(("job42_minute25", at25[1].clone()));

    // 3. A paused self: E throttled to zero at 5 s, a second job released at 10 s.
    let mut sc = pair(Time::ZERO, true).build();
    let mut second = sc.jobs[0].clone();
    second.id = oal_core::JobId(2);
    second.release = Time::secs(10);
    sc.jobs.push(second);
    sc.private.faults = vec![fault(Time::secs(5), E, FaultEffect::Throttle { ppm: 0 })];
    let recs = records_of(&sc, E, named("local_only"));
    let r = recs
        .iter()
        .find(|r| r.own.service == Dur::MAX)
        .expect("E decides while paused");
    out.push(("paused_self", r.clone()));

    // 4. A paused peer: D enters safe mode at 1 s; E's job is released at 10 s.
    let mut sc = pair(Time::secs(10), true).build();
    sc.private.faults = vec![fault(
        Time::secs(1),
        D,
        FaultEffect::Mode {
            mode: Mode::Safe,
            config_gen: 2,
        },
    )];
    let recs = records_of(&sc, E, named("local_only"));
    let r = recs
        .iter()
        .find(|r| {
            r.peers[0]
                .advert
                .as_ref()
                .is_some_and(|a| a.service == Dur::MAX)
        })
        .expect("E decides on D's paused advert");
    out.push(("paused_peer", r.clone()));

    // 5. No known route: E has no ground contact and D knows none either.
    let sc = pair(Time::secs(10), false).build();
    let recs = records_of(&sc, E, named("local_only"));
    let r = recs
        .iter()
        .find(|r| r.peers[0].advert.is_some())
        .expect("E decides with D's advert");
    out.push(("no_route", r.clone()));

    // 6. At the bounds: E with five neighbours (four in the record, one logged as overflow),
    //    one offer outstanding without a receipt, and the fullest menu the rules build: run
    //    here, three offers, a query and defer.
    out.push(("bounds", bounds_record()));
    out
}

fn bounds_record() -> LocalRecord {
    let h = Time::secs(700);
    let mut b = Builder::new("bounds", h);
    b.compute(E, "E", 95, 1, 4).ground(G, "G", 4);
    for i in 0..5u32 {
        b.compute(10 + i, &format!("P{i}"), 60, 1, 4);
        // P0 is far: its receipt is still on the way when E's receipt timer fires.
        let delay = if i == 0 { Dur::secs(40) } else { Dur::ZERO };
        b.link(E, 10 + i, 1_000_000, delay, &[(Time::ZERO, h)]);
    }
    let contacts = [
        (Time::secs(600), Time::secs(630)),
        (Time::secs(660), Time::secs(690)),
    ];
    b.link(E, G, 1_000_000, Dur::ZERO, &contacts);
    for (opens, closes) in contacts {
        b.forecast(E, G, opens, closes, 1_000_000);
    }
    b.job(1, E, Time::secs(30), Time::secs(630), 5_000_000, 1_000_000);
    let sc = b.build();
    // E offers the job to P0 once, then waits. Aliases are a seed-keyed permutation, not
    // declaration order, so P0 is found by what E can see of it: the only 40 s link.
    let rule: Pick = |r| {
        if r.attempts.is_empty() {
            let far = r
                .peers
                .iter()
                .find(|p| p.delay == Dur::secs(40))
                .expect("P0 has an alias in E's record")
                .alias;
            first_action(
                r,
                |a| matches!(a, Action::Offer { peer, .. } if *peer == far),
            )
            .unwrap_or_else(Choice::abstain)
        } else {
            first_action(r, |a| *a == Action::Defer).unwrap()
        }
    };
    let recs = records_of(&sc, E, by_rule(rule));
    recs.iter()
        .max_by_key(|r| {
            (
                r.candidates.len(),
                r.attempts.len(),
                std::cmp::Reverse(r.now),
            )
        })
        .expect("E decides")
        .clone()
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oal-contract/fixtures/records")
}

#[test]
fn the_record_fixtures_are_what_the_engine_emits() {
    let fixtures = fixtures();
    let bless = std::env::var_os("OAL_BLESS").is_some();
    if bless {
        std::fs::create_dir_all(dir()).unwrap();
    }
    for (name, r) in &fixtures {
        r.validate().unwrap();
        let files = [
            (format!("{name}.json"), format!("{}\n", to_json(r))),
            (format!("{name}.txt"), to_text(r)),
            (format!("{name}.tensors.json"), tensors_json(&to_tensors(r))),
        ];
        for (file, want) in files {
            let path = dir().join(&file);
            if bless {
                std::fs::write(&path, &want).unwrap();
            } else {
                let got = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("{file}: {e}; rerun with OAL_BLESS=1"));
                assert_eq!(got, want, "{file} is stale; rerun with OAL_BLESS=1");
            }
        }
    }
}

#[test]
fn the_fixtures_cover_the_cases_a_consumer_must_handle() {
    let f = fixtures();
    let get = |n: &str| &f.iter().find(|(name, _)| *name == n).unwrap().1;
    let paused_self = get("paused_self");
    assert_eq!(paused_self.own.throttle_ppm, 0);
    assert!(paused_self
        .candidates
        .iter()
        .any(|c| c.action == Action::RunLocal && c.estimate.finish.is_none()));
    let paused_peer = get("paused_peer");
    assert!(paused_peer
        .candidates
        .iter()
        .any(|c| c.action.peer().is_some() && c.estimate.finish.is_none()));
    let no_route = get("no_route");
    assert_eq!(oal_contract::estimate::route(no_route).eta(), None);
    assert!(no_route
        .candidates
        .iter()
        .all(|c| c.estimate.slack.is_none()));
    let job42 = get("job42_minute25");
    assert_eq!(job42.now, Time::mins(25));
    let names: Vec<_> = job42.candidates.iter().map(|c| c.action.name()).collect();
    assert_eq!(names, ["offer", "query", "defer"]);
    let bounds = get("bounds");
    assert_eq!(bounds.peers.len(), oal_contract::MAX_PEERS);
    assert_eq!(bounds.forecasts.len(), oal_contract::MAX_FORECASTS);
    let names: Vec<_> = bounds.candidates.iter().map(|c| c.action.name()).collect();
    assert_eq!(
        names,
        ["run_local", "offer", "offer", "offer", "query", "defer"]
    );
}
