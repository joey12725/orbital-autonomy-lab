//! The estimator is total through the engine: a compute scale of 0, on the deciding node or on
//! a neighbour it can offer to, gives candidates with no estimate and never aborts the run.
//!
//! Three causes set a scale to 0: a `Throttle` to 0, safe mode, and the payload shed at the
//! power reserve. Each scenario below once panicked with "time overflow" while E's record was
//! being built (kernel review: causality-1, accounting-3, boundary-estimator-overflow-on-stall).

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Dur, LocalRecord, Mode, Policy, Time, REFERENCE_JOB_WORK};
use oal_core::fixture::Builder;
use oal_core::{Capture, Constraint, Engine, FaultEffect, FaultSpec, JobId, JobSpec, Scenario};
use std::sync::{Arc, Mutex};

const E: u32 = 42;
const D: u32 = 999;
const G: u32 = 0xF000_0000;

/// E (95 s per job) and D (60 s per job) linked for the whole run, E's return contact with G at
/// 600-630 s, and job 1 on E released at `release`.
fn pair(release: Time) -> Scenario {
    let h = Time::secs(700);
    let all = [(Time::ZERO, h)];
    let mut b = Builder::new("pair", h);
    b.compute(E, "E", 95, 1, 4)
        .compute(D, "D", 60, 1, 4)
        .ground(G, "G", 4);
    b.link(E, D, 1_000_000, Dur::ZERO, &all);
    b.link(
        E,
        G,
        1_000_000,
        Dur::ZERO,
        &[(Time::secs(600), Time::secs(630))],
    );
    b.forecast(E, G, Time::secs(600), Time::secs(630), 1_000_000);
    b.job(1, E, release, Time::secs(630), 5_000_000, 1_000_000);
    b.build()
}

fn second_job(sc: &mut Scenario, release: Time) {
    sc.jobs.push(JobSpec {
        id: JobId(2),
        input_bytes: 5_000_000,
        result_bytes: 1_000_000,
        work: REFERENCE_JOB_WORK,
        release,
        deadline: Time::secs(630),
        value: 1,
        holder: AssetId(E),
        model_version: 1,
    });
}

fn fault(at: Time, node: u32, effect: FaultEffect) -> FaultSpec {
    FaultSpec {
        at,
        node: AssetId(node),
        effect,
    }
}

/// Runs to the end with `policy` on every node and returns every record E was shown.
fn run_seeing_e(sc: &Scenario, policy: &str) -> Vec<LocalRecord> {
    let seen: Arc<Mutex<Vec<LocalRecord>>> = Arc::default();
    let mut e = Engine::new(sc, 1, Capture::Off).expect("valid scenario");
    e.run(|info| {
        let mut inner = oal_policy::by_name(policy).expect("known policy");
        let seen = seen.clone();
        let keep = info.asset == AssetId(E);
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
    assert!(!recs.is_empty(), "E decided at least once");
    recs
}

/// E's records in which E itself was paused, with the RunLocal entry each shows.
fn paused_self_run_local(
    recs: &[LocalRecord],
) -> Vec<(&LocalRecord, Option<&oal_contract::Candidate>)> {
    recs.iter()
        .filter(|r| r.own.service == Dur::MAX)
        .map(|r| {
            (
                r,
                r.candidates.iter().find(|c| c.action == Action::RunLocal),
            )
        })
        .collect()
}

/// Asserts E saw D (alias p0) paused and that the offer to D carried no estimate.
fn assert_paused_peer_offer_has_no_estimate(recs: &[LocalRecord]) {
    let paused: Vec<_> = recs
        .iter()
        .filter(|r| {
            r.peers[0]
                .advert
                .as_ref()
                .is_some_and(|a| a.service == Dur::MAX)
        })
        .collect();
    assert!(!paused.is_empty(), "E decided on D's paused advert");
    for r in paused {
        let offer = r
            .candidates
            .iter()
            .find(|c| matches!(c.action, Action::Offer { peer, .. } if peer.0 == 0))
            .expect("the offer to a paused peer stays on the menu");
        let e = &offer.estimate;
        assert_eq!((e.finish, e.staged, e.slack), (None, None, None));
        assert!(e.info_age.is_some());
    }
}

#[test]
fn a_holder_throttled_to_zero_decides_with_run_local_and_no_estimate() {
    let mut sc = pair(Time::ZERO);
    second_job(&mut sc, Time::secs(10));
    sc.private.faults = vec![fault(Time::secs(5), E, FaultEffect::Throttle { ppm: 0 })];
    let recs = run_seeing_e(&sc, "local_only");
    let paused = paused_self_run_local(&recs);
    assert!(!paused.is_empty(), "E decided while throttled to zero");
    for (r, local) in paused {
        assert_eq!(r.own.throttle_ppm, 0);
        assert_eq!(r.own.mode, Mode::Nominal);
        let e = &local
            .expect("run_local stays on the menu in nominal mode")
            .estimate;
        assert_eq!((e.finish, e.staged, e.slack), (None, None, None));
    }
}

#[test]
fn a_neighbour_throttled_to_zero_is_offered_with_no_estimate() {
    let mut sc = pair(Time::secs(10));
    sc.private.faults = vec![fault(Time::secs(1), D, FaultEffect::Throttle { ppm: 0 })];
    let recs = run_seeing_e(&sc, "greedy_pull");
    assert_paused_peer_offer_has_no_estimate(&recs);
}

#[test]
fn a_neighbour_in_safe_mode_is_offered_with_no_estimate() {
    let mut sc = pair(Time::secs(10));
    sc.private.faults = vec![fault(
        Time::secs(1),
        D,
        FaultEffect::Mode {
            mode: Mode::Safe,
            config_gen: 2,
        },
    )];
    let recs = run_seeing_e(&sc, "local_only");
    assert_paused_peer_offer_has_no_estimate(&recs);
}

#[test]
fn a_holder_shed_at_the_power_reserve_decides_with_no_estimate() {
    let mut sc = pair(Time::secs(20));
    sc.treatments.power = Constraint::Modelled;
    for n in &mut sc.nodes {
        if n.asset == AssetId(E) {
            // A 1 J battery on a 100 mW bus with no solar input and a 50 % reserve: E reaches
            // the reserve at 5 s and sheds its payload.
            n.hardware.battery_uj = 1_000_000;
            n.hardware.bus_mw = 100;
            n.hardware.reserve_ppm = 500_000;
        }
    }
    let recs = run_seeing_e(&sc, "local_only");
    let paused = paused_self_run_local(&recs);
    assert!(!paused.is_empty(), "E decided while shed");
    for (r, local) in paused {
        assert_eq!(r.own.throttle_ppm, 0);
        if let Some(c) = local {
            let e = &c.estimate;
            assert_eq!((e.finish, e.staged, e.slack), (None, None, None));
        }
    }
}
