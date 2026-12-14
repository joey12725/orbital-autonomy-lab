//! Scenario families: pairing, controls, role rotation, validity and the feasibility bound.
//!
//! Every number checked here is simulated on synthetic scenarios.

use oal_core::ledger::RecordKind;
use oal_core::{Capture, Engine, Scenario};
use oal_eval::{diagnose, feasibility_bound, run_observed, Diagnostics};
use oal_policy::rules::RULES;
use oal_policy::Spec;
use oal_scenario::families::{families_dir, seeds, Family, Split};
use oal_scenario::split_gen::Episode;
use std::collections::BTreeMap;

/// Seeds per family and regime for the sweeping checks.
const SEEDS: u64 = 50;

/// The ablated variants checked alongside the six rules.
const ABLATED: [&str; 2] = ["greedy_pull+no_msgs", "earliest_delivery+no_fresh"];

fn families() -> Vec<Family> {
    Family::load_dir(&families_dir()).expect("families load")
}

fn family(name: &str) -> Family {
    families()
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("family `{name}` exists"))
}

fn run(sc: &Scenario, spec: &str, seed: u64) -> (Diagnostics, String, Result<(), String>) {
    let spec = Spec::parse(spec).expect("spec parses");
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    let obs = run_observed(&mut e, |_| spec.build()).expect("episode runs");
    let inv = e.check_invariants().map_err(|v| format!("{v:?}"));
    (diagnose(&e, &obs), e.digest().to_string(), inv)
}

/// Exogenous ledger events: windows, faults and releases, with their times.
fn exogenous_events(sc: &Scenario, spec: &str, seed: u64) -> Vec<String> {
    let spec = Spec::parse(spec).unwrap();
    let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
    run_observed(&mut e, |_| spec.build()).unwrap();
    e.ledger()
        .records()
        .iter()
        .filter(|r| {
            matches!(
                r.kind,
                RecordKind::JobReleased
                    | RecordKind::WindowOpened
                    | RecordKind::WindowClosed
                    | RecordKind::FaultApplied
            )
        })
        .map(|r| format!("{:?} {:?} {:?} {:?}", r.time, r.kind, r.actor, r.subject))
        .collect()
}

/// Runs `f` over `items` on every available core, keeping input order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(items.len().max(1));
    let chunk = items.len().div_ceil(n).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("worker thread"))
            .collect()
    })
}

#[test]
fn every_family_parses_and_regime_probabilities_sum_to_one() {
    let fams = families();
    assert!(fams.len() >= 12, "found {} families", fams.len());
    for f in &fams {
        let p: f64 = f.regimes.iter().map(|r| r.probability).sum();
        assert!(
            (p - 1.0).abs() < 1e-6,
            "{}: probabilities sum to {p}",
            f.name
        );
        assert!(!f.regimes.is_empty());
    }
}

#[test]
fn paired_runs_share_every_exogenous_draw_across_policies() {
    // The policy is chosen after generation, so every policy sees the same scenario: equal
    // exogenous digests, equal non-policy manifest blocks, equal exogenous ledger events.
    for name in [
        "outage",
        "stale_adverts",
        "lost_receipts",
        "competing_relay",
        "rejoin",
    ] {
        let f = family(name);
        for r in &f.regimes {
            for seed in seeds(Split::Dev, 3) {
                let ep = f.episode(&r.label, seed).unwrap();
                let sc = &ep.loaded.scenario;
                let base = exogenous_events(sc, "local_only", seed);
                assert!(!base.is_empty());
                let d0 = ep.manifest_for("local_only").digests();
                for p in RULES.iter().skip(1) {
                    let d = ep.manifest_for(p).digests();
                    assert_eq!(d.scenario, d0.scenario);
                    assert_eq!(d.population, d0.population);
                    assert_eq!(d.fidelity, d0.fidelity);
                    assert_ne!(d.policy, d0.policy, "{p}: the policy block names the rule");
                    assert_eq!(
                        exogenous_events(sc, p, seed),
                        base,
                        "{name}/{} seed {seed}: {p} changed an exogenous event",
                        r.label
                    );
                }
            }
        }
    }
}

fn episodes_for(name: &str, seed: u64) -> Vec<Episode> {
    let f = family(name);
    f.regimes
        .iter()
        .map(|r| f.episode(&r.label, seed).unwrap())
        .collect()
}

#[test]
fn single_factor_regimes_differ_only_in_their_factor() {
    // (family, which exogenous digests may differ between regimes)
    let cases: [(&str, &[&str]); 5] = [
        ("resource_treatment", &[]),
        ("stale_adverts", &["faults"]),
        ("lost_receipts", &["faults"]),
        ("size_ratio", &["arrivals"]),
        ("asymmetric_links", &["capacity"]),
    ];
    for (name, varying) in cases {
        for seed in seeds(Split::Dev, 5) {
            let eps = episodes_for(name, seed);
            let first = &eps[0].exo;
            for ep in &eps[1..] {
                let pairs = [
                    ("schedule", first.schedule, ep.exo.schedule),
                    ("arrivals", first.arrivals, ep.exo.arrivals),
                    ("placement", first.placement, ep.exo.placement),
                    ("faults", first.faults, ep.exo.faults),
                    ("capacity", first.capacity, ep.exo.capacity),
                ];
                for (part, a, b) in pairs {
                    if !varying.contains(&part) {
                        assert_eq!(a, b, "{name}/{} seed {seed}: {part} differs", ep.regime);
                    }
                }
                assert_eq!(ep.roles, eps[0].roles, "{name} seed {seed}: roles differ");
                assert_eq!(ep.jobs, eps[0].jobs, "{name} seed {seed}: cohort differs");
            }
        }
    }
}

#[test]
fn seed_lists_are_disjoint_and_episodes_are_keyed_by_seed() {
    let dev = seeds(Split::Dev, 100);
    let test = seeds(Split::Test, 100);
    assert!(dev.iter().all(|s| !test.contains(s)));
    let f = family("role_rotation");
    let a = f.episode("concentrated", dev[3]).unwrap();
    let b = f.episode("concentrated", dev[3]).unwrap();
    assert_eq!(a.exo, b.exo);
    assert_eq!(a.manifest.digests(), b.manifest.digests());
    assert_eq!(a.draws, b.draws);
    // The parent seed and family travel with the scenario itself.
    assert_eq!(
        a.loaded.scenario.name,
        format!("role_rotation/concentrated/{}", dev[3])
    );
    assert_eq!((a.family.as_str(), a.seed), ("role_rotation", dev[3]));
}

#[test]
fn the_impossible_control_scores_zero_for_every_rule() {
    let f = family("controls");
    let units: Vec<u64> = seeds(Split::Dev, 20);
    let out = par_map(&units, |&seed| {
        let ep = f.episode("impossible", seed).unwrap();
        let sc = &ep.loaded.scenario;
        let b = feasibility_bound(sc);
        let mut v = vec![("bound".to_string(), b.on_time_value, b.split_value)];
        for p in RULES {
            let (d, _, inv) = run(sc, p, seed);
            assert!(inv.is_ok(), "{p} seed {seed}: {inv:?}");
            assert!(d.offered_value > 0);
            v.push((p.to_string(), d.on_time_value, d.split_value));
        }
        v
    });
    for v in out.into_iter().flatten() {
        assert_eq!((v.1, v.2), (0, 0), "{} delivered on time", v.0);
    }
}

#[test]
fn the_uncut_control_never_scores_a_rule_below_local_only() {
    // With the return contact open throughout, every result that reaches ground before the
    // deadline is on time; local-only computation is always available to the other rules too.
    let f = family("controls");
    let units: Vec<u64> = seeds(Split::Dev, 30);
    let out = par_map(&units, |&seed| {
        let ep = f.episode("uncut", seed).unwrap();
        assert_eq!(ep.cut, "uncut");
        let sc = &ep.loaded.scenario;
        let (local, _, _) = run(sc, "local_only", seed);
        let mut bad = Vec::new();
        for p in RULES {
            let (d, _, inv) = run(sc, p, seed);
            assert!(inv.is_ok(), "{p} seed {seed}: {inv:?}");
            if d.on_time_value < local.on_time_value {
                bad.push(format!(
                    "{p} seed {seed}: {} < local {}",
                    d.on_time_value, local.on_time_value
                ));
            }
            if d.unrecovered_value != d.offered_value - d.on_time_value {
                bad.push(format!("{p} seed {seed}: unrecovered value does not match"));
            }
            if d.on_time_value == 0 {
                bad.push(format!("{p} seed {seed}: nothing on time without a cut"));
            }
        }
        bad
    });
    let bad: Vec<String> = out.into_iter().flatten().collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn role_rotation_moves_holders_returners_and_peer_order() {
    let f = family("role_rotation");
    let mut holder: BTreeMap<String, usize> = BTreeMap::new();
    let mut returner: BTreeMap<String, usize> = BTreeMap::new();
    let mut bridge: BTreeMap<String, usize> = BTreeMap::new();
    let mut bottleneck: BTreeMap<String, usize> = BTreeMap::new();
    let mut orders = std::collections::BTreeSet::new();
    let n = 60;
    for seed in seeds(Split::Dev, n) {
        let ep = f.episode("concentrated", seed).unwrap();
        assert_eq!(ep.roles.holders.len(), 1);
        *holder.entry(ep.roles.holders[0].clone()).or_default() += 1;
        *returner.entry(ep.roles.returner.clone()).or_default() += 1;
        *bridge.entry(ep.roles.bridge.clone()).or_default() += 1;
        *bottleneck.entry(ep.roles.bottleneck.clone()).or_default() += 1;
        let links: Vec<(u32, u32)> = ep
            .loaded
            .scenario
            .links
            .iter()
            .map(|l| (l.a.0, l.b.0))
            .collect();
        orders.insert(links);
    }
    for (what, m) in [
        ("holder", &holder),
        ("returner", &returner),
        ("bridge", &bridge),
        ("bottleneck", &bottleneck),
    ] {
        assert_eq!(m.len(), 3, "{what} visits every island node: {m:?}");
        assert!(
            m.values().all(|&c| c >= n as usize / 6),
            "{what} is not roughly balanced: {m:?}"
        );
    }
    assert!(
        orders.len() > 10,
        "link order (and so peer aliases) rotates"
    );

    // Spread placement gives every island node inputs.
    let ep = f.episode("spread", seeds(Split::Dev, 1)[0]).unwrap();
    assert_eq!(ep.roles.holders, vec!["D", "E", "F"]);
}

#[test]
fn every_family_episode_is_valid_or_rejected_with_a_reason() {
    let mut units = Vec::new();
    for f in families() {
        for r in &f.regimes {
            for seed in seeds(Split::Dev, SEEDS) {
                units.push((f.name.clone(), r.label.clone(), seed));
            }
        }
    }
    let fams: BTreeMap<String, Family> = families()
        .into_iter()
        .map(|f| (f.name.clone(), f))
        .collect();
    let out = par_map(&units, |(name, regime, seed)| {
        match fams[name].episode(regime, *seed) {
            Ok(ep) => {
                assert!(ep.jobs > 0, "{name}/{regime} {seed}: empty cohort");
                assert!(ep.loaded.scenario.jobs.len() >= ep.jobs);
                Engine::new(&ep.loaded.scenario, *seed, Capture::Off)
                    .unwrap_or_else(|e| panic!("{name}/{regime} {seed}: {e}"));
                None
            }
            Err(r) => {
                assert!(!r.reason.trim().is_empty());
                Some(format!("{name}/{regime} {seed}: {}", r.reason))
            }
        }
    });
    let rejected: Vec<String> = out.into_iter().flatten().collect();
    // The shipped families are drawn so that rejection does not happen; a rejection here
    // would bias the comparison toward easier draws.
    assert!(rejected.is_empty(), "{rejected:#?}");

    // A bad parameter is rejected with a reason, not a panic or a silent default.
    let f = family("outage");
    for (k, v) in [
        ("outage_s", toml::Value::Integer(0)),
        ("cut", toml::Value::String("sideways".into())),
        ("holder_role", toml::Value::String("Q".into())),
    ] {
        let r = f
            .episode_with("outage_2m", 1_000_000, &[(k, v)])
            .unwrap_err();
        assert!(!r.reason.is_empty(), "{k}");
    }
}

#[test]
fn no_rule_exceeds_the_feasibility_bound_on_fifty_seeds_per_family() {
    let fams = families();
    let mut units = Vec::new();
    for f in &fams {
        for r in &f.regimes {
            for seed in seeds(Split::Dev, SEEDS) {
                units.push((f, r.label.clone(), seed));
            }
        }
    }
    let policies: Vec<&str> = RULES.iter().copied().chain(ABLATED).collect();
    let out = par_map(&units, |(f, regime, seed)| {
        let ep = f.episode(regime, *seed).unwrap();
        let sc = &ep.loaded.scenario;
        let b = feasibility_bound(sc);
        let mut bad = Vec::new();
        for p in &policies {
            let (d, _, inv) = run(sc, p, *seed);
            let at = format!("{}/{regime} {seed} {p}", f.name);
            if let Err(e) = inv {
                bad.push(format!("{at}: invariants {e}"));
            }
            if d.hard_violations != 0 {
                bad.push(format!("{at}: {} hard violations", d.hard_violations));
            }
            if d.cohort_jobs != b.cohort_jobs || d.offered_value != b.cohort_value {
                bad.push(format!("{at}: cohort differs from the bound's"));
            }
            if d.split_value > b.split_value {
                bad.push(format!(
                    "{at}: split {} > bound {}",
                    d.split_value, b.split_value
                ));
            }
            if d.on_time_value > b.on_time_value {
                bad.push(format!(
                    "{at}: on time {} > bound {}",
                    d.on_time_value, b.on_time_value
                ));
            }
        }
        bad
    });
    let bad: Vec<String> = out.into_iter().flatten().collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn a_generated_fixture_reproduces_the_split24_ordering() {
    // The fixed rotation from the split fixture: E holds 24 jobs and returns.
    let f = Family::parse(
        "[family]\nversion = 1\nname = \"fixture\"\n[base]\nholder_role = \"E\"\nbridge_role = \"E\"\nreturner_role = \"E\"\nbottleneck_role = \"E\"\nbottleneck_ppm = 1583334\nload_ppm = 1000000\njobs_min = 24\njobs_max = 24\nreturn_capacity_ppm = 1250000\n[[regimes]]\nlabel = \"r\"\nprobability = 1.0\n",
    )
    .unwrap();
    let seed = seeds(Split::Dev, 1)[0];
    let ep = f.episode("r", seed).unwrap();
    let sc = &ep.loaded.scenario;
    let on_time = |p: &str| run(sc, p, seed).0.on_time_value;
    let (local, stat, greedy) = (
        on_time("local_only"),
        on_time("static_split"),
        on_time("greedy_pull"),
    );
    assert!(
        local < stat && stat <= greedy,
        "local {local}, static {stat}, greedy {greedy}"
    );
    assert!(greedy <= feasibility_bound(sc).on_time_value);
}

#[test]
fn reruns_of_a_family_episode_reproduce_the_event_digest() {
    let f = family("competing_relay");
    let seed = seeds(Split::Dev, 2)[1];
    let ep = f.episode("contended", seed).unwrap();
    let a = run(&ep.loaded.scenario, "resource_aware", seed).1;
    let b = run(
        &f.episode("contended", seed).unwrap().loaded.scenario,
        "resource_aware",
        seed,
    )
    .1;
    assert_eq!(a, b);
}
