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
        let b = feasibility_bound(sc).expect("the cut starts at the epoch");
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
        let b = feasibility_bound(sc).expect("the cut starts at the epoch");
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
    assert!(greedy <= feasibility_bound(sc).unwrap().on_time_value);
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

/// The stale-advert treatment varies the age of the stale peer's advert, never whether the
/// peer can be used: at the epoch the holder already holds the stale peer's genuine advert,
/// sampled at minus the age, and the peer is on its first menu in every age regime with the
/// same payload. Before the fix the first advert was itself delayed by the age, so at 180 s
/// the peer was missing from every menu for the first three minutes.
#[test]
fn the_stale_peer_is_on_the_holders_menu_from_the_epoch_at_every_age() {
    let f = family("stale_adverts");
    for seed in seeds(Split::Dev, 10) {
        let mut payloads = Vec::new();
        for (r, age) in [
            ("age_2s", 2),
            ("age_30s", 30),
            ("age_90s", 90),
            ("age_180s", 180),
        ] {
            let ep = f.episode(r, seed).unwrap();
            let sc = &ep.loaded.scenario;
            let holder = ep.roles.assets[&ep.roles.holders[0]];
            let stale = oal_contract::AssetId(ep.roles.assets[ep.roles.stale.as_ref().unwrap()]);
            assert!(
                sc.epoch_adverts
                    .iter()
                    .any(|a| a.sender == stale && a.to.0 == holder),
                "{r} {seed}: the holder holds no epoch advert from the stale peer"
            );
            let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
            let oal_core::Boundary::Decisions(reqs) = e.advance().unwrap() else {
                panic!("{r} {seed}: no decision at the epoch");
            };
            let q = reqs
                .iter()
                .find(|q| q.key.node.0 == holder)
                .unwrap_or_else(|| panic!("{r} {seed}: the holder decides at the epoch"));
            let dated: Vec<_> = q
                .record
                .peers
                .iter()
                .filter_map(|p| p.advert.as_ref().map(|a| (p.alias, a)))
                .filter(|(_, a)| a.sampled == oal_contract::Time::secs(-age))
                .collect();
            assert_eq!(dated.len(), 1, "{r} {seed}: one advert sampled at -{age} s");
            let (alias, adv) = dated[0];
            assert_eq!(adv.received, oal_contract::Time::ZERO, "{r} {seed}");
            assert!(
                q.record.candidates.iter().any(|c| c.action
                    == oal_contract::Action::Offer {
                        peer: alias,
                        duplicate: false
                    }),
                "{r} {seed}: the stale peer is not offered"
            );
            let mut a = adv.clone();
            a.sampled = oal_contract::Time::ZERO;
            payloads.push(format!("{a:?}"));
        }
        assert!(
            payloads.windows(2).all(|w| w[0] == w[1]),
            "{seed}: the advert payload depends on the age: {payloads:#?}"
        );
    }
}

/// Figure A2's funnel (protocol amendment 5) is linked by attempt and nests: each job of J is
/// counted once per stage; accepted (qualifying on-time credit, the split value) lies within
/// staged by the deadline, which lies within finished inside the cut; staged by the cut end
/// lies within finished. Under relay return a result handed to the relay, or held at the
/// returner, is staged. Before the fix staged counted only results queued straight to ground
/// (0 under relay return) and accepted counted every on-time credit, so it exceeded finished.
#[test]
fn the_funnel_is_linked_by_attempt_and_nests_in_every_family() {
    let mut fams = families();
    fams.extend(Family::load_dir(&families_dir().join("prereg-a")).expect("A families load"));
    let mut units = Vec::new();
    for f in &fams {
        let seeds_here = if f.name.starts_with("prereg_") {
            vec![10_000, 10_001]
        } else {
            seeds(Split::Dev, 2)
        };
        for r in &f.regimes {
            for s in &seeds_here {
                units.push((f, r.label.clone(), *s));
            }
        }
    }
    let out = par_map(&units, |(f, regime, seed)| {
        let Ok(ep) = f.episode(regime, *seed) else {
            return (Vec::new(), (f.name.clone(), 0u64, 0u64));
        };
        let sc = &ep.loaded.scenario;
        let mut bad = Vec::new();
        let (mut staged, mut late) = (0u64, 0u64);
        for p in ["local_only", "greedy_pull", "edf_pull", "earliest_delivery"] {
            let at = format!("{}/{regime}/{seed} {p}", f.name);
            let spec = Spec::parse(p).unwrap();
            let mut e = Engine::new(sc, *seed, Capture::Off).unwrap();
            run_observed(&mut e, |_| spec.build()).unwrap();
            let s = oal_eval::summarize(&e);
            let fu = oal_eval::funnel(&e, &s.cohort);
            let sub = |a: &std::collections::BTreeSet<_>, b: &std::collections::BTreeSet<_>| {
                a.is_subset(b)
            };
            if !(sub(&fu.staged, &fu.finished)
                && sub(&fu.staged, &fu.staged_by_deadline)
                && sub(&fu.staged_by_deadline, &fu.finished)
                && sub(&fu.accepted, &fu.staged_by_deadline))
            {
                bad.push(format!("{at}: the funnel does not nest: {fu:?}"));
            }
            if s.value_accepted != s.split_value || s.value_on_time < s.value_accepted {
                bad.push(format!(
                    "{at}: accepted {} split {} on time {}",
                    s.value_accepted, s.split_value, s.value_on_time
                ));
            }
            let late_here = fu.accepted.difference(&fu.staged).count() as u64;
            if s.value_accepted_staged_after_cut != late_here {
                bad.push(format!("{at}: late staging {late_here} miscounted"));
            }
            if (s.value_finished, s.value_staged, s.value_staged_by_deadline)
                != (
                    fu.finished.len() as u64,
                    fu.staged.len() as u64,
                    fu.staged_by_deadline.len() as u64,
                )
            {
                bad.push(format!("{at}: funnel values disagree with its sets"));
            }
            staged += s.value_staged;
            late += late_here;
        }
        (bad, (f.name.clone(), staged, late))
    });
    let bad: Vec<String> = out.iter().flat_map(|(b, _)| b.clone()).collect();
    assert!(bad.is_empty(), "{bad:#?}");
    // Relay return: results reach the relay or wait at the returner inside the cut.
    for relay in ["competing_relay", "prereg_a3"] {
        let staged: u64 = out
            .iter()
            .filter(|(_, (n, _, _))| n == relay)
            .map(|(_, (_, s, _))| s)
            .sum();
        assert!(staged > 0, "{relay}: nothing staged under relay return");
    }
}

/// Direct split-episode construction (`Family::episode_direct`, `Family::scenario_with`,
/// `DirectEpisode::digests_for`) produces the exact same resolved scenario, manifest digests,
/// exogenous digests, role map and draws as the TOML text path (`Family::episode`) over 500
/// development parents of every split family.
#[test]
fn direct_and_text_episode_paths_match_over_500_dev_parents_of_every_family() {
    let dir = families_dir();
    let subdirs = [
        dir.clone(),
        dir.join("prereg-a"),
        dir.join("prereg-a/eval"),
        dir.join("explore-forecast"),
        dir.join("prereg-f"),
    ];
    let mut fams = Vec::new();
    for d in &subdirs {
        if d.exists() {
            fams.extend(Family::load_dir(d).expect("split families load"));
        }
    }
    assert!(
        fams.len() >= 15,
        "expected all split families, got {}",
        fams.len()
    );
    let dev = seeds(Split::Dev, 500);
    let policies = [
        "local_only",
        "edf_pull",
        "resource_aware[soc_guard=0.1,soc_pen=60,temp_guard=5000,temp_pen=60]",
    ];
    let uncut = [("cut", toml::Value::String("uncut".into()))];

    let errors = par_map(&fams, |f| {
        let mut errs = Vec::new();
        for (idx, &seed) in dev.iter().enumerate() {
            let regime = &f.regimes[idx % f.regimes.len()].label;
            let at = format!("{}/{regime}/{seed}", f.name);
            let direct = f.episode_direct(regime, seed);
            let text = f.episode(regime, seed);
            match (direct, text) {
                (Ok(d), Ok(t)) => {
                    let d_sc = serde_json::to_vec(&d.loaded.scenario).unwrap();
                    let t_sc = serde_json::to_vec(&t.loaded.scenario).unwrap();
                    if d_sc != t_sc {
                        errs.push(format!("{at}: resolved scenario differs"));
                    }
                    if d.loaded.digests != t.loaded.digests {
                        errs.push(format!(
                            "{at}: digests differ: direct={:?} text={:?}",
                            d.loaded.digests, t.loaded.digests
                        ));
                    }
                    if d.loaded.policy != t.loaded.policy
                        || d.loaded.capture != t.loaded.capture
                        || d.exo != t.exo
                        || d.roles != t.roles
                        || d.draws != t.draws
                        || d.cut != t.cut
                        || d.outage_s != t.outage_s
                        || d.jobs != t.jobs
                        || d.success_floor_ppm != t.success_floor_ppm
                    {
                        errs.push(format!("{at}: episode metadata differs"));
                    }
                    for p in policies {
                        let dd = d.digests_for(p);
                        let td = t.manifest_for(p).digests();
                        if dd != td {
                            errs.push(format!("{at} {p}: digests_for differs"));
                        }
                    }
                    if idx % 10 == 0 && d.cut != "uncut" {
                        let ds = f.scenario_with(regime, seed, &uncut);
                        let ts = f.episode_with(regime, seed, &uncut);
                        match (ds, ts) {
                            (Ok(ds), Ok(ts)) => {
                                if serde_json::to_vec(&ds).unwrap()
                                    != serde_json::to_vec(&ts.loaded.scenario).unwrap()
                                {
                                    errs.push(format!("{at}: uncut scenario_with differs"));
                                }
                            }
                            (Err(a), Err(b)) => {
                                if a.reason != b.reason {
                                    errs.push(format!(
                                        "{at}: uncut rejection differs: {} vs {}",
                                        a.reason, b.reason
                                    ));
                                }
                            }
                            (a, b) => errs.push(format!(
                                "{at}: uncut ok/err mismatch: {} vs {}",
                                a.is_ok(),
                                b.is_ok()
                            )),
                        }
                    }
                    if idx == 0 {
                        let spec = Spec::parse("edf_pull").unwrap();
                        let mut ed = Engine::new(&d.loaded.scenario, seed, Capture::Off).unwrap();
                        let mut et = Engine::new(&t.loaded.scenario, seed, Capture::Off).unwrap();
                        ed.run(|_| spec.build()).unwrap();
                        et.run(|_| spec.build()).unwrap();
                        if ed.digest() != et.digest() {
                            errs.push(format!("{at}: engine digest differs"));
                        }
                    }
                }
                (Err(a), Err(b)) => {
                    // The sweep writes the reason into its rejected list.
                    if a.reason != b.reason {
                        errs.push(format!(
                            "{at}: rejection differs: direct={} text={}",
                            a.reason, b.reason
                        ));
                    }
                }
                (a, b) => errs.push(format!(
                    "{at}: ok/err mismatch: direct={} text={}",
                    a.is_ok(),
                    b.is_ok()
                )),
            }
            if errs.len() >= 5 {
                break;
            }
        }
        errs
    });
    let all_errs: Vec<String> = errors.into_iter().flatten().collect();
    assert!(all_errs.is_empty(), "{all_errs:#?}");
}

#[test]
fn diagnostic_retention_matches_full_ledger_across_families() {
    let mut fams = families();
    fams.extend(Family::load_dir(&families_dir().join("prereg-a")).expect("prereg-a"));
    let seed = seeds(Split::Dev, 1)[0];
    let spec = Spec::parse("edf_pull").unwrap();
    for f in &fams {
        let regime = &f.regimes[0].label;
        let Ok(ep) = f.episode_direct(regime, seed) else {
            continue;
        };
        let sc = &ep.loaded.scenario;
        let mut full = Engine::new(sc, seed, Capture::Off).unwrap();
        let obs_full = run_observed(&mut full, |_| spec.build()).unwrap();
        let d_full = oal_eval::diagnose(&full, &obs_full);

        let mut lean = Engine::new(sc, seed, Capture::Off).unwrap();
        lean.set_retention(oal_eval::diagnostics::diagnostic_retention());
        let obs_lean = run_observed(&mut lean, |_| spec.build()).unwrap();
        let d_lean = oal_eval::diagnose(&lean, &obs_lean);

        assert_eq!(lean.digest(), full.digest(), "{}/{regime}", f.name);
        assert_eq!(d_lean, d_full, "{}/{regime}", f.name);
    }
}
