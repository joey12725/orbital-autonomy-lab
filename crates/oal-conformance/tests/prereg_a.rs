//! Protocol OAL-CPU-01, Experiment A, gate G1: the pre-registered families A1-A3.
//!
//! Checks that the families carry the protocol's numbers, that different parent seeds give
//! different resolved scenarios, that a policy change preserves every exogenous digest and
//! exogenous ledger event, that no family falls back to the fixed `split24` fixture, and that
//! the evaluation variant differs from the development family only by the test-only combined
//! configuration. Development and integration seeds only; every number is simulated.

use oal_core::ledger::RecordKind;
use oal_core::{Capture, Engine, Scenario};
use oal_eval::{diagnose, run_observed, Diagnostics};
use oal_policy::rules::RULES;
use oal_policy::Spec;
use oal_scenario::families::{families_dir, Family};
use oal_scenario::split_gen::Episode;
use oal_scenario::Manifest;
use std::collections::{BTreeMap, BTreeSet};
use toml::Value;

/// Development parents of Experiment A (`experiments/program/seeds.toml`, `split_dev`).
const DEV: std::ops::Range<u64> = 10_000..10_030;
/// Integration seeds (`integration`), used only for the evaluation variant's structure.
const INTEGRATION: std::ops::Range<u64> = 1_000..1_064;
/// The resource-aware grid corners (multipliers 0 and 4 of the 60 s reference service).
const GRID_CORNERS: [&str; 4] = [
    "resource_aware[soc_guard=0.1,soc_pen=0,temp_guard=5000,temp_pen=0]",
    "resource_aware[soc_guard=0.1,soc_pen=0,temp_guard=5000,temp_pen=240]",
    "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=0]",
    "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=240]",
];
const CUTS: [(&str, i64, usize); 3] = [("c02", 120, 6), ("c10", 600, 24), ("c30", 1800, 72)];
const RETURNS: [&str; 4] = ["ample", "scarce", "impossible", "uncut"];

fn load(sub: &str) -> Vec<Family> {
    let mut f = Family::load_dir(&families_dir().join(sub)).expect("prereg families load");
    f.sort_by(|a, b| a.name.cmp(&b.name));
    f
}

fn dev_families() -> Vec<Family> {
    load("prereg-a")
}

fn eval_families() -> Vec<Family> {
    load("prereg-a/eval")
}

fn labels() -> Vec<String> {
    CUTS.iter()
        .flat_map(|(c, _, _)| RETURNS.iter().map(move |r| format!("{c}_{r}")))
        .collect()
}

fn get<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, |v, k| v.get(k))
}

fn arr<'a>(v: &'a Value, path: &str) -> &'a [Value] {
    get(v, path)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn int(v: &Value, key: &str) -> i64 {
    v.get(key)
        .and_then(Value::as_integer)
        .unwrap_or_else(|| panic!("`{key}` is an integer in {v}"))
}

fn draw_i(ep: &Episode, key: &str) -> i64 {
    ep.draws[key]
        .as_i64()
        .unwrap_or_else(|| panic!("draw `{key}` is an integer: {}", ep.draws[key]))
}

fn draw_s<'a>(ep: &'a Episode, key: &str) -> &'a str {
    ep.draws[key]
        .as_str()
        .unwrap_or_else(|| panic!("draw `{key}` is a string: {}", ep.draws[key]))
}

fn run(sc: &Scenario, spec: &str, seed: u64) -> (Diagnostics, Vec<String>) {
    let spec = Spec::parse(spec).expect("spec parses");
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    let obs = run_observed(&mut e, |_| spec.build()).expect("episode runs");
    e.check_invariants().expect("invariants hold");
    let exo = e
        .ledger()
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
        .collect();
    (diagnose(&e, &obs), exo)
}

/// Runs `f` over `items` on at most eight threads, keeping input order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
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
fn three_families_cross_three_cuts_with_four_return_conditions() {
    for fams in [dev_families(), eval_families()] {
        let names: Vec<&str> = fams.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["prereg_a1", "prereg_a2", "prereg_a3"]);
        for f in &fams {
            let got: Vec<String> = f.regimes.iter().map(|r| r.label.clone()).collect();
            assert_eq!(got, labels(), "{}", f.name);
            let p: f64 = f.regimes.iter().map(|r| r.probability).sum();
            assert!((p - 1.0).abs() < 1e-6, "{}: {p}", f.name);
        }
    }
}

#[test]
fn every_parent_carries_the_protocol_numbers() {
    let mut interrupted = 0;
    let mut placements = BTreeSet::new();
    let mut ratios = BTreeSet::new();
    let mut derated = BTreeSet::new();
    for f in dev_families() {
        let a2 = f.name == "prereg_a2";
        let a3 = f.name == "prereg_a3";
        for (cut, outage, jobs) in CUTS {
            for ret in RETURNS {
                let regime = format!("{cut}_{ret}");
                for seed in DEV {
                    let at = format!("{}/{regime}/{seed}", f.name);
                    let ep = f
                        .episode(&regime, seed)
                        .unwrap_or_else(|r| panic!("{at}: {}", r.reason));
                    let m = &ep.manifest.blocks;
                    let sc = &m["scenario"];
                    assert_eq!(ep.outage_s, outage, "{at}");
                    assert_eq!(ep.jobs, jobs, "{at}: batch max(6, round(2.4 x minutes))");
                    let cut_kind = if matches!(ret, "impossible" | "uncut") {
                        ret
                    } else {
                        "cut"
                    };
                    assert_eq!(ep.cut, cut_kind, "{at}");
                    let cap = if ret == "scarce" { 500_000 } else { 1_250_000 };
                    assert_eq!(draw_i(&ep, "return_capacity_ppm"), cap, "{at}");
                    assert_eq!(draw_i(&ep, "return_window_s"), 30, "{at}");
                    assert_eq!(draw_i(&ep, "service_s"), 60, "{at}");
                    for k in 0..3 {
                        let j = draw_i(&ep, &format!("service_jitter_ppm#{k}"));
                        assert!((850_000..=1_150_000).contains(&j), "{at}: jitter {j}");
                    }
                    assert_eq!(get(&m["policy"], "delay_s"), Some(&Value::Float(0.01)));
                    assert!(!ep.roles.combined, "{at}: combined is evaluation-only");
                    placements.insert(draw_s(&ep, "placement").to_string());
                    ratios.insert(draw_i(&ep, "input_ratio"));

                    // The derating fault: 1 s into the cut, 40-70% speed, on the drawn worker.
                    let faults = arr(sc, "private.faults");
                    let throttle: Vec<&Value> = faults
                        .iter()
                        .filter(|v| v.get("throttle_ppm").is_some())
                        .collect();
                    assert_eq!(throttle.len(), 1, "{at}: one derating fault");
                    let t = throttle[0];
                    assert_eq!(int(t, "at_s"), 1, "{at}");
                    assert!(
                        (400_000..=700_000).contains(&int(t, "throttle_ppm")),
                        "{at}"
                    );
                    let worker = t.get("node").and_then(Value::as_str);
                    assert_eq!(worker, ep.roles.derated.as_deref(), "{at}");
                    derated.insert(ep.roles.derated.clone());

                    // Communication uncertainty: A2 and A3 only.
                    let injections = arr(sc, "private.injections");
                    if f.name == "prereg_a1" {
                        assert!(injections.is_empty(), "{at}: A1 has fresh adverts");
                        assert!(ep.roles.interrupted.is_none(), "{at}");
                    } else {
                        let age = draw_i(&ep, "stale_age_s");
                        assert!([2, 30, 90, 180].contains(&age), "{at}: age {age}");
                        let loss = draw_i(&ep, "receipt_loss_ppm");
                        assert!([0, 50_000, 150_000].contains(&loss), "{at}: loss {loss}");
                        assert!(!injections.is_empty(), "{at}: no injected adverts");
                    }
                    let link_faults: Vec<&Value> = faults
                        .iter()
                        .filter(|v| v.get("link_enabled").is_some())
                        .collect();
                    if a2 {
                        if let Some(x) = &ep.roles.interrupted {
                            interrupted += 1;
                            assert_eq!(link_faults.len(), 2, "{at}: {x} down then up");
                            assert_eq!(int(link_faults[0], "at_s"), outage / 3, "{at}");
                            assert_eq!(int(link_faults[1], "at_s"), 2 * outage / 3, "{at}");
                        } else {
                            assert!(link_faults.is_empty(), "{at}");
                        }
                        for l in arr(sc, "links") {
                            let (a, b) = (l["a"].as_str().unwrap(), l["b"].as_str().unwrap());
                            if ["D", "E", "F"].contains(&a) && ["D", "E", "F"].contains(&b) {
                                for k in ["rate", "rate_ba"] {
                                    let r = int(l, k);
                                    assert!((200_000..=2_000_000).contains(&r), "{at}: {k} {r}");
                                }
                            }
                        }
                    } else {
                        assert!(link_faults.is_empty(), "{at}: only A2 interrupts a link");
                    }

                    // Power and thermal: A3 only.
                    let energy = get(sc, "energy");
                    if a3 {
                        let e = energy.unwrap_or_else(|| panic!("{at}: no energy block"));
                        let init = e["initial_fraction"].as_float().unwrap();
                        assert!(init > 0.2 && init <= 1.0, "{at}: {init}");
                        let cool = e["cooling_factor"].as_float().unwrap();
                        assert!((0.78..=0.88).contains(&cool), "{at}: cooling {cool}");
                        let k = &e["kinds"]["compute"];
                        assert_eq!(k["hot_k"].as_float(), Some(330.0), "{at}");
                        assert!(k["initial_k"].as_float().unwrap() < 330.0, "{at}");
                        assert_eq!(arr(e, "eclipses").len(), 3, "{at}: one eclipse per node");
                        for r in arr(&m["population"], "roles") {
                            if ["D", "E", "F"].contains(&r["role"].as_str().unwrap()) {
                                assert_eq!(
                                    r.get("radio_mw").and_then(Value::as_integer),
                                    Some(20_000)
                                );
                            }
                        }
                        // Competing far traffic takes about a quarter of the return capacity
                        // through relay R.
                        if matches!(ret, "ample" | "scarce") {
                            let far: i64 = arr(sc, "jobs")
                                .iter()
                                .filter(|j| int(j, "first_id") > 10_000)
                                .map(|j| int(j, "result_bytes"))
                                .sum();
                            let rg = arr(sc, "links")
                                .iter()
                                .find(|l| {
                                    l["a"].as_str() == Some("R") && l["b"].as_str() == Some("G")
                                })
                                .expect("relay gateway link");
                            let share = far as f64 / (int(rg, "rate") * 30) as f64;
                            assert!(
                                (0.2..=0.27).contains(&share),
                                "{at}: competing share {share}"
                            );
                        }
                    } else {
                        assert!(energy.is_none(), "{at}: energy only in A3");
                    }
                }
            }
        }
    }
    assert_eq!(
        placements.len(),
        2,
        "both placements appear: {placements:?}"
    );
    assert_eq!(
        ratios,
        BTreeSet::from([2, 5, 10]),
        "every input ratio appears"
    );
    assert_eq!(
        derated.len(),
        3,
        "each island worker is derated in some parent"
    );
    // Interruption is drawn per parent with p = 0.5 and repeats over the 12 regimes.
    let parents = interrupted / 12;
    assert!(
        (8..=22).contains(&parents),
        "{parents} of 30 parents interrupted"
    );
}

#[test]
fn different_parent_seeds_give_different_scenarios_and_none_is_the_fixed_fixture() {
    let fixture = Manifest::from_path(&oal_scenario::scenarios_dir().join("split24.toml"))
        .expect("split24 loads")
        .digests()
        .physics;
    for f in dev_families() {
        for r in &f.regimes {
            let mut physics = BTreeSet::new();
            let mut exo = BTreeSet::new();
            let mut roles = BTreeSet::new();
            for seed in DEV {
                let ep = f.episode(&r.label, seed).unwrap();
                let d = ep.manifest.digests();
                assert_ne!(d.physics, fixture, "{}/{} {seed}: split24", f.name, r.label);
                assert_eq!(
                    ep.loaded.scenario.name,
                    format!("{}/{}/{seed}", f.name, r.label)
                );
                physics.insert(d.physics.to_string());
                exo.insert(ep.exo.all.to_string());
                roles.insert(format!("{:?}", ep.roles));
            }
            let n = DEV.count();
            assert_eq!(physics.len(), n, "{}/{}: repeated physics", f.name, r.label);
            assert_eq!(
                exo.len(),
                n,
                "{}/{}: repeated exogenous draws",
                f.name,
                r.label
            );
            assert!(
                roles.len() > n / 2,
                "{}/{}: roles barely vary",
                f.name,
                r.label
            );
        }
    }
}

#[test]
fn policy_changes_preserve_every_exogenous_digest_and_event() {
    let fams = dev_families();
    let policies: Vec<&str> = RULES.iter().copied().chain(GRID_CORNERS).collect();
    let mut units = Vec::new();
    for f in &fams {
        for r in &f.regimes {
            for seed in DEV.take(2) {
                units.push((f, r.label.clone(), seed));
            }
        }
    }
    let bad = par_map(&units, |(f, regime, seed)| {
        let ep = f.episode(regime, *seed).unwrap();
        let at = format!("{}/{regime}/{seed}", f.name);
        let d0 = ep.manifest_for(policies[0]).digests();
        let (_, base) = run(&ep.loaded.scenario, policies[0], *seed);
        let mut bad = Vec::new();
        if base.is_empty() {
            bad.push(format!("{at}: no exogenous events"));
        }
        for p in &policies[1..] {
            let d = ep.manifest_for(p).digests();
            if (d.scenario, d.population, d.fidelity) != (d0.scenario, d0.population, d0.fidelity) {
                bad.push(format!("{at}: {p} changed an exogenous digest"));
            }
            if d.policy == d0.policy {
                bad.push(format!("{at}: {p} left the policy block unchanged"));
            }
            let (diag, exo) = run(&ep.loaded.scenario, p, *seed);
            if exo != base {
                bad.push(format!("{at}: {p} changed an exogenous event"));
            }
            if diag.hard_violations != 0 {
                bad.push(format!(
                    "{at}: {p} {} hard violations",
                    diag.hard_violations
                ));
            }
        }
        bad
    });
    let bad: Vec<String> = bad.into_iter().flatten().collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The ledger head of one run, with its reserve crossings and thermal throttles.
fn ledger_head(sc: &Scenario, spec: &str, seed: u64) -> (String, u64, u64) {
    let spec = Spec::parse(spec).expect("spec parses");
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    let obs = run_observed(&mut e, |_| spec.build()).expect("episode runs");
    let d = diagnose(&e, &obs);
    (
        format!("{:?}", e.digest()),
        d.reserve_crossings,
        d.thermal_throttles,
    )
}

#[test]
fn both_zero_penalties_reproduce_earliest_delivery_events_at_either_limit() {
    let fams = dev_families();
    let mut units = Vec::new();
    for f in &fams {
        for r in &f.regimes {
            for seed in DEV {
                units.push((f, r.label.clone(), seed));
            }
        }
    }
    let out = par_map(&units, |(f, regime, seed)| {
        let ep = f.episode(regime, *seed).unwrap();
        let sc = &ep.loaded.scenario;
        let (ed, crossed, throttled) = ledger_head(sc, "earliest_delivery", *seed);
        let (zero, _, _) = ledger_head(sc, GRID_CORNERS[0], *seed);
        let at = format!("{}/{regime}/{seed}", f.name);
        (at, ed == zero, crossed, throttled)
    });
    let bad: Vec<&String> = out.iter().filter(|o| !o.1).map(|o| &o.0).collect();
    assert!(
        bad.is_empty(),
        "the (0, 0) grid point left earliest_delivery: {bad:#?}"
    );
    // The check reaches both limits: some runs cross the reserve, some throttle.
    assert!(
        out.iter().any(|o| o.2 > 0),
        "no run reached the battery reserve"
    );
    assert!(out.iter().any(|o| o.3 > 0), "no run reached the hot limit");
}

#[test]
fn the_evaluation_variant_is_the_development_family_plus_one_combined_parent_in_four() {
    let dev: BTreeMap<String, Family> = dev_families()
        .into_iter()
        .map(|f| (f.name.clone(), f))
        .collect();
    let off = [("combined", Value::String("off".into()))];
    let evals = eval_families();
    let units: Vec<(&Family, &str)> = evals
        .iter()
        .flat_map(|f| f.regimes.iter().map(move |r| (f, r.label.as_str())))
        .collect();
    let counts = par_map(&units, |&(f, regime)| {
        let d = &dev[&f.name];
        let mut per_block: BTreeMap<u64, usize> = BTreeMap::new();
        for seed in INTEGRATION {
            let ev = f.episode(regime, seed).unwrap();
            let at = format!("{}/{regime} {seed}", f.name);
            // With the combined configuration switched off, the variant is the family.
            let plain = f.episode_with(regime, seed, &off).unwrap();
            let base = d.episode(regime, seed).unwrap();
            assert_eq!(plain.manifest.digests(), base.manifest.digests(), "{at}");
            assert_eq!(plain.exo, base.exo, "{at}");
            assert!(!base.roles.combined, "{at}");
            if ev.roles.combined {
                *per_block.entry(seed / 4).or_default() += 1;
                assert_eq!(ev.roles.returner, "D", "{at}: D-side return");
                // Link order rotates with the seed, so the pair may print either way round.
                let broken: Vec<&str> = ev.roles.broken.iter().map(String::as_str).collect();
                assert!(
                    broken == ["E-F"] || broken == ["F-E"],
                    "{at}: broken {broken:?}, want the E-F link"
                );
                let releases: BTreeSet<i64> = arr(&ev.manifest.blocks["scenario"], "jobs")
                    .iter()
                    .filter(|j| int(j, "first_id") < 10_000)
                    .map(|j| int(j, "release_s"))
                    .collect();
                let out = ev.outage_s;
                assert!(
                    releases
                        .iter()
                        .all(|t| [0, out / 3, 2 * out / 3].contains(t)),
                    "{at}: releases {releases:?}"
                );
            } else {
                assert_eq!(ev.manifest.digests(), base.manifest.digests(), "{at}");
            }
        }
        (format!("{}/{regime}", f.name), per_block)
    });
    let blocks = (INTEGRATION.end - INTEGRATION.start) / 4;
    for (at, per_block) in counts {
        assert_eq!(per_block.len() as u64, blocks, "{at}: {per_block:?}");
        assert!(per_block.values().all(|&c| c == 1), "{at}: {per_block:?}");
    }
}

/// The protocol's advertisement ages (section 2, A2 and A3).
const AGES: [i64; 4] = [2, 30, 90, 180];

/// Every decision record at the first barrier of a run, by node, with each advert's sampling
/// time and each candidate's information age blanked: what must not depend on the advert age.
/// Also returns the sampling times seen, by (node, peer alias), and the nodes deciding.
type Menus = (String, BTreeMap<(u32, u8), i64>, BTreeSet<u32>);
fn first_menus(sc: &Scenario, seed: u64) -> Menus {
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    let oal_core::Boundary::Decisions(reqs) = e.advance().expect("advance") else {
        panic!("no decision at the start");
    };
    let mut sampled = BTreeMap::new();
    let mut deciding = BTreeSet::new();
    let mut out = String::new();
    for q in reqs {
        deciding.insert(q.key.node.0);
        assert_eq!(
            q.record.now,
            oal_contract::Time::ZERO,
            "first barrier at the epoch"
        );
        let mut r = q.record.clone();
        for p in &mut r.peers {
            if let Some(a) = p.advert.as_mut() {
                sampled.insert((q.key.node.0, p.alias.0), a.sampled.0);
                a.sampled = oal_contract::Time::ZERO;
            }
        }
        for c in &mut r.candidates {
            c.estimate.info_age = None;
        }
        out.push_str(&format!("{:?} {r:?}\n", q.key.node));
    }
    (out, sampled, deciding)
}

/// Amendment 2 of the protocol's rulings: the advert-age treatment varies only the age of the
/// sampled state. Every island node holds each island neighbour's genuine advert at the epoch,
/// sampled at minus the age, so the first menu, the advert payloads, their receipt time and
/// every non-treatment draw are identical across the four ages. Before the fix the first advert
/// was itself delayed by the age and the peer was missing from every menu until it arrived.
#[test]
fn the_advert_age_changes_only_the_age_of_the_state_each_node_holds_at_the_epoch() {
    let fams: Vec<Family> = dev_families()
        .into_iter()
        .filter(|f| f.name != "prereg_a1")
        .collect();
    let units: Vec<(&Family, u64)> = fams
        .iter()
        .flat_map(|f| DEV.take(10).map(move |s| (f, s)))
        .collect();
    let bad = par_map(&units, |&(f, seed)| {
        let mut bad = Vec::new();
        let mut base: Option<(Episode, String)> = None;
        for age in AGES {
            let at = format!("{}/c02_ample/{seed} age {age}", f.name);
            let ep = f
                .episode_with("c02_ample", seed, &[("stale_age_s", Value::Integer(age))])
                .unwrap();
            let sc = &ep.loaded.scenario;
            let (menus, sampled, deciding) = first_menus(sc, seed);
            // Every island node holds an advert from every island neighbour, dated -age and
            // offered on its menu.
            let island: BTreeSet<u32> = sc.scoring.island.iter().map(|a| a.0).collect();
            for adv in &sc.epoch_adverts {
                assert_eq!(adv.sampled, oal_contract::Time::secs(-age), "{at}");
            }
            let held = sc
                .epoch_adverts
                .iter()
                .filter(|a| island.contains(&a.sender.0) && island.contains(&a.to.0))
                .count();
            if held == 0 {
                bad.push(format!("{at}: no epoch adverts"));
            }
            // Each node deciding at the epoch sees every epoch advert addressed to it.
            let want = sc
                .epoch_adverts
                .iter()
                .filter(|a| deciding.contains(&a.to.0))
                .count();
            let seen = sampled.values().filter(|t| **t == -age * 1_000_000).count();
            if want == 0 || seen != want {
                bad.push(format!(
                    "{at}: {seen} adverts sampled at -{age} s on the first menus, want {want}"
                ));
            }
            match &base {
                None => base = Some((ep, menus)),
                Some((b, m)) => {
                    if &menus != m {
                        bad.push(format!("{at}: the first menus differ from age 2 s"));
                    }
                    let strip = |e: &Episode| {
                        let mut d = e.draws.clone();
                        d.as_object_mut().unwrap().remove("stale_age_s");
                        d
                    };
                    if strip(&ep) != strip(b) {
                        bad.push(format!("{at}: a non-treatment draw changed"));
                    }
                    let (x, y) = (&ep.exo, &b.exo);
                    if (x.arrivals, x.placement, x.capacity, x.schedule)
                        != (y.arrivals, y.placement, y.capacity, y.schedule)
                    {
                        bad.push(format!(
                            "{at}: an exogenous digest other than faults changed"
                        ));
                    }
                    if ep.roles != b.roles {
                        bad.push(format!("{at}: roles changed"));
                    }
                }
            }
        }
        bad
    });
    let bad: Vec<String> = bad.into_iter().flatten().collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn every_policy_of_the_registry_parses() {
    let registry = std::fs::read_to_string(
        oal_scenario::scenarios_dir().join("../experiments/program/a_policies.toml"),
    )
    .expect("policy registry reads");
    let reg: Value = toml::from_str(&registry).expect("policy registry parses");
    let specs: Vec<&str> = arr(&reg, "policy")
        .iter()
        .filter(|p| p.get("tuned").and_then(Value::as_bool) != Some(true))
        .filter_map(|p| p.get("spec").and_then(Value::as_str))
        .collect();
    assert_eq!(
        specs,
        [
            "local_only",
            "static_split",
            "greedy_pull",
            "edf_pull",
            "earliest_delivery"
        ],
        "the five untuned policies in protocol order"
    );
    let ra = &reg["resource_aware"];
    let template = ra["spec_template"].as_str().unwrap();
    let reference = int(ra, "reference_service_s");
    for e in arr(ra, "energy_multipliers") {
        for t in arr(ra, "thermal_multipliers") {
            let spec = template
                .replace(
                    "{soc_pen}",
                    &(e.as_integer().unwrap() * reference).to_string(),
                )
                .replace(
                    "{temp_pen}",
                    &(t.as_integer().unwrap() * reference).to_string(),
                );
            Spec::parse(&spec).unwrap_or_else(|e| panic!("{spec}: {e}"));
        }
    }
    for s in specs.into_iter().chain(GRID_CORNERS) {
        Spec::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"));
    }
}

/// Kernel limitation found while building A3 (reported, not fixed here: the forecast and route
/// code is owned elsewhere). A forecast describes only a node's own direct ground contact. When
/// the returner reaches ground only through relay R, giving it a forecast of that two-hop
/// contact makes `choose_route` keep results local on the tie and they never leave, so the
/// uncut control delivers nothing. A3 works around it with relay staging: the island hands
/// results to R during the cut and only R carries a ground forecast.
#[test]
#[ignore = "kernel: forecasts cannot describe ground contact through a relay; see doc comment"]
fn a_returner_forecast_through_the_relay_does_not_strand_results() {
    let f = dev_families()
        .into_iter()
        .find(|f| f.name == "prereg_a3")
        .unwrap();
    let seed = DEV.start;
    let ep = f.episode("c10_uncut", seed).unwrap();
    let (plain, _) = run(&ep.loaded.scenario, "edf_pull", seed);
    assert!(
        plain.split_value > 0,
        "the uncut control delivers without the forecast"
    );

    let mut m = ep.manifest.clone();
    let sc = m
        .blocks
        .get_mut("scenario")
        .unwrap()
        .as_table_mut()
        .unwrap();
    let horizon = sc["horizon_s"].as_integer().unwrap();
    let rate = sc["forecasts"].as_array().unwrap()[0]["rate"].clone();
    let mut fc = toml::map::Map::new();
    fc.insert("node".into(), Value::String(ep.roles.returner.clone()));
    fc.insert("station".into(), Value::String("G".into()));
    fc.insert("opens_s".into(), Value::Integer(0));
    fc.insert("closes_s".into(), Value::Integer(horizon));
    fc.insert("rate".into(), rate);
    sc.get_mut("forecasts")
        .and_then(Value::as_array_mut)
        .unwrap()
        .push(Value::Table(fc));
    let loaded = m.resolve().expect("the forecast is accepted");
    let (forecast, _) = run(&loaded.scenario, "edf_pull", seed);
    assert!(
        forecast.split_value > 0,
        "a forecast of the relay path stranded every result ({} before)",
        plain.split_value
    );
}
