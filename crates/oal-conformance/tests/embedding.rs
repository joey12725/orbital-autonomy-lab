//! Invariant 5: the six roles (plus the relay) alone and inside a causally disjoint larger parent
//! give identical local records, actions and outcomes while no outside traffic reaches them.
//!
//! - G11 embeds the scripted split fixture among 16 and 88 background satellites that share its
//!   station and its instants but never its links.
//! - G12 compares the quarantined 96-satellite geometric parent with the same manifest resolved
//!   with `fidelity.slice.core = "roles"`, then the 24-satellite parent: inputs equal (G12a),
//!   disjointness preconditions N1 to N5, non-vacuity V1 to V4, and decisions, projected ledger
//!   and outcomes equal (E1 to E3).
//! - G15 forks the parent inside the return window and requires the same digest.
//!
//! Expected on-time counts are hand calculations from the build brief (labelled H there) and
//! simulated here: greedy pull at W = 6 and 30 gives 6 and 24, local-only at W = 6 gives 6.

use oal_conformance::embed::{
    decisions_of, disjointness_violations, first_difference, input_differences, non_vacuity,
    outcomes, projected_view, run_spied, Spied,
};
use oal_contract::{AssetId, Dur, Mode, Time};
use oal_core::{
    ContactSource, ContactWindow, DirSpec, Engine, ForecastSpec, Hardware, JobId, JobSpec,
    LinkSpec, NodeKind, NodeSpec, Scenario, ServiceRate,
};
use std::collections::BTreeSet;
use std::path::PathBuf;

const POLICIES: [&str; 3] = ["local_only", "static_split", "greedy_pull"];

/// The fixture's satellites and relay: everything but the station.
fn fixture_set(sc: &Scenario) -> BTreeSet<AssetId> {
    sc.nodes
        .iter()
        .filter(|n| n.role != "G")
        .map(|n| n.asset)
        .collect()
}

fn link(a: u32, b: u32, windows: &[(i64, i64)], sc: &mut Scenario) {
    let d = DirSpec {
        rate: 1_000_000,
        delay: Dur::ZERO,
        control_airtime: Some(Dur::ZERO),
    };
    sc.links.push(LinkSpec {
        a: AssetId(a),
        b: AssetId(b),
        ab: d,
        ba: d,
        acquisition: Dur::ZERO,
    });
    sc.contacts.add(
        AssetId(a),
        AssetId(b),
        windows
            .iter()
            .map(|&(s, e)| ContactWindow::new(Time::secs(s), Time::secs(e)))
            .collect(),
    );
}

/// The split fixture with `extra` background compute satellites appended after its eight nodes.
/// They pair up over links whose windows edge at 5, 65 and 600 s; four of them share station G
/// with windows overlapping E's return window; the rest use a station of their own. Each holds
/// two jobs released at 0.
fn embedded(w: i64, extra: u32) -> Scenario {
    let mut sc = oal_conformance::split24_with(w, 95, 600);
    let own = 0xF000_0100u32;
    let base = 2000u32;
    for i in 0..extra {
        sc.nodes.push(NodeSpec {
            asset: AssetId(base + i),
            role: format!("bg{i}"),
            kind: NodeKind::Compute,
            hardware: Hardware::default(),
            workers: 1,
            service: ServiceRate::secs_per_job(60),
            buffer_slots: 1,
            storage_bytes: 100_000_000_000,
            terminals: 4,
            mode: Mode::Nominal,
            config_gen: 1,
        });
        for k in 0..2 {
            sc.jobs.push(JobSpec {
                id: JobId(10_000 + 10 * i as u64 + k),
                input_bytes: 5_000_000,
                result_bytes: 1_000_000,
                work: oal_contract::REFERENCE_JOB_WORK,
                release: Time::ZERO,
                deadline: Time::secs(630),
                value: 1,
                holder: AssetId(base + i),
                model_version: 1,
            });
        }
    }
    sc.nodes.push(NodeSpec {
        asset: AssetId(own),
        role: "H".into(),
        kind: NodeKind::Ground,
        hardware: Hardware::default(),
        workers: 0,
        service: ServiceRate::secs_per_job(1),
        buffer_slots: 0,
        storage_bytes: 100_000_000_000,
        terminals: 255,
        mode: Mode::Nominal,
        config_gen: 1,
    });
    for i in (0..extra).step_by(2) {
        link(base + i, base + i + 1, &[(5, 65), (600, 700)], &mut sc);
    }
    for i in 0..extra {
        let (station, windows) = if i < 4 {
            (0xF000_0000, [(5, 65), (595, 640)])
        } else {
            (own, [(65, 600), (600, 700)])
        };
        link(base + i, station, &windows, &mut sc);
        // Each background satellite knows its own contacts, so its results have a route.
        for (o, c) in windows {
            sc.forecasts.push(ForecastSpec {
                node: AssetId(base + i),
                station: AssetId(station),
                issued: Time::ZERO,
                opens: Time::secs(o),
                closes: Time::secs(c),
                rate: 1_000_000,
            });
        }
    }
    sc
}

fn assert_projected_equal(a: &Spied, b: &Spied, set: &BTreeSet<AssetId>, what: &str) {
    assert_eq!(
        decisions_of(&a.decisions, set),
        decisions_of(&b.decisions, set),
        "{what}: E1 decisions differ"
    );
    let (pa, pb) = (
        projected_view(&a.engine, set),
        projected_view(&b.engine, set),
    );
    if pa.digest != pb.digest {
        panic!(
            "{what}: E2 projected ledgers differ: {}",
            first_difference(&pa, &pb).unwrap_or_default()
        );
    }
    assert_eq!(
        outcomes(&a.engine, set),
        outcomes(&b.engine, set),
        "{what}: E3 outcomes differ"
    );
}

/// G11: the scripted fixture embedded among background traffic.
#[test]
fn g11_scripted_fixture_is_unchanged_by_a_disjoint_background() {
    for extra in [16u32, 88] {
        for w in [0i64, 6, 12, 30] {
            for p in POLICIES {
                let plain = oal_conformance::split24_with(w, 95, 600);
                let set = fixture_set(&plain);
                let alone = run_spied(&plain, None, p, 7).unwrap();
                let parent = run_spied(&embedded(w, extra), None, p, 7).unwrap();
                parent.engine.check_invariants().unwrap();
                let what = format!("extra={extra} W={w} {p}");
                assert!(
                    disjointness_violations(&parent.engine, &set).is_empty(),
                    "{what}"
                );
                if w > 0 {
                    let (v1, v2, v3) = non_vacuity(&parent.engine, &set);
                    assert!(v1 && v2 && v3, "{what}: non-vacuity {v1} {v2} {v3}");
                }
                assert_projected_equal(&alone, &parent, &set, &what);
                let o = outcomes(&parent.engine, &set);
                let want = match p {
                    "local_only" => w.min(6),
                    "static_split" => w.min(22),
                    _ => w.min(24),
                } as usize;
                assert_eq!(o.on_time_cohort, want, "{what}");
            }
        }
    }
}

/// Gives every satellite of `sc` a modelled energy and heat store, and eclipses the satellites
/// whose asset is in `eclipsed` from `from_s` to `to_s`. Synthetic values: a 200 kJ store at
/// 60 % with a 20 % reserve, a 1 kW array, a 50 W bus, 800 W per busy worker and 20 W per
/// radio; 700 W of cooling at the 330 K hot limit against 2 kJ/K, starting at 325 K, so a busy
/// node heats past its hot limit within a minute and recovers when idle.
fn energize(sc: &mut Scenario, eclipsed: &BTreeSet<AssetId>, from_s: i64, to_s: i64) {
    use oal_core::{
        Constraint, NodeEnergy, PowerParams, ScriptedEclipses, ThermalParams, Treatments,
    };
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: Constraint::Modelled,
    };
    let mut ecl = ScriptedEclipses::default();
    let mut sats = Vec::new();
    for n in sc
        .nodes
        .iter_mut()
        .filter(|n| n.kind != NodeKind::Ground && !n.asset.is_external())
    {
        let hw = &mut n.hardware;
        hw.solar_mw = 1_000_000;
        hw.battery_uj = 200_000_000_000;
        hw.bus_mw = 50_000;
        hw.payload_mw = 800_000;
        hw.radio_mw = 20_000;
        hw.reserve_ppm = 200_000;
        hw.cooling_mw = 700_000;
        hw.hot_limit_mk = 330_000;
        let mut p = PowerParams::from_hardware(hw);
        p.initial_uj = 120_000_000_000;
        p.dwell = Dur::secs(5);
        sc.energy.nodes.retain(|e| e.asset != n.asset);
        sc.energy.nodes.push(NodeEnergy {
            asset: n.asset,
            power: Some(p),
            thermal: Some(ThermalParams {
                heat_capacity_j_per_k: 2_000,
                sink_mk: 250_000,
                hot_mk: 330_000,
                recover_mk: 320_000,
                crit_mk: 345_000,
                initial_mk: 325_000,
                external_mw: 0,
                throttle_ppm: 500_000,
            }),
        });
        if eclipsed.contains(&n.asset) {
            ecl.add(&[n.asset], Time::secs(from_s), Time::secs(to_s));
        }
        sats.push(n.asset);
    }
    let mut steps = oal_core::energy::schedule(&ecl, &sats, sc.horizon);
    steps.extend(
        sc.energy
            .illumination
            .iter()
            .filter(|s| !sats.contains(&s.node)),
    );
    steps.sort_by_key(|s| (s.at, s.node));
    sc.energy.illumination = steps;
}

/// G11 with modelled power and heat on every satellite: the background's own eclipses, sheds
/// and throttles fall at other instants than the fixture's, and none of it may reach the
/// fixture. A node's stores are settled only at its own events, so its `f64` heat store takes
/// the same closed-form steps alone and in the parent, bit for bit.
#[test]
fn g11e_modelled_energy_and_heat_are_unchanged_by_a_disjoint_background() {
    let w = 30;
    for p in POLICIES {
        let mut plain = oal_conformance::split24_with(w, 95, 600);
        let set = fixture_set(&plain);
        energize(&mut plain, &set, 100, 400);
        let mut parent = embedded(w, 16);
        let background: BTreeSet<AssetId> = parent
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Compute && !set.contains(&n.asset))
            .map(|n| n.asset)
            .collect();
        energize(&mut parent, &set, 100, 400);
        let mut ecl = oal_core::ScriptedEclipses::default();
        ecl.add(
            &background.iter().copied().collect::<Vec<_>>(),
            Time::secs(37),
            Time::secs(251),
        );
        parent
            .energy
            .illumination
            .extend(oal_core::energy::schedule(
                &ecl,
                &background.iter().copied().collect::<Vec<_>>(),
                parent.horizon,
            ));
        parent.energy.illumination.sort_by_key(|s| (s.at, s.node));
        let alone = run_spied(&plain, None, p, 7).unwrap();
        let embedded = run_spied(&parent, None, p, 7).unwrap();
        embedded.engine.check_invariants().unwrap();
        let what = format!("energy W={w} {p}");
        assert!(
            disjointness_violations(&embedded.engine, &set).is_empty(),
            "{what}"
        );
        assert_projected_equal(&alone, &embedded, &set, &what);
        // Not vacuous: fixture nodes throttle, and the background throttles or sheds too.
        let latched = |e: &Engine, s: &BTreeSet<AssetId>| {
            e.ledger()
                .records()
                .iter()
                .filter(|r| r.actor.is_some_and(|a| s.contains(&a)))
                .filter(|r| {
                    matches!(
                        r.kind,
                        oal_core::RecordKind::ThermalThrottled | oal_core::RecordKind::PayloadShed
                    )
                })
                .count()
        };
        assert!(latched(&alone.engine, &set) > 0, "{what}");
        assert!(latched(&embedded.engine, &background) > 0, "{what}");
        for a in &set {
            let (x, y) = (alone.engine.thermal(*a), embedded.engine.thermal(*a));
            let bits = |t: Option<&oal_core::thermal::Thermal>| {
                t.map(|t| (t.temp_k.0.to_bits(), t.heat_in_j.0.to_bits(), t.since))
            };
            assert_eq!(bits(x), bits(y), "{what}: node {a}");
            let (x, y) = (alone.engine.power(*a), embedded.engine.power(*a));
            assert_eq!(
                x.map(|p| (p.stored, p.acc)),
                y.map(|p| (p.stored, p.acc)),
                "{what}: node {a}"
            );
        }
    }
}

fn geo_path(name: &str) -> PathBuf {
    oal_scenario::scenarios_dir().join(name)
}

struct Pair {
    parent: oal_scenario::Loaded,
    alone: oal_scenario::Loaded,
    set: BTreeSet<AssetId>,
}

fn pair(manifest: &str, sets: &[String]) -> Pair {
    let parent = oal_scenario::load(&geo_path(manifest), sets).expect("parent resolves");
    let mut s2 = sets.to_vec();
    s2.push("fidelity.slice.core=roles".into());
    let alone = oal_scenario::load(&geo_path(manifest), &s2).expect("alone run resolves");
    let set: BTreeSet<AssetId> = parent
        .geometry
        .as_ref()
        .unwrap()
        .roles
        .values()
        .map(|a| AssetId(*a))
        .collect();
    Pair { parent, alone, set }
}

/// G12 on one parent manifest. `shared_terminals` is whether V1 can hold: on the 24-satellite
/// parent no two satellites are ever over a station at once (most simultaneous passes is 1 at
/// G0 and 0 elsewhere over 3 h), so the parent shares stations and instants with the roles
/// but never terminal time.
fn g12(
    manifest: &str,
    cases: &[(&str, i64, usize)],
    alone_nodes: Option<usize>,
    shared_terminals: bool,
) {
    for &(policy, w, want) in cases {
        let what = format!("{manifest} {policy} W={w}");
        let p = pair(manifest, &[format!("return_window_s={w}")]);
        // The parent's identity: selection lives in the fidelity block.
        assert_eq!(p.parent.digests.scenario, p.alone.digests.scenario);
        assert_eq!(p.parent.digests.population, p.alone.digests.population);
        assert_ne!(p.parent.digests.fidelity, p.alone.digests.fidelity);
        assert_eq!(p.set.len(), 7, "{what}: seven roles");
        // G12a: inputs equal before any engine run.
        let d = input_differences(&p.parent.scenario, &p.alone.scenario, &p.set);
        assert!(d.is_empty(), "{what}: G12a {d:?}");
        if let Some(n) = alone_nodes {
            assert_eq!(p.alone.scenario.nodes.len(), n, "{what}");
        }
        assert!(p.parent.scenario.nodes.len() > p.alone.scenario.nodes.len());
        // N5: nothing index-keyed or shared through an operator book.
        for sc in [&p.parent.scenario, &p.alone.scenario] {
            assert!(sc.private.faults.is_empty() && sc.private.injections.is_empty());
            assert_eq!(sc.ops, Default::default());
        }
        // Peer aliases are a permutation keyed by (seed, node, peer) over the node's
        // neighbours. A slice keeps every core neighbour (stubs carry parent IDs), so each
        // role sees the same aliases alone and in the parent, for any seed.
        for seed in [0u64, 1, 7, 1000] {
            let ea = oal_core::Engine::new(&p.alone.scenario, seed, oal_core::Capture::Off);
            let eb = oal_core::Engine::new(&p.parent.scenario, seed, oal_core::Capture::Off);
            let (ea, eb) = (ea.unwrap(), eb.unwrap());
            for r in &p.set {
                let of = |e: &oal_core::Engine| -> Vec<AssetId> {
                    e.knowledge(*r)
                        .unwrap()
                        .peers
                        .iter()
                        .map(|x| x.asset)
                        .collect()
                };
                assert_eq!(of(&ea), of(&eb), "{what}: aliases of {r} at seed {seed}");
            }
        }
        let a = run_spied(&p.alone.scenario, None, policy, 7).unwrap();
        let b = run_spied(&p.parent.scenario, None, policy, 7).unwrap();
        a.engine.check_invariants().unwrap();
        b.engine.check_invariants().unwrap();
        // N1 to N4 on the parent's ledger.
        let v = disjointness_violations(&b.engine, &p.set);
        assert!(v.is_empty(), "{what}: {v:?}");
        // V1 to V3: the parent shares stations and instants with the roles.
        let (v1, v2, v3) = non_vacuity(&b.engine, &p.set);
        assert!(
            v1 == shared_terminals && v2 && v3,
            "{what}: non-vacuity {v1} {v2} {v3}"
        );
        let max_g0 =
            p.parent.geometry.as_ref().unwrap().certificates.stations["G0"].max_simultaneous;
        assert_eq!(max_g0 > 1, shared_terminals, "{what}");
        assert_projected_equal(&a, &b, &p.set, &what);
        let o = outcomes(&b.engine, &p.set);
        assert_eq!(o.cohort_jobs, 24, "{what}");
        assert_eq!(o.split_delivered, want, "{what}: on-time split deliveries");
        // The parent did real outside work.
        let s = oal_eval::summarize(&b.engine);
        assert!(s.on_time_all > o.on_time_cohort + 6, "{what}");
    }
}

#[test]
fn g12_shell96_roles_alone_equal_the_quarantined_parent() {
    g12(
        "geo-shell96-split.toml",
        &[
            ("greedy_pull", 6, 6),
            ("greedy_pull", 30, 24),
            ("local_only", 6, 6),
        ],
        Some(26),
        true,
    );
}

#[test]
fn g12_shell24_roles_alone_equal_the_quarantined_parent() {
    g12(
        "geo-shell24-split.toml",
        &[("greedy_pull", 6, 6), ("greedy_pull", 30, 24)],
        None,
        false,
    );
}

/// The alone run's shape (V for the topology in the build brief): 7 roles, 16 closed stubs,
/// 3 stations; 22 inter-satellite links of which 5 hold a window; 7 ground links, all with G2.
#[test]
fn g12a_shell96_alone_run_has_the_hand_checked_shape() {
    let p = pair("geo-shell96-split.toml", &[]);
    let sc = &p.alone.scenario;
    let r = p.alone.geometry.as_ref().unwrap();
    assert_eq!((r.core, r.stubs, r.stations, r.ghosts), (7, 16, 3, 0));
    let stubs: BTreeSet<u32> = sc
        .nodes
        .iter()
        .map(|n| n.asset.0)
        .filter(|a| !p.set.contains(&AssetId(*a)) && *a < 0xF000_0000)
        .collect();
    let want: BTreeSet<u32> = (13..=19)
        .chain([31, 35])
        .chain(36..=41)
        .chain([47])
        .collect();
    assert_eq!(stubs, want);
    let isl: Vec<_> = sc.links.iter().filter(|l| !l.b.is_external()).collect();
    assert_eq!(isl.len(), 22);
    let open = isl
        .iter()
        .filter(|l| !sc.contacts.windows(l.a, l.b).is_empty())
        .count();
    assert_eq!(open, 5);
    let ground: Vec<_> = sc.links.iter().filter(|l| l.b.is_external()).collect();
    assert_eq!(ground.len(), 7);
    assert!(ground.iter().all(|l| l.b == AssetId(0xF000_0002)));
    assert!(r.certificates.slice_exact, "{:?}", r.certificates);
}

/// G15: a fork inside the return window continues exactly as the uninterrupted run.
#[test]
fn g15_snapshot_inside_the_return_window_gives_the_same_digest() {
    let l = oal_scenario::load(&geo_path("geo-shell96-split.toml"), &[] as &[&str]).unwrap();
    let r = l.geometry.as_ref().unwrap().incident.clone().unwrap();
    let at = Time(1_320_000_000);
    assert!(
        r.cut_end < at.0 && at.0 < r.keep_end,
        "1320 s is inside the window"
    );
    let whole = oal_conformance::run(&l.scenario, "greedy_pull");
    let mut e = Engine::new(&l.scenario, 7, oal_core::Capture::Off).unwrap();
    assert!(oal_conformance::drive_until(&mut e, "greedy_pull", at));
    let snap = e.snapshot();
    let mut fork = e.clone();
    let mut restored = Engine::restore(&snap).unwrap();
    for x in [&mut e, &mut fork, &mut restored] {
        oal_conformance::finish(x, "greedy_pull");
        assert_eq!(x.digest(), whole.digest());
    }
}

/// First allocation, and first busy record, of `a`'s link to `st` inside the window opening at
/// `open`.
fn link_records(e: &Engine, a: u32, st: u32, open: i64) -> (Option<i64>, Option<i64>) {
    let sc = e.scenario();
    let w = sc
        .contacts
        .windows(AssetId(a), AssetId(st))
        .into_iter()
        .find(|w| w.start.0 == open)
        .unwrap_or_else(|| panic!("asset {a} has no window opening at {open}"));
    let first = |kind| {
        e.ledger()
            .of_kind(kind)
            .filter(|r| r.subject == oal_core::Subject::Link(AssetId(a), AssetId(st)))
            .map(|r| r.time)
            .find(|t| *t >= w.start && *t < w.end)
            .map(|t| t.0)
    };
    (
        first(oal_core::RecordKind::TerminalsAllocated),
        first(oal_core::RecordKind::TerminalsBusy),
    )
}

const G2: u32 = 0xF000_0002;

/// G13: a single terminal at G2. The parent's allocations follow the hand-computed chain; D's
/// return pass is busy from its opening to its close; the slice without ghosts allocates D at
/// once, so it is not a faithful slice, and N3 detects it in the parent.
#[test]
fn g13_single_terminal_contention_chain_at_g2() {
    let sets = |extra: &str| vec!["g2_terminals=1".to_string(), extra.to_string()];
    let parent = oal_scenario::load(
        &geo_path("geo-shell96-split.toml"),
        &sets("return_window_s=30"),
    )
    .unwrap();
    let b = oal_conformance::run(&parent.scenario, "greedy_pull");
    // (asset, window opening, allocation time or never), all µs.
    let chain: [(u32, i64, Option<i64>); 10] = [
        (29, 0, Some(0)),
        (60, 0, Some(287_340_544)),
        (28, 309_236_224, Some(309_384_704)),
        (71, 390_454_272, Some(800_709_632)),
        (81, 748_612_096, Some(806_993_920)),
        (27, 812_394_496, Some(1_045_713_408)),
        (80, 1_233_812_480, Some(1_312_651_264)),
        (82, 270_038_016, None),
        (70, 911_843_328, None),
        (26, 1_316_643_840, None),
    ];
    for (a, open, want) in chain {
        assert_eq!(link_records(&b, a, G2, open).0, want, "asset {a}");
    }
    assert_eq!(
        link_records(&b, 26, G2, 1_316_643_840).1,
        Some(1_316_643_840),
        "D is busy at its opening"
    );
    let r = parent.geometry.as_ref().unwrap();
    let set: BTreeSet<AssetId> = r.roles.values().map(|a| AssetId(*a)).collect();
    assert!(disjointness_violations(&b, &set)
        .iter()
        .any(|v| v.starts_with("N3")));
    let slice = oal_scenario::load(
        &geo_path("geo-shell96-split.toml"),
        &[
            "g2_terminals=1".to_string(),
            "fidelity.slice.core=roles".into(),
            "fidelity.slice.ground=none".into(),
        ],
    )
    .unwrap();
    let rs = slice.geometry.as_ref().unwrap();
    assert!(
        !rs.certificates.slice_exact,
        "an uncovered contended station"
    );
    let s = oal_conformance::run(&slice.scenario, "greedy_pull");
    assert_eq!(
        link_records(&s, 26, G2, 1_316_643_840).0,
        Some(1_316_643_840)
    );
    // Delivery counts are reported, not asserted (simulated).
    eprintln!(
        "G13 split_delivered: parent {}, slice without ghosts {}",
        oal_eval::summarize(&b).split_delivered,
        oal_eval::summarize(&s).split_delivered
    );
}

/// G14: G13 with ghost contenders reproduces the parent's view of the roles exactly.
#[test]
fn g14_ghost_contenders_make_the_contended_slice_exact() {
    for w in [6i64, 30] {
        let p = pair(
            "geo-shell96-split.toml",
            &["g2_terminals=1".to_string(), format!("return_window_s={w}")],
        );
        let r = p.alone.geometry.as_ref().unwrap();
        assert!(
            r.ghosts > 0 && r.certificates.slice_exact,
            "{:?}",
            r.certificates
        );
        assert!(input_differences(&p.parent.scenario, &p.alone.scenario, &p.set).is_empty());
        let a = run_spied(&p.alone.scenario, None, "greedy_pull", 7).unwrap();
        let b = run_spied(&p.parent.scenario, None, "greedy_pull", 7).unwrap();
        assert_projected_equal(&a, &b, &p.set, &format!("G14 W={w}"));
    }
}
