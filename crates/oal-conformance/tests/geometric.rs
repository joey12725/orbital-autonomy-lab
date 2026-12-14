//! Hand-computable acceptance tests for the geometric contact source (build brief, Section 9).
//!
//! Constants: R = 6378.137 km, a = 6938.137 km, Kepler period 5751.4227 s, edge grid
//! q = 512 µs at a 1000 µs tolerance. Geometry tests assert each edge within q of the closed
//! form and on the protective side (contacts open late and close early; shadows begin early and
//! end late), then pin the generator's exact microseconds. Engine tests (G1e, G3e, G5) check
//! kernel arithmetic on those windows. Tiny cases are [`GeoSpec`] values built in code.

use oal_conformance::embed::run_spied;
use oal_contract::{AssetId, Time, PPM};
use oal_core::{
    Capture, ContactSource, Engine, JobId, JobSpec, Outcome, PowerParams, RecordKind, ServiceRate,
    Subject,
};
use oal_scenario::geometry::orbit::{
    Elements, Env, Gravity, LinkParams, Refine, Shell, Sun, EARTH_RADIUS_KM,
};
use oal_scenario::geometry::{
    best_offset, chain_roles, compile, spec_of, GeoSpec, StationSpec, Topology,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

const Q: i64 = 512;
const G: u32 = 0xF000_0000;
const H2: i64 = 7_200_000_000;

fn a_km() -> f64 {
    EARTH_RADIUS_KM + 560.0
}

fn mean_motion() -> f64 {
    (oal_scenario::geometry::orbit::MU_KM3_S2 / a_km().powi(3)).sqrt()
}

/// Asserts a generated contact edge lies within q of the closed form, on the protective side.
fn contact_edges(w: (i64, i64), open_s: f64, close_s: f64) {
    let (o, c) = (open_s * 1e6, close_s * 1e6);
    assert!(
        w.0 as f64 >= o - 1.0 && (w.0 as f64) < o + Q as f64,
        "open {} vs {o}",
        w.0
    );
    assert!(
        w.1 as f64 <= c + 1.0 && (w.1 as f64) > c - Q as f64,
        "close {} vs {c}",
        w.1
    );
}

fn spec(name: &str, horizon_s: i64) -> GeoSpec {
    let mut s = GeoSpec::new(name, Time::secs(horizon_s));
    s.gravity = Gravity::Spherical;
    s
}

fn station(terminals: u8, mask: f64) -> StationSpec {
    StationSpec {
        role: "G".into(),
        id: G,
        lat_deg: 0.0,
        lon_deg: 0.0,
        min_elevation_deg: mask,
        terminals,
    }
}

fn windows(sc: &oal_core::Scenario, a: u32, b: u32) -> Vec<(i64, i64)> {
    sc.contacts
        .windows(AssetId(a), AssetId(b))
        .iter()
        .map(|w| (w.start.0, w.end.0))
        .collect()
}

/// G1: one equatorial satellite over an equatorial station.
fn g1_spec(mask: f64) -> GeoSpec {
    let mut s = spec("g1", 7200);
    s.irregular = vec![Elements::from_degrees(560.0, 0.0, 0.0, -30.0)];
    s.stations = vec![station(1, mask)];
    s
}

#[test]
fn g1_ground_pass_matches_the_closed_form() {
    let c = compile(&g1_spec(10.0), None).unwrap();
    let w = windows(&c.scenario, 0, G);
    assert_eq!(
        w,
        [(254_497_792, 772_633_088), (6_417_284_096, 6_935_419_904)]
    );
    let e = 10f64.to_radians();
    let half = (EARTH_RADIUS_KM / a_km() * e.cos()).acos() - e;
    assert!((half.to_degrees() - 15.1335).abs() < 1e-4);
    let rel = mean_motion() - oal_scenario::geometry::orbit::EARTH_RATE_RAD_S;
    let (open, close) = (
        (30f64.to_radians() - half) / rel,
        (30f64.to_radians() + half) / rel,
    );
    assert!((open - 254.4975).abs() < 1e-3 && (close - 772.6336).abs() < 1e-3);
    contact_edges(w[0], open, close);
    let repeat = TAU / rel;
    assert!((repeat - 6162.7865).abs() < 1e-3);
    contact_edges(w[1], open + repeat, close + repeat);
    // Mask 0.
    let c0 = compile(&g1_spec(0.0), None).unwrap();
    assert_eq!(windows(&c0.scenario, 0, G)[0], (116_785_664, 910_345_728));
    // Ground delay: the slant range at a 10° mask from 560 km.
    assert_eq!(c.report.ground_delay_us, 6_136);
}

/// G1e: local service over the G1 passes. 12 jobs at t = 0, 20 s per job, 50 MB results at
/// 1 MB/s: ten results fit the first pass; the tenth is credited at 754.497792 + 0.006136 s; the
/// eleventh is interrupted at the close with 18,135,296 bytes kept and its last byte leaves at
/// 6449.148800 s.
#[test]
fn g1e_local_service_over_two_passes() {
    let mut s = g1_spec(10.0);
    s.horizon = Time::secs(7000);
    s.defaults.service = ServiceRate::secs_per_job(20);
    let mut sc = compile(&s, None).unwrap().scenario;
    for k in 0..12 {
        sc.jobs.push(JobSpec {
            id: JobId(1 + k),
            input_bytes: 1_000_000,
            result_bytes: 50_000_000,
            work: oal_contract::REFERENCE_JOB_WORK,
            release: Time::ZERO,
            deadline: Time::secs(800),
            value: 1,
            holder: AssetId(0),
            model_version: 1,
        });
    }
    let r = run_spied(&sc, None, "local_only", 7).unwrap();
    let e = &r.engine;
    e.check_invariants().unwrap();
    let mut on_time: Vec<Time> = e.credits().filter(|c| c.on_time).map(|c| c.at).collect();
    on_time.sort();
    assert_eq!(on_time.len(), 10);
    assert_eq!(on_time[9], Time(754_497_792 + 6_136));
    let cut: Vec<_> = e
        .ledger()
        .of_kind(RecordKind::TxInterrupted)
        .filter(|x| x.outcome == Outcome::Kept)
        .collect();
    assert_eq!(cut.len(), 1);
    assert_eq!(cut[0].time, Time(772_633_088));
    assert_eq!(cut[0].bytes, 18_135_296);
    let late: Vec<Time> = e.credits().filter(|c| !c.on_time).map(|c| c.at).collect();
    assert!(
        late.contains(&Time(6_449_148_800 + 6_136)),
        "eleventh result's last byte leaves at 6449.148800 s: {late:?}"
    );
}

/// G2: two satellites in one plane 30° apart see each other for the whole run; 60° apart the
/// line of sight passes 369.5 km below the surface.
#[test]
fn g2_in_plane_neighbours() {
    let mut s = spec("g2", 7200);
    s.gravity = Gravity::J2;
    s.irregular = vec![
        Elements::from_degrees(560.0, 30.0, 0.0, 0.0),
        Elements::from_degrees(560.0, 30.0, 0.0, 30.0),
        Elements::from_degrees(560.0, 30.0, 0.0, 60.0),
    ];
    s.topology = Topology::Explicit(vec![(0, 1), (0, 2)]);
    let c = compile(&s, None).unwrap();
    assert_eq!(windows(&c.scenario, 0, 1), [(0, H2)]);
    // A declared link always gets a LinkSpec, even with no window.
    assert!(windows(&c.scenario, 0, 2).is_empty());
    assert_eq!(c.scenario.links.len(), 2);
    assert_eq!(c.report.isl_delay_us, 16_679);
    let chord = 2.0 * a_km() * 15f64.to_radians().sin();
    assert!((chord - 3591.444).abs() < 1e-3);
    let low = a_km() * 30f64.to_radians().cos() - EARTH_RADIUS_KM;
    assert!((low + 369.5).abs() < 0.1, "{low}");
    let o = |u| {
        oal_scenario::geometry::orbit::Orbit::new(
            &Elements::from_degrees(560.0, 30.0, 0.0, u),
            Gravity::J2,
        )
        .unwrap()
    };
    let w = oal_scenario::geometry::orbit::pair_link_windows(
        &oal_scenario::geometry::orbit::Asset {
            id: 0,
            orbit: o(0.0),
        },
        &oal_scenario::geometry::orbit::Asset {
            id: 1,
            orbit: o(30.0),
        },
        &LinkParams::new(5000.0, 80.0),
        &Refine::new(1000),
        0,
        H2,
    )
    .unwrap();
    assert_eq!(w[0].clip, 3);
    assert!((w[0].peak_range_km - 3591.444).abs() < 1e-3);
}

fn fixed_sun() -> Env {
    Env {
        earth_angle0_rad: 0.0,
        sun: Sun {
            longitude0_rad: 0.0,
            rate_rad_s: 0.0,
            obliquity_rad: Sun::default().obliquity_rad,
        },
    }
}

fn g3(env: Env, gravity: Gravity) -> GeoSpec {
    let mut s = spec("g3", 5000);
    s.gravity = gravity;
    s.env = env;
    s.irregular = vec![Elements::from_degrees(560.0, 0.0, 0.0, 90.0)];
    s.illumination = true;
    s.treatments.power = oal_core::Constraint::Modelled;
    s
}

/// G3: the cylindrical shadow of an equatorial satellite.
#[test]
fn g3_shadow_edges() {
    let half = (EARTH_RADIUS_KM / a_km()).asin();
    assert!((half.to_degrees() - 66.8220).abs() < 1e-4);
    let n = mean_motion();
    let (entry, exit) = ((TAU / 4.0 - half) / n * 1e6, (TAU / 4.0 + half) / n * 1e6);
    for (env, gravity, want) in [
        (
            fixed_sun(),
            Gravity::Spherical,
            (370_295_296, 2_505_416_192),
        ),
        (
            Env::default(),
            Gravity::Spherical,
            (370_357_248, 2_505_835_008),
        ),
        (fixed_sun(), Gravity::J2, (369_281_536, 2_498_558_464)),
        (Env::default(), Gravity::J2, (369_342_976, 2_498_975_232)),
    ] {
        let c = compile(&g3(env, gravity), None).unwrap();
        let steps = c.scenario.energy.steps_of(AssetId(0));
        assert_eq!(
            steps,
            [(Time(want.0), 0), (Time(want.1), PPM)],
            "{gravity:?}"
        );
        if gravity == Gravity::Spherical && env == fixed_sun() {
            // Protective rounding: entry early, exit late, within q.
            assert!((want.0 as f64) <= entry && entry - (want.0 as f64) < Q as f64);
            assert!((want.1 as f64) >= exit && (want.1 as f64) - exit < Q as f64);
            assert_eq!(want.1 - want.0, 2_135_120_896);
        }
    }
    // Unconstrained treatments leave illumination unread and unset.
    let mut s = g3(fixed_sun(), Gravity::Spherical);
    s.treatments.power = oal_core::Constraint::Unconstrained;
    assert!(compile(&s, None)
        .unwrap()
        .scenario
        .energy
        .illumination
        .is_empty());
}

/// G3e: an idle compute satellite with a 10 kW bus drains its store by exactly
/// `bus_mw × 2,135,120,896 / 1000` µJ across the shadow.
#[test]
fn g3e_shadow_drains_the_store_at_the_bus_load() {
    let c = compile(&g3(fixed_sun(), Gravity::Spherical), None).unwrap();
    let mut sc = c.scenario;
    let hw = &mut sc.nodes[0].hardware;
    hw.bus_mw = 10_000_000;
    hw.solar_mw = 190_000_000;
    hw.battery_uj = 100_000_000_000_000;
    let p = PowerParams::from_hardware(hw);
    sc.energy.nodes[0].power = Some(p.clone());
    let (entry, exit) = (Time(370_295_296), Time(2_505_416_192));
    let mut stored = Vec::new();
    for h in [entry, exit] {
        let mut x = sc.clone();
        x.horizon = h;
        let mut e = Engine::new(&x, 7, Capture::Off).unwrap();
        e.run(|_| oal_policy::by_name("local_only").unwrap())
            .unwrap();
        let changes: Vec<Time> = e
            .ledger()
            .of_kind(RecordKind::IlluminationChanged)
            .map(|r| r.time)
            .collect();
        assert_eq!(changes.last(), Some(&h));
        let pw = e.power(AssetId(0)).unwrap();
        assert_eq!(pw.since, h);
        stored.push(pw.stored_uj());
    }
    assert_eq!(stored[0], p.capacity_uj, "full at entry");
    assert_eq!(stored[0] - stored[1], 21_351_208_960_000);
}

/// G4: an equatorial and a polar satellite; range binds (grazing 93.9 km at 5000 km).
#[test]
fn g4_crossing_planes() {
    let mut s = spec("g4", 7200);
    s.irregular = vec![
        Elements::from_degrees(560.0, 0.0, 0.0, 0.0),
        Elements::from_degrees(560.0, 90.0, 0.0, 20.0),
    ];
    s.topology = Topology::Explicit(vec![(0, 1)]);
    let c = compile(&s, None).unwrap();
    assert_eq!(
        windows(&c.scenario, 0, 1),
        [
            (0, 297_561_600),
            (2_258_626_560, 3_173_272_576),
            (5_134_337_536, 6_048_984_064)
        ]
    );
    // Closed form: open iff cos(2u + 20°) >= 2(1 - 2 sh²) - cos 20°, sh = 5000 / 2a.
    let sh: f64 = 5000.0 / (2.0 * a_km());
    let thr = 2.0 * (1.0 - 2.0 * sh * sh) - 20f64.to_radians().cos();
    assert!((thr - 0.540964).abs() < 1e-6);
    let graze = a_km() * (1.0 - sh * sh).sqrt() - EARTH_RADIUS_KM;
    assert!((graze - 93.9).abs() < 0.05);
    let n = mean_motion();
    let close0 = ((thr.acos() - 20f64.to_radians()) / 2.0) / n;
    contact_edges((0, 297_561_600), 0.0, close0);
}

/// G5: two satellites over one single-terminal station.
#[test]
fn g5_terminal_contention_at_a_station() {
    for terminals in [1u8, 2] {
        let mut s = g1_spec(10.0);
        s.irregular
            .push(Elements::from_degrees(560.0, 0.0, 0.0, -60.0));
        s.stations = vec![station(terminals, 10.0)];
        let sc = compile(&s, None).unwrap().scenario;
        assert_eq!(windows(&sc, 1, G)[0], (768_063_488, 1_286_198_784));
        let r = run_spied(&sc, None, "local_only", 7).unwrap();
        let rec = |kind| {
            r.engine
                .ledger()
                .of_kind(kind)
                .filter(|x| x.subject == Subject::Link(AssetId(1), AssetId(G)))
                .filter(|x| x.time < Time::secs(2000))
                .map(|x| x.time)
                .collect::<Vec<_>>()
        };
        let busy = rec(RecordKind::TerminalsBusy);
        let alloc = rec(RecordKind::TerminalsAllocated);
        let up = rec(RecordKind::LinkUp);
        if terminals == 1 {
            assert_eq!(busy, [Time(768_063_488)]);
            assert_eq!(alloc[0], Time(772_633_088));
            assert_eq!(up[0], Time(772_633_088));
        } else {
            assert!(busy.is_empty());
            assert_eq!(up[0], Time(768_063_488));
        }
    }
}

fn shell96_spec(sets: &[&str]) -> (GeoSpec, fleet_sample::Fleet) {
    let mut m = oal_scenario::Manifest::from_path(
        &oal_scenario::scenarios_dir().join("geo-shell96-split.toml"),
    )
    .unwrap();
    m.apply_sets(sets).unwrap();
    let (spec, fleet, ..) = spec_of(&m).unwrap();
    (spec, fleet)
}

/// G6: forecasts from estimates aged 3600 s at the epoch, for asset 25 over G2.
#[test]
fn g6_forecast_error_shifts_the_predicted_pass() {
    let (mut s, fleet) = shell96_spec(&[]);
    let g2 = AssetId(0xF000_0002);
    let truth = compile(&s, Some(&fleet)).unwrap();
    // E (asset 25) keeps no ground windows on the island, so read its true pass from the
    // open-mesh parent.
    s.incident = None;
    s.outages.clear();
    s.background = None;
    let open = compile(&s, Some(&fleet)).unwrap();
    let pass = windows(&open.scenario, 25, g2.0)
        .into_iter()
        .find(|w| w.0 > 1_700_000_000)
        .unwrap();
    assert_eq!(pass.0, 1_821_986_816);
    let _ = truth;
    for (e0, e1_km_s, want) in [
        (7.600424, 0.0, 1_820_928_512),
        (-76.00424, 0.0, 1_832_571_392),
        (0.0, 7.600424 / 3600.0, 1_820_393_472),
    ] {
        s.errors.overrides = BTreeMap::from([(25, (e0, e1_km_s))]);
        let c = compile(&s, Some(&fleet)).unwrap();
        let f = c
            .scenario
            .forecasts
            .iter()
            .find(|f| f.node == AssetId(25) && f.station == g2 && f.opens.0 > 1_700_000_000)
            .unwrap();
        assert_eq!(f.opens.0, want, "e0 {e0} e1 {e1_km_s}");
        assert_eq!(f.issued, Time::secs(-3600));
    }
    // First order: 0.1396 s early per km ahead at 560 km / 30°.
    let shift = (1_821_986_816 - 1_820_928_512) as f64 / 1e6 / 7.600424;
    assert!((shift - 0.1396).abs() < 0.003, "{shift}");
}

/// G6b: the estimation seed changes knowledge and nothing physical.
#[test]
fn g6b_estimation_seed_moves_forecasts_and_job_fields_only() {
    let load = |seed: &str| {
        oal_scenario::load(
            &oal_scenario::scenarios_dir().join("geo-shell96-split.toml"),
            &[
                format!("scenario.private.estimation.seed={seed}"),
                "scenario.treatments.power=modelled".into(),
                "scenario.energy.illumination=geometric".into(),
            ],
        )
        .unwrap()
    };
    let (a, b) = (load("7"), load("8"));
    let (x, y) = (&a.scenario, &b.scenario);
    assert_eq!(x.contacts, y.contacts);
    assert_eq!(x.links, y.links);
    assert_eq!(x.nodes, y.nodes);
    assert!(!x.energy.illumination.is_empty());
    assert_eq!(x.energy, y.energy);
    let (ra, rb) = (
        a.geometry.as_ref().unwrap().incident.clone().unwrap(),
        b.geometry.as_ref().unwrap().incident.clone().unwrap(),
    );
    assert_eq!(
        (ra.pass, ra.cut_end, ra.keep_end),
        (rb.pass, rb.cut_end, rb.keep_end)
    );
    assert_eq!(
        a.geometry.as_ref().unwrap().window_digest,
        b.geometry.as_ref().unwrap().window_digest
    );
    assert_ne!(x.forecasts, y.forecasts);
    assert_ne!(ra.release, rb.release);
    assert_ne!(ra.deadline, rb.deadline);
    assert_eq!(x.scoring.cut_end, y.scoring.cut_end);
    assert_ne!(x.scoring.cut_start, y.scoring.cut_start);
}

/// G7: the baked scenario, the contact source, a JSON round trip and an exported scripted
/// manifest all run to the same digest.
#[test]
fn g7_scripted_and_geometric_runs_are_identical() {
    let path = oal_scenario::scenarios_dir().join("geo-shell96-split.toml");
    let m = oal_scenario::Manifest::from_path(&path).unwrap();
    let (spec, fleet, policy, ..) = spec_of(&m).unwrap();
    let c = compile(&spec, Some(&fleet)).unwrap();
    assert_eq!(c.contacts.to_scripted(), c.scenario.contacts);
    let run = |e: &mut Engine| {
        e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
            .unwrap();
        e.check_invariants().unwrap();
        e.digest()
    };
    let baked = run(&mut Engine::new(&c.scenario, 7, Capture::Off).unwrap());
    let sourced =
        run(&mut Engine::with_contacts(&c.scenario, &c.contacts, 7, Capture::Off).unwrap());
    let json: oal_core::Scenario =
        serde_json::from_str(&serde_json::to_string(&c.scenario).unwrap()).unwrap();
    assert_eq!(json, c.scenario);
    let round = run(&mut Engine::new(&json, 7, Capture::Off).unwrap());
    assert_eq!(baked, sourced);
    assert_eq!(baked, round);
    // Export the geometric run's windows as a scripted manifest and resolve it on the
    // scripted path: the same scenario, so the same digest.
    let text =
        oal_scenario::geometry::export_scripted(&c.scenario, "geo-fleet-96.toml", &policy).unwrap();
    let scripted = oal_scenario::Manifest::parse(&text, &oal_scenario::scenarios_dir())
        .unwrap()
        .resolve()
        .unwrap();
    assert!(scripted.geometry.is_none());
    assert_eq!(scripted.scenario, c.scenario);
    let exported = run(&mut Engine::new(&scripted.scenario, 7, Capture::Off).unwrap());
    assert_eq!(baked, exported);
}

/// G8: the declared topology.
#[test]
fn g8_plus_grid_topology() {
    let (mut s, fleet) = shell96_spec(&[]);
    s.outages.clear();
    s.incident = None;
    s.background = None;
    let c = compile(&s, Some(&fleet)).unwrap();
    let sc = &c.scenario;
    let isl: Vec<_> = sc.links.iter().filter(|l| !l.b.is_external()).collect();
    assert_eq!(isl.len(), 192);
    let mut degree: BTreeMap<AssetId, usize> = BTreeMap::new();
    for l in &isl {
        *degree.entry(l.a).or_default() += 1;
        *degree.entry(l.b).or_default() += 1;
        assert!(l.a < l.b);
        assert_eq!(windows(sc, l.a.0, l.b.0), [(0, H2)], "{}-{}", l.a, l.b);
    }
    assert!(degree.values().all(|d| *d == 4));
    // Asset 25's declared neighbours, in canonical link order.
    let n25: Vec<u32> = sc
        .links
        .iter()
        .filter(|l| !l.b.is_external() && (l.a.0 == 25 || l.b.0 == 25))
        .map(|l| if l.a.0 == 25 { l.b.0 } else { l.a.0 })
        .collect();
    assert_eq!(n25, [14, 24, 26, 36]);
    // Its peer aliases are those four in the kernel's seed-keyed permutation, sorted by the
    // stateless draw on (seed, node, peer) and not by declaration order or asset ID. The
    // permutation depends only on the seed, the node and the neighbour set, which a slice
    // keeps (stubs carry parent IDs), so the alias of a peer is the same in slice and parent.
    let aliases = |seed: u64| -> Vec<u32> {
        let e = Engine::new(sc, seed, Capture::Off).unwrap();
        e.knowledge(AssetId(25))
            .unwrap()
            .peers
            .iter()
            .map(|p| p.asset.0)
            .collect()
    };
    let keyed = |seed: u64| -> Vec<u32> {
        let mut v = n25.clone();
        v.sort_by_key(|p| {
            (
                oal_core::rng::draw(seed, "peer_alias", 25, *p as u64, 0),
                *p,
            )
        });
        v
    };
    let mut orders = BTreeSet::new();
    for seed in [7u64, 0, 1, 2, 3, 1000] {
        let got = aliases(seed);
        assert_eq!(got, keyed(seed), "seed {seed}");
        let mut set = got.clone();
        set.sort_unstable();
        assert_eq!(set, n25, "seed {seed}");
        orders.insert(got);
    }
    // The permutation rotates between seeds.
    assert!(orders.len() > 1);
    // The wrap: (7, j) to (0, j).
    for j in 0..12u32 {
        assert!(isl.iter().any(|l| l.a.0 == j && l.b.0 == 84 + j));
    }
    // What geometry offers asset 25 over 6000 s: 22 partners, 8 of them permanent.
    let con = oal_scenario::geometry::orbit::Constellation::new(s.shells.clone(), vec![]).unwrap();
    let assets = con.assets(Gravity::J2).unwrap();
    let rep = oal_scenario::geometry::orbit::link_windows(
        &assets,
        &LinkParams::new(5000.0, 80.0),
        &Refine::new(1000).with_threads(2),
        0,
        6_000_000_000,
    )
    .unwrap();
    let (mut partners, mut permanent) = (BTreeSet::new(), BTreeSet::new());
    for w in &rep.windows {
        for (me, o) in [(w.a, w.b), (w.b, w.a)] {
            if me == 25 {
                partners.insert(o);
                if w.open == 0 && w.close == 6_000_000_000 {
                    permanent.insert(o);
                }
            }
        }
    }
    assert_eq!(partners.len(), 22);
    assert_eq!(
        permanent.into_iter().collect::<Vec<_>>(),
        [4, 14, 15, 24, 26, 36, 47, 58]
    );
    // shell24 is planes 0 and 1 of shell96, bit for bit.
    let s24 = Shell {
        planes: 2,
        slots: 12,
        altitude_km: 560.0,
        inclination_rad: 30f64.to_radians(),
        raan0_rad: 0.0,
        raan_spread_rad: 90f64.to_radians(),
        phasing: 0.25,
    };
    let c24 = oal_scenario::geometry::orbit::Constellation::new(vec![s24], vec![]).unwrap();
    for id in 0..24 {
        assert_eq!(c24.elements(id), con.elements(id), "asset {id}");
    }
    // The pinned offset is the best one at three sizes.
    for (p, q) in [(8, 12), (25, 40), (100, 100)] {
        let (k, _) = best_offset(&Shell::delta(p, q, 560.0, 30.0, 1.0), Gravity::J2).unwrap();
        assert_eq!(k, -1, "{p}x{q}");
    }
    let (_, worst) = best_offset(&Shell::delta(8, 12, 560.0, 30.0, 1.0), Gravity::J2).unwrap();
    assert!((worst - 3083.3).abs() < 0.1, "{worst}");
}

/// G9: roles by the chain rule.
#[test]
fn g9_roles_by_the_chain_rule() {
    let want96: BTreeMap<String, u32> = [
        ("R", 30),
        ("A", 29),
        ("B", 28),
        ("C", 27),
        ("D", 26),
        ("E", 25),
        ("F", 24),
    ]
    .map(|(r, a)| (r.to_string(), a))
    .into();
    let want24: BTreeMap<String, u32> = [
        ("R", 2),
        ("A", 3),
        ("B", 4),
        ("C", 5),
        ("D", 6),
        ("E", 7),
        ("F", 8),
    ]
    .map(|(r, a)| (r.to_string(), a))
    .into();
    for (manifest, want, matches) in [
        ("geo-shell96-split.toml", want96, 8u32),
        ("geo-shell24-split.toml", want24, 4),
    ] {
        let path = oal_scenario::scenarios_dir().join(manifest);
        let l = oal_scenario::load(&path, &[] as &[&str]).unwrap();
        assert_eq!(l.geometry.as_ref().unwrap().roles, want, "{manifest}");
        let (spec, fleet, ..) =
            spec_of(&oal_scenario::Manifest::from_path(&path).unwrap()).unwrap();
        let con = oal_scenario::geometry::orbit::Constellation::new(spec.shells, vec![]).unwrap();
        let kinds: Vec<_> = (0..con.len())
            .map(|i| {
                if fleet.sample(i).unwrap().kind == "compute" {
                    oal_core::NodeKind::Compute
                } else {
                    oal_core::NodeKind::Relay
                }
            })
            .collect();
        assert!(chain_roles(&con, &kinds, matches - 1).is_ok());
        assert!(chain_roles(&con, &kinds, matches).is_err());
    }
}

/// G10: the resolved incident, and the guard.
#[test]
fn g10_incident_values_and_guard() {
    let zero = [
        "scenario.estimation.sigma0_km=0",
        "scenario.estimation.sigma_rate_km_per_day=0",
    ];
    for (manifest, ret, station, pass) in [
        (
            "geo-shell96-split.toml",
            26,
            "G2",
            (1_316_643_840, 1_823_222_784),
        ),
        (
            "geo-shell24-split.toml",
            8,
            "G0",
            (8_084_249_088, 8_554_740_736),
        ),
    ] {
        let path = oal_scenario::scenarios_dir().join(manifest);
        let l = oal_scenario::load(&path, &zero).unwrap();
        let r = l.geometry.as_ref().unwrap().incident.clone().unwrap();
        assert_eq!(
            (r.return_asset, r.station.as_str(), r.pass),
            (ret, station, pass)
        );
        assert_eq!(r.cut_end, pass.0);
        assert_eq!(r.forecast.0, pass.0, "zero error forecasts the truth");
        assert_eq!(r.release, pass.0 - 600_000_000);
        assert_eq!(r.keep_end, pass.0 + 30_000_000);
        assert_eq!(
            (l.scenario.scoring.cut_start, l.scenario.scoring.cut_end),
            (Time(r.release), Time(r.cut_end))
        );
        // With the default error draw, job fields are anchored on the forecast.
        let d = oal_scenario::load(&path, &[] as &[&str]).unwrap();
        let rd = d.geometry.as_ref().unwrap().incident.clone().unwrap();
        assert_eq!(rd.release, rd.forecast.0 - 600_000_000);
        assert_eq!(rd.deadline, rd.forecast.0 + 30_000_000);
        let cohort: Vec<_> = d.scenario.jobs.iter().filter(|j| j.id.0 <= 24).collect();
        assert_eq!(cohort.len(), 24);
        assert!(cohort
            .iter()
            .all(|j| j.release.0 == rd.release && j.deadline.0 == rd.deadline));
        // Forecasts are sorted as the record expects.
        let keys: Vec<_> = d
            .scenario
            .forecasts
            .iter()
            .map(|f| (f.node, f.opens, f.station))
            .collect();
        assert!(keys.windows(2).all(|w| w[0] <= w[1]));
    }
    let err = oal_scenario::load(
        &oal_scenario::scenarios_dir().join("geo-shell96-split.toml"),
        &["scenario.private.incident.return_role=E"],
    )
    .unwrap_err();
    assert!(
        err.contains("asset 26") && err.contains("G2") && err.contains("1316.6"),
        "{err}"
    );
}

/// Resolve refuses what the kernel cannot run.
#[test]
fn geometric_resolve_refuses_unsupported_inputs() {
    let path = oal_scenario::scenarios_dir().join("geo-shell96-split.toml");
    for (set, needle) in [
        ("scenario.link_classes.isl.acquisition_s=2", "acquisition_s"),
        ("population.defaults.terminals=4", "terminals"),
        (
            "scenario.private.incident.return_not_before_s=99999",
            "no pass",
        ),
    ] {
        let r = oal_scenario::load(&path, &[set]);
        let e = r.err().unwrap_or_else(|| panic!("{set} resolved"));
        assert!(e.contains(needle), "{set}: {e}");
    }
    let mut m = oal_scenario::Manifest::from_path(&path).unwrap();
    m.set("scenario.scoring.cut_s", "1").unwrap();
    assert!(m.resolve().unwrap_err().contains("scenario.scoring"));
}
