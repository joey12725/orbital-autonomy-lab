//! Helpers shared by the power and thermal conformance tests.

#![allow(dead_code)]

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Choice, LocalRecord, Policy, Time};
use oal_core::{Capture, Engine, NodeInfo, Record, RecordKind, Scenario};
use std::path::Path;

/// Picks the first menu entry whose action matches, else abstains.
pub fn pick(r: &LocalRecord, f: impl Fn(&Action) -> bool) -> Choice {
    r.candidates
        .iter()
        .find(|c| f(&c.action))
        .map_or_else(Choice::abstain, |c| Choice::pick(c.id))
}

/// Always runs the job here.
pub fn run_local() -> Box<dyn Policy> {
    Box::new(FnPolicy(|r: &LocalRecord| {
        pick(r, |a| *a == Action::RunLocal)
    }))
}

/// Offers the job to a peer once one is on the menu, abstaining until then.
pub fn offer() -> Box<dyn Policy> {
    Box::new(FnPolicy(|r: &LocalRecord| {
        pick(r, |a| matches!(a, Action::Offer { .. }))
    }))
}

/// Never chooses anything: the policy worker is disabled and the manifest fallback applies.
pub fn disabled() -> Box<dyn Policy> {
    Box::new(FnPolicy(|_: &LocalRecord| Choice::abstain()))
}

/// Runs to the end with a per-node policy and checks the invariants.
pub fn run_with<F: FnMut(&NodeInfo) -> Box<dyn Policy>>(sc: &Scenario, f: F) -> Engine {
    let mut e = Engine::new(sc, 7, Capture::Off).expect("valid scenario");
    e.run(f).expect("run completes");
    e.check_invariants().expect("invariants hold");
    e
}

/// Records of one kind by one actor.
pub fn of(e: &Engine, kind: RecordKind, actor: AssetId) -> Vec<&Record> {
    e.ledger()
        .of_kind(kind)
        .filter(|r| r.actor == Some(actor))
        .collect()
}

/// Times of records of one kind by one actor.
pub fn times(e: &Engine, kind: RecordKind, actor: AssetId) -> Vec<Time> {
    of(e, kind, actor).iter().map(|r| r.time).collect()
}

/// A manifest from `scenarios/` with overrides.
pub fn manifest(name: &str, sets: &[String]) -> Scenario {
    oal_scenario::load(&oal_scenario::scenarios_dir().join(name), sets)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .scenario
}

/// A manifest from `scenarios/` with `from` replaced by `to` in its text, then overrides.
pub fn manifest_edited(name: &str, edits: &[(&str, String)], sets: &[String]) -> Scenario {
    let dir = oal_scenario::scenarios_dir();
    let mut text = std::fs::read_to_string(dir.join(name)).expect("manifest exists");
    for (from, to) in edits {
        assert!(text.contains(from), "{name} has no `{from}`");
        text = text.replacen(from, to, 1);
    }
    let mut m = oal_scenario::Manifest::parse(&text, Path::new(&dir)).expect("parses");
    m.apply_sets(sets).expect("overrides apply");
    m.resolve().expect("resolves").scenario
}

/// The fleet file the manifests bind to.
pub fn fleet() -> fleet_sample::Fleet {
    let path = oal_scenario::scenarios_dir().join("../experiments/fleet/mixed.toml");
    fleet_sample::Fleet::parse(&std::fs::read_to_string(path).expect("fleet")).expect("parses")
}

/// A small deterministic generator for property tests.
pub struct Mix(pub u64);

impl Mix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// A random scenario with modelled power (and heat when `thermal`): two to four compute nodes
/// in a chain with random windows, a ground station, random jobs, random hardware, random
/// eclipses. All values synthetic. Returns the scenario and the satellite assets.
pub fn random_scenario(seed: u64, thermal: bool) -> (Scenario, Vec<AssetId>) {
    use oal_contract::Dur;
    use oal_core::fixture::Builder;
    use oal_core::{
        Constraint, NodeEnergy, PowerParams, ScriptedEclipses, ServiceRate, ThermalParams,
        Treatments,
    };
    let mut m = Mix(seed);
    let h = Time::secs(1500 + m.below(1500) as i64);
    let hs = h.0 / 1_000_000;
    let mut b = Builder::new("random-energy", h);
    let n = 2 + m.below(3) as u32;
    let g = 0xF000_0000u32;
    for i in 1..=n {
        b.compute(
            i,
            &format!("N{i}"),
            20 + m.below(100),
            1 + m.below(2) as u8,
            1 + m.below(3) as u8,
        );
    }
    b.ground(g, "G", 4);
    let span = |m: &mut Mix| {
        let a = m.below(hs as u64 / 2) as i64;
        (
            Time::secs(a),
            Time::secs(a + 60 + m.below(hs as u64 / 2) as i64),
        )
    };
    for i in 1..n {
        let w = span(&mut m);
        b.link(i, i + 1, 1_000_000, Dur::ZERO, &[w]);
    }
    let w = span(&mut m);
    b.link(1, g, 1_000_000, Dur::ZERO, &[w]);
    b.forecast(1, g, w.0, w.1, 1_000_000);
    let mut id = 1;
    for i in 1..=n {
        for _ in 0..(1 + m.below(6)) {
            let rel = Time::secs(m.below(hs as u64 / 2) as i64);
            b.job(id, i, rel, h, 1_000_000 + m.below(10_000_000), 1_000_000);
            id += 1;
        }
    }
    let mut sc = b.build();
    for j in &mut sc.jobs {
        j.work = 200_000 + m.below(3_000_000);
    }
    sc.treatments = Treatments {
        power: Constraint::Modelled,
        thermal: if thermal {
            Constraint::Modelled
        } else {
            Constraint::Unconstrained
        },
    };
    let mut assets = Vec::new();
    let mut ecl = ScriptedEclipses::default();
    for k in 0..n as usize {
        let node = &mut sc.nodes[k];
        node.service = ServiceRate::secs_per_job(20 + m.below(100));
        let hw = &mut node.hardware;
        hw.bus_mw = 50_000 + m.below(150_000) as u32;
        hw.payload_mw = 100_000 + m.below(900_000) as u32;
        hw.radio_mw = 10_000 + m.below(40_000) as u32;
        hw.solar_mw = m.below(2_000_000);
        hw.battery_uj = 100_000_000 + m.below(5_000_000_000);
        hw.reserve_ppm = 200_000 + m.below(200_000) as u32;
        let load = (hw.bus_mw + 2 * hw.payload_mw) as u64;
        hw.cooling_mw = load / 2 + m.below(2 * load);
        hw.hot_limit_mk = 330_000;
        let mut p = PowerParams::from_hardware(hw);
        p.initial_uj = p.capacity_uj / 5 + m.below(p.capacity_uj * 4 / 5 + 1);
        p.payload_margin_ppm = m.below(100_000) as u32;
        p.bus_reserve_ppm = m.below(p.payload_reserve_ppm as u64 / 2) as u32;
        p.bus_margin_ppm = m.below(100_000) as u32;
        p.dwell = Dur::secs(m.below(30) as i64);
        p.charge_eff_ppm = 850_000 + m.below(150_001) as u32;
        p.discharge_eff_ppm = 850_000 + m.below(150_001) as u32;
        if m.below(3) == 0 {
            p.discharge_cap_mw = hw.bus_mw as u64 + m.below(hw.payload_mw as u64 * 2);
        }
        let t = ThermalParams {
            heat_capacity_j_per_k: 2_000 + m.below(50_000),
            sink_mk: 250_000,
            hot_mk: 330_000,
            recover_mk: 320_000,
            crit_mk: 345_000,
            initial_mk: 290_000 + m.below(50_000) as i32,
            external_mw: m.below(load),
            throttle_ppm: 500_000,
        };
        sc.energy.nodes.push(NodeEnergy {
            asset: node.asset,
            power: Some(p),
            thermal: thermal.then_some(t),
        });
        let mut t0 = 0i64;
        for _ in 0..m.below(4) {
            let a = t0 + m.below(hs as u64 / 3) as i64;
            let z = a + 1 + m.below(hs as u64 / 3) as i64;
            ecl.add(&[node.asset], Time::secs(a), Time::secs(z));
            t0 = z;
        }
        assets.push(node.asset);
    }
    sc.energy.illumination = oal_core::energy::schedule(&ecl, &assets, h);
    (sc, assets)
}
