//! Provisioned return forecasts in the Experiment A families (protocol amendment 3).
//!
//! The registered families keep the exact planned contact. The impossible control starves only
//! the realized link: its forecasts state the ample nominal rate. The exploratory sensitivity
//! shifts the relevant forecast's opening and closing together, or omits it, and changes
//! nothing else.

use oal_contract::{Choice, LocalRecord, Policy, Time};
use oal_core::{Capture, Engine, Scenario};
use oal_eval::{diagnose, run_observed};
use oal_policy::Spec;
use oal_scenario::families::{families_dir, Family};
use oal_scenario::split_gen::Episode;
use std::sync::{Arc, Mutex};
use toml::Value;

const DEV: std::ops::Range<u64> = 10_000..10_010;

/// A policy that counts an island node's decisions during the cut whose record shows any
/// ground ETA: a forecast contact of the node's own or a neighbour's advertised one.
struct Spy {
    inner: Box<dyn Policy>,
    etas: Arc<Mutex<usize>>,
    cut_end: Time,
    island: bool,
}

impl Policy for Spy {
    fn name(&self) -> &str {
        "spy"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let own = !r.forecasts.is_empty();
        let peer = r
            .peers
            .iter()
            .any(|p| p.advert.as_ref().is_some_and(|a| a.ground_eta.is_some()));
        if self.island && r.now < self.cut_end && (own || peer) {
            *self.etas.lock().unwrap() += 1;
        }
        self.inner.decide(r)
    }
}

const CUTS: [(&str, i64); 3] = [("c02", 120), ("c10", 600), ("c30", 1800)];

fn family(sub: &str, name: &str) -> Family {
    Family::load_dir(&families_dir().join(sub))
        .unwrap()
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("family {name}"))
}

/// `(node, opens, closes, rate)` of every forecast, in order.
fn forecasts(sc: &Scenario) -> Vec<(String, i64, i64, u64)> {
    sc.forecasts
        .iter()
        .map(|f| (format!("{:?}", f.node), f.opens.0, f.closes.0, f.rate))
        .collect()
}

/// Everything exogenous except the forecasts: realized contacts, rates, jobs, placement,
/// faults and the advert provisioning.
fn realized(ep: &Episode) -> String {
    let sc = &ep.loaded.scenario;
    format!(
        "{}|{}|{}|{}|{}|{}",
        serde_json::to_string(&sc.contacts).unwrap(),
        ep.exo.capacity,
        ep.exo.arrivals,
        ep.exo.placement,
        ep.exo.faults,
        serde_json::to_string(&sc.epoch_adverts).unwrap(),
    )
}

/// The node whose forecast is the return plan: the direct returner, or the relay `R`.
fn relevant(ep: &Episode) -> String {
    let sc = &ep.loaded.scenario;
    let g = sc
        .nodes
        .iter()
        .find(|n| n.role == "G")
        .map(|n| n.asset)
        .unwrap();
    let to_ground: Vec<_> = sc
        .links
        .iter()
        .filter(|l| l.b == g || l.a == g)
        .map(|l| if l.b == g { l.a } else { l.b })
        .collect();
    let r = sc.nodes.iter().find(|n| n.role == "R").map(|n| n.asset);
    let direct = to_ground.iter().find(|a| Some(**a) != r);
    format!("{:?}", direct.copied().or(r).unwrap())
}

#[test]
fn the_impossible_control_forecasts_the_ample_rate_while_the_link_cannot_carry_one_result() {
    for fam in ["prereg_a1", "prereg_a2", "prereg_a3"] {
        let f = family("prereg-a", fam);
        for (c, _) in CUTS {
            for seed in DEV {
                let ample = f.episode(&format!("{c}_ample"), seed).unwrap();
                let imp = f.episode(&format!("{c}_impossible"), seed).unwrap();
                let at = format!("{fam}/{c}/{seed}");
                assert_eq!(
                    forecasts(&imp.loaded.scenario),
                    forecasts(&ample.loaded.scenario),
                    "{at}: the impossible control's forecasts differ from the ample ones"
                );
                // The realized return can carry less than one result in its 30 s.
                let sc = &imp.loaded.scenario;
                let result = sc.jobs[0].result_bytes;
                let starved = sc.links.iter().any(|l| {
                    let rate = l.ab.rate.min(l.ba.rate);
                    rate.saturating_mul(30) < result
                });
                assert!(starved, "{at}: no starved return link");
            }
        }
    }
}

#[test]
fn a_shift_moves_only_the_return_forecast_and_keeps_its_length_and_rate() {
    for fam in ["prereg_a1", "prereg_a2", "prereg_a3"] {
        let f = family("prereg-a", fam);
        for (c, l) in CUTS {
            for seed in DEV.take(4) {
                let regime = format!("{c}_ample");
                let base = f.episode(&regime, seed).unwrap();
                let who = relevant(&base);
                for ppm in [-200_000i64, 200_000] {
                    let ep = f
                        .episode_with(
                            &regime,
                            seed,
                            &[("forecast_shift_ppm", Value::Integer(ppm))],
                        )
                        .unwrap();
                    let at = format!("{fam}/{regime}/{seed} shift {ppm}");
                    assert_eq!(realized(&ep), realized(&base), "{at}");
                    let (a, b) = (
                        forecasts(&base.loaded.scenario),
                        forecasts(&ep.loaded.scenario),
                    );
                    assert_eq!(a.len(), b.len(), "{at}");
                    let dt = l * ppm / 1_000_000 * 1_000_000;
                    let mut moved = 0;
                    for (x, y) in a.iter().zip(&b) {
                        if x.0 == who {
                            assert_eq!((y.1 - x.1, y.2 - x.2, y.3), (dt, dt, x.3), "{at}");
                            moved += 1;
                        } else {
                            assert_eq!(x, y, "{at}: an unrelated forecast moved");
                        }
                    }
                    assert_eq!(moved, 1, "{at}");
                    // The sweep's uncut twin keeps the exact forecast and still generates.
                    let twin = f
                        .episode_with(
                            &regime,
                            seed,
                            &[
                                ("forecast_shift_ppm", Value::Integer(ppm)),
                                ("cut", Value::String("uncut".into())),
                            ],
                        )
                        .unwrap();
                    let plain = f
                        .episode_with(&regime, seed, &[("cut", Value::String("uncut".into()))])
                        .unwrap();
                    assert_eq!(
                        forecasts(&twin.loaded.scenario),
                        forecasts(&plain.loaded.scenario),
                        "{at}"
                    );
                }
            }
        }
    }
}

/// Island decisions during a two-minute cut that see any ground ETA.
fn island_etas(ep: &Episode, seed: u64) -> usize {
    let seen = Arc::new(Mutex::new(0usize));
    let mut e = Engine::new(&ep.loaded.scenario, seed, Capture::Off).unwrap();
    run_observed(&mut e, |n| {
        Box::new(Spy {
            inner: Spec::parse("earliest_delivery").unwrap().build(),
            etas: seen.clone(),
            cut_end: Time::secs(120),
            island: ["D", "E", "F"].contains(&n.role.as_str()),
        })
    })
    .unwrap();
    let n = *seen.lock().unwrap();
    n
}

#[test]
fn omitting_the_return_forecast_removes_it_and_every_eta_derived_from_it() {
    for fam in ["prereg_a1", "prereg_a3"] {
        let f = family("prereg-a", fam);
        let mut with = 0;
        for seed in DEV.take(4) {
            let base = f.episode("c02_ample", seed).unwrap();
            let who = relevant(&base);
            let ep = f
                .episode_with(
                    "c02_ample",
                    seed,
                    &[("forecast_omit", Value::Boolean(true))],
                )
                .unwrap();
            assert_eq!(realized(&ep), realized(&base));
            let (a, b) = (
                forecasts(&base.loaded.scenario),
                forecasts(&ep.loaded.scenario),
            );
            let kept: Vec<_> = a.iter().filter(|x| x.0 != who).cloned().collect();
            assert_eq!(b, kept);
            // No island decision during the cut sees a ground ETA, own or advertised: the only
            // source of one was the omitted forecast. With the forecast, decisions do see one.
            with += island_etas(&base, seed);
            assert_eq!(
                island_etas(&ep, seed),
                0,
                "{fam}/{seed}: a ground ETA was known"
            );
        }
        assert!(
            with > 0,
            "{fam}: no island decision saw an ETA even with the forecast"
        );
    }
}

/// Amendment 3 asks whether a live contact is usable without a forecast. It is not: a node
/// routes results to ground only along a forecast contact or a peer's advertised ETA, so with
/// the return forecast omitted no result reaches ground even while the link is up. The omit
/// variant is therefore labelled a routing limitation, not a forecast-robustness test.
#[test]
fn without_its_forecast_a_live_return_contact_is_not_used_a_routing_limitation() {
    let f = family("prereg-a", "prereg_a1");
    let mut with = 0;
    for seed in DEV.take(5) {
        for (omit, total) in [(false, &mut with), (true, &mut 0)] {
            let ep = f
                .episode_with(
                    "c02_ample",
                    seed,
                    &[("forecast_omit", Value::Boolean(omit))],
                )
                .unwrap();
            let spec = Spec::parse("earliest_delivery").unwrap();
            let mut e = Engine::new(&ep.loaded.scenario, seed, Capture::Off).unwrap();
            let obs = run_observed(&mut e, |_| spec.build()).unwrap();
            let d = diagnose(&e, &obs);
            if omit {
                assert_eq!(d.on_time_value, 0, "seed {seed}: a result reached ground");
            } else {
                *total += d.on_time_value;
            }
        }
    }
    assert!(with > 0, "with the forecast some results must reach ground");
}

/// The exploratory families run the development parents: on each ample condition every draw,
/// role and exogenous input matches the registered family except the forecast treatment, and
/// the shift is one draw per parent shared by the three cuts.
#[test]
fn the_exploratory_families_run_the_development_parents_with_only_the_forecast_changed() {
    let explore = Family::load_dir(&families_dir().join("explore-forecast")).unwrap();
    assert_eq!(explore.len(), 6);
    let mut shifts = std::collections::BTreeMap::new();
    for ex in &explore {
        let (variant, a) = ex
            .name
            .strip_prefix("explore_")
            .and_then(|r| r.split_once('_'))
            .unwrap();
        let dev = family("prereg-a", &format!("prereg_{a}"));
        assert_eq!(ex.regimes.len(), 3);
        for r in &ex.regimes {
            assert!(r.label.ends_with("_ample"), "{}", r.label);
            for seed in DEV {
                let e = ex.episode(&r.label, seed).unwrap();
                let d = dev.episode(&r.label, seed).unwrap();
                let at = format!("{}/{}/{seed}", ex.name, r.label);
                assert_eq!(realized(&e), realized(&d), "{at}");
                assert_eq!(
                    serde_json::to_string(&e.roles).unwrap(),
                    serde_json::to_string(&d.roles).unwrap(),
                    "{at}"
                );
                let strip = |ep: &Episode| {
                    let mut m = ep.draws.clone();
                    let o = m.as_object_mut().unwrap();
                    o.remove("forecast_shift_ppm");
                    o.remove("forecast_omit");
                    serde_json::to_string(&m).unwrap()
                };
                assert_eq!(strip(&e), strip(&d), "{at}");
                if variant == "shift" {
                    let s = e.draws["forecast_shift_ppm"].to_string();
                    let prev = shifts.entry((a.to_string(), seed)).or_insert(s.clone());
                    assert_eq!(*prev, s, "{at}: the shift differs across cuts");
                } else {
                    assert_eq!(e.draws["forecast_omit"].to_string(), "true", "{at}");
                }
            }
        }
    }
    let values: std::collections::BTreeSet<_> = shifts.values().cloned().collect();
    assert_eq!(values.len(), 3, "{values:?}");
}
