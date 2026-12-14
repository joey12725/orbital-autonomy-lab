//! Relay cooling is the same in the nominal and tight thermal families of Experiment E
//! (docs/amendments.md entry 49). The tight family scales
//! compute cooling only, through the per-kind `cooling_factor`; the block factor stays 1, so
//! the relays' sampled cooling reaches their heat stores unchanged. Checked on the resolved
//! 96-node development parent of `scenarios/mission-e.toml`, at the heat stores the engine
//! configures, not only in the manifest. Synthetic constants.

use oal_contract::AssetId;
use oal_core::{Capture, Engine};
use oal_scenario::mission_gen::{dev_seeds, generate, Arm, Config, Parent};

fn engine(cfg: &Config, parent: &Parent, label: &str) -> (Engine, Vec<AssetId>, Vec<AssetId>) {
    let ep = generate(cfg, parent, Arm::parse(label).unwrap()).unwrap();
    let mut e = Engine::new(&ep.scenario, parent.seed, Capture::Off).unwrap();
    // The stores are configured when the episode starts, at the first advance.
    e.advance().unwrap();
    (e, ep.layout.relays.clone(), ep.layout.compute.clone())
}

#[test]
fn relay_cooling_is_identical_in_the_nominal_and_tight_families() {
    let cfg = Config::experiment_e().unwrap();
    let parent = Parent::resolve(&cfg, dev_seeds().start).unwrap();
    for factor in ["0.75", "1.00", "1.25"] {
        let (n, relays, compute) = engine(&cfg, &parent, &format!("E1-nominal-{factor}"));
        let (t, relays_t, compute_t) = engine(&cfg, &parent, &format!("E1-tight-{factor}"));
        assert_eq!((&relays, &compute), (&relays_t, &compute_t));
        assert!(!relays.is_empty() && !compute.is_empty());
        let mut modelled = 0;
        for a in &relays {
            let (hn, ht) = (n.thermal(*a).unwrap(), t.thermal(*a).unwrap());
            assert_eq!(hn.active, ht.active, "relay {a}");
            assert_eq!(hn.cooling_mw, ht.cooling_mw, "relay {a} cooling");
            assert_eq!(hn.params, ht.params, "relay {a} heat store");
            if hn.active {
                assert!(hn.cooling_mw > 0, "relay {a}");
                modelled += 1;
            }
        }
        assert_eq!(
            modelled,
            relays.len(),
            "every relay has a modelled heat store"
        );
        for a in &compute {
            let (hn, ht) = (n.thermal(*a).unwrap(), t.thermal(*a).unwrap());
            assert!(hn.active && ht.active, "compute {a}");
            assert_eq!(hn.cooling_mw, 160_000_000, "compute {a} nominal");
            assert_eq!(ht.cooling_mw, 110_000_000, "compute {a} tight");
        }
    }
}
