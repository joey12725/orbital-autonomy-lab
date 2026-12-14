//! Pinned digests. A change here means the engine's committed history changed: review the
//! ledger difference before updating the pins. Debug and release builds must agree.

use oal_conformance::{run, split24_with};

#[test]
fn split24_digests_are_pinned() {
    let got: Vec<String> = ["local_only", "static_split", "greedy_pull"]
        .iter()
        .map(|p| run(&split24_with(30, 95, 600), p).digest().to_string())
        .collect();
    let want = [
        "ba01bccb785c8ef7f6a31d6a06695590f2272bb032ac030e4009e2a1ee8c6cd4",
        "cd286df84a8fa84b8afc5d55e85499b6620829fbcf336146cccc427b53b43191",
        "969ec4086be697b30e5e961b2ff18dd3dd78ae6861cb269f460707d7622b42a5",
    ];
    assert_eq!(got, want);
}

/// The hardware every parent asset of the mixed example fleet resolves to, as integers.
///
/// `experiments/fleet` samples with the platform's `f64` `exp`, `ln` and `cos`, not `libm`, and
/// is left unmodified. Its draws feed power, compute-scale cells and records through
/// `oal_scenario::hardware_of`. This pin turns a platform or toolchain difference in those draws
/// into a failing test instead of a silent change of physics.
#[test]
fn resolved_fleet_hardware_is_pinned() {
    let path = oal_scenario::scenarios_dir().join("../experiments/fleet/mixed.toml");
    let fleet = fleet_sample::Fleet::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(fleet.count(), 1000);
    let mut bytes = Vec::new();
    for id in 0..fleet.count() {
        let s = fleet.sample(id).unwrap();
        let h = oal_scenario::hardware_of(&s);
        bytes.extend_from_slice(&id.to_le_bytes());
        bytes.extend_from_slice(s.kind.as_bytes());
        bytes.push(0);
        for x in [
            u64::from(h.altitude_m),
            h.link_bps,
            h.solar_mw,
            h.battery_uj,
            h.cooling_mw,
            u64::from(h.bus_mw),
            u64::from(h.payload_mw),
            u64::from(h.radio_mw),
            u64::from(h.reserve_ppm),
            h.hot_limit_mk as u64,
        ] {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    // Three of the fixture's assets, readable, then the whole population.
    let one = |id: u32| oal_scenario::hardware_of(&fleet.sample(id).unwrap());
    assert_eq!(
        [one(42).battery_uj, one(999).battery_uj, one(1).battery_uj],
        [
            403_796_759_472_054,
            337_375_522_145_787,
            344_696_423_832_833
        ]
    );
    assert_eq!(
        format!("{:016x}", oal_contract::fnv1a64(&bytes)),
        "3bd4154a82cbd834"
    );
}
