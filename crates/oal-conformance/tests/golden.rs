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
        "f1ec3d675a444c5d19b6f012aca8471b7a1f7af5ff38850985adb3a0bee5a918",
        "243813b1419d01bdfe1f4f14d3ffafb3aeddf82c6d97266caa4fa8d84493afa8",
        "339f9913f88d1852ee02df26aa0f459f85c510eb4ad3257ffd3ab9c17ed5f9cf",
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
