use fleet_sample::Fleet;
const SAMPLE: &str = include_str!("../mixed.toml");
#[test]
fn same_physical_assets_across_slices_and_sweeps() {
    let original = Fleet::parse(SAMPLE).unwrap();
    let changed = Fleet::parse(&SAMPLE.replace("0.75, 1.0, 1.25", "1.50")).unwrap();
    let saved: Vec<_> = (0..original.count())
        .map(|i| original.sample(i).unwrap())
        .collect();
    for id in [999, 7, 113, 410, 42, 0] {
        assert_eq!(saved[id as usize], changed.sample(id).unwrap())
    }
    assert!(original.sample(1000).is_err());
}
#[test]
fn changing_a_distribution_cannot_advance_other_streams() {
    let a = Fleet::parse(SAMPLE).unwrap();
    let b = Fleet::parse(&SAMPLE.replace(
        "{ mean = 99.0, sigma = 10.0, min = 65.0, max = 135.0 }",
        "90.0",
    ))
    .unwrap();
    for id in 0..a.count() {
        let mut x = a.sample(id).unwrap();
        if x.kind == "compute" {
            x.battery_kwh = 90.
        }
        assert_eq!(x, b.sample(id).unwrap());
    }
}
#[test]
fn quotas_bounds_and_policy_threshold() {
    for (n, k) in [(1, 1), (6, 4), (15, 11), (1000, 700)] {
        let f = Fleet::parse(&SAMPLE.replace("population = 1000", &format!("population = {n}")))
            .unwrap();
        let mut compute = 0;
        for i in 0..f.count() {
            let s = f.sample(i).unwrap();
            if s.kind == "compute" {
                compute += 1;
                assert!((65.0..=135.0).contains(&s.battery_kwh));
            } else {
                assert!((22.0..38.0).contains(&s.battery_kwh));
            }
            assert!(s.minutes_to_reserve(0.9, 1.25) > s.minutes_to_reserve(0.9, 1.));
        }
        assert_eq!(compute, k)
    }
}
#[test]
fn reject_invalid_assets() {
    for (k, v) in [
        ("sigma = 10.0", "sigma = 0.0"),
        ("max = 135.0", "max = 5.0"),
        ("mean =", "median ="),
        ("bus_kw = 6.0", "bus_kw = nan"),
        ("weight = 7", "weight = 0"),
        ("relay", "compute"),
        ("reserve_fraction = 0.2", "reserve_fraction = 0.91"),
    ] {
        assert!(Fleet::parse(&SAMPLE.replace(k, v)).is_err(), "invalid {k}");
    }
}

#[test]
fn narrow_normal_and_boundary_are_well_defined() {
    let f = Fleet::parse(&SAMPLE.replace("sigma = 10.0", "sigma = 100000.0")).unwrap();
    let mut node = f.sample(0).unwrap();
    assert!((65.0..=135.0).contains(&node.battery_kwh));
    node.battery_kwh = 12.0;
    node.bus_kw = 2.0;
    node.payload_kw = 10.0;
    node.reserve_fraction = 0.25;
    assert_eq!(node.minutes_to_reserve(0.75, 1.0), 30.0);
}
