//! Helpers shared by the integration tests. Each test binary uses a subset.
#![allow(dead_code)]

use oal_orbit::{
    Asset, Constellation, Elements, Gravity, Shell, Station, Window, MICROS, STATION_ID_BASE,
};

/// SplitMix64: a small, seeded, platform-independent generator for property tests.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [lo, hi).
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
    }
}

/// 24 assets: two 3 × 4 shells in the published bands plus nothing irregular.
pub fn fleet24() -> Vec<Asset> {
    let c = Constellation::new(
        vec![
            Shell::delta(3, 4, 560.0, 30.0, 1.0),
            Shell::star(3, 4, 575.0, 97.7, 1.0),
        ],
        vec![],
    )
    .unwrap();
    c.assets(Gravity::J2).unwrap()
}

/// 24 assets including irregular elements, for the link tests.
pub fn mixed24() -> Vec<Asset> {
    let c = Constellation::new(
        vec![
            Shell::delta(2, 5, 560.0, 30.0, 1.0),
            Shell::star(2, 5, 575.0, 97.7, 1.0),
        ],
        vec![
            Elements::from_degrees(540.0, 53.0, 10.0, 0.0),
            Elements::from_degrees(600.0, 70.0, 200.0, 45.0),
            Elements::from_degrees(565.0, 30.0, 0.0, 3.0),
            Elements::from_degrees(575.0, 97.7, 180.0, 181.0),
        ],
    )
    .unwrap();
    c.assets(Gravity::J2).unwrap()
}

pub fn stations4() -> Vec<Station> {
    vec![
        Station::from_degrees(STATION_ID_BASE, 25.0, 0.0, 10.0),
        Station::from_degrees(STATION_ID_BASE + 1, 0.5, 100.0, 5.0),
        Station::from_degrees(STATION_ID_BASE + 2, 51.5, -120.0, 25.0),
        Station::from_degrees(STATION_ID_BASE + 3, -70.0, 40.0, 0.0),
    ]
}

/// Windows of a predicate sampled every `step` microseconds on [from, to): open at the first
/// true sample after a false one, close at the first false sample after a true one.
pub fn brute(from: i64, to: i64, step: i64, mut pred: impl FnMut(i64) -> bool) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    let mut open: Option<i64> = None;
    let mut t = from;
    while t < to {
        match (pred(t), open) {
            (true, None) => open = Some(t),
            (false, Some(o)) => {
                out.push((o, t));
                open = None;
            }
            _ => {}
        }
        t += step;
    }
    if let Some(o) = open {
        out.push((o, to));
    }
    out
}

/// Compare brute-force windows sampled every `step` with refined windows for one pair.
///
/// Every brute-force window must match exactly one refined window whose edges are within
/// `step + err` of it. Every refined window longer than `2 * step` must be matched.
pub fn assert_matches(label: &str, brute: &[(i64, i64)], refined: &[Window], step: i64) {
    let mut used = vec![false; refined.len()];
    for &(o, c) in brute {
        let hits: Vec<usize> = (0..refined.len())
            .filter(|&k| refined[k].open < c + step && refined[k].close > o - step)
            .collect();
        assert_eq!(
            hits.len(),
            1,
            "{label}: brute window [{o}, {c}) matched {hits:?} of {refined:?}"
        );
        let w = &refined[hits[0]];
        let slack = step + w.err;
        assert!(
            (w.open - o).abs() <= slack,
            "{label}: open {} vs brute {o}",
            w.open
        );
        assert!(
            (w.close - c).abs() <= slack,
            "{label}: close {} vs brute {c}",
            w.close
        );
        assert!(!used[hits[0]], "{label}: refined window matched twice");
        used[hits[0]] = true;
    }
    for (k, w) in refined.iter().enumerate() {
        assert!(
            used[k] || w.duration_us() <= 2 * step,
            "{label}: refined window {w:?} has no brute-force match"
        );
    }
}

pub const MINUTE: i64 = 60 * MICROS;
pub const HOUR: i64 = 60 * MINUTE;
