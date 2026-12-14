//! The indexed inter-satellite generator against the exhaustive O(N²) reference, and the
//! symmetry property.

mod common;

use common::{Rng, HOUR};
use oal_orbit::{
    link_clear, link_windows, link_windows_exhaustive, pair_link_windows, Asset, Constellation,
    Elements, Gravity, LinkParams, Orbit, Refine, Shell, Slot, Window, MICROS,
};

/// Two orbits at 575 km plus margin: 2.1 × 5770 s.
const SPAN: i64 = 12_200 * MICROS;

fn assets(c: &Constellation) -> Vec<Asset> {
    c.assets(Gravity::J2).unwrap()
}

/// Indexed and exhaustive windows must be identical (edges exactly, summaries within error).
fn compare(label: &str, assets: &[Asset], params: &LinkParams, refine: &Refine) -> Vec<Window> {
    let reference = link_windows_exhaustive(assets, params, refine, 0, SPAN).unwrap();
    let report = link_windows(assets, params, refine, 0, SPAN).unwrap();
    let n = assets.len() as u64;
    let missing: Vec<_> = reference
        .iter()
        .filter(|r| {
            !report
                .windows
                .iter()
                .any(|w| (w.a, w.b, w.open, w.close) == (r.a, r.b, r.open, r.close))
        })
        .collect();
    assert!(
        missing.is_empty(),
        "{label}: index missed {} of {} windows: {missing:?}",
        missing.len(),
        reference.len()
    );
    assert_eq!(
        report.windows.len(),
        reference.len(),
        "{label}: index found extra windows"
    );
    for (w, r) in report.windows.iter().zip(&reference) {
        assert_eq!(
            (w.a, w.b, w.open, w.close, w.clip, w.err),
            (r.a, r.b, r.open, r.close, r.clip, r.err),
            "{label}"
        );
        assert!(
            (w.peak - r.peak).abs() <= w.err && (w.peak_range_km - r.peak_range_km).abs() < 1e-3,
            "{label}: {w:?} vs {r:?}"
        );
        assert!(w.a < w.b);
    }
    // The index is conservative but must still prune when the range is short.
    if params.max_range_km <= 1500.0 {
        assert!(
            report.bucket_pairs < report.buckets * n * (n - 1) / 2 / 4,
            "{label}: {report:?}"
        );
    }
    reference
}

fn plane_of(c: &Constellation, id: u32) -> (u32, u32) {
    match c.locate(id).unwrap() {
        Slot::Shell { shell, plane, .. } => (shell, plane),
        Slot::Irregular(k) => (u32::MAX, k),
    }
}

/// Geocentric latitude of the midpoint of the two spacecraft at the window peak, degrees.
fn peak_latitude(assets: &[Asset], w: &Window) -> f64 {
    let (p, q) = (
        assets[w.a as usize].orbit.position_km(w.peak),
        assets[w.b as usize].orbit.position_km(w.peak),
    );
    let m = [p[0] + q[0], p[1] + q[1], p[2] + q[2]];
    (m[2] / (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt())
        .asin()
        .to_degrees()
}

#[test]
fn polar_star_shell_seam_and_convergence() {
    // 8 planes × 12 at 575 km / 97.7°, nodes over 180°: planes 7 and 0 counter-rotate across
    // the seam, and every plane converges near the poles.
    let c = Constellation::new(vec![Shell::star(8, 12, 575.0, 97.7, 1.0)], vec![]).unwrap();
    let a = assets(&c);
    let refine = Refine::new(10_000);
    for range in [1000.0, 2500.0, 5000.0] {
        let params = LinkParams::new(range, 80.0);
        let w = compare(&format!("star {range} km"), &a, &params, &refine);
        assert!(!w.is_empty());
        let seam = w.iter().filter(|w| {
            let (pa, pb) = (plane_of(&c, w.a).1, plane_of(&c, w.b).1);
            pa.min(pb) == 0 && pa.max(pb) == 7
        });
        let polar = w.iter().filter(|w| {
            let (pa, pb) = (plane_of(&c, w.a).1, plane_of(&c, w.b).1);
            pa.abs_diff(pb) >= 2 && peak_latitude(&a, w).abs() > 60.0
        });
        if range >= 2500.0 {
            assert!(seam.count() > 0, "no seam window at {range} km");
        }
        assert!(
            polar.count() > 0,
            "no polar-convergence window between non-adjacent planes at {range} km"
        );
    }
}

#[test]
fn inclined_delta_shell_with_index_wrap_and_crossing_planes() {
    // 8 × 12 at 560 km / 30°, nodes over 360°: plane 7 neighbours plane 0 across the index
    // wrap, and every pair of planes intersects twice per orbit.
    let c = Constellation::new(vec![Shell::delta(8, 12, 560.0, 30.0, 1.0)], vec![]).unwrap();
    let a = assets(&c);
    let refine = Refine::new(10_000);
    for range in [1000.0, 2000.0, 4000.0] {
        let w = compare(
            &format!("delta {range} km"),
            &a,
            &LinkParams::new(range, 80.0),
            &refine,
        );
        assert!(!w.is_empty());
        let wrap = w.iter().any(|w| {
            let (pa, pb) = (plane_of(&c, w.a).1, plane_of(&c, w.b).1);
            pa.min(pb) == 0 && pa.max(pb) == 7
        });
        assert!(
            wrap || range < 2000.0,
            "no window across the index wrap at {range} km"
        );
    }
}

#[test]
fn polar_delta_shell_with_short_buckets_and_long_buckets() {
    // Sun-synchronous-like delta: all planes cross near the poles. The bucket length changes
    // the work done by the index, never the windows.
    let c = Constellation::new(vec![Shell::delta(8, 12, 575.0, 97.7, 0.0)], vec![]).unwrap();
    let a = assets(&c);
    let refine = Refine::new(10_000);
    let base = LinkParams::new(1500.0, 80.0);
    let w1 = compare(
        "polar delta 10 s",
        &a,
        &LinkParams {
            bucket_us: 10 * MICROS,
            ..base
        },
        &refine,
    );
    let w2 = compare(
        "polar delta 300 s",
        &a,
        &LinkParams {
            bucket_us: 300 * MICROS,
            ..base
        },
        &refine,
    );
    assert_eq!(w1, w2);
    assert!(w1
        .iter()
        .any(|w| plane_of(&c, w.a).1.abs_diff(plane_of(&c, w.b).1) >= 2));
}

#[test]
fn cross_shell_and_irregular_encounters() {
    // 4 × 12 at 560 km / 30° and 4 × 12 at 575 km / 97.7°, plus irregular assets added on top:
    // 96 shell assets whose encounters are all between different planes or shells.
    let irregular = vec![
        Elements::from_degrees(565.0, 30.0, 0.0, 1.0),
        Elements::from_degrees(575.0, 97.7, 180.0, 180.5),
        Elements::from_degrees(520.0, 53.0, 70.0, 0.0),
        Elements::from_degrees(1000.0, 99.4, 10.0, 90.0),
    ];
    let c = Constellation::new(
        vec![
            Shell::delta(4, 12, 560.0, 30.0, 1.0),
            Shell::delta(4, 12, 575.0, 97.7, 1.0),
        ],
        irregular,
    )
    .unwrap();
    assert_eq!(c.len(), 100);
    let a = assets(&c);
    let refine = Refine::new(10_000);
    for range in [1000.0, 3000.0] {
        let w = compare(
            &format!("mixed {range} km"),
            &a,
            &LinkParams::new(range, 80.0),
            &refine,
        );
        let cross = w
            .iter()
            .filter(|w| plane_of(&c, w.a).0 != plane_of(&c, w.b).0)
            .count();
        assert!(cross > 0, "no cross-shell window at {range} km");
    }
}

fn random_orbit(rng: &mut Rng) -> Orbit {
    let e = Elements::from_degrees(
        rng.uniform(400.0, 1200.0),
        rng.uniform(0.0, 180.0),
        rng.uniform(0.0, 360.0),
        rng.uniform(0.0, 360.0),
    );
    Orbit::new(&e, Gravity::J2).unwrap()
}

#[test]
fn link_windows_are_symmetric_in_the_pair() {
    let mut rng = Rng(0x5EED_0001);
    let refine = Refine::new(5_000);
    let mut nonempty = 0;
    for case in 0..64 {
        let (oa, ob) = (random_orbit(&mut rng), random_orbit(&mut rng));
        let (ia, ib) = (
            rng.next_u64() as u32 % 1000,
            1000 + rng.next_u64() as u32 % 1000,
        );
        let (a, b) = (Asset { id: ia, orbit: oa }, Asset { id: ib, orbit: ob });
        let params = LinkParams::new(rng.uniform(500.0, 6000.0), rng.uniform(0.0, 300.0));
        let ab = pair_link_windows(&a, &b, &params, &refine, 0, 2 * HOUR).unwrap();
        let ba = pair_link_windows(&b, &a, &params, &refine, 0, 2 * HOUR).unwrap();
        assert_eq!(ab, ba, "case {case}");
        assert!(ab.iter().all(|w| (w.a, w.b) == (ia, ib)));
        for k in 0..50 {
            let t = (rng.next_u64() % (2 * HOUR as u64)) as i64;
            assert_eq!(
                link_clear(&a, &b, &params, t),
                link_clear(&b, &a, &params, t),
                "case {case} sample {k}"
            );
        }
        // The generator over the two assets, given in either order, agrees with the pair form.
        assert_eq!(
            link_windows(&[a, b], &params, &refine, 0, 2 * HOUR)
                .unwrap()
                .windows,
            ab
        );
        assert_eq!(
            link_windows(&[b, a], &params, &refine, 0, 2 * HOUR)
                .unwrap()
                .windows,
            ab
        );
        nonempty += !ab.is_empty() as u32;
    }
    assert!(
        nonempty >= 8,
        "only {nonempty} of 64 random pairs had a window"
    );
}
