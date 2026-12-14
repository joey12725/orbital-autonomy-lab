//! Window edges against 1-second brute-force scans, tolerance halving, rolling equivalence and
//! thread invariance on 24-asset fleets.

mod common;

use common::{assert_matches, brute, fleet24, mixed24, stations4, HOUR, MINUTE};
use oal_orbit::{
    ground_visible, ground_windows, in_shadow, link_clear, link_windows, shadow_windows, Env, Kind,
    LinkParams, Refine, Rolling, Source, Window, MICROS, OPEN_CLIPPED,
};

const SECOND: i64 = MICROS;

fn for_pair(w: &[Window], a: u32, b: u32) -> Vec<Window> {
    w.iter().copied().filter(|w| w.a == a && w.b == b).collect()
}

#[test]
fn ground_edges_agree_with_a_one_second_scan() {
    let assets = fleet24();
    let stations = stations4();
    let env = Env::default();
    let (from, to) = (0, 6 * HOUR);
    let windows = ground_windows(&assets, &stations, &env, &Refine::new(50_000), from, to).unwrap();
    let mut compared = 0;
    for a in &assets {
        for s in &stations {
            let bf = brute(from, to, SECOND, |t| ground_visible(&a.orbit, s, &env, t));
            let mine = for_pair(&windows, a.id, s.id);
            assert_matches(
                &format!("asset {} station {:#x}", a.id, s.id),
                &bf,
                &mine,
                SECOND,
            );
            compared += bf.len();
            for w in &mine {
                assert_eq!(w.kind, Kind::Ground);
                // Rounding against the benefit: the reported edges are inside the true window.
                assert!(ground_visible(&a.orbit, s, &env, w.open));
                assert!(ground_visible(&a.orbit, s, &env, w.close - 1) || w.close == w.open + 1);
                assert!(w.peak >= w.open && w.peak < w.close);
                assert!(w.peak_elevation_rad + 1e-9 >= s.min_elevation_rad, "{w:?}");
            }
        }
    }
    assert!(compared > 50, "only {compared} passes compared");
}

#[test]
fn shadow_edges_agree_with_a_one_second_scan() {
    let assets = fleet24();
    let env = Env::default();
    let (from, to) = (0, 6 * HOUR);
    let windows = shadow_windows(&assets, &env, &Refine::new(50_000), from, to).unwrap();
    for a in &assets {
        let bf = brute(from, to, SECOND, |t| in_shadow(&a.orbit, &env, t));
        assert!(!bf.is_empty());
        assert_matches(
            &format!("shadow {}", a.id),
            &bf,
            &for_pair(&windows, a.id, a.id),
            SECOND,
        );
    }
}

#[test]
fn link_edges_agree_with_a_one_second_scan() {
    let assets = mixed24();
    let params = LinkParams::new(3000.0, 80.0);
    let (from, to) = (0, 3 * HOUR);
    let report = link_windows(&assets, &params, &Refine::new(50_000), from, to).unwrap();
    let mut compared = 0;
    for (i, a) in assets.iter().enumerate() {
        for b in &assets[i + 1..] {
            let bf = brute(from, to, SECOND, |t| link_clear(a, b, &params, t));
            assert_matches(
                &format!("link {}-{}", a.id, b.id),
                &bf,
                &for_pair(&report.windows, a.id, b.id),
                SECOND,
            );
            compared += bf.len();
        }
    }
    assert!(compared > 50, "only {compared} link windows compared");
}

/// Pair windows of two runs one to one and return the largest edge difference.
fn max_edge_shift(x: &[Window], y: &[Window]) -> i64 {
    assert_eq!(x.len(), y.len());
    let mut x = x.to_vec();
    let mut y = y.to_vec();
    x.sort_by_key(|w| (w.kind, w.a, w.b, w.open));
    y.sort_by_key(|w| (w.kind, w.a, w.b, w.open));
    x.iter()
        .zip(&y)
        .map(|(p, q)| {
            assert_eq!((p.kind, p.a, p.b, p.clip), (q.kind, q.a, q.b, q.clip));
            (p.open - q.open).abs().max((p.close - q.close).abs())
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn halving_the_tolerance_moves_edges_by_less_than_the_tolerance() {
    let assets = fleet24();
    let links = mixed24();
    let stations = stations4();
    let env = Env::default();
    let params = LinkParams::new(3000.0, 80.0);
    for tol in [1_000_000, 50_000, 3_000] {
        let (coarse, fine) = (Refine::new(tol), Refine::new(tol / 2));
        let g = max_edge_shift(
            &ground_windows(&assets, &stations, &env, &coarse, 0, 6 * HOUR).unwrap(),
            &ground_windows(&assets, &stations, &env, &fine, 0, 6 * HOUR).unwrap(),
        );
        let s = max_edge_shift(
            &shadow_windows(&assets, &env, &coarse, 0, 6 * HOUR).unwrap(),
            &shadow_windows(&assets, &env, &fine, 0, 6 * HOUR).unwrap(),
        );
        let l = max_edge_shift(
            &link_windows(&links, &params, &coarse, 0, 3 * HOUR)
                .unwrap()
                .windows,
            &link_windows(&links, &params, &fine, 0, 3 * HOUR)
                .unwrap()
                .windows,
        );
        assert!(
            g < tol && s < tol && l < tol,
            "tol {tol}: ground {g}, shadow {s}, link {l}"
        );
    }
}

#[test]
fn rolling_matches_one_shot_for_any_chunking() {
    let assets = fleet24();
    let links = mixed24();
    let stations = stations4();
    let env = Env::default();
    let params = LinkParams {
        bucket_us: 20 * SECOND,
        ..LinkParams::new(3000.0, 80.0)
    };
    let refine = Refine::new(10_000);
    let (from, to) = (17, 3 * HOUR + 5);
    let ground = ground_windows(&assets, &stations, &env, &refine, from, to).unwrap();
    let link = link_windows(&links, &params, &refine, from, to)
        .unwrap()
        .windows;
    assert!(
        ground.iter().any(|w| w.clip & OPEN_CLIPPED != 0)
            || link.iter().any(|w| w.clip & OPEN_CLIPPED != 0)
    );
    for chunk in [MINUTE + 3, 7 * MINUTE, 33 * MINUTE, 10 * HOUR] {
        let g: Vec<_> = Rolling::new(
            Source::Ground {
                assets: &assets,
                stations: &stations,
                env,
            },
            refine,
            from,
            to,
            chunk,
        )
        .unwrap()
        .collect();
        assert_eq!(g, ground, "ground, chunk {chunk}");
        let l: Vec<_> = Rolling::new(
            Source::Links {
                assets: &links,
                params,
            },
            refine,
            from,
            to,
            chunk,
        )
        .unwrap()
        .collect();
        assert_eq!(l.len(), link.len(), "links, chunk {chunk}");
        for (x, y) in l.iter().zip(&link) {
            assert_eq!(
                (x.a, x.b, x.open, x.close, x.clip),
                (y.a, y.b, y.open, y.close, y.clip),
                "links, chunk {chunk}"
            );
            assert!(
                (x.peak - y.peak).abs() <= x.err
                    && (x.peak_range_km - y.peak_range_km).abs() < 1e-3
            );
        }
    }
    // Irregular horizons through `advance` give the same sequence.
    let mut r = Rolling::new(
        Source::Ground {
            assets: &assets,
            stations: &stations,
            env,
        },
        refine,
        from,
        to,
        5 * MINUTE,
    )
    .unwrap();
    let mut got = Vec::new();
    for h in [
        from,
        2 * MINUTE,
        2 * MINUTE,
        61 * MINUTE,
        62 * MINUTE,
        2 * HOUR + 1,
        i64::MAX,
    ] {
        let batch = r.advance(h);
        assert!(batch.iter().all(|w| w.open < h));
        assert!(r.searched_to() >= h.min(to));
        got.extend(batch);
    }
    assert!(r.is_finished());
    assert_eq!(got, ground);
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let assets = mixed24();
    let stations = stations4();
    let env = Env::default();
    let params = LinkParams::new(3000.0, 80.0);
    let one = Refine::new(20_000).with_threads(1);
    let many = Refine::new(20_000).with_threads(5);
    assert_eq!(
        ground_windows(&assets, &stations, &env, &one, 0, 2 * HOUR).unwrap(),
        ground_windows(&assets, &stations, &env, &many, 0, 2 * HOUR).unwrap()
    );
    assert_eq!(
        link_windows(&assets, &params, &one, 0, 2 * HOUR).unwrap(),
        link_windows(&assets, &params, &many, 0, 2 * HOUR).unwrap()
    );
}
