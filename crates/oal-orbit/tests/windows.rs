//! Window edges against 1-second brute-force scans, tolerance halving, rolling equivalence and
//! thread invariance on 24-asset fleets.

mod common;

use common::{assert_matches, brute, fleet24, mixed24, stations4, HOUR, MINUTE};
use oal_orbit::{
    elevation_rad, ground_visible, ground_windows, in_shadow, link_clear, link_windows,
    pair_ground_windows, shadow_windows, Env, Kind, LinkParams, Refine, Rolling, RollingState,
    Source, Window, MICROS, OPEN_CLIPPED,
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
                assets: assets.clone().into(),
                stations: stations.clone().into(),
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
                assets: links.clone().into(),
                params,
            },
            refine,
            from,
            to,
            chunk,
        )
        .unwrap()
        .collect();
        assert_eq!(l, link, "links, chunk {chunk}");
    }
    // Irregular horizons through `advance` give the same sequence.
    let mut r = Rolling::new(
        Source::Ground {
            assets: assets.clone().into(),
            stations: stations.clone().into(),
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

fn is_serializable<T: serde::Serialize + serde::de::DeserializeOwned>() {}

#[test]
fn rolling_forks_and_snapshots_continue_identically() {
    is_serializable::<RollingState>();
    let assets = mixed24();
    let params = LinkParams::new(3000.0, 80.0);
    let refine = Refine::new(10_000);
    let (from, to) = (17, 3 * HOUR);
    let one = link_windows(&assets, &params, &refine, from, to)
        .unwrap()
        .windows;
    let source = Source::Links {
        assets: assets.clone().into(),
        params,
    };
    let mut r = Rolling::new(source.clone(), refine, from, to, 7 * MINUTE).unwrap();
    let mut head = r.advance(40 * MINUTE);
    head.extend(r.advance(41 * MINUTE));
    assert!(!head.is_empty());
    let fork = r.clone();
    let snap = r.state();
    let rest: Vec<_> = r.collect();
    let forked: Vec<_> = fork.collect();
    let restored: Vec<_> = Rolling::restore(source, snap.clone()).unwrap().collect();
    assert_eq!(forked, rest);
    assert_eq!(restored, rest);
    assert_eq!([head, rest].concat(), one);
    // A snapshot cannot be resumed against invalid inputs.
    let twice = Source::Links {
        assets: vec![assets[0], assets[0]].into(),
        params,
    };
    assert!(Rolling::restore(twice, snap).is_err());
}

#[test]
fn contacts_longer_than_two_grid_steps_are_found_and_the_bound_is_tight() {
    // Grazing passes made by raising the mask toward each pass's peak elevation, with lengths
    // from half a grid step to four. Contacts round inward to grid points, so one that holds at
    // a single grid point has nothing left to report: only contacts longer than 2q are certain.
    let asset = oal_orbit::Asset {
        id: 1,
        orbit: oal_orbit::Orbit::new(
            &oal_orbit::Elements::from_degrees(560.0, 53.0, 0.0, 0.0),
            oal_orbit::Gravity::J2,
        )
        .unwrap(),
    };
    let env = Env::default();
    let refine = Refine::new(1_000_000);
    let q = refine.grid_us();
    let ms = 1000;
    let mut st = oal_orbit::Station::from_degrees(oal_orbit::STATION_ID_BASE, 40.0, 10.0, 0.0);
    let site = st;
    let elev = |t: i64| elevation_rad(&asset.orbit, &site, &env, t);
    let passes = brute(0, 24 * HOUR, SECOND, |t| elev(t) >= 0.0);
    assert!(passes.len() >= 4, "{passes:?}");
    let (mut long, mut short_dropped) = (0, 0);
    for &(o, c) in &passes {
        // Peak to 1 ms, and the curvature of elevation there.
        let tp = (o..c)
            .step_by(ms as usize)
            .max_by(|&x, &y| elev(x).total_cmp(&elev(y)))
            .unwrap();
        let emax = elev(tp);
        let kappa = (2.0 * emax - elev(tp - SECOND) - elev(tp + SECOND)) / 2.0;
        for k in 0..15 {
            let target_s = (0.5 + 0.25 * k as f64) * q as f64 / 1e6;
            st.min_elevation_rad = emax - kappa * (target_s / 2.0).powi(2);
            let truth = brute(tp - 10 * SECOND, tp + 10 * SECOND, ms, |t| {
                ground_visible(&asset.orbit, &st, &env, t)
            });
            let [(to, tc)] = truth[..] else {
                continue;
            };
            let length = tc - to;
            let w = pair_ground_windows(&asset, &st, &env, &refine, tp - HOUR / 60, tp + HOUR / 60)
                .unwrap();
            if length > 2 * q + 2 * ms {
                long += 1;
                assert_eq!(w.len(), 1, "{length} µs contact at {tp}: {w:?}");
                // Rounded inward: the predicate holds at both reported edges.
                assert!(
                    w[0].open >= to - ms && w[0].close < tc + ms,
                    "{w:?} vs {truth:?}"
                );
                assert!(ground_visible(&asset.orbit, &st, &env, w[0].open));
                assert!(ground_visible(&asset.orbit, &st, &env, w[0].close));
            } else if length > q + 2 * ms && length < 2 * q - 2 * ms && w.is_empty() {
                short_dropped += 1;
            }
        }
    }
    assert!(long >= 10, "only {long} contacts longer than 2q");
    assert!(
        short_dropped >= 1,
        "no contact between q and 2q was dropped: the documented bound is loose"
    );
}
