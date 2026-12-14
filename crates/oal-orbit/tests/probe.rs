//! Reproduce the visibility classification of experiments/visibility/probe.rs.
//!
//! The reference below is the probe's `inputs` and `scan` functions copied unchanged. It uses
//! the standard library's trigonometry, as the probe does, so the comparison checks the crate's
//! libm path against the published code.

use std::f64::consts::TAU;

use oal_orbit::{
    ground_visible, ground_windows, visibility_threshold, Constellation, Env, Gravity, Refine,
    Shell, Slot, Station, MICROS, STATION_ID_BASE,
};

const EPOCHS: usize = 64;
const R: f64 = 6378.137;
const A: f64 = R + 560.;
const MU: f64 = 398600.4418;
const SPIN: f64 = 7.292115e-5;
type Pair = [f64; 2];

fn inputs(planes: usize, slots: usize) -> (Vec<Pair>, Vec<Pair>, f64) {
    let (si, ci) = 30f64.to_radians().sin_cos();
    let (sl, cl) = 25f64.to_radians().sin_cos();
    let (se, ce) = 10f64.to_radians().sin_cos();
    let k = R / A;
    let threshold = k * ce * ce + se * (1. - (k * ce).powi(2)).sqrt();
    let basis: Vec<_> = (0..planes)
        .map(|p| {
            let node = TAU * p as f64 / planes as f64;
            (node.sin_cos(), (node / slots as f64).sin_cos())
        })
        .collect();
    let mut rows = Vec::with_capacity(EPOCHS * planes);
    for epoch in 0..EPOCHS {
        let t = epoch as f64 * 83.;
        let (sg, cg) = (SPIN * t).sin_cos();
        let (st, ct) = ((MU / A.powi(3)).sqrt() * t).sin_cos();
        for &((sn, cn), (sp, cp)) in &basis {
            let (sd, cd) = (sg * cn - cg * sn, cg * cn + sg * sn);
            let (su, cu) = (st * cp + ct * sp, ct * cp - st * sp);
            let (x, y) = (cl * cd, cl * sd * ci + sl * si);
            rows.push([x * cu + y * su, -x * su + y * cu]);
        }
    }
    let angles = (0..slots)
        .map(|j| {
            let (s, c) = (TAU * j as f64 / slots as f64).sin_cos();
            [c, s]
        })
        .collect();
    (rows, angles, threshold)
}

fn scan(rows: &[Pair], angles: &[Pair], limit: f64, mask: &mut [u8]) {
    for (&[x, y], line) in rows.iter().zip(mask.chunks_exact_mut(angles.len())) {
        for (out, &[c, s]) in line.iter_mut().zip(angles) {
            *out = (x * c + y * s >= limit) as u8;
        }
    }
}

/// Returns the number of visible (slot, epoch) samples.
fn check(planes: usize, slots: usize) -> usize {
    let (rows, angles, limit) = inputs(planes, slots);
    let mut mask = vec![0u8; rows.len() * slots];
    scan(&rows, &angles, limit, &mut mask);

    let shell = Shell::delta(planes as u32, slots as u32, 560.0, 30.0, 1.0);
    let c = Constellation::new(vec![shell], vec![]).unwrap();
    let assets = c.assets(Gravity::Spherical).unwrap();
    let station = Station::from_degrees(STATION_ID_BASE, 25.0, 0.0, 10.0);
    let env = Env::default();
    assert!((visibility_threshold(A, 10f64.to_radians()) - limit).abs() < 1e-15);

    // Pointwise: the crate's predicate at the probe's epochs.
    let mut visible = 0;
    for epoch in 0..EPOCHS {
        let t = epoch as i64 * 83 * MICROS;
        for p in 0..planes {
            for j in 0..slots {
                let id = c.asset_id(0, p as u32, j as u32).unwrap();
                let expect = mask[(epoch * planes + p) * slots + j] == 1;
                assert_eq!(
                    ground_visible(&assets[id as usize].orbit, &station, &env, t),
                    expect,
                    "epoch {epoch} plane {p} slot {j}"
                );
                visible += expect as usize;
            }
        }
    }
    assert!(visible > 0);

    // Through the window generator: membership at each epoch agrees except within the reported
    // edge error of a window boundary.
    let refine = Refine::new(1000);
    let end = (EPOCHS as i64 - 1) * 83 * MICROS + 1;
    let windows = ground_windows(
        &assets,
        std::slice::from_ref(&station),
        &env,
        &refine,
        0,
        end,
    )
    .unwrap();
    let mut by_asset = vec![Vec::new(); assets.len()];
    for w in &windows {
        by_asset[w.a as usize].push(*w);
    }
    let mut near_edge = 0;
    for epoch in 0..EPOCHS {
        let t = epoch as i64 * 83 * MICROS;
        for (id, ws) in by_asset.iter().enumerate() {
            let Some(Slot::Shell {
                plane: p, slot: j, ..
            }) = c.locate(id as u32)
            else {
                panic!("asset {id} is not in the shell");
            };
            let expect = mask[(epoch * planes + p as usize) * slots + j as usize] == 1;
            let inside = ws.iter().any(|w| w.contains(t));
            if inside != expect {
                let close_to_edge = ws
                    .iter()
                    .any(|w| (t - w.open).abs() <= w.err || (t - w.close).abs() <= w.err);
                assert!(
                    close_to_edge,
                    "epoch {epoch} asset {id}: window says {inside}, probe says {expect}"
                );
                near_edge += 1;
            }
        }
    }
    assert!(
        near_edge <= 2,
        "{near_edge} epochs fell within an edge error"
    );
    visible
}

#[test]
fn reproduces_the_probe_test_shell() {
    // The probe's own independent check uses 37 planes × 71 slots.
    check(37, 71);
}

#[test]
fn reproduces_the_probe_smallest_benchmark_shell() {
    // experiments/visibility/samples.csv records visible = 20348 for 10,000 nodes.
    assert_eq!(check(100, 100), 20_348);
}
