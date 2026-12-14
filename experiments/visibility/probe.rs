// Standalone cost probe for a regular circular shell. No flight or network model.
use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

const EPOCHS: usize = 64;
const REPS: usize = 11;
const R: f64 = 6378.137; // km, spherical
const A: f64 = R + 560.;
const MU: f64 = 398600.4418; // km^3/s^2
const SPIN: f64 = 7.292115e-5; // rad/s
type Pair = [f64; 2];

fn inputs(planes: usize, slots: usize) -> (Vec<Pair>, Vec<Pair>, f64) {
    let (si, ci) = 30f64.to_radians().sin_cos();
    let (sl, cl) = 25f64.to_radians().sin_cos();
    let (se, ce) = 10f64.to_radians().sin_cos();
    let k = R / A;
    let threshold = k * ce * ce + se * (1. - (k * ce).powi(2)).sqrt();
    // Separate the phase fixed by the plane from the phase common to the
    // epoch. Reuse sines and cosines instead of calling them for each pair.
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
            // Project the rotating station onto the two orbit basis vectors.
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

fn parallel(rows: &[Pair], angles: &[Pair], limit: f64, mask: &mut [u8], workers: usize) {
    let chunk = rows.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (r, m) in rows
            .chunks(chunk)
            .zip(mask.chunks_mut(chunk * angles.len()))
        {
            scope.spawn(move || scan(r, angles, limit, m));
        }
    });
}

// Uniformly spaced slots in a single plane intersect a spherical cap in one
// cyclic interval. Angles increase with slot index. Endpoints are inclusive.
fn arcs(rows: &[Pair], n: usize, limit: f64, ranges: &mut [[u32; 2]]) {
    let scale = n as f64 / TAU;
    for (&[x, y], range) in rows.iter().zip(ranges) {
        let r2 = x * x + y * y;
        if r2 < limit * limit {
            *range = [0, 0];
            continue;
        }
        let center = y.atan2(x);
        let half = (limit / r2.sqrt()).min(1.).acos();
        let first = ((center - half) * scale).ceil() as i32;
        let last = ((center + half) * scale).floor() as i32;
        *range = [first.rem_euclid(n as i32) as u32, (last - first + 1) as u32];
    }
}

fn expand(ranges: &[[u32; 2]], n: usize, mask: &mut [u8]) {
    for (&[start, count], line) in ranges.iter().zip(mask.chunks_exact_mut(n)) {
        line.fill(0);
        let lo = start as usize;
        let hi = lo + count as usize;
        line[lo..hi.min(n)].fill(1);
        line[..hi.saturating_sub(n)].fill(1);
    }
}

fn median(mut f: impl FnMut()) -> f64 {
    f();
    let mut samples = [0.; REPS];
    for ms in &mut samples {
        let start = Instant::now();
        f();
        *ms = start.elapsed().as_secs_f64() * 1000.;
    }
    samples.sort_unstable_by(f64::total_cmp);
    samples[REPS / 2]
}

#[cfg(cuda)]
extern "C" {
    fn gpu_probe(
        rows: *const Pair,
        angles: *const Pair,
        limit: f64,
        nr: i32,
        ns: i32,
        mask: *mut u8,
        ranges: *mut [u32; 2],
        reps: i32,
        times: *mut f64,
    ) -> i32;
}

fn main() {
    let workers = std::thread::available_parallelism().unwrap().get().min(12);
    println!("nodes,planes,slots,epochs,workers,visible,setup_ms,scan_ms,parallel_ms,arcs_ms,arcs_mask_ms,gpu_resident_ms,gpu_host_ms,gpu_arcs_resident_ms,gpu_arcs_host_ms");
    for (planes, n) in [(100, 100), (250, 400), (1000, 1000)] {
        let setup = median(|| {
            black_box(inputs(planes, n));
        });
        let (rows, angles, limit) = inputs(planes, n);
        let mut expected = vec![0u8; rows.len() * n];
        let mut actual = expected.clone();
        let mut ranges = vec![[0; 2]; rows.len()];
        let one = median(|| {
            scan(&rows, &angles, limit, &mut expected);
            black_box(&expected);
        });
        let many = median(|| {
            parallel(&rows, &angles, limit, &mut actual, workers);
            black_box(&actual);
        });
        assert!(actual == expected, "parallel mismatch");
        let compact = median(|| {
            arcs(&rows, n, limit, &mut ranges);
            black_box(&ranges);
        });
        let full = median(|| {
            arcs(&rows, n, limit, &mut ranges);
            expand(&ranges, n, &mut actual);
            black_box(&actual);
        });
        assert!(actual == expected, "interval mismatch");
        #[cfg(cuda)]
        let device = {
            let mut times = [0.; 4];
            let mut gpu_ranges = vec![[u32::MAX; 2]; rows.len()];
            actual.fill(255);
            // Each buffer outlives the synchronous call. The CUDA wrapper only
            // reads nr and ns pairs, and writes nr*ns bytes, nr ranges and four timings.
            let status = unsafe {
                gpu_probe(
                    rows.as_ptr(),
                    angles.as_ptr(),
                    limit,
                    rows.len() as i32,
                    n as i32,
                    actual.as_mut_ptr(),
                    gpu_ranges.as_mut_ptr(),
                    REPS as i32,
                    times.as_mut_ptr(),
                )
            };
            assert_eq!(status, 0, "CUDA failed");
            assert!(actual == expected, "GPU mismatch");
            assert!(gpu_ranges == ranges, "GPU interval mismatch");
            format!(
                "{:.4},{:.4},{:.4},{:.4}",
                times[0], times[1], times[2], times[3]
            )
        };
        #[cfg(not(cuda))]
        let device = "NA,NA,NA,NA";
        let visible = expected.iter().map(|&b| b as usize).sum::<usize>();
        println!("{},{planes},{n},{EPOCHS},{workers},{visible},{setup:.4},{one:.4},{many:.4},{compact:.4},{full:.4},{device}",planes*n);
        if std::env::var_os("PROBE_COUNTS").is_some() {
            let counts: Vec<_> = expected
                .chunks_exact(planes * n)
                .map(|epoch| epoch.iter().map(|&v| v as usize).sum::<usize>())
                .collect();
            eprintln!("{} {:?}", planes * n, counts);
        }
    }
}

#[test]
fn independent_elevation_check() {
    let (planes, n) = (37, 71);
    let (rows, angles, limit) = inputs(planes, n);
    let mut mask = vec![0; rows.len() * n];
    scan(&rows, &angles, limit, &mut mask);
    let mut ranges = vec![[0; 2]; rows.len()];
    arcs(&rows, n, limit, &mut ranges);
    let mut copy = vec![0; mask.len()];
    expand(&ranges, n, &mut copy);
    assert!(copy == mask);
    // Direct ECI positions, line of sight and the station's local zenith.
    for (index, &value) in mask.iter().enumerate() {
        let t = (index / n / planes) as f64 * 83.;
        let f = (index / n % planes) as f64 / planes as f64;
        let (sn, cn) = (TAU * f).sin_cos();
        let (su, cu) =
            ((MU / A.powi(3)).sqrt() * t + TAU * ((index % n) as f64 + f) / n as f64).sin_cos();
        let (si, ci) = 30f64.to_radians().sin_cos();
        let (sl, cl) = 25f64.to_radians().sin_cos();
        let (sg, cg) = (SPIN * t).sin_cos();
        let sat = [cn * cu - sn * ci * su, sn * cu + cn * ci * su, si * su];
        let up = [cg * cl, sg * cl, sl];
        let (mut vertical, mut d2) = (0., 0.);
        for k in 0..3 {
            let d = A * sat[k] - R * up[k];
            vertical += d * up[k];
            d2 += d * d;
        }
        assert_eq!(
            value,
            (vertical / d2.sqrt() >= 10f64.to_radians().sin()) as u8
        );
    }
}
