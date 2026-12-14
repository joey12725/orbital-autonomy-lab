//! Contact-generation cost at 1k, 10k and 100k assets over a 10-minute horizon.
//!
//! cargo run --release -p oal-orbit --example contact_bench -- [max_range_km] [sizes...]
//!
//! Population (synthetic, illustrative): 49.5% in a 560 km / 30° Walker delta shell, 49.5% in a
//! 575 km / 97.7° Walker delta shell, 1% irregular elements drawn from a seeded generator.
//! Twelve synthetic stations with a 10° mask. Links: the given maximum range (default 1000 km),
//! 80 km grazing height, 30 s index buckets. Edge tolerance 1 ms. J2 on.
//!
//! Peak heap is measured by a counting global allocator: the largest number of live heap bytes
//! during each population's run, minus what was live before it started. It excludes stacks,
//! code and allocator overhead. Times are wall-clock for a single run, not medians.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use oal_orbit::{
    ground_windows, link_windows, shadow_windows, Constellation, Elements, Env, Gravity,
    LinkParams, Refine, Shell, Station, MICROS, STATION_ID_BASE,
};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwards the caller's layout unchanged to the system allocator.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was returned by `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: same contract as GlobalAlloc::realloc, forwarded to the system allocator.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = LIVE.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size
                    - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn population(n: u32) -> Constellation {
    let half = n * 99 / 200;
    // Choose planes × slots = half with planes near √(half / 2).
    let planes = (1..=half)
        .filter(|p| half % p == 0)
        .min_by_key(|&p| (p as f64 - (half as f64 / 2.0).sqrt()).abs() as u64)
        .unwrap();
    let slots = half / planes;
    let mut seed = 0x0A11_CE5Eu64;
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let irregular = (0..n - 2 * half)
        .map(|_| {
            Elements::from_degrees(
                500.0 + 200.0 * next(),
                180.0 * next(),
                360.0 * next(),
                360.0 * next(),
            )
        })
        .collect();
    Constellation::new(
        vec![
            Shell::delta(planes, slots, 560.0, 30.0, 1.0),
            Shell::delta(planes, slots, 575.0, 97.7, 1.0),
        ],
        irregular,
    )
    .unwrap()
}

fn stations() -> Vec<Station> {
    let sites = [
        (64.8, -147.7),
        (51.5, -0.1),
        (40.4, -3.7),
        (35.7, 139.7),
        (25.0, 0.0),
        (1.3, 103.8),
        (-1.3, 36.8),
        (-23.5, -46.6),
        (-33.9, 151.2),
        (-45.9, 170.5),
        (-53.2, -70.9),
        (78.2, 15.6),
    ];
    sites
        .iter()
        .enumerate()
        .map(|(k, &(lat, lon))| Station::from_degrees(STATION_ID_BASE + k as u32, lat, lon, 10.0))
        .collect()
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let range: f64 = args
        .first()
        .map_or(1000.0, |s| s.parse().expect("max range in km"));
    let sizes: Vec<u32> = if args.len() > 1 {
        args[1..].iter().map(|s| s.parse().expect("size")).collect()
    } else {
        vec![1_000, 10_000, 100_000]
    };
    let refine = Refine::new(1000);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let env = Env::default();
    let st = stations();
    let params = LinkParams::new(range, 80.0);
    let (from, to) = (0, 600 * MICROS);
    println!("# threads={threads} horizon_s=600 tol_us=1000 grid_us={} stations={} max_range_km={range} grazing_km=80 bucket_s=30", refine.grid_us(), st.len());
    println!("assets,ground_ms,ground_windows,shadow_ms,shadow_windows,link_ms,bucket_pairs,link_candidates,link_windows,wall_ms,peak_heap_mib");
    for n in sizes {
        let base = LIVE.load(Ordering::Relaxed);
        PEAK.store(base, Ordering::Relaxed);
        let wall = Instant::now();
        let assets = population(n).assets(Gravity::J2).unwrap();
        let t = Instant::now();
        let ground = ground_windows(&assets, &st, &env, &refine, from, to).unwrap();
        let ground_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let shadow = shadow_windows(&assets, &env, &refine, from, to).unwrap();
        let shadow_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let links = link_windows(&assets, &params, &refine, from, to).unwrap();
        let link_ms = t.elapsed().as_secs_f64() * 1e3;
        let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
        let peak = PEAK.load(Ordering::Relaxed) - base;
        println!(
            "{n},{ground_ms:.1},{},{shadow_ms:.1},{},{link_ms:.1},{},{},{},{wall_ms:.1},{:.1}",
            ground.len(),
            shadow.len(),
            links.bucket_pairs,
            links.candidates,
            links.windows.len(),
            mib(peak)
        );
    }
}
