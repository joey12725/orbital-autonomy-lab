//! `oal-bench`: deterministic work counts and CPU cost of the engine core.
//!
//! ```text
//! oal-bench sizes
//! oal-bench episode MANIFEST [--seed S] [--reps N] [--set k=v]... [--retain all|digest]
//! oal-bench family [--family NAME] [--regime LABEL] [--seeds N] [--policy SPEC] [--reps N]
//! oal-bench fork MANIFEST [--seed S] [--points N] [--reps N]
//! oal-bench batch MANIFEST [--episodes E] [--workers W] [--seed S] [--reps N]
//! oal-bench forks MANIFEST [--slots K] [--points N] [--seed S] [--reps N]
//! ```
//!
//! Every mode prints one JSON object per line. Times are measured on the host: `cpu_s` is the
//! calling thread's CPU time (`/proc/thread-self/schedstat`) for single-threaded modes and the
//! process's user plus system time (`/proc/self/stat`, 10 ms ticks) for `batch`; `wall_s` is
//! elapsed time; each run also prints the one-minute load average, because the host is shared.
//! Counts (events, records, bytes, decisions) are deterministic and are the numbers to compare.
//! Of `--reps N` runs, the minimum CPU time is reported.

use oal_batch::{load_manifest, BatchEnv, Controlled, ABSTAIN};
use oal_contract::Policy;
use oal_core::{Boundary, Capture, Engine, Record, RecordKind, Retention};
use std::collections::BTreeMap;
use std::time::Instant;

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// CPU time of the calling thread, seconds.
fn thread_cpu() -> f64 {
    read("/proc/thread-self/schedstat")
        .split_whitespace()
        .next()
        .and_then(|x| x.parse::<u64>().ok())
        .map_or(0.0, |ns| ns as f64 / 1e9)
}

/// User plus system CPU time of the whole process, seconds (10 ms resolution).
fn process_cpu() -> f64 {
    let s = read("/proc/self/stat");
    let rest = s.rsplit_once(')').map_or("", |(_, r)| r);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let tick = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
    (tick(11) + tick(12)) as f64 / 100.0
}

fn status_kib(key: &str) -> u64 {
    read("/proc/self/status")
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|x| x.parse().ok())
        .unwrap_or(0)
}

fn load_avg() -> String {
    read("/proc/loadavg")
        .split_whitespace()
        .next()
        .unwrap_or("?")
        .to_string()
}

/// FNV-1a over a sequence of digests: one number that changes when any digest does.
#[derive(Clone, Copy)]
struct Fold(u64);

impl Fold {
    fn new() -> Fold {
        Fold(0xcbf2_9ce4_8422_2325)
    }
    fn update(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// A malloc chunk for `n` requested bytes under glibc: 16-byte granules, 32 bytes at least.
fn chunk(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (n + 8).div_ceil(16).max(2) * 16
    }
}

struct Args {
    pos: Vec<String>,
    opts: BTreeMap<String, Vec<String>>,
}

impl Args {
    fn parse(v: &[String]) -> Args {
        let mut pos = Vec::new();
        let mut opts: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut it = v.iter();
        while let Some(a) = it.next() {
            if let Some(k) = a.strip_prefix("--") {
                opts.entry(k.to_string())
                    .or_default()
                    .push(it.next().cloned().unwrap_or_default());
            } else {
                pos.push(a.clone());
            }
        }
        Args { pos, opts }
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.opts.get(k).and_then(|v| v.last()).map(String::as_str)
    }
    fn num(&self, k: &str, d: u64) -> u64 {
        self.get(k).map_or(d, |x| x.parse().expect("number"))
    }
    fn all(&self, k: &str) -> Vec<String> {
        self.opts.get(k).cloned().unwrap_or_default()
    }
}

fn sizes() {
    use std::mem::size_of;
    println!(
        "{{\"mode\":\"sizes\",\"Record\":{},\"Subject\":{},\"Outcome\":{},\"Event\":{},\"Scheduled\":{},\"Message\":{},\"LocalRecord\":{},\"DecisionRequest\":{}}}",
        size_of::<Record>(),
        size_of::<oal_core::Subject>(),
        size_of::<oal_core::Outcome>(),
        size_of::<oal_core::event::Event>(),
        size_of::<oal_core::event::Scheduled>(),
        size_of::<oal_core::message::Message>(),
        size_of::<oal_contract::LocalRecord>(),
        size_of::<oal_contract::DecisionRequest>(),
    );
}

fn rule_factory<'a>(
    loaded: &'a oal_scenario::Loaded,
    policy: Option<&str>,
) -> impl FnMut(&oal_core::NodeInfo) -> Box<dyn Policy> + 'a {
    let policy = policy.map(str::to_string);
    move |info| {
        let name = policy
            .clone()
            .unwrap_or_else(|| loaded.policy.for_role(&info.role).to_string());
        oal_policy::by_name(&name).expect("policy name")
    }
}

fn retention(a: &Args) -> Retention {
    match a.get("retain").unwrap_or("all") {
        "all" => Retention::All,
        "digest" => Retention::digest_only(),
        x => panic!("--retain all|digest, not {x}"),
    }
}

/// One episode of a manifest, `--reps` times: work counts and the record layout.
fn episode(a: &Args) {
    let path = a.pos.get(1).expect("manifest");
    let sets = a.all("set");
    let loaded = load_manifest(path, &sets).expect("manifest");
    let seed = a.num("seed", 0);
    let reps = a.num("reps", 1).max(1);
    let mut best = f64::MAX;
    let mut wall_best = f64::MAX;
    let mut last: Option<Engine> = None;
    for _ in 0..reps {
        let mut e = Engine::new(&loaded.scenario, seed, Capture::Off).expect("engine");
        e.set_retention(retention(a));
        let (c0, w0) = (thread_cpu(), Instant::now());
        e.run(rule_factory(&loaded, a.get("policy"))).expect("run");
        best = best.min(thread_cpu() - c0);
        wall_best = wall_best.min(w0.elapsed().as_secs_f64());
        last = Some(e);
    }
    let e = last.expect("one run");
    let n = e.ledger().appended();
    let mut by_kind: BTreeMap<RecordKind, u64> = BTreeMap::new();
    let mut observers: BTreeMap<usize, u64> = BTreeMap::new();
    let mut heap = 0usize;
    for r in e.ledger().records() {
        *by_kind.entry(r.kind).or_default() += 1;
        *observers.entry(r.observers.len()).or_default() += 1;
        heap += chunk(r.observers.capacity() * 4);
    }
    let mut top: Vec<(u64, RecordKind)> = by_kind.iter().map(|(k, v)| (*v, *k)).collect();
    top.sort_by(|x, y| y.cmp(x));
    let top: Vec<String> = top
        .iter()
        .take(12)
        .map(|(v, k)| format!("\"{k:?}\":{v}"))
        .collect();
    let obs: Vec<String> = observers
        .iter()
        .map(|(k, v)| format!("\"{k}\":{v}"))
        .collect();
    let stats = e.stats();
    println!(
        "{{\"mode\":\"episode\",\"manifest\":\"{path}\",\"seed\":{seed},\"digest\":\"{}\",\"events\":{},\"records\":{n},\"retained\":{},\"decisions\":{},\"record_size\":{},\"observer_heap_bytes\":{heap},\"cpu_s\":{best:.4},\"wall_s\":{wall_best:.4},\"events_per_cpu_s\":{:.0},\"vm_hwm_mib\":{:.1},\"load\":{},\"by_kind\":{{{}}},\"observers\":{{{}}}}}",
        e.digest(),
        stats.events,
        e.ledger().len(),
        stats.decisions,
        std::mem::size_of::<Record>(),
        stats.events as f64 / best,
        status_kib("VmHWM:") as f64 / 1024.0,
        load_avg(),
        top.join(","),
        obs.join(","),
    );
}

/// Split-family episodes, as the sweep runs them.
fn family(a: &Args) {
    let fams = oal_scenario::families::Family::load_dir(&oal_scenario::families::families_dir())
        .expect("families");
    let want = a.get("family");
    let regime = a.get("regime");
    let seeds =
        oal_scenario::families::seeds(oal_scenario::families::Split::Dev, a.num("seeds", 4));
    let policy = a.get("policy").unwrap_or("greedy_pull");
    let spec = oal_policy::rules::Spec::parse(policy).expect("policy");
    let reps = a.num("reps", 3).max(1);
    let mut episodes = Vec::new();
    for f in &fams {
        if want.is_some_and(|w| w != f.name) {
            continue;
        }
        for r in &f.regimes {
            if regime.is_some_and(|x| x != r.label) {
                continue;
            }
            for &s in &seeds {
                if let Ok(ep) = f.episode(&r.label, s) {
                    episodes.push((ep.loaded.scenario.clone(), s));
                }
            }
        }
    }
    let mut best = f64::MAX;
    let mut wall_best = f64::MAX;
    let (mut events, mut records, mut decisions) = (0u64, 0u64, 0u64);
    let mut digest = Fold::new();
    for _ in 0..reps {
        let (c0, w0) = (thread_cpu(), Instant::now());
        let (mut ev, mut rc, mut dc) = (0, 0, 0);
        let mut h = Fold::new();
        for (sc, s) in &episodes {
            let mut e = Engine::new(sc, *s, Capture::Off).expect("engine");
            e.set_retention(retention(a));
            e.run(|_| spec.build()).expect("run");
            ev += e.stats().events;
            rc += e.ledger().appended();
            dc += e.stats().decisions;
            h.update(&e.digest().0);
        }
        best = best.min(thread_cpu() - c0);
        wall_best = wall_best.min(w0.elapsed().as_secs_f64());
        (events, records, decisions) = (ev, rc, dc);
        digest = h;
    }
    let n = episodes.len().max(1) as f64;
    println!(
        "{{\"mode\":\"family\",\"episodes\":{},\"policy\":\"{policy}\",\"digest_of_digests\":\"{:016x}\",\"events\":{events},\"records\":{records},\"decisions\":{decisions},\"cpu_s\":{best:.4},\"wall_s\":{wall_best:.4},\"cpu_ms_per_episode\":{:.3},\"events_per_cpu_s\":{:.0},\"load\":{}}}",
        episodes.len(),
        digest.0,
        best * 1e3 / n,
        events as f64 / best,
        load_avg()
    );
}

/// Fork cost against ledger length: clone, snapshot and restore at `--points` barriers.
fn fork(a: &Args) {
    let path = a.pos.get(1).expect("manifest");
    let loaded = load_manifest(path, &a.all("set")).expect("manifest");
    let seed = a.num("seed", 0);
    let points = a.num("points", 4).max(1);
    let reps = a.num("reps", 5).max(1);
    // First pass: how many barriers there are.
    let mut probe = Engine::new(&loaded.scenario, seed, Capture::Off).expect("engine");
    let mut barriers = 0u64;
    let mut factory = rule_factory(&loaded, None);
    let mut pol: BTreeMap<oal_contract::AssetId, Box<dyn Policy>> = BTreeMap::new();
    loop {
        match probe.advance().expect("advance") {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                barriers += 1;
                let out: Vec<_> = reqs
                    .iter()
                    .map(|r| {
                        let info = probe.node_info(r.key.node).expect("node");
                        let p = pol.entry(r.key.node).or_insert_with(|| factory(&info));
                        (r.key, p.decide(&r.record))
                    })
                    .collect();
                probe.submit(&out).expect("submit");
            }
        }
    }
    let end_digest = probe.digest();
    let marks: Vec<u64> = (1..=points).map(|i| barriers * i / (points + 1)).collect();
    let mut e = Engine::new(&loaded.scenario, seed, Capture::Off).expect("engine");
    let mut pol: BTreeMap<oal_contract::AssetId, Box<dyn Policy>> = BTreeMap::new();
    let mut b = 0u64;
    loop {
        let reqs = match e.advance().expect("advance") {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => reqs,
        };
        b += 1;
        if marks.contains(&b) {
            // The thread clock advances in scheduler ticks, so each figure is the mean over
            // `reps` back-to-back operations.
            let c0 = thread_cpu();
            for _ in 0..reps {
                drop(std::hint::black_box(e.clone()));
            }
            let clone_s = (thread_cpu() - c0) / reps as f64;
            let c0 = thread_cpu();
            for _ in 0..reps {
                drop(std::hint::black_box(e.snapshot()));
            }
            let snap_s = (thread_cpu() - c0) / reps as f64;
            let mut restore_s = 0.0;
            let mut snap_bytes = 0;
            for _ in 0..reps {
                let s = e.snapshot();
                snap_bytes = s.0.len();
                if let Some(path) = a.get("dump") {
                    std::fs::write(path, &s.0).expect("dump");
                }
                let c0 = thread_cpu();
                let r = Engine::restore(&s).expect("restore");
                restore_s += (thread_cpu() - c0) / reps as f64;
                drop(r);
            }
            // Fork equivalence: a clone and a restored snapshot both end where the original does.
            let mut f = e.clone();
            let mut g = Engine::restore(&e.snapshot()).expect("restore");
            let answer = |x: &mut Engine, reqs: Vec<oal_contract::DecisionRequest>| {
                let mut pol: BTreeMap<oal_contract::AssetId, Box<dyn Policy>> = BTreeMap::new();
                let mut fac = rule_factory(&loaded, None);
                let out: Vec<_> = reqs
                    .iter()
                    .map(|r| {
                        let info = x.node_info(r.key.node).expect("node");
                        let p = pol.entry(r.key.node).or_insert_with(|| fac(&info));
                        (r.key, p.decide(&r.record))
                    })
                    .collect();
                x.submit(&out).expect("submit");
            };
            answer(&mut f, reqs.clone());
            answer(&mut g, reqs.clone());
            f.run(rule_factory(&loaded, None)).expect("run");
            g.run(rule_factory(&loaded, None)).expect("run");
            println!(
                "{{\"mode\":\"fork\",\"barrier\":{b},\"ledger\":{},\"events\":{},\"clone_ms\":{:.4},\"snapshot_ms\":{:.4},\"snapshot_bytes\":{snap_bytes},\"restore_ms\":{:.4},\"fork_digest_ok\":{},\"load\":{}}}",
                e.ledger().appended(),
                e.stats().events,
                clone_s * 1e3,
                snap_s * 1e3,
                restore_s * 1e3,
                f.digest() == end_digest && g.digest() == end_digest,
                load_avg()
            );
        }
        let out: Vec<_> = reqs
            .iter()
            .map(|r| {
                let info = e.node_info(r.key.node).expect("node");
                let p = pol.entry(r.key.node).or_insert_with(|| factory(&info));
                (r.key, p.decide(&r.record))
            })
            .collect();
        e.submit(&out).expect("submit");
    }
    assert_eq!(e.digest(), end_digest);
}

/// The batch environment under a uniform random valid policy (a keyed xorshift, so the
/// decisions are the same for every worker count).
fn batch(a: &Args) {
    let path = a.pos.get(1).expect("manifest");
    let loaded = load_manifest(path, &a.all("set")).expect("manifest");
    let episodes = a.num("episodes", 512) as usize;
    let workers = a.num("workers", 1) as usize;
    let seed = a.num("seed", 0);
    let reps = a.num("reps", 3).max(1);
    let mut best: Option<(f64, f64, u64, u64, String)> = None;
    let mut phases = [f64::MAX; 3];
    for _ in 0..reps {
        let mut env =
            BatchEnv::new(loaded.clone(), episodes, Controlled::All, workers).expect("batch env");
        let seeds: Vec<u64> = (seed..seed + episodes as u64).collect();
        let (c0, w0) = (process_cpu(), Instant::now());
        let mut b = env.reset(&seeds).expect("reset");
        let mut ph = [w0.elapsed().as_secs_f64(), 0.0, 0.0];
        let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
        let (mut decisions, mut steps) = (0u64, 0u64);
        let mut h = Fold::new();
        let width = oal_batch::layout::VALID_LEN;
        while b.rows > 0 {
            let choices: Vec<i16> = (0..b.rows)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let n = b.valid[i * width..(i + 1) * width]
                        .iter()
                        .filter(|v| **v)
                        .count();
                    if n == 0 {
                        ABSTAIN
                    } else {
                        (x % n as u64) as i16
                    }
                })
                .collect();
            decisions += choices.len() as u64;
            steps += 1;
            let t = Instant::now();
            b = env.step(&choices).expect("step");
            ph[1] += t.elapsed().as_secs_f64();
            let t = Instant::now();
            for o in env.outcomes() {
                h.update(o.digest.as_bytes());
            }
            ph[2] += t.elapsed().as_secs_f64();
        }
        let cpu = process_cpu() - c0;
        let wall = w0.elapsed().as_secs_f64();
        let digest = format!("{:016x}", h.0);
        for (m, p) in phases.iter_mut().zip(ph) {
            *m = m.min(p);
        }
        if best.as_ref().is_none_or(|bst| wall < bst.1) {
            best = Some((cpu, wall, decisions, steps, digest));
        }
    }
    let (cpu, wall, decisions, steps, digest) = best.expect("one rep");
    println!(
        "{{\"mode\":\"batch\",\"episodes\":{episodes},\"workers\":{workers},\"steps\":{steps},\"decisions\":{decisions},\"wall_s\":{wall:.4},\"cpu_s\":{cpu:.2},\"decisions_per_wall_s\":{:.0},\"decisions_per_cpu_s\":{:.0},\"reset_s\":{:.4},\"step_s\":{:.4},\"outcomes_s\":{:.4},\"digest_of_digests\":\"{digest}\",\"load\":{}}}",
        decisions as f64 / wall,
        decisions as f64 / cpu.max(0.01),
        phases[0],
        phases[1],
        phases[2],
        load_avg()
    );
}

/// The fork loop of a demonstration generator: at `points` barriers of one episode, snapshot
/// it, restore the blob into `slots` slots of a second environment and run them all to the end.
/// Reports the CPU of the restores alone and of the whole fork cycle, per barrier.
fn forks(a: &Args) {
    let path = a.pos.get(1).expect("manifest");
    let loaded = load_manifest(path, &a.all("set")).expect("manifest");
    let slots = a.num("slots", 32).max(1) as usize;
    let points = a.num("points", 4).max(1);
    let seed = a.num("seed", 0);
    let reps = a.num("reps", 5).max(1);
    let mut main = BatchEnv::new(loaded.clone(), 1, Controlled::All, 1).expect("batch env");
    let mut blobs = Vec::new();
    let mut b = main.reset(&[seed]).expect("reset");
    while b.rows > 0 {
        blobs.push(main.snapshot(0).expect("snapshot"));
        b = main
            .step(&main.rule_choices(None).expect("rules"))
            .expect("step");
    }
    let n = blobs.len() as u64;
    let picks: Vec<&Vec<u8>> = (1..=points)
        .map(|i| &blobs[(n * i / (points + 1)) as usize])
        .collect();
    let mut fenv = BatchEnv::new(loaded, slots, Controlled::All, 1).expect("batch env");
    // Process CPU advances in 10 ms ticks, so the figures are means over all `reps`; the
    // restores run on the calling thread and are timed with its own clock.
    let (mut restore_s, c0) = (0.0, process_cpu());
    let mut h = Fold::new();
    for _ in 0..reps {
        h = Fold::new();
        for blob in &picks {
            fenv.reset(&vec![seed; slots]).expect("reset");
            let t = thread_cpu();
            for j in 0..slots {
                fenv.restore(j, blob).expect("restore");
            }
            restore_s += thread_cpu() - t;
            let mut b = fenv.observe();
            while b.rows > 0 {
                b = fenv
                    .step(&fenv.rule_choices(None).expect("rules"))
                    .expect("step");
            }
            for o in fenv.outcomes() {
                h.update(o.digest.as_bytes());
            }
        }
    }
    let runs = (reps * points) as f64;
    let (restore_s, cycle_s) = (restore_s / runs, (process_cpu() - c0) / runs);
    println!(
        "{{\"mode\":\"forks\",\"slots\":{slots},\"points\":{points},\"blob_bytes\":{},\"restore_cpu_s_per_point\":{restore_s:.5},\"cycle_cpu_s_per_point\":{cycle_s:.5},\"digest_of_digests\":\"{:016x}\",\"load\":{}}}",
        picks.iter().map(|b| b.len()).sum::<usize>() / picks.len(),
        h.0,
        load_avg()
    );
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let a = Args::parse(&argv);
    match a.pos.first().map(String::as_str) {
        Some("sizes") => sizes(),
        Some("episode") => episode(&a),
        Some("family") => family(&a),
        Some("fork") => fork(&a),
        Some("batch") => batch(&a),
        Some("forks") => forks(&a),
        _ => {
            eprintln!(
                "usage: oal-bench sizes|episode|family|fork|batch|forks ... (see the source)"
            );
            std::process::exit(2);
        }
    }
}
