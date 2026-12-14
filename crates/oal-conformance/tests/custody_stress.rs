//! Randomized stress of result custody over small topologies.
//!
//! 3 to 6 satellites (compute or relay), one ground station, random flapping windows during
//! the first `FLAP` seconds (some faster than the custody timer), random half-duplex slot plans
//! on ground contacts, random storage limits, and random drops, duplicates and delays on
//! results, receipts and refusals. From `TAIL` every link and ground contact stays open, so a
//! working route persists. Every run checks the custody census at every barrier (a lost result
//! cannot come back, so a census that holds at every barrier and at the end holds at every
//! instant), at most one credit per job, every job credited, nothing held or in flight at the
//! end, and the byte balance.
//!
//! 3,000 seeds in release, 300 in the default profile; `STRESS_SEEDS` and `STRESS_START`
//! override. Resends of results after the tail settles are reported, not bounded: they measure
//! the waste of results circulating among relays while drops hit their receipts.

use oal_conformance::FnPolicy;
use oal_contract::{Action, AssetId, Choice, Dur, LocalRecord, Policy, Time};
use oal_core::fixture::Builder;
use oal_core::message::MsgKind;
use oal_core::protocol::CustodyState;
use oal_core::{
    Boundary, Capture, ContactWindow, Engine, Injection, InjectionEffect, JobId, MsgIdent, Outcome,
    RecordKind, Scenario, Slot, SlotDir, Subject,
};
use std::collections::BTreeMap;

const G: u32 = 0xF000_0000;
const FLAP: i64 = 1500;
const TAIL: i64 = 2000;
const H: i64 = 5000;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

#[derive(Clone, Copy, Debug)]
enum Pol {
    Local,
    OfferFirst,
    OfferLast,
}

struct Case {
    sc: Scenario,
    pol: Pol,
    desc: String,
}

fn half_duplex(len: i64, g: &mut Lcg) -> Vec<Slot> {
    // Pairs are added as (sat, G), so Forward is sat to G: alternate the two directions in
    // periods of random length.
    let mut slots = Vec::new();
    let mut t = 0i64;
    let mut fwd = true;
    while t < len {
        let l = 5 + g.below(120) as i64;
        let end = (t + l).min(len);
        slots.push(Slot {
            from: Dur::secs(t),
            to: Dur::secs(end),
            dir: if fwd {
                SlotDir::Forward
            } else {
                SlotDir::Reverse
            },
            class: None,
        });
        fwd = !fwd;
        t = end;
    }
    slots
}

/// Terminals per satellite. The draw keeps the generator's sequence; every satellite gets
/// eight, so terminal contention does not mask custody faults.
fn term(g: &mut Lcg) -> u8 {
    let _ = g.below(4);
    8
}

fn case(seed: u64) -> Case {
    let mut g = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
    let n = 3 + g.below(4) as usize;
    let sats: Vec<u32> = (1..=n as u32).collect();
    let mut b = Builder::new("stress", Time::secs(H));
    let mut relay = vec![false; n];
    for (i, &s) in sats.iter().enumerate() {
        // The first satellite is always compute; others are relays one time in five.
        if i > 0 && g.chance(20) {
            relay[i] = true;
            b.relay(s, &format!("R{s}"), term(&mut g));
        } else {
            b.compute(
                s,
                &format!("S{s}"),
                10 + g.below(80),
                g.below(3) as u8,
                term(&mut g),
            );
        }
    }
    b.ground(G, "G", 8);
    let mut desc = format!("n={n} relays={relay:?}");
    let tail = (Time::secs(TAIL), Time::secs(H));
    for i in 0..n {
        for j in i + 1..n {
            // A chain is always linked; other pairs with 60 %.
            if j != i + 1 && !g.chance(60) {
                continue;
            }
            let fast = g.chance(30);
            let mut w = Vec::new();
            let mut t = g.below(100) as i64;
            while t < FLAP {
                let len = if fast {
                    1 + g.below(10) as i64
                } else {
                    5 + g.below(200) as i64
                };
                w.push((Time::secs(t), Time::secs((t + len).min(FLAP))));
                t += len
                    + 1
                    + if fast {
                        g.below(30) as i64
                    } else {
                        g.below(300) as i64
                    };
            }
            w.retain(|(a, c)| a < c);
            w.push(tail);
            let delay = Dur::secs(g.below(4) as i64);
            b.link(sats[i], sats[j], 200_000 + 100_000 * g.below(20), delay, &w);
            if fast {
                desc += &format!(" fast{}-{}", sats[i], sats[j]);
            }
        }
    }
    let mut hd_any = false;
    for (i, &x) in sats.iter().enumerate() {
        if i + 1 != n && !g.chance(40) {
            continue;
        }
        let mut w = Vec::new();
        if g.chance(60) {
            let s = 100 + g.below(1200) as i64;
            w.push((Time::secs(s), Time::secs(s + 10 + g.below(200) as i64)));
        }
        w.push(tail);
        for &(o, c) in &w {
            b.forecast(x, G, o, c, 1_000_000);
        }
        let rate = 200_000 + 100_000 * g.below(20);
        b.link(x, G, rate, Dur::secs(g.below(3) as i64), &w);
        if g.chance(35) {
            hd_any = true;
            let k = b.sc.contacts.pairs.len() - 1;
            for cw in b.sc.contacts.pairs[k].windows.iter_mut() {
                let len = (cw.end.0 - cw.start.0) / 1_000_000;
                *cw = ContactWindow {
                    slots: half_duplex(len, &mut g),
                    ..cw.clone()
                };
            }
        }
    }
    if hd_any {
        desc += " half-duplex";
    }
    let holders: Vec<u32> = sats
        .iter()
        .zip(&relay)
        .filter(|(_, r)| !**r)
        .map(|(s, _)| *s)
        .collect();
    let jobs = 2 + g.below(7);
    let result_unit = 1_000_000u64;
    for id in 1..=jobs {
        let h = holders[g.below(holders.len() as u64) as usize];
        let release = Time::secs(g.below(600) as i64);
        b.job(
            id,
            h,
            release,
            Time::secs(H - 100),
            100_000 + 100_000 * g.below(10),
            result_unit * (1 + g.below(3)),
        );
    }
    let mut sc = b.build();
    for (i, node) in sc.nodes.iter_mut().enumerate() {
        if i < n && g.chance(35) {
            let k = 1 + g.below(3);
            node.storage_bytes = k * 3 * result_unit + 2_000_000;
            desc += &format!(" store{}={}", node.asset.0, k);
        }
    }
    let p_drop = [0u32, 100_000, 300_000, 600_000][g.below(4) as usize];
    let p_dup = [0u32, 200_000, 500_000][g.below(3) as usize];
    let p_delay = [0u32, 200_000][g.below(2) as usize];
    desc += &format!(" drop={p_drop} dup={p_dup} delay={p_delay}");
    let all: Vec<u32> = sats.iter().copied().chain([G]).collect();
    let holders_of: BTreeMap<u64, AssetId> = sc.jobs.iter().map(|j| (j.id.0, j.holder)).collect();
    for (&j, &holder) in &holders_of {
        for &from in &all {
            for &to in &all {
                if from == to {
                    continue;
                }
                for kind in [MsgKind::Result, MsgKind::Receipt, MsgKind::Refuse] {
                    if from == G && kind != MsgKind::Receipt {
                        continue;
                    }
                    for ord in 1..=3u16 {
                        for nth in 0..4u32 {
                            let ident = MsgIdent {
                                kind,
                                to: AssetId(to),
                                job: Some(JobId(j)),
                                attempt: Some((holder, ord)),
                                nth,
                                custody: None,
                            };
                            for (effect, p) in [
                                (InjectionEffect::Drop, p_drop),
                                (
                                    InjectionEffect::Duplicate(Dur::secs(g.below(90) as i64)),
                                    p_dup,
                                ),
                                (
                                    InjectionEffect::Delay(Dur::secs(g.below(120) as i64)),
                                    p_delay,
                                ),
                            ] {
                                if p > 0 {
                                    sc.private.injections.push(Injection {
                                        sender: AssetId(from),
                                        ident: ident.clone(),
                                        effect,
                                        probability_ppm: p,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let pol = match g.below(3) {
        0 => Pol::Local,
        1 => Pol::OfferFirst,
        _ => Pol::OfferLast,
    };
    desc += &format!(" pol={pol:?}");
    Case { sc, pol, desc }
}

fn policy(p: Pol) -> Box<dyn Policy> {
    Box::new(FnPolicy(move |r: &LocalRecord| {
        let pick = |c: &oal_contract::Candidate| Choice::pick(c.id);
        let offers: Vec<_> = r
            .candidates
            .iter()
            .filter(|c| matches!(c.action, Action::Offer { .. }))
            .collect();
        let local = r.candidates.iter().find(|c| c.action == Action::RunLocal);
        let defer = r
            .candidates
            .iter()
            .find(|c| matches!(c.action, Action::Query { .. }))
            .or_else(|| r.candidates.iter().find(|c| c.action == Action::Defer));
        let c = match p {
            Pol::Local => local.or(defer),
            Pol::OfferFirst => offers.first().copied().or(local).or(defer),
            Pol::OfferLast => offers.last().copied().or(local).or(defer),
        };
        c.map(pick).unwrap_or_else(Choice::abstain)
    }))
}

struct Run {
    e: Engine,
    barrier_fail: Option<String>,
}

fn run(c: &Case, seed: u64) -> Result<Run, String> {
    let mut e = Engine::new(&c.sc, seed, Capture::Off).map_err(|x| format!("{x:?}"))?;
    let mut barrier_fail = None;
    loop {
        if barrier_fail.is_none() {
            if let Err(x) = e.check_invariants() {
                barrier_fail = Some(format!("t={} {x}", e.now()));
            }
        }
        match e.advance().map_err(|x| format!("engine error {x:?}"))? {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                let out: Vec<_> = reqs
                    .iter()
                    .map(|r| (r.key, policy(c.pol).decide(&r.record)))
                    .collect();
                e.submit(&out).map_err(|x| format!("{x:?}"))?;
            }
        }
    }
    if barrier_fail.is_none() {
        if let Err(x) = e.check_invariants() {
            barrier_fail = Some(format!("end {x}"));
        }
    }
    Ok(Run { e, barrier_fail })
}

/// What one seed found: failures, and resends after the tail settled.
fn check(seed: u64) -> (Vec<String>, usize) {
    let c = case(seed);
    let mut failures = Vec::new();
    let o = match run(&c, seed) {
        Ok(o) => o,
        Err(x) => return (vec![format!("seed {seed} [{}]: {x}", c.desc)], 0),
    };
    let e = &o.e;
    if let Some(f) = &o.barrier_fail {
        failures.push(format!("seed {seed} [{}]: census {f}", c.desc));
    }
    if !e.byte_balance().holds() {
        failures.push(format!("seed {seed}: byte balance {:?}", e.byte_balance()));
    }
    let mut credited = BTreeMap::<JobId, usize>::new();
    for r in e.ledger().of_kind(RecordKind::GroundReceived) {
        if matches!(r.outcome, Outcome::Credited | Outcome::Late) {
            if let Subject::Attempt(a) = r.subject {
                *credited.entry(a.job).or_default() += 1;
            }
        }
    }
    if credited.values().any(|v| *v > 1) {
        failures.push(format!("seed {seed}: double credit {credited:?}"));
    }
    let jobs = c.sc.jobs.len();
    if e.credits().count() != jobs {
        failures.push(format!(
            "seed {seed} [{}]: {} of {jobs} jobs credited",
            c.desc,
            e.credits().count()
        ));
    }
    match e.custody() {
        Ok(census) => {
            let stuck: Vec<_> = census
                .iter()
                .filter(|(_, s)| matches!(s, CustodyState::Held | CustodyState::InFlight))
                .collect();
            if !stuck.is_empty() {
                failures.push(format!(
                    "seed {seed} [{}]: still held or in flight at the end: {stuck:?}",
                    c.desc
                ));
            }
        }
        Err(x) => failures.push(format!("seed {seed} [{}]: census at the end {x}", c.desc)),
    }
    let tail_resends = e
        .ledger()
        .of_kind(RecordKind::ResultRetransmitted)
        .filter(|r| r.time >= Time::secs(TAIL + 300))
        .count();
    (failures, tail_resends)
}

#[test]
fn custody_holds_at_every_barrier_over_random_small_topologies() {
    let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<u64>().ok());
    let seeds = env("STRESS_SEEDS").unwrap_or(if cfg!(debug_assertions) { 300 } else { 3000 });
    let start = env("STRESS_START").unwrap_or(0);
    let all: Vec<u64> = (start..start + seeds).collect();
    // At most six threads, in seed order.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(6);
    let chunk = all.len().div_ceil(threads).max(1);
    let found: Vec<(u64, Vec<String>, usize)> = std::thread::scope(|s| {
        let handles: Vec<_> = all
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    c.iter()
                        .map(|&seed| {
                            let (f, r) = check(seed);
                            (seed, f, r)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("worker thread"))
            .collect()
    });
    let failures: Vec<&String> = found.iter().flat_map(|(_, f, _)| f).collect();
    let resends: usize = found.iter().map(|(_, _, r)| r).sum();
    let runs_with = found.iter().filter(|(_, _, r)| *r > 0).count();
    let worst = found.iter().max_by_key(|(_, _, r)| *r);
    eprintln!(
        "{seeds} seeds: {resends} result resends after the tail settled ({:.3} per run), in {runs_with} runs; most {:?}",
        resends as f64 / seeds.max(1) as f64,
        worst.map(|(s, _, r)| (*s, *r))
    );
    for f in failures.iter().take(40) {
        eprintln!("{f}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}
