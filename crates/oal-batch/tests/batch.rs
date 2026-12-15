//! The batched environment against the engine's own conformance results.

use oal_batch::layout::{KEY_WIDTH as K, VALID_LEN as V};
use oal_batch::{load_manifest, Batch, BatchEnv, BatchError, Controlled, ABSTAIN};
use oal_conformance::{split24_path, split24_with};
use oal_contract::{AssetId, Dur};
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Engine, FaultEffect, FaultSpec, Injection, InjectionEffect, MsgIdent, Scenario,
};
use oal_scenario::Loaded;
use std::collections::BTreeSet;

const POLICIES: [(&str, usize); 3] = [("local_only", 6), ("static_split", 22), ("greedy_pull", 24)];

fn split24(w: i64, policy: &str) -> Loaded {
    load_manifest(
        split24_path().to_str().unwrap(),
        &[
            format!("scenario.params.return_window_s={w}"),
            format!("policy.default={policy}"),
        ],
    )
    .unwrap()
}

fn env(loaded: Loaded, n: usize, controlled: Controlled, workers: usize) -> BatchEnv {
    BatchEnv::new(loaded, n, controlled, workers).unwrap()
}

fn none() -> Controlled {
    Controlled::Roles(BTreeSet::new())
}

/// A keyed uniform choice among valid entries, or abstention. It depends only on the row's
/// key, never on batching; `random_valid` includes the slot, `slotless` leaves it out so a
/// replay in another slot makes the same choices.
fn random_valid(b: &Batch, salt: u64) -> Vec<i16> {
    keyed_choice(b, salt, 0)
}

fn slotless(b: &Batch, salt: u64) -> Vec<i16> {
    keyed_choice(b, salt, 1)
}

fn keyed_choice(b: &Batch, salt: u64, skip: usize) -> Vec<i16> {
    (0..b.rows)
        .map(|i| {
            let n = b.valid[i * V..(i + 1) * V].iter().filter(|v| **v).count();
            if n == 0 {
                return ABSTAIN;
            }
            let mut x = salt ^ 0x9E37_79B9_7F4A_7C15;
            for k in &b.keys[i * K + skip..(i + 1) * K] {
                x = splitmix(x ^ k);
            }
            (x % (n as u64 + 1)) as i16 - 1 // abstain sometimes too
        })
        .collect()
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_133E_11EB);
    x ^ (x >> 31)
}

/// `Engine::run` of `sc` with `seed` and one rule policy on every node. The seed matters for
/// the digest even with no random draws: a node's peer aliases are a permutation keyed by the
/// seed, so each episode is compared with the run of its own seed.
fn run_seeded(sc: &Scenario, seed: u64, policy: &str) -> Engine {
    let mut e = Engine::new(sc, seed, Capture::Off).unwrap();
    e.run(|_| oal_policy::by_name(policy).unwrap()).unwrap();
    e.check_invariants().unwrap();
    e
}

/// Runs every slot to the end with `policy`; returns the digests by slot and the batches seen.
fn play(
    e: &mut BatchEnv,
    seeds: &[u64],
    mut policy: impl FnMut(&Batch) -> Vec<i16>,
) -> (Vec<String>, Vec<Batch>) {
    let mut b = e.reset(seeds).unwrap();
    let mut seen = vec![b.clone()];
    while b.rows > 0 {
        b = e.step(&policy(&b)).unwrap();
        seen.push(b.clone());
    }
    let mut out = e.outcomes();
    out.sort_by_key(|o| o.episode);
    assert_eq!(out.len(), seeds.len());
    (out.into_iter().map(|o| o.digest).collect(), seen)
}

#[test]
fn rule_controlled_episodes_match_the_conformance_counts() {
    for w in [0i64, 7, 12, 23, 30] {
        for (p, cap) in POLICIES {
            let mut e = env(split24(w, p), 3, none(), 2);
            let b = e.reset(&[7, 8, 9]).unwrap();
            assert_eq!(b.rows, 0, "no node is controlled");
            assert!(e.done().iter().all(|d| *d));
            for o in e.outcomes() {
                let want = run_seeded(&split24_with(w, 95, 600), o.seed, p)
                    .digest()
                    .to_string();
                assert_eq!(o.split_delivered as usize, cap.min(w as usize), "{p} W={w}");
                assert_eq!(o.on_time_cohort as usize, cap.min(w as usize), "{p} W={w}");
                assert_eq!(o.cohort_jobs, 24);
                assert_eq!(o.digest, want, "{p} W={w}: same path as Engine::run");
                assert_eq!(o.fallbacks, 0);
                assert_eq!(o.hard_violations, 0);
                let qualifying = o.decision_outcomes.iter().filter(|d| d.qualifying).count();
                assert!(qualifying >= o.split_delivered as usize);
            }
            assert!(e.outcomes().is_empty(), "each episode is reported once");
        }
    }
}

#[test]
fn rule_choices_through_the_batch_reproduce_the_rule_run() {
    for (p, cap) in POLICIES {
        let mut e = env(split24(30, p), 2, Controlled::All, 2);
        let mut b = e.reset(&[1, 2]).unwrap();
        let mut steps = 0;
        while b.rows > 0 {
            let c = e.rule_choices(Some(p)).unwrap();
            assert_eq!(c, e.rule_choices(None).unwrap(), "manifest policy is {p}");
            b = e.step(&c).unwrap();
            assert_eq!(
                e.last_applied(),
                &c[..],
                "every rule choice is applied as chosen"
            );
            steps += 1;
        }
        assert!(steps > 0);
        for o in e.outcomes() {
            let want = run_seeded(&split24_with(30, 95, 600), o.seed, p);
            assert_eq!(o.digest, want.digest().to_string(), "{p} seed {}", o.seed);
            assert_eq!(o.split_delivered as usize, cap);
            assert_eq!(o.fallbacks, 0);
        }
        // Native run_to_end_with_rule must produce the exact same digests and decision counts.
        let mut e2 = env(split24(30, p), 2, Controlled::All, 2);
        let b2 = e2.reset(&[1, 2]).unwrap();
        assert!(b2.rows > 0);
        let n_dec = e2.run_to_end_with_rule(Some(p)).unwrap();
        assert!(n_dec > 0);
        for o in e2.outcomes() {
            let want = run_seeded(&split24_with(30, 95, 600), o.seed, p);
            assert_eq!(
                o.digest,
                want.digest().to_string(),
                "native {p} seed {}",
                o.seed
            );
            assert_eq!(o.split_delivered as usize, cap);
            assert_eq!(o.decisions, n_dec / 2);
        }
    }
}

/// `run_to_end_with_rule` answers as `rule_choices` + `step` do: a fresh rule instance per
/// request. The incident rules remember queried jobs inside an instance, so one instance kept
/// across requests (or shared between nodes) would decide differently.
#[test]
fn native_run_to_end_answers_like_rule_choices_for_stateful_rules() {
    let path = oal_scenario::scenarios_dir().join("job42.toml");
    for p in [
        "query_first",
        "query_deadline",
        "retry_immediately",
        "trust",
    ] {
        for hidden in ["receipt", "lost", "late"] {
            let sets = [format!("hidden={hidden}"), format!("policy.default={p}")];
            let load = || load_manifest(path.to_str().unwrap(), &sets).unwrap();
            let seeds = [3u64, 4, 5];
            let mut a = env(load(), 3, Controlled::All, 2);
            let mut b = a.reset(&seeds).unwrap();
            let mut rows = 0u64;
            while b.rows > 0 {
                let c = a.rule_choices(Some(p)).unwrap();
                rows += c.len() as u64;
                b = a.step(&c).unwrap();
            }
            let mut n = env(load(), 3, Controlled::All, 2);
            n.reset(&seeds).unwrap();
            assert_eq!(
                n.run_to_end_with_rule(Some(p)).unwrap(),
                rows,
                "{p}/{hidden}"
            );
            let key = |o: &oal_batch::EpisodeOutcome| (o.episode, o.digest.clone(), o.decisions);
            let mut want: Vec<_> = a.outcomes().iter().map(key).collect();
            let mut got: Vec<_> = n.outcomes().iter().map(key).collect();
            want.sort();
            got.sort();
            assert_eq!(got, want, "{p}/{hidden}");
        }
    }
}

#[test]
fn rows_are_sorted_and_keyed_by_slot() {
    let mut e = env(split24(30, "greedy_pull"), 4, Controlled::All, 3);
    let (_, seen) = play(&mut e, &[1, 2, 3, 4], |b| random_valid(b, 5));
    for b in &seen {
        let keys: Vec<(u64, i64, u64, u64)> = (0..b.rows)
            .map(|i| {
                (
                    b.keys[i * K],
                    b.time_us[i],
                    b.keys[i * K + 1],
                    b.keys[i * K + 2],
                )
            })
            .collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
        assert!(keys.iter().all(|k| k.0 < 4));
        assert!(b.self_job.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn worker_count_does_not_change_anything() {
    let seeds: Vec<u64> = (10..18).collect();
    let mut one = env(split24(20, "greedy_pull"), 8, Controlled::All, 1);
    let mut many = env(split24(20, "greedy_pull"), 8, Controlled::All, 8);
    assert_eq!(many.workers(), 8);
    let (d1, b1) = play(&mut one, &seeds, |b| random_valid(b, 11));
    let (d8, b8) = play(&mut many, &seeds, |b| random_valid(b, 11));
    assert_eq!(d1, d8);
    assert_eq!(b1, b8);
    let distinct: BTreeSet<&String> = d1.iter().collect();
    assert!(
        distinct.len() > 1,
        "different random choices give different episodes"
    );
}

#[test]
fn invalid_choices_change_nothing() {
    let mut e = env(split24(30, "greedy_pull"), 2, Controlled::All, 2);
    let b = e.reset(&[3, 4]).unwrap();
    let ok = random_valid(&b, 1);
    let n_valid = b.valid[..V].iter().filter(|v| **v).count();
    let mut masked = ok.clone();
    masked[0] = n_valid as i16;
    let mut low = ok.clone();
    low[0] = -2;
    for bad in [vec![0i16; b.rows + 1], masked, low] {
        assert!(matches!(e.step(&bad), Err(BatchError::Invalid(_))));
        assert_eq!(e.observe(), b, "nothing changed");
    }
    let mut ref_env = env(split24(30, "greedy_pull"), 2, Controlled::All, 2);
    let (want, _) = play(&mut ref_env, &[3, 4], |b| random_valid(b, 1));
    let mut b = e.step(&ok).unwrap();
    while b.rows > 0 {
        b = e.step(&random_valid(&b, 1)).unwrap();
    }
    let mut got: Vec<_> = e.outcomes();
    got.sort_by_key(|o| o.episode);
    assert_eq!(got.into_iter().map(|o| o.digest).collect::<Vec<_>>(), want);
}

#[test]
fn abstention_applies_the_fallback_and_reports_it() {
    let mut e = env(split24(30, "greedy_pull"), 1, Controlled::All, 1);
    let b = e.reset(&[0]).unwrap();
    let defer = (0..b.rows)
        .map(|i| {
            let r = oal_contract::from_json(&e.records_json(Some(&[i])).unwrap()[0]).unwrap();
            r.candidates
                .iter()
                .position(|c| c.action == oal_contract::Action::Defer)
                .map_or(ABSTAIN, |p| p as i16)
        })
        .collect::<Vec<_>>();
    e.step(&vec![ABSTAIN; b.rows]).unwrap();
    assert_eq!(e.last_applied(), &defer[..], "the manifest fallback defers");
    let mut b = e.observe();
    while b.rows > 0 {
        b = e.step(&vec![ABSTAIN; b.rows]).unwrap();
    }
    let o = &e.outcomes()[0];
    assert_eq!(o.fallbacks, o.abstentions);
    assert!(o.abstentions > 0);
}

#[test]
fn snapshot_restore_replays_and_forks_leave_the_original_alone() {
    let mut e = env(split24(25, "greedy_pull"), 3, Controlled::All, 2);
    let mut b = e.reset(&[5, 6, 7]).unwrap();
    for _ in 0..4 {
        b = e.step(&slotless(&b, 2)).unwrap();
    }
    let blob = e.snapshot(0).unwrap();
    let at = e.engine(0).unwrap().ledger().len();
    // Finish slot 0 with keyed choices; remember the digest.
    while b.rows > 0 {
        b = e.step(&slotless(&b, 2)).unwrap();
    }
    let first: Vec<_> = e.outcomes();
    let d0 = first
        .iter()
        .find(|o| o.episode == 0)
        .unwrap()
        .digest
        .clone();

    // Replay into another slot of another environment.
    let mut f = env(split24(25, "greedy_pull"), 2, Controlled::All, 2);
    f.reset(&[1, 1]).unwrap();
    f.restore(1, &blob).unwrap();
    assert!(matches!(f.step(&[]), Err(BatchError::State(_))));
    let mut fb = f.observe();
    // Slot 0 of `f` keeps playing its own episode; slot 1 replays.
    while fb.rows > 0 {
        let mut c = slotless(&fb, 2);
        for i in 0..fb.rows {
            if fb.keys[i * K] == 0 {
                c[i] = ABSTAIN;
            }
        }
        fb = f.step(&c).unwrap();
    }
    let replay = f.outcomes();
    assert_eq!(replay.iter().find(|o| o.episode == 1).unwrap().digest, d0);

    // A fork that answers differently diverges, and leaves the original slot untouched.
    let mut g = env(split24(25, "greedy_pull"), 2, Controlled::All, 1);
    g.reset(&[5, 5]).unwrap();
    g.restore(0, &blob).unwrap();
    g.restore(1, &blob).unwrap();
    let mut gb = g.observe();
    let mut first_step = true;
    while gb.rows > 0 {
        let mut c = slotless(&gb, 2);
        if first_step {
            for i in 0..gb.rows {
                if gb.keys[i * K] == 1 {
                    c[i] = ABSTAIN;
                }
            }
            first_step = false;
        }
        gb = g.step(&c).unwrap();
    }
    let out = g.outcomes();
    let orig = out.iter().find(|o| o.episode == 0).unwrap();
    let fork = out.iter().find(|o| o.episode == 1).unwrap();
    assert_eq!(
        orig.digest, d0,
        "the original continuation is untouched by the fork"
    );
    assert_ne!(fork.digest, d0);
    let (a, b) = (g.engine(0).unwrap(), g.engine(1).unwrap());
    assert_eq!(
        a.ledger().records().slice(..at),
        b.ledger().records().slice(..at)
    );
}

/// split24 with hidden, probabilistic delays on the island's adverts to E.
fn with_random_delays() -> Loaded {
    let mut l = split24(30, "greedy_pull");
    for sender in [AssetId(999), AssetId(1)] {
        for nth in 0..12 {
            l.scenario.private.injections.push(Injection {
                sender,
                ident: MsgIdent {
                    kind: MsgKind::Advert,
                    to: AssetId(42),
                    job: None,
                    attempt: None,
                    nth,
                    custody: None,
                },
                effect: InjectionEffect::Delay(Dur::secs(40)),
                probability_ppm: 500_000,
            });
        }
    }
    l
}

#[test]
fn reseeding_the_future_keys_only_later_draws() {
    let mut e = env(with_random_delays(), 1, Controlled::All, 1);
    e.reset(&[3]).unwrap();
    e.step(&e.rule_choices(None).unwrap()).unwrap();
    let blob = e.snapshot(0).unwrap();
    let at = e.engine(0).unwrap().ledger().len();
    // Slots: own future twice, salt 0, salt 5 twice, salt 6.
    let salts = [None, None, Some(0), Some(5), Some(5), Some(6)];
    let mut f = env(with_random_delays(), salts.len(), Controlled::All, 3);
    f.reset(&[3; 6]).unwrap();
    for (i, s) in salts.iter().enumerate() {
        f.restore(i, &blob).unwrap();
        if let Some(s) = s {
            f.reseed_future(i, *s).unwrap();
        }
    }
    let mut b = f.observe();
    while b.rows > 0 {
        b = f.step(&f.rule_choices(None).unwrap()).unwrap();
    }
    let mut out = f.outcomes();
    out.sort_by_key(|o| o.episode);
    let d: Vec<&str> = out.iter().map(|o| o.digest.as_str()).collect();
    assert_eq!(d[0], d[1], "the same future twice");
    assert_eq!(d[0], d[2], "salt 0 is the identity");
    assert_eq!(d[3], d[4], "the same salt gives the same future");
    assert_ne!(d[0], d[3], "a salt changes the hidden future");
    assert_ne!(d[3], d[5], "different salts differ");
    for i in 1..salts.len() {
        let (a, b) = (f.engine(0).unwrap(), f.engine(i).unwrap());
        assert_eq!(
            a.ledger().records().slice(..at),
            b.ledger().records().slice(..at),
            "the past is untouched"
        );
    }
    // Reseeding is invisible at the barrier it is applied to.
    let mut g = env(with_random_delays(), 2, Controlled::All, 1);
    g.reset(&[3, 3]).unwrap();
    g.restore(0, &blob).unwrap();
    g.restore(1, &blob).unwrap();
    g.reseed_future(1, 99).unwrap();
    let after = g.observe();
    let half = after.rows / 2;
    assert_eq!(after.rows, 2 * half);
    let w = after.self_job.len() / after.rows;
    assert_eq!(after.self_job[..half * w], after.self_job[half * w..]);
    let c = after.candidates.len() / after.rows;
    assert_eq!(after.candidates[..half * c], after.candidates[half * c..]);
}

#[test]
fn restoring_the_same_blob_again_is_the_same_as_parsing_it() {
    let mut e = env(with_random_delays(), 2, Controlled::All, 1);
    e.reset(&[3, 4]).unwrap();
    e.step(&e.rule_choices(None).unwrap()).unwrap();
    let (blob, other) = (e.snapshot(0).unwrap(), e.snapshot(1).unwrap());
    // Slot 0 parses the blob; slot 1 reuses it and is then reseeded, which must not reach the
    // reused engine; slot 2 reuses it again; slot 3 parses it again after another blob.
    let mut f = env(with_random_delays(), 5, Controlled::All, 2);
    f.reset(&[1; 5]).unwrap();
    f.restore(0, &blob).unwrap();
    f.restore(1, &blob).unwrap();
    f.reseed_future(1, 5).unwrap();
    f.restore(2, &blob).unwrap();
    f.restore(4, &other).unwrap();
    f.restore(3, &blob).unwrap();
    let mut b = f.observe();
    while b.rows > 0 {
        b = f.step(&f.rule_choices(None).unwrap()).unwrap();
    }
    let mut out = f.outcomes();
    out.sort_by_key(|o| o.episode);
    let d: Vec<&str> = out.iter().map(|o| o.digest.as_str()).collect();
    assert_eq!(d[0], d[2], "a reused parse continues as the parse");
    assert_eq!(d[0], d[3], "a fresh parse continues the same way");
    assert_ne!(d[0], d[1], "the reseed reached only its own slot");
    let (a, c) = (f.engine(0).unwrap(), f.engine(2).unwrap());
    assert_eq!(a.ledger().records(), c.ledger().records());
    assert_eq!(a.stats(), c.stats());
    // An engine restored from scratch, outside any batch, ends where the slots do.
    let mut g = env(with_random_delays(), 1, Controlled::All, 1);
    g.reset(&[9]).unwrap();
    g.restore(0, &blob).unwrap();
    let mut b = g.observe();
    while b.rows > 0 {
        b = g.step(&g.rule_choices(None).unwrap()).unwrap();
    }
    assert_eq!(g.outcomes()[0].digest, d[0]);
}

#[test]
fn reset_episodes_keeps_the_batch_full() {
    let mut e = env(split24(30, "greedy_pull"), 3, Controlled::All, 2);
    let mut b = e.reset(&[1, 2, 3]).unwrap();
    let mut finished = 0;
    let mut restarts = 0;
    while finished < 6 {
        b = e.step(&random_valid(&b, 4)).unwrap();
        let done: Vec<usize> = e.outcomes().into_iter().map(|o| o.episode).collect();
        finished += done.len();
        if !done.is_empty() && restarts < 3 {
            let seeds: Vec<u64> = done.iter().map(|i| 100 + *i as u64).collect();
            b = e.reset_episodes(&done, &seeds).unwrap();
            restarts += done.len();
        }
        if b.rows == 0 {
            break;
        }
    }
    assert!(restarts >= 3);
    assert!(matches!(
        e.reset_episodes(&[0, 0], &[1, 2]),
        Err(BatchError::Invalid(_))
    ));
    assert!(matches!(
        e.reset_episodes(&[3], &[1]),
        Err(BatchError::Invalid(_))
    ));
}

#[test]
fn decision_labels_follow_the_ledger() {
    let mut e = env(split24(30, "greedy_pull"), 1, none(), 1);
    e.reset(&[0]).unwrap();
    let o = &e.outcomes()[0];
    // Greedy pull at W = 30 delivers all 24 cohort jobs; power is unconstrained.
    assert_eq!(o.split_delivered, 24);
    assert_eq!(o.decision_outcomes.len() as u64, o.decisions);
    let jobs: BTreeSet<u64> = o
        .decision_outcomes
        .iter()
        .filter(|d| d.qualifying)
        .map(|d| d.job.0)
        .collect();
    assert_eq!(jobs.len(), 24);
    assert!(o
        .decision_outcomes
        .iter()
        .all(|d| !d.executor_crossed_reserve));
    let peers: BTreeSet<AssetId> = o.decision_outcomes.iter().map(|d| d.executor).collect();
    assert!(peers.contains(&AssetId(999)) && peers.contains(&AssetId(1)));
}

#[test]
fn manifest_errors_are_reported() {
    assert!(load_manifest("/no/such/manifest.toml", &[] as &[String]).is_err());
    let l = split24(30, "greedy_pull");
    let bad = Controlled::Roles(["Z".to_string()].into_iter().collect());
    assert!(matches!(
        BatchEnv::new(l.clone(), 1, bad, 1),
        Err(BatchError::Invalid(_))
    ));
    assert!(matches!(
        BatchEnv::new(l, 0, Controlled::All, 1),
        Err(BatchError::Invalid(_))
    ));
    let text = std::fs::read_to_string(split24_path()).unwrap().replace(
        "../experiments/fleet/mixed.toml",
        split24_path()
            .parent()
            .unwrap()
            .join("../experiments/fleet/mixed.toml")
            .to_str()
            .unwrap(),
    );
    assert!(load_manifest(&text, &["policy.default=oracle"]).is_ok());
    let l = load_manifest(&text, &["policy.default=oracle"]).unwrap();
    assert!(matches!(
        BatchEnv::new(l, 1, none(), 1),
        Err(BatchError::Invalid(_))
    ));
}

/// A node throttled to zero (compute scale 0) once aborted the engine while its record was built
/// ("time overflow"), and the batch could only isolate the slot. The estimator is now total: every
/// slot runs to its end, and the paused node's rows say `service` is unbounded.
#[test]
fn a_node_throttled_to_zero_runs_to_the_end_in_every_slot() {
    let mut l = split24(30, "greedy_pull");
    for (at, node) in [(1, 42), (1, 999), (60, 1)] {
        l.scenario.private.faults.push(FaultSpec {
            at: oal_contract::Time::secs(at),
            node: AssetId(node),
            effect: FaultEffect::Throttle { ppm: 0 },
        });
    }
    let names = oal_batch::feature_names();
    let col = |c: &str| names[0].1.iter().position(|n| n == c).unwrap();
    let (throttle, bounded) = (col("throttle"), col("service_bounded"));
    let w = oal_batch::layout::SELF_LEN;
    let mut e = env(l, 4, Controlled::All, 2);
    let mut b = e.reset(&[1, 2, 3, 4]).unwrap();
    let mut paused_rows = 0;
    while b.rows > 0 {
        for i in 0..b.rows {
            let row = &b.self_job[i * w..(i + 1) * w];
            if row[throttle] == 0.0 && row[bounded] == 0.0 {
                paused_rows += 1;
            }
        }
        b = e.step(&random_valid(&b, 3)).expect("no slot fails");
    }
    assert!(paused_rows > 0, "some decision saw its own node paused");
    let out = e.outcomes();
    assert_eq!(out.len(), 4, "every slot ends with an outcome");
    assert!(out.iter().all(|o| o.hard_violations == 0));
}
