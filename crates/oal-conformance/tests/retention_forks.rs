//! Ledger retention and fork equivalence.
//!
//! - A run that keeps only the digest (plus the kinds the engine reads back) has the same
//!   digest, statistics, custody census and credits as one that keeps every record, and a fold
//!   registered on either sees exactly the records the full ledger holds.
//! - A fork taken at a pseudo-random barrier, by `clone` or by snapshot and restore, ends with
//!   the same digest and the same records as the run it was taken from, and so does a fork of a
//!   fork.

use oal_contract::{AssetId, Policy};
use oal_core::{
    Boundary, Capture, Engine, Fold, Record, RecordKind, Retention, Scenario, KERNEL_KINDS,
};
use oal_scenario::Loaded;
use std::any::Any;
use std::collections::BTreeMap;

/// Scenarios with different machinery: the split fixture, operations (job 42), power and
/// thermal (eclipse), and geometric contacts.
const SCENARIOS: [&str; 5] = [
    "split24.toml",
    "job42.toml",
    "eclipse-reserve.toml",
    "eclipse-thermal.toml",
    "geo-shell24-split.toml",
];

fn load(name: &str) -> Loaded {
    let sets: &[&str] = &[];
    oal_scenario::load(&oal_scenario::scenarios_dir().join(name), sets).expect("scenario loads")
}

/// The manifest's rule policy for each node, made fresh (rule policies keep no memory).
fn rule(loaded: &Loaded, e: &Engine, node: AssetId) -> Box<dyn Policy> {
    let info = e.node_info(node).expect("known node");
    oal_policy::by_name(loaded.policy.for_role(&info.role)).expect("known policy")
}

fn answer(loaded: &Loaded, e: &mut Engine) {
    let out: Vec<_> = e
        .pending()
        .iter()
        .map(|r| (r.key, rule(loaded, e, r.key.node).decide(&r.record)))
        .collect();
    e.submit(&out).expect("responses accepted");
}

/// Answers pending requests, then advances to the next barrier with requests. False at the end.
fn step(loaded: &Loaded, e: &mut Engine) -> bool {
    if !e.pending().is_empty() {
        answer(loaded, e);
    }
    matches!(e.advance().expect("advance"), Boundary::Decisions(_))
}

fn finish(loaded: &Loaded, e: &mut Engine) {
    while step(loaded, e) {}
}

fn engine(sc: &Scenario, seed: u64) -> Engine {
    Engine::new(sc, seed, Capture::Off).expect("valid scenario")
}

/// Counts records by kind and sums their bytes.
#[derive(Clone, Default, PartialEq, Debug)]
struct Tally {
    kinds: BTreeMap<RecordKind, (u64, u64)>,
    last_seq: Option<u64>,
}

impl Fold for Tally {
    fn record(&mut self, r: &Record) {
        let e = self.kinds.entry(r.kind).or_default();
        e.0 += 1;
        e.1 += r.bytes;
        assert_eq!(
            r.seq,
            self.last_seq.map_or(0, |s| s + 1),
            "in sequence order"
        );
        self.last_seq = Some(r.seq);
    }
    fn clone_box(&self) -> Box<dyn Fold> {
        Box::new(self.clone())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn tally(records: oal_core::Records<'_>) -> Tally {
    let mut t = Tally::default();
    for r in records {
        t.record(r);
    }
    t
}

#[test]
fn digest_only_retention_changes_nothing_but_what_is_stored() {
    for name in SCENARIOS {
        let loaded = load(name);
        for seed in [0, 7] {
            let mut full = engine(&loaded.scenario, seed);
            let fi = full.add_fold(Box::new(Tally::default()));
            finish(&loaded, &mut full);
            let kept = [RecordKind::DecisionApplied];
            for retention in [Retention::digest_only(), Retention::Kinds(kept.into())] {
                let mut slim = engine(&loaded.scenario, seed);
                slim.set_retention(retention.clone());
                let si = slim.add_fold(Box::new(Tally::default()));
                finish(&loaded, &mut slim);
                let ctx = format!("{name} seed {seed} {retention:?}");
                assert_eq!(slim.digest(), full.digest(), "{ctx}");
                assert_eq!(slim.stats(), full.stats(), "{ctx}");
                assert_eq!(
                    slim.ledger().appended(),
                    full.ledger().len() as u64,
                    "{ctx}"
                );
                // The folds saw every record, and exactly what the full ledger holds.
                let whole = tally(full.ledger().records());
                assert_eq!(full.fold::<Tally>(fi), Some(&whole), "{ctx}");
                assert_eq!(slim.fold::<Tally>(si), Some(&whole), "{ctx}");
                // What is stored is the full ledger filtered by the retention.
                let expect: Vec<Record> = full
                    .ledger()
                    .records()
                    .iter()
                    .filter(|r| {
                        KERNEL_KINDS.contains(&r.kind)
                            || matches!(&retention, Retention::Kinds(k) if k.contains(&r.kind))
                    })
                    .cloned()
                    .collect();
                assert_eq!(slim.ledger().records(), expect, "{ctx}");
                for r in &expect {
                    assert_eq!(slim.ledger().get(r.seq), Some(r), "{ctx}");
                }
                // What the engine reads back from its own ledger is unchanged.
                assert_eq!(slim.custody(), full.custody(), "{ctx}");
                assert_eq!(slim.check_invariants(), full.check_invariants(), "{ctx}");
                assert_eq!(
                    slim.credits().collect::<Vec<_>>(),
                    full.credits().collect::<Vec<_>>(),
                    "{ctx}"
                );
                assert!(slim.ledger().verify(), "{ctx}");
            }
        }
    }
}

/// A keyed xorshift: the same barriers on every run.
fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

#[test]
fn forks_at_random_barriers_end_where_the_run_ends() {
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    for name in SCENARIOS {
        let loaded = load(name);
        for seed in [0, 7] {
            let mut whole = engine(&loaded.scenario, seed);
            let mut barriers = 0u64;
            while step(&loaded, &mut whole) {
                barriers += 1;
            }
            if barriers == 0 {
                continue;
            }
            for _ in 0..3 {
                let at = 1 + xorshift(&mut x) % barriers;
                let mut e = engine(&loaded.scenario, seed);
                for _ in 0..at {
                    assert!(step(&loaded, &mut e));
                }
                let mark = e.ledger().len();
                let mut cloned = e.clone();
                let mut restored = Engine::restore(&e.snapshot()).expect("restore");
                assert_eq!(restored.snapshot(), e.snapshot());
                // A fork of a fork, a few barriers on.
                let mut grandchild = None;
                for (i, f) in [&mut e, &mut cloned, &mut restored].into_iter().enumerate() {
                    let later = xorshift(&mut x) % 4;
                    let mut n = 0;
                    loop {
                        if i == 2 && n == later && grandchild.is_none() {
                            grandchild = Some(Engine::restore(&f.clone().snapshot()).unwrap());
                        }
                        if !step(&loaded, f) {
                            break;
                        }
                        n += 1;
                    }
                }
                let ctx = format!("{name} seed {seed} barrier {at}/{barriers}");
                let mut grandchild = grandchild.unwrap_or_else(|| restored.clone());
                finish(&loaded, &mut grandchild);
                for (label, f) in [
                    ("clone", &cloned),
                    ("restore", &restored),
                    ("fork of fork", &grandchild),
                ] {
                    assert_eq!(f.digest(), whole.digest(), "{ctx} {label}");
                    assert_eq!(f.stats(), whole.stats(), "{ctx} {label}");
                    assert_eq!(
                        f.ledger().records(),
                        whole.ledger().records(),
                        "{ctx} {label}"
                    );
                    assert!(f.ledger().verify(), "{ctx} {label}");
                }
                assert_eq!(e.digest(), whole.digest(), "{ctx}");
                assert_eq!(
                    e.ledger().records().slice(..mark),
                    whole.ledger().records().slice(..mark)
                );
            }
        }
    }
}
