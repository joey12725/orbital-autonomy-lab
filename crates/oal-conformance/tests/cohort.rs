//! The split cohort J: the scorer, the offline bound and the cut boundary agree.
//!
//! J holds the jobs on the island at the cut start without a finished result, plus the jobs
//! released on the island during the cut, the half-open interval `(cut_start, cut_end)`
//! (docs/network-split.md, "How to score it"). A job released at the instant the cut ends is
//! released after isolation: no attempt of positive length can start and finish inside it.

use oal_contract::Dur;
use oal_core::{Capture, Engine, JobId, Scenario};
use oal_eval::{feasibility_bound, frozen_cohort, run_observed, summarize};
use oal_policy::Spec;
use oal_scenario::families::{families_dir, seeds, Family, Split};

fn family(sub: &str, name: &str) -> Family {
    Family::load_dir(&families_dir().join(sub))
        .unwrap()
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("family {name}"))
}

fn cohort_of(sc: &Scenario, seed: u64) -> Vec<JobId> {
    let spec = Spec::parse("earliest_delivery").unwrap();
    let mut e = Engine::new(sc, seed, Capture::Off).expect("engine builds");
    run_observed(&mut e, |_| spec.build()).expect("episode runs");
    let j = frozen_cohort(&e);
    assert_eq!(summarize(&e).cohort, j);
    j
}

#[test]
fn a_job_released_at_the_cut_end_is_outside_the_cohort_and_one_microsecond_before_is_inside() {
    let f = family("prereg-a", "prereg_a1");
    let seed = 10_000;
    let ep = f.episode("c02_ample", seed).unwrap();
    let mut sc = ep.loaded.scenario.clone();
    let s = sc.scoring.clone();
    assert_eq!(s.cut_start.0, 0);
    let base = sc
        .jobs
        .iter()
        .find(|j| s.island.contains(&j.holder))
        .expect("an island job")
        .clone();
    let next = sc.jobs.iter().map(|j| j.id.0).max().unwrap() + 1;
    let before = feasibility_bound(&sc).unwrap();
    let base_cohort = cohort_of(&sc, seed);
    assert_eq!(before.cohort_jobs, base_cohort.len());

    let offsets = [-1i64, 0, 1];
    for (k, d) in offsets.iter().enumerate() {
        let mut j = base.clone();
        j.id = JobId(next + k as u64);
        j.release = s.cut_end + Dur(*d);
        j.deadline = j.deadline.max(j.release + Dur::secs(600));
        sc.jobs.push(j);
    }
    let cohort = cohort_of(&sc, seed);
    let added: Vec<i64> = offsets
        .iter()
        .enumerate()
        .filter(|(k, _)| cohort.contains(&JobId(next + *k as u64)))
        .map(|(_, d)| *d)
        .collect();
    assert_eq!(
        added,
        vec![-1],
        "released at cut_end + d µs, in J for d in {added:?}"
    );
    assert_eq!(cohort.len(), base_cohort.len() + 1);
    let after = feasibility_bound(&sc).unwrap();
    assert_eq!(after.cohort_jobs, cohort.len());
    assert_eq!(after.cohort_value, before.cohort_value + base.value as u64);
}

#[test]
fn the_bound_and_the_scorer_freeze_the_same_cohort_in_every_family() {
    let mut units = Vec::new();
    for (sub, split, seed_list) in [
        ("", Some(Split::Dev), Vec::new()),
        ("prereg-a", None, vec![10_000u64, 10_001]),
    ] {
        for f in Family::load_dir(&families_dir().join(sub)).unwrap() {
            let list = match split {
                Some(s) => seeds(s, 2),
                None => seed_list.clone(),
            };
            for r in &f.regimes {
                for &seed in &list {
                    units.push((f.clone(), r.label.clone(), seed));
                }
            }
        }
    }
    let mut checked = 0;
    for (f, regime, seed) in &units {
        let Ok(ep) = f.episode(regime, *seed) else {
            continue;
        };
        let sc = &ep.loaded.scenario;
        let b = feasibility_bound(sc).unwrap_or_else(|e| panic!("{}/{regime}: {e}", f.name));
        let j = cohort_of(sc, *seed);
        let value: u64 = j
            .iter()
            .map(|id| sc.jobs.iter().find(|x| x.id == *id).unwrap().value as u64)
            .sum();
        assert_eq!(
            (b.cohort_jobs, b.cohort_value),
            (j.len(), value),
            "{}/{regime}/{seed}",
            f.name
        );
        checked += 1;
    }
    assert!(checked > 50, "{checked}");
}

#[test]
fn the_bound_refuses_a_cut_that_does_not_start_at_the_epoch() {
    let f = family("prereg-a", "prereg_a1");
    let ep = f.episode("c02_ample", 10_000).unwrap();
    let mut sc = ep.loaded.scenario.clone();
    sc.scoring.cut_start = sc.scoring.cut_start + Dur::secs(1);
    assert!(feasibility_bound(&sc).unwrap_err().contains("epoch"));
    let mut sc = ep.loaded.scenario.clone();
    sc.jobs[0].release = sc.jobs[0].release - Dur::secs(1) - Dur(sc.jobs[0].release.0);
    assert!(feasibility_bound(&sc)
        .unwrap_err()
        .contains("at or after the epoch"));
}
