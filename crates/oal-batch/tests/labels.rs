//! The per-decision labels agree with the episode score they are derived beside.

use oal_conformance::{run, split24_with};
use oal_eval::labels::{decision_labels, qualifying_jobs, reserve_crossed};
use oal_eval::summarize;
use std::collections::BTreeSet;

#[test]
fn qualifying_jobs_match_the_split_score() {
    for w in [0i64, 5, 12, 22, 30] {
        for p in ["local_only", "static_split", "greedy_pull"] {
            for open in [600, 0] {
                let e = run(&split24_with(w, 95, open), p);
                let s = summarize(&e);
                assert_eq!(
                    qualifying_jobs(&e).len(),
                    s.split_delivered,
                    "{p} W={w} open={open}"
                );
            }
        }
    }
}

#[test]
fn every_decision_is_labelled_once() {
    let e = run(&split24_with(30, 95, 600), "static_split");
    let labels = decision_labels(&e);
    assert_eq!(labels.len() as u64, e.stats().decisions);
    let keys: BTreeSet<_> = labels.iter().map(|d| (d.node, d.seq)).collect();
    assert_eq!(keys.len(), labels.len());
    assert!(
        reserve_crossed(&e).is_empty(),
        "power is unconstrained in split24"
    );
}
