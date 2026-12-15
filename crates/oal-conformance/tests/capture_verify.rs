//! What `oal trace verify` binds: the chain covers `events.jsonl`, and every other file of the
//! trace is checked against it. Each test edits one file of a genuine trace the way a bad merge,
//! a corrupted copy or a hand edit would, without touching the chain, and requires verification
//! to fail. The trace is job 42 with the late reply, under the deadline rule (`lost-receipt.md`).

use oal_core::{Capture, Engine, RecordKind};
use oal_eval::trace::{self, gzip, Recorder, Trace, TraceMeta};
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn job42(hidden: &str, policy: &str) -> Trace {
    let loaded = oal_scenario::load(
        &oal_scenario::scenarios_dir().join("job42.toml"),
        &[format!("hidden={hidden}")],
    )
    .unwrap();
    let mut e = Engine::new(&loaded.scenario, 0, Capture::Off).unwrap();
    let r = Recorder::attach(&mut e, Capture::Full).unwrap();
    e.run(|_| oal_policy::by_name(policy).unwrap()).unwrap();
    r.finish(&e, &TraceMeta::default()).unwrap()
}

/// Edits a decision line through its JSON form, as a hand edit of the file would.
fn edit(x: &trace::DecisionLine, f: impl FnOnce(&mut serde_json::Value)) -> trace::DecisionLine {
    let mut v = serde_json::to_value(x).unwrap();
    f(&mut v);
    serde_json::from_value(v).unwrap()
}

fn rehash(d: &mut trace::DecisionLine) {
    d.record_blake3 = blake3::hash(&oal_contract::canonical_bytes(&d.record))
        .to_hex()
        .to_string();
}

/// Verification fails, and one problem mentions `what`.
fn rejects(t: &Trace, what: &str) {
    let v = trace::verify(t);
    assert!(!v.ok(), "verified although {what}");
    assert!(
        v.problems.iter().any(|p| p.contains(what)),
        "no problem mentions `{what}`: {:?}",
        v.problems
    );
    // The chain itself is untouched by every edit here.
    assert_eq!(v.chain_head.to_string(), t.header.chain_head);
}

/// The decision the late reply turns on: E's, raised when the E-F window opens at minute 25.
fn minute_25(t: &Trace) -> usize {
    let e = t.asset_of("E").unwrap();
    t.decisions
        .iter()
        .position(|d| d.key.node == e && d.raised.0 == 25 * 60_000_000)
        .expect("E decides at minute 25")
}

#[test]
fn a_genuine_trace_verifies_with_every_cross_check() {
    for hidden in ["receipt", "lost", "late"] {
        for policy in ["trust", "query_deadline"] {
            let t = job42(hidden, policy);
            let v = trace::verify(&t);
            assert!(v.ok(), "{hidden} {policy}: {:?}", v.problems);
            assert_eq!(v.folded, t.decisions.len() as u64);
            assert!(!v.partial && !t.header.partial);
            let dir = tmp("verify-genuine");
            t.write_dir(&dir).unwrap();
            assert!(trace::verify_dir(&dir).unwrap().ok());
        }
    }
}

#[test]
fn verify_rebuilds_decision_records_from_observations_and_provision() {
    let t = job42("late", "query_deadline");
    let i = minute_25(&t);
    // The key evidence at minute 25: D's attempt is unknown with a query pending. Claim it
    // confirmed and rewrite the hash beside it, so the line is self-consistent.
    let mut bad = t.clone();
    let d = &mut bad.decisions[i];
    let at = d.record.attempts.len() - 1;
    *d = edit(&*d, |v| {
        v["record"]["attempts"][at]["state"] = "confirmed".into();
        v["record"]["attempts"][at]["query_pending"] = false.into();
    });
    rehash(d);
    rejects(&bad, "does not rebuild");

    // Every advertisement E heard now claims seven spare slots.
    let mut bad = t.clone();
    let mut n = 0;
    for o in &mut bad.observations {
        if let oal_core::knowledge::Obs::Advert { advert, .. } = &mut o.obs {
            advert.spare_slots = 7;
            n += 1;
        }
    }
    assert!(n > 0);
    rejects(&bad, "does not rebuild");

    // An observation with no change behind it that its node observed.
    let mut bad = t.clone();
    let k = bad.observations.len() / 2;
    bad.observations[k].at.0 += 1;
    rejects(&bad, "has no record it observed");
}

#[test]
fn verify_checks_the_response_status_reason_and_delay_against_the_outcome() {
    let t = job42("late", "query_deadline");
    let i = minute_25(&t);
    assert_eq!(t.decisions[i].status, trace::DecisionStatus::Applied);

    let mut bad = t.clone();
    bad.decisions[i] = edit(&bad.decisions[i], |v| {
        v["status"] = "fallback".into();
        v["reason"] = "timed_out".into();
    });
    rejects(&bad, "disagrees with the outcome");

    let mut bad = t.clone();
    bad.decisions[i].choice = Some(oal_contract::Choice::abstain());
    rejects(&bad, "chosen is not the menu entry");

    let mut bad = t.clone();
    bad.decisions[i].choice = Some(oal_contract::Choice::abstain());
    bad.decisions[i].chosen = None;
    rejects(&bad, "response, menu and outcome do not agree");

    let mut bad = t.clone();
    bad.decisions[i].delay = oal_contract::Dur::secs(99);
    rejects(&bad, "delay is not applied_at minus raised");

    // A decision line dropped, with the header recounted.
    let mut bad = t.clone();
    bad.decisions.remove(i);
    bad.header.decisions -= 1;
    rejects(&bad, "has no line in decisions.jsonl");
}

#[test]
fn verify_ties_jobs_topology_and_provisioned_forecasts_to_the_chain() {
    let t = job42("late", "query_deadline");
    // Job 42's deadline moved later: what nodes learned of the job no longer matches.
    let mut bad = t.clone();
    let j = bad.jobs.iter().position(|j| j.id == 42).unwrap();
    bad.jobs[j].deadline_us = 9_999_000_000;
    rejects(&bad, "does not match jobs.json");
    // Moved earlier than its credit: ground's on-time verdict disagrees too.
    let mut bad = t.clone();
    bad.jobs[j].deadline_us = 60_000_000;
    rejects(&bad, "disagrees with its deadline");

    // A window of the E-F link moved.
    let mut bad = t.clone();
    let topo = bad.topology.as_mut().unwrap();
    let (e, f) = (t.asset_of("E").unwrap(), t.asset_of("F").unwrap());
    let l = topo
        .links
        .iter()
        .position(|l| (l.a, l.b) == (e, f) || (l.a, l.b) == (f, e))
        .unwrap();
    topo.links[l].windows[0] = [600_000_000, 630_000_000];
    rejects(&bad, "does not match topology.json");

    // E's provisioned forecasts all open at minute 10.
    let mut bad = t.clone();
    let p = bad.provision.iter().position(|p| p.node == e).unwrap();
    assert!(!bad.provision[p].knowledge.forecasts.is_empty());
    for f in &mut bad.provision[p].knowledge.forecasts {
        f.opens = oal_contract::Time::secs(600);
    }
    let v = trace::verify(&bad);
    assert!(v
        .problems
        .iter()
        .any(|p| p.contains("topology.json does not list")));
}

#[test]
fn a_truncated_trace_fails_unless_its_header_says_partial() {
    let t = job42("late", "query_deadline");
    assert_eq!(t.events.last().unwrap().kind, RecordKind::EpisodeEnd);
    let mut cut = t.clone();
    let keep = cut.events.len() - 100;
    cut.events.truncate(keep);
    cut.decisions
        .retain(|d| d.applied_record.is_some_and(|s| (s as usize) < keep));
    cut.observations.retain(|o| (o.after as usize) <= keep);
    cut.header.records = cut.events.len() as u64;
    cut.header.decisions = cut.decisions.len() as u64;
    cut.header.observations = cut.observations.len() as u64;
    cut.header.chain_head = trace::verify(&cut).chain_head.to_string();
    let v = trace::verify(&cut);
    assert!(v
        .problems
        .iter()
        .any(|p| p.contains("not episode_end") && p.contains("partial")));
    assert_eq!(v.problems.len(), 1, "{:?}", v.problems);
    // Marked partial, the same records verify and say so.
    cut.header.partial = true;
    let v = trace::verify(&cut);
    assert!(v.ok() && v.partial, "{:?}", v.problems);
    // A complete trace marked partial does not.
    let mut wrong = t.clone();
    wrong.header.partial = true;
    rejects(&wrong, "partial");
    // The credit count of episode_end is checked.
    let mut bad = t.clone();
    bad.events.last_mut().unwrap().bytes += 1;
    bad.header.chain_head = trace::verify(&bad).chain_head.to_string();
    rejects(&bad, "credited jobs");
}

#[test]
fn an_export_taken_before_the_end_is_marked_partial() {
    let loaded = oal_scenario::load(
        &oal_scenario::scenarios_dir().join("job42.toml"),
        &["hidden=late"],
    )
    .unwrap();
    let mut e = Engine::new(&loaded.scenario, 0, Capture::Off).unwrap();
    let r = Recorder::attach(&mut e, Capture::Full).unwrap();
    // Run to the first barrier only.
    let _ = e.advance().unwrap();
    let t = r.finish(&e, &TraceMeta::default()).unwrap();
    assert!(t.header.partial);
    let dir = tmp("verify-partial");
    t.write_dir(&dir).unwrap();
    let text = std::fs::read_to_string(dir.join("header.json")).unwrap();
    assert!(text.contains("\"partial\": true"));
    // A complete export does not carry the flag at all.
    let full = job42("late", "query_deadline");
    full.write_dir(&dir).unwrap();
    let text = std::fs::read_to_string(dir.join("header.json")).unwrap();
    assert!(!text.contains("partial"));
}

#[test]
fn a_malformed_bundle_is_an_error_not_a_panic() {
    let t = job42("receipt", "trust");
    let dir = tmp("verify-bundle");
    t.write_dir(&dir).unwrap();
    let js = trace::bundle_js(&dir, "b").unwrap();
    let bundled = tmp("verify-bad-bundle");
    std::fs::create_dir_all(&bundled).unwrap();
    std::fs::write(bundled.join("trace.js"), &js).unwrap();
    assert!(trace::verify_dir(&bundled).unwrap().ok());
    // `====` once made the decoder slice with a wrapped length and abort the process.
    for bad in ["====", "A===", "TQ==TQ=="] {
        let header = gzip::base64(&gzip::gzip(
            &std::fs::read(dir.join("header.json")).unwrap(),
        ));
        std::fs::write(bundled.join("trace.js"), js.replacen(&header, bad, 1)).unwrap();
        let r = std::panic::catch_unwind(|| trace::verify_dir(&bundled));
        assert!(matches!(r, Ok(Err(_))), "{bad}: not a clean error");
    }
}

/// Every cross-check holds on genuine traces of every family and regime, not only job 42: the
/// checks describe the engine, they are not tuned to one scenario.
#[test]
fn every_family_trace_verifies() {
    use oal_scenario::families::{families_dir, Family};
    let mut n = 0;
    for f in Family::load_dir(&families_dir()).unwrap() {
        for r in &f.regimes {
            let Ok(ep) = f.episode(&r.label, 1) else {
                continue;
            };
            for policy in ["greedy_pull", "earliest_delivery"] {
                let mut e = Engine::new(&ep.loaded.scenario, 1, Capture::Off).unwrap();
                let rec = Recorder::attach(&mut e, Capture::Full).unwrap();
                e.run(|_| oal_policy::by_name(policy).unwrap()).unwrap();
                let t = rec.finish(&e, &TraceMeta::default()).unwrap();
                let v = trace::verify(&t);
                assert!(v.ok(), "{} {} {policy}: {:?}", f.name, r.label, v.problems);
                n += 1;
            }
        }
    }
    assert!(n >= 20, "{n} family traces");
}

/// The ground perspective starts from what the operator held before the episode (review finding
/// trace-ground-perspective-wrong-content): job 42 provisions G with E's report sampled ten
/// minutes before the start, and the export carries it, with the staleness threshold, on G's
/// provision line only. The kernel builds this book at the first advance, after the recorder has
/// attached; the export must not depend on that order.
#[test]
fn the_export_carries_the_operators_provisioned_reports() {
    let t = job42("late", "trust");
    let (e, g) = (t.asset_of("E").unwrap(), t.asset_of("G").unwrap());
    for p in &t.provision {
        assert_eq!(p.operator.is_some(), p.node == g, "{:?}", p.node);
    }
    let op = t
        .provision
        .iter()
        .find_map(|p| p.operator.as_ref())
        .unwrap();
    assert_eq!(op.stale_after.0, 3_600_000_000);
    assert_eq!(op.reports.len(), 1);
    let r = &op.reports[0];
    assert_eq!(r.node, e);
    assert_eq!(r.sampled.0, -600_000_000);
    assert_eq!(r.config_gen, 17);
    // A scenario without operations provisions no book.
    let loaded = oal_scenario::load(
        &oal_scenario::scenarios_dir().join("split24.toml"),
        &[] as &[String],
    )
    .unwrap();
    let mut eng = Engine::new(&loaded.scenario, 0, Capture::Off).unwrap();
    let rec = Recorder::attach(&mut eng, Capture::Records).unwrap();
    eng.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    let s = rec.finish(&eng, &TraceMeta::default()).unwrap();
    assert!(s.provision.iter().all(|p| p.operator.is_none()));
}
