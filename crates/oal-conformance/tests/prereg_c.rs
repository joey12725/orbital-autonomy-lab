//! Experiment C's controlled stale-advert world (docs/preregistration.md, section 4) on the
//! engine: the construction of `oal_scenario::judgment_gen` does what its documentation says,
//! the age intervention leaves the focal decision's other inputs alone, and the information
//! treatments of `oal_policy::ablation` remove what they promise on real engine records.

use oal_contract::{to_json, to_tensors, Action, AssetId, Choice, LocalRecord, Time, Trigger};
use oal_core::ledger::{RecordKind, Subject};
use oal_core::{Boundary, Capture, Engine, JobId};
use oal_policy::ablation::project;
use oal_scenario::judgment_gen::{self, generate, Cell, JudgmentEpisode, JudgmentFamily, FOCAL_ID};
use std::collections::BTreeMap;

fn fam() -> JudgmentFamily {
    JudgmentFamily::prereg().expect("the Experiment C family parses")
}

fn rstar(r: &LocalRecord) -> Choice {
    oal_policy::by_name(judgment_gen::RSTAR).unwrap().decide(r)
}

/// One `R*` for the whole construction: the generated manifests' default policy, the
/// continuations (`oal-judgment` takes `judgment_gen::RSTAR`) and the base `R*age` extends.
/// `oal-judgment --rstar` and `c_judgment` refuse a frozen `rstar` other than this one.
#[test]
fn the_construction_has_one_rstar_and_rstar_age_extends_it() {
    assert_eq!(judgment_gen::RSTAR, oal_policy::age::BASE);
    assert!(oal_policy::by_name(judgment_gen::RSTAR).is_some());
    let f = fam();
    for c in f.cells() {
        let ep = generate(&f, 300_001, c).unwrap();
        let want = format!("default = \"{}\"", judgment_gen::RSTAR);
        assert!(ep.text.contains(&want), "{}: {}", c.label(), ep.text);
    }
}

/// The engine at E's focal decision, the focal record and the role of each peer alias.
struct Focal {
    engine: Engine,
    key: oal_contract::DecisionKey,
    record: LocalRecord,
    others: Vec<oal_contract::DecisionRequest>,
    roles: BTreeMap<u8, String>,
}

fn focal(ep: &JudgmentEpisode) -> Focal {
    let e_asset = AssetId(ep.plan.assets["E"]);
    let t = Time(ep.plan.decision_us);
    let mut e = Engine::new(&ep.loaded.scenario, ep.plan.parent, Capture::Off).unwrap();
    loop {
        let Boundary::Decisions(reqs) = e.advance().unwrap() else {
            panic!("{}: no focal decision", ep.plan.cell)
        };
        if let Some(i) = reqs
            .iter()
            .position(|r| r.key.node == e_asset && r.record.now >= t)
        {
            let r = &reqs[i];
            let roles = e
                .knowledge(e_asset)
                .unwrap()
                .peers
                .iter()
                .enumerate()
                .map(|(al, p)| {
                    let role = ep
                        .plan
                        .assets
                        .iter()
                        .find(|(_, a)| **a == p.asset.0)
                        .map(|(k, _)| k.clone())
                        .unwrap();
                    (al as u8, role)
                })
                .collect();
            let others = reqs
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, r)| r.clone())
                .collect();
            return Focal {
                key: r.key,
                record: r.record.clone(),
                others,
                roles,
                engine: e,
            };
        }
        let out: Vec<_> = reqs.iter().map(|r| (r.key, rstar(&r.record))).collect();
        e.submit(&out).unwrap();
    }
}

fn cells_of(fam: &JudgmentFamily, parent: u64) -> BTreeMap<Cell, JudgmentEpisode> {
    fam.cells()
        .into_iter()
        .map(|c| (c, generate(fam, parent, c).expect("generates")))
        .collect()
}

fn peer_role<'a>(f: &'a Focal, role: &str) -> &'a oal_contract::PeerView {
    f.record
        .peers
        .iter()
        .find(|p| f.roles[&p.alias.0] == role)
        .unwrap_or_else(|| panic!("E's record has no peer {role}"))
}

fn menu(f: &Focal) -> Vec<String> {
    f.record
        .candidates
        .iter()
        .map(|c| match c.action {
            Action::Offer { peer, duplicate } => format!("offer{duplicate}:{}", f.roles[&peer.0]),
            a => a.name().to_string(),
        })
        .collect()
}

const PARENTS: [u64; 4] = [300_000, 300_011, 300_042, 300_127];

#[test]
fn the_focal_decision_is_a_release_at_t_with_a_four_way_menu_and_a_valid_f_advert() {
    let f = fam();
    for p in PARENTS {
        for (c, ep) in cells_of(&f, p) {
            let x = focal(&ep);
            assert_eq!(x.record.trigger, Trigger::Release, "{}", c.label());
            assert_eq!(x.record.now, Time(ep.plan.decision_us));
            assert_eq!(x.record.job.value, ep.plan.focal_value);
            let m = menu(&x);
            for want in ["run_local", "offerfalse:D", "offerfalse:F", "defer"] {
                assert!(m.iter().any(|s| s == want), "{}: {m:?}", c.label());
            }
            // The stale age must not remove a peer: F holds a valid advert at both ages.
            let fa = peer_role(&x, "F").advert.as_ref().expect("F advert");
            assert_eq!(fa.sampled, Time(ep.plan.f_sample_us), "{}", c.label());
            assert!(fa.received < x.record.now);
            assert!(fa.workers == 2);
            let da = peer_role(&x, "D").advert.as_ref().expect("D advert");
            assert_eq!(da.sampled, Time(ep.plan.decision_us - 2_000_000));
            // D's two loads run `d_wait + 2 s` (rounded up to the 60 us work quantum); the
            // first has run one decision delay at the sample.
            let d_wait = da.backlog.0 / 2 - (ep.plan.draws.d_wait_s + 2) * 1_000_000;
            assert!(d_wait.abs() <= 10_060, "{}: {d_wait}", c.label());
            assert_eq!(fa.backlog.0 / 2, ep.plan.f_advert_wait_us, "{}", c.label());
        }
    }
}

#[test]
fn the_focal_menu_and_the_advert_content_are_identical_across_ages() {
    let f = fam();
    let [young, old] = f.cells.ages_s;
    for p in PARENTS {
        let eps = cells_of(&f, p);
        for (c, ep) in &eps {
            if c.age_s != young {
                continue;
            }
            let twin = Cell { age_s: old, ..*c };
            let (a, b) = (focal(ep), focal(&eps[&twin]));
            assert_eq!(menu(&a), menu(&b), "{} menu", c.label());
            let ids = |f: &Focal| f.record.candidates.iter().map(|c| c.id).collect::<Vec<_>>();
            assert_eq!(ids(&a), ids(&b));
            let (fa, fb) = (
                peer_role(&a, "F").advert.clone().unwrap(),
                peer_role(&b, "F").advert.clone().unwrap(),
            );
            // Same content, different dates.
            assert_eq!(
                (
                    fa.workers,
                    fa.spare_slots,
                    fa.queue,
                    fa.reserved,
                    fa.backlog,
                    fa.service
                ),
                (
                    fb.workers,
                    fb.spare_slots,
                    fb.queue,
                    fb.reserved,
                    fb.backlog,
                    fb.service
                ),
                "{}",
                c.label()
            );
            assert_eq!(
                (fa.ground_eta, fa.ground_hops),
                (fb.ground_eta, fb.ground_hops)
            );
            assert_eq!(fb.sampled.0 - fa.sampled.0, -(old - young) * 1_000_000);
            assert_eq!(a.record.job, b.record.job);
            assert_eq!(a.record.own, b.record.own);
            assert_eq!(a.record.forecasts, b.record.forecasts);
            assert_eq!(peer_role(&a, "D"), peer_role(&b, "D"));
        }
    }
}

#[test]
fn the_exogenous_parts_other_than_f_scenery_are_identical_in_all_eight_cells() {
    let f = fam();
    for p in PARENTS {
        let eps: Vec<JudgmentEpisode> = cells_of(&f, p).into_values().collect();
        let base = &eps[0];
        let valued = |ep: &JudgmentEpisode| {
            ep.loaded
                .scenario
                .jobs
                .iter()
                .filter(|j| !ep.plan.scenery_jobs.contains(&j.id.0))
                .cloned()
                .collect::<Vec<_>>()
        };
        for ep in &eps {
            assert_eq!(
                ep.exo.schedule, base.exo.schedule,
                "links, windows, forecasts"
            );
            assert_eq!(ep.exo.faults, base.exo.faults, "hidden future disturbances");
            assert_eq!(
                ep.exo.capacity, base.exo.capacity,
                "rates, workers, service"
            );
            assert_eq!(valued(ep), valued(base), "the focal and background jobs");
            // Scenery jobs carry no value.
            for j in &ep.loaded.scenario.jobs {
                if ep.plan.scenery_jobs.contains(&j.id.0) {
                    assert_eq!(j.value, 0);
                }
            }
        }
    }
}

#[test]
fn es_record_does_not_depend_on_fs_actual_load() {
    let f = fam();
    for p in PARENTS {
        let eps = cells_of(&f, p);
        for (c, ep) in &eps {
            if c.actual_busy {
                continue;
            }
            let twin = Cell {
                actual_busy: true,
                ..*c
            };
            assert_eq!(
                to_json(&focal(ep).record),
                to_json(&focal(&eps[&twin]).record),
                "{}",
                c.label()
            );
        }
    }
}

#[test]
fn a_forbidden_age_change_cannot_alter_the_no_fresh_input_on_engine_records() {
    let f = fam();
    let [young, old] = f.cells.ages_s;
    for p in PARENTS {
        let eps = cells_of(&f, p);
        for (c, ep) in &eps {
            if c.age_s != young {
                continue;
            }
            let twin = Cell { age_s: old, ..*c };
            let (a, b) = (focal(ep).record, focal(&eps[&twin]).record);
            assert_ne!(to_json(&a), to_json(&b), "the full records differ in age");
            let (pa, pb) = (
                project(&a, "no_fresh").unwrap(),
                project(&b, "no_fresh").unwrap(),
            );
            assert_eq!(to_json(&pa), to_json(&pb), "{}", c.label());
            assert_eq!(to_tensors(&pa), to_tensors(&pb));
            // The ablated fallback sees the same input, so it cannot differ either.
            let spec = "edf_pull_age[b=2]+no_fresh";
            assert_eq!(
                oal_policy::by_name(spec).unwrap().decide(&a),
                oal_policy::by_name(spec).unwrap().decide(&b)
            );
        }
    }
}

#[test]
fn a_forbidden_advertised_load_change_cannot_alter_the_no_msgs_input_on_engine_records() {
    let f = fam();
    for p in PARENTS {
        let eps = cells_of(&f, p);
        for (c, ep) in &eps {
            if c.advert_busy {
                continue;
            }
            let twin = Cell {
                advert_busy: true,
                ..*c
            };
            let (a, b) = (focal(ep).record, focal(&eps[&twin]).record);
            assert_ne!(
                to_json(&a),
                to_json(&b),
                "the full records differ in content"
            );
            let (pa, pb) = (
                project(&a, "no_msgs").unwrap(),
                project(&b, "no_msgs").unwrap(),
            );
            assert_eq!(to_json(&pa), to_json(&pb), "{}", c.label());
            assert_eq!(to_tensors(&pa), to_tensors(&pb));
            let spec = "edf_pull_age[b=2]+no_msgs";
            assert_eq!(
                oal_policy::by_name(spec).unwrap().decide(&a),
                oal_policy::by_name(spec).unwrap().decide(&b)
            );
        }
    }
}

/// Runs the focal barrier to the end with `candidate` at the focal decision, R* elsewhere.
fn finish(x: &Focal, candidate: u8, salt: u64) -> Engine {
    let mut e = x.engine.clone();
    if salt != 0 {
        e.reseed_future(salt);
    }
    let mut out = vec![(x.key, Choice::pick(candidate))];
    out.extend(x.others.iter().map(|r| (r.key, rstar(&r.record))));
    e.submit(&out).unwrap();
    while let Boundary::Decisions(reqs) = e.advance().unwrap() {
        let out: Vec<_> = reqs.iter().map(|r| (r.key, rstar(&r.record))).collect();
        e.submit(&out).unwrap();
    }
    e
}

fn candidate(x: &Focal, want: &str) -> u8 {
    menu(x).iter().position(|m| m == want).unwrap() as u8
}

#[test]
fn fs_actual_wait_at_t_follows_the_cell() {
    let f = fam();
    for p in PARENTS {
        for (c, ep) in cells_of(&f, p) {
            let x = focal(&ep);
            let e = finish(&x, candidate(&x, "offerfalse:F"), 0);
            let f_asset = AssetId(ep.plan.assets["F"]);
            let focal_on_f = |kind: RecordKind| {
                e.ledger()
                    .records()
                    .iter()
                    .find(|r| {
                        r.kind == kind
                            && r.actor == Some(f_asset)
                            && matches!(r.subject, Subject::Attempt(a) if a.job == JobId(FOCAL_ID))
                    })
                    .map(|r| r.time.0)
            };
            let committed = focal_on_f(RecordKind::InputCommitted).expect("F commits the input");
            let started = focal_on_f(RecordKind::WorkStarted).unwrap_or(i64::MAX);
            let wait = started.saturating_sub(committed);
            if c.actual_busy {
                // The input waits for a worker: the 3 S top-up, or at age 90 the advertised
                // job on the second worker, which ends 100 us earlier, at T + 3 S.
                let free = ep.plan.decision_us + ep.plan.f_actual_wait_us;
                assert!(started >= free, "{}: started {started}", c.label());
            } else {
                assert_eq!(wait, 0, "{}: F has a free worker at T", c.label());
            }
        }
    }
}

#[test]
fn zero_penalty_is_edf_pull_and_a_positive_penalty_changes_a_stale_remote_choice() {
    let f = fam();
    let mut changed = 0;
    for p in 300_000u64..300_016 {
        for (c, ep) in cells_of(&f, p) {
            let x = focal(&ep);
            let r = &x.record;
            let zero = oal_policy::by_name("edf_pull_age[b=0]").unwrap().decide(r);
            assert_eq!(zero, rstar(r), "{}", c.label());
            let two = oal_policy::by_name("edf_pull_age[b=2]").unwrap().decide(r);
            if two != zero {
                assert_eq!(c.age_s, 90, "only a stale advert is penalized");
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "b = 2 changes some remote choice");
}

#[test]
fn the_salts_change_a_future_draw() {
    // The protocol's synthetic reseeding check: at least two salts change a future exogenous
    // draw. The draws are the input-receipt losses; a changed draw changes the ledger.
    let f = fam();
    let mut differing = 0;
    for p in 300_000u64..300_008 {
        let ep = generate(&f, p, Cell::parse("age2-adv_empty-act_empty").unwrap()).unwrap();
        let x = focal(&ep);
        let d = candidate(&x, "offerfalse:D");
        let digests: std::collections::BTreeSet<String> = (1..=4)
            .map(|s| finish(&x, d, s).digest().to_string())
            .collect();
        if digests.len() >= 2 {
            differing += 1;
        }
    }
    assert!(
        differing > 0,
        "some parent's continuations differ across salts"
    );
}

#[test]
fn deferring_for_a_moment_does_not_reveal_fs_actual_state() {
    // F's later adverts reach E only `f_later_advert_delay_s` after they are sent, so E's next
    // record after a deferral still carries the sampled advert.
    let f = fam();
    let delay = f.cells.f_later_advert_delay_s * 1_000_000;
    assert!(delay > 0);
    for p in PARENTS {
        for (c, ep) in cells_of(&f, p) {
            let x = focal(&ep);
            let mut e = x.engine.clone();
            let mut out = vec![(x.key, Choice::pick(candidate(&x, "defer")))];
            out.extend(x.others.iter().map(|r| (r.key, rstar(&r.record))));
            e.submit(&out).unwrap();
            let t = ep.plan.decision_us;
            let mut seen = 0;
            let mut offered_f = false;
            while let Boundary::Decisions(reqs) = e.advance().unwrap() {
                let out: Vec<_> = reqs.iter().map(|r| (r.key, rstar(&r.record))).collect();
                for (r, (_, ch)) in reqs.iter().zip(&out) {
                    if r.key.node != x.key.node || offered_f || r.record.now.0 >= t + delay {
                        continue;
                    }
                    // Until E acts on F (an offer, whose reply carries F's state), E's view of
                    // F is the sampled advert.
                    let fv = r
                        .record
                        .peers
                        .iter()
                        .find(|pv| x.roles[&pv.alias.0] == "F")
                        .and_then(|pv| pv.advert.as_ref())
                        .map(|a| a.sampled.0);
                    assert_eq!(
                        fv,
                        Some(ep.plan.f_sample_us),
                        "{} at {}",
                        c.label(),
                        r.record.now.0
                    );
                    seen += 1;
                    let to_f = ch
                        .candidate
                        .and_then(|id| r.record.candidates.get(id as usize))
                        .is_some_and(|cd| matches!(cd.action, Action::Offer { peer, .. } if x.roles[&peer.0] == "F"));
                    offered_f |= to_f;
                }
                e.submit(&out).unwrap();
            }
            assert!(seen > 0, "{}: E decided again before T + delay", c.label());
        }
    }
}
