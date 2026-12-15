//! A batch episode re-run from its recorded choices (`oal.choices/1`, `oal_eval::trace::replay`)
//! has the batch's digest, and its trace verifies (`docs/presentation.md`: rerun a selected seed
//! with recorded decisions and compare its digest with the batch result). The choices are
//! recorded the way a Python driver records them: per slot, the `keys` columns of every row it
//! submitted and the choice it submitted, abstentions included.

use oal_batch::layout::{KEY_WIDTH as K, VALID_LEN as V};
use oal_batch::{load_manifest, Batch, BatchEnv, Controlled, ABSTAIN};
use oal_conformance::split24_path;
use oal_contract::AssetId;
use oal_core::{Capture, Engine};
use oal_eval::trace::{self, ChoiceLine, ChoicePlan, Recorder, TraceMeta, CHOICES_SCHEMA};
use oal_scenario::Loaded;
use std::collections::{BTreeMap, BTreeSet};

fn job42_path() -> String {
    oal_scenario::scenarios_dir()
        .join("job42.toml")
        .to_string_lossy()
        .into_owned()
}

/// A keyed choice among valid entries, abstaining sometimes, so the recorded list holds both.
fn keyed(b: &Batch, rule: &[i16], salt: u64) -> Vec<i16> {
    (0..b.rows)
        .map(|i| {
            let n = b.valid[i * V..(i + 1) * V].iter().filter(|v| **v).count() as u64;
            let k = &b.keys[i * K..(i + 1) * K];
            let x = (k[0] * 7919 + k[1] * 104_729 + k[2] * 31 + salt) % 5;
            match x {
                0 => ABSTAIN,
                1 if n > 0 => ((k[2] + salt) % n) as i16,
                _ => rule[i],
            }
        })
        .collect()
}

/// Runs a batch to the end and returns one choice plan per slot, digests filled in.
fn record(
    manifest: &str,
    overrides: &[String],
    seeds: &[u64],
    controlled: Controlled,
    salt: u64,
) -> Vec<ChoicePlan> {
    let loaded = load_manifest(manifest, overrides).unwrap();
    let roles = match &controlled {
        Controlled::All => None,
        Controlled::Roles(r) => Some(r.iter().cloned().collect::<Vec<_>>()),
    };
    let mut env = BatchEnv::new(loaded, seeds.len(), controlled, 2).unwrap();
    let mut plans: Vec<ChoicePlan> = seeds
        .iter()
        .enumerate()
        .map(|(i, &seed)| ChoicePlan {
            schema: CHOICES_SCHEMA.into(),
            manifest: manifest.into(),
            overrides: overrides.to_vec(),
            seed,
            episode: i as u32,
            controlled: roles.clone(),
            digest: None,
            choices: Vec::new(),
        })
        .collect();
    let mut b = env.reset(seeds).unwrap();
    let mut digests = BTreeMap::new();
    while !env.done().iter().all(|d| *d) {
        let rule = env.rule_choices(None).unwrap();
        let choices = keyed(&b, &rule, salt);
        for (i, &c) in choices.iter().enumerate() {
            let k = &b.keys[i * K..(i + 1) * K];
            plans[k[0] as usize].choices.push(ChoiceLine {
                node: AssetId(k[1] as u32),
                seq: k[2] as u32,
                choice: c,
            });
        }
        b = env.step(&choices).unwrap();
        for o in env.outcomes() {
            digests.insert(o.episode, o.digest);
        }
    }
    for o in env.outcomes() {
        digests.insert(o.episode, o.digest);
    }
    for (i, p) in plans.iter_mut().enumerate() {
        p.digest = Some(digests[&i].clone());
    }
    plans
}

fn rule_for(
    loaded: &Loaded,
) -> impl Fn(AssetId) -> Result<Box<dyn oal_contract::Policy>, String> + '_ {
    move |node| {
        let role = loaded
            .scenario
            .nodes
            .iter()
            .find(|n| n.asset == node)
            .map_or("", |n| n.role.as_str());
        oal_policy::by_name(loaded.policy.for_role(role)).ok_or_else(|| "no rule".to_string())
    }
}

/// Replays a plan with capture on; returns the chain head and the trace.
fn replay(plan: &ChoicePlan) -> Result<(String, trace::Trace), String> {
    let loaded = load_manifest(&plan.manifest, &plan.overrides)?;
    let mut e = Engine::new(&loaded.scenario, plan.seed, Capture::Off).unwrap();
    let r = Recorder::attach(&mut e, Capture::Full)?;
    trace::replay(&mut e, plan, rule_for(&loaded))?;
    let t = r.finish(&e, &TraceMeta::default())?;
    Ok((e.digest().to_string(), t))
}

#[test]
fn a_replay_of_recorded_choices_has_the_batch_digest_and_a_verified_trace() {
    // Every node controlled, three slots; then one controlled role among rule-driven nodes.
    let split24 = split24_path().to_string_lossy().into_owned();
    let cases = [
        record(&split24, &[], &[0, 3, 11], Controlled::All, 1),
        record(
            &job42_path(),
            &["hidden=late".into()],
            &[0, 2],
            Controlled::Roles(BTreeSet::from(["E".to_string()])),
            4,
        ),
    ];
    for plans in &cases {
        for p in plans {
            assert!(
                p.choices.iter().any(|c| c.choice == ABSTAIN),
                "the plan abstains somewhere"
            );
            assert!(p.choices.iter().any(|c| c.choice >= 0));
            // Through the file format the driver writes.
            let text = serde_json::to_string(p).unwrap();
            let p = ChoicePlan::parse(&text).unwrap();
            let (head, t) = replay(&p).unwrap();
            assert_eq!(Some(&head), p.digest.as_ref(), "slot {}", p.episode);
            let v = trace::verify(&t);
            assert!(v.ok(), "{:?}", v.problems);
            assert_eq!(t.header.chain_head, head);
        }
    }
}

#[test]
fn a_replay_that_leaves_the_recorded_run_is_an_error() {
    let split24 = split24_path().to_string_lossy().into_owned();
    let plan = record(&split24, &[], &[5], Controlled::All, 2).remove(0);
    // A missing choice.
    let mut short = plan.clone();
    short.choices.pop();
    let e = replay(&short).err().unwrap();
    assert!(e.contains("has no recorded choice"), "{e}");
    // A choice nobody asks for.
    let mut long = plan.clone();
    long.choices.push(ChoiceLine {
        node: plan.choices[0].node,
        seq: 9_999,
        choice: 0,
    });
    let e = replay(&long).err().unwrap();
    assert!(e.contains("never asked for"), "{e}");
    // A choice that is not a menu entry.
    let mut wild = plan.clone();
    wild.choices[0].choice = 400;
    let e = replay(&wild).err().unwrap();
    assert!(e.contains("is not -1 or an entry"), "{e}");
    // The same decision twice.
    let mut twice = plan.clone();
    twice.choices.push(plan.choices[0]);
    assert!(replay(&twice).err().unwrap().contains("listed twice"));
    // A role the scenario lacks.
    let mut role = plan.clone();
    role.controlled = Some(vec!["Q".into()]);
    assert!(replay(&role).err().unwrap().contains("controlled role `Q`"));
    // Another seed is another episode: the replay leaves the run or ends elsewhere.
    let mut seed = plan.clone();
    seed.seed = 6;
    match replay(&seed) {
        Ok((head, _)) => assert_ne!(Some(&head), plan.digest.as_ref()),
        Err(e) => assert!(
            e.contains("recorded choice") || e.contains("never asked for"),
            "{e}"
        ),
    }
    let p = ChoicePlan::parse(
        &serde_json::to_string(&plan)
            .unwrap()
            .replace("oal.choices/1", "oal.choices/0"),
    );
    assert!(p.err().unwrap().contains("schema"));
}
