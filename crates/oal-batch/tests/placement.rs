//! The nested placement planner (`oal_batch::placement`, `BatchEnv::plan_row`) on generated
//! split-family parents. Integration parents only (1000-1999): exploratory development tooling.

use oal_batch::generate::SplitFamilies;
use oal_batch::layout::KEY_WIDTH;
use oal_batch::{load_manifest, Batch, BatchEnv, BatchError, Controlled};

const RULE: &str = "edf_pull";

/// A parent of a `prereg-a` family under the rule, in a one-slot environment reset to its first
/// barrier, with the assets of roles D, E and F.
fn parent(family: &str, regime: &str, seed: u64) -> (BatchEnv, Batch, Vec<u32>) {
    let dir = oal_scenario::scenarios_dir().join("families/prereg-a");
    let text = SplitFamilies::load(&dir)
        .expect("families")
        .manifest_text(family, regime, seed)
        .expect("manifest");
    let loaded = load_manifest(&text, &[format!("policy.default={RULE}")]).expect("loads");
    let eligible: Vec<u32> = loaded
        .scenario
        .nodes
        .iter()
        .filter(|n| matches!(n.role.as_str(), "D" | "E" | "F"))
        .map(|n| n.asset.0)
        .collect();
    let mut env = BatchEnv::new(loaded, 1, Controlled::All, 1).expect("env");
    let b = env.reset(&[seed]).expect("reset");
    (env, b, eligible)
}

/// Rows of the current batch whose node is eligible and whose menu has two valid entries.
fn eligible_rows(b: &Batch, eligible: &[u32]) -> Vec<usize> {
    let menu = b.valid.len() / b.rows.max(1);
    (0..b.rows)
        .filter(|&i| {
            let node = b.keys[i * KEY_WIDTH + 1] as u32;
            let valid = b.valid[i * menu..(i + 1) * menu]
                .iter()
                .filter(|&&v| v)
                .count();
            eligible.contains(&node) && valid >= 2
        })
        .collect()
}

fn values(p: &oal_batch::placement::RowPlan) -> Vec<Vec<(u64, u64, String)>> {
    p.leaves
        .iter()
        .map(|v| {
            v.iter()
                .map(|l| (l.split_share.to_bits(), l.hard_violations, l.digest.clone()))
                .collect()
        })
        .collect()
}

#[test]
fn reuse_and_the_rules_own_path_change_no_value_at_either_depth() {
    let (mut env, b, eligible) = parent("prereg_a3", "c02_ample", 1000);
    let rows = eligible_rows(&b, &eligible);
    assert!(rows.len() >= 2, "a barrier with several eligible rows");
    for depth in [1u8, 2] {
        let (a, sa) = env
            .plan_row(
                0,
                rows[1],
                &[(rows[0], 0)],
                RULE,
                &[1, 2],
                &eligible,
                depth,
                true,
            )
            .expect("plan");
        let (z, sz) = env
            .plan_row(
                0,
                rows[1],
                &[(rows[0], 0)],
                RULE,
                &[1, 2],
                &eligible,
                depth,
                false,
            )
            .expect("plan");
        assert_eq!(values(&a), values(&z));
        assert_eq!((a.pick, a.empty_safe), (z.pick, z.empty_safe));
        assert_eq!(sz.reused + sz.shadowed, 0);
        assert!(
            sa.reused + sa.shadowed > 0,
            "depth {depth}: nothing was shared"
        );
        assert_eq!(
            (
                sa.continuations,
                sa.rule_rollouts,
                sa.inner_decisions,
                &sa.reseeds
            ),
            (
                sz.continuations,
                sz.rule_rollouts,
                sz.inner_decisions,
                &sz.reseeds
            )
        );
        assert!(sa.reseeds.keys().all(|s| [1, 2].contains(s)));
    }
}

#[test]
fn the_values_never_depend_on_the_future_the_planned_state_carries() {
    let (mut env, b, eligible) = parent("prereg_a2", "c10_ample", 1001);
    let row = eligible_rows(&b, &eligible)[0];
    let own = env
        .plan_row(0, row, &[], RULE, &[1, 2], &eligible, 1, true)
        .expect("plan")
        .0;
    let other_block = env
        .plan_row(0, row, &[], RULE, &[3, 4], &eligible, 1, true)
        .expect("plan")
        .0;
    // The future matters at this state ...
    assert_ne!(values(&own), values(&other_block));
    // ... and yet the planned values are the same whatever future the state itself carries.
    for salt in [77u64, 3] {
        env.reseed_future(0, salt).expect("reseed");
        let p = env
            .plan_row(0, row, &[], RULE, &[1, 2], &eligible, 1, true)
            .expect("plan")
            .0;
        assert_eq!(values(&p), values(&own));
    }
}

#[test]
fn bad_plans_are_refused_and_change_nothing() {
    let (mut env, b, eligible) = parent("prereg_a3", "c02_ample", 1000);
    let rows = eligible_rows(&b, &eligible);
    let refused = |r: Result<_, BatchError>| matches!(r, Err(BatchError::Invalid(_)));
    assert!(refused(env.plan_row(
        0,
        rows[0],
        &[],
        RULE,
        &[0, 1],
        &eligible,
        1,
        true
    )));
    assert!(refused(env.plan_row(
        0,
        rows[0],
        &[],
        RULE,
        &[1, 1],
        &eligible,
        1,
        true
    )));
    assert!(refused(env.plan_row(
        0,
        rows[0],
        &[],
        RULE,
        &[1, 2],
        &eligible,
        0,
        true
    )));
    assert!(refused(env.plan_row(
        0,
        rows[0],
        &[],
        "no_rule",
        &[1, 2],
        &eligible,
        1,
        true
    )));
    assert!(refused(env.plan_row(
        0,
        rows[0],
        &[(rows[1], 0)],
        RULE,
        &[1],
        &eligible,
        1,
        true
    )));
    assert!(refused(env.plan_row(
        0,
        rows[0],
        &[],
        RULE,
        &[1, 2],
        &[],
        1,
        true
    )));
    // The slot is untouched: the rule's episode ends where it always does.
    let before = env.observe();
    assert_eq!(before.keys, b.keys);
}
