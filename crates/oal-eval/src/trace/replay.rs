//! `oal trace replay`: re-run one batch episode from its recorded choices, with capture on.
//!
//! The batch environment builds its engines without capture, so an episode a learned policy
//! drove cannot be exported as it runs. It can be re-run: the engine is deterministic given the
//! manifest, the seed, the episode slot and the response to every decision. A [`ChoicePlan`]
//! (`oal.choices/1`, one JSON document) records the responses the batch supplied for its
//! controlled nodes. [`replay`] runs the episode again, answers each controlled decision with
//! its recorded choice and every other node with the manifest's rule policy, exactly as the batch
//! does, and the caller compares the resulting chain head with the batch result's digest before
//! exporting the trace.
//!
//! The file, as the batch driver writes it:
//!
//! ```json
//! {"schema": "oal.choices/1", "manifest": "scenarios/job42.toml",
//!  "overrides": ["hidden=late"], "seed": 7, "episode": 0, "controlled": null,
//!  "digest": "<EpisodeOutcome.digest of this slot>",
//!  "choices": [{"node": 42, "seq": 0, "choice": 2}, {"node": 42, "seq": 1, "choice": -1}]}
//! ```
//!
//! `choices` lists, for this slot, every row of every batch the driver passed to `step`: the
//! node and sequence from the batch's `keys` columns and the choice it submitted for that row
//! (a menu index, or `-1` to abstain). The submitted choice is recorded, not `last_applied`: an
//! abstention and a pick of the fallback's entry apply the same action but record different
//! outcomes, so only the submitted choice reproduces the digest. `controlled` is `null` when
//! every node was controlled, else the controlled roles. `overrides` are the `key=value`
//! strings given to `load_manifest`. Snapshots, restores and `reseed_future` are not replayed.

use oal_contract::{AssetId, Choice, DecisionKey, Policy};
use oal_core::{Boundary, Engine};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The schema name of a choice file.
pub const CHOICES_SCHEMA: &str = "oal.choices/1";

/// The response the batch submitted for one controlled decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceLine {
    pub node: AssetId,
    /// Node-local decision sequence.
    pub seq: u32,
    /// The menu index submitted, or `-1` to abstain.
    pub choice: i16,
}

/// One recorded batch episode: `oal.choices/1`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoicePlan {
    pub schema: String,
    /// The manifest file the batch loaded.
    pub manifest: String,
    /// `key=value` manifest overrides, in the order given.
    #[serde(default)]
    pub overrides: Vec<String>,
    pub seed: u64,
    /// The batch slot the episode ran in; decision keys carry it.
    #[serde(default)]
    pub episode: u32,
    /// Roles whose decisions the batch supplied; `None` for every node.
    #[serde(default)]
    pub controlled: Option<Vec<String>>,
    /// The batch result's chain head, lowercase hex, when the driver recorded it.
    #[serde(default)]
    pub digest: Option<String>,
    pub choices: Vec<ChoiceLine>,
}

impl ChoicePlan {
    /// Parses and checks a choice file's text.
    pub fn parse(text: &str) -> Result<ChoicePlan, String> {
        let p: ChoicePlan = serde_json::from_str(text).map_err(|e| format!("choices: {e}"))?;
        if p.schema != CHOICES_SCHEMA {
            return Err(format!(
                "choices: schema is `{}`, expected `{CHOICES_SCHEMA}`",
                p.schema
            ));
        }
        Ok(p)
    }
}

/// Runs a fresh engine to its end, answering each controlled decision with its recorded choice
/// and every other decision with `rule(node)`, one policy per node made on its first request,
/// as the batch environment answers its uncontrolled nodes, and in the batch's order of
/// submission. Attach a recorder before calling.
/// Errors when a controlled decision has no recorded choice, a recorded choice is not a menu
/// index or `-1`, or a recorded choice is never asked for: the replay has left the recorded run.
pub fn replay(
    engine: &mut Engine,
    plan: &ChoicePlan,
    mut rule: impl FnMut(AssetId) -> Result<Box<dyn Policy>, String>,
) -> Result<(), String> {
    if !engine.ledger().is_empty() {
        return Err("replay needs an engine that has not started".into());
    }
    engine.set_episode(plan.episode);
    let roles: BTreeMap<AssetId, String> = engine
        .scenario()
        .nodes
        .iter()
        .map(|n| (n.asset, n.role.clone()))
        .collect();
    let controlled: Option<BTreeSet<&String>> =
        plan.controlled.as_ref().map(|c| c.iter().collect());
    if let Some(set) = &controlled {
        let known: BTreeSet<&String> = roles.values().collect();
        if let Some(r) = set.iter().find(|r| !known.contains(**r)) {
            return Err(format!(
                "choices: controlled role `{r}` is not in the scenario"
            ));
        }
    }
    let is_controlled = |node: AssetId| match &controlled {
        None => true,
        Some(set) => roles.get(&node).is_some_and(|r| set.contains(r)),
    };
    let mut wanted: BTreeMap<(AssetId, u32), i16> = BTreeMap::new();
    for c in &plan.choices {
        if wanted.insert((c.node, c.seq), c.choice).is_some() {
            return Err(format!(
                "choices: decision {}/{} is listed twice",
                c.node, c.seq
            ));
        }
    }
    let mut rules: BTreeMap<AssetId, Box<dyn Policy>> = BTreeMap::new();
    loop {
        match engine.advance().map_err(|e| e.to_string())? {
            Boundary::Terminal => break,
            Boundary::Decisions(_) => {
                // In the batch's order, which the engine's same-instant scheduling preserves:
                // rule-decided requests first, in pending order, in one submission; then the
                // controlled requests, sorted by node and sequence as the batch rows are.
                let mut ruled: Vec<(DecisionKey, Choice)> = Vec::new();
                for r in engine
                    .pending()
                    .iter()
                    .filter(|r| !is_controlled(r.key.node))
                {
                    let p = match rules.entry(r.key.node) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => {
                            e.insert(rule(r.key.node)?)
                        }
                    };
                    ruled.push((r.key, p.decide(&r.record)));
                }
                engine.submit(&ruled).map_err(|e| e.to_string())?;
                let mut rows: Vec<&oal_contract::DecisionRequest> =
                    engine.pending().iter().collect();
                if rows.is_empty() {
                    continue;
                }
                rows.sort_by_key(|r| (r.key.node, r.key.seq));
                let mut out: Vec<(DecisionKey, Choice)> = Vec::with_capacity(rows.len());
                for r in rows {
                    let (node, seq) = (r.key.node, r.key.seq);
                    let c = wanted.remove(&(node, seq)).ok_or_else(|| {
                        format!("decision {node}/{seq} of a controlled node has no recorded choice")
                    })?;
                    let choice = match c {
                        -1 => Choice::abstain(),
                        c if (0..r.record.candidates.len() as i16).contains(&c) => {
                            Choice::pick(c as u8)
                        }
                        c => {
                            return Err(format!(
                                "decision {node}/{seq}: recorded choice {c} is not -1 or an entry of its {}-entry menu",
                                r.record.candidates.len()
                            ))
                        }
                    };
                    out.push((r.key, choice));
                }
                engine.submit(&out).map_err(|e| e.to_string())?;
            }
        }
    }
    if let Some(((node, seq), _)) = wanted.first_key_value() {
        return Err(format!(
            "{} recorded choices were never asked for, the first decision {node}/{seq}: the replay left the recorded run",
            wanted.len()
        ));
    }
    Ok(())
}
