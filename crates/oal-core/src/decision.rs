//! Placement decisions: raising requests at the barrier, and revalidating and applying choices.
//!
//! At the end of each round every node that has seen a trigger since its last decision, has no
//! decision outstanding and holds an open job raises one request for its head job. All requests
//! of one barrier are built from the same pre-action state. A choice is applied after the
//! engine's decision delay, in the `Apply` phase, after it is revalidated against a fresh menu
//! for the same job: an action no longer on the menu is rejected as stale and the node decides
//! again. Abstention, an out-of-range index and a timeout apply the manifest fallback. Each of
//! these is logged with its own outcome.
//!
//! Every decision is chained into the ledger's causes: `DecisionRaised` names the record of the
//! trigger that made the node decide, `DecisionApplied` names its `DecisionRaised`, and the
//! action's first effect (an attempt assigned, a query sent) names the `DecisionApplied`.

use crate::event::Event;
use crate::ids::{JobId, NodeIx};
use crate::kernel::Kernel;
use crate::ledger::{DecisionTrace, FallbackReason, Outcome, Record, RecordKind, Subject};
use crate::scenario::NodeKind;
use crate::EngineError;
use oal_contract::{
    Action, Choice, DecisionKey, DecisionRequest, LocalEventKind, LocalRecord, Time, Trigger,
};
use serde::{Deserialize, Serialize};

/// A decision raised and not yet applied.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pending {
    pub seq: u32,
    pub job: JobId,
    pub raised: Time,
    /// Ledger sequence of the `DecisionRaised` record, the cause of the application.
    #[serde(default)]
    pub raised_record: u64,
    pub record: LocalRecord,
    pub choice: Option<Choice>,
    pub timed_out: bool,
}

/// A node's decision state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecideState {
    /// Node-local decision sequence; the last one raised.
    pub seq: u32,
    /// A trigger arrived since the node's last decision.
    pub dirty: bool,
    /// The first such trigger.
    pub trigger: Option<Trigger>,
    /// Ledger sequence of the record that caused the first trigger.
    #[serde(default)]
    pub trigger_cause: Option<u64>,
    pub outstanding: Option<Pending>,
}

impl Kernel {
    /// Raises one request per eligible node, in node order.
    pub(crate) fn raise_decisions(&mut self) -> Vec<DecisionRequest> {
        let mut out = Vec::new();
        for n in 0..self.w.nodes.len() {
            let d = &self.w.nodes[n].decide;
            if !d.dirty || d.outstanding.is_some() || self.kind(n) == NodeKind::Ground {
                continue;
            }
            let trigger = d.trigger.unwrap_or(Trigger::Continue);
            let trigger_cause = d.trigger_cause;
            let job = self.head_open(n);
            let d = &mut self.w.nodes[n].decide;
            d.dirty = false;
            d.trigger = None;
            d.trigger_cause = None;
            let Some(job) = job else { continue };
            let Some((record, overflow)) = self.local_record(n, job, trigger) else {
                continue;
            };
            let seq = {
                let d = &mut self.w.nodes[n].decide;
                d.seq += 1;
                d.seq
            };
            let asset = self.asset(n);
            let mut rec = Record::new(RecordKind::DecisionRaised, Subject::Decision { seq, job });
            rec.actor = Some(asset);
            rec.bytes = record.candidates.len() as u64;
            rec.observers = vec![asset];
            rec.cause = trigger_cause;
            let cause = self.log(rec);
            if overflow > 0 {
                let mut rec = Record::new(RecordKind::MenuOverflow, Subject::Decision { seq, job });
                rec.actor = Some(asset);
                rec.bytes = overflow as u64;
                rec.cause = Some(cause);
                self.log(rec);
            }
            self.stats.decisions += 1;
            let mut sig = Vec::with_capacity(13);
            sig.extend_from_slice(&asset.0.to_le_bytes());
            sig.extend_from_slice(&job.0.to_le_bytes());
            sig.push(trigger as u8);
            self.cycle_note(&sig);
            let now = self.now();
            self.w.nodes[n].decide.outstanding = Some(Pending {
                seq,
                job,
                raised: now,
                raised_record: cause,
                record: record.clone(),
                choice: None,
                timed_out: false,
            });
            self.loads_changed(n);
            out.push(DecisionRequest {
                key: DecisionKey {
                    episode: self.episode,
                    node: asset,
                    seq,
                },
                record,
            });
        }
        out
    }

    /// Checks that `key` names a request still awaiting an answer, without changing anything.
    pub(crate) fn check_response(&self, key: DecisionKey) -> Result<NodeIx, EngineError> {
        let unknown = EngineError::UnknownKey(key);
        if !self.awaiting.iter().any(|r| r.key == key) {
            return Err(unknown);
        }
        let n = self.ix_of(key.node).ok_or(unknown.clone())?;
        match &self.w.nodes[n].decide.outstanding {
            Some(p) if p.seq == key.seq && p.choice.is_none() => Ok(n),
            _ => Err(unknown),
        }
    }

    /// Records a response and schedules its application after the decision delay. The
    /// application is caused by the decision's `DecisionRaised` record.
    pub(crate) fn accept_response(
        &mut self,
        key: DecisionKey,
        choice: Choice,
    ) -> Result<(), EngineError> {
        let n = self.check_response(key)?;
        self.awaiting.retain(|r| r.key != key);
        let profile = self.sc.decision.clone();
        let p = self.w.nodes[n]
            .decide
            .outstanding
            .as_mut()
            .expect("checked");
        let timed_out = profile.timeout.is_some_and(|t| profile.delay > t);
        let wait = if timed_out {
            profile.timeout.unwrap_or(profile.delay)
        } else {
            profile.delay
        };
        p.choice = Some(choice);
        p.timed_out = timed_out;
        let at = p.raised.saturating_add(wait);
        let prev = self.cause.replace(p.raised_record);
        self.schedule(
            at,
            Event::Apply {
                node: n,
                seq: key.seq,
            },
        );
        self.cause = prev;
        Ok(())
    }

    /// Revalidates and applies a decision.
    pub(crate) fn on_apply(&mut self, n: NodeIx, seq: u32) {
        let Some(p) = self.w.nodes[n].decide.outstanding.take_if(|p| p.seq == seq) else {
            return self.stale();
        };
        let choice = p.choice.unwrap_or_else(Choice::abstain);
        let fallback = self.sc.decision.fallback;
        let fb = |r: &LocalRecord| {
            fallback
                .choose(r)
                .candidate
                .and_then(|i| r.candidates.get(i as usize))
                .map_or(Action::Defer, |c| c.action)
        };
        let (action, reason) = if p.timed_out {
            (fb(&p.record), Some(FallbackReason::TimedOut))
        } else {
            match choice.candidate {
                None => (fb(&p.record), Some(FallbackReason::Abstained)),
                Some(i) => match p.record.candidates.get(i as usize) {
                    Some(c) => (c.action, None),
                    None => (fb(&p.record), Some(FallbackReason::OutOfRange)),
                },
            }
        };
        // Revalidate against a fresh menu for the same job.
        let fits = action == Action::Defer
            || (self.is_open(n, p.job)
                && self
                    .local_record(n, p.job, Trigger::Revalidate)
                    .is_some_and(|(r, _)| r.candidates.iter().any(|c| c.action == action)));
        let outcome = match (fits, reason) {
            (false, _) => Outcome::Stale(action),
            (true, Some(r)) => Outcome::Fallback(action, r),
            (true, None) => Outcome::Applied(action),
        };
        match outcome {
            Outcome::Stale(_) => self.stats.stale_choices += 1,
            Outcome::Fallback(_, r) => {
                self.stats.fallbacks += 1;
                match r {
                    FallbackReason::Abstained => self.stats.abstained += 1,
                    FallbackReason::TimedOut => self.stats.timed_out += 1,
                    FallbackReason::OutOfRange => {}
                }
            }
            _ => {}
        }
        let asset = self.asset(n);
        let mut rec = Record::new(
            RecordKind::DecisionApplied,
            Subject::Decision { seq, job: p.job },
        );
        rec.actor = Some(asset);
        rec.peer = action
            .peer()
            .and_then(|a| self.w.nodes[n].know.peers.get(a.0 as usize))
            .map(|x| x.asset);
        rec.sampled = Some(p.raised);
        rec.received = Some(self.now());
        rec.outcome = outcome;
        rec.observers = vec![asset];
        let cause = self.log(rec);
        let trace = DecisionTrace {
            key: DecisionKey {
                episode: self.episode,
                node: asset,
                seq,
            },
            raised: p.raised,
            applied_at: self.now(),
            delay: self.now().saturating_since(p.raised),
            record: p.record,
            choice: p.choice,
            outcome,
        };
        self.ledger.trace_decision(&trace);
        let prev = self.cause.replace(cause);
        if fits {
            match action {
                Action::RunLocal => self.act_run_local(n, p.job),
                Action::Offer { peer, .. } => self.act_offer(n, p.job, peer.0),
                Action::Query { peer } => self.act_query(n, p.job, peer.0),
                Action::Defer | Action::Procedure(_) => {}
            }
            self.local_event(
                n,
                LocalEventKind::Decided,
                action.peer().map(|a| a.0),
                Some(p.job),
            );
            if action != Action::Defer {
                self.trigger(n, Trigger::Continue);
            }
        } else {
            self.trigger(n, Trigger::Revalidate);
        }
        self.loads_changed(n);
        self.cause = prev;
    }
}
