//! The local rule field: earliest deadline first with neighbour pulls, earliest predicted
//! delivery, and a resource-aware variant with tuning knobs.
//!
//! Every rule reads one [`LocalRecord`] and returns a menu index. Job ordering is a fixed engine
//! rule (the open job with the earliest deadline is always the one in hand), so each rule only
//! chooses where and when that job runs. The candidate estimates come from
//! [`oal_contract::estimate`]: a pure function of the record that adds input transfer, the
//! advertised and dated queue, service and result return.
//!
//! A policy spec names a rule and, for the two predictive rules, optional knobs:
//! `earliest_delivery`, `resource_aware[stale=0.5,commit=30]`. [`by_spec`] also accepts the
//! record ablations of [`crate::ablation`] as suffixes: `resource_aware+no_msgs`.

use crate::ablation::{Ablated, Ablation};
use oal_contract::{Action, Candidate, Choice, LocalRecord, Policy, Time, Trigger, PPM};

/// Every base rule name [`by_spec`] accepts.
pub const RULES: [&str; 6] = [
    "local_only",
    "static_split",
    "greedy_pull",
    "edf_pull",
    "earliest_delivery",
    "resource_aware",
];

/// Revision of the rule definitions in this file. Bump when a rule's behaviour changes.
pub const RULES_REVISION: &str = "rules/2";

fn find(r: &LocalRecord, a: Action) -> Option<u8> {
    r.candidates.iter().find(|c| c.action == a).map(|c| c.id)
}

fn defer(r: &LocalRecord) -> Choice {
    Choice {
        candidate: find(r, Action::Defer),
        confidence: None,
    }
}

/// The estimated ground receipt of a candidate: deadline minus slack when the route is known,
/// otherwise the staging time, otherwise the finish time.
fn delivery(r: &LocalRecord, c: &Candidate) -> Option<Time> {
    let e = &c.estimate;
    match e.slack {
        Some(s) => r.job.deadline.checked_sub(s),
        None => e.staged.or(e.finish),
    }
}

fn local_idle(r: &LocalRecord) -> bool {
    r.own.busy < r.own.workers && r.own.queue_len == 0
}

/// Earliest deadline first with neighbour pulls.
///
/// Rule: run the job here when a local worker is idle. Otherwise give it to the linked
/// neighbour whose advert shows the most unclaimed free slots (a free slot is that neighbour
/// pulling work); skip a neighbour whose estimate misses the deadline while waiting here would
/// meet it; ties go to the lower alias. Otherwise defer, so the job stays open for the next
/// pull, local or remote. Never sends a duplicate and never queries.
#[derive(Clone, Debug, Default)]
pub struct EdfPull;

impl Policy for EdfPull {
    fn name(&self) -> &str {
        "edf_pull"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let local = r.candidates.iter().find(|c| c.action == Action::RunLocal);
        if local_idle(r) {
            if let Some(c) = local {
                return Choice::pick(c.id);
            }
        }
        let local_meets = local
            .and_then(|c| delivery(r, c))
            .is_some_and(|t| t <= r.job.deadline);
        let mut best: Option<(u8, u8)> = None; // (free slots, id)
        for c in &r.candidates {
            let Action::Offer {
                peer,
                duplicate: false,
            } = c.action
            else {
                continue;
            };
            let Some(p) = r.peer(peer) else { continue };
            let free = p
                .advert
                .as_ref()
                .map_or(0, |a| a.spare_slots.saturating_sub(p.pending));
            if free == 0 {
                continue;
            }
            let meets = delivery(r, c).is_none_or(|t| t <= r.job.deadline);
            if !meets && local_meets {
                continue;
            }
            if best.is_none_or(|(f, _)| free > f) {
                best = Some((free, c.id));
            }
        }
        match best {
            Some((_, id)) => Choice::pick(id),
            None => defer(r),
        }
    }
}

/// Knobs of the predictive rules. All times in seconds; fractions in parts per million.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knobs {
    /// Extra predicted delay per second of advert age beyond `fresh_s`, in ppm. One million
    /// assumes the advertiser may have taken on a second of work for every second unheard.
    pub stale_ppm: u32,
    /// Advert age treated as current.
    pub fresh_s: i64,
    /// Commit the job to a busy local queue when the local worker frees within this horizon;
    /// otherwise defer and keep the job open for a pull. Zero commits only to an idle worker.
    pub commit_s: i64,
    /// An offer must beat keeping the job here by this much.
    pub margin_s: i64,
    /// Query an unconfirmed attempt, then send a duplicate at the last feasible retry time.
    pub retry: bool,
    /// Run the job here whenever a local worker is idle and running here meets the deadline,
    /// before comparing offers. Keeps an idle worker from sitting out while a faster peer is
    /// given the job.
    pub idle_local: bool,
    /// Offer only to a peer whose advert shows a free slot not already claimed by this node's
    /// pending offers. Without it, a job can be queued behind others in a peer's outbox, where
    /// no other worker can pull it.
    pub free_slot: bool,
    /// Resource-aware only: state-of-charge margin above reserve below which penalties start.
    pub soc_guard_ppm: u32,
    /// Resource-aware only: penalty on local service at the reserve, seconds.
    pub soc_penalty_s: i64,
    /// Resource-aware only: temperature margin below the hot limit where penalties start, mK.
    pub temp_guard_mk: i32,
    /// Resource-aware only: penalty on local service at the hot limit, seconds.
    pub temp_penalty_s: i64,
}

impl Default for Knobs {
    fn default() -> Self {
        Knobs {
            stale_ppm: PPM,
            fresh_s: 10,
            commit_s: 0,
            margin_s: 0,
            retry: true,
            idle_local: true,
            free_slot: true,
            soc_guard_ppm: 100_000,
            soc_penalty_s: 300,
            temp_guard_mk: 5_000,
            temp_penalty_s: 300,
        }
    }
}

impl Knobs {
    /// Parses `key=value` pairs separated by commas over the defaults. Fractions are decimal.
    pub fn parse(text: &str) -> Result<Knobs, String> {
        let mut k = Knobs::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, v) = part
                .split_once('=')
                .ok_or_else(|| format!("knob `{part}` needs key=value"))?;
            let int = || v.parse::<i64>().map_err(|e| format!("knob `{key}`: {e}"));
            let frac = || -> Result<u32, String> {
                let f: f64 = v.parse().map_err(|e| format!("knob `{key}`: {e}"))?;
                if !(0.0..=1000.0).contains(&f) {
                    return Err(format!("knob `{key}` must lie in [0, 1000]"));
                }
                Ok((f * PPM as f64).round() as u32)
            };
            match key {
                "stale" => k.stale_ppm = frac()?,
                "fresh" => k.fresh_s = int()?.max(0),
                "commit" => k.commit_s = int()?.max(0),
                "margin" => k.margin_s = int()?,
                "retry" => k.retry = int()? != 0,
                "idle" => k.idle_local = int()? != 0,
                "slot" => k.free_slot = int()? != 0,
                "soc_guard" => k.soc_guard_ppm = frac()?,
                "soc_pen" => k.soc_penalty_s = int()?.max(0),
                "temp_guard" => k.temp_guard_mk = int()?.max(0) as i32,
                "temp_pen" => k.temp_penalty_s = int()?.max(0),
                x => return Err(format!("unknown knob `{x}`")),
            }
        }
        Ok(k)
    }

    /// Every knob as `key=value`, in a fixed order.
    pub fn canonical(&self) -> String {
        let f = |ppm: u32| {
            let s = format!("{:.6}", ppm as f64 / PPM as f64);
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        format!(
            "stale={},fresh={},commit={},margin={},retry={},idle={},slot={},soc_guard={},soc_pen={},temp_guard={},temp_pen={}",
            f(self.stale_ppm),
            self.fresh_s,
            self.commit_s,
            self.margin_s,
            u8::from(self.retry),
            u8::from(self.idle_local),
            u8::from(self.free_slot),
            f(self.soc_guard_ppm),
            self.soc_penalty_s,
            self.temp_guard_mk,
            self.temp_penalty_s
        )
    }
}

/// Penalty, in seconds, that rules out local work past a resource limit.
const FORBID_S: i64 = 1_000_000;

/// Earliest predicted delivery, discounting stale advertisements by age.
///
/// Rule: for running here and for each first-copy offer, predict ground receipt from the
/// candidate estimate (input transfer, the dated advertised queue, service and return). Add
/// `stale × (age − fresh)` to an offer whose advert is older than `fresh`; with `slot`, consider
/// only peers advertising an unclaimed free slot. Ties in predicted
/// delivery, common when every result waits for the same contact, go to the earlier staging
/// time. With `idle`, an idle local worker takes the job first when that meets the deadline
/// (and, for the resource-aware rule, costs no penalty). Otherwise take the offer with the
/// earliest prediction when it beats running here by at least `margin`, else run here
/// when a worker is idle or frees within `commit`, else defer. With `retry`, an attempt whose
/// receipt went missing is queried first and duplicated only at the locally computed last
/// feasible retry time.
#[derive(Clone, Debug)]
pub struct EarliestDelivery {
    pub knobs: Knobs,
    /// Apply the resource penalties of [`ResourceAware`].
    resource: bool,
    name: String,
}

impl EarliestDelivery {
    pub fn new(knobs: Knobs) -> EarliestDelivery {
        EarliestDelivery {
            knobs,
            resource: false,
            name: "earliest_delivery".into(),
        }
    }

    /// Penalty on local service near the battery reserve or the hot limit, seconds. At or past
    /// a limit the penalty forbids local work, but only when that resource's knob is positive:
    /// with both knobs at zero the rule decides exactly as [`EarliestDelivery`].
    fn local_penalty(&self, r: &LocalRecord) -> i64 {
        if !self.resource {
            return 0;
        }
        let k = &self.knobs;
        let mut pen = 0i64;
        if let Some(soc) = r.own.soc_ppm {
            let margin = soc as i64 - r.own.reserve_ppm as i64;
            if margin <= 0 {
                pen += FORBID_S * k.soc_penalty_s.signum();
            } else if margin < k.soc_guard_ppm as i64 {
                pen += k.soc_penalty_s * (k.soc_guard_ppm as i64 - margin) / k.soc_guard_ppm as i64;
            }
        }
        if let Some(t) = r.own.temp_mk {
            if r.own.hot_limit_mk > 0 {
                let margin = (r.own.hot_limit_mk - t) as i64;
                if margin <= 0 {
                    pen += FORBID_S * k.temp_penalty_s.signum();
                } else if margin < k.temp_guard_mk as i64 {
                    pen += k.temp_penalty_s * (k.temp_guard_mk as i64 - margin)
                        / k.temp_guard_mk as i64;
                }
            }
        }
        pen
    }

    /// Penalty on an offer's radio energy near the battery reserve, seconds: the local
    /// reserve penalty scaled by the offer's energy relative to running here.
    fn offer_penalty(&self, r: &LocalRecord, c: &Candidate, local_energy: u64) -> i64 {
        if !self.resource {
            return 0;
        }
        let Some(soc) = r.own.soc_ppm else { return 0 };
        let k = &self.knobs;
        let margin = soc as i64 - r.own.reserve_ppm as i64;
        if margin >= k.soc_guard_ppm as i64 || k.soc_guard_ppm == 0 {
            return 0;
        }
        let base =
            k.soc_penalty_s * (k.soc_guard_ppm as i64 - margin.max(0)) / k.soc_guard_ppm as i64;
        let ratio = c.estimate.energy_uj as i128 * 1000 / local_energy.max(1) as i128;
        (base as i128 * ratio / 1000).min(FORBID_S as i128) as i64
    }

    fn stale_penalty(&self, c: &Candidate) -> i64 {
        let Some(age) = c.estimate.info_age else {
            return 0;
        };
        let over = (age.0 / 1_000_000 - self.knobs.fresh_s).max(0);
        over * self.knobs.stale_ppm as i64 / PPM as i64
    }

    /// Predicted delivery and staging (or finish) times in seconds since the epoch, both with
    /// penalties, or `None`. Candidates compare on delivery first; staging breaks the ties
    /// that arise when every result waits for the same contact.
    fn score(&self, r: &LocalRecord, c: &Candidate, local_energy: u64) -> Option<(i64, i64)> {
        let t = delivery(r, c)?.0 / 1_000_000;
        let staged = c.estimate.staged.or(c.estimate.finish)?.0 / 1_000_000;
        let pen = match c.action {
            Action::RunLocal => self.local_penalty(r),
            Action::Offer { .. } => self.stale_penalty(c) + self.offer_penalty(r, c, local_energy),
            _ => return None,
        };
        Some((t + pen, staged + pen))
    }
}

impl Policy for EarliestDelivery {
    fn name(&self) -> &str {
        &self.name
    }

    fn decide(&mut self, r: &LocalRecord) -> Choice {
        let k = self.knobs;
        let local = r.candidates.iter().find(|c| c.action == Action::RunLocal);
        let local_energy = local.map_or(0, |c| c.estimate.energy_uj);
        let unconfirmed = r.job.copies_outstanding > 0;
        // A missing receipt: ask first, duplicate only at the last feasible retry time.
        if k.retry && unconfirmed && r.trigger != Trigger::RetryDeadline {
            if let Some(q) = r
                .candidates
                .iter()
                .find(|c| matches!(c.action, Action::Query { .. }))
            {
                return Choice::pick(q.id);
            }
            return defer(r);
        }
        if unconfirmed && !k.retry {
            return defer(r);
        }
        let local_score = local.and_then(|c| self.score(r, c, local_energy));
        if k.idle_local && local_idle(r) && !unconfirmed {
            if let Some(c) = local {
                let meets = delivery(r, c).is_none_or(|t| t <= r.job.deadline);
                if meets && self.local_penalty(r) == 0 {
                    return Choice::pick(c.id);
                }
            }
        }
        let mut best: Option<((i64, i64), u8)> = None;
        for c in &r.candidates {
            let Action::Offer { duplicate, .. } = c.action else {
                continue;
            };
            if duplicate && !(k.retry && r.trigger == Trigger::RetryDeadline) {
                continue;
            }
            if k.free_slot {
                let free =
                    c.action.peer().and_then(|a| r.peer(a)).is_some_and(|p| {
                        p.advert.as_ref().is_some_and(|a| a.spare_slots > p.pending)
                    });
                if !free {
                    continue;
                }
            }
            let Some(s) = self.score(r, c, local_energy) else {
                continue;
            };
            if best.is_none_or(|(b, _)| s < b) {
                best = Some((s, c.id));
            }
        }
        if let Some((s, id)) = best {
            // The margin applies to whichever time decides: delivery, or staging when the
            // offer delivers no later than running here.
            let m = k.margin_s;
            let beats = |l: (i64, i64)| s.0 + m < l.0 || (s.0 <= l.0 && s.1 + m < l.1);
            if local_score.is_none_or(beats) {
                return Choice::pick(id);
            }
        }
        let Some(c) = local else {
            return defer(r);
        };
        if local_idle(r) || unconfirmed {
            return Choice::pick(c.id);
        }
        let start = c
            .estimate
            .finish
            .map(|f| f.0 - r.own.service.0)
            .unwrap_or(i64::MAX);
        if start.saturating_sub(r.now.0) <= k.commit_s.saturating_mul(1_000_000) {
            return Choice::pick(c.id);
        }
        defer(r)
    }
}

/// Earliest predicted delivery with penalties near battery and temperature limits, in the
/// spirit of the Equinox reference in `docs/network-split.md`.
///
/// Rule: [`EarliestDelivery`], plus a penalty on running here that grows linearly from zero at
/// `soc_guard` above the battery reserve to `soc_pen` seconds at the reserve (and, when
/// `soc_pen` is positive, forbids it at and below), the same for temperature against the hot
/// limit, and a penalty on offers scaled by their radio energy relative to running here. The
/// node sees only its own battery and heat. Under unconstrained treatments both are unsensed,
/// and with `soc_pen` and `temp_pen` both zero nothing is penalized; either way the rule equals
/// [`EarliestDelivery`] with the same knobs.
#[derive(Clone, Debug)]
pub struct ResourceAware(pub EarliestDelivery);

impl ResourceAware {
    pub fn new(knobs: Knobs) -> ResourceAware {
        ResourceAware(EarliestDelivery {
            knobs,
            resource: true,
            name: "resource_aware".into(),
        })
    }
}

impl Policy for ResourceAware {
    fn name(&self) -> &str {
        "resource_aware"
    }
    fn decide(&mut self, r: &LocalRecord) -> Choice {
        self.0.decide(r)
    }
}

/// A parsed policy spec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub rule: String,
    pub knobs: Option<Knobs>,
    pub ablations: Vec<Ablation>,
}

impl Spec {
    /// Parses `rule[knobs]+ablation+...`.
    pub fn parse(spec: &str) -> Result<Spec, String> {
        let mut parts = spec.split('+');
        let head = parts.next().unwrap_or_default().trim();
        let (rule, knobs) = match head.split_once('[') {
            Some((r, rest)) => {
                let inner = rest
                    .strip_suffix(']')
                    .ok_or_else(|| format!("`{spec}`: knobs end with `]`"))?;
                (r.trim(), Some(Knobs::parse(inner)?))
            }
            None => (head, None),
        };
        if !RULES.contains(&rule) {
            return Err(format!(
                "unknown rule `{rule}`; known: {}",
                RULES.join(", ")
            ));
        }
        if knobs.is_some() && !matches!(rule, "earliest_delivery" | "resource_aware") {
            return Err(format!("rule `{rule}` takes no knobs"));
        }
        let ablations = parts
            .map(|a| Ablation::parse(a.trim()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Spec {
            rule: rule.to_string(),
            knobs,
            ablations,
        })
    }

    /// The spec with every knob spelled out, for the run record.
    pub fn canonical(&self) -> String {
        let mut s = self.rule.clone();
        if matches!(self.rule.as_str(), "earliest_delivery" | "resource_aware") {
            s = format!("{s}[{}]", self.knobs.unwrap_or_default().canonical());
        }
        for a in &self.ablations {
            s.push('+');
            s.push_str(a.name());
        }
        s
    }

    /// A fresh policy instance.
    pub fn build(&self) -> Box<dyn Policy> {
        let k = self.knobs.unwrap_or_default();
        let base: Box<dyn Policy> = match self.rule.as_str() {
            "local_only" => Box::new(crate::LocalOnly),
            "static_split" => Box::new(crate::StaticSplit),
            "greedy_pull" => Box::new(crate::GreedyPull),
            "edf_pull" => Box::new(EdfPull),
            "earliest_delivery" => Box::new(EarliestDelivery::new(k)),
            "resource_aware" => Box::new(ResourceAware::new(k)),
            _ => unreachable!("validated rule"),
        };
        if self.ablations.is_empty() {
            base
        } else {
            Box::new(Ablated::new(base, self.ablations.clone()))
        }
    }
}

/// A fresh policy for a spec such as `resource_aware[stale=0.5]+no_fresh`.
pub fn by_spec(spec: &str) -> Result<Box<dyn Policy>, String> {
    Ok(Spec::parse(spec)?.build())
}

/// The knob grid a tuning run searches for the resource-aware rule: advert discount, local
/// commitment horizon, offer margin and idle-first. Forty-eight points.
pub fn tuning_grid() -> Vec<String> {
    let mut out = Vec::new();
    for stale in ["0", "0.5", "1", "2"] {
        for commit in [0, 30, 120] {
            for margin in [0, 10] {
                for idle in [1, 0] {
                    out.push(format!(
                        "resource_aware[stale={stale},commit={commit},margin={margin},idle={idle}]"
                    ));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use oal_contract::estimate::placement_menu;
    use oal_contract::testutil::{chosen, sample_record};
    use oal_contract::{AttemptState, AttemptView, Dur, PeerAlias};

    fn remenu(r: &mut LocalRecord) {
        r.candidates = placement_menu(r).0;
    }

    fn offer(p: u8) -> Action {
        Action::Offer {
            peer: PeerAlias(p),
            duplicate: false,
        }
    }

    #[test]
    fn edf_runs_here_when_idle_and_otherwise_follows_the_pull() {
        let mut r = sample_record();
        r.own.busy = 0;
        r.own.backlog = Dur::ZERO;
        remenu(&mut r);
        assert_eq!(chosen(&r, EdfPull.decide(&r)), Some(Action::RunLocal));
        let mut r = sample_record();
        r.peers[0].advert.as_mut().unwrap().spare_slots = 1;
        remenu(&mut r);
        assert_eq!(chosen(&r, EdfPull.decide(&r)), Some(offer(1)));
        for p in &mut r.peers {
            p.advert.as_mut().unwrap().spare_slots = 0;
        }
        remenu(&mut r);
        assert_eq!(chosen(&r, EdfPull.decide(&r)), Some(Action::Defer));
    }

    #[test]
    fn earliest_delivery_offers_when_sooner_and_defers_a_busy_queue() {
        // Local staging 190 s, both peers 66 s.
        let r = sample_record();
        let mut p = EarliestDelivery::new(Knobs::default());
        assert_eq!(chosen(&r, p.decide(&r)), Some(offer(0)));
        // No peer offers: the busy local queue is deferred with commit = 0 ...
        let mut r2 = r.clone();
        for pv in &mut r2.peers {
            pv.advert = None;
        }
        remenu(&mut r2);
        assert_eq!(chosen(&r2, p.decide(&r2)), Some(Action::Defer));
        // ... and committed with a long commitment horizon.
        let mut q = EarliestDelivery::new(Knobs::parse("commit=600").unwrap());
        assert_eq!(chosen(&r2, q.decide(&r2)), Some(Action::RunLocal));
    }

    #[test]
    fn an_old_advert_is_discounted_by_age() {
        // Peer 0 looks idle but its advert is 90 s old; peer 1 has a fresh 50 s backlog.
        let mut r = sample_record();
        r.now = Time::secs(100);
        {
            let a = r.peers[0].advert.as_mut().unwrap();
            a.sampled = Time::secs(10);
            a.received = Time::secs(10);
        }
        {
            let a = r.peers[1].advert.as_mut().unwrap();
            a.sampled = Time::secs(98);
            a.received = Time::secs(98);
            a.backlog = Dur::secs(50);
        }
        r.own.backlog = Dur::secs(300);
        remenu(&mut r);
        let mut trusting = EarliestDelivery::new(Knobs::parse("stale=0").unwrap());
        assert_eq!(chosen(&r, trusting.decide(&r)), Some(offer(0)));
        let mut wary = EarliestDelivery::new(Knobs::parse("stale=1,fresh=10").unwrap());
        assert_eq!(chosen(&r, wary.decide(&r)), Some(offer(1)));
    }

    #[test]
    fn a_missing_receipt_is_queried_then_duplicated_at_the_retry_deadline() {
        let mut r = sample_record();
        r.attempts.push(AttemptView {
            peer: Some(PeerAlias(0)),
            sent: Time::secs(0),
            state: AttemptState::Unknown,
            evidence_at: None,
            query_pending: false,
        });
        r.job.copies_outstanding = 1;
        remenu(&mut r);
        let mut p = EarliestDelivery::new(Knobs::default());
        assert_eq!(
            chosen(&r, p.decide(&r)),
            Some(Action::Query { peer: PeerAlias(0) })
        );
        r.trigger = Trigger::RetryDeadline;
        let got = chosen(&r, p.decide(&r)).unwrap();
        assert!(
            matches!(
                got,
                Action::Offer {
                    duplicate: true,
                    ..
                } | Action::RunLocal
            ),
            "{got:?}"
        );
    }

    #[test]
    fn resource_aware_avoids_local_work_near_the_reserve() {
        let mut r = sample_record();
        r.own.busy = 0;
        r.own.backlog = Dur::ZERO;
        // Faster here than at either peer.
        r.own.service = Dur::secs(30);
        r.own.reserve_ppm = 200_000;
        r.own.soc_ppm = Some(900_000);
        remenu(&mut r);
        let mut p = ResourceAware::new(Knobs::default());
        assert_eq!(chosen(&r, p.decide(&r)), Some(Action::RunLocal));
        r.own.soc_ppm = Some(190_000);
        assert!(matches!(
            chosen(&r, p.decide(&r)),
            Some(Action::Offer { .. })
        ));
        // Unsensed battery: identical to earliest delivery.
        r.own.soc_ppm = None;
        let mut e = EarliestDelivery::new(Knobs::default());
        assert_eq!(p.decide(&r), e.decide(&r));
    }

    #[test]
    fn zero_penalties_decide_as_earliest_delivery_even_at_either_limit() {
        let mut r = sample_record();
        r.own.busy = 0;
        r.own.backlog = Dur::ZERO;
        r.own.service = Dur::secs(30);
        r.own.reserve_ppm = 200_000;
        r.own.hot_limit_mk = 330_000;
        let zero = Knobs::parse("soc_pen=0,temp_pen=0").unwrap();
        let mut e = EarliestDelivery::new(zero);
        let mut p = ResourceAware::new(zero);
        // At and below the reserve, at and above the hot limit, and both together.
        for (soc, temp) in [
            (200_000, 300_000),
            (150_000, 300_000),
            (900_000, 330_000),
            (900_000, 340_000),
            (150_000, 340_000),
        ] {
            r.own.soc_ppm = Some(soc);
            r.own.temp_mk = Some(temp);
            remenu(&mut r);
            assert_eq!(p.decide(&r), e.decide(&r), "soc {soc} temp {temp}");
            assert_eq!(chosen(&r, p.decide(&r)), Some(Action::RunLocal));
        }
        // A positive knob still forbids local work past its own limit, and only its own.
        r.own.soc_ppm = Some(150_000);
        r.own.temp_mk = Some(300_000);
        remenu(&mut r);
        let mut energy = ResourceAware::new(Knobs::parse("soc_pen=60,temp_pen=0").unwrap());
        assert!(matches!(
            chosen(&r, energy.decide(&r)),
            Some(Action::Offer { .. })
        ));
        let mut thermal = ResourceAware::new(Knobs::parse("soc_pen=0,temp_pen=60").unwrap());
        assert_eq!(chosen(&r, thermal.decide(&r)), Some(Action::RunLocal));
    }

    #[test]
    fn specs_parse_round_trip_and_reject_errors() {
        let s = Spec::parse("resource_aware[stale=0.5,commit=30]+no_fresh").unwrap();
        assert_eq!(s.knobs.unwrap().stale_ppm, 500_000);
        assert_eq!(s.ablations, vec![Ablation::NoFreshness]);
        let c = s.canonical();
        assert_eq!(
            Spec::parse(&c).unwrap(),
            Spec {
                knobs: Some(s.knobs.unwrap()),
                ..s.clone()
            }
        );
        assert!(Spec::parse("oracle").is_err());
        assert!(Spec::parse("edf_pull[stale=1]").is_err());
        assert!(Spec::parse("earliest_delivery[warp=1]").is_err());
        assert!(Spec::parse("earliest_delivery+no_sense").is_err());
        for n in RULES {
            assert_eq!(by_spec(n).unwrap().name(), n);
        }
        assert_eq!(tuning_grid().len(), 48);
        for g in tuning_grid() {
            assert!(by_spec(&g).is_ok(), "{g}");
        }
    }
}
