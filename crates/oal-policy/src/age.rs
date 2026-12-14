//! The age-tuned strongest rule `R*_age` of protocol OAL-CPU-01, section 4 ("Strong-rule
//! preparation").
//!
//! The frozen strongest rule `R*` is `edf_pull` (`experiments/program/frozen/rstar.json`). Its
//! only time-valued judgment of a remote placement is the predicted ground receipt it checks
//! against the deadline: it skips a neighbour whose estimate misses the deadline while waiting
//! here would meet it. `edf_pull_age[b=B]` adds the protocol's freshness penalty to that remote
//! placement score,
//!
//! ```text
//! penalty = B × S × min(age / 90 s, 1)
//! ```
//!
//! where `age` is the offer's information age (the advert's age at the decision, as the
//! candidate estimate gives it) and `S` the reference service time the neighbour advertises
//! (its time for one reference job; the node's own when the advert's is unbounded). The penalty
//! delays the offer's predicted receipt, so a stale advert can turn an offer that meets the
//! deadline into one that does not, and the rule then keeps the job here when that meets. With
//! `B = 0` the rule is `edf_pull` decision for decision (tested below and, on engine records, in
//! `oal-conformance/tests/prereg_c.rs`). Everything else, including the most-free-slots ranking
//! and its alias tie-break, is `edf_pull`'s.
//!
//! Specs: `edf_pull_age[b=0.5]`, optionally followed by record ablations,
//! `edf_pull_age[b=1]+no_fresh`. `B` is a decimal number of reference service times in
//! `[0, 100]`, stored in thousandths.

use crate::ablation::{Ablated, Ablation};
use oal_contract::{Action, Candidate, Choice, Dur, LocalRecord, Policy, Time};

/// The base name of the age-tuned rule.
pub const NAME: &str = "edf_pull_age";

/// The rule `R*_age` extends: `edf_pull_age[b=0]` is this rule decision for decision. `R*_age`
/// is the age extension of the frozen `R*` only while the frozen `rstar` is this spec;
/// `oal-judgment` and `oal.program.c_judgment` refuse any other.
pub const BASE: &str = "edf_pull";

/// The age at which the penalty reaches its full size.
pub const FULL_AGE: Dur = Dur::secs(90);

/// The four penalty sizes the protocol compares, in thousandths of a reference service time.
pub const GRID_MILLI: [u32; 4] = [0, 500, 1000, 2000];

/// `edf_pull` with a freshness penalty on remote placements.
#[derive(Clone, Debug)]
pub struct EdfPullAge {
    /// Penalty size in thousandths of a reference service time.
    pub b_milli: u32,
    name: String,
}

impl EdfPullAge {
    pub fn new(b_milli: u32) -> EdfPullAge {
        EdfPullAge {
            b_milli,
            name: spec_name(b_milli),
        }
    }

    /// The penalty on an offer, from its information age and the peer's advertised service.
    pub fn penalty(&self, r: &LocalRecord, c: &Candidate) -> Dur {
        if self.b_milli == 0 {
            return Dur::ZERO;
        }
        let Some(age) = c.estimate.info_age else {
            return Dur::ZERO;
        };
        let service = c
            .action
            .peer()
            .and_then(|a| r.peer(a))
            .and_then(|p| p.advert.as_ref())
            .map(|a| a.service)
            .filter(|s| *s != Dur::MAX)
            .unwrap_or(r.own.service);
        if service == Dur::MAX {
            return Dur::MAX;
        }
        let frac = age.0.clamp(0, FULL_AGE.0) as i128; // in µs of FULL_AGE
        let us = service.0.max(0) as i128 * self.b_milli as i128 * frac / 1000 / FULL_AGE.0 as i128;
        Dur(i64::try_from(us).unwrap_or(i64::MAX))
    }
}

/// The canonical spec of the rule with penalty `b_milli`.
pub fn spec_name(b_milli: u32) -> String {
    let whole = b_milli / 1000;
    let frac = b_milli % 1000;
    if frac == 0 {
        format!("{NAME}[b={whole}]")
    } else {
        let f = format!("{frac:03}");
        format!("{NAME}[b={whole}.{}]", f.trim_end_matches('0'))
    }
}

/// The estimated ground receipt of a candidate, as `edf_pull` computes it: deadline minus slack
/// when the route is known, otherwise the staging time, otherwise the finish time.
fn delivery(r: &LocalRecord, c: &Candidate) -> Option<Time> {
    let e = &c.estimate;
    match e.slack {
        Some(s) => r.job.deadline.checked_sub(s),
        None => e.staged.or(e.finish),
    }
}

impl Policy for EdfPullAge {
    fn name(&self) -> &str {
        &self.name
    }

    fn decide(&mut self, r: &LocalRecord) -> Choice {
        // Line for line `rules::EdfPull::decide`, with the penalty added to the remote score.
        let local = r.candidates.iter().find(|c| c.action == Action::RunLocal);
        let idle = r.own.busy < r.own.workers && r.own.queue_len == 0;
        if idle {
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
            let pen = self.penalty(r, c);
            let meets = delivery(r, c).is_none_or(|t| {
                t.checked_add(pen)
                    .is_some_and(|late| late <= r.job.deadline)
            });
            if !meets && local_meets {
                continue;
            }
            if best.is_none_or(|(f, _)| free > f) {
                best = Some((free, c.id));
            }
        }
        match best {
            Some((_, id)) => Choice::pick(id),
            None => Choice {
                candidate: r
                    .candidates
                    .iter()
                    .find(|c| c.action == Action::Defer)
                    .map(|c| c.id),
                confidence: None,
            },
        }
    }
}

/// True when `spec` names the age-tuned rule (with or without knobs and ablations).
pub fn is_spec(spec: &str) -> bool {
    let head = spec.split('+').next().unwrap_or_default().trim();
    head == NAME || head.starts_with(&format!("{NAME}["))
}

/// Parses `edf_pull_age[b=B]+ablation...`.
pub fn parse(spec: &str) -> Result<(u32, Vec<Ablation>), String> {
    let mut parts = spec.split('+');
    let head = parts.next().unwrap_or_default().trim();
    let b_milli = if head == NAME {
        0
    } else {
        let inner = head
            .strip_prefix(&format!("{NAME}["))
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| format!("`{spec}` is not {NAME}[b=B]"))?;
        let v = inner
            .trim()
            .strip_prefix("b=")
            .ok_or_else(|| format!("`{spec}`: the only knob is b"))?;
        let b: f64 = v.trim().parse().map_err(|e| format!("`{spec}`: b: {e}"))?;
        if !(0.0..=100.0).contains(&b) {
            return Err(format!("`{spec}`: b must lie in [0, 100]"));
        }
        (b * 1000.0).round() as u32
    };
    let ablations = parts
        .map(|a| Ablation::parse(a.trim()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((b_milli, ablations))
}

/// A fresh policy for an age-tuned spec.
pub fn by_spec(spec: &str) -> Result<Box<dyn Policy>, String> {
    let (b, ablations) = parse(spec)?;
    let base: Box<dyn Policy> = Box::new(EdfPullAge::new(b));
    Ok(if ablations.is_empty() {
        base
    } else {
        Box::new(Ablated::new(base, ablations))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::EdfPull;
    use oal_contract::estimate::placement_menu;
    use oal_contract::testutil::sample_record;
    use oal_contract::{PeerAlias, Trigger};

    fn remenu(r: &mut LocalRecord) {
        r.candidates = placement_menu(r).0;
    }

    /// E busy, two peers: p0 fresh and moderately loaded, p1 advertising more free slots with
    /// an advert `age_s` old. Results wait for the 600-630 s contact.
    fn record(now_s: i64, age_s: i64) -> LocalRecord {
        let mut r = sample_record();
        r.trigger = Trigger::Release;
        r.now = Time::secs(now_s);
        r.due = r.now;
        r.own.busy = 1;
        r.own.backlog = Dur::secs(60);
        r.own.service = Dur::secs(60);
        for (i, p) in r.peers.iter_mut().enumerate() {
            let a = p.advert.as_mut().unwrap();
            let at = Time::secs(now_s - if i == 1 { age_s } else { 2 });
            a.sampled = at;
            a.received = at;
            a.spare_slots = if i == 1 { 2 } else { 1 };
            p.last_heard = Some(at);
        }
        remenu(&mut r);
        r
    }

    #[test]
    fn zero_penalty_is_edf_pull() {
        let mut variants = vec![sample_record()];
        for now in [0, 100, 400, 520, 560, 590] {
            for age in [0, 2, 30, 90, 180] {
                let mut r = record(now, age);
                variants.push(r.clone());
                r.own.busy = 0;
                remenu(&mut r);
                variants.push(r.clone());
                r.own.busy = 1;
                r.peers[0].pending = 1;
                remenu(&mut r);
                variants.push(r);
            }
        }
        for r in &variants {
            assert_eq!(
                EdfPullAge::new(0).decide(r),
                EdfPull.decide(r),
                "{}",
                r.now.0
            );
            assert_eq!(by_spec(NAME).unwrap().decide(r), EdfPull.decide(r));
        }
    }

    #[test]
    fn a_positive_penalty_changes_a_remote_choice_only_when_the_advert_is_stale() {
        // At 540 s the stale peer's offer stages before the contact and meets the deadline;
        // a 90-s-old advert with b = 0.5 adds 30 s and misses it, while running here meets.
        let offer = |p: u8| Action::Offer {
            peer: PeerAlias(p),
            duplicate: false,
        };
        let pick = |pol: &mut dyn Policy, r: &LocalRecord| {
            pol.decide(r)
                .candidate
                .map(|i| r.candidates[i as usize].action)
        };
        let stale = record(450, 90);
        assert_eq!(pick(&mut EdfPull, &stale), Some(offer(1)));
        assert_eq!(pick(&mut EdfPullAge::new(0), &stale), Some(offer(1)));
        assert_eq!(pick(&mut EdfPullAge::new(500), &stale), Some(offer(0)));
        assert_eq!(pick(&mut EdfPullAge::new(2000), &stale), Some(offer(0)));
        // The same advert 2 s old keeps the offer for every penalty in the grid.
        let fresh = record(450, 2);
        for b in GRID_MILLI {
            assert_eq!(pick(&mut EdfPullAge::new(b), &fresh), Some(offer(1)));
        }
    }

    #[test]
    fn the_penalty_grows_with_age_up_to_ninety_seconds() {
        let r = record(450, 45);
        let c = r
            .candidates
            .iter()
            .find(|c| c.action.peer() == Some(PeerAlias(1)))
            .unwrap();
        assert_eq!(EdfPullAge::new(1000).penalty(&r, c), Dur::secs(30));
        let r = record(450, 180);
        let c = r
            .candidates
            .iter()
            .find(|c| c.action.peer() == Some(PeerAlias(1)))
            .unwrap();
        assert_eq!(EdfPullAge::new(2000).penalty(&r, c), Dur::secs(120));
        assert_eq!(EdfPullAge::new(0).penalty(&r, c), Dur::ZERO);
    }

    #[test]
    fn specs_parse_and_name_themselves() {
        assert_eq!(parse("edf_pull_age").unwrap(), (0, vec![]));
        assert_eq!(parse("edf_pull_age[b=0.5]").unwrap(), (500, vec![]));
        assert_eq!(
            parse("edf_pull_age[b=2]+no_fresh").unwrap(),
            (2000, vec![Ablation::NoFreshness])
        );
        assert!(parse("edf_pull_age[c=1]").is_err());
        assert!(parse("edf_pull_age[b=-1]").is_err());
        assert!(is_spec("edf_pull_age[b=1]+no_msgs"));
        assert!(!is_spec("edf_pull"));
        for b in GRID_MILLI {
            let n = spec_name(b);
            assert_eq!(parse(&n).unwrap().0, b);
            assert_eq!(by_spec(&n).unwrap().name(), n);
        }
        assert_eq!(spec_name(500), "edf_pull_age[b=0.5]");
        assert_eq!(
            by_spec("edf_pull_age[b=1]+no_msgs").unwrap().name(),
            "edf_pull_age[b=1]+no_msgs"
        );
    }
}
