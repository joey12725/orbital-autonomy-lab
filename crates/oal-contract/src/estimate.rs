//! The local estimator and the placement menu.
//!
//! Every function here is a pure function of a [`LocalRecord`]. The engine builds the menu by
//! calling [`placement_menu`] on the record it has just assembled from the node's knowledge, so
//! an estimate cannot use anything the node does not know. The estimates assume the peer serves
//! its queue in arrival order, that unknown jobs ahead of this one need the same service as this
//! one, and that offers are accepted at once. They are exact for the 24-job fixture.
//!
//! Estimation is total: every function here returns for every record, and all time arithmetic
//! is checked. A span the engine reports as `Dur::MAX` (a paused, shed or stalled worker's
//! `service` and `backlog`, own or advertised) is unbounded, and anything derived from it is
//! absent (`None`), never a time near the end of the representable range. What the menu shows:
//!
//! - **Paused self** (compute scale 0 in nominal mode, for example a `Throttle` to 0 or a payload
//!   shed at the power reserve): `RunLocal` stays on the menu, because committing the job to the
//!   local queue is still physically allowed and it runs when the scale returns. Its `finish`,
//!   `staged` and `slack` are absent. Its energy saturates at `u64::MAX` when the payload draw
//!   is nonzero: unbounded service at that draw. In limited or safe mode `RunLocal` is not
//!   offered at all.
//! - **Paused peer** (an advert with unbounded `service` or `backlog`, for example a neighbour in
//!   safe mode): the offer stays on the menu while the advert shows workers, because the peer
//!   can still accept and buffer the input. Its `finish`, `staged` and `slack` are absent; its
//!   `info_age` and transfer energy are present.
//! - **Undeliverable**: `slack` is absent when no ground route is known, or when the route is
//!   the node's own contacts and the result would be staged too late for every known contact to
//!   carry it before it closes.

use crate::decision::{Action, Candidate, Estimate};
use crate::ids::PeerAlias;
use crate::record::{
    Advert, AttemptState, LinkState, LocalRecord, Mode, PeerView, MAX_CANDIDATES,
    REFERENCE_JOB_WORK,
};
use crate::time::{Dur, Time};

/// Where a node would send a finished result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// This node holds the earliest ground contact it knows of.
    Local { eta: Time },
    /// A neighbour advertises an earlier return.
    Peer {
        alias: PeerAlias,
        eta: Time,
        hops: u8,
    },
    /// No ground return is known.
    Unknown,
}

impl Route {
    /// The expected ground contact time, if any.
    pub fn eta(&self) -> Option<Time> {
        match *self {
            Route::Local { eta } | Route::Peer { eta, .. } => Some(eta),
            Route::Unknown => None,
        }
    }
}

/// Longest route, in hops, a node accepts. Routes are distance vectors; with poisoned reverse
/// and this bound a stale route dies out in a bounded number of advert exchanges.
pub const MAX_ROUTE_HOPS: u8 = 16;

/// The fixed result routing rule, shared by the engine and the estimator: the earliest known
/// ground return, then the fewest hops, then the node itself, then the lowest alias.
/// `peers` yields `(alias, advertised eta, advertised hops)` for neighbours with a dated advert.
/// A route longer than [`MAX_ROUTE_HOPS`] is ignored.
pub fn choose_route(
    own_eta: Option<Time>,
    peers: impl IntoIterator<Item = (PeerAlias, Time, u8)>,
) -> Route {
    let mut best = match own_eta {
        Some(eta) => Route::Local { eta },
        None => Route::Unknown,
    };
    let key = |r: &Route| match *r {
        Route::Local { eta } => Some((eta, 0u16, 0u16)),
        Route::Peer { alias, eta, hops } => Some((eta, hops as u16, 1 + alias.0 as u16)),
        Route::Unknown => None,
    };
    for (alias, eta, hops) in peers {
        if hops >= MAX_ROUTE_HOPS {
            continue;
        }
        let cand = Route::Peer {
            alias,
            eta,
            hops: hops + 1,
        };
        match (key(&cand), key(&best)) {
            (Some(c), Some(b)) if c < b => best = cand,
            (Some(_), None) => best = cand,
            _ => {}
        }
    }
    best
}

/// The opening time of the node's earliest ground contact that has not closed. This is the
/// value a node advertises as its own `ground_eta`; it is not clamped to `now`, so a node in
/// its contact and a neighbour that learned the same contact from an advert compare equal and
/// the hop count decides.
pub fn own_eta(r: &LocalRecord) -> Option<Time> {
    r.forecasts
        .iter()
        .filter(|f| f.closes >= r.now)
        .map(|f| f.opens)
        .min()
}

/// The routing decision this node would make now.
pub fn route(r: &LocalRecord) -> Route {
    choose_route(
        own_eta(r),
        // As in the engine, a neighbour carries a result only while its link is up.
        r.peers
            .iter()
            .filter(|p| p.link == LinkState::Up)
            .filter_map(|p| {
                let a = p.advert.as_ref()?;
                Some((p.alias, a.ground_eta?, a.ground_hops))
            }),
    )
}

/// Service time for `work` units at `per_ref` per reference job, rounded up.
pub fn service_for(work: u64, per_ref: Dur) -> Dur {
    let us = (work as u128 * per_ref.0.max(0) as u128).div_ceil(REFERENCE_JOB_WORK as u128);
    Dur(i64::try_from(us).unwrap_or(i64::MAX))
}

/// `d / k` rounded up, for a non-negative span and a positive divisor.
fn ceil_div(d: Dur, k: i64) -> Dur {
    let (a, k) = (d.0.max(0), k.max(1));
    Dur(a / k + i64::from(a % k != 0))
}

fn xfer(bytes: u64, rate: u64) -> Option<Dur> {
    Dur::for_bytes(bytes, rate)
}

fn energy_uj(mw: u32, d: Dur) -> u64 {
    // mW x us = nJ; divide by 1000 for uJ, rounding up. Saturates rather than wraps.
    u64::try_from((mw as u128 * d.0.max(0) as u128).div_ceil(1000)).unwrap_or(u64::MAX)
}

/// A paused, shed or stalled service is reported as `Dur::MAX`, meaning unbounded. It has no
/// finite estimate: callers get `None`, never a huge time.
fn bounded(d: Dur) -> Option<Dur> {
    (d != Dur::MAX).then_some(d)
}

/// True for an attempt that still counts as an outstanding copy.
pub fn is_live(state: AttemptState) -> bool {
    matches!(state, AttemptState::Unknown | AttemptState::Confirmed)
}

/// Staging time for a result finished at this node at `finish`.
fn staged_here(r: &LocalRecord, finish: Time) -> Option<Time> {
    match route(r) {
        Route::Local { .. } => Some(finish),
        Route::Peer { alias, .. } => {
            let p = r.peer(alias)?;
            finish
                .checked_add(xfer(r.job.result_bytes, p.rate_out)?)?
                .checked_add(p.delay)
        }
        Route::Unknown => None,
    }
}

/// Staging time for a result finished at peer `p` at `finish`.
fn staged_at_peer(r: &LocalRecord, p: &PeerView, finish: Time) -> Option<Time> {
    let mine = route(r);
    let theirs = p
        .advert
        .as_ref()
        .and_then(|a| Some((a.ground_eta?, a.ground_hops)));
    let mine_key = match mine {
        Route::Local { eta } => Some((eta, 0u8)),
        Route::Peer { eta, hops, .. } => Some((eta, hops)),
        Route::Unknown => None,
    };
    match (theirs, mine_key) {
        // The peer's own route is at least as good: the result stays on its side.
        (Some((eta, hops)), m)
            if m.is_none_or(|(me, mh)| (eta, hops) < (me, mh.saturating_add(1))) =>
        {
            let per_hop = xfer(r.job.result_bytes, p.rate_in)?.checked_add(p.delay)?;
            finish.checked_add(per_hop.checked_mul(hops as i64)?)
        }
        // The result comes back through this node.
        (_, Some(_)) => {
            let back = finish
                .checked_add(xfer(r.job.result_bytes, p.rate_in)?)?
                .checked_add(p.delay)?;
            staged_here(r, back)
        }
        _ => None,
    }
}

/// When a result staged at this node at `staged` reaches ground over one of the node's own
/// forecast contacts: the end of its transfer in the contact that finishes it earliest, among
/// the contacts that hold the whole transfer between `max(staged, opens)` and their close. A
/// transfer that would end exactly at the close counts. `None` when no known contact can carry
/// it, including a contact with no forecast rate. The estimate never assumes a transfer resumes
/// across contacts: whether it may is a protocol setting the record does not carry.
fn own_delivery(r: &LocalRecord, staged: Time) -> Option<Time> {
    r.forecasts
        .iter()
        .filter_map(|f| {
            let end = staged
                .max(f.opens)
                .checked_add(xfer(r.job.result_bytes, f.rate)?)?;
            (end <= f.closes).then_some(end)
        })
        .min()
}

/// Deadline minus the estimated ground receipt of a result staged at `staged`. `None` means
/// undeliverable on current knowledge: no route is known, or the route is this node's own
/// contacts and none of them can still carry the result. A neighbour's advertised return carries
/// an opening time and no close, so a result handed to it is assumed to go at that opening.
fn slack(r: &LocalRecord, staged: Option<Time>) -> Option<Dur> {
    let staged = staged?;
    let delivery = match route(r) {
        Route::Local { .. } => own_delivery(r, staged)?,
        Route::Peer { eta, .. } => staged.max(eta),
        Route::Unknown => return None,
    };
    r.job.deadline.checked_since(delivery)
}

/// Estimates one action from the record alone.
pub fn estimate(r: &LocalRecord, action: &Action) -> Estimate {
    match *action {
        Action::RunLocal => {
            let own = &r.own;
            let idle = own.busy < own.workers && own.queue_len == 0;
            // A paused, shed or stalled node reports unbounded service: no finish time then.
            let start = if idle {
                Some(r.now)
            } else {
                bounded(own.backlog)
                    .and_then(|b| r.now.checked_add(ceil_div(b, own.workers.max(1) as i64)))
            };
            let finish = start
                .zip(bounded(own.service))
                .and_then(|(s, svc)| s.checked_add(svc));
            let staged = finish.and_then(|f| staged_here(r, f));
            Estimate {
                finish,
                staged,
                slack: slack(r, staged),
                info_age: Some(Dur::ZERO),
                energy_uj: energy_uj(own.payload_mw, own.service),
                displaces_local: !idle,
            }
        }
        Action::Offer { peer, .. } => offer_estimate(r, peer),
        Action::Query { peer } => {
            let age = r
                .attempts
                .iter()
                .filter(|a| a.peer == Some(peer))
                .map(|a| r.now.saturating_since(a.evidence_at.unwrap_or(a.sent)))
                .min();
            Estimate {
                info_age: age,
                ..Estimate::default()
            }
        }
        Action::Defer | Action::Procedure(_) => Estimate::default(),
    }
}

fn offer_estimate(r: &LocalRecord, alias: PeerAlias) -> Estimate {
    let Some(p) = r.peer(alias) else {
        return Estimate::default();
    };
    let mut est = Estimate {
        energy_uj: xfer(r.job.input_bytes, p.rate_out).map_or(0, |d| energy_uj(r.own.radio_mw, d)),
        ..Estimate::default()
    };
    let Some(adv) = p.advert.as_ref() else {
        return est;
    };
    est.info_age = Some(r.now.saturating_since(adv.sampled));
    let calc = || -> Option<Time> {
        let w = adv.workers.max(1) as i64;
        // Checked throughout: a stalled or shed peer advertises unbounded backlog and service.
        let svc = service_for(r.job.work, bounded(adv.service)?);
        let step = ceil_div(svc, w);
        let handshake = p.delay.checked_mul(2)?;
        let mut free = r.now.max(
            adv.sampled
                .checked_add(ceil_div(bounded(adv.backlog)?, w))?,
        );
        let others = adv.reserved.saturating_sub(p.inflight) as i64;
        free = free.checked_add(step.checked_mul(others)?)?;
        let mut link = r.now;
        let queue = |link: &mut Time, free: &mut Time, n: u8, total: u64, hs: Dur| -> Option<()> {
            if n == 0 {
                return Some(());
            }
            let per = total / n as u64;
            let first = per + total % n as u64;
            for k in 0..n {
                let bytes = if k == 0 { first } else { per };
                *link = link
                    .checked_add(hs)?
                    .checked_add(xfer(bytes, p.rate_out)?)?;
                let start = link.checked_add(p.delay)?.max(*free);
                *free = start.checked_add(step)?;
            }
            Some(())
        };
        queue(
            &mut link,
            &mut free,
            p.inflight,
            p.out_queue_bytes,
            Dur::ZERO,
        )?;
        queue(&mut link, &mut free, p.pending, p.pending_bytes, handshake)?;
        link = link
            .checked_add(handshake)?
            .checked_add(xfer(r.job.input_bytes, p.rate_out)?)?;
        let start = link.checked_add(p.delay)?.max(free);
        start.checked_add(svc)
    };
    if let Some(finish) = calc() {
        est.finish = Some(finish);
        est.staged = staged_at_peer(r, p, finish);
        est.slack = slack(r, est.staged);
    }
    est
}

/// The latest time this node could start sending the job in hand to a peer that has no live
/// attempt for it and still have the result back here by the ground contact it expects. `None`
/// when no such peer or no contact is known, or when even an offer sent now would miss it. The
/// engine sets its retry-deadline timer from this.
///
/// The peer's finish time follows the queue model of the offer estimate exactly
/// ([`finish_at_peer`]): the advertised backlog, the reservations of other holders, and this
/// node's own transfers and outbox entries for that peer all come first. That finish time never
/// decreases as the offer is sent later, so the latest feasible start is found by bisection
/// over whole microseconds between now and the contact.
pub fn last_feasible_start(r: &LocalRecord) -> Option<Time> {
    let eta = route(r).eta()?;
    let mut best: Option<Time> = None;
    for p in &r.peers {
        if p.link != LinkState::Up || has_live_attempt(r, p.alias) {
            continue;
        }
        let Some(adv) = p.advert.as_ref() else {
            continue;
        };
        // The result must be back at this node by the contact: its transfer and the delay.
        let Some(due) = xfer(r.job.result_bytes, p.rate_in)
            .and_then(|back| back.checked_add(p.delay))
            .and_then(|back| eta.checked_sub(back))
        else {
            continue;
        };
        let feasible = |t0: Time| finish_at_peer(r, p, adv, t0).is_some_and(|f| f <= due);
        if !feasible(r.now) {
            continue;
        }
        // The finish is never before the offer is sent, so no start after `due` is feasible.
        let (mut lo, mut hi) = (r.now.0, due.0.max(r.now.0));
        while lo < hi {
            let mid = (lo as i128 + (hi as i128 - lo as i128 + 1) / 2) as i64;
            if feasible(Time(mid)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let latest = Time(lo);
        best = Some(best.map_or(latest, |b| b.max(latest)));
    }
    best
}

/// When the job in hand would finish at peer `p` if this node began offering it at `t0`, no
/// earlier than now: the queue model of the offer estimate with the link clock started at `t0`.
/// The peer's workers are free, as known now, after its dated backlog and the reservations
/// held for other holders; this node's accepted transfers and outbox entries for the peer go
/// ahead of the job, each with its handshake, and each takes a worker for one service time.
/// `None` when the peer advertises unbounded service or backlog, or the arithmetic would
/// overflow. At `t0 = now` it equals the offer estimate's `finish`.
fn finish_at_peer(r: &LocalRecord, p: &PeerView, adv: &Advert, t0: Time) -> Option<Time> {
    let w = adv.workers.max(1) as i64;
    let svc = service_for(r.job.work, bounded(adv.service)?);
    let step = ceil_div(svc, w);
    let handshake = p.delay.checked_mul(2)?;
    let mut free = r.now.max(
        adv.sampled
            .checked_add(ceil_div(bounded(adv.backlog)?, w))?,
    );
    let others = adv.reserved.saturating_sub(p.inflight) as i64;
    free = free.checked_add(step.checked_mul(others)?)?;
    let mut link = t0;
    let mut queue = |n: u8, total: u64, hs: Dur| -> Option<()> {
        if n == 0 {
            return Some(());
        }
        let per = total / n as u64;
        let first = per + total % n as u64;
        for k in 0..n {
            let bytes = if k == 0 { first } else { per };
            link = link
                .checked_add(hs)?
                .checked_add(xfer(bytes, p.rate_out)?)?;
            let start = link.checked_add(p.delay)?.max(free);
            free = start.checked_add(step)?;
        }
        Some(())
    };
    queue(p.inflight, p.out_queue_bytes, Dur::ZERO)?;
    queue(p.pending, p.pending_bytes, handshake)?;
    link = link
        .checked_add(handshake)?
        .checked_add(xfer(r.job.input_bytes, p.rate_out)?)?;
    let start = link.checked_add(p.delay)?.max(free);
    start.checked_add(svc)
}

fn has_live_attempt(r: &LocalRecord, alias: PeerAlias) -> bool {
    r.attempts
        .iter()
        .any(|a| a.peer == Some(alias) && is_live(a.state))
}

/// The placement menu for a record, in a fixed order: run here, offers by alias (to linked
/// peers with a valid advert showing workers and no live attempt for the job), queries by
/// alias, defer. Returns the candidates (estimates filled in) and how many entries did not fit.
/// `Defer` is always present.
pub fn placement_menu(r: &LocalRecord) -> (Vec<Candidate>, usize) {
    let copies = r.job.copies_outstanding;
    let under_lease = copies < r.own.lease;
    let local_live = r
        .attempts
        .iter()
        .any(|a| a.peer.is_none() && is_live(a.state));
    let mut actions = Vec::new();
    // Limited and safe configurations keep the payload off new work: only nominal runs here.
    if r.own.workers > 0 && r.own.mode == Mode::Nominal && under_lease && !local_live {
        actions.push(Action::RunLocal);
    }
    if under_lease {
        for p in &r.peers {
            // Offers go only to peers that advertise workers: the protocol sends an offer only
            // against advertised capacity.
            let workers = p.advert.as_ref().is_some_and(|a| a.workers > 0);
            if p.link == LinkState::Up && workers && !has_live_attempt(r, p.alias) {
                actions.push(Action::Offer {
                    peer: p.alias,
                    duplicate: copies > 0,
                });
            }
        }
    }
    let mut queried = Vec::new();
    for a in &r.attempts {
        let Some(peer) = a.peer else { continue };
        let up = r.peer(peer).is_some_and(|p| p.link == LinkState::Up);
        if a.state == AttemptState::Unknown && !a.query_pending && up && !queried.contains(&peer) {
            queried.push(peer);
            actions.push(Action::Query { peer });
        }
    }
    let overflow = (actions.len() + 1).saturating_sub(MAX_CANDIDATES);
    actions.truncate(MAX_CANDIDATES - 1);
    actions.push(Action::Defer);
    let menu = actions
        .into_iter()
        .enumerate()
        .map(|(i, action)| Candidate {
            id: i as u8,
            estimate: estimate(r, &action),
            action,
        })
        .collect();
    (menu, overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::sample_record;

    #[test]
    fn local_estimate_waits_for_own_backlog() {
        let r = sample_record();
        let e = estimate(&r, &Action::RunLocal);
        // Busy until 95 s, then 95 s of service. E holds the return contact.
        assert_eq!(e.finish, Some(Time::secs(190)));
        assert_eq!(e.staged, Some(Time::secs(190)));
        // Delivery at 600 + 1 s against a 630 s deadline.
        assert_eq!(e.slack, Some(Dur::secs(29)));
        assert!(e.displaces_local);
    }

    #[test]
    fn offer_estimate_queues_behind_inflight_work() {
        let mut r = sample_record();
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        // Idle peer: input at 5 s, 60 s of service, 1 s back to this node.
        assert_eq!(e.finish, Some(Time::secs(65)));
        assert_eq!(e.staged, Some(Time::secs(66)));
        assert_eq!(e.info_age, Some(Dur::ZERO));
        // One accepted transfer already on the link: second input at 10 s, peer busy until 65 s.
        r.peers[0].inflight = 1;
        r.peers[0].out_queue_bytes = 5_000_000;
        r.peers[0].advert.as_mut().unwrap().reserved = 1;
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        assert_eq!(e.finish, Some(Time::secs(125)));
        assert_eq!(e.staged, Some(Time::secs(126)));
        // The same job pending in the outbox instead gives the same answer with no delay.
        r.peers[0].inflight = 0;
        r.peers[0].out_queue_bytes = 0;
        r.peers[0].advert.as_mut().unwrap().reserved = 0;
        r.peers[0].pending = 1;
        r.peers[0].pending_bytes = 5_000_000;
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        assert_eq!(e.finish, Some(Time::secs(125)));
    }

    #[test]
    fn offer_estimate_uses_dated_backlog() {
        let mut r = sample_record();
        r.now = Time::secs(485);
        let a = r.peers[0].advert.as_mut().unwrap();
        a.sampled = Time::secs(485);
        a.received = Time::secs(485);
        a.backlog = Dur::secs(60);
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        assert_eq!(e.finish, Some(Time::secs(605)));
        assert_eq!(e.staged, Some(Time::secs(606)));
        assert_eq!(e.slack, Some(Dur::secs(23)));
    }

    #[test]
    fn menu_has_fixed_order_and_defer() {
        let r = sample_record();
        let (menu, overflow) = placement_menu(&r);
        assert_eq!(overflow, 0);
        let actions: Vec<_> = menu.iter().map(|c| c.action).collect();
        assert_eq!(
            actions,
            vec![
                Action::RunLocal,
                Action::Offer {
                    peer: PeerAlias(0),
                    duplicate: false
                },
                Action::Offer {
                    peer: PeerAlias(1),
                    duplicate: false
                },
                Action::Defer
            ]
        );
        assert!(menu.iter().enumerate().all(|(i, c)| c.id as usize == i));
    }

    #[test]
    fn menu_offers_query_and_duplicate_after_missing_receipt() {
        let mut r = sample_record();
        r.attempts.push(crate::record::AttemptView {
            peer: Some(PeerAlias(0)),
            sent: Time::secs(15 * 60),
            state: AttemptState::Unknown,
            evidence_at: None,
            query_pending: false,
        });
        r.job.copies_outstanding = 1;
        let (menu, _) = placement_menu(&r);
        let actions: Vec<_> = menu.iter().map(|c| c.action).collect();
        assert!(actions.contains(&Action::Query { peer: PeerAlias(0) }));
        assert!(actions.contains(&Action::Offer {
            peer: PeerAlias(1),
            duplicate: true
        }));
        assert!(!actions.contains(&Action::Offer {
            peer: PeerAlias(0),
            duplicate: true
        }));
        // The lease of two copies blocks a third.
        r.job.copies_outstanding = 2;
        let (menu, _) = placement_menu(&r);
        assert!(menu
            .iter()
            .all(|c| !matches!(c.action, Action::Offer { .. } | Action::RunLocal)));
    }

    #[test]
    fn unbounded_service_gives_no_estimate_instead_of_overflowing() {
        let mut r = sample_record();
        r.own.service = Dur::MAX;
        r.own.backlog = Dur::MAX;
        assert_eq!(estimate(&r, &Action::RunLocal).finish, None);
        let a = r.peers[0].advert.as_mut().unwrap();
        a.service = Dur::MAX;
        a.backlog = Dur::MAX;
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        assert_eq!((e.finish, e.staged), (None, None));
    }

    #[test]
    fn unbounded_service_is_no_estimate_even_without_overflow() {
        // At the epoch `now + Dur::MAX` does not overflow; it must still not become a time.
        let mut r = sample_record();
        r.now = Time::ZERO;
        r.own.busy = 0;
        r.own.queue_len = 0;
        r.own.service = Dur::MAX;
        let e = estimate(&r, &Action::RunLocal);
        assert_eq!((e.finish, e.staged, e.slack), (None, None, None));
        // The energy estimate saturates instead of wrapping.
        r.own.payload_mw = u32::MAX;
        assert_eq!(estimate(&r, &Action::RunLocal).energy_uj, u64::MAX);
        // A busy node whose backlog is unbounded has no start time either.
        let mut r = sample_record();
        r.own.backlog = Dur::MAX;
        assert_eq!(estimate(&r, &Action::RunLocal).finish, None);
        // A shed peer advertising unbounded service for a small job: no finish, no retry
        // deadline from that peer.
        let mut r = sample_record();
        r.job.work = 1;
        let control = LocalRecord {
            peers: vec![r.peers[0].clone()],
            ..r.clone()
        };
        assert!(last_feasible_start(&control).is_some());
        r.peers[0].advert.as_mut().unwrap().service = Dur::MAX;
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        assert_eq!(e.finish, None);
        let only_unbounded = LocalRecord {
            peers: vec![r.peers[0].clone()],
            ..r.clone()
        };
        assert_eq!(last_feasible_start(&only_unbounded), None);
    }

    #[test]
    fn slack_is_absent_when_the_result_is_staged_after_the_only_contact_closes() {
        // Idle at 560 s, 95 s of service: staged at 655 s. The only contact is 600-630 s.
        let mut r = sample_record();
        r.now = Time::secs(560);
        r.own.busy = 0;
        r.own.backlog = Dur::ZERO;
        r.job.deadline = Time::secs(700);
        let e = estimate(&r, &Action::RunLocal);
        assert_eq!(e.staged, Some(Time::secs(655)));
        assert_eq!(e.slack, None);
        // A later contact that can carry it gives the slack to that contact: 700 - 701 s.
        r.forecasts.push(crate::record::ContactForecast {
            issued: Time::ZERO,
            opens: Time::secs(700),
            closes: Time::secs(730),
            rate: 1_000_000,
        });
        assert_eq!(estimate(&r, &Action::RunLocal).slack, Some(Dur::secs(-1)));
    }

    #[test]
    fn slack_counts_a_transfer_that_ends_exactly_at_the_close() {
        // Staged at 629 s, one second to send: received at 630 s, the close and the deadline.
        let mut r = sample_record();
        r.now = Time::secs(534);
        r.own.busy = 0;
        r.own.backlog = Dur::ZERO;
        let e = estimate(&r, &Action::RunLocal);
        assert_eq!(e.staged, Some(Time::secs(629)));
        assert_eq!(e.slack, Some(Dur::ZERO));
        // One microsecond later the result no longer fits in the contact.
        r.now = Time(534_000_001);
        assert_eq!(estimate(&r, &Action::RunLocal).slack, None);
        // A result larger than the contact can carry is undeliverable, however early.
        let mut r = sample_record();
        r.job.result_bytes = 31_000_000;
        assert_eq!(estimate(&r, &Action::RunLocal).slack, None);
        // So is one over a contact whose rate is not forecast.
        let mut r = sample_record();
        r.forecasts[0].rate = 0;
        assert_eq!(estimate(&r, &Action::RunLocal).slack, None);
    }

    #[test]
    fn a_paused_self_keeps_run_local_on_the_menu_with_no_estimate() {
        // Compute scale 0 in nominal mode (a throttle to zero or a payload shed): the engine
        // reports unbounded service and backlog, busy or idle.
        for busy in [1, 0] {
            let mut r = sample_record();
            r.now = Time::secs(20);
            r.own.busy = busy;
            r.own.throttle_ppm = 0;
            r.own.service = Dur::MAX;
            r.own.backlog = Dur::MAX;
            let (menu, _) = placement_menu(&r);
            let local = menu
                .iter()
                .find(|c| c.action == Action::RunLocal)
                .expect("run_local stays on the menu");
            let e = &local.estimate;
            assert_eq!((e.finish, e.staged, e.slack), (None, None, None));
            assert_eq!(e.info_age, Some(Dur::ZERO));
            assert_eq!(e.energy_uj, u64::MAX);
            // The offers are unaffected.
            let offer = &menu[1].estimate;
            assert_eq!(offer.finish, Some(Time::secs(85)));
        }
        // A paused self in safe mode has no RunLocal at all.
        let mut r = sample_record();
        r.own.mode = Mode::Safe;
        r.own.throttle_ppm = 0;
        r.own.service = Dur::MAX;
        r.own.backlog = Dur::MAX;
        assert!(placement_menu(&r)
            .0
            .iter()
            .all(|c| c.action != Action::RunLocal));
    }

    #[test]
    fn a_paused_peer_keeps_its_offer_on_the_menu_with_no_estimate() {
        // A neighbour in safe mode, or throttled to zero, advertises unbounded service.
        let mut r = sample_record();
        r.now = Time::secs(50);
        let a = r.peers[0].advert.as_mut().unwrap();
        a.sampled = Time::secs(45);
        a.service = Dur::MAX;
        a.backlog = Dur::MAX;
        let (menu, _) = placement_menu(&r);
        let offer = menu
            .iter()
            .find(|c| c.action.peer() == Some(PeerAlias(0)))
            .expect("the offer stays on the menu");
        let e = &offer.estimate;
        assert_eq!((e.finish, e.staged, e.slack), (None, None, None));
        assert_eq!(e.info_age, Some(Dur::secs(5)));
        // Five seconds of input at the radio draw.
        assert_eq!(e.energy_uj, 50_000_000);
        // Unbounded backlog alone is enough.
        let mut r = sample_record();
        r.peers[0].advert.as_mut().unwrap().backlog = Dur::MAX;
        let e = estimate(
            &r,
            &Action::Offer {
                peer: PeerAlias(0),
                duplicate: false,
            },
        );
        assert_eq!(e.finish, None);
    }

    #[test]
    fn estimation_is_total_on_extreme_records() {
        // Every combination of extreme times, spans, rates and sizes: no panic, and nothing
        // derived from an unbounded span is reported as a time.
        let times = [
            Time(i64::MIN),
            Time(-1),
            Time::ZERO,
            Time::secs(3600),
            Time::MAX,
        ];
        let spans = [
            Dur::ZERO,
            Dur(1),
            Dur::secs(95),
            Dur(i64::MAX - 1),
            Dur::MAX,
        ];
        let sizes = [0u64, 1, 5_000_000, u64::MAX];
        let rates = [0u64, 1, 1_000_000, u64::MAX];
        for &now in &times {
            for &span in &spans {
                for &size in &sizes {
                    for &rate in &rates {
                        let mut r = sample_record();
                        r.now = now;
                        r.due = now;
                        r.own.service = span;
                        r.own.backlog = span;
                        r.own.busy = u8::from(size % 2 == 0);
                        r.own.payload_mw = u32::MAX;
                        r.job.input_bytes = size;
                        r.job.result_bytes = size;
                        r.job.work = size;
                        r.job.deadline = times[(size % 5) as usize];
                        r.forecasts[0].opens = now;
                        r.forecasts[0].closes = Time::MAX;
                        r.forecasts[0].rate = rate;
                        for p in &mut r.peers {
                            p.rate_out = rate;
                            p.rate_in = rate;
                            p.delay = span;
                            p.inflight = 3;
                            p.pending = 2;
                            p.out_queue_bytes = size;
                            p.pending_bytes = size;
                            let a = p.advert.as_mut().unwrap();
                            a.sampled = now;
                            a.service = span;
                            a.backlog = span;
                            a.reserved = u8::MAX;
                            a.ground_eta = Some(now);
                        }
                        r.peers[1].advert.as_mut().unwrap().ground_hops = MAX_ROUTE_HOPS - 1;
                        let (menu, _) = placement_menu(&r);
                        let _ = last_feasible_start(&r);
                        for c in &menu {
                            if span == Dur::MAX && c.action == Action::RunLocal {
                                assert_eq!(c.estimate.finish, None);
                            }
                        }
                        r.candidates = menu;
                        let _ = crate::to_tensors(&r);
                        let _ = crate::to_text(&r);
                    }
                }
            }
        }
    }

    #[test]
    fn menu_runs_locally_only_in_nominal_mode() {
        let mut r = sample_record();
        for (mode, local) in [
            (Mode::Nominal, true),
            (Mode::Limited, false),
            (Mode::Safe, false),
        ] {
            r.own.mode = mode;
            let (menu, _) = placement_menu(&r);
            assert_eq!(
                menu.iter().any(|c| c.action == Action::RunLocal),
                local,
                "{mode:?}"
            );
            assert!(menu
                .iter()
                .any(|c| matches!(c.action, Action::Offer { .. })));
        }
    }

    #[test]
    fn menu_skips_peers_without_workers_or_advert() {
        let mut r = sample_record();
        r.peers[0].advert.as_mut().unwrap().workers = 0;
        r.peers[1].advert = None;
        let (menu, _) = placement_menu(&r);
        assert!(menu
            .iter()
            .all(|c| !matches!(c.action, Action::Offer { .. })));
    }

    #[test]
    fn last_feasible_start_matches_the_job_42_arithmetic() {
        // Contact at minute 120, 5 min transfer, 70 min service, 1 min return: minute 44.
        let mut r = sample_record();
        r.now = Time::mins(25);
        r.forecasts[0].opens = Time::mins(120);
        r.forecasts[0].closes = Time::mins(120) + Dur::secs(30);
        r.job.input_bytes = 300_000_000;
        r.job.result_bytes = 60_000_000;
        r.job.deadline = Time::mins(120) + Dur::secs(30);
        for p in &mut r.peers {
            p.advert.as_mut().unwrap().service = Dur::mins(70);
        }
        r.attempts.push(crate::record::AttemptView {
            peer: Some(PeerAlias(0)),
            sent: Time::mins(15),
            state: AttemptState::Unknown,
            evidence_at: None,
            query_pending: false,
        });
        assert_eq!(last_feasible_start(&r), Some(Time::mins(44)));
    }

    #[test]
    fn the_retry_deadline_uses_the_offer_estimates_queue_model() {
        // Sample record: contact at 600 s, 1 s of result transfer back, so the result must
        // finish at a peer by 599 s. Idle peers: 5 s of input and 60 s of service, so the
        // latest start is 534 s.
        let r = sample_record();
        assert_eq!(last_feasible_start(&r), Some(Time::secs(534)));
        // A dated backlog of 500 s at both peers: an offer sent now finishes at 560 s, and any
        // offer that arrives before the workers free up finishes there too. The latest start
        // is the one whose input still arrives by 539 s.
        let mut busy = r.clone();
        for p in &mut busy.peers {
            p.advert.as_mut().unwrap().backlog = Dur::secs(500);
        }
        assert_eq!(last_feasible_start(&busy), Some(Time::secs(534)));
        // At 545 s of backlog the workers free up too late for any offer.
        for p in &mut busy.peers {
            p.advert.as_mut().unwrap().backlog = Dur::secs(545);
        }
        assert_eq!(last_feasible_start(&busy), None);
        // Reservations held for other holders count a service time each: two reserved slots
        // at one worker keep it busy 120 s past its backlog, so 460 s of backlog is too much.
        let mut reserved = r.clone();
        for p in &mut reserved.peers {
            p.advert.as_mut().unwrap().reserved = 2;
            p.advert.as_mut().unwrap().backlog = Dur::secs(460);
        }
        assert_eq!(last_feasible_start(&reserved), None);
        for p in &mut reserved.peers {
            p.advert.as_mut().unwrap().backlog = Dur::secs(400);
        }
        assert_eq!(last_feasible_start(&reserved), Some(Time::secs(534)));
        // This node's own inputs queued for a peer go first: one 5 MB transfer ahead on the
        // link and its service push the latest start 5 s and 60 s later respectively.
        let mut queued = r.clone();
        queued.peers.truncate(1);
        queued.peers[0].inflight = 1;
        queued.peers[0].out_queue_bytes = 5_000_000;
        queued.peers[0].advert.as_mut().unwrap().reserved = 1;
        assert_eq!(last_feasible_start(&queued), Some(Time::secs(474)));
        // The finish the deadline assumes is the offer estimate's finish.
        for rec in [&r, &busy, &reserved, &queued] {
            for p in &rec.peers {
                let adv = p.advert.as_ref().unwrap();
                let offer = estimate(
                    rec,
                    &Action::Offer {
                        peer: p.alias,
                        duplicate: false,
                    },
                );
                assert_eq!(finish_at_peer(rec, p, adv, rec.now), offer.finish);
            }
        }
    }

    #[test]
    fn route_prefers_earlier_eta_then_fewer_hops_then_self() {
        let a = PeerAlias(0);
        let b = PeerAlias(1);
        assert_eq!(choose_route(None, []), Route::Unknown);
        assert_eq!(
            choose_route(Some(Time::secs(10)), [(a, Time::secs(10), 0)]),
            Route::Local {
                eta: Time::secs(10)
            }
        );
        assert_eq!(
            choose_route(
                Some(Time::secs(20)),
                [(a, Time::secs(10), 2), (b, Time::secs(10), 0)]
            ),
            Route::Peer {
                alias: b,
                eta: Time::secs(10),
                hops: 1
            }
        );
    }
}
