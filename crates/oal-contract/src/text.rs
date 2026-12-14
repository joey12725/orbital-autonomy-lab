//! Compact prompt text. Peers and jobs appear only under local aliases, times as seconds from
//! the epoch with six decimals, and every dated value with its age. Integer arithmetic only, so
//! the text is identical on every platform.

use crate::decision::{Action, Estimate};
use crate::record::*;
use crate::time::{Dur, Time};
use std::fmt::Write;

fn opt_time(t: Option<Time>) -> String {
    t.map_or_else(|| "-".into(), |t| t.to_string())
}

fn opt_dur(d: Option<Dur>) -> String {
    d.map_or_else(|| "-".into(), |d| d.to_string())
}

fn ppm(v: u32) -> String {
    format!("{}.{:06}", v / PPM, v % PPM)
}

fn snake<T: serde::Serialize>(v: &T) -> String {
    match serde_json::to_value(v) {
        Ok(serde_json::Value::String(s)) => s,
        _ => "?".into(),
    }
}

fn action_text(a: &Action) -> String {
    match *a {
        Action::RunLocal => "run_local".into(),
        Action::Offer { peer, duplicate } => {
            format!("offer {peer}{}", if duplicate { " duplicate" } else { "" })
        }
        Action::Query { peer } => format!("query {peer}"),
        Action::Defer => "defer".into(),
        Action::Procedure(n) => format!("procedure {n}"),
    }
}

fn estimate_text(e: &Estimate) -> String {
    format!(
        "finish={} staged={} slack={} age={} energy={}uJ displaces={}",
        opt_time(e.finish),
        opt_time(e.staged),
        opt_dur(e.slack),
        opt_dur(e.info_age),
        e.energy_uj,
        e.displaces_local as u8
    )
}

/// The record as compact text, one fact group per line.
pub fn to_text(r: &LocalRecord) -> String {
    let mut s = String::with_capacity(2048);
    let o = &r.own;
    let _ = writeln!(
        s,
        "oal.record/{} {} trigger={} now={} due={}",
        r.schema,
        snake(&r.kind),
        snake(&r.trigger),
        r.now,
        r.due
    );
    let _ = writeln!(
        s,
        "self mode={} gen={} workers={} busy={} queue={} backlog={} service={} throttle={} soc={} reserve={} temp={} hot_limit={}mK storage_free={}B terminals_free={} staged={} unplaced={} lease={}",
        snake(&o.mode),
        o.config_gen,
        o.workers,
        o.busy,
        o.queue_len,
        o.backlog,
        o.service,
        ppm(o.throttle_ppm),
        o.soc_ppm.map_or_else(|| "-".into(), ppm),
        ppm(o.reserve_ppm),
        o.temp_mk.map_or_else(|| "-".into(), |t| format!("{t}mK")),
        o.hot_limit_mk,
        o.storage_free,
        o.terminals_free,
        o.staged_results,
        o.unplaced,
        o.lease
    );
    let j = &r.job;
    let _ = writeln!(
        s,
        "job {} value={} deadline={} input={}B result={}B work={}.{:06} held_since={} copies={}",
        j.alias,
        j.value,
        j.deadline,
        j.input_bytes,
        j.result_bytes,
        j.work / 1_000_000,
        j.work % 1_000_000,
        j.held_since,
        j.copies_outstanding
    );
    for a in &r.attempts {
        let _ = writeln!(
            s,
            "attempt at={} sent={} state={} evidence={} query_pending={}",
            a.peer.map_or_else(|| "self".into(), |p| p.to_string()),
            a.sent,
            snake(&a.state),
            opt_time(a.evidence_at),
            a.query_pending as u8
        );
    }
    for p in &r.peers {
        let adv = match &p.advert {
            None => "advert=-".to_string(),
            Some(a) => format!(
                "advert(sampled={} age={} received={} workers={} spare={} queue={} reserved={} backlog={} service={} eta={} hops={})",
                a.sampled,
                r.now.saturating_since(a.sampled),
                a.received,
                a.workers,
                a.spare_slots,
                a.queue,
                a.reserved,
                a.backlog,
                a.service,
                opt_time(a.ground_eta),
                a.ground_hops
            ),
        };
        let _ = writeln!(
            s,
            "peer {} link={} out={}B/s in={}B/s delay={} queued={}B inflight={} pending={} pending_bytes={}B {} heard={}",
            p.alias,
            snake(&p.link),
            p.rate_out,
            p.rate_in,
            p.delay,
            p.out_queue_bytes,
            p.inflight,
            p.pending,
            p.pending_bytes,
            adv,
            opt_time(p.last_heard)
        );
    }
    for f in &r.forecasts {
        let _ = writeln!(
            s,
            "forecast opens={} closes={} rate={}B/s issued={}",
            f.opens, f.closes, f.rate, f.issued
        );
    }
    for e in &r.history {
        let _ = writeln!(
            s,
            "event at={} {}{}{}",
            e.at,
            snake(&e.kind),
            e.peer.map_or_else(String::new, |p| format!(" {p}")),
            e.job.map_or_else(String::new, |j| format!(" {j}"))
        );
    }
    for c in &r.candidates {
        let _ = writeln!(
            s,
            "option {} {} {}",
            c.id,
            action_text(&c.action),
            estimate_text(&c.estimate)
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::sample_record;

    #[test]
    fn text_uses_aliases_and_is_deterministic() {
        let r = sample_record();
        let t = to_text(&r);
        assert_eq!(t, to_text(&r.clone()));
        assert!(t.starts_with("oal.record/1 placement trigger=continue now=0.000000s"));
        assert!(t.contains("peer p0 link=up"));
        assert!(t.contains("option 0 run_local finish=190.000000s"));
        assert!(t.contains("option 1 offer p0 finish=65.000000s staged=66.000000s"));
        assert!(t.lines().last().unwrap().starts_with("option 3 defer"));
    }
}
