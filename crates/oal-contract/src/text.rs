//! Compact prompt text. Peers and jobs appear only under local aliases, times as seconds from
//! the epoch with six decimals, and every dated value with its age. Integer arithmetic only, so
//! the text is identical on every platform. A paused worker's unbounded service or backlog
//! reads `unbounded`. The routing key never appears.

use crate::decision::{Action, Candidate, Estimate};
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
    let Estimate {
        finish,
        staged,
        slack,
        info_age,
        energy_uj,
        displaces_local,
    } = e;
    format!(
        "finish={} staged={} slack={} age={} energy={energy_uj}uJ displaces={}",
        opt_time(*finish),
        opt_time(*staged),
        opt_dur(*slack),
        opt_dur(*info_age),
        u8::from(*displaces_local)
    )
}

/// A span the engine reports as `Dur::MAX` (a paused worker's service or backlog) is unbounded.
fn bounded_dur(d: Dur) -> String {
    if d == Dur::MAX {
        "unbounded".into()
    } else {
        d.to_string()
    }
}

/// The record as compact text, one fact group per line. Every field of the record appears;
/// the encoder names every field, so a new one is a compile error here until it is rendered.
pub fn to_text(r: &LocalRecord) -> String {
    let LocalRecord {
        schema,
        kind,
        trigger,
        now,
        due,
        own,
        job,
        attempts,
        peers,
        forecasts,
        history,
        candidates,
    } = r;
    let now = *now;
    let mut s = String::with_capacity(2048);
    let _ = writeln!(
        s,
        "oal.record/{schema} {} trigger={} now={now} due={due}",
        snake(kind),
        snake(trigger),
    );
    let OwnState {
        mode,
        config_gen,
        workers,
        busy,
        queue_len,
        backlog,
        service,
        throttle_ppm,
        soc_ppm,
        reserve_ppm,
        temp_mk,
        hot_limit_mk,
        storage_free,
        terminals_free,
        staged_results,
        unplaced,
        lease,
        payload_mw,
        radio_mw,
    } = own;
    let _ = writeln!(
        s,
        "self mode={} gen={config_gen} workers={workers} busy={busy} queue={queue_len} backlog={} service={} throttle={} soc={} reserve={} temp={} hot_limit={hot_limit_mk}mK storage_free={storage_free}B terminals_free={terminals_free} staged={staged_results} unplaced={unplaced} lease={lease} payload={payload_mw}mW radio={radio_mw}mW",
        snake(mode),
        bounded_dur(*backlog),
        bounded_dur(*service),
        ppm(*throttle_ppm),
        soc_ppm.map_or_else(|| "-".into(), ppm),
        ppm(*reserve_ppm),
        temp_mk.map_or_else(|| "-".into(), |t| format!("{t}mK")),
    );
    let JobInHand {
        alias,
        value,
        deadline,
        input_bytes,
        result_bytes,
        work,
        held_since,
        copies_outstanding,
    } = job;
    let _ = writeln!(
        s,
        "job {alias} value={value} deadline={deadline} input={input_bytes}B result={result_bytes}B work={}.{:06} held_since={held_since} copies={copies_outstanding}",
        work / 1_000_000,
        work % 1_000_000,
    );
    for a in attempts {
        let AttemptView {
            peer,
            sent,
            state,
            evidence_at,
            query_pending,
        } = a;
        let _ = writeln!(
            s,
            "attempt at={} sent={sent} state={} evidence={} query_pending={}",
            peer.map_or_else(|| "self".into(), |p| p.to_string()),
            snake(state),
            opt_time(*evidence_at),
            u8::from(*query_pending)
        );
    }
    for p in peers {
        let PeerView {
            alias,
            link,
            rate_out,
            rate_in,
            delay,
            out_queue_bytes,
            inflight,
            pending,
            pending_bytes,
            advert,
            last_heard,
        } = p;
        let adv = match advert {
            None => "advert=-".to_string(),
            Some(Advert {
                sampled,
                received,
                workers,
                spare_slots,
                queue,
                reserved,
                backlog,
                service,
                ground_eta,
                ground_hops,
            }) => format!(
                "advert(sampled={sampled} age={} received={received} workers={workers} spare={spare_slots} queue={queue} reserved={reserved} backlog={} service={} eta={} hops={ground_hops})",
                now.saturating_since(*sampled),
                bounded_dur(*backlog),
                bounded_dur(*service),
                opt_time(*ground_eta),
            ),
        };
        let _ = writeln!(
            s,
            "peer {alias} link={} out={rate_out}B/s in={rate_in}B/s delay={delay} queued={out_queue_bytes}B inflight={inflight} pending={pending} pending_bytes={pending_bytes}B {adv} heard={}",
            snake(link),
            opt_time(*last_heard)
        );
    }
    for f in forecasts {
        let ContactForecast {
            issued,
            opens,
            closes,
            rate,
        } = f;
        let _ = writeln!(
            s,
            "forecast opens={opens} closes={closes} rate={rate}B/s issued={issued}"
        );
    }
    for e in history {
        let LocalEvent {
            at,
            kind,
            peer,
            job,
        } = e;
        let _ = writeln!(
            s,
            "event at={at} {}{}{}",
            snake(kind),
            peer.map_or_else(String::new, |p| format!(" {p}")),
            job.map_or_else(String::new, |j| format!(" {j}"))
        );
    }
    for c in candidates {
        let Candidate {
            id,
            action,
            estimate,
        } = c;
        let _ = writeln!(
            s,
            "option {id} {} {}",
            action_text(action),
            estimate_text(estimate)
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
        assert!(t.contains("payload=120000mW radio=10000mW"));
    }

    #[test]
    fn an_unbounded_span_reads_unbounded() {
        let mut r = sample_record();
        r.own.service = Dur::MAX;
        r.peers[1].advert.as_mut().unwrap().backlog = Dur::MAX;
        let t = to_text(&r);
        assert!(t.contains("service=unbounded"));
        assert!(t.contains("backlog=unbounded service=60.000000s"));
    }
}
