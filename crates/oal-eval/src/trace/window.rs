//! `oal trace window`: one time window of a trace as the `window.json` that
//! `experiments/replay/render.py` reads.
//!
//! The renderer is left unchanged, so the output keeps its fixed shape: `along_track_km`,
//! `shots`, five-element `links` rows and four-element `cues` rows on a presentation clock of
//! 0 to 60 seconds. Links come from recorded message events between the selected actors and
//! cues from recorded decisions. Everything the trace does not supply (orbit, positions,
//! camera, the stretch of instantaneous messages) is listed under `symbolic`. Messages the
//! renderer has no faithful symbol for are listed under `omitted_links` rather than drawn
//! under a wrong label. Extra keys are ignored by the renderer.

use super::{Trace, LABEL};
use oal_contract::{Action, AssetId, Time};
use oal_core::message::MsgKind;
use oal_core::{RecordKind, Subject};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The renderer's fixed presentation length, seconds.
pub const PRESENTATION_S: i64 = 60;
/// Shortest drawn link, presentation milliseconds. Shorter transfers are stretched to it.
pub const MIN_LINK_MS: i64 = 1500;

/// What to cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowRequest {
    pub from: Time,
    pub to: Time,
    /// Role names or decimal asset IDs, first one centred.
    pub actors: Vec<String>,
}

/// How trace time maps to presentation time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimeMapping {
    pub from_us: i64,
    pub to_us: i64,
    pub presentation_s: i64,
    /// Simulated seconds shown per presentation second.
    pub simulated_s_per_presentation_s: f64,
}

/// One recorded message between actors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkNote {
    pub kind: MsgKind,
    pub sender: String,
    pub receiver: String,
    /// Per-direction message number.
    pub seq: u64,
    /// First byte on the air (or the instant of a zero-airtime transmission), microseconds.
    pub start_us: i64,
    /// Delivery, loss or withdrawal, microseconds; `None` when still in flight at the end of
    /// the trace.
    pub end_us: Option<i64>,
    /// `delivered`, `lost`, `withdrawn` (taken off its link before it finished) or `in_flight`.
    pub fate: String,
    /// Drawn longer than its recorded duration so it is visible.
    pub stretched: bool,
    /// Why it is not drawn, for omitted links.
    pub reason: Option<String>,
}

/// A shot row: start, kind (`near`, `wide`, `detail`), target, camera from, camera to, field of view.
pub type Shot = (f64, String, String, [f64; 3], [f64; 3], f64);
/// A link row: start, end, sender, receiver, mode.
pub type LinkRow = (f64, f64, String, String, String);
/// A cue row: start, chapter, title, subtitle.
pub type Cue = (f64, String, String, String);

/// The renderer's input plus provenance. Field order follows the original `window.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Window {
    pub title: String,
    pub source: String,
    pub radius_km: f64,
    pub period_s: f64,
    pub latitude_at_apex_deg: f64,
    pub initial_longitude_deg: f64,
    pub along_track_km: BTreeMap<String, f64>,
    pub shots: Vec<Shot>,
    pub links: Vec<LinkRow>,
    pub cues: Vec<Cue>,
    pub label: String,
    pub chain_head: String,
    pub manifest_digests: BTreeMap<String, String>,
    pub time_mapping: TimeMapping,
    pub symbolic: Vec<String>,
    /// One per entry of `links`, same order.
    pub link_notes: Vec<LinkNote>,
    pub omitted_links: Vec<LinkNote>,
    /// What `render.py` would need to change to show this window without the limits above.
    pub renderer_changes: Vec<String>,
}

/// How a message span ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fate {
    Delivered,
    Lost,
    /// Taken off its link before it finished; it never reaches the receiver.
    Withdrawn,
}

#[derive(Default)]
struct Span {
    kind: Option<MsgKind>,
    queued: Option<Time>,
    started: Option<Time>,
    finished: Option<Time>,
    end: Option<(Time, Fate)>,
}

/// The renderer's mode for a message, or why it has none.
fn mode(kind: MsgKind, fate: Option<Fate>) -> Result<&'static str, &'static str> {
    if fate == Some(Fate::Withdrawn) {
        return Err(
            "withdrawn before it finished; render.py has no symbol for a withdrawn message",
        );
    }
    match (kind, fate == Some(Fate::Lost)) {
        (MsgKind::Input, false) => Ok("send"),
        (MsgKind::Offer, false) => Ok("offer"),
        (MsgKind::Query, false) => Ok("query"),
        (MsgKind::Reply, false) => Ok("confirm"),
        (MsgKind::Receipt, true) => Ok("lost"),
        (_, true) => Err("render.py labels every lost message RECEIPT"),
        _ => Err("render.py has no symbol or tag for this message type"),
    }
}

fn peer_role(t: &Trace, node: AssetId, alias: u8) -> String {
    t.provision
        .iter()
        .find(|p| p.node == node)
        .and_then(|p| p.knowledge.peers.get(alias as usize))
        .map_or_else(|| format!("peer {alias}"), |p| t.role_of(p.asset))
}

fn describe(t: &Trace, node: AssetId, job: Option<u64>, a: Action) -> String {
    let job = job.map_or_else(|| "its job".to_string(), |j| format!("job {j}"));
    match a {
        Action::RunLocal => format!("runs {job} locally"),
        Action::Offer { peer, duplicate } => format!(
            "offers {job} to {}{}",
            peer_role(t, node, peer.0),
            if duplicate { " as a second copy" } else { "" }
        ),
        Action::Query { peer } => format!("asks {} about {job}", peer_role(t, node, peer.0)),
        Action::Defer => format!("defers {job}"),
        Action::Procedure(n) => format!("runs procedure {n}"),
    }
}

fn menu_text(t: &Trace, node: AssetId, r: &oal_contract::LocalRecord) -> String {
    let names: Vec<String> = r
        .candidates
        .iter()
        .map(|c| match c.action {
            Action::RunLocal => "run local".to_string(),
            Action::Defer => "defer".to_string(),
            Action::Offer { peer, duplicate } => format!(
                "offer to {}{}",
                peer_role(t, node, peer.0),
                if duplicate { " (second copy)" } else { "" }
            ),
            Action::Query { peer } => format!("query {}", peer_role(t, node, peer.0)),
            Action::Procedure(n) => format!("procedure {n}"),
        })
        .collect();
    format!("Menu: {}.", names.join(", "))
}

/// Cuts a window. Errors name the missing actor or the empty range.
pub fn window(t: &Trace, req: &WindowRequest) -> Result<Window, String> {
    if req.to <= req.from {
        return Err("the window must end after it starts".into());
    }
    if req.actors.is_empty() {
        return Err("name at least one actor".into());
    }
    let mut actors = Vec::new();
    for a in &req.actors {
        let asset = t
            .asset_of(a)
            .ok_or_else(|| format!("no node `{a}` in this trace"))?;
        if !actors.contains(&asset) {
            actors.push(asset);
        }
    }
    let span = req.to.0 - req.from.0;
    // Presentation milliseconds, exact integer mapping, clamped to the window.
    let pres_ms = |x: Time| -> i64 {
        let d = x.0.clamp(req.from.0, req.to.0) - req.from.0;
        ((d as i128 * PRESENTATION_S as i128 * 1000) / span as i128) as i64
    };
    let secs = |ms: i64| ms as f64 / 1000.0;

    let mut spans: BTreeMap<(AssetId, AssetId, u64), Span> = BTreeMap::new();
    for r in &t.events {
        let Subject::Message {
            sender, seq, kind, ..
        } = r.subject
        else {
            continue;
        };
        let receiver = match r.kind {
            RecordKind::MsgDelivered => r.actor,
            _ => r.peer,
        };
        let Some(receiver) = receiver else { continue };
        let s = spans.entry((sender, receiver, seq)).or_default();
        s.kind = Some(kind);
        match r.kind {
            RecordKind::MsgQueued => {
                s.queued.get_or_insert(r.time);
            }
            RecordKind::TxStarted => {
                s.started.get_or_insert(r.time);
            }
            RecordKind::TxFinished => s.finished = Some(r.time),
            RecordKind::MsgDelivered => s.end = Some((r.time, Fate::Delivered)),
            RecordKind::MsgLost => s.end = Some((r.time, Fate::Lost)),
            RecordKind::MsgWithdrawn => s.end = Some((r.time, Fate::Withdrawn)),
            _ => {}
        }
    }
    let mut drawn: Vec<(i64, i64, LinkNote, &'static str)> = Vec::new();
    let mut omitted = Vec::new();
    for ((sender, receiver, seq), s) in &spans {
        if !actors.contains(sender) || !actors.contains(receiver) {
            continue;
        }
        let (Some(kind), Some(start)) = (s.kind, s.started.or(s.finished).or(s.queued)) else {
            continue;
        };
        let end = s.end.map(|(e, _)| e);
        let fate = s.end.map(|(_, f)| f);
        let last = end.unwrap_or(Time(i64::MAX));
        if start > req.to || last < req.from {
            continue;
        }
        let mut note = LinkNote {
            kind,
            sender: t.role_of(*sender),
            receiver: t.role_of(*receiver),
            seq: *seq,
            start_us: start.0,
            end_us: end.map(|e| e.0),
            fate: match fate {
                Some(Fate::Lost) => "lost",
                Some(Fate::Delivered) => "delivered",
                Some(Fate::Withdrawn) => "withdrawn",
                None => "in_flight",
            }
            .into(),
            stretched: false,
            reason: None,
        };
        match mode(kind, fate) {
            Ok(m) => {
                let a = pres_ms(start);
                let mut b = pres_ms(end.unwrap_or(req.to));
                if b - a < MIN_LINK_MS {
                    b = (a + MIN_LINK_MS).min(PRESENTATION_S * 1000);
                    note.stretched = true;
                }
                if b > a {
                    drawn.push((a, b, note, m));
                } else {
                    note.reason = Some("starts at the end of the window".into());
                    omitted.push(note);
                }
            }
            Err(why) => {
                note.reason = Some(why.into());
                omitted.push(note);
            }
        }
    }
    drawn.sort_by(|x, y| (x.0, x.1, &x.2.sender, x.2.seq).cmp(&(y.0, y.1, &y.2.sender, y.2.seq)));

    let fmt_s = |x: Time| {
        let us = x.0;
        if us % 1_000_000 == 0 {
            format!("{}", us / 1_000_000)
        } else {
            format!("{:.3}", us as f64 / 1e6)
        }
    };
    let mut cues: Vec<Cue> = vec![(
        0.0,
        "00     /     SIMULATED TRACE".into(),
        format!(
            "{}, {} to {} s",
            t.header.run.scenario,
            fmt_s(req.from),
            fmt_s(req.to)
        ),
        "Recorded events. Positions and link timing are symbolic.".into(),
    )];
    let mut by_time: BTreeMap<i64, Vec<(String, String)>> = BTreeMap::new();
    let mut ds: Vec<_> = t
        .decisions
        .iter()
        .filter(|d| actors.contains(&d.key.node) && d.raised >= req.from && d.raised < req.to)
        .collect();
    ds.sort_by_key(|d| (d.raised, d.raised_record));
    for d in ds {
        let who = t.role_of(d.key.node);
        let status = match d.status {
            super::DecisionStatus::Applied => "Applied.".to_string(),
            super::DecisionStatus::Fallback => "Fallback applied.".to_string(),
            super::DecisionStatus::Stale => "Rejected as stale.".to_string(),
        };
        by_time.entry(pres_ms(d.raised)).or_default().push((
            format!("{who} {}", describe(t, d.key.node, d.job, d.action)),
            format!("{} {status}", menu_text(t, d.key.node, &d.record)),
        ));
    }
    for (i, (ms, items)) in by_time.into_iter().enumerate() {
        let at = if ms == 0 { 0.001 } else { secs(ms) };
        let titles: Vec<&str> = items.iter().map(|(a, _)| a.as_str()).collect();
        let sub = if items.len() == 1 {
            items[0].1.clone()
        } else {
            format!("{} decisions at one instant.", items.len())
        };
        cues.push((
            at,
            format!("{:02}     /     DECISION", i + 1),
            titles.join(" · "),
            sub,
        ));
    }

    let mut along = BTreeMap::new();
    for (i, a) in actors.iter().enumerate() {
        // 0, +360, -360, +720, ... km; written as integers so no negative zero appears.
        let k = i.div_ceil(2) as i64 * 360;
        along.insert(t.role_of(*a), (if i % 2 == 1 { k } else { -k }) as f64);
    }
    let first = t.role_of(actors[0]);
    let mut links = Vec::new();
    let mut link_notes = Vec::new();
    for (a, b, note, m) in drawn {
        links.push((
            secs(a),
            secs(b),
            note.sender.clone(),
            note.receiver.clone(),
            m.to_string(),
        ));
        link_notes.push(note);
    }
    Ok(Window {
        title: format!("{} · simulated trace", t.header.run.scenario),
        source: format!(
            "Simulated trace {}, seed {}, {} to {} s mapped onto {PRESENTATION_S} presentation seconds",
            &t.header.chain_head[..t.header.chain_head.len().min(12)],
            t.header.run.seed,
            fmt_s(req.from),
            fmt_s(req.to)
        ),
        radius_km: 6938.137,
        period_s: 5751.42270031632,
        latitude_at_apex_deg: 30.0,
        initial_longitude_deg: -37.0,
        along_track_km: along,
        shots: vec![(
            0.0,
            "wide".into(),
            first,
            [380.0, -1280.0, 680.0],
            [-130.0, -1000.0, 575.0],
            31.0,
        )],
        links,
        cues,
        label: LABEL.into(),
        chain_head: t.header.chain_head.clone(),
        manifest_digests: t.header.manifest_digests.clone(),
        time_mapping: TimeMapping {
            from_us: req.from.0,
            to_us: req.to.0,
            presentation_s: PRESENTATION_S,
            simulated_s_per_presentation_s: span as f64 / 1e6 / PRESENTATION_S as f64,
        },
        symbolic: vec![
            "Orbit radius, period, apex latitude and longitude are the art-direction values of the original window.json. A scripted-contact trace has no geometry.".into(),
            "along_track_km spaces the actors 360 km apart in the order given. It is not a recorded position.".into(),
            "Shots: one wide shot centred on the first actor. Camera framing is not recorded.".into(),
            format!("Links shorter than {} presentation seconds are stretched to that length and flagged in link_notes. Screen speed is not propagation delay.", MIN_LINK_MS as f64 / 1000.0),
            "A link is drawn from its first byte on the air (or its zero-airtime transmission) to its delivery or loss.".into(),
        ],
        link_notes,
        omitted_links: omitted,
        renderer_changes: vec![
            "Accept a presentation length other than 60 s: argparse bounds, the default stop of the last shot, the T+00:SS clock and the progress bar all assume 60.".into(),
            "Add tags and colours for advert, accept, deny, receipt, result and reply messages, and a lost mode per message type, in annotate(); the current table has send, lost (labelled RECEIPT), offer, query and confirm (labelled STATUS).".into(),
            "Show the label and trace digest from this file instead of the fixed ILLUSTRATIVE REPLAY caption, and the simulated clock from time_mapping instead of presentation seconds.".into(),
            "Frame more than three actors: the wide camera offsets are tuned for three bodies 360 km apart.".into(),
            "Remove the special colour for a cue starting at 19 s, which belongs to the original film.".into(),
        ],
    })
}
