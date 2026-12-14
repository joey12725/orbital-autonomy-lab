//! The three codecs carry the same facts.
//!
//! `FIELDS` names every field of a [`LocalRecord`] by its JSON path and states, for each, how
//! the text renders it and which tensor columns carry it (or why none does). The tests check
//! that the table covers every field the JSON emits, that changing a field changes the
//! canonical bytes, the JSON, the text and exactly the tensor columns the table promises, and
//! that the table in `crates/README.md` is this table. Adding a field to the record fails here
//! until it has a row, and fails to compile in the canonical, text and tensor encoders until
//! each has a decision.
//!
//! To rewrite the README table after changing `FIELDS`: `OAL_BLESS=1 cargo test -p oal-contract
//! --test codec_parity`.

use oal_contract::estimate::placement_menu;
use oal_contract::tensor::{CANDIDATE_COLUMNS, HISTORY_COLUMNS, PEER_COLUMNS, SELF_JOB_COLUMNS};
use oal_contract::testutil::sample_record;
use oal_contract::*;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// Where a field goes in the tensors.
enum Tensor {
    /// These columns (`block.column`, `*` matching any run of characters).
    Columns(&'static [&'static str]),
    /// The field is the row index of this block.
    Row(&'static str),
    /// No column, for this reason.
    Excluded(&'static str),
}

struct Field {
    /// The JSON path, `[]` standing for every element of a list.
    path: &'static str,
    /// How `to_text` shows it.
    text: &'static str,
    tensor: Tensor,
    /// A change to the field, or `None` when the field cannot change on its own.
    change: Option<fn(&mut LocalRecord)>,
}

use Tensor::*;

macro_rules! field {
    ($path:literal, $text:literal, $tensor:expr, |$r:ident| $body:expr) => {
        Field {
            path: $path,
            text: $text,
            tensor: $tensor,
            change: Some(|$r: &mut LocalRecord| {
                $body;
            }),
        }
    };
    ($path:literal, $text:literal, $tensor:expr) => {
        Field {
            path: $path,
            text: $text,
            tensor: $tensor,
            change: None,
        }
    };
}

fn adv(r: &mut LocalRecord) -> &mut Advert {
    r.peers[0].advert.as_mut().unwrap()
}

const FIELDS: &[Field] = &[
    field!(
        "schema",
        "`oal.record/N` header",
        Excluded("fixed by the layout version; `validate` admits one schema")
    ),
    field!(
        "kind",
        "header word (`placement`)",
        Excluded("one kind; a second kind needs its own layout")
    ),
    field!(
        "trigger",
        "`trigger=`",
        Columns(&["self_job.trigger_*"]),
        |r| r.trigger = Trigger::ReceiptTimeout
    ),
    field!(
        "now",
        "`now=`; every age is taken from it",
        Columns(&["self_job.clock"]),
        |r| r.now = Time(r.now.0 + 1_000_000)
    ),
    field!("due", "`due=`", Columns(&["self_job.due_in"]), |r| r.due =
        Time(r.due.0 + 60_000_000)),
    field!(
        "own.mode",
        "`self mode=`",
        Columns(&["self_job.mode_*"]),
        |r| r.own.mode = Mode::Limited
    ),
    field!(
        "own.config_gen",
        "`gen=`",
        Columns(&["self_job.config_gen"]),
        |r| r.own.config_gen += 1
    ),
    field!(
        "own.workers",
        "`self workers=`",
        Columns(&["self_job.workers"]),
        |r| r.own.workers += 1
    ),
    field!("own.busy", "`busy=`", Columns(&["self_job.busy"]), |r| r
        .own
        .busy =
        0),
    field!(
        "own.queue_len",
        "`self queue=`",
        Columns(&["self_job.queue_len"]),
        |r| r.own.queue_len += 3
    ),
    field!(
        "own.backlog",
        "`self backlog=` (`unbounded` when paused)",
        Columns(&["self_job.backlog_bounded", "self_job.backlog"]),
        |r| r.own.backlog = Dur::MAX
    ),
    field!(
        "own.service",
        "`self service=` (`unbounded` when paused)",
        Columns(&["self_job.service_bounded", "self_job.service"]),
        |r| r.own.service = Dur::secs(50)
    ),
    field!(
        "own.throttle_ppm",
        "`throttle=`",
        Columns(&["self_job.throttle"]),
        |r| r.own.throttle_ppm = 500_000
    ),
    field!(
        "own.soc_ppm",
        "`soc=` (`-` when not sensed)",
        Columns(&["self_job.soc_present", "self_job.soc"]),
        |r| r.own.soc_ppm = None
    ),
    field!(
        "own.reserve_ppm",
        "`reserve=`",
        Columns(&["self_job.reserve"]),
        |r| r.own.reserve_ppm = 300_000
    ),
    field!(
        "own.temp_mk",
        "`temp=` (`-` when not sensed)",
        Columns(&["self_job.temp_present", "self_job.temp_margin"]),
        |r| r.own.temp_mk = None
    ),
    field!(
        "own.hot_limit_mk",
        "`hot_limit=`",
        Columns(&["self_job.hot_limit", "self_job.temp_margin"]),
        |r| r.own.hot_limit_mk -= 5_000
    ),
    field!(
        "own.storage_free",
        "`storage_free=`",
        Columns(&["self_job.storage_free"]),
        |r| r.own.storage_free /= 2
    ),
    field!(
        "own.terminals_free",
        "`terminals_free=`",
        Columns(&["self_job.terminals_free"]),
        |r| r.own.terminals_free += 1
    ),
    field!(
        "own.staged_results",
        "`staged=`",
        Columns(&["self_job.staged_results"]),
        |r| r.own.staged_results += 1
    ),
    field!(
        "own.unplaced",
        "`unplaced=`",
        Columns(&["self_job.unplaced"]),
        |r| r.own.unplaced += 1
    ),
    field!("own.lease", "`lease=`", Columns(&["self_job.lease"]), |r| {
        r.own.lease += 1
    }),
    field!(
        "own.payload_mw",
        "`payload=`",
        Columns(&["self_job.payload_power"]),
        |r| r.own.payload_mw += 1_000
    ),
    field!(
        "own.radio_mw",
        "`radio=`",
        Columns(&["self_job.radio_power"]),
        |r| r.own.radio_mw += 1_000
    ),
    field!(
        "job.alias",
        "`job jN`",
        Columns(&["history.is_job_in_hand"]),
        |r| r.job.alias = JobAlias(99)
    ),
    field!(
        "job.value",
        "`value=`",
        Columns(&["self_job.job_value"]),
        |r| r.job.value += 1
    ),
    field!(
        "job.deadline",
        "`deadline=`",
        Columns(&["self_job.deadline_in"]),
        |r| r.job.deadline = Time(r.job.deadline.0 - 1_000_000)
    ),
    field!(
        "job.input_bytes",
        "`input=`",
        Columns(&["self_job.input_bytes"]),
        |r| r.job.input_bytes += 1_000_000
    ),
    field!(
        "job.result_bytes",
        "`result=`",
        Columns(&["self_job.result_bytes"]),
        |r| r.job.result_bytes += 1_000_000
    ),
    field!("job.work", "`work=`", Columns(&["self_job.work"]), |r| r
        .job
        .work *=
        2),
    field!(
        "job.held_since",
        "`held_since=`",
        Columns(&["self_job.held_age"]),
        |r| r.job.held_since = Time(-5_000_000)
    ),
    field!(
        "job.copies_outstanding",
        "`copies=`",
        Columns(&["self_job.copies_outstanding"]),
        |r| r.job.copies_outstanding += 1
    ),
    field!(
        "attempts[].peer",
        "`attempt at=` (`self` for local)",
        Columns(&["self_job.attempt*_local", "self_job.attempt*_peer"]),
        |r| r.attempts[1].peer = Some(PeerAlias(1))
    ),
    field!(
        "attempts[].sent",
        "`sent=`",
        Columns(&["self_job.attempt*_sent_age"]),
        |r| r.attempts[1].sent = Time(-9_000_000)
    ),
    field!(
        "attempts[].state",
        "`state=`",
        Columns(&[
            "self_job.attempt*_unknown",
            "self_job.attempt*_confirmed",
            "self_job.attempt*_denied",
            "self_job.attempt*_completed"
        ]),
        |r| r.attempts[1].state = AttemptState::Completed
    ),
    field!(
        "attempts[].evidence_at",
        "`evidence=` (`-` when none)",
        Columns(&[
            "self_job.attempt*_evidence_present",
            "self_job.attempt*_evidence_age"
        ]),
        |r| r.attempts[1].evidence_at = None
    ),
    field!(
        "attempts[].query_pending",
        "`query_pending=`",
        Columns(&["self_job.attempt*_query_pending"]),
        |r| r.attempts[1].query_pending = false
    ),
    field!("peers[].alias", "`peer pN`", Row("peers"), |r| r.peers[1]
        .alias =
        PeerAlias(3)),
    field!("peers[].link", "`link=`", Columns(&["peers.link_*"]), |r| {
        r.peers[0].link = LinkState::Acquiring
    }),
    field!(
        "peers[].rate_out",
        "`out=`",
        Columns(&["peers.rate_out"]),
        |r| r.peers[0].rate_out *= 2
    ),
    field!(
        "peers[].rate_in",
        "`in=`",
        Columns(&["peers.rate_in"]),
        |r| r.peers[0].rate_in *= 2
    ),
    field!(
        "peers[].delay",
        "`delay=`",
        Columns(&["peers.delay"]),
        |r| r.peers[0].delay = Dur::millis(250)
    ),
    field!(
        "peers[].out_queue_bytes",
        "`queued=`",
        Columns(&["peers.out_queue_bytes"]),
        |r| r.peers[0].out_queue_bytes += 5_000_000
    ),
    field!(
        "peers[].inflight",
        "`inflight=`",
        Columns(&["peers.inflight"]),
        |r| r.peers[0].inflight += 1
    ),
    field!(
        "peers[].pending",
        "`pending=`",
        Columns(&["peers.pending"]),
        |r| r.peers[0].pending += 1
    ),
    field!(
        "peers[].pending_bytes",
        "`pending_bytes=`",
        Columns(&["peers.pending_bytes"]),
        |r| r.peers[0].pending_bytes += 5_000_000
    ),
    field!(
        "peers[].advert",
        "`advert(...)` or `advert=-`",
        Columns(&["peers.advert_present"]),
        |r| r.peers[0].advert = None
    ),
    field!(
        "peers[].advert.sampled",
        "`sampled=` and `age=`",
        Columns(&["peers.advert_age"]),
        |r| adv(r).sampled = Time(-30_000_000)
    ),
    field!(
        "peers[].advert.received",
        "`received=`",
        Columns(&["peers.advert_received_age"]),
        |r| adv(r).received = Time(-20_000_000)
    ),
    field!(
        "peers[].advert.workers",
        "advert `workers=`",
        Columns(&["peers.workers"]),
        |r| adv(r).workers += 1
    ),
    field!(
        "peers[].advert.spare_slots",
        "`spare=`",
        Columns(&["peers.spare_slots"]),
        |r| adv(r).spare_slots += 1
    ),
    field!(
        "peers[].advert.queue",
        "advert `queue=`",
        Columns(&["peers.queue"]),
        |r| adv(r).queue += 7
    ),
    field!(
        "peers[].advert.reserved",
        "`reserved=`",
        Columns(&["peers.reserved"]),
        |r| adv(r).reserved += 1
    ),
    field!(
        "peers[].advert.backlog",
        "advert `backlog=` (`unbounded` when paused)",
        Columns(&["peers.backlog_bounded", "peers.backlog"]),
        |r| adv(r).backlog = Dur::secs(30)
    ),
    field!(
        "peers[].advert.service",
        "advert `service=` (`unbounded` when paused)",
        Columns(&["peers.service_bounded", "peers.service"]),
        |r| adv(r).service = Dur::MAX
    ),
    field!(
        "peers[].advert.ground_eta",
        "`eta=` (`-` when none)",
        Columns(&["peers.eta_present", "peers.eta_in"]),
        |r| adv(r).ground_eta = None
    ),
    field!(
        "peers[].advert.ground_hops",
        "`hops=`",
        Columns(&["peers.hops"]),
        |r| adv(r).ground_hops = 9
    ),
    field!(
        "peers[].last_heard",
        "`heard=` (`-` when never)",
        Columns(&["peers.heard_present", "peers.heard_age"]),
        |r| r.peers[0].last_heard = None
    ),
    field!(
        "forecasts[].issued",
        "`issued=`",
        Columns(&["self_job.forecast*_issued_age"]),
        |r| r.forecasts[0].issued = Time(-3_600_000_000)
    ),
    field!(
        "forecasts[].opens",
        "`opens=`",
        Columns(&["self_job.forecast*_opens_in", "self_job.forecast*_length"]),
        |r| r.forecasts[0].opens = Time(590_000_000)
    ),
    field!(
        "forecasts[].closes",
        "`closes=`",
        Columns(&["self_job.forecast*_closes_in", "self_job.forecast*_length"]),
        |r| r.forecasts[0].closes = Time(606_000_000)
    ),
    field!(
        "forecasts[].rate",
        "`rate=`",
        Columns(&["self_job.forecast*_rate"]),
        |r| r.forecasts[0].rate /= 2
    ),
    field!(
        "history[].at",
        "`event at=`",
        Columns(&["history.age"]),
        |r| r.history[0].at = Time(-7_000_000)
    ),
    field!(
        "history[].kind",
        "event kind word",
        Columns(&["history.kind_*"]),
        |r| r.history[0].kind = LocalEventKind::LinkDown
    ),
    field!(
        "history[].peer",
        "event `pN`",
        Columns(&["history.has_peer", "history.peer"]),
        |r| r.history[0].peer = Some(PeerAlias(1))
    ),
    field!(
        "history[].job",
        "event `jN`",
        Columns(&["history.has_job", "history.is_job_in_hand"]),
        |r| r.history[0].job = None
    ),
    field!("candidates[].id", "`option N`", Row("candidates")),
    field!(
        "candidates[].action",
        "`option N <action>`",
        Columns(&[
            "candidates.run_local",
            "candidates.offer",
            "candidates.query",
            "candidates.defer",
            "candidates.procedure",
            "candidates.target",
            "candidates.duplicate",
            "candidates.procedure_id"
        ]),
        |r| r.candidates[0].action = Action::Procedure(3)
    ),
    field!(
        "candidates[].estimate.finish",
        "`finish=` (`-` when absent)",
        Columns(&["candidates.finish_present", "candidates.finish_in"]),
        |r| r.candidates[0].estimate.finish = None
    ),
    field!(
        "candidates[].estimate.staged",
        "`staged=` (`-` when absent)",
        Columns(&["candidates.staged_present", "candidates.staged_in"]),
        |r| r.candidates[0].estimate.staged = Some(Time(70_000_000))
    ),
    field!(
        "candidates[].estimate.slack",
        "`slack=` (`-` when absent)",
        Columns(&["candidates.slack_present", "candidates.slack"]),
        |r| r.candidates[0].estimate.slack = None
    ),
    field!(
        "candidates[].estimate.info_age",
        "`age=` (`-` when absent)",
        Columns(&["candidates.info_age_present", "candidates.info_age"]),
        |r| r.candidates[0].estimate.info_age = None
    ),
    field!(
        "candidates[].estimate.energy_uj",
        "`energy=`",
        Columns(&["candidates.energy"]),
        |r| r.candidates[0].estimate.energy_uj += 1_000_000
    ),
    field!(
        "candidates[].estimate.displaces_local",
        "`displaces=`",
        Columns(&["candidates.displaces_local"]),
        |r| r.candidates[0].estimate.displaces_local ^= true
    ),
];

/// A record with every optional value present and every list holding at least one entry, so
/// the JSON shows every field.
fn full_record() -> LocalRecord {
    let mut r = sample_record();
    r.now = Time::secs(20);
    r.due = Time::secs(21);
    r.own.soc_ppm = Some(800_000);
    r.own.temp_mk = Some(300_000);
    r.attempts = vec![
        AttemptView {
            peer: None,
            sent: Time::ZERO,
            state: AttemptState::Confirmed,
            evidence_at: Some(Time::ZERO),
            query_pending: false,
        },
        AttemptView {
            peer: Some(PeerAlias(0)),
            sent: Time::secs(5),
            state: AttemptState::Unknown,
            evidence_at: Some(Time::secs(6)),
            query_pending: true,
        },
    ];
    r.job.copies_outstanding = 1;
    for p in &mut r.peers {
        p.last_heard = Some(Time::secs(10));
        p.advert.as_mut().unwrap().ground_eta = Some(Time::secs(600));
    }
    r.forecasts.push(ContactForecast {
        issued: Time::secs(1),
        opens: Time::secs(1200),
        closes: Time::secs(1230),
        rate: 2_000_000,
    });
    r.history.push(LocalEvent {
        at: Time::secs(5),
        kind: LocalEventKind::OfferSent,
        peer: Some(PeerAlias(0)),
        job: Some(r.job.alias),
    });
    r.candidates = placement_menu(&r).0;
    let id = r.candidates.len() as u8;
    r.candidates.push(Candidate {
        id,
        action: Action::Procedure(1),
        estimate: Estimate::default(),
    });
    r.validate().unwrap();
    r
}

/// Every field path the JSON of `r` shows. An action is one value.
fn json_paths(r: &LocalRecord) -> BTreeSet<String> {
    fn walk(v: &serde_json::Value, path: String, out: &mut BTreeSet<String>) {
        match v {
            serde_json::Value::Object(m) if path != "candidates[].action" => {
                for (k, v) in m {
                    let p = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    walk(v, p, out);
                }
            }
            serde_json::Value::Array(items) => {
                for v in items {
                    walk(v, format!("{path}[]"), out);
                }
            }
            _ => {
                out.insert(path);
            }
        }
    }
    let v: serde_json::Value = serde_json::from_str(&to_json(r)).unwrap();
    let mut out = BTreeSet::new();
    walk(&v, String::new(), &mut out);
    out
}

fn glob(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, tail)) => {
            name.len() >= head.len() + tail.len() && name.starts_with(head) && name.ends_with(tail)
        }
    }
}

/// Every `(block.column, row)` whose value differs between two tensors.
fn changed_columns(a: &Tensors, b: &Tensors) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut diff = |block: &str, cols: &[oal_contract::tensor::Column], x: &[f32], y: &[f32]| {
        for (i, c) in cols.iter().enumerate() {
            if x[i].to_bits() != y[i].to_bits() {
                out.insert(format!("{block}.{}", c.name));
            }
        }
    };
    diff("self_job", &SELF_JOB_COLUMNS, &a.self_job, &b.self_job);
    for (x, y) in a.peers.iter().zip(&b.peers) {
        diff("peers", &PEER_COLUMNS, x, y);
    }
    for (x, y) in a.history.iter().zip(&b.history) {
        diff("history", &HISTORY_COLUMNS, x, y);
    }
    for (x, y) in a.candidates.iter().zip(&b.candidates) {
        diff("candidates", &CANDIDATE_COLUMNS, x, y);
    }
    out
}

#[test]
fn every_json_field_has_a_decision_for_each_codec() {
    let shown = json_paths(&full_record());
    let table: BTreeSet<String> = FIELDS.iter().map(|f| f.path.to_string()).collect();
    assert_eq!(table.len(), FIELDS.len(), "a field is listed twice");
    let missing: Vec<_> = shown.difference(&table).collect();
    assert!(
        missing.is_empty(),
        "fields with no codec decision: {missing:?}"
    );
    for path in &table {
        assert!(
            shown.contains(path) || shown.iter().any(|s| s.starts_with(&format!("{path}."))),
            "{path} is not a field of the record"
        );
    }
    // Every listed tensor column exists.
    let names = feature_names();
    for f in FIELDS {
        if let Columns(cols) = f.tensor {
            for c in cols {
                assert!(
                    names.iter().any(|n| glob(c, n)),
                    "{}: no column {c}",
                    f.path
                );
            }
        }
    }
}

#[test]
fn changing_a_field_changes_every_codec_that_carries_it() {
    let base = full_record();
    let (bytes, json, text, tensors) = (
        canonical_bytes(&base),
        to_json(&base),
        to_text(&base),
        to_tensors(&base),
    );
    for f in FIELDS {
        let Some(change) = f.change else {
            assert!(
                !matches!(f.tensor, Columns(_)),
                "{}: give it a change",
                f.path
            );
            continue;
        };
        let mut r = base.clone();
        change(&mut r);
        assert_ne!(r, base, "{}: the change changes nothing", f.path);
        r.validate().unwrap();
        assert_ne!(canonical_bytes(&r), bytes, "{}: canonical", f.path);
        assert_ne!(to_json(&r), json, "{}: json", f.path);
        assert_ne!(to_text(&r), text, "{}: text", f.path);
        let changed = changed_columns(&tensors, &to_tensors(&r));
        match f.tensor {
            Columns(cols) => assert!(
                changed.iter().any(|n| cols.iter().any(|c| glob(c, n))),
                "{}: none of {cols:?} changed; changed: {changed:?}",
                f.path
            ),
            Row(block) => assert!(
                changed.iter().any(|n| n.starts_with(&format!("{block}."))),
                "{}: no {block} row moved",
                f.path
            ),
            Excluded(_) => assert!(changed.is_empty(), "{}: {changed:?}", f.path),
        }
    }
}

#[test]
fn the_routing_key_is_in_no_codec() {
    // The key travels beside the record: a record has no field for it, so no codec can show it.
    let paths = json_paths(&full_record());
    for word in ["episode", "seq", "node", "asset", "key"] {
        assert!(
            paths
                .iter()
                .all(|p| !p.split(['.', '[']).any(|s| s == word)),
            "{word}"
        );
    }
    let text = to_text(&full_record());
    assert!(!text.contains("episode") && !text.contains("seq") && !text.contains("asset"));
    assert!(feature_names()
        .iter()
        .all(|n| !n.contains("episode") && !n.contains("seq")));
}

const BEGIN: &str =
    "<!-- record-codec-table:begin (generated by crates/oal-contract/tests/codec_parity.rs) -->";
const END: &str = "<!-- record-codec-table:end -->";

fn readme_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../README.md")
}

fn table_markdown() -> String {
    let mut s = String::new();
    s.push_str(BEGIN);
    s.push_str("\n\n| JSON field | Text | Tensor |\n|---|---|---|\n");
    for f in FIELDS {
        let tensor = match f.tensor {
            Columns(cols) => cols
                .iter()
                .map(|c| format!("`{c}`"))
                .collect::<Vec<_>>()
                .join(", "),
            Row(block) => format!("row index of `{block}`"),
            Excluded(why) => format!("none: {why}"),
        };
        s.push_str(&format!("| `{}` | {} | {} |\n", f.path, f.text, tensor));
    }
    s.push('\n');
    s.push_str(END);
    s
}

#[test]
fn the_readme_table_is_this_table() {
    let path = readme_path();
    let readme = std::fs::read_to_string(&path).unwrap();
    let (Some(a), Some(b)) = (readme.find(BEGIN), readme.find(END)) else {
        panic!("crates/README.md has no generated codec table");
    };
    let current = &readme[a..b + END.len()];
    let want = table_markdown();
    if std::env::var_os("OAL_BLESS").is_some() {
        std::fs::write(&path, readme.replace(current, &want)).unwrap();
        return;
    }
    assert_eq!(
        current, want,
        "the README codec table is stale; rerun with OAL_BLESS=1"
    );
}
