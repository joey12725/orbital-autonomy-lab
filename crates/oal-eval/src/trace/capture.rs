//! The capture sink and the assembly of a [`Trace`] after the run.
//!
//! [`Recorder::attach`] hands the engine a passive sink. The sink copies what it is shown into
//! memory and returns nothing; the engine computes its digest before any sink sees a record.
//! Nothing is written to disk until [`Trace::write_dir`], after the episode ends.

use super::kinds::{kind_table, STORAGE_DELTA_NOTE};
use super::{
    DecisionLine, DecisionStatus, DirEntry, ForecastEntry, Header, JobEntry, LinkEntry, NodeEntry,
    ObservationLine, OperatorProvision, Population, Provisioned, ReportLine, RunInfo, TimeOrigin,
    Topology, Trace, FILES, LABEL, SCHEMA,
};
use oal_contract::{canonical_bytes, Action, AssetId};
use oal_core::operator::OperatorBook;
use oal_core::scenario::{NodeKind, NodeSpec};
use oal_core::{
    Capture, ContactSource, DecisionTrace, Engine, ObservationTrace, Outcome, Record, RecordKind,
    Sink, Subject,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

/// What the caller knows about the run that the engine does not.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TraceMeta {
    /// Manifest file name.
    pub manifest: String,
    pub policy: serde_json::Value,
    /// Every scenario parameter after overrides, strings included.
    pub params: BTreeMap<String, serde_json::Value>,
    /// The `key=value` manifest overrides, in the order given.
    pub overrides: Vec<String>,
    /// The policy the command line named for every node, if any.
    pub policy_override: Option<String>,
    /// Block name to digest hex.
    pub manifest_digests: BTreeMap<String, String>,
    /// Parent fleet file as the manifest names it.
    pub fleet: Option<String>,
    /// Number of assets in the parent fleet.
    pub fleet_assets: Option<u64>,
    /// Lines appended to the header's notes, for example how a replay was driven.
    pub notes: Vec<String>,
}

#[derive(Default)]
struct Buffer {
    events: Vec<Record>,
    decisions: Vec<DecisionLine>,
    observations: Vec<ObservationLine>,
    /// Knowledge provisioned at the epoch (epoch adverts), folded into `provision.json`.
    provisioned: Vec<ObservationLine>,
    /// `(node, decision seq)` to `(decision_raised record, job)`.
    raised: BTreeMap<(AssetId, u32), (u64, u64)>,
}

fn lock(m: &Mutex<Buffer>) -> MutexGuard<'_, Buffer> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct RecorderSink(Arc<Mutex<Buffer>>);

impl Sink for RecorderSink {
    fn record(&mut self, r: &Record) {
        let mut b = lock(&self.0);
        if let (RecordKind::DecisionRaised, Some(node), Subject::Decision { seq, job }) =
            (r.kind, r.actor, r.subject)
        {
            b.raised.insert((node, seq), (r.seq, job.0));
        }
        b.events.push(r.clone());
    }

    fn decision(&mut self, d: &DecisionTrace) {
        let mut b = lock(&self.0);
        let raised = b.raised.get(&(d.key.node, d.key.seq)).copied();
        // The engine shows a decision right after appending its `decision_applied` record.
        let applied_record = b
            .events
            .last()
            .filter(|r| {
                r.kind == RecordKind::DecisionApplied
                    && r.actor == Some(d.key.node)
                    && matches!(r.subject, Subject::Decision { seq, .. } if seq == d.key.seq)
            })
            .map(|r| r.seq);
        let (action, status, reason) = split_outcome(d.outcome);
        let chosen = d
            .choice
            .and_then(|c| c.candidate)
            .and_then(|i| d.record.candidates.get(i as usize))
            .map(|c| c.action);
        let line = DecisionLine {
            key: d.key,
            job: raised.map(|(_, j)| j),
            raised_record: raised.map(|(s, _)| s),
            applied_record,
            raised: d.raised,
            applied_at: d.applied_at,
            delay: d.delay,
            choice: d.choice,
            chosen,
            action,
            status,
            reason,
            outcome: d.outcome,
            record_blake3: blake3::hash(&canonical_bytes(&d.record))
                .to_hex()
                .to_string(),
            record: d.record.clone(),
        };
        b.decisions.push(line);
    }

    fn observation(&mut self, o: &ObservationTrace<'_>) {
        lock(&self.0).observations.push(ObservationLine {
            node: o.node,
            at: o.at,
            after: o.after,
            obs: o.obs.clone(),
        });
    }

    fn provisioned(&mut self, o: &ObservationTrace<'_>) {
        lock(&self.0).provisioned.push(ObservationLine {
            node: o.node,
            at: o.at,
            after: o.after,
            obs: o.obs.clone(),
        });
    }
}

/// Captures one episode for export.
pub struct Recorder {
    buf: Arc<Mutex<Buffer>>,
    capture: Capture,
    provision: Vec<Provisioned>,
    topology: Option<Topology>,
}

impl Recorder {
    /// Attaches a recording sink to an engine that has not started. `capture` is `Records` for
    /// events only or `Full` for events, decisions and observations.
    pub fn attach(engine: &mut Engine, capture: Capture) -> Result<Recorder, String> {
        if !engine.ledger().is_empty() {
            return Err("attach the recorder before the first advance".into());
        }
        let sc = engine.scenario();
        // The operator's book is provisioned at the first advance, so it is built here from the
        // same spec and by the same rule (`ops_start`): every ground station keeps one, unless
        // the scenario has no operations at all.
        let book = |n: &NodeSpec| {
            (n.kind == NodeKind::Ground && !sc.ops.is_empty())
                .then(|| OperatorBook::provision(n.asset, &sc.ops.operator))
        };
        let provision = sc
            .nodes
            .iter()
            .filter_map(|n| {
                engine.knowledge(n.asset).map(|k| Provisioned {
                    node: n.asset,
                    knowledge: k.clone(),
                    operator: book(n).map(|b| OperatorProvision {
                        stale_after: b.stale_after,
                        reports: b
                            .sats
                            .iter()
                            .map(|(node, o)| ReportLine {
                                node: *node,
                                sampled: o.sampled,
                                received: o.received,
                                mode: o.mode,
                                config_gen: o.config_gen,
                            })
                            .collect(),
                    }),
                })
            })
            .collect();
        let topology = Some(scripted_topology(sc));
        let buf = Arc::new(Mutex::new(Buffer::default()));
        engine.set_sink_with(Box::new(RecorderSink(buf.clone())), capture);
        Ok(Recorder {
            buf,
            capture,
            provision,
            topology,
        })
    }

    /// Leaves `topology.json` out, for runs whose contacts are not the scenario's scripted ones.
    pub fn without_topology(mut self) -> Recorder {
        self.topology = None;
        self
    }

    /// Assembles the trace once the episode has ended (or at any later point of interest).
    pub fn finish(mut self, engine: &Engine, meta: &TraceMeta) -> Result<Trace, String> {
        let b = std::mem::take(&mut *lock(&self.buf));
        // Knowledge provisioned at the epoch (epoch adverts) is part of each node's starting
        // store: fold it in, in the order the engine did, so the store is the one it began with.
        for o in &b.provisioned {
            let p = self
                .provision
                .iter_mut()
                .find(|p| p.node == o.node)
                .ok_or_else(|| format!("provisioned knowledge for unknown node {}", o.node))?;
            p.knowledge.observe(o.at, o.obs.clone());
        }
        if self.capture != Capture::Off && b.events.len() != engine.ledger().len() {
            return Err(format!(
                "the sink saw {} records of {}",
                b.events.len(),
                engine.ledger().len()
            ));
        }
        let sc = engine.scenario();
        let nodes: Vec<NodeEntry> = sc
            .nodes
            .iter()
            .map(|n| NodeEntry {
                asset: n.asset,
                role: n.role.clone(),
                kind: n.kind,
            })
            .collect();
        let roles = nodes.iter().map(|n| (n.role.clone(), n.asset)).collect();
        let simulated: Vec<AssetId> = nodes
            .iter()
            .map(|n| n.asset)
            .filter(|a| !a.is_external())
            .collect();
        let external: Vec<AssetId> = nodes
            .iter()
            .map(|n| n.asset)
            .filter(|a| a.is_external())
            .collect();
        let description = match meta.fleet_assets {
            Some(total) => format!(
                "{} of the {total} assets of the parent fleet are simulated in detail, under their \
                 parent IDs, with {} external nodes. The other {} parent assets are not simulated: \
                 they have no state, send no traffic and cannot affect this trace.",
                simulated.len(),
                external.len(),
                total.saturating_sub(simulated.len() as u64)
            ),
            None => format!(
                "{} parent-fleet assets are simulated in detail, under their parent IDs, with {} \
                 external nodes. No other asset is simulated.",
                simulated.len(),
                external.len()
            ),
        };
        let units = [
            ("time", "microseconds from the scenario epoch"),
            ("bytes", "bytes, unless kinds.json gives another meaning"),
            ("work", "micro reference jobs"),
            ("energy", "microjoules"),
            ("power", "milliwatts"),
            ("rate", "bytes per second"),
            ("temperature", "millikelvin"),
            ("fractions", "parts per million"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let mut files: Vec<String> = FILES.iter().map(|s| s.to_string()).collect();
        if self.topology.is_none() {
            files.retain(|f| f != "topology.json");
        }
        let seen: BTreeSet<RecordKind> = b.events.iter().map(|r| r.kind).collect();
        let header = Header {
            schema: SCHEMA.into(),
            label: LABEL.into(),
            run: RunInfo {
                scenario: sc.name.clone(),
                manifest: meta.manifest.clone(),
                seed: engine.seed(),
                episode: b.decisions.first().map_or(0, |d| d.key.episode),
                policy: meta.policy.clone(),
                params: meta.params.clone(),
                overrides: meta.overrides.clone(),
                policy_override: meta.policy_override.clone(),
                exporter: format!("oal-eval {}", env!("CARGO_PKG_VERSION")),
            },
            units,
            time_origin: TimeOrigin {
                epoch: "scenario epoch".into(),
                us: 0,
            },
            horizon_us: sc.horizon.0,
            manifest_digests: meta.manifest_digests.clone(),
            chain_head: engine.digest().to_string(),
            records: engine.ledger().len() as u64,
            decisions: b.decisions.len() as u64,
            observations: b.observations.len() as u64,
            capture: self.capture,
            roles,
            nodes,
            population: Population {
                description,
                fleet: meta.fleet.clone(),
                fleet_assets: meta.fleet_assets,
                simulated_fleet_assets: simulated,
                external_nodes: external,
            },
            files,
            notes: vec![
                "events.jsonl omits a field equal to its default: null, 0, \"ok\", [] or zero deltas.".into(),
                "Observers are the nodes whose knowledge the change updated. A node's perspective is the records it observed and its observation stream.".into(),
                "Private faults and injections appear only as ledger records, never in a local decision record.".into(),
                STORAGE_DELTA_NOTE.into(),
            ]
            .into_iter()
            .chain(meta.notes.iter().cloned())
            .collect(),
            partial: b.events.last().is_none_or(|r| r.kind != RecordKind::EpisodeEnd),
        };
        Ok(Trace {
            header,
            events: b.events,
            decisions: b.decisions,
            observations: b.observations,
            provision: self.provision,
            jobs: sc
                .jobs
                .iter()
                .map(|j| JobEntry {
                    id: j.id.0,
                    holder: j.holder,
                    release_us: j.release.0,
                    deadline_us: j.deadline.0,
                    value: j.value,
                    input_bytes: j.input_bytes,
                    result_bytes: j.result_bytes,
                    work: j.work,
                })
                .collect(),
            kinds: kind_table(&seen),
            topology: self.topology,
        })
    }
}

/// The action, status and fallback reason a decision's outcome records. The verifier checks each
/// exported line against this split of its `outcome`.
pub(crate) fn split_outcome(
    o: Outcome,
) -> (Action, DecisionStatus, Option<oal_core::FallbackReason>) {
    match o {
        Outcome::Applied(a) => (a, DecisionStatus::Applied, None),
        Outcome::Fallback(a, r) => (a, DecisionStatus::Fallback, Some(r)),
        Outcome::Stale(a) => (a, DecisionStatus::Stale, None),
        _ => (Action::Defer, DecisionStatus::Stale, None),
    }
}

fn scripted_topology(sc: &oal_core::Scenario) -> Topology {
    let nodes = sc
        .nodes
        .iter()
        .map(|n| NodeEntry {
            asset: n.asset,
            role: n.role.clone(),
            kind: n.kind,
        })
        .collect();
    let links = sc
        .links
        .iter()
        .map(|l| LinkEntry {
            a: l.a,
            b: l.b,
            ab: DirEntry {
                rate: l.ab.rate,
                delay_us: l.ab.delay.0,
            },
            ba: DirEntry {
                rate: l.ba.rate,
                delay_us: l.ba.delay.0,
            },
            acquisition_us: l.acquisition.0,
            windows: sc
                .contacts
                .windows(l.a, l.b)
                .iter()
                .map(|w| [w.start.0, w.end.0])
                .collect(),
        })
        .collect();
    let forecasts = sc
        .forecasts
        .iter()
        .map(|f| ForecastEntry {
            node: f.node,
            station: f.station,
            issued_us: f.issued.0,
            opens_us: f.opens.0,
            closes_us: f.closes.0,
            rate: f.rate,
        })
        .collect();
    Topology {
        contacts: "scripted".into(),
        nodes,
        links,
        forecasts,
    }
}
