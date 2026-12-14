//! Building the local decision record.
//!
//! [`LocalSensors::read`] samples a node's own state: its compute, storage, terminals, outbox
//! and its own transmit queues. [`build_record`] combines those readings with the node's
//! [`Knowledge`] and never sees the world, so a record cannot hold anything the node could not
//! know. The menu is [`oal_contract::estimate::placement_menu`] of the assembled record.

use crate::ids::{JobId, NodeIx};
use crate::kernel::Kernel;
use crate::knowledge::Knowledge;
use crate::message::Payload;
use crate::protocol::Stage;
use oal_contract::estimate::placement_menu;
use oal_contract::{
    Advert, AttemptView, ContactForecast, DecisionKind, Dur, JobInHand, LocalEvent, LocalRecord,
    Mode, OwnState, PeerAlias, PeerView, Time, Trigger, MAX_ATTEMPTS, MAX_FORECASTS, MAX_HISTORY,
    MAX_PEERS, RECORD_SCHEMA,
};

/// Per-peer values a node reads from its own outbox and transmit queues.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PeerLocal {
    pub out_queue_bytes: u64,
    pub inflight: u8,
    pub pending: u8,
    pub pending_bytes: u64,
}

/// A node's own state at one instant, for one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalSensors {
    pub mode: Mode,
    pub config_gen: u32,
    pub workers: u8,
    pub busy: u8,
    pub queue_len: u16,
    pub backlog: Dur,
    pub service: Dur,
    pub throttle_ppm: u32,
    pub soc_ppm: Option<u32>,
    pub reserve_ppm: u32,
    pub temp_mk: Option<i32>,
    pub hot_limit_mk: i32,
    pub storage_free: u64,
    pub terminals_free: u8,
    pub staged_results: u16,
    pub unplaced: u16,
    pub lease: u8,
    pub payload_mw: u32,
    pub radio_mw: u32,
    pub held_since: Time,
    pub copies_outstanding: u8,
    /// Indexed by peer alias.
    pub peers: Vec<PeerLocal>,
}

impl LocalSensors {
    /// Reads node `n`'s own state for the job it holds. `None` when it does not hold the job.
    pub fn read(k: &Kernel, n: NodeIx, job: JobId) -> Option<LocalSensors> {
        let node = &k.w.nodes[n];
        let now = k.now();
        let held = node.proto.held.get(&job)?;
        let peers = (0..node.know.peers.len())
            .map(|i| {
                let al = i as u8;
                let l = node.know.peers[i].link;
                let link = &k.w.links[l];
                let ch = &link.ch[link.dir_from(n).index()];
                let rate = link.dirs[link.dir_from(n).index()].rate;
                let queued: u64 = ch
                    .bulk
                    .iter()
                    .filter(|m| matches!(m.payload, Payload::Input { .. }))
                    .map(|m| m.bytes - m.progress)
                    .sum();
                let active = ch
                    .active
                    .as_ref()
                    .filter(|a| matches!(a.msg.payload, Payload::Input { .. }))
                    .map_or(0, |a| {
                        let el = now.saturating_since(a.started).0.max(0) as u128;
                        let done = ((el * rate as u128) / 1_000_000)
                            .min((a.msg.bytes - a.base) as u128)
                            as u64;
                        a.msg.bytes - a.base - done
                    });
                let mut p = PeerLocal {
                    out_queue_bytes: queued + active,
                    ..PeerLocal::default()
                };
                for o in node
                    .proto
                    .out
                    .values()
                    .filter(|o| o.peer.map(|x| x.0) == Some(al))
                {
                    match o.stage {
                        Stage::Accepted | Stage::Sent => p.inflight = p.inflight.saturating_add(1),
                        Stage::Outbox | Stage::Offered => {
                            p.pending = p.pending.saturating_add(1);
                            p.pending_bytes += node
                                .proto
                                .held
                                .get(&o.id.job)
                                .map_or(0, |h| h.job.input_bytes);
                        }
                        _ => {}
                    }
                }
                p
            })
            .collect();
        Some(LocalSensors {
            mode: node.ops.mode,
            config_gen: node.ops.config_gen,
            workers: node.compute.workers.len() as u8,
            busy: node.compute.busy(),
            queue_len: node.compute.queue.len().min(u16::MAX as usize) as u16,
            backlog: node.compute.backlog(now),
            service: node.compute.service_for(held.job.work),
            throttle_ppm: node.compute.scale_ppm,
            soc_ppm: node.power.soc_ppm_at(now),
            reserve_ppm: node.hardware.reserve_ppm,
            temp_mk: node.thermal.temp_mk_at(now),
            hot_limit_mk: node.hardware.hot_limit_mk,
            storage_free: k.storage_free(n),
            terminals_free: node
                .terminals
                .saturating_sub(node.terminals_used.len() as u8),
            staged_results: node.proto.results.len().min(u16::MAX as usize) as u16,
            unplaced: k.open_count(n).min(u16::MAX as usize) as u16,
            lease: k.sc.protocol.lease,
            payload_mw: node.hardware.payload_mw,
            radio_mw: node.hardware.radio_mw,
            held_since: held.since,
            copies_outstanding: k.copies_outstanding(n, job),
            peers,
        })
    }
}

/// Assembles the record for `job` from knowledge and local sensing, then fills the menu.
/// Returns the record and how many menu entries did not fit.
pub fn build_record(
    know: &Knowledge,
    s: &LocalSensors,
    job: JobId,
    trigger: Trigger,
    now: Time,
    due: Time,
) -> Option<(LocalRecord, usize)> {
    let jk = know.job(job)?;
    let alias = know.alias_of_job(job)?;
    let visible = |p: Option<u8>| p.filter(|a| (*a as usize) < MAX_PEERS).map(PeerAlias);
    let own = OwnState {
        mode: s.mode,
        config_gen: s.config_gen,
        workers: s.workers,
        busy: s.busy,
        queue_len: s.queue_len,
        backlog: s.backlog,
        service: s.service,
        throttle_ppm: s.throttle_ppm,
        soc_ppm: s.soc_ppm,
        reserve_ppm: s.reserve_ppm,
        temp_mk: s.temp_mk,
        hot_limit_mk: s.hot_limit_mk,
        storage_free: s.storage_free,
        terminals_free: s.terminals_free,
        staged_results: s.staged_results,
        unplaced: s.unplaced,
        lease: s.lease,
        payload_mw: s.payload_mw,
        radio_mw: s.radio_mw,
    };
    let job_view = JobInHand {
        alias,
        value: jk.job.value,
        deadline: jk.job.deadline,
        input_bytes: jk.job.input_bytes,
        result_bytes: jk.job.result_bytes,
        work: jk.job.work,
        held_since: s.held_since,
        copies_outstanding: s.copies_outstanding,
    };
    let mine: Vec<_> = know
        .attempts
        .iter()
        .filter(|a| a.id.job == job && a.peer.is_none_or(|p| (p as usize) < MAX_PEERS))
        .collect();
    let attempts = mine[mine.len().saturating_sub(MAX_ATTEMPTS)..]
        .iter()
        .map(|a| AttemptView {
            peer: a.peer.map(PeerAlias),
            sent: a.sent,
            state: a.state,
            evidence_at: a.evidence_at,
            query_pending: a.query_pending,
        })
        .collect();
    let peers = know
        .peers
        .iter()
        .enumerate()
        .take(MAX_PEERS)
        .map(|(i, p)| {
            let local = s.peers.get(i).cloned().unwrap_or_default();
            PeerView {
                alias: PeerAlias(i as u8),
                link: p.state,
                rate_out: p.rate_out,
                rate_in: p.rate_in,
                delay: p.delay,
                out_queue_bytes: local.out_queue_bytes,
                inflight: local.inflight,
                pending: local.pending,
                pending_bytes: local.pending_bytes,
                advert: know.valid_advert(i as u8, now).map(|(a, rx)| Advert {
                    sampled: a.sampled,
                    received: *rx,
                    workers: a.workers,
                    spare_slots: a.spare_slots,
                    queue: a.queue,
                    reserved: a.reserved,
                    backlog: a.backlog,
                    service: a.service,
                    ground_eta: a.ground_eta,
                    ground_hops: a.ground_hops,
                }),
                last_heard: p.last_heard,
            }
        })
        .collect();
    let forecasts = know
        .forecasts
        .iter()
        .filter(|f| f.closes >= now)
        .take(MAX_FORECASTS)
        .map(|f| ContactForecast {
            issued: f.issued,
            opens: f.opens,
            closes: f.closes,
            rate: f.rate,
        })
        .collect();
    let skip = know.history.len().saturating_sub(MAX_HISTORY);
    let history = know
        .history
        .iter()
        .skip(skip)
        .map(|e| LocalEvent {
            at: e.at,
            kind: e.kind,
            peer: visible(e.peer),
            job: e.job.and_then(|j| know.alias_of_job(j)),
        })
        .collect();
    let mut record = LocalRecord {
        schema: RECORD_SCHEMA,
        kind: DecisionKind::Placement,
        trigger,
        now,
        due,
        own,
        job: job_view,
        attempts,
        peers,
        forecasts,
        history,
        candidates: Vec::new(),
    };
    let (menu, overflow) = placement_menu(&record);
    record.candidates = menu;
    Some((record, overflow))
}

impl Kernel {
    /// The record node `n` would see now for `job`.
    pub(crate) fn local_record(
        &self,
        n: NodeIx,
        job: JobId,
        trigger: Trigger,
    ) -> Option<(LocalRecord, usize)> {
        let s = LocalSensors::read(self, n, job)?;
        let now = self.now();
        let d = &self.sc.decision;
        let due = now.saturating_add(d.timeout.unwrap_or(d.delay));
        build_record(&self.w.nodes[n].know, &s, job, trigger, now, due)
    }
}
