//! The peer protocol. Fixed behaviour, not a policy decision.
//!
//! - Nodes advertise bounded, expiring capacity to current neighbours when it changes (and repeat
//!   it every `advert_refresh`). Replies to offers, inputs and queries carry the replier's current
//!   advert, so adverts on one link always arrive in sampling order with the replies.
//! - A holder's `Offer{peer}` puts the job in that peer's outbox. An offer message leaves when the
//!   peer's latest advert shows a free slot not already claimed by an unanswered offer. A peer
//!   accepts iff it has buffer room and storage; the input transfer starts on acceptance.
//! - The receiver commits the input durably, then sends an application receipt. The sender keeps
//!   a recoverable copy until the receipt, and starts a receipt timer when its last byte leaves.
//! - Results travel hop by hop toward the earliest known ground return ([`choose_route`]), are
//!   staged there and sent on the station link, which queues them until the contact opens. Each
//!   hop acknowledges custody. A node forwards at most one result per job.
//! - Every message has an owner-local sequence; every attempt is `(job, issuer, ordinal)`.
//!
//! Job ordering is fixed: the open job with the earliest deadline, then release, then ID, is the
//! head; local queues are first in, first out. Placement is the only decision a policy owns.

use crate::compute::Task;
use crate::ids::{AttemptId, JobId, NodeIx};
use crate::kernel::Kernel;
use crate::knowledge::Obs;
use crate::ledger::{Delta, Outcome, Record, RecordKind, Subject};
use crate::message::{AdvertMsg, Custody, JobMsg, Message, Payload, ReplyStatus};
use crate::scenario::{JobSpec, NodeKind};
use crate::timers::TimerKind;
use oal_contract::estimate::{choose_route, Route};
use oal_contract::{AssetId, AttemptState, LinkState, LocalEventKind, Time, Trigger};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

/// A job whose input this node holds as the holder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Held {
    pub job: JobMsg,
    pub release: Time,
    pub since: Time,
    /// The node still has a recoverable copy of the input.
    pub has_input: bool,
    /// A result for the job exists at or has reached this node.
    pub completed: bool,
}

/// Where an attempt issued by this node stands, mechanically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Assigned to a peer's outbox; no offer sent yet.
    Outbox,
    /// Offer sent, no answer yet.
    Offered,
    /// Accepted; the input is queued or on the air.
    Accepted,
    /// Last input byte sent; waiting for the receipt.
    Sent,
    /// The receipt did not arrive in time.
    Unknown,
    Confirmed,
    Denied,
    /// Committed to this node's own queue.
    Local,
    Completed,
}

impl Stage {
    /// Counts as an outstanding copy.
    pub fn is_live(self) -> bool {
        !matches!(self, Stage::Denied | Stage::Completed)
    }
    /// Leaves the job open for another placement decision.
    pub fn leaves_open(self) -> bool {
        matches!(self, Stage::Unknown | Stage::Denied)
    }
    /// The contract's view.
    pub fn view(self) -> AttemptState {
        match self {
            Stage::Outbox | Stage::Offered | Stage::Accepted | Stage::Sent | Stage::Unknown => {
                AttemptState::Unknown
            }
            Stage::Confirmed | Stage::Local => AttemptState::Confirmed,
            Stage::Denied => AttemptState::Denied,
            Stage::Completed => AttemptState::Completed,
        }
    }
}

/// An attempt this node issued.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutAttempt {
    pub id: AttemptId,
    /// Worker alias and node; `None` for a local attempt.
    pub peer: Option<(u8, NodeIx)>,
    pub stage: Stage,
    pub sent: Time,
    pub receipt_timer: Option<u32>,
    /// Outstanding status query: query number and timer.
    pub query: Option<(u32, u32)>,
}

/// An attempt this node accepted as a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InStatus {
    Reserved,
    Committed,
    Running,
    Completed,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InAttempt {
    pub from: NodeIx,
    pub job: JobMsg,
    pub status: InStatus,
}

/// Where a result in this node's custody is going.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagedState {
    /// No ground return is known yet.
    Waiting,
    Queued {
        to: NodeIx,
    },
    /// Sent; awaiting the next hop's custody receipt.
    Sent {
        to: NodeIx,
    },
}

/// A result in this node's custody.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Staged {
    pub job: JobId,
    pub attempt: AttemptId,
    pub bytes: u64,
    pub model_version: u32,
    pub checksum: u64,
    pub created: Time,
    pub state: StagedState,
}

/// Key for occurrence counting of message identities.
pub type IdentKey = (
    crate::message::MsgKind,
    AssetId,
    Option<JobId>,
    Option<(AssetId, u16)>,
);

/// A node's protocol state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proto {
    pub held: crate::ids::SortedMap<JobId, Held>,
    /// Per peer alias: attempts assigned and not yet offered.
    pub outbox: Vec<VecDeque<AttemptId>>,
    pub out: crate::ids::SortedMap<AttemptId, OutAttempt>,
    pub inbound: crate::ids::SortedMap<AttemptId, InAttempt>,
    pub reserved: u8,
    pub reserved_bytes: u64,
    pub results: crate::ids::SortedMap<AttemptId, Staged>,
    pub seen_results: BTreeSet<JobId>,
    pub ordinals: crate::ids::SortedMap<JobId, u16>,
    pub next_query: u32,
    /// Per peer alias: the last advert sent, to send only changes.
    pub last_advert: Vec<Option<AdvertMsg>>,
    pub idents: crate::ids::SortedMap<IdentKey, u32>,
    /// Per job: the retry-deadline time currently armed and its timer.
    #[serde(default)]
    pub retry_armed: crate::ids::SortedMap<JobId, (Time, u32)>,
}

impl Proto {
    pub fn new(peers: usize) -> Proto {
        Proto {
            outbox: vec![VecDeque::new(); peers],
            last_advert: vec![None; peers],
            ..Proto::default()
        }
    }
}

/// The attempts a node issued for one job, by a range query on the attempt key (job first), so
/// per-job questions cost `O(log n)` rather than a scan of every attempt.
fn attempts_of(p: &Proto, job: JobId) -> impl Iterator<Item = &OutAttempt> {
    let first = AttemptId {
        job,
        issuer: AssetId(0),
        ordinal: 0,
    };
    p.out
        .iter_from(&first)
        .take_while(move |(id, _)| id.job == job)
        .map(|(_, a)| a)
}

/// The open jobs a node holds, in job order, as [`Kernel::is_open`] defines them, found in one
/// merged pass over its held jobs and its attempts (both keyed by job first).
fn open_held(p: &Proto) -> impl Iterator<Item = (&JobId, &Held)> {
    let mut out = p.out.iter().peekable();
    p.held.iter().filter(move |(id, h)| {
        let mut open = h.has_input && !h.completed;
        while let Some((a, o)) = out.peek() {
            if a.job > **id {
                break;
            }
            if a.job == **id && !o.stage.leaves_open() {
                open = false;
            }
            out.next();
        }
        open
    })
}

/// The checksum of a correct result: deterministic in job and model version.
pub fn expected_checksum(job: JobId, model_version: u32) -> u64 {
    let mut b = Vec::with_capacity(12);
    b.extend_from_slice(&job.0.to_le_bytes());
    b.extend_from_slice(&model_version.to_le_bytes());
    oal_contract::fnv1a64(&b)
}

impl From<&JobSpec> for JobMsg {
    fn from(s: &JobSpec) -> JobMsg {
        JobMsg {
            id: s.id,
            input_bytes: s.input_bytes,
            result_bytes: s.result_bytes,
            work: s.work,
            deadline: s.deadline,
            value: s.value,
            model_version: s.model_version,
        }
    }
}

impl Kernel {
    // ----- local state queries -------------------------------------------------------------

    /// Positions free for new inputs: idle workers plus buffer slots, less occupancy.
    pub(crate) fn spare_slots(&self, n: NodeIx) -> u8 {
        let node = &self.w.nodes[n];
        if node.compute.workers.is_empty() {
            return 0;
        }
        let cap = node.compute.workers.len() as u32 + node.buffer_slots as u32;
        let occ = node.compute.busy() as u32
            + node.compute.queue.len() as u32
            + node.proto.reserved as u32;
        cap.saturating_sub(occ).min(u8::MAX as u32) as u8
    }

    pub(crate) fn storage_free(&self, n: NodeIx) -> u64 {
        let node = &self.w.nodes[n];
        node.storage_cap
            .saturating_sub(node.storage_used + node.proto.reserved_bytes)
    }

    fn take_storage(&mut self, n: NodeIx, bytes: u64) {
        let node = &mut self.w.nodes[n];
        node.storage_used += bytes;
        if node.storage_used > node.storage_cap {
            let mut rec = Record::new(RecordKind::StorageOverflow, Subject::None);
            rec.actor = Some(node.asset);
            rec.bytes = node.storage_used - node.storage_cap;
            self.log(rec);
        }
    }

    fn free_storage(&mut self, n: NodeIx, bytes: u64) {
        let node = &mut self.w.nodes[n];
        node.storage_used = node.storage_used.saturating_sub(bytes);
    }

    /// A job is open when its holder still has the input, no result exists, and every attempt
    /// for it has been denied or has gone unconfirmed past its receipt timeout.
    pub(crate) fn is_open(&self, n: NodeIx, job: JobId) -> bool {
        let p = &self.w.nodes[n].proto;
        let Some(h) = p.held.get(&job) else {
            return false;
        };
        h.has_input && !h.completed && attempts_of(p, job).all(|a| a.stage.leaves_open())
    }

    /// The open job that gets the next decision.
    pub(crate) fn head_open(&self, n: NodeIx) -> Option<JobId> {
        open_held(&self.w.nodes[n].proto)
            .min_by_key(|(id, h)| (h.job.deadline, h.release, **id))
            .map(|(id, _)| *id)
    }

    pub(crate) fn open_count(&self, n: NodeIx) -> usize {
        open_held(&self.w.nodes[n].proto).count()
    }

    pub(crate) fn copies_outstanding(&self, n: NodeIx, job: JobId) -> u8 {
        attempts_of(&self.w.nodes[n].proto, job)
            .filter(|a| a.stage.is_live())
            .count() as u8
    }

    /// This node's routing choice: own earliest contact, or a neighbour's advertised route.
    /// For a local route also returns the station node.
    pub(crate) fn route(&self, n: NodeIx) -> (Route, Option<NodeIx>) {
        let now = self.now();
        let k = &self.w.nodes[n].know;
        let own = k
            .forecasts
            .iter()
            .filter(|f| f.closes >= now)
            .min_by_key(|f| (f.opens, f.closes, f.station));
        let peers = (0..k.peers.len()).filter_map(|i| {
            let (a, _) = k.valid_advert(i as u8, now)?;
            Some((
                oal_contract::PeerAlias(i as u8),
                a.ground_eta?,
                a.ground_hops,
            ))
        });
        let r = choose_route(own.map(|f| f.opens), peers);
        let station = match r {
            Route::Local { .. } => own
                .and_then(|f| k.stations.iter().find(|s| s.asset == f.station))
                .map(|s| s.node),
            _ => None,
        };
        (r, station)
    }

    /// The node's current advertisement.
    pub(crate) fn current_advert(&self, n: NodeIx) -> AdvertMsg {
        let now = self.now();
        let node = &self.w.nodes[n];
        let (eta, hops) = match self.route(n).0 {
            Route::Local { eta } => (Some(eta), 0),
            Route::Peer { eta, hops, .. } => (Some(eta), hops),
            Route::Unknown => (None, 0),
        };
        AdvertMsg {
            sampled: now,
            expires: now.saturating_add(self.sc.protocol.advert_ttl),
            workers: node.compute.workers.len() as u8,
            spare_slots: self.spare_slots(n),
            queue: node.compute.queue.len().min(u16::MAX as usize) as u16,
            reserved: node.proto.reserved,
            backlog: node.compute.backlog(now),
            service: node.compute.service_per_ref(),
            ground_eta: eta,
            ground_hops: hops,
        }
    }

    fn peer_alias(&self, n: NodeIx, other: NodeIx) -> Option<u8> {
        let asset = self.w.nodes[other].asset;
        self.w.nodes[n].know.alias_of_peer(asset)
    }

    fn next_attempt(&mut self, n: NodeIx, job: JobId) -> AttemptId {
        let issuer = self.asset(n);
        let o = self.w.nodes[n]
            .proto
            .ordinals
            .entry_or_insert_with(job, || 0);
        *o += 1;
        AttemptId {
            job,
            issuer,
            ordinal: *o,
        }
    }

    pub(crate) fn set_stage(&mut self, n: NodeIx, a: AttemptId, stage: Stage, evidence: bool) {
        if let Some(o) = self.w.nodes[n].proto.out.get_mut(&a) {
            o.stage = stage;
        }
        self.observe(
            n,
            Obs::AttemptState {
                id: a,
                state: stage.view(),
                evidence,
            },
        );
    }

    fn stage(&self, n: NodeIx, a: AttemptId) -> Option<Stage> {
        self.w.nodes[n].proto.out.get(&a).map(|o| o.stage)
    }

    // ----- release and actions -------------------------------------------------------------

    pub(crate) fn on_release(&mut self, n: NodeIx, jix: usize) {
        let spec = self.sc.jobs[jix].clone();
        let job = JobMsg::from(&spec);
        let now = self.now();
        self.w.nodes[n].proto.held.insert(
            spec.id,
            Held {
                job: job.clone(),
                release: spec.release,
                since: now,
                has_input: true,
                completed: false,
            },
        );
        let mut rec = Record::new(RecordKind::JobReleased, Subject::Job(spec.id));
        rec.actor = Some(self.asset(n));
        rec.bytes = spec.input_bytes;
        rec.delta.storage = spec.input_bytes as i64;
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.take_storage(n, spec.input_bytes);
        self.observe(n, Obs::Job { job });
        self.local_event(n, LocalEventKind::Released, None, Some(spec.id));
        self.trigger(n, Trigger::Release);
        self.cause = prev;
    }

    /// Commits the job to the local queue.
    pub(crate) fn act_run_local(&mut self, n: NodeIx, job: JobId) {
        let a = self.next_attempt(n, job);
        let now = self.now();
        let work = self.w.nodes[n]
            .proto
            .held
            .get(&job)
            .map_or(0, |h| h.job.work);
        self.w.nodes[n].proto.out.insert(
            a,
            OutAttempt {
                id: a,
                peer: None,
                stage: Stage::Local,
                sent: now,
                receipt_timer: None,
                query: None,
            },
        );
        self.observe(n, Obs::Issued { id: a, peer: None });
        let mut rec = Record::new(RecordKind::AttemptAssigned, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.compute_enqueue(
            n,
            Task {
                job,
                attempt: a,
                work,
                queued: now,
            },
        );
        self.cause = prev;
    }

    /// Assigns the job to a peer's outbox.
    pub(crate) fn act_offer(&mut self, n: NodeIx, job: JobId, alias: u8) {
        let Some(peer) = self.w.nodes[n]
            .know
            .peers
            .get(alias as usize)
            .map(|p| p.node)
        else {
            return;
        };
        let a = self.next_attempt(n, job);
        let now = self.now();
        let node = &mut self.w.nodes[n];
        node.proto.out.insert(
            a,
            OutAttempt {
                id: a,
                peer: Some((alias, peer)),
                stage: Stage::Outbox,
                sent: now,
                receipt_timer: None,
                query: None,
            },
        );
        node.proto.outbox[alias as usize].push_back(a);
        self.observe(
            n,
            Obs::Issued {
                id: a,
                peer: Some(alias),
            },
        );
        let mut rec = Record::new(RecordKind::AttemptAssigned, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(peer));
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.pump_outbox(n, alias);
        self.cause = prev;
    }

    /// Sends a status query for the unconfirmed attempt at `alias`.
    pub(crate) fn act_query(&mut self, n: NodeIx, job: JobId, alias: u8) {
        let target = self.w.nodes[n]
            .proto
            .out
            .values()
            .filter(|o| {
                o.id.job == job
                    && o.peer.map(|p| p.0) == Some(alias)
                    && o.stage == Stage::Unknown
                    && o.query.is_none()
            })
            .map(|o| (o.id, o.peer.expect("peer").1))
            .last();
        let Some((a, peer)) = target else { return };
        let q = {
            let p = &mut self.w.nodes[n].proto;
            p.next_query += 1;
            p.next_query
        };
        let mut rec = Record::new(RecordKind::QuerySent, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(peer));
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.send(
            n,
            peer,
            Payload::Query {
                attempt: a,
                query: q,
            },
            0,
        );
        let at = self.now().saturating_add(self.sc.protocol.query_timeout);
        let id = self.set_timer(
            n,
            at,
            TimerKind::Query {
                attempt: a,
                query: q,
            },
        );
        if let Some(o) = self.w.nodes[n].proto.out.get_mut(&a) {
            o.query = Some((q, id));
        }
        self.observe(
            n,
            Obs::QueryPending {
                id: a,
                pending: true,
            },
        );
        self.local_event(n, LocalEventKind::QuerySent, Some(alias), Some(job));
        self.cause = prev;
    }

    /// Sends offers for outbox jobs while the peer's advert shows unclaimed free slots.
    pub(crate) fn pump_outbox(&mut self, n: NodeIx, alias: u8) {
        let now = self.now();
        loop {
            let node = &self.w.nodes[n];
            if node
                .proto
                .outbox
                .get(alias as usize)
                .is_none_or(|q| q.is_empty())
            {
                return;
            }
            let spare = node
                .know
                .valid_advert(alias, now)
                .map_or(0, |(a, _)| a.spare_slots as i32);
            let offered = node
                .proto
                .out
                .values()
                .filter(|o| o.peer.map(|p| p.0) == Some(alias) && o.stage == Stage::Offered)
                .count() as i32;
            if spare - offered <= 0 {
                return;
            }
            let a = self.w.nodes[n].proto.outbox[alias as usize]
                .pop_front()
                .expect("nonempty");
            let Some(peer) = self.w.nodes[n]
                .proto
                .out
                .get(&a)
                .and_then(|o| o.peer)
                .map(|p| p.1)
            else {
                continue;
            };
            let Some(job) = self.w.nodes[n]
                .proto
                .held
                .get(&a.job)
                .map(|h| h.job.clone())
            else {
                continue;
            };
            self.set_stage(n, a, Stage::Offered, false);
            self.send(n, peer, Payload::Offer { attempt: a, job }, 0);
            self.local_event(n, LocalEventKind::OfferSent, Some(alias), Some(a.job));
        }
    }

    // ----- message handling ----------------------------------------------------------------

    /// A message reached node `n`.
    pub(crate) fn protocol_on_message(&mut self, n: NodeIx, msg: Message) {
        if self.w.nodes[n].kind == NodeKind::Ground {
            return self.ground_on_message(n, msg);
        }
        let from = msg.from;
        let alias = self.peer_alias(n, from);
        if let Some(al) = alias {
            self.observe(n, Obs::Heard { alias: al });
        }
        match msg.payload {
            Payload::Advert(adv) => self.take_advert(n, alias, adv),
            Payload::Offer { attempt, job } => self.on_offer(n, from, attempt, job),
            Payload::Accept { attempt, advert } => {
                self.take_advert(n, alias, advert);
                if self.stage(n, attempt) == Some(Stage::Offered) {
                    self.set_stage(n, attempt, Stage::Accepted, true);
                    self.local_event(n, LocalEventKind::Accepted, alias, Some(attempt.job));
                    if let Some(job) = self.w.nodes[n]
                        .proto
                        .held
                        .get(&attempt.job)
                        .map(|h| h.job.clone())
                    {
                        let bytes = job.input_bytes;
                        self.send(n, from, Payload::Input { attempt, job }, bytes);
                    }
                }
                if let Some(al) = alias {
                    self.pump_outbox(n, al);
                }
            }
            Payload::Deny { attempt, advert } => {
                self.take_advert(n, alias, advert);
                if self.stage(n, attempt) == Some(Stage::Offered) {
                    self.set_stage(n, attempt, Stage::Denied, true);
                    self.local_event(n, LocalEventKind::Denied, alias, Some(attempt.job));
                    self.trigger(n, Trigger::Deny);
                }
            }
            Payload::Input { attempt, job } => self.on_input(n, from, attempt, job),
            Payload::Receipt { custody, advert } => {
                if let Some(adv) = advert {
                    self.take_advert(n, alias, adv);
                }
                self.on_receipt(n, alias, custody);
            }
            Payload::Result {
                attempt,
                model_version,
                checksum,
                created,
            } => self.on_result(
                n,
                from,
                attempt,
                msg.bytes,
                model_version,
                checksum,
                created,
            ),
            Payload::Query { attempt, query } => {
                let status = match self.w.nodes[n]
                    .proto
                    .inbound
                    .get(&attempt)
                    .map(|i| i.status)
                {
                    Some(InStatus::Reserved) => ReplyStatus::InputMissing,
                    Some(InStatus::Committed) => ReplyStatus::Committed,
                    Some(InStatus::Running) => ReplyStatus::Running,
                    Some(InStatus::Completed) => ReplyStatus::Completed,
                    None => ReplyStatus::Unknown,
                };
                let advert = self.advert_for(n, from);
                self.send(
                    n,
                    from,
                    Payload::Reply {
                        attempt,
                        query,
                        status,
                        advert,
                    },
                    0,
                );
            }
            Payload::Reply {
                attempt,
                query,
                status,
                advert,
            } => {
                self.take_advert(n, alias, advert);
                self.on_reply(n, alias, attempt, query, status);
            }
            Payload::Command(cmd) => self.ops_on_command(n, from, cmd),
            // Reports travel from satellites to ground; a satellite ignores them.
            Payload::CommandStatus(_) | Payload::Health(_) | Payload::Incident(_) => {}
        }
    }

    /// The advert as sent to peer `alias`: with poisoned reverse, a node whose route goes
    /// through that peer tells it no route.
    fn advert_to(&self, n: NodeIx, alias: u8, base: &AdvertMsg) -> AdvertMsg {
        let mut adv = base.clone();
        if let Route::Peer { alias: via, .. } = self.route(n).0 {
            if via.0 == alias {
                adv.ground_eta = None;
                adv.ground_hops = 0;
            }
        }
        adv
    }

    /// The current advert for `to`, recorded as last sent because it travels in a reply.
    fn advert_for(&mut self, n: NodeIx, to: NodeIx) -> AdvertMsg {
        let base = self.current_advert(n);
        match self.peer_alias(n, to) {
            Some(al) => {
                let adv = self.advert_to(n, al, &base);
                self.w.nodes[n].proto.last_advert[al as usize] = Some(adv.clone());
                adv
            }
            None => base,
        }
    }

    fn take_advert(&mut self, n: NodeIx, alias: Option<u8>, adv: AdvertMsg) {
        let Some(al) = alias else { return };
        let now = self.now();
        let changed = self.w.nodes[n]
            .know
            .valid_advert(al, now)
            .is_none_or(|(old, _)| !old.same_content(&adv));
        let before = self.route(n).0;
        self.observe(
            n,
            Obs::Advert {
                alias: al,
                advert: adv,
            },
        );
        if changed {
            self.local_event(n, LocalEventKind::Advert, Some(al), None);
            self.trigger(n, Trigger::Advert);
            self.rearm_retry_deadlines(n);
            if self.route(n).0 != before {
                // The route this node advertises changed: tell the neighbours, and send any
                // result that was waiting for a route.
                self.advert_dirty.insert(n);
                self.reroute_waiting(n);
            }
        }
        self.pump_outbox(n, al);
    }

    fn on_offer(&mut self, n: NodeIx, from: NodeIx, a: AttemptId, job: JobMsg) {
        let known = self.w.nodes[n].proto.inbound.contains_key(&a);
        let ok = known
            || (self.w.nodes[n].kind == NodeKind::Compute
                && self.spare_slots(n) > 0
                && self.storage_free(n) >= job.input_bytes);
        let mut rec = Record::new(
            if ok {
                RecordKind::OfferAccepted
            } else {
                RecordKind::OfferDenied
            },
            Subject::Attempt(a),
        );
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(from));
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        if ok && !known {
            let p = &mut self.w.nodes[n].proto;
            p.inbound.insert(
                a,
                InAttempt {
                    from,
                    job: job.clone(),
                    status: InStatus::Reserved,
                },
            );
            p.reserved += 1;
            p.reserved_bytes += job.input_bytes;
            self.observe(n, Obs::Job { job });
            self.advert_dirty.insert(n);
        }
        let advert = self.advert_for(n, from);
        let payload = if ok {
            Payload::Accept { attempt: a, advert }
        } else {
            Payload::Deny { attempt: a, advert }
        };
        self.send(n, from, payload, 0);
        self.cause = prev;
    }

    fn on_input(&mut self, n: NodeIx, from: NodeIx, a: AttemptId, job: JobMsg) {
        let status = self.w.nodes[n].proto.inbound.get(&a).map(|i| i.status);
        match status {
            Some(InStatus::Reserved) => {
                let p = &mut self.w.nodes[n].proto;
                p.reserved -= 1;
                p.reserved_bytes = p.reserved_bytes.saturating_sub(job.input_bytes);
            }
            None if self.spare_slots(n) > 0 && self.storage_free(n) >= job.input_bytes => {
                self.w.nodes[n].proto.inbound.insert(
                    a,
                    InAttempt {
                        from,
                        job: job.clone(),
                        status: InStatus::Reserved,
                    },
                );
            }
            None => return,
            Some(_) => {
                // A repeated input for a committed attempt: acknowledge again, change nothing.
                let advert = self.advert_for(n, from);
                self.send(
                    n,
                    from,
                    Payload::Receipt {
                        custody: Custody::Input(a),
                        advert: Some(advert),
                    },
                    0,
                );
                return;
            }
        }
        if let Some(i) = self.w.nodes[n].proto.inbound.get_mut(&a) {
            i.status = InStatus::Committed;
        }
        let mut rec = Record::new(RecordKind::InputCommitted, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(from));
        rec.bytes = job.input_bytes;
        rec.delta.storage = job.input_bytes as i64;
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.take_storage(n, job.input_bytes);
        let alias = self.peer_alias(n, from);
        self.observe(n, Obs::Job { job: job.clone() });
        self.local_event(n, LocalEventKind::InputCommitted, alias, Some(job.id));
        let now = self.now();
        self.compute_enqueue(
            n,
            Task {
                job: job.id,
                attempt: a,
                work: job.work,
                queued: now,
            },
        );
        let advert = self.advert_for(n, from);
        self.send(
            n,
            from,
            Payload::Receipt {
                custody: Custody::Input(a),
                advert: Some(advert),
            },
            0,
        );
        self.advert_dirty.insert(n);
        self.cause = prev;
    }

    fn on_receipt(&mut self, n: NodeIx, alias: Option<u8>, custody: Custody) {
        match custody {
            Custody::Input(a) => {
                let Some(stage) = self.stage(n, a) else {
                    return;
                };
                if matches!(stage, Stage::Completed | Stage::Confirmed) {
                    return;
                }
                if let Some(t) = self.w.nodes[n]
                    .proto
                    .out
                    .get_mut(&a)
                    .and_then(|o| o.receipt_timer.take())
                {
                    self.cancel_timer(n, t);
                }
                self.set_stage(n, a, Stage::Confirmed, true);
                let mut rec = Record::new(RecordKind::InputReceipted, Subject::Attempt(a));
                rec.actor = Some(self.asset(n));
                rec.observers = vec![self.asset(n)];
                let seq = self.log(rec);
                let prev = self.cause.replace(seq);
                self.local_event(n, LocalEventKind::Receipt, alias, Some(a.job));
                self.release_input_if_unneeded(n, a.job);
                self.cause = prev;
            }
            Custody::Result(a) => {
                if let Some(s) = self.w.nodes[n].proto.results.remove(&a) {
                    self.free_storage(n, s.bytes);
                    let mut rec = Record::new(RecordKind::CustodyReleased, Subject::Attempt(a));
                    rec.actor = Some(self.asset(n));
                    rec.delta.storage = -(s.bytes as i64);
                    rec.observers = vec![self.asset(n)];
                    self.log(rec);
                    self.advert_dirty.insert(n);
                }
            }
        }
    }

    /// Drops the holder's recoverable copy once no attempt still needs it.
    fn release_input_if_unneeded(&mut self, n: NodeIx, job: JobId) {
        let p = &self.w.nodes[n].proto;
        let needed = p.out.values().any(|o| {
            o.id.job == job
                && matches!(
                    o.stage,
                    Stage::Outbox | Stage::Offered | Stage::Accepted | Stage::Local
                )
        });
        let Some(h) = p.held.get(&job) else { return };
        if needed || !h.has_input {
            return;
        }
        let bytes = h.job.input_bytes;
        if let Some(h) = self.w.nodes[n].proto.held.get_mut(&job) {
            h.has_input = false;
        }
        self.free_storage(n, bytes);
        let mut rec = Record::new(RecordKind::CustodyReleased, Subject::Job(job));
        rec.actor = Some(self.asset(n));
        rec.delta.storage = -(bytes as i64);
        rec.observers = vec![self.asset(n)];
        self.log(rec);
    }

    #[allow(clippy::too_many_arguments)]
    fn on_result(
        &mut self,
        n: NodeIx,
        from: NodeIx,
        a: AttemptId,
        bytes: u64,
        model_version: u32,
        checksum: u64,
        created: Time,
    ) {
        let alias = self.peer_alias(n, from);
        let advert = alias.map(|_| self.advert_for(n, from));
        self.send(
            n,
            from,
            Payload::Receipt {
                custody: Custody::Result(a),
                advert,
            },
            0,
        );
        if a.issuer == self.asset(n) && self.stage(n, a).is_some() {
            self.set_stage(n, a, Stage::Completed, true);
            if let Some(h) = self.w.nodes[n].proto.held.get_mut(&a.job) {
                h.completed = true;
            }
            self.release_input_if_unneeded(n, a.job);
        }
        self.local_event(n, LocalEventKind::ResultReceived, alias, Some(a.job));
        let staged = Staged {
            job: a.job,
            attempt: a,
            bytes,
            model_version,
            checksum,
            created,
            state: StagedState::Waiting,
        };
        let mut rec = Record::new(RecordKind::ResultReceived, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(from));
        rec.bytes = bytes;
        rec.sampled = Some(created);
        rec.received = Some(self.now());
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        if self.accept_result(n, staged) {
            self.route_result(n, a);
        }
        self.cause = prev;
    }

    fn on_reply(
        &mut self,
        n: NodeIx,
        alias: Option<u8>,
        a: AttemptId,
        q: u32,
        status: ReplyStatus,
    ) {
        let Some(o) = self.w.nodes[n].proto.out.get_mut(&a) else {
            return;
        };
        let pending = o.query.filter(|(qq, _)| *qq == q).map(|(_, t)| t);
        if pending.is_some() {
            o.query = None;
        }
        let stage = o.stage;
        if let Some(t) = pending {
            self.cancel_timer(n, t);
            self.observe(
                n,
                Obs::QueryPending {
                    id: a,
                    pending: false,
                },
            );
        }
        let mut rec = Record::new(RecordKind::ReplyReceived, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.outcome = Outcome::Status(status);
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.local_event(n, LocalEventKind::StatusReply, alias, Some(a.job));
        // A reply is processed once: only an attempt still awaiting evidence changes.
        if matches!(stage, Stage::Sent | Stage::Unknown | Stage::Accepted) {
            let next = match status {
                ReplyStatus::Completed => Stage::Completed,
                s if s.is_positive() => Stage::Confirmed,
                _ => Stage::Denied,
            };
            if next == Stage::Completed {
                // The holder knows a result exists but does not have it; keep the job closed.
                if let Some(o) = self.w.nodes[n].proto.out.get_mut(&a) {
                    o.stage = Stage::Confirmed;
                }
                self.observe(
                    n,
                    Obs::AttemptState {
                        id: a,
                        state: AttemptState::Completed,
                        evidence: true,
                    },
                );
            } else {
                self.set_stage(n, a, next, true);
            }
            if let Some(t) = self.w.nodes[n]
                .proto
                .out
                .get_mut(&a)
                .and_then(|o| o.receipt_timer.take())
            {
                self.cancel_timer(n, t);
            }
        }
        self.trigger(n, Trigger::StatusReply);
        self.cause = prev;
    }

    // ----- sender side, links, compute ----------------------------------------------------

    /// The last byte of a message left node `n`.
    pub(crate) fn protocol_on_sent(&mut self, n: NodeIx, msg: &Message) {
        match &msg.payload {
            Payload::Input { attempt, .. } => {
                if self.stage(n, *attempt) == Some(Stage::Accepted) {
                    self.set_stage(n, *attempt, Stage::Sent, false);
                    let at = self.now().saturating_add(self.sc.protocol.receipt_timeout);
                    let id = self.set_timer(n, at, TimerKind::Receipt { attempt: *attempt });
                    if let Some(o) = self.w.nodes[n].proto.out.get_mut(attempt) {
                        o.receipt_timer = Some(id);
                    }
                    let alias = self.peer_alias(n, msg.to);
                    self.local_event(n, LocalEventKind::InputSent, alias, Some(attempt.job));
                }
            }
            Payload::Result { attempt, .. } => {
                if let Some(s) = self.w.nodes[n].proto.results.get_mut(attempt) {
                    if let StagedState::Queued { to } = s.state {
                        s.state = StagedState::Sent { to };
                    }
                }
                let alias = self.peer_alias(n, msg.to);
                self.local_event(n, LocalEventKind::ResultSent, alias, Some(attempt.job));
            }
            Payload::Command(c) => self.ground_command_sent(n, c.id),
            _ => {}
        }
    }

    /// The link from `n` to `other` came up or went down.
    pub(crate) fn protocol_on_link(&mut self, n: NodeIx, other: NodeIx, up: bool) {
        if self.w.nodes[n].kind == NodeKind::Ground {
            return self.operator_on_link(n, other, up);
        }
        if let Some(al) = self.peer_alias(n, other) {
            if up {
                self.w.nodes[n].proto.last_advert[al as usize] = None;
                self.advert_dirty.insert(n);
                self.pump_outbox(n, al);
            }
            self.trigger(n, Trigger::LinkChange);
        }
    }

    pub(crate) fn sense_link(&mut self, n: NodeIx, other: NodeIx, state: LinkState) {
        let asset = self.asset(other);
        let k = &self.w.nodes[n].know;
        if let Some(al) = k.alias_of_peer(asset) {
            self.observe(n, Obs::PeerLink { alias: al, state });
            let kind = if state == LinkState::Up {
                LocalEventKind::LinkUp
            } else {
                LocalEventKind::LinkDown
            };
            if state != LinkState::Acquiring {
                self.local_event(n, kind, Some(al), None);
            }
        } else if let Some(i) = k.stations.iter().position(|s| s.asset == asset) {
            self.observe(n, Obs::StationLink { index: i, state });
        }
    }

    pub(crate) fn protocol_on_task_started(&mut self, n: NodeIx, a: AttemptId) {
        if let Some(i) = self.w.nodes[n].proto.inbound.get_mut(&a) {
            i.status = InStatus::Running;
        }
        self.advert_dirty.insert(n);
    }

    /// A task finished on node `n`: produce the result and route it.
    pub(crate) fn protocol_on_task_done(&mut self, n: NodeIx, task: &Task) {
        let a = task.attempt;
        let now = self.now();
        let job = if a.issuer == self.asset(n) {
            self.set_stage(n, a, Stage::Completed, true);
            let h = self.w.nodes[n]
                .proto
                .held
                .get_mut(&a.job)
                .expect("local attempt has a held job");
            h.completed = true;
            h.has_input = false;
            h.job.clone()
        } else {
            let i = self.w.nodes[n]
                .proto
                .inbound
                .get_mut(&a)
                .expect("remote attempt was committed");
            i.status = InStatus::Completed;
            i.job.clone()
        };
        self.free_storage(n, job.input_bytes);
        let staged = Staged {
            job: job.id,
            attempt: a,
            bytes: job.result_bytes,
            model_version: job.model_version,
            checksum: expected_checksum(job.id, job.model_version),
            created: now,
            state: StagedState::Waiting,
        };
        if self.accept_result(n, staged) {
            self.route_result(n, a);
        }
    }

    /// Takes custody of a result unless this node already handled one for the same job.
    fn accept_result(&mut self, n: NodeIx, s: Staged) -> bool {
        if !self.w.nodes[n].proto.seen_results.insert(s.job) {
            let mut rec = Record::new(RecordKind::ResultDiscarded, Subject::Attempt(s.attempt));
            rec.actor = Some(self.asset(n));
            rec.outcome = Outcome::Duplicate;
            rec.observers = vec![self.asset(n)];
            self.log(rec);
            return false;
        }
        self.take_storage(n, s.bytes);
        self.w.nodes[n].proto.results.insert(s.attempt, s);
        self.advert_dirty.insert(n);
        true
    }

    /// Sends a result in custody toward ground, or leaves it waiting for a route.
    fn route_result(&mut self, n: NodeIx, a: AttemptId) {
        let Some(s) = self.w.nodes[n].proto.results.get(&a).cloned() else {
            return;
        };
        if s.state != StagedState::Waiting {
            return;
        }
        let (route, station) = self.route(n);
        let to = match route {
            Route::Local { .. } => station,
            Route::Peer { alias, .. } => self.w.nodes[n]
                .know
                .peers
                .get(alias.0 as usize)
                .map(|p| p.node),
            Route::Unknown => None,
        };
        let Some(to) = to else { return };
        let kind = if matches!(route, Route::Local { .. }) {
            RecordKind::ResultStaged
        } else {
            RecordKind::ResultForwarded
        };
        let mut rec = Record::new(kind, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(to));
        rec.bytes = s.bytes;
        rec.sampled = Some(s.created);
        rec.delta = Delta::default();
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        if kind == RecordKind::ResultStaged {
            self.local_event(n, LocalEventKind::ResultStaged, None, Some(a.job));
        }
        if let Some(st) = self.w.nodes[n].proto.results.get_mut(&a) {
            st.state = StagedState::Queued { to };
        }
        self.send(
            n,
            to,
            Payload::Result {
                attempt: a,
                model_version: s.model_version,
                checksum: s.checksum,
                created: s.created,
            },
            s.bytes,
        );
        self.cause = prev;
    }

    fn reroute_waiting(&mut self, n: NodeIx) {
        let waiting: Vec<AttemptId> = self.w.nodes[n]
            .proto
            .results
            .iter()
            .filter(|(_, s)| s.state == StagedState::Waiting)
            .map(|(a, _)| *a)
            .collect();
        for a in waiting {
            self.route_result(n, a);
        }
    }

    /// A protocol timer fired.
    pub(crate) fn protocol_on_timer(&mut self, n: NodeIx, kind: TimerKind) {
        match kind {
            TimerKind::Receipt { attempt } => {
                if self.stage(n, attempt) != Some(Stage::Sent) {
                    return;
                }
                if let Some(o) = self.w.nodes[n].proto.out.get_mut(&attempt) {
                    o.receipt_timer = None;
                }
                self.set_stage(n, attempt, Stage::Unknown, false);
                let mut rec = Record::new(RecordKind::ReceiptTimeout, Subject::Attempt(attempt));
                rec.actor = Some(self.asset(n));
                rec.observers = vec![self.asset(n)];
                let seq = self.log(rec);
                let prev = self.cause.replace(seq);
                let alias = self.stage_alias(n, attempt);
                self.local_event(n, LocalEventKind::ReceiptTimeout, alias, Some(attempt.job));
                self.trigger(n, Trigger::ReceiptTimeout);
                self.arm_retry_deadline(n, attempt.job);
                self.cause = prev;
            }
            TimerKind::Query { attempt, query } => {
                let Some(o) = self.w.nodes[n].proto.out.get_mut(&attempt) else {
                    return;
                };
                if o.query.map(|q| q.0) != Some(query) {
                    return;
                }
                o.query = None;
                self.observe(
                    n,
                    Obs::QueryPending {
                        id: attempt,
                        pending: false,
                    },
                );
                let mut rec = Record::new(RecordKind::QueryTimeout, Subject::Attempt(attempt));
                rec.actor = Some(self.asset(n));
                rec.observers = vec![self.asset(n)];
                self.log(rec);
                let alias = self.stage_alias(n, attempt);
                self.local_event(n, LocalEventKind::QueryTimeout, alias, Some(attempt.job));
                self.trigger(n, Trigger::QueryTimeout);
            }
            TimerKind::RetryDeadline { job } => {
                if !self.is_open(n, job) {
                    return;
                }
                let mut rec = Record::new(RecordKind::RetryDeadline, Subject::Job(job));
                rec.actor = Some(self.asset(n));
                rec.observers = vec![self.asset(n)];
                self.log(rec);
                self.local_event(n, LocalEventKind::RetryDeadline, None, Some(job));
                self.trigger(n, Trigger::RetryDeadline);
            }
            TimerKind::AdvertRefresh => {
                let base = self.current_advert(n);
                for (al, peer) in self.up_peers(n) {
                    let adv = self.advert_to(n, al, &base);
                    self.w.nodes[n].proto.last_advert[al as usize] = Some(adv.clone());
                    self.send(n, peer, Payload::Advert(adv), 0);
                }
                let at = self.now().saturating_add(self.sc.protocol.advert_refresh);
                self.set_timer(n, at, TimerKind::AdvertRefresh);
            }
            TimerKind::ForecastClosed => {
                self.advert_dirty.insert(n);
                self.reroute_waiting(n);
            }
            TimerKind::Custom(_) | TimerKind::Ops(_) => {}
        }
    }

    fn stage_alias(&self, n: NodeIx, a: AttemptId) -> Option<u8> {
        self.w.nodes[n]
            .proto
            .out
            .get(&a)
            .and_then(|o| o.peer)
            .map(|p| p.0)
    }

    /// Sets the last-feasible-retry timer for a job from the node's own forecast and estimates,
    /// `retry_margin` before the latest feasible start. An armed timer is moved when the
    /// estimate changes, so the deadline always reflects the node's latest knowledge (for
    /// example a capacity advertisement that arrives after the receipt timeout).
    fn arm_retry_deadline(&mut self, n: NodeIx, job: JobId) {
        let Some((rec, _)) = self.local_record(n, job, Trigger::ReceiptTimeout) else {
            return;
        };
        let Some(latest) = oal_contract::estimate::last_feasible_start(&rec) else {
            return;
        };
        let Some(at) = latest.checked_sub(self.sc.protocol.retry_margin) else {
            return;
        };
        let armed = self.w.nodes[n].proto.retry_armed.get(&job).copied();
        if armed.is_some_and(|(t, _)| t == at) || at <= self.now() {
            return;
        }
        if let Some((_, id)) = armed {
            self.cancel_timer(n, id);
        }
        let id = self.set_timer(n, at, TimerKind::RetryDeadline { job });
        self.w.nodes[n].proto.retry_armed.insert(job, (at, id));
    }

    /// Re-arms the retry deadline of every open job with an attempt whose receipt is overdue.
    fn rearm_retry_deadlines(&mut self, n: NodeIx) {
        let jobs: Vec<JobId> = self.w.nodes[n]
            .proto
            .out
            .values()
            .filter(|o| o.stage == Stage::Unknown)
            .map(|o| o.id.job)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for job in jobs {
            if self.is_open(n, job) {
                self.arm_retry_deadline(n, job);
            }
        }
    }

    /// Sends the current advert to every up neighbour whose last copy differs.
    pub(crate) fn flush_adverts(&mut self) {
        while let Some(n) = self.advert_dirty.pop_first() {
            if self.w.nodes[n].kind == NodeKind::Ground {
                continue;
            }
            let base = self.current_advert(n);
            for (al, peer) in self.up_peers(n) {
                let adv = self.advert_to(n, al, &base);
                let same = self.w.nodes[n].proto.last_advert[al as usize]
                    .as_ref()
                    .is_some_and(|l| l.same_content(&adv));
                if !same {
                    self.w.nodes[n].proto.last_advert[al as usize] = Some(adv.clone());
                    self.send(n, peer, Payload::Advert(adv), 0);
                }
            }
        }
    }

    /// Neighbours whose link is up, by alias.
    fn up_peers(&self, n: NodeIx) -> Vec<(u8, NodeIx)> {
        self.w.nodes[n]
            .know
            .peers
            .iter()
            .enumerate()
            .filter(|(_, p)| p.state == LinkState::Up)
            .map(|(i, p)| (i as u8, p.node))
            .collect()
    }
}
