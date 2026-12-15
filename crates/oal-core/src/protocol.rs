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
//! - An offer that gets no answer within the query timeout, an accepted input that has not
//!   left by the end of the worker's reservation lease, and an outbox attempt whose peer's
//!   advert expires are withdrawn; the job reopens and the holder decides again. A worker
//!   releases a reservation whose input has not arrived when its lease runs out, or when it
//!   answers a status query with `InputMissing`. Attempts for a job whose result the holder
//!   now holds are withdrawn before their input leaves.
//! - Results travel hop by hop toward the earliest known ground return ([`choose_route`]) over
//!   links that are up, are staged there and sent on the station link, which queues them until
//!   the contact opens. A result queued but not yet on the air goes back to waiting when the
//!   route changes, so it never waits on a dead link.
//! - Custody of a result is conserved. A node acknowledges a result only when it keeps it, or
//!   already holds the job's result, or a ground station has acknowledged the job's result to
//!   it. A node short of storage refuses custody and the sender keeps its copy. The sender keeps
//!   its copy until the receipt for that transfer arrives; when the receipt is overdue it sends
//!   the result again ([`RecordKind::ResultRetransmitted`]). The receiver acknowledges a repeat
//!   idempotently.
//! - Every message has an owner-local sequence; every attempt is `(job, issuer, ordinal)`.
//!
//! Job ordering is fixed: the open job with the earliest deadline, then release, then ID, is the
//! head; local queues are first in, first out. Placement is the only decision a policy owns.

use crate::compute::Task;
use crate::event::Event;
use crate::ids::{AttemptId, JobId, NodeIx};
use crate::kernel::Kernel;
use crate::knowledge::Obs;
use crate::ledger::{Delta, Outcome, Record, RecordKind, Subject};
use crate::message::{AdvertMsg, Custody, JobMsg, Message, Payload, ReplyStatus};
use crate::scenario::{JobSpec, NodeKind};
use crate::timers::TimerKind;
use oal_contract::estimate::{choose_route, Route};
use oal_contract::{AssetId, AttemptState, Dur, LinkState, LocalEventKind, Time, Trigger};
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
    /// Declined by the peer, answered `InputMissing` or `Unknown`, or withdrawn by this node.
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
    /// While offered: the answer timer. While accepted: the timer for the input to leave.
    pub offer_timer: Option<u32>,
}

/// An attempt this node accepted as a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InStatus {
    Reserved,
    Committed,
    Running,
    Completed,
    /// The worker told the holder the input is missing and released the reservation. A late
    /// input for the attempt is not committed.
    Abandoned,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InAttempt {
    pub from: NodeIx,
    pub job: JobMsg,
    pub status: InStatus,
    /// The reservation lease timer, while reserved.
    pub lease: Option<u32>,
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
    /// The node-local number of the latest transfer. Only a receipt or refusal naming it
    /// counts; a late receipt for an earlier transfer releases nothing.
    pub transfer: u32,
    /// The custody timer of the latest transfer, or the end of a refusal back-off.
    pub timer: Option<u32>,
    /// This node has transmitted this copy before, so another send is a retransmission.
    pub transmitted: bool,
    /// A next hop that refused custody, avoided until the time given.
    pub refused: Option<(NodeIx, Time)>,
}

/// Key for occurrence counting of message identities: kind, recipient, job, attempt and, for
/// a receipt, the custody it acknowledges. A receipt is also counted under its key with no
/// attempt, for injections that cover every attempt.
pub type IdentKey = (
    crate::message::MsgKind,
    AssetId,
    Option<JobId>,
    Option<(AssetId, u16)>,
    Option<crate::message::CustodyKind>,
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
    /// Jobs whose result a ground station has acknowledged to this node: proof of delivery.
    pub delivered: BTreeSet<JobId>,
    /// Transfers of results sent by this node, for matching custody receipts.
    pub next_transfer: u32,
    pub ordinals: crate::ids::SortedMap<JobId, u16>,
    pub next_query: u32,
    /// Per peer alias: the last advert sent, to send only changes.
    pub last_advert: Vec<Option<AdvertMsg>>,
    pub idents: crate::ids::SortedMap<IdentKey, u32>,
    /// Per job: the retry-deadline time currently armed and its timer.
    #[serde(default)]
    pub retry_armed: crate::ids::SortedMap<JobId, (Time, u32)>,
    /// Per job: when its retry deadline last fired. A deadline that lands on the current
    /// instant is armed for that instant once, never again for the same time.
    #[serde(default)]
    pub retry_fired: crate::ids::SortedMap<JobId, Time>,
    /// Per peer alias: the advert-expiry timer currently armed and when it fires.
    pub advert_timers: Vec<Option<(Time, u32)>>,
    /// The smallest input this node has been offered as a worker. While its free storage
    /// cannot take that much it would deny every offer, so it advertises no spare slots.
    #[serde(default)]
    pub smallest_input: Option<u64>,
    /// Per peer alias: offers to that peer are held until this time, and the timer that sends
    /// them then. Set when the peer denied an offer while advertising spare slots.
    #[serde(default)]
    pub offer_backoff: Vec<Option<(Time, u32)>>,
}

impl Proto {
    pub fn new(peers: usize) -> Proto {
        Proto {
            outbox: vec![VecDeque::new(); peers],
            last_advert: vec![None; peers],
            advert_timers: vec![None; peers],
            offer_backoff: vec![None; peers],
            ..Proto::default()
        }
    }
}

/// Where a finished result stands in the custody census. Each finished attempt is counted
/// once, under the first of these that applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CustodyState {
    /// A ground station received it: credited, late, duplicate or invalid.
    Ground,
    /// A node holds it in custody.
    Held,
    /// A message carrying it is queued, on the air or propagating.
    InFlight,
    /// A node discarded a copy, logged with a reason, and another copy of the job's result is
    /// held, in flight or at ground.
    Dropped,
}

/// `base` as sent to the peer at `alias` by a node whose route is `route`: with poisoned
/// reverse, a node whose route goes through that peer tells it no route.
fn poisoned_for(base: &AdvertMsg, route: Route, alias: u8) -> AdvertMsg {
    let mut adv = base.clone();
    if let Route::Peer { alias: via, .. } = route {
        if via.0 == alias {
            adv.ground_eta = None;
            adv.ground_hops = 0;
        }
    }
    adv
}

/// The attempts a node issued for one job, by a range query on the attempt key (job first), so
/// per-job questions cost `O(log n)` rather than a scan of every attempt.
fn attempts_of(p: &Proto, job: JobId) -> impl Iterator<Item = &OutAttempt> {
    p.out
        .iter_from(&first_attempt(job))
        .take_while(move |(id, _)| id.job == job)
        .map(|(_, a)| a)
}

/// The results a node holds in custody for one job, by the same range query.
fn results_of(p: &Proto, job: JobId) -> impl Iterator<Item = &Staged> {
    p.results
        .iter_from(&first_attempt(job))
        .take_while(move |(id, _)| id.job == job)
        .map(|(_, s)| s)
}

/// The lowest attempt key of a job: attempts are keyed job first.
fn first_attempt(job: JobId) -> AttemptId {
    AttemptId {
        job,
        issuer: AssetId(0),
        ordinal: 0,
    }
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

    /// True while the node's free storage cannot take the smallest input it has been offered,
    /// so that it would deny any offer.
    fn short_of_storage(&self, n: NodeIx) -> bool {
        self.w.nodes[n]
            .proto
            .smallest_input
            .is_some_and(|b| self.storage_free(n) < b)
    }

    /// Spare slots as advertised: none while the node is short of storage, because it would
    /// deny an offer whatever its free workers and buffer slots.
    fn advertised_spare(&self, n: NodeIx) -> u8 {
        if self.short_of_storage(n) {
            0
        } else {
            self.spare_slots(n)
        }
    }

    fn take_storage(&mut self, n: NodeIx, bytes: u64) {
        let short = self.short_of_storage(n);
        let node = &mut self.w.nodes[n];
        node.storage_used += bytes;
        if node.storage_used > node.storage_cap {
            let mut rec = Record::new(RecordKind::StorageOverflow, Subject::None);
            rec.actor = Some(node.asset);
            rec.bytes = node.storage_used - node.storage_cap;
            self.log(rec);
        }
        if self.short_of_storage(n) != short {
            self.advert_dirty.insert(n);
        }
    }

    fn free_storage(&mut self, n: NodeIx, bytes: u64) {
        let short = self.short_of_storage(n);
        let node = &mut self.w.nodes[n];
        node.storage_used = node.storage_used.saturating_sub(bytes);
        if self.short_of_storage(n) != short {
            self.advert_dirty.insert(n);
        }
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
        self.route_avoiding(n, None)
    }

    /// The routing choice without the neighbour at alias `avoid`. A neighbour counts only while
    /// the node senses its link up and holds a valid advert from it: nothing reaches a peer over
    /// a link that is down, and the node knows no schedule for peer links.
    fn route_avoiding(&self, n: NodeIx, avoid: Option<u8>) -> (Route, Option<NodeIx>) {
        let now = self.now();
        let k = &self.w.nodes[n].know;
        let own = k
            .forecasts
            .iter()
            .filter(|f| f.closes >= now)
            .min_by_key(|f| (f.opens, f.closes, f.station));
        let peers = (0..k.peers.len()).filter_map(|i| {
            if Some(i as u8) == avoid || k.peers[i].state != LinkState::Up {
                return None;
            }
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
        self.advert_with_route(n, self.route(n).0)
    }

    /// The node's current advertisement, given its current route `route`.
    fn advert_with_route(&self, n: NodeIx, route: Route) -> AdvertMsg {
        let now = self.now();
        let node = &self.w.nodes[n];
        let (eta, hops) = match route {
            Route::Local { eta } => (Some(eta), 0),
            Route::Peer { eta, hops, .. } => (Some(eta), hops),
            Route::Unknown => (None, 0),
        };
        AdvertMsg {
            sampled: now,
            expires: now.saturating_add(self.sc.protocol.advert_ttl),
            workers: node.compute.workers.len() as u8,
            spare_slots: self.advertised_spare(n),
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

    /// The next hop for a result: the station of a local route, or the neighbour of a peer
    /// route, never `avoid`.
    fn next_hop(&self, n: NodeIx, avoid: Option<NodeIx>) -> Option<NodeIx> {
        let alias = avoid.and_then(|x| self.peer_alias(n, x));
        let (route, station) = self.route_avoiding(n, alias);
        match route {
            Route::Local { .. } => station,
            Route::Peer { alias, .. } => self.w.nodes[n]
                .know
                .peers
                .get(alias.0 as usize)
                .map(|p| p.node),
            Route::Unknown => None,
        }
    }

    /// How long an input can take to arrive after the offer is accepted, as the node at `n`
    /// knows the link to `peer`: the receipt timeout, the transfer, a status query and the
    /// delay both ways. A worker holds a reservation this long; a holder withdraws an accepted
    /// attempt whose input has not left by then.
    fn input_lease(&self, n: NodeIx, peer: NodeIx, bytes: u64, outbound: bool) -> Dur {
        let p = &self.sc.protocol;
        let known = self.peer_alias(n, peer).map(|al| {
            let k = &self.w.nodes[n].know.peers[al as usize];
            (if outbound { k.rate_out } else { k.rate_in }, k.delay)
        });
        let (rate, delay) = known.unwrap_or((0, Dur::ZERO));
        let xfer = Dur::for_bytes(bytes, rate).unwrap_or(Dur::ZERO);
        p.receipt_timeout
            .saturating_add(xfer)
            .saturating_add(p.query_timeout)
            .saturating_add(delay)
            .saturating_add(delay)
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
                offer_timer: None,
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
                offer_timer: None,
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
        let target = attempts_of(&self.w.nodes[n].proto, job)
            .filter(|o| {
                o.peer.map(|p| p.0) == Some(alias) && o.stage == Stage::Unknown && o.query.is_none()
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

    /// Sends offers for outbox jobs while the peer's advert shows unclaimed free slots and the
    /// node is not backing off from the peer after a denial.
    pub(crate) fn pump_outbox(&mut self, n: NodeIx, alias: u8) {
        let now = self.now();
        let backing_off = self.w.nodes[n]
            .proto
            .offer_backoff
            .get(alias as usize)
            .copied()
            .flatten()
            .is_some_and(|(until, _)| now < until);
        if backing_off {
            return;
        }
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
            let delay = self.w.nodes[n].know.peers[alias as usize].delay;
            let at = now
                .saturating_add(self.sc.protocol.query_timeout)
                .saturating_add(delay)
                .saturating_add(delay);
            let id = self.set_timer(n, at, TimerKind::Offer { attempt: a });
            if let Some(o) = self.w.nodes[n].proto.out.get_mut(&a) {
                o.offer_timer = Some(id);
            }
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
                // An attempt withdrawn meanwhile sends nothing; the worker's lease frees the slot.
                if self.stage(n, attempt) == Some(Stage::Offered) {
                    self.cancel_offer_timer(n, attempt);
                    self.set_stage(n, attempt, Stage::Accepted, true);
                    self.local_event(n, LocalEventKind::Accepted, alias, Some(attempt.job));
                    if let Some(job) = self.w.nodes[n]
                        .proto
                        .held
                        .get(&attempt.job)
                        .map(|h| h.job.clone())
                    {
                        let bytes = job.input_bytes;
                        let at = self
                            .now()
                            .saturating_add(self.input_lease(n, from, bytes, true));
                        let id = self.set_timer(n, at, TimerKind::Offer { attempt });
                        if let Some(o) = self.w.nodes[n].proto.out.get_mut(&attempt) {
                            o.offer_timer = Some(id);
                        }
                        self.send(n, from, Payload::Input { attempt, job }, bytes);
                    }
                }
                if let Some(al) = alias {
                    self.pump_outbox(n, al);
                }
            }
            Payload::Deny { attempt, advert } => {
                let denied = self.stage(n, attempt) == Some(Stage::Offered);
                // A worker that denies while advertising spare slots lacks something its advert
                // does not show, its storage: hold further offers to it for a while, as a
                // sender does after a refusal of custody. Otherwise, with no link or decision
                // delay, the same offer and denial would repeat at one instant without end.
                if denied && advert.spare_slots > 0 {
                    if let Some(al) = alias {
                        self.back_off_offers(n, al);
                    }
                }
                self.take_advert(n, alias, advert);
                if denied {
                    self.cancel_offer_timer(n, attempt);
                    self.set_stage(n, attempt, Stage::Denied, true);
                    self.local_event(n, LocalEventKind::Denied, alias, Some(attempt.job));
                    self.trigger(n, Trigger::Deny);
                    self.rearm_retry_deadlines(n);
                }
            }
            Payload::Input { attempt, job } => self.on_input(n, from, attempt, job),
            Payload::Receipt { custody, advert } => {
                if let Some(adv) = advert {
                    self.take_advert(n, alias, adv);
                }
                self.on_receipt(n, from, alias, custody);
            }
            Payload::Result {
                attempt,
                model_version,
                checksum,
                created,
                transfer,
            } => self.on_result(
                n,
                from,
                attempt,
                transfer,
                msg.bytes,
                (model_version, checksum, created),
            ),
            Payload::Refuse { attempt, transfer } => self.on_refuse(n, from, attempt, transfer),
            Payload::Query { attempt, query } => {
                let status = match self.w.nodes[n]
                    .proto
                    .inbound
                    .get(&attempt)
                    .map(|i| i.status)
                {
                    Some(InStatus::Reserved) => {
                        // The holder now treats the attempt as failed: the slot is free again.
                        self.release_reservation(
                            n,
                            attempt,
                            Outcome::Status(ReplyStatus::InputMissing),
                        );
                        ReplyStatus::InputMissing
                    }
                    Some(InStatus::Abandoned) => ReplyStatus::InputMissing,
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
        poisoned_for(base, self.route(n).0, alias)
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
        // The route before the advert is needed only when the advert changes something.
        let before = changed.then(|| self.route(n).0);
        self.observe(
            n,
            Obs::Advert {
                alias: al,
                advert: adv,
            },
        );
        if let Some(expires) = self.w.nodes[n]
            .know
            .valid_advert(al, now)
            .map(|(a, _)| a.expires)
        {
            self.arm_advert_expiry(n, al, expires.saturating_add(Dur(1)));
        }
        if changed {
            self.local_event(n, LocalEventKind::Advert, Some(al), None);
            self.trigger(n, Trigger::Advert);
            self.rearm_retry_deadlines(n);
            if Some(self.route(n).0) != before {
                // The route this node advertises changed: tell the neighbours, and move any
                // result that is waiting or not yet on the air.
                self.advert_dirty.insert(n);
                self.revisit_results(n);
            }
        }
        self.pump_outbox(n, al);
    }

    /// Moves the advert-expiry timer for `alias` to `at`, the first instant the advert no
    /// longer counts.
    pub(crate) fn arm_advert_expiry(&mut self, n: NodeIx, al: u8, at: Time) {
        let armed = self.w.nodes[n]
            .proto
            .advert_timers
            .get(al as usize)
            .copied()
            .flatten();
        if armed.is_some_and(|(t, _)| t == at) {
            return;
        }
        if let Some((_, id)) = armed {
            self.cancel_timer(n, id);
        }
        let id = self.set_timer(n, at, TimerKind::AdvertExpired { alias: al });
        if let Some(slot) = self.w.nodes[n].proto.advert_timers.get_mut(al as usize) {
            *slot = Some((at, id));
        }
    }

    /// Holds offers to the peer at `al` for `receipt_timeout`; the outbox is pumped again when
    /// the back-off ends.
    fn back_off_offers(&mut self, n: NodeIx, al: u8) {
        let until = self.now().saturating_add(self.sc.protocol.receipt_timeout);
        let p = &mut self.w.nodes[n].proto;
        if p.offer_backoff.len() <= al as usize {
            p.offer_backoff.resize(al as usize + 1, None);
        }
        if let Some((_, id)) = p.offer_backoff[al as usize].take() {
            self.cancel_timer(n, id);
        }
        let id = self.set_timer(n, until, TimerKind::OfferBackoff { alias: al });
        self.w.nodes[n].proto.offer_backoff[al as usize] = Some((until, id));
    }

    fn on_offer(&mut self, n: NodeIx, from: NodeIx, a: AttemptId, job: JobMsg) {
        // The smallest input offered so far sets when this node counts as short of storage;
        // a change is advertised to every neighbour.
        let short = self.short_of_storage(n);
        let p = &mut self.w.nodes[n].proto;
        p.smallest_input = Some(
            p.smallest_input
                .map_or(job.input_bytes, |b| b.min(job.input_bytes)),
        );
        if self.short_of_storage(n) != short {
            self.advert_dirty.insert(n);
        }
        let known = self.w.nodes[n]
            .proto
            .inbound
            .get(&a)
            .is_some_and(|i| i.status != InStatus::Abandoned);
        let abandoned = self.w.nodes[n].proto.inbound.contains_key(&a) && !known;
        let ok = known
            || (!abandoned
                && self.w.nodes[n].kind == NodeKind::Compute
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
            let at = self
                .now()
                .saturating_add(self.input_lease(n, from, job.input_bytes, false));
            let lease = self.set_timer(n, at, TimerKind::Lease { attempt: a });
            let p = &mut self.w.nodes[n].proto;
            p.inbound.insert(
                a,
                InAttempt {
                    from,
                    job: job.clone(),
                    status: InStatus::Reserved,
                    lease: Some(lease),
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
                if let Some(t) = p.inbound.get_mut(&a).and_then(|i| i.lease.take()) {
                    self.cancel_timer(n, t);
                }
            }
            // A late input after the lease ran out commits if there is room.
            None if self.spare_slots(n) > 0 && self.storage_free(n) >= job.input_bytes => {
                self.w.nodes[n].proto.inbound.insert(
                    a,
                    InAttempt {
                        from,
                        job: job.clone(),
                        status: InStatus::Reserved,
                        lease: None,
                    },
                );
            }
            // No room, or the holder was told the input is missing: no receipt.
            None | Some(InStatus::Abandoned) => return,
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

    fn on_receipt(&mut self, n: NodeIx, from: NodeIx, alias: Option<u8>, custody: Custody) {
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
            Custody::Result(a, _) if self.w.nodes[from].kind == NodeKind::Ground => {
                // A ground station never gives a result back, so its receipt proves the job's
                // result reached ground whatever transfer it names. A receipt that can only
                // cross after the custody timer has fired (a return plan with no uplink slot
                // after its result slot, or a late receipt) names a stale transfer; if it
                // released nothing, the node would send the credited result again at every
                // contact. The job is marked delivered, so no later path sends any copy of it
                // again, and the copy held here is released now, a queued resend withdrawn,
                // unless it is on the air; that one is released when its custody timer fires
                // (see `route_result`) or its own receipt arrives.
                self.w.nodes[n].proto.delivered.insert(a.job);
                let held = results_of(&self.w.nodes[n].proto, a.job)
                    .next()
                    .map(|s| s.attempt);
                if let Some(h) = held {
                    if self.recall(n, h) {
                        self.release_copy(n, h, Some(from), h != a);
                    }
                }
            }
            Custody::Result(a, transfer) => {
                // Only the receipt for the transfer now outstanding to that node releases the
                // copy. A late receipt for an earlier transfer, for example one sent before the
                // result came back to this node, releases nothing.
                let current = self.w.nodes[n].proto.results.get(&a).is_some_and(|s| {
                    s.transfer == transfer && s.state == StagedState::Sent { to: from }
                });
                if current {
                    self.release_copy(n, a, Some(from), false);
                }
            }
        }
    }

    /// Ends this node's custody of its copy of a result and frees its storage. `by` is the node
    /// whose receipt released it, if any. A copy released without ground having received that
    /// very attempt (`discarded`) is also logged as discarded: the census then counts it as
    /// dropped, covered by the copy ground acknowledged.
    fn release_copy(&mut self, n: NodeIx, a: AttemptId, by: Option<NodeIx>, discarded: bool) {
        let Some(s) = self.w.nodes[n].proto.results.remove(&a) else {
            return;
        };
        if let Some(t) = s.timer {
            self.cancel_timer(n, t);
        }
        if discarded {
            self.discard_copy(n, a);
        }
        self.free_storage(n, s.bytes);
        let mut rec = Record::new(RecordKind::CustodyReleased, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = by.map(|x| self.asset(x));
        rec.delta.storage = -(s.bytes as i64);
        rec.observers = vec![self.asset(n)];
        self.log(rec);
        self.advert_dirty.insert(n);
    }

    /// Drops the holder's recoverable copy once no attempt still needs it.
    fn release_input_if_unneeded(&mut self, n: NodeIx, job: JobId) {
        let p = &self.w.nodes[n].proto;
        let needed = attempts_of(p, job).any(|o| {
            matches!(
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

    /// A result arrived. The node acknowledges custody only when it keeps the result, already
    /// holds a result for the job, or holds a ground station's receipt for the job; a node
    /// short of storage refuses, and the sender keeps its copy.
    fn on_result(
        &mut self,
        n: NodeIx,
        from: NodeIx,
        a: AttemptId,
        transfer: u32,
        bytes: u64,
        (model_version, checksum, created): (u32, u64, Time),
    ) {
        let alias = self.peer_alias(n, from);
        let mut rec = Record::new(RecordKind::ResultReceived, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(self.asset(from));
        rec.bytes = bytes;
        rec.sampled = Some(created);
        rec.received = Some(self.now());
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.local_event(n, LocalEventKind::ResultReceived, alias, Some(a.job));
        let p = &self.w.nodes[n].proto;
        let mine = results_of(p, a.job).next().map(|s| (s.attempt, s.state));
        let delivered = p.delivered.contains(&a.job);
        let issuer = a.issuer == self.asset(n) && self.stage(n, a).is_some();
        if mine.is_none() && !delivered && self.storage_free(n) < bytes {
            let mut rec = Record::new(RecordKind::CustodyRefused, Subject::Attempt(a));
            rec.actor = Some(self.asset(n));
            rec.peer = Some(self.asset(from));
            rec.bytes = bytes;
            rec.observers = vec![self.asset(n)];
            self.log(rec);
            self.send(
                n,
                from,
                Payload::Refuse {
                    attempt: a,
                    transfer,
                },
                0,
            );
            if issuer {
                // The holder knows a result exists but does not hold it; keep the job closed.
                self.note_result_elsewhere(n, a);
            }
            self.cause = prev;
            return;
        }
        let advert = alias.map(|_| self.advert_for(n, from));
        self.send(
            n,
            from,
            Payload::Receipt {
                custody: Custody::Result(a, transfer),
                advert,
            },
            0,
        );
        if issuer {
            self.set_stage(n, a, Stage::Completed, true);
            if let Some(h) = self.w.nodes[n].proto.held.get_mut(&a.job) {
                h.completed = true;
            }
        }
        match mine {
            Some((held, state)) => {
                self.discard_copy(n, a);
                // This node acknowledged the incoming copy because it holds its own, so its own
                // copy must not be released on the strength of an outstanding transfer: the
                // copy that just came back may be that very transfer, returned round a loop
                // (to the sender, or through other nodes), and the next hop's receipt for it
                // would then release the last copy. Take the copy back whatever hop it was
                // queued or sent to and route it afresh; a receipt for the forgotten transfer
                // releases nothing. A copy on the air stays as it is: its hop takes custody
                // of it, or acknowledges it only while holding the job's result itself.
                if matches!(state, StagedState::Queued { .. } | StagedState::Sent { .. })
                    && self.recall(n, held)
                {
                    self.route_result(n, held);
                }
            }
            None if delivered => self.discard_copy(n, a),
            None => {
                self.take_custody(
                    n,
                    Staged {
                        job: a.job,
                        attempt: a,
                        bytes,
                        model_version,
                        checksum,
                        created,
                        state: StagedState::Waiting,
                        transfer: 0,
                        timer: None,
                        transmitted: false,
                        refused: None,
                    },
                );
                self.route_result(n, a);
            }
        }
        if issuer {
            self.withdraw_unneeded(n, a.job);
        }
        self.cause = prev;
    }

    /// The holder learned that a result for its attempt exists elsewhere.
    fn note_result_elsewhere(&mut self, n: NodeIx, a: AttemptId) {
        if let Some(o) = self.w.nodes[n].proto.out.get_mut(&a) {
            if o.stage != Stage::Completed {
                o.stage = Stage::Confirmed;
            }
        }
        self.observe(
            n,
            Obs::AttemptState {
                id: a,
                state: AttemptState::Completed,
                evidence: true,
            },
        );
    }

    /// Logs a result copy this node acknowledged but does not keep, because it holds the job's
    /// result or ground has acknowledged it.
    fn discard_copy(&mut self, n: NodeIx, a: AttemptId) {
        let mut rec = Record::new(RecordKind::ResultDiscarded, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.outcome = Outcome::Duplicate;
        rec.observers = vec![self.asset(n)];
        self.log(rec);
    }

    /// The next hop refused custody of a transfer: keep the copy and route it without that hop
    /// until the back-off ends.
    fn on_refuse(&mut self, n: NodeIx, from: NodeIx, a: AttemptId, transfer: u32) {
        let current =
            self.w.nodes[n].proto.results.get(&a).is_some_and(|s| {
                s.transfer == transfer && s.state == StagedState::Sent { to: from }
            });
        if !current {
            return;
        }
        let until = self.now().saturating_add(self.sc.protocol.receipt_timeout);
        let id = self.set_timer(
            n,
            until,
            TimerKind::Custody {
                attempt: a,
                transfer,
            },
        );
        let old = {
            let s = self.w.nodes[n].proto.results.get_mut(&a).expect("checked");
            s.state = StagedState::Waiting;
            s.refused = Some((from, until));
            s.timer.replace(id)
        };
        if let Some(t) = old {
            self.cancel_timer(n, t);
        }
        self.route_result(n, a);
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
                self.note_result_elsewhere(n, a);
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
        self.rearm_retry_deadlines(n);
        self.cause = prev;
    }

    // ----- sender side, links, compute ----------------------------------------------------

    /// The last byte of a message left node `n`.
    pub(crate) fn protocol_on_sent(&mut self, n: NodeIx, msg: &Message) {
        match &msg.payload {
            Payload::Input { attempt, .. } => {
                if self.stage(n, *attempt) == Some(Stage::Accepted) {
                    self.cancel_offer_timer(n, *attempt);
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
            Payload::Result {
                attempt, transfer, ..
            } => {
                let current = self.w.nodes[n].proto.results.get(attempt).is_some_and(|s| {
                    s.transfer == *transfer && s.state == StagedState::Queued { to: msg.to }
                });
                if current {
                    // The copy stays in custody until the receipt for this transfer arrives.
                    let at = self.now().saturating_add(self.sc.protocol.receipt_timeout);
                    let id = self.set_timer(
                        n,
                        at,
                        TimerKind::Custody {
                            attempt: *attempt,
                            transfer: *transfer,
                        },
                    );
                    let s = self.w.nodes[n]
                        .proto
                        .results
                        .get_mut(attempt)
                        .expect("checked");
                    s.state = StagedState::Sent { to: msg.to };
                    s.transmitted = true;
                    s.timer = Some(id);
                }
                let alias = self.peer_alias(n, msg.to);
                self.local_event(n, LocalEventKind::ResultSent, alias, Some(attempt.job));
            }
            Payload::Command(c) => self.ground_command_sent(n, c.id),
            _ => {}
        }
    }

    /// The link from `n` to `other` came up or went down. `before` is the route the node held
    /// before it sensed the change.
    pub(crate) fn protocol_on_link(&mut self, n: NodeIx, other: NodeIx, up: bool, before: Route) {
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
            if self.route(n).0 != before {
                self.advert_dirty.insert(n);
            }
            self.revisit_results(n);
            self.rearm_retry_deadlines(n);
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
        let own = a.issuer == self.asset(n);
        let job = if own {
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
        let p = &self.w.nodes[n].proto;
        if results_of(p, job.id).next().is_some() || p.delivered.contains(&job.id) {
            // This node already holds the job's result, or ground has acknowledged it here.
            self.discard_copy(n, a);
        } else {
            self.take_custody(
                n,
                Staged {
                    job: job.id,
                    attempt: a,
                    bytes: job.result_bytes,
                    model_version: job.model_version,
                    checksum: expected_checksum(job.id, job.model_version),
                    created: now,
                    state: StagedState::Waiting,
                    transfer: 0,
                    timer: None,
                    transmitted: false,
                    refused: None,
                },
            );
            self.route_result(n, a);
        }
        if own {
            self.withdraw_unneeded(n, job.id);
        }
    }

    /// Takes custody of a result. A node always keeps a result it produced, so the storage
    /// check for results from peers is made before acknowledging them.
    fn take_custody(&mut self, n: NodeIx, s: Staged) {
        self.take_storage(n, s.bytes);
        self.w.nodes[n].proto.results.insert(s.attempt, s);
        self.advert_dirty.insert(n);
    }

    /// Sends a waiting result toward ground, or leaves it waiting for a route.
    fn route_result(&mut self, n: NodeIx, a: AttemptId) {
        let Some(s) = self.w.nodes[n].proto.results.get(&a).cloned() else {
            return;
        };
        if s.state != StagedState::Waiting {
            return;
        }
        if self.w.nodes[n].proto.delivered.contains(&a.job) {
            // Ground has acknowledged the job's result to this node: the copy goes nowhere.
            self.release_copy(n, a, None, true);
            return;
        }
        let now = self.now();
        let avoid = s.refused.filter(|(_, until)| now < *until).map(|(x, _)| x);
        let Some(to) = self.next_hop(n, avoid) else {
            return;
        };
        let local = self.w.nodes[to].kind == NodeKind::Ground;
        let kind = if s.transmitted {
            RecordKind::ResultRetransmitted
        } else if local {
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
        let transfer = {
            let p = &mut self.w.nodes[n].proto;
            p.next_transfer += 1;
            p.next_transfer
        };
        let old = {
            let st = self.w.nodes[n].proto.results.get_mut(&a).expect("checked");
            st.state = StagedState::Queued { to };
            st.transfer = transfer;
            st.timer.take()
        };
        if let Some(t) = old {
            self.cancel_timer(n, t);
        }
        self.send(
            n,
            to,
            Payload::Result {
                attempt: a,
                model_version: s.model_version,
                checksum: s.checksum,
                created: s.created,
                transfer,
            },
            s.bytes,
        );
        self.cause = prev;
    }

    /// Takes a copy back to waiting: a queued message not yet on the air leaves its link, and
    /// an unacknowledged transfer is forgotten. False when the copy is on the air.
    fn recall(&mut self, n: NodeIx, a: AttemptId) -> bool {
        let Some(s) = self.w.nodes[n].proto.results.get(&a) else {
            return false;
        };
        let transfer = s.transfer;
        match s.state {
            StagedState::Waiting => return true,
            StagedState::Queued { to } => {
                let pulled = self.withdraw_queued(n, to, |m| {
                    matches!(m.payload, Payload::Result { attempt, transfer: t, .. }
                        if attempt == a && t == transfer)
                });
                if !pulled {
                    return false;
                }
            }
            StagedState::Sent { .. } => {}
        }
        let old = {
            let s = self.w.nodes[n].proto.results.get_mut(&a).expect("checked");
            s.state = StagedState::Waiting;
            s.timer.take()
        };
        if let Some(t) = old {
            self.cancel_timer(n, t);
        }
        true
    }

    /// Routes every waiting result, and moves every result queued for a next hop when a
    /// different next hop is now the route, unless it is already on the air. A result whose
    /// hop is only unusable for now (its link is down, or no route is known at all) stays
    /// queued there: a resumable transfer keeps the bytes it already sent and finishes when
    /// the link returns. Moving it would throw those bytes away and, on a hop whose contacts
    /// are all shorter than the transfer, keep it from ever crossing.
    fn revisit_results(&mut self, n: NodeIx) {
        let ids: Vec<AttemptId> = self.w.nodes[n].proto.results.keys().copied().collect();
        let now = self.now();
        for a in ids {
            let Some(s) = self.w.nodes[n].proto.results.get(&a) else {
                continue;
            };
            match s.state {
                StagedState::Waiting => self.route_result(n, a),
                StagedState::Queued { to } => {
                    let avoid = s.refused.filter(|(_, until)| now < *until).map(|(x, _)| x);
                    let moved = self.next_hop(n, avoid).is_some_and(|x| x != to);
                    if moved && self.recall(n, a) {
                        self.route_result(n, a);
                    }
                }
                StagedState::Sent { .. } => {}
            }
        }
    }

    /// The job's result is in this node's custody: withdraw its attempts whose input has not
    /// left. An offered attempt is dropped here; the worker's lease frees its reservation.
    fn withdraw_unneeded(&mut self, n: NodeIx, job: JobId) {
        /// An attempt, its stage, and the alias and node of its peer.
        type Open = (AttemptId, Stage, Option<(u8, NodeIx)>);
        let open: Vec<Open> = attempts_of(&self.w.nodes[n].proto, job)
            .filter(|o| matches!(o.stage, Stage::Outbox | Stage::Offered | Stage::Accepted))
            .map(|o| (o.id, o.stage, o.peer))
            .collect();
        for (a, stage, peer) in open {
            let Some((alias, worker)) = peer else {
                continue;
            };
            match stage {
                Stage::Outbox => {
                    if let Some(q) = self.w.nodes[n].proto.outbox.get_mut(alias as usize) {
                        q.retain(|x| *x != a);
                    }
                }
                Stage::Offered => {
                    self.withdraw_queued(
                        n,
                        worker,
                        |m| matches!(m.payload, Payload::Offer { attempt, .. } if attempt == a),
                    );
                }
                Stage::Accepted => {
                    let pulled = self.withdraw_queued(
                        n,
                        worker,
                        |m| matches!(m.payload, Payload::Input { attempt, .. } if attempt == a),
                    );
                    if !pulled {
                        continue;
                    }
                }
                _ => {}
            }
            self.withdraw_attempt(n, a, Outcome::Duplicate);
        }
        self.release_input_if_unneeded(n, job);
    }

    /// Marks an attempt withdrawn by this node and logs why.
    fn withdraw_attempt(&mut self, n: NodeIx, a: AttemptId, why: Outcome) {
        self.cancel_offer_timer(n, a);
        self.set_stage(n, a, Stage::Denied, false);
        let mut rec = Record::new(RecordKind::AttemptWithdrawn, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.peer = self.w.nodes[n]
            .proto
            .out
            .get(&a)
            .and_then(|o| o.peer)
            .map(|p| self.asset(p.1));
        rec.outcome = why;
        rec.observers = vec![self.asset(n)];
        self.log(rec);
    }

    fn cancel_offer_timer(&mut self, n: NodeIx, a: AttemptId) {
        if let Some(t) = self.w.nodes[n]
            .proto
            .out
            .get_mut(&a)
            .and_then(|o| o.offer_timer.take())
        {
            self.cancel_timer(n, t);
        }
    }

    /// Releases a worker's reservation whose input has not arrived. After a lease runs out the
    /// worker forgets the attempt, so a late input commits if there is room; after telling the
    /// holder the input is missing, it keeps the attempt as abandoned and commits nothing.
    fn release_reservation(&mut self, n: NodeIx, a: AttemptId, why: Outcome) {
        let Some(i) = self.w.nodes[n].proto.inbound.get(&a) else {
            return;
        };
        if i.status != InStatus::Reserved {
            return;
        }
        let (bytes, lease) = (i.job.input_bytes, i.lease);
        if let Some(t) = lease {
            self.cancel_timer(n, t);
        }
        let p = &mut self.w.nodes[n].proto;
        p.reserved = p.reserved.saturating_sub(1);
        p.reserved_bytes = p.reserved_bytes.saturating_sub(bytes);
        if why == Outcome::Expired {
            p.inbound.remove(&a);
        } else if let Some(i) = p.inbound.get_mut(&a) {
            i.status = InStatus::Abandoned;
            i.lease = None;
        }
        let mut rec = Record::new(RecordKind::ReservationReleased, Subject::Attempt(a));
        rec.actor = Some(self.asset(n));
        rec.bytes = bytes;
        rec.outcome = why;
        rec.observers = vec![self.asset(n)];
        self.log(rec);
        self.advert_dirty.insert(n);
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
                self.rearm_retry_deadlines(n);
            }
            TimerKind::RetryDeadline { job } => {
                self.w.nodes[n].proto.retry_armed.remove(&job);
                if !self.is_open(n, job) {
                    return;
                }
                let now = self.now();
                self.w.nodes[n].proto.retry_fired.insert(job, now);
                let mut rec = Record::new(RecordKind::RetryDeadline, Subject::Job(job));
                rec.actor = Some(self.asset(n));
                rec.observers = vec![self.asset(n)];
                self.log(rec);
                self.local_event(n, LocalEventKind::RetryDeadline, None, Some(job));
                self.trigger(n, Trigger::RetryDeadline);
            }
            TimerKind::AdvertRefresh => {
                // As in `flush_adverts`: one route and one advert body for every peer.
                let route = self.route(n).0;
                let base = self.advert_with_route(n, route);
                for (al, peer) in self.up_peers(n) {
                    debug_assert!(self.route(n).0 == route);
                    let adv = poisoned_for(&base, route, al);
                    self.w.nodes[n].proto.last_advert[al as usize] = Some(adv.clone());
                    self.send(n, peer, Payload::Advert(adv), 0);
                }
                let at = self.now().saturating_add(self.sc.protocol.advert_refresh);
                self.set_timer(n, at, TimerKind::AdvertRefresh);
            }
            TimerKind::ForecastClosed => {
                self.advert_dirty.insert(n);
                self.revisit_results(n);
                self.rearm_retry_deadlines(n);
            }
            TimerKind::Custody { attempt, transfer } => {
                let Some(s) = self.w.nodes[n].proto.results.get_mut(&attempt) else {
                    return;
                };
                if s.transfer != transfer {
                    return;
                }
                s.timer = None;
                match s.state {
                    // The receipt is overdue: the copy goes out again, perhaps by a new route.
                    StagedState::Sent { .. } => s.state = StagedState::Waiting,
                    // The refusal back-off is over.
                    StagedState::Waiting => s.refused = None,
                    StagedState::Queued { .. } => return,
                }
                self.route_result(n, attempt);
            }
            TimerKind::Offer { attempt } => {
                let Some(o) = self.w.nodes[n].proto.out.get_mut(&attempt) else {
                    return;
                };
                o.offer_timer = None;
                let (stage, peer) = (o.stage, o.peer);
                let Some((alias, worker)) = peer else { return };
                // Take back whatever has not left: the offer, or the input.
                let pulled = match stage {
                    Stage::Offered => {
                        self.withdraw_queued(n, worker, |m| {
                            matches!(m.payload, Payload::Offer { attempt: x, .. } if x == attempt)
                        });
                        true
                    }
                    Stage::Accepted => self.withdraw_queued(
                        n,
                        worker,
                        |m| matches!(m.payload, Payload::Input { attempt: x, .. } if x == attempt),
                    ),
                    _ => false,
                };
                if !pulled {
                    return;
                }
                self.withdraw_attempt(n, attempt, Outcome::Expired);
                self.local_event(
                    n,
                    LocalEventKind::ReceiptTimeout,
                    Some(alias),
                    Some(attempt.job),
                );
                self.trigger(n, Trigger::ReceiptTimeout);
                self.rearm_retry_deadlines(n);
            }
            TimerKind::Lease { attempt } => {
                let lease = self.w.nodes[n]
                    .proto
                    .inbound
                    .get_mut(&attempt)
                    .and_then(|i| i.lease.take());
                if lease.is_some() {
                    self.release_reservation(n, attempt, Outcome::Expired);
                }
            }
            TimerKind::AdvertExpired { alias } => {
                if let Some(slot) = self.w.nodes[n].proto.advert_timers.get_mut(alias as usize) {
                    *slot = None;
                }
                let now = self.now();
                if self.w.nodes[n].know.valid_advert(alias, now).is_some() {
                    return;
                }
                // The peer fell silent: attempts waiting for its capacity reopen.
                let waiting: Vec<AttemptId> = self.w.nodes[n]
                    .proto
                    .outbox
                    .get_mut(alias as usize)
                    .map(|q| q.drain(..).collect())
                    .unwrap_or_default();
                let mut reopened = false;
                for a in waiting {
                    if self.stage(n, a) == Some(Stage::Outbox) {
                        self.withdraw_attempt(n, a, Outcome::Expired);
                        reopened = true;
                    }
                }
                if reopened {
                    self.local_event(n, LocalEventKind::ReceiptTimeout, Some(alias), None);
                    self.trigger(n, Trigger::ReceiptTimeout);
                }
                // The expired advert may have carried this node's route.
                self.advert_dirty.insert(n);
                self.revisit_results(n);
                self.rearm_retry_deadlines(n);
            }
            TimerKind::OfferBackoff { alias } => {
                if let Some(slot) = self.w.nodes[n].proto.offer_backoff.get_mut(alias as usize) {
                    *slot = None;
                }
                self.pump_outbox(n, alias);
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
    /// example a capacity advertisement that arrives after the receipt timeout). When the node
    /// now knows no peer that could still take the job in time, or the deadline is already
    /// past, an armed timer is cancelled: it would announce a retry the node's own estimate
    /// says cannot succeed. A deadline that lands exactly on the current instant is due, not
    /// past: it fires at this instant, once (`retry_fired`), so a re-evaluation at the same
    /// instant cannot fire it again.
    fn arm_retry_deadline(&mut self, n: NodeIx, job: JobId) {
        let at = self
            .local_record(n, job, Trigger::ReceiptTimeout)
            .and_then(|(rec, _)| oal_contract::estimate::last_feasible_start(&rec))
            .and_then(|latest| latest.checked_sub(self.sc.protocol.retry_margin));
        let armed = self.w.nodes[n].proto.retry_armed.get(&job).copied();
        if armed.is_some_and(|(t, _)| Some(t) == at) {
            return;
        }
        if let Some((_, id)) = armed {
            self.cancel_timer(n, id);
            self.w.nodes[n].proto.retry_armed.remove(&job);
        }
        let now = self.now();
        let fired = self.w.nodes[n].proto.retry_fired.get(&job).copied();
        let Some(at) = at.filter(|t| *t > now || (*t == now && fired != Some(now))) else {
            return;
        };
        let id = self.set_timer(n, at, TimerKind::RetryDeadline { job });
        self.w.nodes[n].proto.retry_armed.insert(job, (at, id));
    }

    /// Re-arms the retry deadline of every open job with an attempt whose receipt is overdue,
    /// and re-evaluates every armed deadline of a job that is still open. An attempt that turns
    /// from overdue to denied leaves its job open with the timer armed; without the second set
    /// that timer would keep its old time and fire even after the node's own estimate had
    /// become infeasible.
    fn rearm_retry_deadlines(&mut self, n: NodeIx) {
        let proto = &self.w.nodes[n].proto;
        let jobs: Vec<JobId> = proto
            .out
            .values()
            .filter(|o| o.stage == Stage::Unknown)
            .map(|o| o.id.job)
            .chain(proto.retry_armed.keys().copied())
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
            // The route is computed once per node. Sending an advert, and whatever else the
            // send starts on that link direction (queued messages whose last byte leaves at
            // once), schedules arrivals and changes timers, stages and local history, but no
            // forecast, sensed peer link or held advert of `n`, which are all the route reads.
            // Debug builds recompute it for every peer.
            let route = self.route(n).0;
            let base = self.advert_with_route(n, route);
            for (al, peer) in self.up_peers(n) {
                debug_assert!(self.route(n).0 == route);
                let adv = poisoned_for(&base, route, al);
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

    /// Where each finished result stands now, in attempt order. Fails when a finished result
    /// is nowhere: not received by ground, not held by a node, not in a message on a link, and
    /// not a logged discard of a copy whose job's result is still in one of those places.
    pub(crate) fn custody_census(&self) -> Result<Vec<(AttemptId, CustodyState)>, String> {
        let mut finished = BTreeSet::new();
        let mut ground = BTreeSet::new();
        let mut discarded = BTreeSet::new();
        for r in self.ledger.records() {
            let Subject::Attempt(a) = r.subject else {
                continue;
            };
            match r.kind {
                RecordKind::WorkFinished => {
                    finished.insert(a);
                }
                RecordKind::GroundReceived => {
                    ground.insert(a);
                }
                RecordKind::ResultDiscarded => {
                    discarded.insert(a);
                }
                _ => {}
            }
        }
        let held: BTreeSet<AttemptId> = self
            .w
            .nodes
            .iter()
            .flat_map(|n| n.proto.results.keys().copied())
            .collect();
        let result_of = |m: &Message| match m.payload {
            Payload::Result { attempt, .. } => Some(attempt),
            _ => None,
        };
        let mut flight = BTreeSet::new();
        for link in &self.w.links {
            for ch in &link.ch {
                let on_air = ch.active.as_ref().map(|a| &a.msg);
                for m in ch.control.iter().chain(&ch.bulk).chain(on_air) {
                    flight.extend(result_of(m));
                }
            }
        }
        for ev in self.q.sorted() {
            if let Event::Arrive { msg, .. } = &ev.event {
                flight.extend(result_of(msg));
            }
        }
        let covered: BTreeSet<JobId> = ground
            .iter()
            .chain(&held)
            .chain(&flight)
            .map(|a| a.job)
            .collect();
        let mut out = Vec::with_capacity(finished.len());
        for a in finished {
            let state = if ground.contains(&a) {
                CustodyState::Ground
            } else if held.contains(&a) {
                CustodyState::Held
            } else if flight.contains(&a) {
                CustodyState::InFlight
            } else if discarded.contains(&a) && covered.contains(&a.job) {
                CustodyState::Dropped
            } else {
                return Err(format!(
                    "the result of attempt {a} is lost: no node holds it, no link carries it, \
                     ground never received it and no copy of job {} survives",
                    a.job
                ));
            };
            out.push((a, state));
        }
        Ok(out)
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
