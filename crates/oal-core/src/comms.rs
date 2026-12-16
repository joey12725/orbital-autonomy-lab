//! Communications: links, terminals, per-direction queues and transfers.
//!
//! A link is usable in a direction when its contact window is open, both endpoints hold a
//! terminal for it, acquisition has finished, both nodes' link-enable cells are set, and any
//! scripted half-duplex slot permits the direction and traffic class. Each direction is a FIFO
//! channel with a control class ahead of bulk. A control message with zero airtime passes at
//! once; one with airtime pauses a bulk transfer, which resumes from its last byte. Bulk progress
//! is integer bytes, `floor(elapsed * rate / 10^6)`; completion is predicted by rounding up.
//!
//! Resume rule: a transfer interrupted by a window close, a slot edge or a disabled link keeps
//! its progress when the protocol declares `resume`, otherwise its partial bytes are dropped and
//! it restarts from its first byte. Queued messages stay queued until the link returns, unless
//! the protocol withdraws them ([`Kernel::withdraw_queued`]); a withdrawn message's partial
//! bytes are dropped. A window of zero length, or one lying wholly before the episode start,
//! is skipped: nothing crosses a closed interval.
//! Byte accounting: `sent = delivered + in flight + dropped` at every instant.

use crate::event::Event;
use crate::ids::{Dir, LinkIx, NodeIx};
use crate::kernel::Kernel;
use crate::ledger::{Outcome, Record, RecordKind, Subject};
use crate::message::{Class, Message, Payload};
use crate::protocol::IdentKey;
use crate::scenario::{ContactWindow, DirSpec, InjectionEffect, MsgIdent, SlotDir};
use oal_contract::{AssetId, Dur, LinkState, Time};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// A transmission on the air.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Active {
    pub msg: Message,
    pub started: Time,
    /// Bytes already sent before this activation.
    pub base: u64,
}

/// One direction of a link.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Channel {
    pub control: VecDeque<Message>,
    pub bulk: VecDeque<Message>,
    pub active: Option<Active>,
    /// Bumped whenever the completion prediction changes.
    pub gen: u64,
    /// Sequence of the last message queued in this direction. Message sequences are local to
    /// one direction of one link, so traffic elsewhere cannot shift them.
    pub next_seq: u64,
}

impl Channel {
    /// Bytes queued or on the air, not yet sent.
    pub fn pending_bytes(&self, rate: u64, now: Time) -> u64 {
        let q: u64 = self
            .control
            .iter()
            .chain(&self.bulk)
            .map(|m| m.bytes - m.progress)
            .sum();
        let a = self
            .active
            .as_ref()
            .map_or(0, |a| a.msg.bytes - a.base - progressed(a, rate, now));
        q + a
    }
}

fn progressed(a: &Active, rate: u64, now: Time) -> u64 {
    let el = now.saturating_since(a.started).0.max(0) as u128;
    let p = (el * rate as u128 / 1_000_000) as u64;
    p.min(a.msg.bytes - a.base)
}

/// A potential link and its state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Link {
    pub a: NodeIx,
    pub b: NodeIx,
    pub a_asset: AssetId,
    pub b_asset: AssetId,
    /// Index 0 is a→b, 1 is b→a.
    pub dirs: [DirSpec; 2],
    pub acquisition: Dur,
    pub windows: Vec<ContactWindow>,
    pub next_window: u32,
    pub open: Option<u32>,
    pub allocated: bool,
    pub acquired: bool,
    /// Acquired and enabled at both ends.
    pub up: bool,
    pub wanting: bool,
    pub gen: u64,
    pub ch: [Channel; 2],
    /// Owner-local event counter.
    pub seq: u64,
    /// Which of the scenario's injections can apply in each direction. Derived from the
    /// scenario on first use and never serialized or compared.
    #[serde(skip)]
    pub injections: LinkInjections,
}

/// The injections that can apply to a message in one direction of a link: those whose
/// sender is the direction's sending node and whose identity names its receiving node, in
/// scenario order.
#[derive(Clone, Debug)]
pub struct DirInjections {
    sender: AssetId,
    to: AssetId,
    /// The sender is the sender of some injection, so its messages count their occurrences.
    sender_has_any: bool,
    matching: Vec<u32>,
}

/// A lazily built index of the scenario's injections per link direction (see
/// [`Kernel::injection_for`]). It is a function of the scenario and the link's endpoints, which
/// never change during a run, so it is rebuilt rather than stored in a snapshot, and two links
/// are equal whatever their caches hold.
#[derive(Clone, Debug, Default)]
pub struct LinkInjections(std::sync::OnceLock<std::sync::Arc<[DirInjections; 2]>>);

impl PartialEq for LinkInjections {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for LinkInjections {}

impl Link {
    pub fn from_node(&self, d: Dir) -> NodeIx {
        match d {
            Dir::Ab => self.a,
            Dir::Ba => self.b,
        }
    }
    pub fn to_node(&self, d: Dir) -> NodeIx {
        match d {
            Dir::Ab => self.b,
            Dir::Ba => self.a,
        }
    }
    pub fn dir_from(&self, n: NodeIx) -> Dir {
        if n == self.a {
            Dir::Ab
        } else {
            Dir::Ba
        }
    }
    pub fn other(&self, n: NodeIx) -> NodeIx {
        if n == self.a {
            self.b
        } else {
            self.a
        }
    }

    fn slot_permits(&self, d: Dir, class: Class, now: Time) -> bool {
        let Some(w) = self.open.and_then(|i| self.windows.get(i as usize)) else {
            return false;
        };
        if w.slots.is_empty() {
            return true;
        }
        w.slots.iter().any(|s| {
            let dir_ok = match s.dir {
                SlotDir::Both => true,
                SlotDir::Forward => d == Dir::Ab,
                SlotDir::Reverse => d == Dir::Ba,
            };
            dir_ok
                && s.class.is_none_or(|c| c == class)
                && w.start + s.from <= now
                && now < w.start + s.to
        })
    }
}

/// Byte accounting across all links.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteCounters {
    /// Bytes put on the air, settled at completion, pause or interruption.
    pub sent: u64,
    pub delivered: u64,
    pub dropped: u64,
    /// Bytes fully transmitted and still propagating.
    pub propagating: u64,
    pub control_sent: u64,
    pub bulk_sent: u64,
}

/// `sent = delivered + in_flight + dropped`, including transfers on the air.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteBalance {
    pub sent: u64,
    pub delivered: u64,
    pub in_flight: u64,
    pub dropped: u64,
}

impl ByteBalance {
    pub fn holds(&self) -> bool {
        self.sent == self.delivered + self.in_flight + self.dropped
    }
}

impl Kernel {
    fn control_airtime(&self, l: LinkIx, d: Dir, m: &Message) -> Option<Dur> {
        let spec = &self.w.links[l].dirs[d.index()];
        match spec.control_airtime {
            Some(a) => Some(a),
            None => Dur::for_bytes(m.bytes, spec.rate),
        }
    }

    fn airtime(&self, l: LinkIx, d: Dir, m: &Message) -> Option<Dur> {
        match m.class() {
            Class::Control => self.control_airtime(l, d, m),
            Class::Bulk => {
                Dur::for_bytes(m.bytes - m.progress, self.w.links[l].dirs[d.index()].rate)
            }
        }
    }

    pub(crate) fn link_usable(&self, l: LinkIx, d: Dir, class: Class) -> bool {
        let k = &self.w.links[l];
        k.up && k.slot_permits(d, class, self.now()) && self.radio_allows(k.from_node(d), l, class)
    }

    /// The injection index of link `l` in direction `d`, built on first use.
    fn dir_injections(&self, l: LinkIx, d: Dir) -> &DirInjections {
        let link = &self.w.links[l];
        let all = link.injections.0.get_or_init(|| {
            let injections = &self.sc.private.injections;
            let index = |sender: AssetId, to: AssetId| DirInjections {
                sender,
                to,
                sender_has_any: injections.iter().any(|i| i.sender == sender),
                matching: (0..injections.len() as u32)
                    .filter(|&i| {
                        let inj = &injections[i as usize];
                        inj.sender == sender && inj.ident.to == to
                    })
                    .collect(),
            };
            std::sync::Arc::new([
                index(link.a_asset, link.b_asset),
                index(link.b_asset, link.a_asset),
            ])
        });
        &all[d.index()]
    }

    /// The link between two nodes, if any.
    pub(crate) fn link_between(&self, a: NodeIx, b: NodeIx) -> Option<LinkIx> {
        self.w.nodes[a]
            .links
            .iter()
            .find(|(_, o)| *o == b)
            .map(|(l, _)| *l)
    }

    /// Queues a message from `from` to the neighbour `to`. Control messages carry the protocol's
    /// control size; bulk messages carry `bulk_bytes`.
    pub(crate) fn send(&mut self, from: NodeIx, to: NodeIx, payload: Payload, bulk_bytes: u64) {
        let Some(l) = self.link_between(from, to) else {
            return;
        };
        let d = self.w.links[l].dir_from(from);
        let seq = {
            let ch = &mut self.w.links[l].ch[d.index()];
            ch.next_seq += 1;
            ch.next_seq
        };
        let class = payload.class();
        let bytes = match class {
            Class::Control => self.sc.protocol.control_bytes,
            Class::Bulk => bulk_bytes,
        };
        let to_asset = self.asset(to);
        // A scenario without injections never counts occurrences, so it needs no index.
        let counted =
            !self.sc.private.injections.is_empty() && self.dir_injections(l, d).sender_has_any;
        let node = &mut self.w.nodes[from];
        debug_assert_eq!(
            counted,
            self.sc
                .private
                .injections
                .iter()
                .any(|i| i.sender == node.asset)
        );
        let custody = payload.custody_kind();
        let key = (
            payload.kind(),
            to_asset,
            payload.job(),
            payload.attempt().map(|a| (a.issuer, a.ordinal)),
            custody,
        );
        let mut occurrence = |key: IdentKey| {
            if !counted {
                return 0;
            }
            let c = node.proto.idents.entry_or_insert_with(key, || 0);
            let n = *c;
            *c += 1;
            n
        };
        let nth = occurrence(key);
        // A receipt is also counted among the receipts of its custody kind for the job,
        // whatever the attempt (a key no message has, since every receipt names an attempt).
        let nth_any_attempt = if custody.is_some() {
            occurrence((key.0, key.1, key.2, None, custody))
        } else {
            0
        };
        let ident = MsgIdent {
            kind: key.0,
            to: to_asset,
            job: key.2,
            attempt: key.3,
            nth,
            custody,
        };
        let mut rec = Record::new(
            RecordKind::MsgQueued,
            Subject::Message {
                sender: node.asset,
                seq,
                kind: key.0,
                class,
                attempt: payload.attempt(),
            },
        );
        rec.actor = Some(node.asset);
        rec.peer = Some(to_asset);
        rec.bytes = bytes;
        rec.observers = vec![node.asset];
        let sender = node.asset;
        let cause = self.log(rec);
        let msg = Message {
            seq,
            sender,
            from,
            to,
            bytes,
            payload,
            queued_at: self.now(),
            progress: 0,
            ident,
            nth_any_attempt,
            cause: Some(cause),
        };
        let ch = &mut self.w.links[l].ch[d.index()];
        match class {
            Class::Control => ch.control.push_back(msg),
            Class::Bulk => ch.bulk.push_back(msg),
        }
        self.pump(l, d);
    }

    /// Starts whatever can be sent on one direction.
    pub(crate) fn pump(&mut self, l: LinkIx, d: Dir) {
        let now = self.now();
        loop {
            let di = d.index();
            if let Some(active) = &self.w.links[l].ch[di].active {
                let bulk_active = active.msg.class() == Class::Bulk;
                let head = self.w.links[l].ch[di].control.front();
                let Some(head) =
                    head.filter(|_| bulk_active && self.link_usable(l, d, Class::Control))
                else {
                    return;
                };
                let air = self.control_airtime(l, d, head);
                if air == Some(Dur::ZERO) {
                    let m = self.w.links[l].ch[di].control.pop_front().expect("head");
                    self.transmit_now(l, d, m);
                    continue;
                }
                if air.is_none() {
                    return;
                }
                self.suspend(l, d);
            }
            let ch = &self.w.links[l].ch[di];
            let msg = if !ch.control.is_empty() && self.link_usable(l, d, Class::Control) {
                self.w.links[l].ch[di].control.pop_front()
            } else if !ch.bulk.is_empty() && self.link_usable(l, d, Class::Bulk) {
                self.w.links[l].ch[di].bulk.pop_front()
            } else {
                None
            };
            let Some(msg) = msg else { return };
            match self.airtime(l, d, &msg) {
                None => {
                    // Zero rate: nothing can move. Put it back and wait.
                    let ch = &mut self.w.links[l].ch[di];
                    match msg.class() {
                        Class::Control => ch.control.push_front(msg),
                        Class::Bulk => ch.bulk.push_front(msg),
                    }
                    return;
                }
                Some(Dur::ZERO) => {
                    self.transmit_now(l, d, msg);
                }
                Some(air) => {
                    let to_asset = self.asset(msg.to);
                    let ch = &mut self.w.links[l].ch[di];
                    ch.gen += 1;
                    let gen = ch.gen;
                    let mut rec = Record::new(RecordKind::TxStarted, msg_subject(&msg));
                    rec.actor = Some(msg.sender);
                    rec.peer = Some(to_asset);
                    rec.bytes = msg.bytes - msg.progress;
                    rec.cause = msg.cause;
                    rec.observers = vec![msg.sender];
                    ch.active = Some(Active {
                        started: now,
                        base: msg.progress,
                        msg,
                    });
                    self.log(rec);
                    self.schedule(
                        now.saturating_add(air),
                        Event::TxDone {
                            link: l,
                            dir: d,
                            gen,
                        },
                    );
                    let from = self.w.links[l].from_node(d);
                    self.loads_changed(from);
                    return;
                }
            }
        }
    }

    /// Pauses the bulk transfer on the air, keeping its progress, ahead of the bulk queue.
    fn suspend(&mut self, l: LinkIx, d: Dir) {
        let now = self.now();
        let rate = self.w.links[l].dirs[d.index()].rate;
        let ch = &mut self.w.links[l].ch[d.index()];
        let Some(a) = ch.active.take() else { return };
        ch.gen += 1;
        let done = progressed(&a, rate, now);
        let mut msg = a.msg;
        msg.progress = a.base + done;
        self.w.bytes.sent += done;
        self.w.bytes.bulk_sent += done;
        let mut rec = Record::new(RecordKind::TxSuspended, msg_subject(&msg));
        rec.actor = Some(msg.sender);
        rec.bytes = done;
        rec.outcome = Outcome::Kept;
        self.w.links[l].ch[d.index()].bulk.push_front(msg);
        self.log(rec);
        let from = self.w.links[l].from_node(d);
        self.loads_changed(from);
    }

    /// Stops the transfer on the air because the direction became unusable.
    pub(crate) fn interrupt(&mut self, l: LinkIx, d: Dir) {
        let now = self.now();
        let rate = self.w.links[l].dirs[d.index()].rate;
        let resume = self.sc.protocol.resume;
        let ch = &mut self.w.links[l].ch[d.index()];
        let Some(a) = ch.active.take() else { return };
        ch.gen += 1;
        let done = progressed(&a, rate, now);
        let mut msg = a.msg;
        self.w.bytes.sent += done;
        match msg.class() {
            Class::Control => self.w.bytes.control_sent += done,
            Class::Bulk => self.w.bytes.bulk_sent += done,
        }
        let progress = a.base + done;
        let keep = resume && msg.class() == Class::Bulk;
        let mut rec = Record::new(RecordKind::TxInterrupted, msg_subject(&msg));
        rec.actor = Some(msg.sender);
        rec.bytes = progress;
        if keep {
            msg.progress = progress;
            rec.outcome = Outcome::Kept;
        } else {
            self.w.bytes.dropped += progress;
            msg.progress = 0;
            rec.outcome = Outcome::Restarted;
        }
        let ch = &mut self.w.links[l].ch[d.index()];
        match msg.class() {
            Class::Control => ch.control.push_front(msg),
            Class::Bulk => ch.bulk.push_front(msg),
        }
        self.log(rec);
        let from = self.w.links[l].from_node(d);
        self.loads_changed(from);
    }

    /// A message whose airtime is zero leaves at once.
    fn transmit_now(&mut self, l: LinkIx, d: Dir, msg: Message) {
        let b = msg.bytes - msg.progress;
        self.w.bytes.sent += b;
        match msg.class() {
            Class::Control => self.w.bytes.control_sent += b,
            Class::Bulk => self.w.bytes.bulk_sent += b,
        }
        self.finished_tx(l, d, msg);
    }

    pub(crate) fn on_tx_done(&mut self, l: LinkIx, d: Dir, gen: u64) {
        let ch = &mut self.w.links[l].ch[d.index()];
        if ch.gen != gen || ch.active.is_none() {
            return self.stale();
        }
        let a = ch.active.take().expect("checked");
        ch.gen += 1;
        let b = a.msg.bytes - a.base;
        self.w.bytes.sent += b;
        match a.msg.class() {
            Class::Control => self.w.bytes.control_sent += b,
            Class::Bulk => self.w.bytes.bulk_sent += b,
        }
        let from = self.w.links[l].from_node(d);
        self.finished_tx(l, d, a.msg);
        self.loads_changed(from);
        self.pump(l, d);
    }

    /// The last byte left the sender: tell the sender, then propagate or lose the message.
    fn finished_tx(&mut self, l: LinkIx, d: Dir, mut msg: Message) {
        let now = self.now();
        msg.progress = 0;
        let mut rec = Record::new(RecordKind::TxFinished, msg_subject(&msg));
        rec.actor = Some(msg.sender);
        rec.peer = Some(self.asset(msg.to));
        rec.bytes = msg.bytes;
        rec.cause = msg.cause;
        rec.observers = vec![msg.sender];
        let seq = self.log(rec);
        msg.cause = Some(seq);
        let from = msg.from;
        let prev = self.cause.replace(seq);
        self.protocol_on_sent(from, &msg);
        self.cause = prev;
        let delay = self.w.links[l].dirs[d.index()].delay;
        match self.injection_for(l, d, &msg) {
            Some(InjectionEffect::Drop) => {
                self.w.bytes.dropped += msg.bytes;
                let mut rec = Record::new(RecordKind::MsgLost, msg_subject(&msg));
                rec.actor = Some(msg.sender);
                rec.peer = Some(self.asset(msg.to));
                rec.bytes = msg.bytes;
                rec.cause = Some(seq);
                self.log(rec);
            }
            effect => {
                let mut at = now.saturating_add(delay);
                if let Some(InjectionEffect::Delay(extra)) = effect {
                    at = at.saturating_add(extra);
                    let mut rec = Record::new(RecordKind::MsgDelayed, msg_subject(&msg));
                    rec.actor = Some(msg.sender);
                    rec.peer = Some(self.asset(msg.to));
                    rec.cause = Some(seq);
                    self.log(rec);
                }
                if let Some(InjectionEffect::Duplicate(extra)) = effect {
                    self.duplicate_copy(
                        l,
                        d,
                        &msg,
                        now.saturating_add(delay).saturating_add(extra),
                    );
                }
                self.w.bytes.propagating += msg.bytes;
                self.schedule(
                    at,
                    Event::Arrive {
                        link: l,
                        dir: d,
                        msg: Box::new(msg),
                    },
                );
            }
        }
    }

    /// A private duplication: a second copy of `msg`, under a fresh transport sequence, arrives
    /// at `at`. Its bytes count as sent once more.
    fn duplicate_copy(&mut self, l: LinkIx, d: Dir, msg: &Message, at: Time) {
        let mut copy = msg.clone();
        let ch = &mut self.w.links[l].ch[d.index()];
        ch.next_seq += 1;
        copy.seq = ch.next_seq;
        let mut rec = Record::new(RecordKind::MsgDuplicated, msg_subject(&copy));
        rec.actor = Some(msg.sender);
        rec.peer = Some(self.asset(msg.to));
        rec.bytes = copy.bytes;
        rec.cause = msg.cause;
        copy.cause = Some(self.log(rec));
        self.w.bytes.sent += copy.bytes;
        self.w.bytes.propagating += copy.bytes;
        self.schedule(
            at,
            Event::Arrive {
                link: l,
                dir: d,
                msg: Box::new(copy),
            },
        );
    }

    /// The private injection that applies to a message, if any. Draws are keyed by the sender,
    /// the message's semantic identity and the injection's own content, never by the
    /// injection's position in the list, so the same message meets the same fate in every run
    /// with this seed whatever other injections the scenario declares.
    ///
    /// An injection that names no custody kind matches one occurrence of one attempt's message,
    /// a receipt of either custody kind included. One that names a custody kind matches every
    /// receipt of that kind for its job from its sender to its recipient, and draws a coin per
    /// occurrence among them (`Message::nth_any_attempt`): the same receipt meets the same coin
    /// under every policy, whatever attempt ordinal the policy's choices gave it.
    ///
    /// Only injections whose sender and recipient are this direction's endpoints can match, so
    /// the scan covers that subset, in scenario order, which returns the same first match as a
    /// scan of the whole list. A message whose endpoints are not the direction's (none is, as
    /// `send` queues each message on the link between its sender and recipient) is checked
    /// against the whole list.
    fn injection_for(&self, l: LinkIx, d: Dir, msg: &Message) -> Option<InjectionEffect> {
        let all = &self.sc.private.injections;
        if all.is_empty() {
            return None;
        }
        let dir = self.dir_injections(l, d);
        if dir.sender == msg.sender && dir.to == msg.ident.to {
            self.injection_among(msg, dir.matching.iter().map(|&i| &all[i as usize]))
        } else {
            self.injection_among(msg, all.iter())
        }
    }

    /// The first of `candidates` that applies to `msg`.
    fn injection_among<'a>(
        &self,
        msg: &Message,
        candidates: impl Iterator<Item = &'a crate::scenario::Injection>,
    ) -> Option<InjectionEffect> {
        let m = &msg.ident;
        for inj in candidates {
            let id = &inj.ident;
            if inj.sender != msg.sender || id.kind != m.kind || id.to != m.to || id.job != m.job {
                continue;
            }
            let index = match id.custody {
                None if id.attempt == m.attempt && id.nth == m.nth => m.nth,
                Some(c) if m.custody == Some(c) => msg.nth_any_attempt,
                _ => continue,
            };
            let p = inj.probability_ppm;
            if p >= oal_contract::PPM
                || self.exogenous_below(
                    "injection",
                    msg.sender.0 as u64,
                    injection_key(inj),
                    index as u64,
                    p,
                )
            {
                return Some(inj.effect);
            }
        }
        None
    }

    pub(crate) fn on_arrive(&mut self, l: LinkIx, d: Dir, msg: Message) {
        self.w.bytes.propagating -= msg.bytes;
        self.w.bytes.delivered += msg.bytes;
        let to = self.w.links[l].to_node(d);
        let mut rec = Record::new(RecordKind::MsgDelivered, msg_subject(&msg));
        rec.actor = Some(self.asset(to));
        rec.peer = Some(msg.sender);
        rec.bytes = msg.bytes;
        rec.cause = msg.cause;
        rec.sampled = Some(msg.queued_at);
        rec.received = Some(self.now());
        rec.observers = vec![self.asset(to)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.protocol_on_message(to, msg);
        self.cause = prev;
    }

    pub(crate) fn on_window_open(&mut self, l: LinkIx, wi: u32) {
        let now = self.now();
        let link = &mut self.w.links[l];
        let w = link.windows[wi as usize].clone();
        let (a, b) = (link.a_asset, link.b_asset);
        if w.end <= now {
            // Zero length, or wholly before the episode start: the window is already closed.
            link.next_window = wi + 1;
            let mut rec = Record::new(RecordKind::WindowSkipped, Subject::Link(a, b));
            rec.bytes = wi as u64;
            self.log(rec);
            if let Some(next) = self.w.links[l].windows.get(wi as usize + 1) {
                let start = next.start.max(now);
                self.schedule(
                    start,
                    Event::WindowOpen {
                        link: l,
                        window: wi + 1,
                    },
                );
            }
            return;
        }
        let link = &mut self.w.links[l];
        link.open = Some(wi);
        let mut rec = Record::new(RecordKind::WindowOpened, Subject::Link(a, b));
        rec.bytes = wi as u64;
        self.log(rec);
        self.schedule(
            w.end.max(now),
            Event::WindowClose {
                link: l,
                window: wi,
            },
        );
        let mut edges: Vec<Time> = Vec::new();
        for s in &w.slots {
            for t in [w.start + s.from, w.start + s.to] {
                if t > now && t < w.end && !edges.contains(&t) {
                    edges.push(t);
                }
            }
        }
        edges.sort();
        for (e, t) in edges.into_iter().enumerate() {
            self.schedule(
                t,
                Event::SlotEdge {
                    link: l,
                    window: wi,
                    edge: e as u32,
                },
            );
        }
        self.try_allocate(l);
    }

    pub(crate) fn on_window_close(&mut self, l: LinkIx, wi: u32) {
        if self.w.links[l].open != Some(wi) {
            return self.stale();
        }
        for d in [Dir::Ab, Dir::Ba] {
            self.interrupt(l, d);
        }
        let link = &mut self.w.links[l];
        // Allocated but not yet acquired: both ends sense the link as acquiring.
        let acquiring = link.allocated && !link.acquired;
        link.open = None;
        link.acquired = false;
        link.wanting = false;
        link.gen += 1;
        let was_allocated = std::mem::replace(&mut link.allocated, false);
        let (a, b, aa, ba) = (link.a, link.b, link.a_asset, link.b_asset);
        self.refresh_link(l);
        if acquiring {
            // The link never came up, so `refresh_link` saw no change; tell both ends.
            let before = [self.route(a).0, self.route(b).0];
            self.sense_link(a, b, LinkState::Down);
            self.sense_link(b, a, LinkState::Down);
            self.protocol_on_link(a, b, false, before[0]);
            self.protocol_on_link(b, a, false, before[1]);
        }
        if was_allocated {
            self.w.nodes[a].terminals_used.retain(|x| *x != l);
            self.w.nodes[b].terminals_used.retain(|x| *x != l);
            let mut rec = Record::new(RecordKind::TerminalsReleased, Subject::Link(aa, ba));
            rec.observers = sorted(vec![aa, ba]);
            self.log(rec);
        }
        let rec = Record::new(RecordKind::WindowClosed, Subject::Link(aa, ba));
        self.log(rec);
        let link = &mut self.w.links[l];
        link.next_window = wi + 1;
        if let Some(next) = link.windows.get(link.next_window as usize) {
            let start = next.start;
            self.schedule(
                start.max(self.now()),
                Event::WindowOpen {
                    link: l,
                    window: wi + 1,
                },
            );
        }
        if was_allocated {
            for k in 0..self.w.links.len() {
                if self.w.links[k].wanting {
                    self.try_allocate(k);
                }
            }
        }
    }

    pub(crate) fn on_slot_edge(&mut self, l: LinkIx, wi: u32) {
        if self.w.links[l].open != Some(wi) {
            return self.stale();
        }
        let (a, b) = (self.w.links[l].a_asset, self.w.links[l].b_asset);
        self.log(Record::new(RecordKind::SlotEdge, Subject::Link(a, b)));
        for d in [Dir::Ab, Dir::Ba] {
            let class = self.w.links[l].ch[d.index()]
                .active
                .as_ref()
                .map(|x| x.msg.class());
            if let Some(c) = class {
                if !self.link_usable(l, d, c) {
                    self.interrupt(l, d);
                }
            }
            self.pump(l, d);
        }
    }

    /// Allocates a terminal at both ends if the window is open and both have one free.
    pub(crate) fn try_allocate(&mut self, l: LinkIx) {
        let now = self.now();
        let link = &self.w.links[l];
        if link.open.is_none() || link.allocated {
            return;
        }
        let (a, b, aa, ba) = (link.a, link.b, link.a_asset, link.b_asset);
        // A radio restricted by a power latch takes no terminal off its command path.
        if !self.radio_allows_link(a, l) || !self.radio_allows_link(b, l) {
            self.w.links[l].wanting = true;
            return;
        }
        let free = |n: &crate::world::Node| (n.terminals_used.len() as u32) < n.terminals as u32;
        if !(free(&self.w.nodes[a]) && free(&self.w.nodes[b])) {
            if !self.w.links[l].wanting {
                self.w.links[l].wanting = true;
                self.log(Record::new(
                    RecordKind::TerminalsBusy,
                    Subject::Link(aa, ba),
                ));
            }
            return;
        }
        self.w.nodes[a].terminals_used.push(l);
        self.w.nodes[b].terminals_used.push(l);
        let link = &mut self.w.links[l];
        link.allocated = true;
        link.wanting = false;
        link.gen += 1;
        let gen = link.gen;
        let acq = link.acquisition;
        let mut rec = Record::new(RecordKind::TerminalsAllocated, Subject::Link(aa, ba));
        rec.observers = sorted(vec![aa, ba]);
        self.log(rec);
        if acq == Dur::ZERO {
            self.w.links[l].acquired = true;
            self.refresh_link(l);
        } else {
            for n in [a, b] {
                let other = self.w.links[l].other(n);
                self.sense_link(n, other, LinkState::Acquiring);
            }
            self.schedule(now.saturating_add(acq), Event::Acquired { link: l, gen });
        }
    }

    pub(crate) fn on_acquired(&mut self, l: LinkIx, gen: u64) {
        let link = &mut self.w.links[l];
        if link.gen != gen || !link.allocated {
            return self.stale();
        }
        link.acquired = true;
        self.refresh_link(l);
    }

    /// Recomputes whether the link is up (acquired and enabled at both ends) and reports a
    /// change to both endpoints.
    pub(crate) fn refresh_link(&mut self, l: LinkIx) {
        let link = &self.w.links[l];
        let (a, b) = (link.a, link.b);
        let en = |n: NodeIx| {
            let node = &self.w.nodes[n];
            node.links
                .iter()
                .position(|(x, _)| *x == l)
                .is_none_or(|i| node.link_enable[i])
        };
        let up = link.acquired && en(a) && en(b);
        if up == link.up {
            return;
        }
        let (aa, ba) = (link.a_asset, link.b_asset);
        self.w.links[l].up = up;
        if !up {
            for d in [Dir::Ab, Dir::Ba] {
                self.interrupt(l, d);
            }
        }
        let mut rec = Record::new(
            if up {
                RecordKind::LinkUp
            } else {
                RecordKind::LinkDown
            },
            Subject::Link(aa, ba),
        );
        rec.observers = sorted(vec![aa, ba]);
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        let state = if up { LinkState::Up } else { LinkState::Down };
        let before = [self.route(a).0, self.route(b).0];
        self.sense_link(a, b, state);
        self.sense_link(b, a, state);
        self.protocol_on_link(a, b, up, before[0]);
        self.protocol_on_link(b, a, up, before[1]);
        if up {
            self.pump(l, Dir::Ab);
            self.pump(l, Dir::Ba);
        }
        self.cause = prev;
    }

    /// Sets a node's link-enable cell for its link to `peer`.
    pub(crate) fn set_link_enable(&mut self, n: NodeIx, peer: NodeIx, enabled: bool) {
        let Some(i) = self.w.nodes[n].links.iter().position(|(_, o)| *o == peer) else {
            return;
        };
        if self.w.nodes[n].link_enable[i] == enabled {
            return;
        }
        self.w.nodes[n].link_enable[i] = enabled;
        let l = self.w.nodes[n].links[i].0;
        let mut rec = Record::new(
            RecordKind::LinkEnableChanged,
            Subject::Link(self.w.links[l].a_asset, self.w.links[l].b_asset),
        );
        rec.actor = Some(self.asset(n));
        rec.bytes = enabled as u64;
        rec.observers = vec![self.asset(n)];
        self.log(rec);
        self.refresh_link(l);
        self.change_dirty = true;
    }

    /// Takes the first message from `from` to `to` that `pick` selects off its link queue. A
    /// message on the air is never taken. Bytes a paused or interrupted transfer already sent
    /// are dropped. Returns whether a message was withdrawn.
    pub(crate) fn withdraw_queued(
        &mut self,
        from: NodeIx,
        to: NodeIx,
        pick: impl Fn(&Message) -> bool,
    ) -> bool {
        let Some(l) = self.link_between(from, to) else {
            return false;
        };
        let d = self.w.links[l].dir_from(from);
        let ch = &mut self.w.links[l].ch[d.index()];
        let msg = if let Some(i) = ch.control.iter().position(&pick) {
            ch.control.remove(i)
        } else if let Some(i) = ch.bulk.iter().position(&pick) {
            ch.bulk.remove(i)
        } else {
            None
        };
        let Some(msg) = msg else {
            return false;
        };
        self.w.bytes.dropped += msg.progress;
        let mut rec = Record::new(RecordKind::MsgWithdrawn, msg_subject(&msg));
        rec.actor = Some(msg.sender);
        rec.peer = Some(self.asset(to));
        rec.bytes = msg.progress;
        rec.observers = vec![msg.sender];
        self.log(rec);
        true
    }

    /// Current byte balance, including transfers on the air.
    pub(crate) fn byte_balance(&self) -> ByteBalance {
        let now = self.now();
        let mut air = 0u64;
        let mut parked = 0u64;
        for link in &self.w.links {
            for (i, ch) in link.ch.iter().enumerate() {
                if let Some(a) = &ch.active {
                    air += progressed(a, link.dirs[i].rate, now) + a.base;
                }
                parked += ch
                    .control
                    .iter()
                    .chain(&ch.bulk)
                    .map(|m| m.progress)
                    .sum::<u64>();
            }
        }
        let air_unsettled: u64 = self
            .w
            .links
            .iter()
            .flat_map(|k| {
                k.ch.iter()
                    .enumerate()
                    .map(move |(i, ch)| (k.dirs[i].rate, ch))
            })
            .filter_map(|(rate, ch)| ch.active.as_ref().map(|a| progressed(a, rate, now)))
            .sum();
        let b = &self.w.bytes;
        ByteBalance {
            sent: b.sent + air_unsettled,
            delivered: b.delivered,
            in_flight: b.propagating + parked + air,
            dropped: b.dropped,
        }
    }
}

/// A stable key for an injection's draws: a hash of its sender, the identity it matches, its
/// effect and its probability. Two injections that match the same message draw independently
/// unless they are identical.
fn injection_key(inj: &crate::scenario::Injection) -> u64 {
    let mut b = Vec::with_capacity(64);
    b.extend_from_slice(&inj.sender.0.to_le_bytes());
    let id = &inj.ident;
    b.push(id.kind as u8);
    b.extend_from_slice(&id.to.0.to_le_bytes());
    match id.job {
        Some(j) => {
            b.push(1);
            b.extend_from_slice(&j.0.to_le_bytes());
        }
        None => b.push(0),
    }
    match id.attempt {
        Some((issuer, ordinal)) => {
            b.push(1);
            b.extend_from_slice(&issuer.0.to_le_bytes());
            b.extend_from_slice(&ordinal.to_le_bytes());
        }
        None => b.push(0),
    }
    b.extend_from_slice(&id.nth.to_le_bytes());
    // Only an injection that names a custody kind adds it, so every other key is unchanged.
    if let Some(c) = id.custody {
        b.push(match c {
            crate::message::CustodyKind::Input => 1,
            crate::message::CustodyKind::Result => 2,
        });
    }
    match inj.effect {
        InjectionEffect::Drop => b.push(0),
        InjectionEffect::Delay(d) => {
            b.push(1);
            b.extend_from_slice(&d.0.to_le_bytes());
        }
        InjectionEffect::Duplicate(d) => {
            b.push(2);
            b.extend_from_slice(&d.0.to_le_bytes());
        }
    }
    b.extend_from_slice(&inj.probability_ppm.to_le_bytes());
    oal_contract::fnv1a64(&b)
}

pub(crate) fn msg_subject(m: &Message) -> Subject {
    Subject::Message {
        sender: m.sender,
        seq: m.seq,
        kind: m.payload.kind(),
        class: m.class(),
        attempt: m.payload.attempt(),
    }
}

pub(crate) fn sorted(mut v: Vec<AssetId>) -> Vec<AssetId> {
    v.sort();
    v.dedup();
    v
}
