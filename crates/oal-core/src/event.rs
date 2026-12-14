//! Events and their total order.
//!
//! Events are ordered by `(time, round, phase, kind, owner, subject, owner-local sequence)`.
//! Every component is derived from content: the owner is a stable asset or link identity, the
//! subject a semantic identifier, and the sequence a counter private to the owner. No insertion
//! counter and no hash-map iteration order reaches the key.
//!
//! | Phase | Kinds, in order |
//! |---|---|
//! | `Finish` | `WorkDone`, `TxDone` |
//! | `Change` | `WindowClose`, `SlotEdge`, `WindowOpen`, `Acquired`, `Fault`, `Release`, `Sun`, `PowerEdge`, `HeatEdge`, `Dwell`, `Forecast` |
//! | `Deliver` | `Arrive` |
//! | `Timeout` | `Timer` |
//! | `Apply` | `Apply`, `OpsApply` |
//! | `Decide` | not an event: the barrier at the end of each round |
//!
//! New kinds (threshold crossings, commands) get the next free code in their phase.

use crate::ids::{Dir, LinkIx, NodeIx};
use crate::message::Message;
use oal_contract::{AssetId, Time};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Commit phases within one round at one instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Finish,
    Change,
    Deliver,
    Timeout,
    Apply,
    Decide,
}

/// Who owns an event, for ordering and for the owner-local sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Owner {
    Node(AssetId),
    /// A link by its canonical pair: endpoint assets, lower first, however the scenario lists it.
    Link(AssetId, AssetId),
}

/// The total order of events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EventKey {
    pub time: Time,
    pub round: u32,
    pub phase: Phase,
    pub kind: u8,
    pub owner: Owner,
    pub subject: u64,
    pub seq: u64,
}

/// A typed event. Predictions carry the generation of what they predict.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    /// A worker's job completes, if the worker's generation still matches.
    WorkDone {
        node: NodeIx,
        worker: u8,
        gen: u64,
    },
    /// A transmission on one link direction completes, if the channel generation matches.
    TxDone {
        link: LinkIx,
        dir: Dir,
        gen: u64,
    },
    WindowClose {
        link: LinkIx,
        window: u32,
    },
    /// A half-duplex slot boundary inside an open window.
    SlotEdge {
        link: LinkIx,
        window: u32,
        edge: u32,
    },
    WindowOpen {
        link: LinkIx,
        window: u32,
    },
    /// Acquisition finishes, if the link generation matches.
    Acquired {
        link: LinkIx,
        gen: u64,
    },
    /// A private fault from the scenario.
    Fault {
        node: NodeIx,
        index: u32,
    },
    /// A job's input becomes available to its holder.
    Release {
        node: NodeIx,
        job: u32,
    },
    /// A message reaches its receiver.
    Arrive {
        link: LinkIx,
        dir: Dir,
        msg: Box<Message>,
    },
    /// A node-local timer, if still live.
    Timer {
        node: NodeIx,
        id: u32,
    },
    /// A decision response is revalidated and applied.
    Apply {
        node: NodeIx,
        seq: u32,
    },
    /// A received ground command is rechecked and, if it still passes, executed. See
    /// [`crate::command`].
    OpsApply {
        node: NodeIx,
        id: u32,
    },
    /// A node's illumination changes to its `step`-th scheduled value.
    Sun {
        node: NodeIx,
        step: u32,
    },
    /// A predicted energy-store crossing, if the prediction's generation still matches.
    PowerEdge {
        node: NodeIx,
        gen: u64,
    },
    /// A predicted heat-store crossing, if the prediction's generation still matches.
    HeatEdge {
        node: NodeIx,
        gen: u64,
    },
    /// A power latch's exit dwell ends, if the dwell's generation still matches.
    Dwell {
        node: NodeIx,
        latch: u8,
        gen: u64,
    },
    /// Ground's forecast issue for one of the node's stations reaches the node at its issue time.
    Forecast {
        node: NodeIx,
        station: AssetId,
    },
}

impl Event {
    pub fn phase(&self) -> Phase {
        match self {
            Event::WorkDone { .. } | Event::TxDone { .. } => Phase::Finish,
            Event::WindowClose { .. }
            | Event::SlotEdge { .. }
            | Event::WindowOpen { .. }
            | Event::Acquired { .. }
            | Event::Fault { .. }
            | Event::Release { .. }
            | Event::Sun { .. }
            | Event::PowerEdge { .. }
            | Event::HeatEdge { .. }
            | Event::Dwell { .. }
            | Event::Forecast { .. } => Phase::Change,
            Event::Arrive { .. } => Phase::Deliver,
            Event::Timer { .. } => Phase::Timeout,
            Event::Apply { .. } | Event::OpsApply { .. } => Phase::Apply,
        }
    }

    /// Order of the kind within its phase.
    pub fn kind_code(&self) -> u8 {
        match self {
            Event::WorkDone { .. } => 0,
            Event::TxDone { .. } => 1,
            Event::WindowClose { .. } => 0,
            Event::SlotEdge { .. } => 1,
            Event::WindowOpen { .. } => 2,
            Event::Acquired { .. } => 3,
            Event::Fault { .. } => 4,
            Event::Release { .. } => 5,
            Event::Sun { .. } => 6,
            Event::PowerEdge { .. } => 7,
            Event::HeatEdge { .. } => 8,
            Event::Dwell { .. } => 9,
            Event::Forecast { .. } => 10,
            Event::Arrive { .. } => 0,
            Event::Timer { .. } => 0,
            Event::Apply { .. } => 0,
            Event::OpsApply { .. } => 1,
        }
    }

    /// A short stable name.
    pub fn name(&self) -> &'static str {
        match self {
            Event::WorkDone { .. } => "work_done",
            Event::TxDone { .. } => "tx_done",
            Event::WindowClose { .. } => "window_close",
            Event::SlotEdge { .. } => "slot_edge",
            Event::WindowOpen { .. } => "window_open",
            Event::Acquired { .. } => "acquired",
            Event::Fault { .. } => "fault",
            Event::Release { .. } => "release",
            Event::Arrive { .. } => "arrive",
            Event::Timer { .. } => "timer",
            Event::Apply { .. } => "apply",
            Event::OpsApply { .. } => "ops_apply",
            Event::Sun { .. } => "sun",
            Event::PowerEdge { .. } => "power_edge",
            Event::HeatEdge { .. } => "heat_edge",
            Event::Dwell { .. } => "dwell",
            Event::Forecast { .. } => "forecast",
        }
    }
}

/// An event with its key and the ledger record that caused it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scheduled {
    pub key: EventKey,
    pub event: Event,
    pub cause: Option<u64>,
}

impl PartialOrd for Scheduled {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Scheduled {
    /// Keys are unique, so ordering by key alone is total.
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.key.cmp(&o.key)
    }
}

/// The pending event set. Serializes as a key-sorted sequence.
#[derive(Clone, Debug, Default)]
pub struct Queue {
    heap: BinaryHeap<Reverse<Scheduled>>,
}

impl Queue {
    pub fn push(&mut self, s: Scheduled) {
        self.heap.push(Reverse(s));
    }
    pub fn pop(&mut self) -> Option<Scheduled> {
        self.heap.pop().map(|Reverse(s)| s)
    }
    pub fn peek_key(&self) -> Option<EventKey> {
        self.heap.peek().map(|Reverse(s)| s.key)
    }
    pub fn len(&self) -> usize {
        self.heap.len()
    }
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
    /// Pending events in key order.
    pub fn sorted(&self) -> Vec<&Scheduled> {
        let mut v: Vec<&Scheduled> = self.heap.iter().map(|Reverse(s)| s).collect();
        v.sort();
        v
    }
}

impl Serialize for Queue {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(self.sorted())
    }
}

impl<'de> Deserialize<'de> for Queue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v: Vec<Scheduled> = Vec::deserialize(d)?;
        Ok(Queue {
            heap: v.into_iter().map(Reverse).collect(),
        })
    }
}
