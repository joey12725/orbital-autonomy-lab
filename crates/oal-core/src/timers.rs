//! Node-local timers. A timer is live until it fires or its node cancels it; a cancelled
//! timer's event is dropped as stale when it comes up.

use crate::event::Event;
use crate::ids::{AttemptId, JobId, NodeIx, SortedMap};
use crate::kernel::Kernel;
use crate::ledger::{Record, RecordKind, Subject};
use oal_contract::Time;
use serde::{Deserialize, Serialize};

/// What a timer is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimerKind {
    /// No application receipt arrived for an input sent to a peer.
    Receipt { attempt: AttemptId },
    /// No reply arrived for a status query.
    Query { attempt: AttemptId, query: u32 },
    /// The last feasible retry time for a job, from the node's own estimate, is near.
    RetryDeadline { job: JobId },
    /// Repeat the node's advertisement to its neighbours.
    AdvertRefresh,
    /// One of the node's own contact forecasts has closed, so its route may have changed.
    ForecastClosed,
    /// The custody receipt for this transfer of a result is overdue, or the back-off after a
    /// refusal of this transfer has ended: route the result again.
    Custody { attempt: AttemptId, transfer: u32 },
    /// An offer went unanswered, or an accepted input never left: withdraw the attempt.
    Offer { attempt: AttemptId },
    /// A worker's reservation for an input that has not arrived runs out.
    Lease { attempt: AttemptId },
    /// The advert last heard from a peer has expired, so routes and waiting offers through it
    /// no longer count.
    AdvertExpired { alias: u8 },
    /// The back-off from a peer that denied an offer while advertising spare slots has ended:
    /// send the offers waiting for it.
    OfferBackoff { alias: u8 },
    /// Reserved for later subsystems (operations, power, heat).
    Custom(u32),
    /// Operations: protective controller, recovery procedure, return-window plan and ground
    /// segment. See [`crate::ops::OpsTimer`].
    Ops(crate::ops::OpsTimer),
}

/// A node's live timers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timers {
    pub next: u32,
    pub live: SortedMap<u32, TimerKind>,
}

impl Kernel {
    /// Sets a timer on node `n` and returns its node-local ID.
    pub(crate) fn set_timer(&mut self, n: NodeIx, at: Time, kind: TimerKind) -> u32 {
        let t = &mut self.w.nodes[n].timers;
        t.next += 1;
        let id = t.next;
        t.live.insert(id, kind);
        self.schedule(at.max(self.now()), Event::Timer { node: n, id });
        id
    }

    pub(crate) fn cancel_timer(&mut self, n: NodeIx, id: u32) {
        self.w.nodes[n].timers.live.remove(&id);
    }

    pub(crate) fn on_timer(&mut self, n: NodeIx, id: u32) {
        let Some(kind) = self.w.nodes[n].timers.live.remove(&id) else {
            return self.stale();
        };
        let mut rec = Record::new(RecordKind::TimerFired, Subject::Timer { id });
        rec.actor = Some(self.asset(n));
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        match kind {
            TimerKind::Ops(t) => self.ops_on_timer(n, t),
            k => self.protocol_on_timer(n, k),
        }
        self.cause = prev;
    }
}
