//! Zero-time cycle detection.
//!
//! From round `cycle_check_after` at one instant on, the kernel fingerprints each round: what
//! happened in it, in semantic terms (event kinds, owners, message kinds and jobs, decisions
//! raised), plus a summary of progress (open, queued, running, staged and credited work). The
//! fingerprint leaves out counters that grow on their own (sequence numbers, attempt ordinals,
//! generations), so an offer-deny ping-pong repeats it exactly. A repeated fingerprint at the
//! same instant fails the run as a zero-time cycle.
//!
//! The round ceiling is a hard backstop that counts rounds without progress. Progress is a new
//! low in the number of open jobs at the instant: a node decides once per barrier, so a burst of
//! N simultaneous jobs on one node legitimately takes about N rounds, each placing one job. A
//! run fails only when `round_ceiling` rounds pass at one instant without such a low. Every low
//! is at least one job below the last, so the rounds at one instant stay finite.

use crate::event::{Event, Owner};
use crate::kernel::Kernel;
use crate::EngineError;
use oal_contract::Time;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CycleCheck {
    pub time: Time,
    /// Fingerprints of checked rounds at `time`.
    pub seen: BTreeSet<u64>,
    /// Semantic bytes of the current round.
    pub buf: Vec<u8>,
    /// Fewest open jobs at the end of a checked round at `time`.
    #[serde(default)]
    pub low: Option<u64>,
    /// The last round at `time` that reached a new low; the ceiling counts from here.
    #[serde(default)]
    pub progress_round: u32,
}

fn owner_bytes(o: Owner, b: &mut Vec<u8>) {
    match o {
        Owner::Node(a) => {
            b.push(0);
            b.extend_from_slice(&a.0.to_le_bytes());
        }
        Owner::Link(x, y) => {
            b.push(1);
            b.extend_from_slice(&x.0.to_le_bytes());
            b.extend_from_slice(&y.0.to_le_bytes());
        }
    }
}

impl Kernel {
    pub(crate) fn cycle_on(&self) -> bool {
        self.cur.round >= self.sc.limits.cycle_check_after
    }

    pub(crate) fn cycle_note(&mut self, bytes: &[u8]) {
        if self.cycle_on() {
            self.cycle.buf.extend_from_slice(bytes);
        }
    }

    pub(crate) fn cycle_note_event(&mut self, e: &Event) {
        if !self.cycle_on() {
            return;
        }
        let mut b = Vec::with_capacity(32);
        b.extend_from_slice(e.name().as_bytes());
        b.push(e.phase() as u8);
        match e {
            Event::WorkDone { node, .. }
            | Event::Fault { node, .. }
            | Event::Release { node, .. }
            | Event::Timer { node, .. }
            | Event::Apply { node, .. }
            | Event::OpsApply { node, .. }
            | Event::Sun { node, .. }
            | Event::PowerEdge { node, .. }
            | Event::HeatEdge { node, .. }
            | Event::Dwell { node, .. }
            | Event::Forecast { node, .. } => owner_bytes(Owner::Node(self.asset(*node)), &mut b),
            Event::TxDone { link, .. }
            | Event::WindowClose { link, .. }
            | Event::SlotEdge { link, .. }
            | Event::WindowOpen { link, .. }
            | Event::Acquired { link, .. } => {
                let l = &self.w.links[*link];
                owner_bytes(Owner::Link(l.a_asset, l.b_asset), &mut b);
            }
            Event::Arrive { link, dir, msg } => {
                let to = self.w.links[*link].to_node(*dir);
                owner_bytes(Owner::Node(self.asset(to)), &mut b);
                b.extend_from_slice(&msg.sender.0.to_le_bytes());
                b.push(msg.payload.kind() as u8);
                b.extend_from_slice(&msg.payload.job().map_or(u64::MAX, |j| j.0).to_le_bytes());
            }
        }
        if let Event::Apply { node, .. } = e {
            let job = self.w.nodes[*node]
                .decide
                .outstanding
                .as_ref()
                .map_or(u64::MAX, |p| p.job.0);
            b.extend_from_slice(&job.to_le_bytes());
        }
        self.cycle.buf.extend_from_slice(&b);
    }

    /// Resets the check when time moves on.
    pub(crate) fn cycle_new_instant(&mut self, t: Time) {
        self.cycle.time = t;
        self.cycle.seen.clear();
        self.cycle.buf.clear();
        self.cycle.low = None;
        self.cycle.progress_round = 0;
    }

    /// Rounds at the current instant since the last progress, for the round ceiling.
    pub(crate) fn rounds_without_progress(&self, round: u32) -> u32 {
        round.saturating_sub(self.cycle.progress_round)
    }

    /// Fingerprints the round that just ended and fails on a repeat.
    pub(crate) fn close_round(&mut self) -> Result<(), EngineError> {
        if !self.cycle_on() {
            self.cycle.buf.clear();
            return Ok(());
        }
        let mut b = std::mem::take(&mut self.cycle.buf);
        let mut open_total = 0u64;
        for n in 0..self.w.nodes.len() {
            let node = &self.w.nodes[n];
            let p = &node.proto;
            let open = self.open_count(n) as u64;
            open_total += open;
            let summary = [
                open,
                node.compute.busy() as u64,
                node.compute.queue.len() as u64,
                p.results.len() as u64,
                p.reserved as u64,
                p.outbox.iter().map(|q| q.len() as u64).sum(),
                p.inbound
                    .values()
                    .filter(|i| i.status != crate::protocol::InStatus::Completed)
                    .count() as u64,
                p.held
                    .values()
                    .filter(|h| h.has_input && !h.completed)
                    .count() as u64,
            ];
            for x in summary {
                b.extend_from_slice(&x.to_le_bytes());
            }
            // Bounded protective and operations state: power and thermal latches, the mode,
            // the payload cell and the current procedure phase. Generations and growing
            // counters stay out, as above.
            let pw = &node.power;
            let th = &node.thermal;
            let ops = &node.ops;
            let latches = [
                pw.payload.on,
                pw.bus.on,
                pw.bulk,
                pw.empty,
                pw.radio_restricted,
                th.throttle.on,
                th.trip.on,
                ops.rebooting.is_some(),
            ]
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, on)| acc | (u64::from(*on) << i));
            let payload = match ops.payload {
                crate::protect::PayloadCell::Serving => 0,
                crate::protect::PayloadCell::Paused => 1,
                crate::protect::PayloadCell::Limited { ppm } => 2 | (u64::from(ppm) << 8),
            };
            let state = [
                latches | (u64::from(pw.cap_level) << 16) | ((ops.mode as u64) << 24),
                payload,
                ops.incidents.last().map_or(u64::MAX, |p| p.phase as u64),
                ops.applying.len() as u64,
            ];
            for x in state {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        b.extend_from_slice(&(self.w.credits.len() as u64).to_le_bytes());
        if self.cycle.low.is_none_or(|l| open_total < l) {
            self.cycle.low = Some(open_total);
            self.cycle.progress_round = self.cur.round;
        }
        let h = blake3::hash(&b);
        let mut x = [0u8; 8];
        x.copy_from_slice(&h.as_bytes()[..8]);
        if !self.cycle.seen.insert(u64::from_le_bytes(x)) {
            return Err(EngineError::ZeroTimeCycle {
                time: self.now(),
                round: self.cur.round,
            });
        }
        Ok(())
    }
}
