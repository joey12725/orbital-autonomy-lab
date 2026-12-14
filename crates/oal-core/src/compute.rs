//! Compute: workers, one serial queue per node, exact progress.
//!
//! Work is counted in micro-units of reference service. A worker's speed is the exact rational
//! `num / den` microseconds per unit, scaled by the node's `compute_scale` cell (parts per
//! million). Progress is kept in integer ticks: one unit is `num * 10^6` ticks and a worker
//! advances `den * scale_ppm` ticks per microsecond, so 95 s/job and 60 s/job are exact and a
//! scale change mid-job keeps progress exactly. Completion is predicted by rounding up, so it
//! never fires early. The queue is first in, first out by commit order.
//!
//! Nothing starts while the payload computer is rebooting: work committed during a reboot waits
//! in the queue behind the work the reboot preserved, which goes back to the head of the queue
//! in its original order when the computer is back and is logged as `WorkRestarted`.

use crate::event::Event;
use crate::ids::{AttemptId, JobId, NodeIx};
use crate::kernel::Kernel;
use crate::ledger::{Delta, Record, RecordKind, Subject};
use crate::scenario::ServiceRate;
use oal_contract::{Dur, LocalEventKind, Time, PPM, REFERENCE_JOB_WORK};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// A unit of work committed to a node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    pub job: JobId,
    pub attempt: AttemptId,
    pub work: u64,
    pub queued: Time,
}

/// A task on a worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Running {
    pub task: Task,
    pub started: Time,
    /// Remaining ticks at `since`.
    pub remaining: u128,
    pub since: Time,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Worker {
    pub running: Option<Running>,
    /// Bumped whenever the worker's completion prediction changes.
    pub gen: u64,
}

/// A node's compute subsystem.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compute {
    pub workers: Vec<Worker>,
    pub queue: VecDeque<Task>,
    pub rate: ServiceRate,
    /// The compute-scale cell. Other subsystems change it through [`Kernel::set_compute_scale`].
    pub scale_ppm: u32,
    /// Queued attempts whose next start resumes work preserved across a reboot: logged as
    /// `WorkRestarted`, never as a second `WorkStarted`.
    #[serde(default)]
    pub restarts: std::collections::BTreeSet<AttemptId>,
}

impl Compute {
    pub fn new(workers: u8, rate: ServiceRate) -> Compute {
        Compute {
            workers: vec![Worker::default(); workers as usize],
            queue: VecDeque::new(),
            rate,
            scale_ppm: PPM,
            restarts: std::collections::BTreeSet::new(),
        }
    }

    pub(crate) fn ticks_per_unit(&self) -> u128 {
        self.rate.num as u128 * 1_000_000
    }

    /// Ticks per microsecond at the current scale.
    fn speed(&self) -> u128 {
        self.rate.den as u128 * self.scale_ppm as u128
    }

    pub fn busy(&self) -> u8 {
        self.workers.iter().filter(|w| w.running.is_some()).count() as u8
    }

    pub fn idle(&self) -> bool {
        self.workers.iter().any(|w| w.running.is_none())
    }

    /// Time for `work` units at the current scale, rounded up. `Dur::MAX` when paused.
    pub fn service_for(&self, work: u64) -> Dur {
        self.ticks_to_dur(work as u128 * self.ticks_per_unit())
    }

    /// Service time for one reference job at the current scale.
    pub fn service_per_ref(&self) -> Dur {
        self.service_for(REFERENCE_JOB_WORK)
    }

    fn ticks_to_dur(&self, ticks: u128) -> Dur {
        let s = self.speed();
        if s == 0 {
            return Dur::MAX;
        }
        Dur(i64::try_from(ticks.div_ceil(s)).unwrap_or(i64::MAX))
    }

    /// Remaining ticks of a running task at `now`.
    fn remaining_at(&self, r: &Running, now: Time) -> u128 {
        let done = now.saturating_since(r.since).0.max(0) as u128 * self.speed();
        r.remaining.saturating_sub(done)
    }

    /// Remaining work on workers and queue at `now`, at the current scale.
    pub fn backlog(&self, now: Time) -> Dur {
        let mut ticks: u128 = 0;
        for w in &self.workers {
            if let Some(r) = &w.running {
                ticks += self.remaining_at(r, now);
            }
        }
        for t in &self.queue {
            ticks += t.work as u128 * self.ticks_per_unit();
        }
        self.ticks_to_dur(ticks)
    }
}

impl Kernel {
    /// Commits a task to the node's queue and starts it if a worker is idle.
    pub(crate) fn compute_enqueue(&mut self, n: NodeIx, task: Task) {
        let mut rec = Record::new(RecordKind::WorkQueued, Subject::Attempt(task.attempt));
        rec.actor = Some(self.asset(n));
        rec.observers = vec![self.asset(n)];
        self.log(rec);
        self.w.nodes[n].compute.queue.push_back(task);
        self.compute_try_start(n);
        self.advert_dirty.insert(n);
    }

    /// Starts queued tasks on idle workers, lowest worker index first. Nothing starts while the
    /// payload computer is rebooting.
    pub(crate) fn compute_try_start(&mut self, n: NodeIx) {
        let now = self.now();
        if self.w.nodes[n].ops.rebooting.is_some() {
            return;
        }
        loop {
            let c = &mut self.w.nodes[n].compute;
            let Some(wi) = c.workers.iter().position(|w| w.running.is_none()) else {
                break;
            };
            let Some(task) = c.queue.pop_front() else {
                break;
            };
            let remaining = task.work as u128 * c.ticks_per_unit();
            let speed = c.speed();
            let w = &mut c.workers[wi];
            w.gen += 1;
            let gen = w.gen;
            let attempt = task.attempt;
            let job = task.job;
            let restart = c.restarts.remove(&attempt);
            let w = &mut c.workers[wi];
            w.running = Some(Running {
                task,
                started: now,
                remaining,
                since: now,
            });
            if speed > 0 {
                let d = self.w.nodes[n].compute.ticks_to_dur(remaining);
                self.schedule(
                    now.saturating_add(d),
                    Event::WorkDone {
                        node: n,
                        worker: wi as u8,
                        gen,
                    },
                );
            }
            let kind = if restart {
                RecordKind::WorkRestarted
            } else {
                RecordKind::WorkStarted
            };
            let mut rec = Record::new(kind, Subject::Attempt(attempt));
            rec.actor = Some(self.asset(n));
            rec.observers = vec![self.asset(n)];
            self.log(rec);
            self.local_event(n, LocalEventKind::Started, None, Some(job));
            self.protocol_on_task_started(n, attempt);
            self.loads_changed(n);
            // A worker whose stall is still present makes no progress on the new work: the
            // watchdog runs again from this start.
            self.stall_watch(n);
        }
    }

    /// A worker's completion prediction fired.
    pub(crate) fn on_work_done(&mut self, n: NodeIx, wi: u8, gen: u64) {
        let now = self.now();
        let c = &self.w.nodes[n].compute;
        let Some(w) = c.workers.get(wi as usize) else {
            return self.stale();
        };
        if w.gen != gen {
            return self.stale();
        }
        let Some(r) = w.running.as_ref() else {
            return self.stale();
        };
        debug_assert_eq!(c.remaining_at(r, now), 0, "completion predicted early");
        let r = self.w.nodes[n].compute.workers[wi as usize]
            .running
            .take()
            .expect("checked");
        self.w.nodes[n].compute.workers[wi as usize].gen += 1;
        let mut rec = Record::new(RecordKind::WorkFinished, Subject::Attempt(r.task.attempt));
        rec.actor = Some(self.asset(n));
        rec.sampled = Some(r.started);
        rec.delta = Delta {
            work: r.task.work as i64,
            ..Delta::default()
        };
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.local_event(n, LocalEventKind::Finished, None, Some(r.task.job));
        self.loads_changed(n);
        self.protocol_on_task_done(n, &r.task);
        self.compute_try_start(n);
        if self.w.nodes[n].compute.idle() {
            self.trigger(n, oal_contract::Trigger::WorkerIdle);
        }
        self.advert_dirty.insert(n);
        self.cause = prev;
    }

    /// Sets the compute-scale cell. Running tasks keep their exact progress and get a new
    /// completion prediction; the old one goes stale.
    pub(crate) fn set_compute_scale(&mut self, n: NodeIx, ppm: u32) {
        let now = self.now();
        let c = &mut self.w.nodes[n].compute;
        if c.scale_ppm == ppm {
            return;
        }
        // Settle progress at the old speed.
        let speed = c.speed();
        for w in &mut c.workers {
            if let Some(r) = w.running.as_mut() {
                let done = now.saturating_since(r.since).0.max(0) as u128 * speed;
                r.remaining = r.remaining.saturating_sub(done);
                r.since = now;
            }
        }
        c.scale_ppm = ppm;
        let mut resched = Vec::new();
        let new_speed = c.speed();
        for (i, w) in c.workers.iter_mut().enumerate() {
            if let Some(r) = &w.running {
                w.gen += 1;
                if new_speed > 0 {
                    resched.push((i as u8, w.gen, r.remaining));
                }
            }
        }
        for (wi, gen, remaining) in resched {
            let d = self.w.nodes[n].compute.ticks_to_dur(remaining);
            self.schedule(
                now.saturating_add(d),
                Event::WorkDone {
                    node: n,
                    worker: wi,
                    gen,
                },
            );
        }
        let mut rec = Record::new(RecordKind::ScaleChanged, Subject::None);
        rec.actor = Some(self.asset(n));
        rec.bytes = ppm as u64;
        rec.observers = vec![self.asset(n)];
        self.log(rec);
        self.local_event(n, LocalEventKind::Throttle, None, None);
        self.advert_dirty.insert(n);
        self.change_dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_rational_service() {
        let c = Compute::new(1, ServiceRate::secs_per_job(95));
        assert_eq!(c.service_per_ref(), Dur::secs(95));
        let c = Compute::new(1, ServiceRate { num: 190, den: 3 });
        assert_eq!(c.service_for(3 * REFERENCE_JOB_WORK), Dur::secs(190));
    }

    #[test]
    fn scale_change_preserves_progress() {
        let mut c = Compute::new(1, ServiceRate::secs_per_job(60));
        let task = Task {
            job: JobId(1),
            attempt: AttemptId::default(),
            work: REFERENCE_JOB_WORK,
            queued: Time::ZERO,
        };
        let remaining = task.work as u128 * c.ticks_per_unit();
        c.workers[0].running = Some(Running {
            task,
            started: Time::ZERO,
            remaining,
            since: Time::ZERO,
        });
        // 20 s at full speed leaves 40 s; at half speed that is 80 s.
        let r = c.workers[0].running.as_ref().unwrap();
        let left = c.remaining_at(r, Time::secs(20));
        c.scale_ppm = PPM / 2;
        assert_eq!(c.ticks_to_dur(left), Dur::secs(80));
        c.scale_ppm = 0;
        assert_eq!(c.ticks_to_dur(left), Dur::MAX);
    }
}
