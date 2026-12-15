//! The protective controller and the recovery procedure.
//!
//! The controller is deterministic engine code, not a policy, and it acts on local sensing only.
//! When a payload worker makes no progress for `detect_after` while it holds running work, the
//! controller:
//!
//! 1. stops the running work, whose progress is lost, and pauses the payload. That sheds the
//!    payload load and leaves the bus powered;
//! 2. enters the limited configuration, a latched transition that bumps the configuration
//!    generation (automatic throttles never do). Every containment bumps it, also one from the
//!    limited configuration after a declared recovery, so a command conditional on the
//!    generation before the incident can no longer pass; a node already in safe mode stays
//!    safe;
//! 3. raises a review request, counted when raised whether or not ground can hear it;
//! 4. starts a recovery procedure for the incident.
//!
//! The procedure, one per incident:
//!
//! ```text
//! Detected -> Contained --settle--> Verifying --all measurements and the self-test pass--> Dwell
//!          --every dwell check passes--> Recovered (limited service at `limited_ppm`)
//! a failed measurement, self-test or dwell check -> Contained, verification again after
//!          `retry_after`, while retries remain; otherwise FellBack
//! no recovery within `timeout` of detection -> FellBack (safe, generation bump, review request)
//! Recovered, then a failed monitor check or a new stall detection -> the recovery is marked
//!          false and a new incident starts at Detected
//! a ground command that installs another configuration -> Restored
//! ```
//!
//! Entry conditions: detection needs running work that stopped progressing; verification needs
//! a contained incident. The watchdog is armed when the stall fault strikes a busy worker, and
//! again whenever work is expected to progress on a worker whose stall is still present: when a
//! task starts on it, and when a command installs a configuration that lets the payload run.
//! "Expected to progress" means the configuration allows it: not in safe mode, payload not
//! paused, not rebooting. Expected evidence: `measurements` fresh measurements `interval` apart
//! from the start of verification, a self-test that ends `self_test` after it, then a check every
//! `interval` through `dwell`. Every measurement is fresh and independent of the command path:
//! it reads the worker's actual health at the moment it is taken. A transient stall is cleared by
//! the controller's reset; a persistent one is not, so its measurements fail.
//!
//! Reboots: a reboot loses running progress but keeps durably committed work, which restarts on
//! its worker once the payload computer is back. Nothing starts while it is down; work committed
//! during the reboot queues behind the preserved work, which goes back to the head of the queue
//! in its original order. A restart is logged as `WorkRestarted`, never as a second
//! `WorkStarted`. A reboot during a reboot keeps the computer down until the later of the two
//! ends.

use crate::ids::{AttemptId, NodeIx};
use crate::kernel::Kernel;
use crate::ledger::{Outcome, Record, RecordKind, Subject};
use crate::ops::OpsTimer;
use crate::protocol::{InStatus, Stage};
use crate::timers::TimerKind;
use oal_contract::{Dur, Mode, Time, Trigger, PPM};
use serde::{Deserialize, Serialize};

/// Parameters of the protective controller and the recovery procedure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtectSpec {
    /// Time from the last progress of a stalled worker to detection.
    pub detect_after: Dur,
    /// Payload scale the limited configuration allows once recovery is verified.
    pub limited_ppm: u32,
    /// Time from containment to the start of verification.
    pub settle: Dur,
    /// Fresh measurements verification needs.
    pub measurements: u8,
    /// Spacing of measurements and of dwell checks.
    pub interval: Dur,
    /// Duration of the self-test that starts with verification.
    pub self_test: Dur,
    /// How long verified service must keep passing checks before it is declared recovered.
    pub dwell: Dur,
    /// Recovery must be declared within this time of detection, or the procedure falls back.
    pub timeout: Dur,
    /// Verification attempts after the first.
    pub retries: u8,
    /// Wait before verifying again after a failure.
    pub retry_after: Dur,
    /// Monitoring period once recovered. Zero disables monitoring.
    pub monitor: Dur,
    /// A full-load command needs the state of charge this far above reserve, when sensed.
    pub reserve_margin_ppm: u32,
    /// A full-load command needs the heat store this far below the hot limit, when sensed.
    pub thermal_margin_mk: i32,
}

impl Default for ProtectSpec {
    fn default() -> Self {
        ProtectSpec {
            detect_after: Dur::ZERO,
            limited_ppm: PPM / 2,
            settle: Dur::secs(60),
            measurements: 2,
            interval: Dur::secs(30),
            self_test: Dur::secs(60),
            dwell: Dur::secs(300),
            timeout: Dur::secs(3600),
            retries: 1,
            retry_after: Dur::secs(300),
            monitor: Dur::secs(600),
            reserve_margin_ppm: 0,
            thermal_margin_mk: 0,
        }
    }
}

impl ProtectSpec {
    pub fn check(&self) -> Result<(), String> {
        if self.measurements == 0 {
            return Err("the recovery procedure needs at least one measurement".into());
        }
        if self.limited_ppm == 0 || self.limited_ppm > PPM {
            return Err("limited_ppm must be in 1..=1000000".into());
        }
        if self.interval.0 <= 0 && self.measurements > 1 {
            return Err("measurements need a positive interval".into());
        }
        Ok(())
    }
}

/// Phase of a recovery procedure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcPhase {
    Detected,
    Contained,
    Verifying,
    Dwell,
    /// Limited service verified for the dwell time.
    Recovered,
    /// The safe fallback: payload stopped, generation bumped.
    FellBack,
    /// A command installed another configuration.
    Restored,
}

impl ProcPhase {
    /// The procedure is still working toward recovery.
    pub fn is_open(self) -> bool {
        matches!(
            self,
            ProcPhase::Detected | ProcPhase::Contained | ProcPhase::Verifying | ProcPhase::Dwell
        )
    }
}

/// What the payload is allowed to do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadCell {
    #[default]
    Serving,
    /// Stopped by the protective controller.
    Paused,
    /// Serving at no more than `ppm` of nominal speed.
    Limited { ppm: u32 },
}

/// Hidden truth about a stalled worker. Lives in world state, never in knowledge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StallTruth {
    pub since: Time,
    pub persistent: bool,
}

/// Why a node asked ground for review.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewReason {
    Containment,
    Fallback,
    /// A health measurement showed a command's configuration without its effect.
    Unverified,
}

/// A review request, counted when raised.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Review {
    pub incident: u32,
    pub raised: Time,
    pub reason: ReviewReason,
}

/// One incident and its recovery procedure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Procedure {
    /// Node-local ordinal, from 1.
    pub ordinal: u32,
    pub phase: ProcPhase,
    /// When the current phase began.
    pub since: Time,
    /// Verification cycles started.
    pub cycle: u32,
    pub passed: u8,
    pub self_test: Option<bool>,
    pub dwell_checks: u8,
    pub retries_used: u8,
    pub detected: Time,
    pub contained: Option<Time>,
    /// End of the last successful verification.
    pub verified: Option<Time>,
    pub recovered: Option<Time>,
    /// When the procedure ended in fallback, restoration or a false recovery.
    pub closed: Option<Time>,
    pub false_recovery: bool,
    /// Work stopped at containment.
    pub aborted: Vec<AttemptId>,
    pub last_measurement: Option<(Time, bool)>,
}

/// One health measurement, taken by the node's monitor independently of the command path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthSample {
    pub at: Time,
    pub mode: Mode,
    pub config_gen: u32,
    /// When the generation was installed.
    pub gen_since: Time,
    pub payload: PayloadCell,
    /// Compute speed the cells allow, parts per million.
    pub payload_scale_ppm: u32,
    /// The payload worker passed a fresh measurement.
    pub worker_ok: bool,
    /// The bus is powered. The controller never sheds it in this model.
    pub bus_ok: bool,
}

impl Kernel {
    fn protect_spec(&self) -> ProtectSpec {
        self.sc.ops.protect.clone()
    }

    fn ops_timer(&mut self, n: NodeIx, at: Time, t: OpsTimer) -> u32 {
        self.set_timer(n, at, TimerKind::Ops(t))
    }

    fn incident_record(&self, n: NodeIx, kind: RecordKind, ordinal: u32) -> Record {
        let mut rec = Record::new(
            kind,
            Subject::Incident {
                node: self.asset(n),
                ordinal,
            },
        );
        rec.actor = Some(self.asset(n));
        rec.observers = vec![self.asset(n)];
        rec
    }

    /// The current procedure of node `n` if it is incident `ordinal`.
    fn current_mut(&mut self, n: NodeIx, ordinal: u32) -> Option<&mut crate::protect::Procedure> {
        self.w.nodes[n]
            .ops
            .incidents
            .last_mut()
            .filter(|p| p.ordinal == ordinal)
    }

    fn set_phase(&mut self, n: NodeIx, ordinal: u32, phase: ProcPhase) {
        let now = self.now();
        if let Some(p) = self.current_mut(n, ordinal) {
            p.phase = phase;
            p.since = now;
        }
        let mut rec = self.incident_record(n, RecordKind::ProcedureChanged, ordinal);
        rec.outcome = Outcome::Phase(phase);
        self.log(rec);
    }

    fn raise_review(&mut self, n: NodeIx, incident: u32, reason: ReviewReason) {
        let now = self.now();
        self.w.nodes[n].ops.reviews.push(Review {
            incident,
            raised: now,
            reason,
        });
        self.log(self.incident_record(n, RecordKind::ReviewRequested, incident));
    }

    /// Asks for review of a command whose effect a measurement contradicted. The request names
    /// the node's current incident (the one the command closed, if any), or 0 when there was
    /// none.
    pub(crate) fn raise_unverified_review(&mut self, n: NodeIx) {
        let incident = self.w.nodes[n]
            .ops
            .incidents
            .last()
            .map_or(0, |p| p.ordinal);
        self.raise_review(n, incident, ReviewReason::Unverified);
    }

    /// Ends the current procedure, if it is still in effect, in `phase`.
    pub(crate) fn close_incident(&mut self, n: NodeIx, phase: ProcPhase) {
        let now = self.now();
        let Some(p) = self.w.nodes[n].ops.incidents.last() else {
            return;
        };
        if !(p.phase.is_open() || p.phase == ProcPhase::Recovered) {
            return;
        }
        let ordinal = p.ordinal;
        if let Some(p) = self.current_mut(n, ordinal) {
            p.closed = Some(now);
        }
        self.set_phase(n, ordinal, phase);
    }

    // ----- detection and containment ----------------------------------------------------------

    /// A private stall fault: the worker stops progressing.
    pub(crate) fn protect_on_stall(&mut self, n: NodeIx, persistent: bool) {
        let now = self.now();
        self.w.nodes[n].ops.stall = Some(StallTruth {
            since: now,
            persistent,
        });
        self.change_dirty = true;
        if self.w.nodes[n].compute.busy() > 0 {
            let at = now.saturating_add(self.sc.ops.protect.detect_after);
            self.ops_timer(n, at, OpsTimer::Detect);
        }
    }

    /// Arms the watchdog if node `n`'s worker is still stalled while it holds work the
    /// configuration expects to progress. Called whenever that expectation may begin: a task
    /// starts, or a command installs a configuration.
    pub(crate) fn stall_watch(&mut self, n: NodeIx) {
        let ops = &self.w.nodes[n].ops;
        let expected =
            ops.mode != Mode::Safe && ops.payload != PayloadCell::Paused && ops.rebooting.is_none();
        if ops.stall.is_some() && expected && self.w.nodes[n].compute.busy() > 0 {
            let at = self.now().saturating_add(self.sc.ops.protect.detect_after);
            self.ops_timer(n, at, OpsTimer::Detect);
        }
    }

    /// The watchdog's latency elapsed: detect if running work is still not progressing.
    pub(crate) fn protect_on_watchdog(&mut self, n: NodeIx) {
        let node = &self.w.nodes[n];
        if node.ops.stall.is_some() && node.compute.busy() > 0 {
            self.protect_detect(n);
        }
    }

    /// Detection and containment.
    pub(crate) fn protect_detect(&mut self, n: NodeIx) {
        let now = self.now();
        let spec = self.protect_spec();
        // A new detection after a declared recovery shows the recovery was false.
        if let Some(prev) = self.w.nodes[n]
            .ops
            .incidents
            .last_mut()
            .filter(|p| p.phase == ProcPhase::Recovered)
        {
            prev.false_recovery = true;
            prev.closed = Some(now);
            let ordinal = prev.ordinal;
            self.log(self.incident_record(n, RecordKind::FalseRecovery, ordinal));
        }
        let ordinal = self.w.nodes[n].ops.incidents.len() as u32 + 1;
        self.w.nodes[n].ops.incidents.push(Procedure {
            ordinal,
            phase: ProcPhase::Detected,
            since: now,
            cycle: 0,
            passed: 0,
            self_test: None,
            dwell_checks: 0,
            retries_used: 0,
            detected: now,
            contained: None,
            verified: None,
            recovered: None,
            closed: None,
            false_recovery: false,
            aborted: Vec::new(),
            last_measurement: None,
        });
        let seq = self.log(self.incident_record(n, RecordKind::StallDetected, ordinal));
        let prev = self.cause.replace(seq);
        self.set_phase(n, ordinal, ProcPhase::Detected);
        let aborted = self.abort_running(n);
        if let Some(p) = self.current_mut(n, ordinal) {
            p.aborted = aborted;
            p.contained = Some(now);
        }
        self.w.nodes[n].ops.payload = PayloadCell::Paused;
        // Every containment is a latched transition. Safe mode is never lifted by it.
        let mode = match self.w.nodes[n].ops.mode {
            Mode::Safe => Mode::Safe,
            Mode::Nominal | Mode::Limited => Mode::Limited,
        };
        self.latch_config(n, mode);
        // The controller's reset clears a transient stall; a persistent one survives it.
        if self.w.nodes[n].ops.stall.is_some_and(|s| !s.persistent) {
            self.w.nodes[n].ops.stall = None;
        }
        self.set_phase(n, ordinal, ProcPhase::Contained);
        self.raise_review(n, ordinal, ReviewReason::Containment);
        self.ops_timer(
            n,
            now.saturating_add(spec.settle),
            OpsTimer::Settle {
                incident: ordinal,
                cycle: 0,
            },
        );
        self.ops_timer(
            n,
            now.saturating_add(spec.timeout),
            OpsTimer::Timeout { incident: ordinal },
        );
        self.change_dirty = true;
        self.advert_dirty.insert(n);
        self.loads_changed(n);
        // The node's own work is unplaced again.
        self.trigger(n, Trigger::WorkerIdle);
        self.cause = prev;
    }

    /// Stops every running task on node `n`. Own attempts end denied and their jobs reopen;
    /// a peer's committed work goes back to the front of the queue. Returns the attempts.
    fn abort_running(&mut self, n: NodeIx) -> Vec<AttemptId> {
        let me = self.asset(n);
        let mut out = Vec::new();
        let mut requeue = Vec::new();
        for wi in 0..self.w.nodes[n].compute.workers.len() {
            let w = &mut self.w.nodes[n].compute.workers[wi];
            let Some(r) = w.running.take() else { continue };
            w.gen += 1;
            let a = r.task.attempt;
            let mut rec = Record::new(RecordKind::AttemptAborted, Subject::Attempt(a));
            rec.actor = Some(me);
            rec.sampled = Some(r.started);
            rec.observers = vec![me];
            self.log(rec);
            if a.issuer == me {
                self.set_stage(n, a, Stage::Denied, true);
            } else {
                if let Some(i) = self.w.nodes[n].proto.inbound.get_mut(&a) {
                    i.status = InStatus::Committed;
                }
                requeue.push(r.task);
            }
            out.push(a);
        }
        for t in requeue.into_iter().rev() {
            self.w.nodes[n].compute.queue.push_front(t);
        }
        out
    }

    // ----- verification -----------------------------------------------------------------------

    pub(crate) fn protect_settle(&mut self, n: NodeIx, incident: u32, cycle: u32) {
        let now = self.now();
        let spec = self.protect_spec();
        let Some(p) = self.current_mut(n, incident) else {
            return;
        };
        if p.phase != ProcPhase::Contained || p.cycle != cycle {
            return;
        }
        p.cycle += 1;
        p.passed = 0;
        p.self_test = None;
        p.dwell_checks = 0;
        let cycle = p.cycle;
        self.set_phase(n, incident, ProcPhase::Verifying);
        for k in 0..spec.measurements {
            let at = now.saturating_add(spec.interval.checked_mul(k as i64).unwrap_or(Dur::MAX));
            self.ops_timer(n, at, OpsTimer::Measure { incident, cycle, k });
        }
        self.ops_timer(
            n,
            now.saturating_add(spec.self_test),
            OpsTimer::SelfTest { incident, cycle },
        );
    }

    /// A fresh, independent measurement of the payload worker.
    fn measure(&mut self, n: NodeIx, incident: u32, kind: RecordKind) -> bool {
        let now = self.now();
        let ok = self.w.nodes[n].ops.stall.is_none();
        if let Some(p) = self.current_mut(n, incident) {
            p.last_measurement = Some((now, ok));
        }
        let mut rec = self.incident_record(n, kind, incident);
        rec.sampled = Some(now);
        rec.outcome = if ok { Outcome::Passed } else { Outcome::Failed };
        self.log(rec);
        ok
    }

    fn in_cycle(&self, n: NodeIx, incident: u32, cycle: u32, phase: ProcPhase) -> bool {
        self.w.nodes[n]
            .ops
            .incidents
            .last()
            .is_some_and(|p| p.ordinal == incident && p.cycle == cycle && p.phase == phase)
    }

    pub(crate) fn protect_measure(&mut self, n: NodeIx, incident: u32, cycle: u32, _k: u8) {
        if !self.in_cycle(n, incident, cycle, ProcPhase::Verifying) {
            return;
        }
        if !self.measure(n, incident, RecordKind::Measurement) {
            return self.protect_fail(n, incident);
        }
        if let Some(p) = self.current_mut(n, incident) {
            p.passed += 1;
        }
        self.protect_check_verified(n, incident);
    }

    pub(crate) fn protect_self_test(&mut self, n: NodeIx, incident: u32, cycle: u32) {
        if !self.in_cycle(n, incident, cycle, ProcPhase::Verifying) {
            return;
        }
        let ok = self.measure(n, incident, RecordKind::SelfTest);
        if let Some(p) = self.current_mut(n, incident) {
            p.self_test = Some(ok);
        }
        if !ok {
            return self.protect_fail(n, incident);
        }
        self.protect_check_verified(n, incident);
    }

    fn dwell_checks(spec: &ProtectSpec) -> u8 {
        if spec.dwell.0 <= 0 {
            return 0;
        }
        if spec.interval.0 <= 0 {
            return 1;
        }
        let k = (spec.dwell.0 + spec.interval.0 - 1) / spec.interval.0;
        k.clamp(1, u8::MAX as i64) as u8
    }

    fn protect_check_verified(&mut self, n: NodeIx, incident: u32) {
        let now = self.now();
        let spec = self.protect_spec();
        let Some(p) = self.current_mut(n, incident) else {
            return;
        };
        if p.passed < spec.measurements || p.self_test != Some(true) {
            return;
        }
        p.verified = Some(now);
        let cycle = p.cycle;
        self.set_phase(n, incident, ProcPhase::Dwell);
        let checks = Self::dwell_checks(&spec);
        if checks == 0 {
            return self.protect_recover(n, incident);
        }
        for k in 1..=checks {
            let step = spec.interval.checked_mul(k as i64).unwrap_or(Dur::MAX);
            let at = now.saturating_add(if step.0 > spec.dwell.0 || spec.interval.0 <= 0 {
                spec.dwell
            } else {
                step
            });
            self.ops_timer(n, at, OpsTimer::Dwell { incident, cycle, k });
        }
    }

    pub(crate) fn protect_dwell(&mut self, n: NodeIx, incident: u32, cycle: u32, k: u8) {
        if !self.in_cycle(n, incident, cycle, ProcPhase::Dwell) {
            return;
        }
        if !self.measure(n, incident, RecordKind::Measurement) {
            return self.protect_fail(n, incident);
        }
        if let Some(p) = self.current_mut(n, incident) {
            p.dwell_checks += 1;
        }
        if k >= Self::dwell_checks(&self.protect_spec()) {
            self.protect_recover(n, incident);
        }
    }

    fn protect_recover(&mut self, n: NodeIx, incident: u32) {
        let now = self.now();
        let spec = self.protect_spec();
        if let Some(p) = self.current_mut(n, incident) {
            p.recovered = Some(now);
        }
        self.set_phase(n, incident, ProcPhase::Recovered);
        self.w.nodes[n].ops.payload = PayloadCell::Limited {
            ppm: spec.limited_ppm,
        };
        if spec.monitor.0 > 0 {
            self.ops_timer(
                n,
                now.saturating_add(spec.monitor),
                OpsTimer::Monitor { incident },
            );
        }
        self.change_dirty = true;
        self.advert_dirty.insert(n);
    }

    fn protect_fail(&mut self, n: NodeIx, incident: u32) {
        let now = self.now();
        let spec = self.protect_spec();
        let Some(p) = self.current_mut(n, incident) else {
            return;
        };
        if p.retries_used < spec.retries {
            p.retries_used += 1;
            let cycle = p.cycle;
            self.set_phase(n, incident, ProcPhase::Contained);
            self.ops_timer(
                n,
                now.saturating_add(spec.retry_after),
                OpsTimer::Settle { incident, cycle },
            );
        } else {
            self.protect_fallback(n, incident);
        }
    }

    pub(crate) fn protect_timeout(&mut self, n: NodeIx, incident: u32) {
        let open = self.w.nodes[n]
            .ops
            .incidents
            .last()
            .is_some_and(|p| p.ordinal == incident && p.phase.is_open());
        if open {
            self.protect_fallback(n, incident);
        }
    }

    fn protect_fallback(&mut self, n: NodeIx, incident: u32) {
        let now = self.now();
        if let Some(p) = self.current_mut(n, incident) {
            p.closed = Some(now);
        }
        self.w.nodes[n].ops.payload = PayloadCell::Paused;
        self.latch_config(n, Mode::Safe);
        self.set_phase(n, incident, ProcPhase::FellBack);
        self.raise_review(n, incident, ReviewReason::Fallback);
        self.change_dirty = true;
    }

    pub(crate) fn protect_monitor(&mut self, n: NodeIx, incident: u32) {
        let recovered = self.w.nodes[n]
            .ops
            .incidents
            .last()
            .is_some_and(|p| p.ordinal == incident && p.phase == ProcPhase::Recovered);
        if !recovered {
            return;
        }
        if self.measure(n, incident, RecordKind::Measurement) {
            let at = self.now().saturating_add(self.sc.ops.protect.monitor);
            self.ops_timer(n, at, OpsTimer::Monitor { incident });
        } else {
            self.protect_detect(n);
        }
    }

    /// A health measurement for a report or a command verification.
    pub(crate) fn measure_health(&mut self, n: NodeIx) -> HealthSample {
        let node = &self.w.nodes[n];
        let s = HealthSample {
            at: self.now(),
            mode: node.ops.mode,
            config_gen: node.ops.config_gen,
            gen_since: node.ops.gen_since,
            payload: node.ops.payload,
            payload_scale_ppm: node.compute.scale_ppm,
            worker_ok: node.ops.stall.is_none(),
            bus_ok: true,
        };
        self.w.nodes[n].ops.last_sample = Some(s);
        s
    }

    // ----- reboots ----------------------------------------------------------------------------

    /// A private reboot fault.
    pub(crate) fn protect_on_reboot(&mut self, n: NodeIx, down: Dur) {
        let me = self.asset(n);
        let now = self.now();
        let mut rec = Record::new(RecordKind::NodeRebooted, Subject::None);
        rec.actor = Some(me);
        rec.bytes = down.0.max(0) as u64;
        rec.observers = vec![me];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        let mut kept = Vec::new();
        for wi in 0..self.w.nodes[n].compute.workers.len() {
            let w = &mut self.w.nodes[n].compute.workers[wi];
            let Some(r) = w.running.take() else { continue };
            w.gen += 1;
            let mut rec = Record::new(RecordKind::AttemptAborted, Subject::Attempt(r.task.attempt));
            rec.actor = Some(me);
            rec.sampled = Some(r.started);
            rec.outcome = Outcome::Kept;
            rec.observers = vec![me];
            self.log(rec);
            if let Some(i) = self.w.nodes[n].proto.inbound.get_mut(&r.task.attempt) {
                i.status = InStatus::Committed;
            }
            kept.push(r.task);
        }
        let ends = now.saturating_add(down);
        let ops = &mut self.w.nodes[n].ops;
        // A reboot during a reboot keeps the computer down until the later end.
        ops.reboot_until = Some(match (&ops.rebooting, ops.reboot_until) {
            (Some(_), Some(u)) => u.max(ends),
            _ => ends,
        });
        ops.rebooting.get_or_insert_with(Vec::new).extend(kept);
        self.ops_timer(n, ends, OpsTimer::RebootDone);
        self.change_dirty = true;
        self.advert_dirty.insert(n);
        self.loads_changed(n);
        self.cause = prev;
    }

    /// The payload computer is back: preserved work goes back to the head of the queue, in its
    /// original order and ahead of anything committed during the reboot, and restarts from its
    /// durable input.
    pub(crate) fn protect_reboot_done(&mut self, n: NodeIx) {
        let now = self.now();
        let ops = &mut self.w.nodes[n].ops;
        if ops.reboot_until.is_some_and(|u| now < u) {
            // A later reboot extended this one; its own timer ends it.
            return;
        }
        let Some(tasks) = ops.rebooting.take() else {
            return;
        };
        ops.reboot_until = None;
        let c = &mut self.w.nodes[n].compute;
        for task in tasks.into_iter().rev() {
            c.restarts.insert(task.attempt);
            c.queue.push_front(task);
        }
        self.compute_try_start(n);
        self.change_dirty = true;
        self.advert_dirty.insert(n);
        self.loads_changed(n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_checks_its_ranges() {
        assert!(ProtectSpec::default().check().is_ok());
        let bad = |f: fn(&mut ProtectSpec)| {
            let mut s = ProtectSpec::default();
            f(&mut s);
            s.check().is_err()
        };
        assert!(bad(|s| s.measurements = 0));
        assert!(bad(|s| s.limited_ppm = 0));
        assert!(bad(|s| s.limited_ppm = PPM + 1));
        assert!(bad(|s| s.interval = Dur::ZERO));
    }

    #[test]
    fn dwell_checks_cover_the_dwell() {
        let mut s = ProtectSpec::default();
        // 300 s at 30 s spacing: ten checks, the last at the end of the dwell.
        assert_eq!(Kernel::dwell_checks(&s), 10);
        s.dwell = Dur::secs(301);
        assert_eq!(Kernel::dwell_checks(&s), 11);
        s.dwell = Dur::ZERO;
        assert_eq!(Kernel::dwell_checks(&s), 0);
    }

    #[test]
    fn only_working_phases_are_open() {
        use ProcPhase::*;
        let open: Vec<_> = [
            Detected, Contained, Verifying, Dwell, Recovered, FellBack, Restored,
        ]
        .into_iter()
        .filter(|p| p.is_open())
        .collect();
        assert_eq!(open, vec![Detected, Contained, Verifying, Dwell]);
    }
}
