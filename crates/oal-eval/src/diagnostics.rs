//! Split diagnostics of `docs/network-split.md`, "How to score it".
//!
//! [`diagnose`] reads a finished engine (ledger, credits, byte counters, scenario) and what
//! [`run_observed`] saw in the decision records while driving it. Paired quantities (split share
//! minus the matched no-transfer and static shares, on-time share relative to the uncut run)
//! need several runs of one scenario and are formed by [`Paired`].
//!
//! Resource extremes come from the local records exposed at decisions, so they are sampled at
//! decision instants, not continuously. Under an unconstrained treatment nothing is sensed and
//! they are reported as zero with `resources_sensed = false`.

use crate::summarize;
use oal_contract::{AssetId, Policy, Time, PPM};
use oal_core::{
    AttemptId, Boundary, Engine, EngineError, JobId, NodeInfo, NodeKind, Outcome, RecordKind,
    Subject,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// What the decision records showed during one run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observed {
    /// Lowest state-of-charge margin above reserve seen in any record, ppm.
    pub min_reserve_margin_ppm: Option<i64>,
    /// Highest heat-store temperature seen in any record, mK.
    pub peak_temp_mk: Option<i32>,
    /// Decision records seen.
    pub records: u64,
}

impl Observed {
    fn see(&mut self, r: &oal_contract::LocalRecord) {
        self.records += 1;
        if let Some(soc) = r.own.soc_ppm {
            let m = soc as i64 - r.own.reserve_ppm as i64;
            self.min_reserve_margin_ppm = Some(self.min_reserve_margin_ppm.map_or(m, |x| x.min(m)));
        }
        if let Some(t) = r.own.temp_mk {
            self.peak_temp_mk = Some(self.peak_temp_mk.map_or(t, |x| x.max(t)));
        }
    }
}

/// Runs an episode to its end with one policy per node, made on the node's first request, and
/// records resource extremes from every exposed record. Same decisions and digest as
/// [`Engine::run`] with the same factory.
pub fn run_observed<F>(e: &mut Engine, mut factory: F) -> Result<Observed, EngineError>
where
    F: FnMut(&NodeInfo) -> Box<dyn Policy>,
{
    let mut obs = Observed::default();
    let mut policies: BTreeMap<AssetId, Box<dyn Policy>> = BTreeMap::new();
    loop {
        match e.advance()? {
            Boundary::Terminal => return Ok(obs),
            Boundary::Decisions(reqs) => {
                let mut out = Vec::with_capacity(reqs.len());
                for r in &reqs {
                    obs.see(&r.record);
                    let info = e
                        .node_info(r.key.node)
                        .ok_or(EngineError::UnknownKey(r.key))?;
                    let p = policies.entry(r.key.node).or_insert_with(|| factory(&info));
                    out.push((r.key, p.decide(&r.record)));
                }
                e.submit(&out)?;
            }
        }
    }
}

/// Every diagnostic of one finished episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Diagnostics {
    /// Value of the cohort J (the offered value).
    pub offered_value: u64,
    pub cohort_jobs: usize,
    /// Value of qualifying results: computed on the island during the cut, on time at ground.
    pub split_value: u64,
    pub split_share: f64,
    /// Value of J accepted on time, wherever and whenever computed.
    pub on_time_value: u64,
    pub on_time_share: f64,
    /// The funnel of [`crate::Summary`]: finished inside the cut, staged by the cut end,
    /// staged by the deadline, accepted (the split value), and accepted but staged only after
    /// the cut end.
    pub value_finished: u64,
    pub value_staged: u64,
    pub value_staged_by_deadline: u64,
    pub value_accepted: u64,
    pub value_accepted_staged_after_cut: u64,
    /// Island completions from J during the cut, by role.
    pub finished_by_role: BTreeMap<String, usize>,
    /// First ground credit at or after the cut end, seconds after it.
    pub time_to_first_receipt_s: Option<f64>,
    /// Time from the cut end until 90% of the value outstanding at the cut end is credited
    /// (on time or late); `None` when it never is (a nonrecovery).
    pub time_to_90pct_s: Option<f64>,
    /// Value of J with no credit at the horizon, on time or late.
    pub unrecovered_value: u64,
    pub duplicate_compute_s: f64,
    /// First completions of a job never credited on time.
    pub expired_compute_s: f64,
    /// Duplicates plus expired work.
    pub wasted_compute_s: f64,
    /// Bytes already sent of transfers whose partial progress was thrown away, so that any
    /// later send starts again from the first byte: transfers interrupted without resume, and
    /// partly sent messages withdrawn from their link (`withdrawn_partial_bytes`).
    pub discarded_partial_bytes: u64,
    /// The part of `discarded_partial_bytes` from partly sent messages withdrawn from their
    /// link, for example a result moved to a different next hop (`MsgWithdrawn`).
    pub withdrawn_partial_bytes: u64,
    /// Bytes of messages lost in transit.
    pub lost_bytes: u64,
    pub control_bytes: u64,
    pub bulk_bytes: u64,
    pub control_bytes_per_useful_result: Option<f64>,
    pub duplicate_receipts: u64,
    /// True when any record sensed battery or heat.
    pub resources_sensed: bool,
    /// Lowest state-of-charge margin above reserve seen at decisions, ppm; zero when unsensed.
    pub min_reserve_margin_ppm: i64,
    /// Highest heat-store temperature seen at decisions, mK; zero when unsensed.
    pub peak_temp_mk: i32,
    /// Island node-seconds spent below nominal compute speed, for any cause: the sum of the
    /// power-latch, thermal and other spans below (`reserve_s`, `thermal_throttle_s`,
    /// `derate_s`) where they do not overlap.
    pub throttle_s: f64,
    pub decisions: u64,
    pub fallbacks: u64,
    pub fallback_rate: f64,
    pub stale_choices: u64,
    pub abstained: u64,
    pub timed_out: u64,
    /// Invariant failures, a broken ledger chain and storage overflow on satellites.
    pub hard_violations: u64,
    /// Bytes above capacity at external relays (logged, not dropped, by the kernel).
    pub relay_overflow_bytes: u64,
    /// Credited results for jobs outside J, on time.
    pub other_on_time: usize,
    /// Island payload sheds at the battery reserve (reserve crossings).
    pub reserve_crossings: u64,
    /// Island entries into thermal throttling.
    pub thermal_throttles: u64,
    /// Island node-seconds thermally throttled, to the end of the run. Unlike `throttle_s`
    /// this excludes derating faults.
    pub thermal_throttle_s: f64,
    /// Island node-seconds at an energy reserve: a power latch holds the payload off (payload
    /// shed, bus safe, or discharge cap at level 1 or 2), counted once per node however many
    /// latches hold, to the end of the run. Thermal throttling and faults are not included.
    #[serde(default)]
    pub reserve_s: f64,
    /// Island node-seconds below nominal compute speed with no power latch and no thermal
    /// latch (throttle or trip) holding: derating faults and operating modes.
    #[serde(default)]
    pub derate_s: f64,
    /// Island entries into bus safe (the bus reserve), counted apart from `reserve_crossings`.
    #[serde(default)]
    pub bus_safe_entries: u64,
}

fn secs(d: oal_contract::Dur) -> f64 {
    d.0 as f64 / 1e6
}

/// Record kinds read by [`diagnose`] and [`crate::summarize`] (in addition to
/// [`oal_core::KERNEL_KINDS`], which every filtered retention keeps). Setting
/// [`diagnostic_retention`] before running skips storing transport, decision and timer records
/// that neither the scorer nor the invariant checks read, without changing any digest or score.
pub const DIAGNOSTIC_KINDS: &[RecordKind] = &[
    RecordKind::JobReleased,
    RecordKind::InputCommitted,
    RecordKind::CustodyReleased,
    RecordKind::WorkStarted,
    RecordKind::WorkFinished,
    RecordKind::ResultStaged,
    RecordKind::ResultForwarded,
    RecordKind::ResultRetransmitted,
    RecordKind::ResultReceived,
    RecordKind::MsgWithdrawn,
    RecordKind::TxInterrupted,
    RecordKind::MsgLost,
    RecordKind::ScaleChanged,
    RecordKind::StorageOverflow,
    RecordKind::PayloadShed,
    RecordKind::PayloadRestored,
    RecordKind::BusSafeEntered,
    RecordKind::BusSafeCleared,
    RecordKind::DischargeCapped,
    RecordKind::ThermalThrottled,
    RecordKind::ThermalRecovered,
    RecordKind::ThermalTripped,
    RecordKind::ThermalTripCleared,
];

/// A [`oal_core::Retention`] keeping only [`DIAGNOSTIC_KINDS`] (plus kernel kinds).
pub fn diagnostic_retention() -> oal_core::Retention {
    static R: std::sync::OnceLock<oal_core::Retention> = std::sync::OnceLock::new();
    R.get_or_init(|| oal_core::Retention::Kinds(DIAGNOSTIC_KINDS.iter().copied().collect()))
        .clone()
}

/// Every diagnostic of a finished episode.
pub fn diagnose(e: &Engine, obs: &Observed) -> Diagnostics {
    let base = summarize(e);
    let sc = e.scenario();
    let s = &sc.scoring;
    let island: BTreeSet<AssetId> = s.island.iter().copied().collect();
    let ledger = e.ledger();

    // The cohort, as `summarize` freezes it.
    let cohort: BTreeMap<JobId, u64> = base
        .cohort
        .iter()
        .filter_map(|j| sc.job(*j).map(|spec| (*j, spec.value as u64)))
        .collect();
    let credits: BTreeMap<JobId, &oal_core::Credit> = e.credits().map(|c| (c.job, c)).collect();

    // Recovery: credits of J over time.
    let credited_before_cut: u64 = cohort
        .iter()
        .filter(|(j, _)| credits.get(*j).is_some_and(|c| c.at < s.cut_end))
        .map(|(_, v)| *v)
        .sum();
    let outstanding = base.cohort_value.saturating_sub(credited_before_cut);
    let mut after: Vec<(Time, u64)> = cohort
        .iter()
        .filter_map(|(j, v)| {
            credits
                .get(j)
                .filter(|c| c.at >= s.cut_end)
                .map(|c| (c.at, *v))
        })
        .collect();
    after.sort();
    let target = (outstanding as u128 * 9).div_ceil(10) as u64;
    let time_to_90pct_s = if outstanding == 0 {
        Some(0.0)
    } else {
        let mut acc = 0u64;
        after.iter().find_map(|(t, v)| {
            acc += v;
            (acc >= target).then(|| secs(t.saturating_since(s.cut_end)))
        })
    };
    let unrecovered_value: u64 = cohort
        .iter()
        .filter(|(j, _)| !credits.contains_key(*j))
        .map(|(_, v)| *v)
        .sum();

    // Waste.
    let mut started: BTreeMap<AttemptId, Time> = BTreeMap::new();
    for r in ledger.of_kind(RecordKind::WorkStarted) {
        if let Subject::Attempt(a) = r.subject {
            started.insert(a, r.time);
        }
    }
    let mut per_job: BTreeMap<JobId, usize> = BTreeMap::new();
    let (mut dup, mut expired) = (0f64, 0f64);
    for r in ledger.of_kind(RecordKind::WorkFinished) {
        let Subject::Attempt(a) = r.subject else {
            continue;
        };
        let d = started
            .get(&a)
            .map_or(0.0, |t0| secs(r.time.saturating_since(*t0)));
        let k = per_job.entry(a.job).or_default();
        *k += 1;
        if *k > 1 {
            dup += d;
        } else if !credits.get(&a.job).is_some_and(|c| c.on_time) {
            expired += d;
        }
    }
    let withdrawn_partial_bytes: u64 = ledger
        .of_kind(RecordKind::MsgWithdrawn)
        .map(|r| r.bytes)
        .sum();
    let discarded_partial_bytes: u64 = ledger
        .of_kind(RecordKind::TxInterrupted)
        .filter(|r| r.outcome == Outcome::Restarted)
        .map(|r| r.bytes)
        .sum::<u64>()
        + withdrawn_partial_bytes;
    let lost_bytes: u64 = ledger.of_kind(RecordKind::MsgLost).map(|r| r.bytes).sum();

    // Throttle time: island node-seconds below nominal speed, from scale changes.
    let mut scale: BTreeMap<AssetId, (u32, Time)> = BTreeMap::new();
    let mut throttle = 0f64;
    let end = e.now().max(sc.horizon);
    for r in ledger.of_kind(RecordKind::ScaleChanged) {
        let Some(a) = r.actor.filter(|a| island.contains(a)) else {
            continue;
        };
        let (ppm, since) = scale.get(&a).copied().unwrap_or((PPM, Time::ZERO));
        if ppm < PPM {
            throttle += secs(r.time.saturating_since(since));
        }
        scale.insert(a, (r.bytes.min(u32::MAX as u64) as u32, r.time));
    }
    for (ppm, since) in scale.values() {
        if *ppm < PPM {
            throttle += secs(end.saturating_since(*since));
        }
    }

    // Hard violations.
    let kind_of: BTreeMap<AssetId, NodeKind> = sc.nodes.iter().map(|n| (n.asset, n.kind)).collect();
    let mut hard = u64::from(e.check_invariants().is_err()) + u64::from(!ledger.verify());
    let mut relay_overflow = 0u64;
    for r in ledger.of_kind(RecordKind::StorageOverflow) {
        match r.actor {
            Some(a) if a.is_external() => relay_overflow = relay_overflow.max(r.bytes),
            Some(a) if kind_of.get(&a) != Some(&NodeKind::Ground) => hard += 1,
            _ => {}
        }
    }

    // Reserve crossings and thermal throttling on the island.
    let on_island = |r: &&oal_core::ledger::Record| r.actor.is_some_and(|a| island.contains(&a));
    let reserve_crossings = ledger
        .of_kind(RecordKind::PayloadShed)
        .filter(on_island)
        .count() as u64;
    let mut hot_since: BTreeMap<AssetId, Time> = BTreeMap::new();
    let (mut thermal_throttles, mut thermal_throttle_s) = (0u64, 0f64);
    let mut heat: Vec<&oal_core::ledger::Record> = ledger
        .of_kind(RecordKind::ThermalThrottled)
        .chain(ledger.of_kind(RecordKind::ThermalRecovered))
        .filter(on_island)
        .collect();
    heat.sort_by_key(|r| r.seq);
    for r in heat {
        let a = r.actor.expect("island actor");
        if r.kind == RecordKind::ThermalThrottled {
            thermal_throttles += 1;
            hot_since.entry(a).or_insert(r.time);
        } else if let Some(t0) = hot_since.remove(&a) {
            thermal_throttle_s += secs(r.time.saturating_since(t0));
        }
    }
    for t0 in hot_since.values() {
        thermal_throttle_s += secs(end.saturating_since(*t0));
    }

    // Time at reserve and other derating, per island node, from the latch and scale records.
    let (reserve_s, derate_s) = split_derating(ledger, &island, end);
    let bus_safe_entries = ledger
        .of_kind(RecordKind::BusSafeEntered)
        .filter(on_island)
        .count() as u64;

    let st = e.stats();
    let on_time_value = base.value_on_time;
    let other_on_time = credits
        .values()
        .filter(|c| c.on_time && !cohort.contains_key(&c.job))
        .count();
    let sensed = obs.min_reserve_margin_ppm.is_some() || obs.peak_temp_mk.is_some();
    Diagnostics {
        offered_value: base.cohort_value,
        cohort_jobs: base.cohort_jobs,
        split_value: base.split_value,
        split_share: base.split_share,
        on_time_value,
        on_time_share: if base.cohort_value == 0 {
            0.0
        } else {
            on_time_value as f64 / base.cohort_value as f64
        },
        value_finished: base.value_finished,
        value_staged: base.value_staged,
        value_staged_by_deadline: base.value_staged_by_deadline,
        value_accepted: base.value_accepted,
        value_accepted_staged_after_cut: base.value_accepted_staged_after_cut,
        finished_by_role: base.finished_by_role,
        time_to_first_receipt_s: base.time_to_first_receipt_s,
        time_to_90pct_s,
        unrecovered_value,
        duplicate_compute_s: dup,
        expired_compute_s: expired,
        wasted_compute_s: dup + expired,
        discarded_partial_bytes,
        withdrawn_partial_bytes,
        lost_bytes,
        control_bytes: base.control_bytes,
        bulk_bytes: base.bulk_bytes,
        control_bytes_per_useful_result: base.control_bytes_per_useful_result,
        duplicate_receipts: base.duplicate_receipts,
        resources_sensed: sensed,
        min_reserve_margin_ppm: obs.min_reserve_margin_ppm.unwrap_or(0),
        peak_temp_mk: obs.peak_temp_mk.unwrap_or(0),
        throttle_s: throttle,
        decisions: st.decisions,
        fallbacks: st.fallbacks,
        fallback_rate: if st.decisions == 0 {
            0.0
        } else {
            st.fallbacks as f64 / st.decisions as f64
        },
        stale_choices: st.stale_choices,
        abstained: st.abstained,
        timed_out: st.timed_out,
        hard_violations: hard,
        relay_overflow_bytes: relay_overflow,
        other_on_time,
        reserve_crossings,
        thermal_throttles,
        thermal_throttle_s,
        reserve_s,
        derate_s,
        bus_safe_entries,
    }
}

/// The state of one node that the derating split follows.
#[derive(Clone, Copy)]
struct Derating {
    since: Time,
    scale: u32,
    shed: bool,
    bus_safe: bool,
    cap: bool,
    hot: bool,
    tripped: bool,
}

/// Island node-seconds at an energy reserve (any power latch holding the payload off) and
/// below nominal speed with no power or thermal latch holding, to `end`.
fn split_derating(ledger: &oal_core::Ledger, island: &BTreeSet<AssetId>, end: Time) -> (f64, f64) {
    let mut recs: Vec<&oal_core::ledger::Record> = [
        RecordKind::ScaleChanged,
        RecordKind::PayloadShed,
        RecordKind::PayloadRestored,
        RecordKind::BusSafeEntered,
        RecordKind::BusSafeCleared,
        RecordKind::DischargeCapped,
        RecordKind::ThermalThrottled,
        RecordKind::ThermalRecovered,
        RecordKind::ThermalTripped,
        RecordKind::ThermalTripCleared,
    ]
    .into_iter()
    .flat_map(|k| ledger.of_kind(k))
    .filter(|r| r.actor.is_some_and(|a| island.contains(&a)))
    .collect();
    recs.sort_by_key(|r| r.seq);
    let mut state: BTreeMap<AssetId, Derating> = BTreeMap::new();
    let (mut reserve, mut derate) = (0f64, 0f64);
    let mut close = |d: &Derating, to: Time| {
        let dt = secs(to.saturating_since(d.since));
        if d.shed || d.bus_safe || d.cap {
            reserve += dt;
        } else if d.scale < PPM && !d.hot && !d.tripped {
            derate += dt;
        }
    };
    for r in recs {
        let a = r.actor.expect("island actor");
        let d = state.entry(a).or_insert(Derating {
            since: Time::ZERO,
            scale: PPM,
            shed: false,
            bus_safe: false,
            cap: false,
            hot: false,
            tripped: false,
        });
        close(d, r.time);
        d.since = r.time;
        match r.kind {
            RecordKind::ScaleChanged => d.scale = r.bytes.min(u32::MAX as u64) as u32,
            RecordKind::PayloadShed => d.shed = true,
            RecordKind::PayloadRestored => d.shed = false,
            RecordKind::BusSafeEntered => d.bus_safe = true,
            RecordKind::BusSafeCleared => d.bus_safe = false,
            RecordKind::DischargeCapped => d.cap = r.bytes >= 1,
            RecordKind::ThermalThrottled => d.hot = true,
            RecordKind::ThermalRecovered => d.hot = false,
            RecordKind::ThermalTripped => d.tripped = true,
            RecordKind::ThermalTripCleared => d.tripped = false,
            _ => {}
        }
    }
    for d in state.values() {
        close(d, end);
    }
    (reserve, derate)
}

/// Paired comparisons of one scenario across policies and against its uncut twin.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Paired {
    /// Split share minus the matched local-only share, percentage points.
    pub split_minus_local_pp: Option<f64>,
    /// Split share minus the matched static-allocation share, percentage points.
    pub split_minus_static_pp: Option<f64>,
    /// On-time share of the same policy on the uncut twin.
    pub uncut_on_time_share: Option<f64>,
    /// On-time share relative to the uncut twin; `None` when the uncut run scores zero.
    pub on_time_vs_uncut: Option<f64>,
}

impl Paired {
    pub fn new(
        d: &Diagnostics,
        local_only: Option<&Diagnostics>,
        static_split: Option<&Diagnostics>,
        uncut: Option<&Diagnostics>,
    ) -> Paired {
        let pp = |o: Option<&Diagnostics>| o.map(|o| 100.0 * (d.split_share - o.split_share));
        Paired {
            split_minus_local_pp: pp(local_only),
            split_minus_static_pp: pp(static_split),
            uncut_on_time_share: uncut.map(|u| u.on_time_share),
            on_time_vs_uncut: uncut
                .filter(|u| u.on_time_share > 0.0)
                .map(|u| d.on_time_share / u.on_time_share),
        }
    }
}
