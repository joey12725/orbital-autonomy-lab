//! The `judgment` generator: the controlled stale-advert world of Experiment C
//! (docs/preregistration.md, section 4).
//!
//! One parent gives eight matched cells, the cross of F's advertisement age (2 s or 90 s), F's
//! advertised backlog and F's actual backlog at the focal decision (each empty or three reference
//! service times). Node E owns the focal decision: at `T` it releases the focal job and the
//! competing jobs while both its workers are busy, and can run the job here, offer it to D,
//! offer it to F or defer.
//!
//! # How the advert and the actual state are made
//!
//! Nothing is written into a record or a scheduler. F runs ordinary jobs, decided by the
//! manifest's rule, and F's own adverts carry its state to E over the E-F link.
//!
//! Every node decides with the protocol's 10 ms decision delay, so a job starts one delay after
//! its release (two simultaneous releases start one and two delays after); release times below
//! are offset accordingly.
//!
//! - **Advertised empty**: a 3 s job starts on F at `T - age - 3 s` and finishes at `T - age`.
//!   F's advert of its idle state is sampled then.
//! - **Advertised busy**: two jobs occupy F's two workers, the second starting at `T - age`. The
//!   first runs until `T` (rounded up to the engine's 60 us work quantum, so it ends at `T` or up
//!   to 59 us after), the second for the rest of `6 S`. F's advert sampled at `T - age` shows
//!   both workers busy with a backlog of `6 S` (to within 20 us): a wait of `3 S` per worker,
//!   the same content at both ages.
//! - **Actual empty**: nothing more. At `T` F has a free worker.
//! - **Actual busy**: jobs of `3 S` released at `T + 100 us` occupy every free worker (two when
//!   advertised empty, one when advertised busy), so a job offered to F waits `3 S`.
//!
//! Backlog levels are therefore defined as waits, the time until F could start one more job.
//! With work-conserving service a raw backlog of `3 S` cannot vanish in 2 s; the reverse
//! mismatch ("a stale report may hide newly freed capacity") is the first worker finishing at
//! `T`. Physical consequence, declared in the report: in the advertised-busy cells F's second
//! worker still holds `6 S - 2 age` of work at `T` (356 s at age 2, 180 s at age 90). Both values
//! exceed `cut - T - S`, so that worker can finish no further job inside the cut at either age.
//!
//! No F advert is sampled between `T - age` and `T`: F's state does not change there, adverts are
//! sent only when content changes, and the refresh timer is off. The state changes at `T` and
//! `T + 100 us` are flushed after E's decision round and need the 10 ms link delay to arrive.
//! F's adverts to E after the sampled one are held up by `f_later_advert_delay_s` (120 s), the
//! same private injection in every cell, so E cannot learn F's actual state just by deferring
//! for a moment; acting on F (an offer and its reply) still reveals it.
//!
//! # The alternatives
//!
//! E's two workers are busy until `T + e_wait`; D's until `T + d_wait` (D's advert, sampled at
//! `T - 2 s`, shows it). Running here or at D may or may not finish the focal job inside the
//! cut, but one of them always can ("E has a locally observable feasible alternative"): a
//! keyed coin picks which, and draws that wait from its feasible range.
//! The conformance test `prereg_c.rs` checks all of this on the engine, and the binary
//! `oal-judgment` rejects any parent-cell whose focal record does not show it.
//!
//! # What the age intervention leaves alone
//!
//! Within a parent every cell has the same links, rates, windows, forecasts, nodes, service
//! times, private injections (hidden future disturbances), focal job, competing jobs and values.
//! The cells differ only in F's scenery jobs, which carry no value. See [`Plan`] and the
//! exogenous-digest checks of `prereg_c.rs`.

use crate::families::{exogenous_digests, uniform, ExoDigests, Rejected};
use crate::{Loaded, Manifest};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The generator name in a family manifest.
pub const GENERATOR: &str = "judgment";

/// The strongest rule `R*` this construction is built for: every generated manifest's default
/// policy (so every role but E's focal choice decides by it), and the rule `oal-judgment` runs
/// every continuation with. It must equal the frozen `rstar` of
/// `experiments/program/frozen/rstar.json`; `oal-judgment --rstar` and
/// `oal.program.c_judgment` refuse to run when it does not, rather than disagree silently.
pub const RSTAR: &str = "edf_pull";

/// The engine's work quantum at a 60 s reference service time: one micro-unit of work.
const QUANTUM_US: i64 = 60;

/// Parent asset IDs the three island roles rotate over.
const ISLAND_ASSETS: [u32; 3] = [999, 42, 1];
const GROUND_ASSET: u32 = 0xF000_0000;

/// Job ID blocks. The focal job is 1, so it heads E's queue at `T`.
pub const FOCAL_ID: u64 = 1;
const E_LOAD_ID: u64 = 101;
const D_LOAD_ID: u64 = 201;
const F_SCENERY_ID: u64 = 301;
const F_TOPUP_ID: u64 = 311;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyHead {
    pub version: i64,
    pub name: String,
    pub generator: String,
    pub description: String,
    pub protocol: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub cut_s: i64,
    pub decision_s: i64,
    pub return_window_s: i64,
    pub post_s: i64,
    pub service_s: i64,
    /// Simulated time from a decision to its application, every node and policy.
    pub decision_delay_ms: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cells {
    pub ages_s: [i64; 2],
    pub busy_services: i64,
    pub fresh_accuracy_ppm: i64,
    pub stale_accuracy_ppm: i64,
    /// F's adverts to E after the sampled one (whose per-link ordinal is `f_sample_nth`) arrive
    /// this much later, so E cannot refresh F's state by waiting a moment (0: off).
    #[serde(default)]
    pub f_later_advert_delay_s: i64,
    #[serde(default)]
    pub f_sample_nth: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapacitySpec {
    pub workers: u8,
    pub e_buffer: u8,
    pub d_buffer: u8,
    pub f_buffer: u8,
    pub island_rate: u64,
    pub island_delay_ms: i64,
    pub ground_rate: u64,
    pub result_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Draws {
    pub competing_jobs: [i64; 2],
    pub e_wait_s: [i64; 2],
    pub d_wait_s: [i64; 2],
    /// One of E's two observable alternatives (local, or D) is always feasible: a keyed coin
    /// picks which, and that alternative's wait is drawn from its feasible range instead.
    pub feasible_e_wait_s: [i64; 2],
    pub feasible_d_wait_s: [i64; 2],
    pub transfer_s: [i64; 2],
    pub receipt_loss_ppm: [i64; 2],
    /// Hidden future disturbance: each input transfer of E's released jobs to D or F is held up
    /// by `input_delay_s` with this probability.
    pub input_delay_ppm: [i64; 2],
    pub input_delay_s: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueSpec {
    pub background: u32,
}

/// An Experiment C family manifest (`scenarios/families/prereg-c-judgment.toml`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgmentFamily {
    pub family: FamilyHead,
    pub timeline: Timeline,
    pub cells: Cells,
    pub capacity: CapacitySpec,
    pub draws: Draws,
    pub value: ValueSpec,
    #[serde(skip)]
    pub digest: String,
    #[serde(skip)]
    pub path: Option<PathBuf>,
}

impl JudgmentFamily {
    pub fn parse(text: &str) -> Result<JudgmentFamily, String> {
        let mut f: JudgmentFamily =
            toml::from_str(text).map_err(|e| format!("judgment family: {e}"))?;
        if f.family.version != 1 {
            return Err("[family] needs version = 1".into());
        }
        if f.family.generator != GENERATOR {
            return Err(format!(
                "generator `{}` is not `{GENERATOR}`",
                f.family.generator
            ));
        }
        let t = &f.timeline;
        if t.service_s != 60 {
            // The 60 us work quantum and the exact sample times assume S = 60 s.
            return Err("service_s must be 60".into());
        }
        if !(0..=50).contains(&t.decision_delay_ms) {
            return Err("decision_delay_ms must lie in [0, 50]".into());
        }
        if !(0 < t.decision_s && t.decision_s < t.cut_s) || t.return_window_s <= 0 {
            return Err("need 0 < decision_s < cut_s and a positive return window".into());
        }
        let [young, old] = f.cells.ages_s;
        if !(0 < young && young < old) {
            return Err("ages_s must be two increasing positive ages".into());
        }
        if f.capacity.workers != 2 {
            return Err("the construction needs two workers per node".into());
        }
        for (name, r) in [
            ("competing_jobs", f.draws.competing_jobs),
            ("e_wait_s", f.draws.e_wait_s),
            ("d_wait_s", f.draws.d_wait_s),
            ("feasible_e_wait_s", f.draws.feasible_e_wait_s),
            ("feasible_d_wait_s", f.draws.feasible_d_wait_s),
            ("transfer_s", f.draws.transfer_s),
            ("receipt_loss_ppm", f.draws.receipt_loss_ppm),
            ("input_delay_ppm", f.draws.input_delay_ppm),
        ] {
            if r[0] > r[1] || r[0] < 0 {
                return Err(format!("draws.{name} must be a nonempty nonnegative range"));
            }
        }
        if f.draws.competing_jobs[0] < 1 || f.value.background == 0 {
            return Err("need at least one competing job and a positive value".into());
        }
        let v: toml::Value = toml::from_str(text).map_err(|e| e.to_string())?;
        let canon = serde_json::to_vec(&v).map_err(|e| e.to_string())?;
        f.digest = blake3::hash(&canon).to_hex().to_string();
        Ok(f)
    }

    pub fn from_path(path: &Path) -> Result<JudgmentFamily, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut f = JudgmentFamily::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        f.path = Some(path.to_path_buf());
        Ok(f)
    }

    /// The repository's family.
    pub fn prereg() -> Result<JudgmentFamily, String> {
        JudgmentFamily::from_path(&crate::families::families_dir().join("prereg-c-judgment.toml"))
    }

    /// The eight cells, in canonical order.
    pub fn cells(&self) -> Vec<Cell> {
        let mut v = Vec::new();
        for age_s in self.cells.ages_s {
            for advert_busy in [false, true] {
                for actual_busy in [false, true] {
                    v.push(Cell {
                        age_s,
                        advert_busy,
                        actual_busy,
                    });
                }
            }
        }
        v
    }

    /// Section 4 weight of a cell, ppm: half the mass per age, half per actual load, and the
    /// conditional accuracy of the age's adverts.
    pub fn weight_ppm(&self, c: &Cell) -> i64 {
        let acc = if c.age_s == self.cells.ages_s[0] {
            self.cells.fresh_accuracy_ppm
        } else {
            self.cells.stale_accuracy_ppm
        };
        let p = if c.accurate() { acc } else { 1_000_000 - acc };
        p / 4
    }
}

/// One of the eight matched cells of a parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Cell {
    pub age_s: i64,
    pub advert_busy: bool,
    pub actual_busy: bool,
}

fn level(busy: bool) -> &'static str {
    if busy {
        "busy"
    } else {
        "empty"
    }
}

impl Cell {
    /// `age90-adv_empty-act_busy` and so on.
    pub fn label(&self) -> String {
        format!(
            "age{}-adv_{}-act_{}",
            self.age_s,
            level(self.advert_busy),
            level(self.actual_busy)
        )
    }

    pub fn parse(s: &str) -> Option<Cell> {
        let mut it = s.split('-');
        let age_s = it.next()?.strip_prefix("age")?.parse().ok()?;
        let lv = |x: &str| match x {
            "empty" => Some(false),
            "busy" => Some(true),
            _ => None,
        };
        let advert_busy = lv(it.next()?.strip_prefix("adv_")?)?;
        let actual_busy = lv(it.next()?.strip_prefix("act_")?)?;
        if it.next().is_some() {
            return None;
        }
        Some(Cell {
            age_s,
            advert_busy,
            actual_busy,
        })
    }

    /// The advert tells the truth about the wait at `T`.
    pub fn accurate(&self) -> bool {
        self.advert_busy == self.actual_busy
    }

    /// Stale and misleading: the advert is old and wrong.
    pub fn misleading(&self, fam: &JudgmentFamily) -> bool {
        self.age_s == fam.cells.ages_s[1] && !self.accurate()
    }
}

/// The per-parent draws, identical in all eight cells.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentDraws {
    pub competing_jobs: i64,
    pub e_wait_s: i64,
    pub d_wait_s: i64,
    /// Which alternative is guaranteed feasible: `local` or `D`.
    pub feasible: String,
    pub transfer_s: i64,
    pub receipt_loss_ppm: i64,
    pub input_delay_ppm: i64,
    pub input_delay_s: i64,
    /// Assets of E, D and F, a keyed rotation of the three island assets.
    pub assets: [u32; 3],
}

impl ParentDraws {
    pub fn of(fam: &JudgmentFamily, parent: u64) -> ParentDraws {
        let r = |name: &str, [lo, hi]: [i64; 2]| uniform(parent, name, 0, lo, hi);
        let d = &fam.draws;
        let perm = uniform(parent, "c_roles", 0, 0, 5) as usize;
        const PERMS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let p = PERMS[perm];
        let local = uniform(parent, "c_feasible_alt", 0, 0, 1) == 0;
        ParentDraws {
            competing_jobs: r("c_competing_jobs", d.competing_jobs),
            e_wait_s: r(
                "c_e_wait_s",
                if local {
                    d.feasible_e_wait_s
                } else {
                    d.e_wait_s
                },
            ),
            d_wait_s: r(
                "c_d_wait_s",
                if local {
                    d.d_wait_s
                } else {
                    d.feasible_d_wait_s
                },
            ),
            feasible: if local { "local" } else { "D" }.to_string(),
            transfer_s: r("c_transfer_s", d.transfer_s),
            receipt_loss_ppm: r("c_receipt_loss_ppm", d.receipt_loss_ppm),
            input_delay_ppm: r("c_input_delay_ppm", d.input_delay_ppm),
            input_delay_s: d.input_delay_s,
            assets: [
                ISLAND_ASSETS[p[0]],
                ISLAND_ASSETS[p[1]],
                ISLAND_ASSETS[p[2]],
            ],
        }
    }
}

/// What a generated cell promises, for the run record and the runtime checks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub family: String,
    pub family_digest: String,
    pub parent: u64,
    pub cell: String,
    pub weight_ppm: i64,
    pub draws: ParentDraws,
    pub decision_us: i64,
    pub cut_us: i64,
    pub deadline_us: i64,
    /// When F's advert that E holds at `T` was sampled: `T - age`.
    pub f_sample_us: i64,
    pub focal_job: u64,
    pub focal_value: u32,
    pub background_value: u32,
    /// Jobs that carry value: the focal job and the background jobs.
    pub valued_jobs: Vec<u64>,
    /// F's scenery jobs, which make the advertised and actual states and carry no value.
    pub scenery_jobs: Vec<u64>,
    /// The wait until F could start one more job, at `T - age` (advertised) and at `T`.
    pub f_advert_wait_us: i64,
    pub f_actual_wait_us: i64,
    /// Remaining work on F's second worker at `T`, 0 when it is idle.
    pub f_second_worker_us: i64,
    pub assets: std::collections::BTreeMap<String, u32>,
}

/// One generated cell.
#[derive(Clone, Debug)]
pub struct JudgmentEpisode {
    pub text: String,
    pub manifest: Manifest,
    pub loaded: Loaded,
    pub exo: ExoDigests,
    pub plan: Plan,
}

/// Seconds with microsecond precision as TOML.
fn secs_us(us: i64) -> String {
    format!("{}.{:06}", us / 1_000_000, us % 1_000_000)
}

/// Work in reference jobs, from micro-units, exactly representable as a TOML float.
fn work_of(micro: i64) -> String {
    format!("{}.{:06}", micro / 1_000_000, micro % 1_000_000)
}

struct JobOut {
    holder: &'static str,
    id: u64,
    release_us: i64,
    work_micro: i64,
    value: u32,
}

/// Builds one cell of one parent.
pub fn generate(
    fam: &JudgmentFamily,
    parent: u64,
    cell: Cell,
) -> Result<JudgmentEpisode, Rejected> {
    let reject = |reason: String| Rejected { reason };
    if !fam.cells.ages_s.contains(&cell.age_s) {
        return Err(reject(format!("age {} s is not a cell age", cell.age_s)));
    }
    let d = ParentDraws::of(fam, parent);
    let tl = &fam.timeline;
    let cap = &fam.capacity;
    let s_us = tl.service_s * 1_000_000;
    let t_us = tl.decision_s * 1_000_000;
    let cut_us = tl.cut_s * 1_000_000;
    let deadline_us = cut_us + tl.return_window_s * 1_000_000;
    let horizon_us = deadline_us + tl.post_s * 1_000_000;
    let age_us = cell.age_s * 1_000_000;
    // A job released at r is decided at r and starts at r + delay; a node decides its next open
    // job after the previous decision applies, so two simultaneous releases start at r + delay
    // and r + 2 delay.
    let delay_us = tl.decision_delay_ms * 1000;
    let busy_us = fam.cells.busy_services * s_us;
    // Micro-units of work for a duration at S = 60 s, rounded up to the quantum.
    let micro = |us: i64| (us + QUANTUM_US - 1) / QUANTUM_US;

    // ----- feasibility -------------------------------------------------------------------
    let sample_us = t_us - age_us;
    if sample_us - 3_000_000 - 2 * delay_us <= 0 {
        return Err(reject(
            "the oldest advert would be sampled before t = 0".into(),
        ));
    }
    // The feasible alternative E observes is D's fresh advert: the focal job sent to D at T
    // finishes inside the cut when nothing goes wrong.
    // E observes a feasible alternative: running here after its load, or D's fresh advert.
    let local_ok = t_us + (d.e_wait_s + 1) * 1_000_000 + s_us <= cut_us;
    let d_ok = t_us + (d.transfer_s + d.d_wait_s + 1) * 1_000_000 + s_us <= cut_us;
    if !(local_ok || d_ok) {
        return Err(reject("E has no feasible alternative to F".into()));
    }
    if d.e_wait_s * 1_000_000 + s_us <= 0 || d.d_wait_s <= 0 {
        return Err(reject("E and D must be loaded at T".into()));
    }
    // An advertised-busy history: both jobs are released at `T - age - 2 delay`. The first
    // starts one delay later and runs until `T` (rounded up to the quantum); the second starts at
    // `T - age`, the sample, and runs the rest of `6 S` (plus one delay, so the sampled backlog
    // is `6 S` to within the quantum at every age).
    let first_micro = micro(age_us + delay_us);
    let total_micro = 2 * busy_us / QUANTUM_US + micro(delay_us);
    let second_micro = total_micro - first_micro;
    if second_micro * QUANTUM_US < busy_us + age_us {
        // The second worker must still be busy for 3 S at T, or the actual-busy cell would
        // need a second top-up and the advertised content would not be reachable.
        return Err(reject(format!(
            "an advertised backlog of {} s cannot be sampled {} s before T",
            2 * busy_us / 1_000_000,
            cell.age_s
        )));
    }
    let second_left_us = second_micro * QUANTUM_US - age_us;
    if cell.advert_busy && t_us + second_left_us + s_us <= cut_us {
        return Err(reject(
            "F's second worker could finish a job inside the cut; the cells would differ".into(),
        ));
    }

    // ----- jobs --------------------------------------------------------------------------
    let k = d.competing_jobs;
    let background = k + 4; // competing jobs, E's two loads, D's two loads
    let vb = fam.value.background;
    let vf = u32::try_from(background as u64 * vb as u64 / 3).map_err(|e| reject(e.to_string()))?;
    if (background as u64 * vb as u64) % 3 != 0 {
        return Err(reject(
            "background value must be divisible by 3 for an exact 25% focal share".into(),
        ));
    }
    let mut jobs = vec![JobOut {
        holder: "E",
        id: FOCAL_ID,
        release_us: t_us,
        work_micro: 1_000_000,
        value: vf,
    }];
    for i in 0..k as u64 {
        jobs.push(JobOut {
            holder: "E",
            id: FOCAL_ID + 1 + i,
            release_us: t_us,
            work_micro: 1_000_000,
            value: vb,
        });
    }
    let e_load_micro = micro(s_us + d.e_wait_s * 1_000_000);
    let d_load_micro = micro(2_000_000 + d.d_wait_s * 1_000_000);
    for i in 0..2 {
        jobs.push(JobOut {
            holder: "E",
            id: E_LOAD_ID + i,
            release_us: t_us - s_us - delay_us,
            work_micro: e_load_micro,
            value: vb,
        });
        jobs.push(JobOut {
            holder: "D",
            id: D_LOAD_ID + i,
            release_us: t_us - 2_000_000 - 2 * delay_us,
            work_micro: d_load_micro,
            value: vb,
        });
    }
    let mut scenery = Vec::new();
    let mut f_job = |id: u64, release_us: i64, work_micro: i64, jobs: &mut Vec<JobOut>| {
        scenery.push(id);
        jobs.push(JobOut {
            holder: "F",
            id,
            release_us,
            work_micro,
            value: 0,
        });
    };
    let (advert_wait, second_worker_at_t);
    if cell.advert_busy {
        f_job(
            F_SCENERY_ID,
            sample_us - 2 * delay_us,
            first_micro,
            &mut jobs,
        );
        f_job(
            F_SCENERY_ID + 1,
            sample_us - 2 * delay_us,
            second_micro,
            &mut jobs,
        );
        // The sampled backlog: the first job has run one delay.
        advert_wait = (total_micro * QUANTUM_US - delay_us) / 2;
        second_worker_at_t = second_left_us;
    } else {
        f_job(
            F_SCENERY_ID,
            sample_us - 3_000_000 - delay_us,
            50_000,
            &mut jobs,
        );
        advert_wait = 0;
        second_worker_at_t = 0;
    }
    let topups = match (cell.actual_busy, cell.advert_busy) {
        (false, _) => 0,
        (true, false) => 2,
        (true, true) => 1,
    };
    for i in 0..topups {
        f_job(F_TOPUP_ID + i, t_us + 100, busy_us / QUANTUM_US, &mut jobs);
    }
    // The first top-up starts at T + 100 us + delay. With the advert busy, the second worker
    // may free up first (at age 90 it does, a delay earlier).
    let topup_free = 100 + delay_us + busy_us;
    let actual_wait = match (cell.actual_busy, cell.advert_busy) {
        (false, _) => 0,
        (true, false) => topup_free,
        (true, true) => topup_free.min(second_left_us),
    };
    let second_worker = if cell.actual_busy && !cell.advert_busy {
        busy_us
    } else {
        second_worker_at_t
    };

    // ----- manifest ----------------------------------------------------------------------
    let input_bytes = d.transfer_s as u64 * cap.island_rate;
    let island_delay = secs_us(cap.island_delay_ms * 1000);
    let mut t = String::new();
    let w = &mut t;
    let name = format!("{}/{}/{}", fam.family.name, cell.label(), parent);
    writeln!(
        w,
        "[scenario]\nversion = 1\nname = \"{name}\"\nhorizon_s = {}\n",
        secs_us(horizon_us)
    )
    .expect("write");
    writeln!(
        w,
        "[scenario.treatments]\npower = \"unconstrained\"\nthermal = \"unconstrained\"\n"
    )
    .expect("write");
    // Adverts are sent on change only: no refresh timer.
    writeln!(
        w,
        "[scenario.protocol]\ncontrol_bytes = 64\nadvert_ttl_s = 600\nadvert_refresh_s = 0\nreceipt_timeout_s = 30\nquery_timeout_s = 30\nlease = 2\nresume = true\nretry_margin_s = 30\n"
    )
    .expect("write");
    for (a, b) in [("E", "D"), ("E", "F")] {
        writeln!(
            w,
            "[[scenario.links]]\na = \"{a}\"\nb = \"{b}\"\nrate = {r}\nrate_ba = {r}\ndelay_s = {island_delay}\ncontrol_airtime_s = 0\nwindows = [[0, {h}]]\n",
            r = cap.island_rate,
            h = secs_us(horizon_us)
        )
        .expect("write");
    }
    for n in ["D", "E", "F"] {
        writeln!(
            w,
            "[[scenario.links]]\na = \"{n}\"\nb = \"G\"\nrate = {r}\nrate_ba = {r}\ncontrol_airtime_s = 0\nwindows = [[{c}, {h}]]\n",
            r = cap.ground_rate,
            c = tl.cut_s,
            h = secs_us(horizon_us)
        )
        .expect("write");
    }
    for j in &jobs {
        writeln!(
            w,
            "[[scenario.jobs]]\nholder = \"{}\"\nfirst_id = {}\nrelease_s = {}\ndeadline_s = {}\ninput_bytes = {input_bytes}\nresult_bytes = {}\nwork = {}\nvalue = {}\n",
            j.holder,
            j.id,
            secs_us(j.release_us),
            secs_us(deadline_us),
            cap.result_bytes,
            work_of(j.work_micro),
            j.value
        )
        .expect("write");
    }
    for n in ["D", "E", "F"] {
        writeln!(
            w,
            "[[scenario.forecasts]]\nnode = \"{n}\"\nstation = \"G\"\nopens_s = {}\ncloses_s = {}\nrate = {}\n",
            tl.cut_s,
            secs_us(horizon_us),
            cap.ground_rate
        )
        .expect("write");
    }
    // The hidden future disturbances: delayed input transfers and lost input receipts for E's
    // released jobs. Probabilistic draws, re-keyed by `Engine::reseed_future`.
    let mut inj = String::new();
    if fam.cells.f_later_advert_delay_s > 0 {
        // F's adverts to E are numbered per link from 0 (the initial advert at t = 0). Before T
        // F's state changes twice in every cell (a start and a finish of the short job, or the
        // starts of the two long ones), so the sampled advert is number `f_sample_nth` (2) in
        // every cell; the conformance test and the runtime check confirm it on the engine.
        for nth in fam.cells.f_sample_nth + 1..=crate::split_gen::ADVERT_INJECTIONS {
            writeln!(
                inj,
                "[[scenario.private.injections]]\nsender = \"F\"\nto = \"E\"\nkind = \"advert\"\nnth = {nth}\neffect = \"delay\"\ndelay_s = {}\n",
                fam.cells.f_later_advert_delay_s
            )
            .expect("write");
        }
    }
    if d.input_delay_ppm > 0 && d.input_delay_s > 0 {
        for j in jobs
            .iter()
            .filter(|j| j.holder == "E" && j.release_us == t_us)
        {
            for to in ["D", "F"] {
                for ordinal in 1..=2 {
                    writeln!(
                        inj,
                        "[[scenario.private.injections]]\nsender = \"E\"\nto = \"{to}\"\nkind = \"input\"\njob = {}\nattempt_issuer = \"E\"\nattempt_ordinal = {ordinal}\neffect = \"delay\"\ndelay_s = {}\nprobability_ppm = {}\n",
                        j.id, d.input_delay_s, d.input_delay_ppm
                    )
                    .expect("write");
                }
            }
        }
    }
    if d.receipt_loss_ppm > 0 {
        for j in jobs
            .iter()
            .filter(|j| j.holder == "E" && j.release_us == t_us)
        {
            for sender in ["D", "F"] {
                for ordinal in 1..=2 {
                    writeln!(
                        inj,
                        "[[scenario.private.injections]]\nsender = \"{sender}\"\nto = \"E\"\nkind = \"receipt\"\njob = {}\nattempt_issuer = \"E\"\nattempt_ordinal = {ordinal}\neffect = \"drop\"\nprobability_ppm = {}\n",
                        j.id, d.receipt_loss_ppm
                    )
                    .expect("write");
                }
            }
        }
    }
    writeln!(w, "[scenario.private]\n{inj}").expect("write");
    writeln!(
        w,
        "[scenario.scoring]\ncut_s = [0, {}]\nisland = [\"D\", \"E\", \"F\"]\n",
        tl.cut_s
    )
    .expect("write");
    // The island assets are parent fleet assets (hardware only; the treatments are
    // unconstrained, so it does not bind).
    writeln!(
        w,
        "[population]\nversion = 1\nfleet = \"../experiments/fleet/mixed.toml\"\n"
    )
    .expect("write");
    for (role, asset, buffer) in [
        ("E", d.assets[0], cap.e_buffer),
        ("D", d.assets[1], cap.d_buffer),
        ("F", d.assets[2], cap.f_buffer),
    ] {
        writeln!(
            w,
            "[[population.roles]]\nrole = \"{role}\"\nasset = {asset}\nkind = \"compute\"\nworkers = {}\nseconds_per_job = {}\nbuffer_slots = {buffer}\n",
            cap.workers, tl.service_s
        )
        .expect("write");
    }
    writeln!(
        w,
        "[[population.roles]]\nrole = \"G\"\nasset = {GROUND_ASSET}\nkind = \"ground\"\nterminals = 8\n"
    )
    .expect("write");
    // Every role decides by the frozen R*; the experiment takes over E's focal decision only.
    writeln!(
        w,
        "[fidelity]\nversion = 1\ncontacts = \"scripted\"\nround_ceiling = 4096\ncycle_check_after = 64\n\n[policy]\nversion = 1\ndefault = \"{RSTAR}\"\nfallback = \"defer\"\ndelay_s = {}\ncost_mw = 0\n\n[capture]\nversion = 1\nlevel = \"off\"\n",
        secs_us(delay_us)
    )
    .expect("write");

    let manifest =
        crate::families::manifest_from_text(&t).map_err(|e| reject(format!("manifest: {e}")))?;
    let loaded = manifest
        .resolve()
        .map_err(|e| reject(format!("resolve: {e}")))?;
    let exo = exogenous_digests(&loaded.scenario);
    let mut valued: Vec<u64> = jobs.iter().filter(|j| j.value > 0).map(|j| j.id).collect();
    valued.sort();
    scenery.sort();
    let plan = Plan {
        family: fam.family.name.clone(),
        family_digest: fam.digest.clone(),
        parent,
        cell: cell.label(),
        weight_ppm: fam.weight_ppm(&cell),
        draws: d.clone(),
        decision_us: t_us,
        cut_us,
        deadline_us,
        f_sample_us: sample_us,
        focal_job: FOCAL_ID,
        focal_value: vf,
        background_value: vb,
        valued_jobs: valued,
        scenery_jobs: scenery,
        f_advert_wait_us: advert_wait,
        f_actual_wait_us: actual_wait,
        f_second_worker_us: second_worker,
        assets: [("E", d.assets[0]), ("D", d.assets[1]), ("F", d.assets[2])]
            .into_iter()
            .map(|(r, a)| (r.to_string(), a))
            .collect(),
    };
    Ok(JudgmentEpisode {
        text: t,
        manifest,
        loaded,
        exo,
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fam() -> JudgmentFamily {
        JudgmentFamily::prereg().expect("the repository family parses")
    }

    #[test]
    fn the_cell_weights_are_the_protocol_weights_and_sum_to_one() {
        let f = fam();
        let cells = f.cells();
        assert_eq!(cells.len(), 8);
        let total: i64 = cells.iter().map(|c| f.weight_ppm(c)).sum();
        assert_eq!(total, 1_000_000);
        for c in &cells {
            let w = f.weight_ppm(c);
            let want = match (c.age_s, c.accurate()) {
                (2, true) => 225_000,
                (2, false) => 25_000,
                _ => 125_000,
            };
            assert_eq!(w, want, "{}", c.label());
            assert_eq!(Cell::parse(&c.label()), Some(*c));
        }
    }

    #[test]
    fn every_cell_of_a_parent_shares_the_parent_draws_and_the_valued_jobs() {
        let f = fam();
        for parent in [300_000u64, 300_001, 300_077] {
            let eps: Vec<JudgmentEpisode> = f
                .cells()
                .into_iter()
                .map(|c| generate(&f, parent, c).expect("generates"))
                .collect();
            for e in &eps {
                assert_eq!(e.plan.draws, eps[0].plan.draws);
                assert_eq!(e.plan.valued_jobs, eps[0].plan.valued_jobs);
                assert_eq!(e.plan.focal_value, eps[0].plan.focal_value);
                assert_eq!(e.exo.schedule, eps[0].exo.schedule);
                assert_eq!(e.exo.faults, eps[0].exo.faults);
                assert_eq!(e.exo.capacity, eps[0].exo.capacity);
                // The focal job holds exactly a quarter of the offered value.
                let bg = e.plan.valued_jobs.len() as u64 - 1;
                let total = e.plan.focal_value as u64 + bg * e.plan.background_value as u64;
                assert_eq!(4 * e.plan.focal_value as u64, total);
            }
        }
    }

    #[test]
    fn the_advertised_and_actual_waits_follow_the_cell() {
        let f = fam();
        for c in f.cells() {
            let e = generate(&f, 300_005, c).expect("generates");
            // Three reference service times, to within the decision delay.
            let near = |x: i64, busy: bool| {
                if busy {
                    (x - 180_000_000).abs() <= 20_000
                } else {
                    x == 0
                }
            };
            assert!(
                near(e.plan.f_advert_wait_us, c.advert_busy),
                "{}",
                c.label()
            );
            assert!(
                near(e.plan.f_actual_wait_us, c.actual_busy),
                "{}",
                c.label()
            );
            assert_eq!(e.plan.f_sample_us, 450_000_000 - c.age_s * 1_000_000);
            if c.advert_busy {
                // The second worker is busy past the last useful start at both ages.
                assert!(
                    e.plan.decision_us + e.plan.f_second_worker_us + 60_000_000 > e.plan.cut_us
                );
            }
        }
    }

    #[test]
    fn roles_rotate_over_the_three_island_assets() {
        let f = fam();
        let mut seen = std::collections::BTreeSet::new();
        for p in 300_000u64..300_064 {
            let d = ParentDraws::of(&f, p);
            let mut a = d.assets;
            a.sort();
            assert_eq!(a, [1, 42, 999]);
            seen.insert(d.assets);
        }
        assert_eq!(seen.len(), 6, "all six rotations occur in 64 parents");
    }
}
