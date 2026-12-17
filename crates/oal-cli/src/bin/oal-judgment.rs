//! `oal-judgment`: the native half of Experiment C (protocol OAL-CPU-01, section 4).
//!
//! ```text
//! oal-judgment rows --rstar SPEC --items FILE --salts 0|1,2,3,4 [--rule SPEC]... [--threads N]
//!                   [--family FILE] --out FILE
//! oal-judgment identity --rstar SPEC [--family FILE]
//! oal-judgment manifest --parent P --cell LABEL [--family FILE]
//! ```
//!
//! `--rstar` is the frozen `rstar` spec of `experiments/program/frozen/rstar.json`, passed by the
//! caller without a default. This binary's `R*` is fixed at build time
//! ([`judgment_gen::RSTAR`], `edf_pull`): it runs every continuation, it is every generated
//! manifest's default policy and `R*age` (`edf_pull_age`) is its age extension. A different
//! `--rstar` is refused before anything runs, so a re-selected `R*` can never be paired silently
//! with `edf_pull` continuations and an `edf_pull`-based `R*age`. `identity` prints the binary's
//! `R*`, the `R*age` base and the family digest as JSON (the caller records them in its freeze).
//!
//! `rows` reads `FILE`, one `PARENT CELL` pair per line (`CELL` is a cell label or `all`), and
//! writes one JSON object per parent-cell to `--out`, in input order:
//!
//! - the generator's plan and exogenous digests;
//! - E's focal record at `T`: trigger, menu (with peer roles), the D and F adverts E holds, and
//!   the `oal.obs/2` tensors of the record under the three information treatments `full`,
//!   `no_fresh` and `no_msgs` (`oal_policy::ablation::project`), with record digests;
//! - the focal choice of every `--rule` spec on that record (ablated specs see the projected
//!   record, so an ablated fallback sees the same redacted input as its ranker);
//! - for every valid candidate and every salt, the outcome of the episode run to the end with
//!   that candidate at the focal decision and `R*` (`--rstar`) everywhere else, including the
//!   other requests of the focal barrier. Salt 0 is the parent's own future; salts above 0
//!   re-key the hidden future draws (`Engine::reseed_future`) after the focal barrier.
//!
//! Every episode of a parent starts from the parent seed. A focal decision is the same for every
//! policy, so a policy's episode is the candidate run of its focal choice: the evaluation runs
//! each distinct focal action once per salt and maps every policy onto those runs.
//!
//! A parent-cell whose engine does not show the planned construction (a release-triggered
//! focal decision at `T`, F's advert sampled at `T - age`, D's at `T - 2 s`, a menu with local,
//! D, F and defer) is written with `"rejected"` and the reason, and no outcomes.

use oal_contract::{
    to_json, to_tensors, Action, AssetId, Choice, DecisionKey, DecisionRequest, LocalRecord,
    Policy, Tensors, Time, Trigger,
};
use oal_core::{Boundary, Capture, Engine, JobId, Scenario};
use oal_scenario::judgment_gen::{self, generate, Cell, JudgmentEpisode, JudgmentFamily};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// The continuation policy everywhere except the focal decision: the generator's `R*`, which is
/// also the base `R*age` extends (checked at compile time).
const RSTAR: &str = judgment_gen::RSTAR;
const _: () = assert!(const_str_eq(RSTAR, oal_policy::age::BASE));
const TREATMENTS: [&str; 3] = ["full", "no_fresh", "no_msgs"];

const fn const_str_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Refuses a frozen `R*` other than the one this binary runs.
pub fn check_rstar(frozen: Option<&str>) -> Result<(), String> {
    match frozen {
        None => Err(format!(
            "--rstar is required: pass the frozen `rstar` spec of experiments/program/frozen/rstar.json \
             (this binary runs R* = `{RSTAR}`)"
        )),
        Some(s) if s == RSTAR => Ok(()),
        Some(s) => Err(format!(
            "the frozen R* is `{s}`, but oal-judgment runs R* = `{RSTAR}` (every continuation, the \
             generated manifests' default policy and the base of R*age `{}`); refusing rather than \
             mixing them. Rebuild the C construction for the new R* first",
            oal_policy::age::NAME
        )),
    }
}

fn rstar() -> Box<dyn Policy> {
    oal_policy::by_name(RSTAR).expect("edf_pull is registered")
}

/// The focal barrier: an engine waiting for answers, the focal request and the others.
#[derive(Clone)]
pub struct Focal {
    engine: Engine,
    key: DecisionKey,
    record: LocalRecord,
    others: Vec<DecisionRequest>,
    /// Asset of each peer alias in E's record.
    alias_asset: BTreeMap<u8, AssetId>,
}

fn answer_all(reqs: &[DecisionRequest]) -> Vec<(DecisionKey, Choice)> {
    reqs.iter()
        .map(|r| (r.key, rstar().decide(&r.record)))
        .collect()
}

/// Runs a cell with `R*` until E's release-triggered decision on the focal job.
pub fn drive_to_focal(ep: &JudgmentEpisode) -> Result<Focal, String> {
    let sc: &Scenario = &ep.loaded.scenario;
    let e_asset = AssetId(ep.plan.assets["E"]);
    let mut e = Engine::new(sc, ep.plan.parent, Capture::Off).map_err(|x| x.to_string())?;
    let t = Time(ep.plan.decision_us);
    loop {
        match e.advance().map_err(|x| x.to_string())? {
            Boundary::Terminal => return Err("the episode ended before the focal decision".into()),
            Boundary::Decisions(reqs) => {
                let pos = reqs.iter().position(|r| {
                    r.key.node == e_asset
                        && r.record.now == t
                        && r.record.job.value == ep.plan.focal_value
                });
                if let Some(i) = pos {
                    let r = &reqs[i];
                    let know = e.knowledge(e_asset).ok_or("E has no knowledge")?;
                    let alias_asset = know
                        .peers
                        .iter()
                        .enumerate()
                        .map(|(al, p)| (al as u8, p.asset))
                        .collect();
                    let others = reqs
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, r)| r.clone())
                        .collect();
                    return Ok(Focal {
                        key: r.key,
                        record: r.record.clone(),
                        others,
                        alias_asset,
                        engine: e,
                    });
                }
                if reqs
                    .iter()
                    .any(|r| r.key.node == e_asset && r.record.now >= t)
                {
                    return Err("E decided something else at or after T first".into());
                }
                let out = answer_all(&reqs);
                e.submit(&out).map_err(|x| x.to_string())?;
            }
        }
    }
}

/// The outcome of one continuation.
#[derive(Clone, Debug, PartialEq)]
pub struct ForkOut {
    pub share: f64,
    pub equal_share: f64,
    pub focal_qualifying: bool,
    pub focal_reserve: bool,
    pub focal_executor: Option<u32>,
    pub hard_violations: u64,
    pub digest: String,
}

/// Runs the focal barrier to the end with `candidate` at the focal decision and `R*` elsewhere.
pub fn fork(f: &Focal, candidate: u8, salt: u64, valued: &[u64]) -> Result<ForkOut, String> {
    let mut e = f.engine.clone();
    if salt != 0 {
        e.reseed_future(salt);
    }
    let mut first = vec![(f.key, Choice::pick(candidate))];
    first.extend(answer_all(&f.others));
    e.submit(&first).map_err(|x| x.to_string())?;
    loop {
        match e.advance().map_err(|x| x.to_string())? {
            Boundary::Terminal => break,
            Boundary::Decisions(reqs) => {
                let out = answer_all(&reqs);
                e.submit(&out).map_err(|x| x.to_string())?;
            }
        }
    }
    let s = oal_eval::summarize(&e);
    let q = oal_eval::qualifying_jobs(&e, &s.cohort);
    let label = oal_eval::labels::decision_labels(&e, &s.cohort)
        .into_iter()
        .find(|d| d.node == f.key.node && d.seq == f.key.seq);
    let valued: BTreeSet<JobId> = valued.iter().map(|j| JobId(*j)).collect();
    let got = valued.iter().filter(|j| q.contains(j)).count();
    Ok(ForkOut {
        share: s.split_share,
        equal_share: got as f64 / valued.len().max(1) as f64,
        focal_qualifying: label.as_ref().is_some_and(|d| d.qualifying),
        focal_reserve: label.as_ref().is_some_and(|d| d.executor_crossed_reserve),
        focal_executor: label.as_ref().map(|d| d.executor.0),
        hard_violations: u64::from(e.check_invariants().is_err()),
        digest: s.digest,
    })
}

fn role_of(f: &Focal, plan_assets: &BTreeMap<String, u32>, alias: u8) -> String {
    let a = f.alias_asset.get(&alias).map(|a| a.0);
    plan_assets
        .iter()
        .find(|(_, v)| Some(**v) == a)
        .map(|(k, _)| k.clone())
        .unwrap_or_else(|| format!("alias{alias}"))
}

/// The menu with peer roles: `run_local`, `offer:D`, `offer_dup:F`, `defer`, ...
pub fn menu(f: &Focal, assets: &BTreeMap<String, u32>) -> Vec<String> {
    f.record
        .candidates
        .iter()
        .map(|c| match c.action {
            Action::Offer { peer, duplicate } => format!(
                "{}:{}",
                if duplicate { "offer_dup" } else { "offer" },
                role_of(f, assets, peer.0)
            ),
            Action::Query { peer } => format!("query:{}", role_of(f, assets, peer.0)),
            a => a.name().to_string(),
        })
        .collect()
}

fn advert_json(f: &Focal, assets: &BTreeMap<String, u32>, role: &str) -> Value {
    let Some(p) = f
        .record
        .peers
        .iter()
        .find(|p| role_of(f, assets, p.alias.0) == role)
    else {
        return Value::Null;
    };
    match &p.advert {
        None => json!({"alias": p.alias.0}),
        Some(a) => json!({
            "alias": p.alias.0,
            "sampled_us": a.sampled.0,
            "received_us": a.received.0,
            "workers": a.workers,
            "spare_slots": a.spare_slots,
            "queue": a.queue,
            "reserved": a.reserved,
            "backlog_us": a.backlog.0,
            "service_us": a.service.0,
        }),
    }
}

/// Checks the planned construction on the focal record.
pub fn check(ep: &JudgmentEpisode, f: &Focal) -> Result<(), String> {
    let r = &f.record;
    let p = &ep.plan;
    if r.trigger != Trigger::Release {
        return Err(format!(
            "the focal trigger is {:?}, not a release",
            r.trigger
        ));
    }
    let m = menu(f, &p.assets);
    for want in ["run_local", "offer:D", "offer:F", "defer"] {
        if !m.iter().any(|x| x == want) {
            return Err(format!("the focal menu {m:?} lacks {want}"));
        }
    }
    let sampled = |role: &str| -> Option<i64> {
        advert_json(f, &p.assets, role)
            .get("sampled_us")
            .and_then(Value::as_i64)
    };
    if sampled("F") != Some(p.f_sample_us) {
        return Err(format!(
            "F's advert at E was sampled at {:?} us, not {}",
            sampled("F"),
            p.f_sample_us
        ));
    }
    if sampled("D") != Some(p.decision_us - 2_000_000) {
        return Err(format!(
            "D's advert at E was sampled at {:?} us",
            sampled("D")
        ));
    }
    let fa = advert_json(f, &p.assets, "F");
    let backlog = fa.get("backlog_us").and_then(Value::as_i64).unwrap_or(-1);
    let workers = fa
        .get("workers")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(1);
    if backlog / workers != p.f_advert_wait_us {
        return Err(format!(
            "F advertised a wait of {} us, not {}",
            backlog / workers,
            p.f_advert_wait_us
        ));
    }
    Ok(())
}

fn digest(s: &str) -> String {
    format!("{:016x}", oal_contract::fnv1a64(s.as_bytes()))
}

fn tensors_value(t: &Tensors) -> Value {
    serde_json::to_value(t).expect("tensors serialize")
}

/// The full JSON row of one parent-cell.
pub fn row(
    fam: &JudgmentFamily,
    parent: u64,
    cell: Cell,
    salts: &[u64],
    rules: &[String],
) -> Value {
    let ep = match generate(fam, parent, cell) {
        Ok(ep) => ep,
        Err(r) => {
            return json!({"parent": parent, "cell": cell.label(), "rejected": r.reason});
        }
    };
    let head = json!({
        "parent": parent,
        "cell": cell.label(),
        "weight_ppm": ep.plan.weight_ppm,
        "plan": ep.plan,
        "exo": {
            "schedule": ep.exo.schedule.to_string(),
            "arrivals": ep.exo.arrivals.to_string(),
            "placement": ep.exo.placement.to_string(),
            "faults": ep.exo.faults.to_string(),
            "capacity": ep.exo.capacity.to_string(),
        },
    });
    let mut out = head;
    let f = match drive_to_focal(&ep).and_then(|f| check(&ep, &f).map(|_| f)) {
        Ok(f) => f,
        Err(reason) => {
            out["rejected"] = json!(reason);
            return out;
        }
    };
    let mut tensors = serde_json::Map::new();
    let mut digests = serde_json::Map::new();
    for t in TREATMENTS {
        let rec = oal_policy::ablation::project(&f.record, t).expect("known treatment");
        tensors.insert(t.into(), tensors_value(&to_tensors(&rec)));
        digests.insert(t.into(), json!(digest(&to_json(&rec))));
    }
    let mut choices = serde_json::Map::new();
    for spec in rules {
        let c = oal_policy::by_name(spec).map(|mut p| p.decide(&f.record).candidate);
        choices.insert(
            spec.clone(),
            match c {
                Some(Some(i)) => json!(i),
                Some(None) => json!(-1),
                None => json!(null),
            },
        );
    }
    let valid: Vec<u8> = (0..f.record.candidates.len() as u8).collect();
    let mut outcomes = serde_json::Map::new();
    for c in &valid {
        let mut per = Vec::new();
        for s in salts {
            match fork(&f, *c, *s, &ep.plan.valued_jobs) {
                Ok(o) => per.push(json!({
                    "salt": s,
                    "share": o.share,
                    "equal_share": o.equal_share,
                    "focal_qualifying": o.focal_qualifying,
                    "focal_reserve": o.focal_reserve,
                    "focal_executor": o.focal_executor,
                    "hard_violations": o.hard_violations,
                    "digest": o.digest,
                })),
                Err(x) => per.push(json!({"salt": s, "error": x})),
            }
        }
        outcomes.insert(c.to_string(), Value::Array(per));
    }
    out["focal"] = json!({
        "time_us": f.record.now.0,
        "node": f.key.node.0,
        "seq": f.key.seq,
        "trigger": format!("{:?}", f.record.trigger),
        "value": f.record.job.value,
        "menu": menu(&f, &ep.plan.assets),
        "advert_f": advert_json(&f, &ep.plan.assets, "F"),
        "advert_d": advert_json(&f, &ep.plan.assets, "D"),
        "record_digest": digests,
        "others": f.others.len(),
    });
    out["tensors"] = Value::Object(tensors);
    out["rules"] = Value::Object(choices);
    out["outcomes"] = Value::Object(outcomes);
    out
}

struct Opts {
    items: PathBuf,
    salts: Vec<u64>,
    rules: Vec<String>,
    threads: usize,
    family: PathBuf,
    out: PathBuf,
}

fn default_rules() -> Vec<String> {
    let mut v: Vec<String> = [
        "local_only",
        "static_split",
        "greedy_pull",
        RSTAR,
        "earliest_delivery",
        "resource_aware[soc_guard=0.1,soc_pen=240,temp_guard=5000,temp_pen=240]",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for b in oal_policy::age::GRID_MILLI {
        let base = oal_policy::age::spec_name(b);
        for t in ["", "+no_fresh", "+no_msgs"] {
            v.push(format!("{base}{t}"));
        }
    }
    v
}

fn parse_items(text: &str, fam: &JudgmentFamily) -> Result<Vec<(u64, Cell)>, String> {
    let mut v = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let p: u64 = it
            .next()
            .and_then(|x| x.parse().ok())
            .ok_or_else(|| format!("line {}: no parent", n + 1))?;
        let c = it.next().unwrap_or("all");
        if c == "all" {
            v.extend(fam.cells().into_iter().map(|c| (p, c)));
        } else {
            v.push((
                p,
                Cell::parse(c).ok_or_else(|| format!("line {}: bad cell `{c}`", n + 1))?,
            ));
        }
    }
    Ok(v)
}

fn run_rows(o: Opts) -> Result<(), String> {
    let fam = JudgmentFamily::from_path(&o.family)?;
    let text =
        std::fs::read_to_string(&o.items).map_err(|e| format!("{}: {e}", o.items.display()))?;
    let items = parse_items(&text, &fam)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.threads)
        .build()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    let rows: Vec<Value> = pool.install(|| {
        items
            .par_iter()
            .map(|(p, c)| row(&fam, *p, *c, &o.salts, &o.rules))
            .collect()
    });
    let wall = start.elapsed().as_secs_f64();
    let mut file =
        std::fs::File::create(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let mut runs = 0usize;
    let mut rejected = 0usize;
    for r in &rows {
        if r.get("rejected").is_some() {
            rejected += 1;
        }
        if let Some(m) = r.get("outcomes").and_then(Value::as_object) {
            runs += m
                .values()
                .filter_map(Value::as_array)
                .map(Vec::len)
                .sum::<usize>();
        }
        writeln!(file, "{r}").map_err(|e| e.to_string())?;
    }
    let stats = json!({
        "rstar": RSTAR,
        "rows": rows.len(),
        "rejected": rejected,
        "episode_runs": runs,
        "wall_s": wall,
        "threads": o.threads,
        "family_digest": fam.digest,
        "salts": o.salts,
    });
    eprintln!("{stats}");
    let mut sp = o.out.clone().into_os_string();
    sp.push(".stats.json");
    std::fs::write(PathBuf::from(sp), format!("{stats}\n")).map_err(|e| e.to_string())?;
    Ok(())
}

fn usage() -> String {
    "usage: oal-judgment rows --rstar SPEC --items FILE --salts 0|1,2,3,4 [--rule SPEC]... \
     [--threads N] [--family FILE] --out FILE\n       oal-judgment identity --rstar SPEC \
     [--family FILE]\n       oal-judgment manifest --parent P --cell LABEL [--family FILE]"
        .into()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = real_main(&args) {
        eprintln!("oal-judgment: {e}");
        std::process::exit(2);
    }
}

fn real_main(args: &[String]) -> Result<(), String> {
    let cmd = args.first().ok_or_else(usage)?;
    let mut family = oal_scenario::families::families_dir().join("prereg-c-judgment.toml");
    let mut items = None;
    let mut salts = vec![0u64];
    let mut rules = Vec::new();
    let mut threads = 1usize;
    let mut out = None;
    let mut parent = None;
    let mut cell = None;
    let mut frozen_rstar = None;
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--items" => items = Some(PathBuf::from(val()?)),
            "--salts" => {
                salts = val()?
                    .split(',')
                    .map(|s| s.trim().parse().map_err(|_| format!("bad salt `{s}`")))
                    .collect::<Result<_, _>>()?
            }
            "--rule" => rules.push(val()?),
            "--threads" => threads = val()?.parse().map_err(|_| "bad --threads")?,
            "--family" => family = PathBuf::from(val()?),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--parent" => parent = Some(val()?.parse::<u64>().map_err(|_| "bad --parent")?),
            "--cell" => cell = Some(val()?),
            "--rstar" => frozen_rstar = Some(val()?),
            x => return Err(format!("unknown argument `{x}`\n{}", usage())),
        }
    }
    match cmd.as_str() {
        "rows" => {
            check_rstar(frozen_rstar.as_deref())?;
            if rules.is_empty() {
                rules = default_rules();
            }
            for r in &rules {
                if oal_policy::by_name(r).is_none() {
                    return Err(format!("unknown rule spec `{r}`"));
                }
            }
            run_rows(Opts {
                items: items.ok_or("rows needs --items")?,
                salts,
                rules,
                threads: threads.max(1),
                family,
                out: out.ok_or("rows needs --out")?,
            })
        }
        "identity" => {
            check_rstar(frozen_rstar.as_deref())?;
            let fam = JudgmentFamily::from_path(&family)?;
            println!(
                "{}",
                json!({
                    "binary": "oal-judgment",
                    "rstar": RSTAR,
                    "rstar_age_base": oal_policy::age::BASE,
                    "rstar_age_grid": oal_policy::age::GRID_MILLI
                        .iter()
                        .map(|b| oal_policy::age::spec_name(*b))
                        .collect::<Vec<_>>(),
                    "family_digest": fam.digest,
                    "family_path": family.display().to_string(),
                })
            );
            Ok(())
        }
        "manifest" => {
            let fam = JudgmentFamily::from_path(&family)?;
            let c = Cell::parse(&cell.ok_or("manifest needs --cell")?).ok_or("bad --cell")?;
            let ep = generate(&fam, parent.ok_or("manifest needs --parent")?, c)
                .map_err(|r| r.reason)?;
            print!("{}", ep.text);
            Ok(())
        }
        _ => Err(usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_frozen_rstar_other_than_the_binarys_is_refused_before_anything_runs() {
        assert_eq!(RSTAR, oal_policy::age::BASE);
        assert!(check_rstar(Some(RSTAR)).is_ok());
        let e = check_rstar(Some("earliest_delivery")).unwrap_err();
        assert!(
            e.contains("earliest_delivery") && e.contains("edf_pull"),
            "{e}"
        );
        assert!(check_rstar(None)
            .unwrap_err()
            .contains("--rstar is required"));
        // `rows` refuses before it reads its (nonexistent) items file or writes anything.
        let out = std::env::temp_dir().join("oal-judgment-never-written.jsonl");
        for rstar in [None, Some("earliest_delivery")] {
            let mut a = args(&["rows", "--items", "/nonexistent/items", "--out"]);
            a.push(out.display().to_string());
            if let Some(r) = rstar {
                a.extend(args(&["--rstar", r]));
            }
            let e = real_main(&a).unwrap_err();
            assert!(e.contains("--rstar") || e.contains("refusing"), "{e}");
            assert!(!out.exists());
        }
        let e = real_main(&args(&["identity", "--rstar", "greedy_pull"])).unwrap_err();
        assert!(e.contains("refusing"), "{e}");
    }

    #[test]
    fn the_generated_manifest_decides_by_the_binarys_rstar() {
        let fam = JudgmentFamily::prereg().unwrap();
        let ep = generate(&fam, 300_003, fam.cells()[0]).unwrap();
        assert!(
            ep.text.contains(&format!("default = \"{RSTAR}\"")),
            "{}",
            ep.text
        );
    }

    /// Direct execution of one candidate, without the focal barrier's cloned engine: a fresh
    /// engine from the parent seed, `R*` at every request, the candidate at the focal request
    /// (found by its key) and the hidden future re-keyed at the focal barrier.
    fn direct(ep: &JudgmentEpisode, key: DecisionKey, candidate: u8, salt: u64) -> Engine {
        let mut e = Engine::new(&ep.loaded.scenario, ep.plan.parent, Capture::Off).unwrap();
        let mut seen = 0;
        loop {
            match e.advance().unwrap() {
                Boundary::Terminal => {
                    assert_eq!(seen, 1, "the focal request appears exactly once");
                    return e;
                }
                Boundary::Decisions(reqs) => {
                    if reqs.iter().any(|r| r.key == key) {
                        seen += 1;
                        if salt != 0 {
                            e.reseed_future(salt);
                        }
                    }
                    let out: Vec<(DecisionKey, Choice)> = reqs
                        .iter()
                        .map(|r| {
                            if r.key == key {
                                (r.key, Choice::pick(candidate))
                            } else {
                                (r.key, rstar().decide(&r.record))
                            }
                        })
                        .collect();
                    e.submit(&out).unwrap();
                }
            }
        }
    }

    /// Ruling D: a native candidate fork equals direct execution of the same candidate in the
    /// applied focal action, the whole continuation (the run digest chains every record) and
    /// every scored field, for every candidate, the parent's own future and a re-keyed one, in
    /// cells of both ages and both advertised loads.
    #[test]
    fn native_candidate_forks_equal_direct_execution() {
        use oal_core::ledger::{Outcome, RecordKind, Subject};
        let fam = JudgmentFamily::prereg().unwrap();
        let cells = fam.cells();
        let picks = [cells[0], cells[cells.len() - 1], cells[2], cells[5]];
        for cell in picks {
            let ep = generate(&fam, 300_005, cell).unwrap();
            let f = drive_to_focal(&ep).unwrap();
            check(&ep, &f).unwrap();
            let menu = f.record.candidates.len() as u8;
            assert!(menu >= 4, "{}", cell.label());
            for c in 0..menu {
                for salt in [0u64, 3] {
                    let forked = fork(&f, c, salt, &ep.plan.valued_jobs).unwrap();
                    let e = direct(&ep, f.key, c, salt);
                    // The applied focal action is the requested candidate.
                    let want = f.record.candidates[c as usize].action;
                    let applied: Vec<Outcome> = e
                        .ledger()
                        .records()
                        .iter()
                        .filter(|r| {
                            r.kind == RecordKind::DecisionApplied
                                && r.actor == Some(f.key.node)
                                && matches!(r.subject, Subject::Decision { seq, .. } if seq == f.key.seq)
                        })
                        .map(|r| r.outcome)
                        .collect();
                    assert_eq!(
                        applied,
                        vec![Outcome::Applied(want)],
                        "{} c{c}",
                        cell.label()
                    );
                    // Scoring of the direct run, field by field.
                    let s = oal_eval::summarize(&e);
                    let q = oal_eval::qualifying_jobs(&e, &s.cohort);
                    let label = oal_eval::labels::decision_labels(&e, &s.cohort)
                        .into_iter()
                        .find(|d| d.node == f.key.node && d.seq == f.key.seq);
                    let valued: BTreeSet<JobId> =
                        ep.plan.valued_jobs.iter().map(|j| JobId(*j)).collect();
                    let got = valued.iter().filter(|j| q.contains(j)).count();
                    let d = ForkOut {
                        share: s.split_share,
                        equal_share: got as f64 / valued.len().max(1) as f64,
                        focal_qualifying: label.as_ref().is_some_and(|d| d.qualifying),
                        focal_reserve: label.as_ref().is_some_and(|d| d.executor_crossed_reserve),
                        focal_executor: label.as_ref().map(|d| d.executor.0),
                        hard_violations: u64::from(e.check_invariants().is_err()),
                        digest: s.digest,
                    };
                    assert_eq!(forked, d, "{} candidate {c} salt {salt}", cell.label());
                }
            }
        }
    }

    #[test]
    fn a_cell_reaches_its_focal_decision_and_every_candidate_finishes() {
        let fam = JudgmentFamily::prereg().unwrap();
        let rules = default_rules();
        for c in fam.cells() {
            let r = row(&fam, 300_003, c, &[0], &rules);
            assert!(
                r.get("rejected").is_none(),
                "{}: {}",
                c.label(),
                r["rejected"]
            );
            let outs = r["outcomes"].as_object().unwrap();
            assert!(outs.len() >= 4);
            for v in outs.values() {
                assert!(v[0].get("error").is_none(), "{v}");
                assert_eq!(v[0]["hard_violations"], 0);
            }
        }
    }
}
