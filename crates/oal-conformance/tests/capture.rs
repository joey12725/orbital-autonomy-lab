//! Capture cannot change a run, proven four ways, and the `oal.trace/1` export round-trips.
//!
//! 1. The sink receives `&Record` and returns nothing, and no subsystem can read the capture
//!    level (`sink_is_passive_and_subsystems_cannot_see_the_capture_level`).
//! 2. `oal-core` depends on nothing under `views/` and on no rendering crate
//!    (`core_has_no_view_or_rendering_dependency`).
//! 3. The digest is equal at capture none, summary (records) and full
//!    (`digest_is_equal_at_every_capture_level`).
//! 4. Folding one node's own stream from the exported trace rebuilds the canonical bytes of
//!    every record that node's policy received (`perspective_fold_rebuilds_every_record`).

use oal_conformance::{split24, split24_path, split24_with};
use oal_core::{Capture, Engine, Record, RecordKind, Scenario, Sink};
use oal_eval::trace::{self, fold_node, Recorder, Trace, TraceMeta, WindowRequest};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const POLICIES: [&str; 3] = ["local_only", "static_split", "greedy_pull"];

fn repo() -> PathBuf {
    oal_scenario::scenarios_dir()
        .parent()
        .expect("scenarios/ has a parent")
        .to_path_buf()
}

fn tmp(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Runs a scenario with one rule policy, recording at `capture` (no sink for `Off`).
fn record(sc: &Scenario, seed: u64, policy: &str, capture: Capture) -> (Engine, Option<Trace>) {
    let mut e = Engine::new(sc, seed, Capture::Off).expect("valid scenario");
    let rec = (capture != Capture::Off).then(|| Recorder::attach(&mut e, capture).unwrap());
    e.run(|_| oal_policy::by_name(policy).expect("known policy"))
        .expect("run completes");
    let t = rec.map(|r| r.finish(&e, &TraceMeta::default()).unwrap());
    (e, t)
}

#[test]
fn export_then_verify_round_trips() {
    let sc = split24_with(30, 95, 600);
    let (e, t) = record(&sc, 7, "greedy_pull", Capture::Full);
    let t = t.unwrap();
    assert_eq!(t.events.len(), e.ledger().len());
    assert_eq!(t.events, e.ledger().records());
    assert_eq!(t.header.chain_head, e.digest().to_string());
    assert_eq!(t.header.label, "simulated");
    assert_eq!(t.decisions.len() as u64, e.stats().decisions);
    assert!(!t.observations.is_empty());
    assert!(t.topology.is_some());

    let dir = tmp("roundtrip");
    t.write_dir(&dir).unwrap();
    let back = Trace::read_dir(&dir).unwrap();
    assert_eq!(back, t, "write then read is lossless");
    let v = trace::verify_dir(&dir).unwrap();
    assert!(v.ok(), "{:?}", v.problems);
    assert_eq!(v.chain_head, e.digest());

    // The same trace through a bundle, as the viewer receives it.
    let js = trace::bundle_js(&dir, "roundtrip").unwrap();
    let bundled = tmp("roundtrip-bundle");
    std::fs::create_dir_all(&bundled).unwrap();
    std::fs::write(bundled.join("trace.js"), &js).unwrap();
    assert_eq!(Trace::read_dir(&bundled).unwrap(), t);

    // Any change to one exported record breaks the chain.
    let events = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
    let mut lines: Vec<String> = events.lines().map(String::from).collect();
    let i = lines
        .iter()
        .position(|l| l.contains("\"msg_delivered\""))
        .unwrap();
    let mut r: Record = trace::parse_event(&lines[i]).unwrap();
    r.bytes += 1;
    lines[i] = trace::event_line(&r).unwrap();
    std::fs::write(dir.join("events.jsonl"), lines.join("\n") + "\n").unwrap();
    let v = trace::verify_dir(&dir).unwrap();
    assert!(!v.ok());
    assert!(v.problems.iter().any(|p| p.contains("chain head")));

    // A decision record that no longer matches its hash is reported.
    let dir = tmp("roundtrip-decision");
    let mut bad = t.clone();
    bad.decisions[0].record.now.0 += 1;
    bad.write_dir(&dir).unwrap();
    let v = trace::verify_dir(&dir).unwrap();
    assert!(v.problems.iter().any(|p| p.contains("hash")));
}

#[test]
fn digest_is_equal_at_every_capture_level() {
    for p in POLICIES {
        for (w, open) in [(30, 600), (12, 600), (0, 600), (30, 0)] {
            let sc = split24_with(w, 95, open);
            let (none, _) = record(&sc, 3, p, Capture::Off);
            let (summary, ts) = record(&sc, 3, p, Capture::Records);
            let (full, tf) = record(&sc, 3, p, Capture::Full);
            assert_eq!(none.digest(), summary.digest(), "{p} W={w}");
            assert_eq!(none.digest(), full.digest(), "{p} W={w}");
            assert_eq!(none.ledger().records(), full.ledger().records());
            let (ts, tf) = (ts.unwrap(), tf.unwrap());
            assert_eq!(ts.events, tf.events);
            assert!(ts.decisions.is_empty() && ts.observations.is_empty());
            assert_eq!(tf.decisions.len() as u64, full.stats().decisions);
            assert!(trace::verify(&ts).ok() && trace::verify(&tf).ok());
        }
    }
}

#[test]
fn perspective_fold_rebuilds_every_record() {
    for p in POLICIES {
        let sc = split24_with(30, 95, 600);
        let (_, t) = record(&sc, 7, p, Capture::Full);
        let t = t.unwrap();
        let mut checked = 0;
        for n in &t.header.nodes {
            let checks = fold_node(&t, n.asset).unwrap();
            let mine = t.decisions.iter().filter(|d| d.key.node == n.asset).count();
            assert_eq!(checks.len(), mine);
            for c in &checks {
                assert!(c.matches, "{p}: {} decision {} differs", n.role, c.key.seq);
            }
            checked += checks.len();
        }
        assert_eq!(checked, t.decisions.len());
        assert!(checked > 0);

        // Each observation is anchored by an earlier record at the same instant that names the
        // node among its observers: the observation stream adds content, never a hidden change.
        for o in &t.observations {
            assert!(
                t.events[..o.after as usize]
                    .iter()
                    .rev()
                    .take_while(|r| r.time == o.at)
                    .any(|r| r.observers.contains(&o.node)),
                "{p}: observation by {} at {} has no observed record",
                o.node,
                o.at
            );
        }
    }

    // The fold depends on the node's own stream: drop it, or hand it another node's stream,
    // and the records no longer rebuild.
    let sc = split24_with(30, 95, 600);
    let (_, t) = record(&sc, 7, "greedy_pull", Capture::Full);
    let t = t.unwrap();
    let e = t.asset_of("E").unwrap();
    let d = t.asset_of("D").unwrap();
    let mut silent = t.clone();
    silent.observations.retain(|o| o.node != e);
    assert!(fold_node(&silent, e).unwrap().iter().any(|c| !c.matches));
    let mut swapped = t.clone();
    for o in &mut swapped.observations {
        if o.node == e {
            o.node = d;
        } else if o.node == d {
            o.node = e;
        }
    }
    assert!(fold_node(&swapped, e).unwrap().iter().all(|c| !c.matches));
}

/// A sink that receives every call and has nowhere to put a result.
struct Inert;
impl Sink for Inert {
    fn record(&mut self, _r: &Record) {}
}

#[test]
fn sink_is_passive_and_subsystems_cannot_see_the_capture_level() {
    // The signatures: each method borrows what it is shown and returns `()`.
    type Dyn = dyn Sink + 'static;
    let _: fn(&mut Dyn, &Record) = <Dyn as Sink>::record;
    let _: fn(&mut Dyn, &oal_core::DecisionTrace) = <Dyn as Sink>::decision;
    let _: fn(&mut Dyn, &oal_core::ObservationTrace<'_>) = <Dyn as Sink>::observation;
    let mut e = Engine::new(&split24(&[]), 1, Capture::Off).unwrap();
    e.set_sink_with(Box::new(Inert), Capture::Full);
    e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    assert_eq!(
        e.digest(),
        record(&split24(&[]), 1, "greedy_pull", Capture::Off)
            .0
            .digest()
    );

    // Only the ledger and the public engine API name the capture level. The ledger's sink
    // forwarding methods return nothing.
    let src = repo().join("crates/oal-core/src");
    let allowed = ["ledger.rs", "engine.rs", "lib.rs"];
    let mut files: Vec<PathBuf> = std::fs::read_dir(&src)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    files.sort();
    assert!(files.len() > 10);
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(f).unwrap();
        for (i, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            if !allowed.contains(&name.as_str()) {
                assert!(
                    !code.contains("Capture") && !code.contains(".capture("),
                    "{name}:{} names the capture level: {line}",
                    i + 1
                );
            }
        }
    }
    let ledger = std::fs::read_to_string(src.join("ledger.rs")).unwrap();
    for f in [
        "fn trace_decision(",
        "fn trace_observation(",
        "fn record(",
        "fn decision(",
    ] {
        let at = ledger
            .find(f)
            .unwrap_or_else(|| panic!("ledger.rs has {f}"));
        let sig = &ledger[at..at + ledger[at..].find(['{', ';']).unwrap()];
        assert!(!sig.contains("->"), "{f} returns a value: {sig}");
    }
    let engine = std::fs::read_to_string(src.join("engine.rs")).unwrap();
    assert!(
        !engine.contains("pub fn capture"),
        "the engine does not publish its capture level"
    );
}

#[test]
fn core_has_no_view_or_rendering_dependency() {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let root = repo();
    let run = |offline: bool| {
        let mut c = std::process::Command::new(&cargo);
        c.args(["metadata", "--format-version", "1"]);
        if offline {
            c.arg("--offline");
        }
        c.current_dir(&root).output()
    };
    let out = run(true)
        .ok()
        .filter(|o| o.status.success())
        .or_else(|| run(false).ok())
        .expect("cargo metadata runs");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let packages = meta["packages"].as_array().unwrap();
    let pkg = |id: &str| {
        packages
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("package {id}"))
    };
    let nodes = meta["resolve"]["nodes"].as_array().unwrap();
    let core_id = packages.iter().find(|p| p["name"] == "oal-core").unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    // Normal and build dependencies of oal-core, transitively. Dev-dependencies do not link
    // into the library.
    let mut seen = BTreeSet::new();
    let mut stack = vec![core_id.clone()];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let node = nodes.iter().find(|n| n["id"] == id.as_str()).unwrap();
        for d in node["deps"].as_array().unwrap() {
            let linked = d["dep_kinds"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k["kind"].is_null() || k["kind"] == "build");
            if linked {
                stack.push(d["pkg"].as_str().unwrap().to_string());
            }
        }
    }
    let views = root.join("views");
    let rendering = [
        "wgpu",
        "winit",
        "egui",
        "eframe",
        "glow",
        "glium",
        "glutin",
        "sdl2",
        "bevy",
        "plotters",
        "image",
        "resvg",
        "tiny-skia",
        "cairo-rs",
        "gtk",
        "gtk4",
        "web-sys",
        "wasm-bindgen",
        "minifb",
        "softbuffer",
        "pixels",
        "kiss3d",
        "three-d",
        "femtovg",
        "skia-safe",
        "raqote",
        "fontdue",
        "ab_glyph",
        "rusttype",
        "pyo3",
        "numpy",
    ];
    let workspace_ok = ["oal-core", "oal-contract"];
    let mut names = Vec::new();
    for id in &seen {
        let p = pkg(id);
        let name = p["name"].as_str().unwrap();
        let manifest = Path::new(p["manifest_path"].as_str().unwrap());
        names.push(name.to_string());
        assert!(
            !manifest.starts_with(&views),
            "oal-core depends on {name} under views/"
        );
        assert!(
            !rendering.contains(&name),
            "oal-core depends on the rendering crate {name}"
        );
        if name.starts_with("oal-") {
            assert!(
                workspace_ok.contains(&name),
                "oal-core depends on {name}, which may hold capture or view code"
            );
        }
    }
    assert!(names.iter().any(|n| n == "oal-contract"));
}

/// The header metadata the `oal` command writes for `oal run scenarios/split24.toml
/// --policy greedy_pull --trace DIR`: the policy override is applied to the manifest before it
/// is resolved, so the digests are those of the policy that ran.
fn cli_meta() -> (oal_scenario::Loaded, TraceMeta) {
    let path = split24_path();
    let mut m = oal_scenario::Manifest::from_path(&path).unwrap();
    let policy = m.blocks.get_mut("policy").unwrap().as_table_mut().unwrap();
    policy.insert("default".into(), toml::Value::String("greedy_pull".into()));
    policy.remove("roles");
    let loaded = m.resolve().unwrap();
    let d = &loaded.digests;
    let digests = [
        ("scenario", d.scenario),
        ("population", d.population),
        ("fidelity", d.fidelity),
        ("policy", d.policy),
        ("capture", d.capture),
        ("physics", d.physics),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let m = oal_scenario::Manifest::from_path(&path).unwrap();
    let fleet = m.blocks["population"]["fleet"]
        .as_str()
        .unwrap()
        .to_string();
    let text = std::fs::read_to_string(m.base_dir.join(&fleet)).unwrap();
    let count = fleet_sample::Fleet::parse(&text).unwrap().count();
    let meta = TraceMeta {
        manifest: "split24.toml".into(),
        policy: serde_json::to_value(&loaded.policy).unwrap(),
        params: loaded
            .params
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::from(*v)))
            .collect(),
        overrides: vec![],
        policy_override: Some("greedy_pull".into()),
        manifest_digests: digests,
        fleet: Some(fleet),
        fleet_assets: Some(count as u64),
        notes: vec![],
    };
    (loaded, meta)
}

fn sample_dir() -> PathBuf {
    repo().join("views/samples/split24-pull")
}

#[test]
fn committed_sample_matches_a_fresh_export() {
    let (loaded, meta) = cli_meta();
    let mut e = Engine::new(&loaded.scenario, 0, loaded.capture).unwrap();
    let r = Recorder::attach(&mut e, Capture::Full).unwrap();
    e.run(|_| oal_policy::by_name("greedy_pull").unwrap())
        .unwrap();
    let fresh = r.finish(&e, &meta).unwrap();
    let dir = tmp("sample");
    fresh.write_dir(&dir).unwrap();
    let js = trace::bundle_js(&dir, "split24-pull").unwrap();

    let committed = sample_dir();
    assert_eq!(
        std::fs::read_to_string(committed.join("header.json")).unwrap(),
        std::fs::read_to_string(dir.join("header.json")).unwrap(),
        "views/samples/split24-pull/header.json is out of date; regenerate it (views/README.md)"
    );
    assert_eq!(
        std::fs::read_to_string(committed.join("trace.js")).unwrap(),
        js,
        "views/samples/split24-pull/trace.js is out of date; regenerate it (views/README.md)"
    );
    let size: u64 = std::fs::read_dir(&committed)
        .unwrap()
        .map(|f| f.unwrap().metadata().unwrap().len())
        .sum();
    assert!(size < 250_000, "the committed sample is {size} bytes");

    let t = Trace::read_dir(&committed).unwrap();
    assert_eq!(t, fresh);
    let v = trace::verify(&t);
    assert!(v.ok(), "{:?}", v.problems);
    assert_eq!(t.header.run.policy["default"], "greedy_pull");
    assert_eq!(t.header.population.fleet_assets, Some(1000));
    assert_eq!(t.header.population.simulated_fleet_assets.len(), 6);
    let roles: Vec<&str> = t.header.roles.keys().map(String::as_str).collect();
    assert_eq!(roles, ["A", "B", "C", "D", "E", "F", "G", "R"]);
    assert!(t
        .kinds
        .iter()
        .any(|k| k.name == "window_opened" && k.bytes == "window index"));
}

#[test]
fn window_export_fits_the_renderer() {
    let t = Trace::read_dir(&sample_dir()).unwrap();
    let req = WindowRequest {
        from: oal_contract::Time::secs(0),
        to: oal_contract::Time::secs(120),
        actors: vec!["E".into(), "D".into(), "F".into()],
    };
    let w = trace::window(&t, &req).unwrap();
    // render.py reads these shapes and nothing else.
    assert_eq!(w.along_track_km.len(), 3);
    assert_eq!(w.along_track_km["E"], 0.0);
    assert_eq!(w.shots[0].0, 0.0);
    assert!(w.along_track_km.contains_key(&w.shots[0].2));
    assert_eq!(w.cues[0].0, 0.0, "a cue must cover t = 0");
    assert!(w.cues.windows(2).all(|c| c[0].0 <= c[1].0));
    assert_eq!(w.links.len(), w.link_notes.len());
    assert!(!w.links.is_empty());
    for (a, b, s, d, m) in &w.links {
        assert!(0.0 <= *a && a < b && *b <= 60.0, "{a} {b}");
        assert!(w.along_track_km.contains_key(s) && w.along_track_km.contains_key(d));
        assert!(["send", "lost", "offer", "query", "confirm"].contains(&m.as_str()));
    }
    // Every drawn link is a recorded message between two actors; every input drawn as `send`.
    for (l, n) in w.links.iter().zip(&w.link_notes) {
        assert_eq!((&l.2, &l.3), (&n.sender, &n.receiver));
        let k = serde_json::to_value(n.kind).unwrap();
        let expected = match k.as_str().unwrap() {
            "input" => "send",
            "offer" => "offer",
            "query" => "query",
            "reply" => "confirm",
            "receipt" => "lost",
            x => panic!("{x} drawn"),
        };
        assert_eq!(l.4, expected);
    }
    assert!(w.omitted_links.iter().all(|n| n.reason.is_some()));
    assert_eq!(w.label, "simulated");
    assert_eq!(w.chain_head, t.header.chain_head);
    // Decisions in the window become cues, simultaneous ones merged.
    let raised: BTreeSet<i64> = t
        .decisions
        .iter()
        .filter(|d| ["E", "D", "F"].contains(&t.role_of(d.key.node).as_str()))
        .filter(|d| d.raised < req.to)
        .map(|d| d.raised.0)
        .collect();
    assert_eq!(w.cues.len(), raised.len() + 1);
    // The JSON the renderer reads round-trips.
    let text = serde_json::to_string(&w).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["links"][0].as_array().unwrap().len(), 5);
    assert_eq!(v["cues"][0].as_array().unwrap().len(), 4);
    assert_eq!(v["shots"][0].as_array().unwrap().len(), 6);
    assert!(trace::window(
        &t,
        &WindowRequest {
            actors: vec!["Q".into()],
            ..req.clone()
        }
    )
    .is_err());
    assert!(trace::window(
        &t,
        &WindowRequest {
            to: req.from,
            ..req
        }
    )
    .is_err());
}

#[test]
fn kinds_cover_every_recorded_kind() {
    let sc = split24_with(30, 95, 600);
    let (_, t) = record(&sc, 7, "greedy_pull", Capture::Full);
    let t = t.unwrap();
    let described: BTreeSet<String> = t.kinds.iter().map(|k| k.name.clone()).collect();
    for r in &t.events {
        let name = serde_json::to_value(r.kind).unwrap();
        assert!(described.contains(name.as_str().unwrap()));
    }
    let codes: Vec<u16> = t.kinds.iter().map(|k| k.code).collect();
    assert!(codes.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(
        t.kinds
            .iter()
            .find(|k| k.code == RecordKind::EpisodeStart as u16)
            .unwrap()
            .bytes,
        "node count"
    );
}

/// Records and exports a scenario file from `scenarios/` with every node on one policy.
fn record_file(file: &str, sets: &[&str], policy: &str) -> (Engine, Trace) {
    let loaded = oal_scenario::load(&oal_scenario::scenarios_dir().join(file), sets).unwrap();
    let mut e = Engine::new(&loaded.scenario, 0, Capture::Off).unwrap();
    let r = Recorder::attach(&mut e, Capture::Full).unwrap();
    e.run(|_| oal_policy::by_name(policy).expect("known policy"))
        .expect("run completes");
    let t = r.finish(&e, &TraceMeta::default()).unwrap();
    (e, t)
}

#[test]
fn operations_and_energy_records_export_verify_and_are_described() {
    // The job-42 cells exercise the operations kinds (stall, procedure, commands, health,
    // incident, reconciliation); the eclipse scenarios the power and thermal kinds.
    let mut runs = Vec::new();
    for hidden in ["receipt", "lost", "late"] {
        for policy in [
            "query_first",
            "retry_immediately",
            "trust",
            "query_deadline",
        ] {
            let set = format!("hidden={hidden}");
            runs.push(("job42.toml", set, policy));
        }
    }
    for file in [
        "eclipse-orbit.toml",
        "eclipse-reserve.toml",
        "eclipse-thermal.toml",
    ] {
        runs.push((file, String::new(), "greedy_pull"));
    }
    // A tighter thermal family makes the compute node throttle (reviewer fact (a)).
    runs.push((
        "eclipse-thermal.toml",
        "scenario.energy.cooling_factor=0.85".to_string(),
        "greedy_pull",
    ));
    let mut seen: BTreeSet<RecordKind> = BTreeSet::new();
    for (file, set, policy) in &runs {
        let sets: Vec<&str> = if set.is_empty() { vec![] } else { vec![set] };
        let (e, t) = record_file(file, &sets, policy);
        assert_eq!(t.events, e.ledger().records(), "{file} {set} {policy}");
        assert_eq!(t.header.chain_head, e.digest().to_string());
        let dir = tmp("ops-energy");
        t.write_dir(&dir).unwrap();
        assert_eq!(Trace::read_dir(&dir).unwrap(), t, "{file} {set} {policy}");
        let v = trace::verify_dir(&dir).unwrap();
        assert!(v.ok(), "{file} {set} {policy}: {:?}", v.problems);
        for n in &t.header.nodes {
            for c in fold_node(&t, n.asset).unwrap() {
                assert!(c.matches, "{file} {set} {policy}: {} differs", n.role);
            }
        }
        let described: BTreeSet<&str> = t
            .kinds
            .iter()
            .filter(|k| !k.description.starts_with("Not described"))
            .map(|k| k.name.as_str())
            .collect();
        for r in &t.events {
            let name = serde_json::to_value(r.kind).unwrap();
            assert!(
                described.contains(name.as_str().unwrap()),
                "{file}: {name} is not described"
            );
            seen.insert(r.kind);
        }
    }
    for k in [
        RecordKind::StallDetected,
        RecordKind::ProcedureChanged,
        RecordKind::CommandRejected,
        RecordKind::HealthReceived,
        RecordKind::IncidentReceived,
        RecordKind::Reconciled,
        RecordKind::IlluminationChanged,
        RecordKind::PayloadShed,
        RecordKind::ThermalThrottled,
    ] {
        assert!(seen.contains(&k), "no run recorded {k:?}");
    }
}

/// The ledger's storage deltas are not a storage balance, and the trace says so (review finding
/// trace-kinds-storage-deltas-unbalanced). On job 42 delivered through D, D committed the 300 MB
/// input (+), freed it when its work finished (no delta), took the 60 MB result (no delta) and
/// released it once ground had it (-): its deltas sum to input minus result although it holds
/// nothing. kinds.json and the header state the coverage instead of leaving a reader to sum.
/// When the kernel records result custody, this test fails and the notes must change with it.
#[test]
fn storage_deltas_cover_job_inputs_only_as_the_kinds_table_states() {
    let (_, t) = record_file("job42.toml", &["hidden=receipt"], "query_first");
    let d = t.asset_of("D").unwrap();
    let job = t.jobs.iter().find(|j| j.id == 42).unwrap();
    assert!(t
        .events
        .iter()
        .any(|r| r.kind == RecordKind::GroundReceived && r.outcome == oal_core::Outcome::Credited));
    let released_by_d = t
        .events
        .iter()
        .any(|r| r.kind == RecordKind::CustodyReleased && r.actor == Some(d));
    assert!(released_by_d, "D hands the result on");
    let sum: i64 = t
        .events
        .iter()
        .filter(|r| r.actor == Some(d))
        .map(|r| r.delta.storage)
        .sum();
    assert_eq!(sum, job.input_bytes as i64 - job.result_bytes as i64);
    assert_ne!(
        sum, 0,
        "D's deltas would balance if result custody were recorded"
    );

    let row = |name: &str| t.kinds.iter().find(|k| k.name == name).unwrap().clone();
    for name in ["custody_released", "job_released", "input_committed"] {
        assert!(row(name).delta.contains("cover job inputs only"), "{name}");
    }
    assert!(row("custody_released")
        .description
        .contains("not give occupancy"));
    assert!(row("work_finished").delta.contains("no storage delta"));
    assert!(row("result_received")
        .delta
        .contains("not recorded as storage"));
    assert!(t
        .header
        .notes
        .iter()
        .any(|n| n == trace::STORAGE_DELTA_NOTE));
}

/// A withdrawn message ends at its withdrawal (review finding trace-unclosed-spans-drawn-wrong).
/// No committed scenario withdraws a message, so job 42's lost receipt (D to E at 26:00) is
/// relabelled `msg_withdrawn`, as the kernel records a queued message taken off its link. The
/// window export must end the span there with fate `withdrawn` and draw nothing for it: the
/// renderer has no symbol for a withdrawal, and drawing it in flight to the window's end would
/// show bytes that never arrived as still travelling.
#[test]
fn a_withdrawn_message_ends_withdrawn_and_is_not_drawn_in_flight() {
    let (_, mut t) = record_file("job42.toml", &["hidden=receipt"], "trust");
    let (d, e) = (t.asset_of("D").unwrap(), t.asset_of("E").unwrap());
    let lost = t
        .events
        .iter()
        .position(|r| r.kind == RecordKind::MsgLost && r.actor == Some(d) && r.peer == Some(e))
        .expect("D's receipt to E is lost");
    let at = t.events[lost].time;
    assert_eq!(at.0, 26 * 60_000_000);
    let req = WindowRequest {
        from: oal_contract::Time::secs(15 * 60),
        to: oal_contract::Time::secs(30 * 60),
        actors: vec!["D".into(), "E".into()],
    };
    let note = |w: &trace::Window| {
        w.link_notes
            .iter()
            .chain(&w.omitted_links)
            .find(|n| {
                n.sender == "D" && n.receiver == "E" && n.start_us <= at.0 && n.end_us == Some(at.0)
            })
            .cloned()
    };
    let before = trace::window(&t, &req).unwrap();
    assert_eq!(note(&before).unwrap().fate, "lost");
    t.events[lost].kind = RecordKind::MsgWithdrawn;
    t.events[lost].observers = vec![d];
    let w = trace::window(&t, &req).unwrap();
    let n = note(&w).expect("the span ends at the withdrawal");
    assert_eq!(n.fate, "withdrawn");
    assert!(n
        .reason
        .as_deref()
        .unwrap()
        .contains("withdrawn before it finished"));
    assert!(w.omitted_links.iter().any(|o| o.fate == "withdrawn"));
    assert!(!w.link_notes.iter().any(|o| o.fate == "withdrawn"
        || o.fate == "in_flight"
            && o.sender == "D"
            && o.receiver == "E"
            && o.start_us <= at.0
            && o.end_us.is_none()));
}
