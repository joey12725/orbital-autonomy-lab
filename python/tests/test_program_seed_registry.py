"""The seed registry against the registration, independently of the registry file: the reviewed
SHA-256 and the registered namespaces of sections 1.3 and 5 of docs/preregistration.md are
written out here as literals, so an edited registry is refused even when a run and its checkout
agree on it, and the generation functions are checked against every held-out namespace."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

from oal.env import demo_seeds, derive_seeds
from oal.program import checklist as cl
from oal.program import freeze as fz
from oal.program import seeds

REPO = Path(__file__).resolve().parents[2]
REGISTRY = REPO / "experiments" / "program" / "seeds.toml"

# The SHA-256 of the reviewed registry (the scientific review of the freeze names it).
REVIEWED = "c0a1065ccce2a869ae255ebe5d5ac31c80a5faaa656a9452c9c48d298b5ff06e"

# Section 1.3: the disjoint parent seed namespaces, half-open [start, stop), and whether each is
# an evaluation (held-out) namespace.
NAMESPACES = {
    "integration": (1_000, 2_000, False),
    "split_dev": (10_000, 10_030, False),
    "split_eval": (100_000, 101_024, True),
    "incident_dev": (200_000, 200_030, False),
    "incident_eval": (210_000, 210_640, True),
    "judgment_dev": (300_000, 300_128, False),
    "judgment_eval": (310_000, 311_024, True),
    "rl_eval_pilot": (400_000, 400_256, True),
    "mission_dev": (500_000, 500_008, False),
    "mission_eval": (510_000, 510_064, True),
}
# Section 1.3: the shared demonstration dataset, demo_seeds(0:100000).
DEMONSTRATIONS = range(100_000)
# F's production parents: the same stream without indices 0-4,095, which earlier C development
# pilots generated (deviation entry 185); the registry above is unchanged.
F_PRODUCTION = range(4_096, 100_000)
# Section 5: trainer seeds 3101, 3102 and 3103, 16 episodes per wave and 1,000,000 submitted
# decisions per run, at least one decision per episode: at most 62,500 waves.
TRAINER_SEEDS = (3101, 3102, 3103)
EPISODES_PER_WAVE = 16
MAX_WAVES = 1_000_000 // EPISODES_PER_WAVE
# Documented prior use before the protocol (the generator's own sweep lists), never held out.
LEGACY = {"generator_dev": (1_000_000, 2_000_000), "generator_test": (9_000_000, 10_000_000)}


def _held_out() -> list[tuple[int, int]]:
    return [(a, b) for a, b, held in NAMESPACES.values() if held]


def _hits(s: np.ndarray, ranges: list[tuple[int, int]]) -> int:
    return sum(int(((s >= a) & (s < b)).sum()) for a, b in ranges)


def test_the_registry_is_the_reviewed_one_and_the_registrations_namespaces():
    assert hashlib.sha256(REGISTRY.read_bytes()).hexdigest() == REVIEWED
    assert seeds.REVIEWED_SHA256 == REVIEWED and seeds.pin_problem() is None
    reg = tomllib.loads(REGISTRY.read_text())
    got = {e["name"]: (e["start"], e["stop"], e["held_out"]) for e in reg["namespace"]}
    assert got == NAMESPACES
    streams = {e["name"]: e for e in reg["stream"]}
    assert set(streams) == {"demonstrations", "rl_interactions"}
    demo = streams["demonstrations"]
    assert (demo["function"], demo["start"], demo["stop"]) == (
        "demo_seeds",
        DEMONSTRATIONS.start,
        DEMONSTRATIONS.stop,
    )
    rl = streams["rl_interactions"]
    assert rl["function"] == "derive_seeds"
    assert tuple(rl["trainer_seeds"]) == TRAINER_SEEDS
    assert (rl["episodes_per_wave"], rl["max_waves"]) == (EPISODES_PER_WAVE, MAX_WAVES)
    assert {e["name"]: (e["start"], e["stop"]) for e in reg["legacy"]} == LEGACY
    assert [n for n in seeds.all_names(seeds.load()) if seeds.is_held_out(seeds.load(), n)] == [
        n for n, (_, _, held) in NAMESPACES.items() if held
    ]


def test_the_generation_streams_are_disjoint_from_every_held_out_namespace():
    """The demonstration and trainer streams, expanded from the registration's own parameters
    through the generation functions the runners call, never reach a held-out parent, a
    registered range or a documented earlier use, nor each other."""
    every = [(a, b) for a, b, _ in NAMESPACES.values()] + list(LEGACY.values())
    demo = demo_seeds(DEMONSTRATIONS)
    assert len(np.unique(demo)) == len(DEMONSTRATIONS)
    rl = np.concatenate(
        [derive_seeds(t, w, EPISODES_PER_WAVE) for t in TRAINER_SEEDS for w in range(MAX_WAVES)]
    )
    assert len(np.unique(rl)) == len(rl) == len(TRAINER_SEEDS) * MAX_WAVES * EPISODES_PER_WAVE
    for s in (demo, rl):
        assert _hits(s, _held_out()) == 0 and _hits(s, every) == 0
    assert len(np.intersect1d(demo, rl)) == 0
    # The registry expands to exactly these streams (the runners read it, never this file).
    reg = seeds.load()
    assert np.array_equal(seeds.expand(reg, "demonstrations"), demo)
    assert np.array_equal(seeds.expand(reg, "rl_interactions"), rl)


def test_fs_sources_and_hardware_precedence_follow_the_registry():
    """F's production parents are the demonstration stream from index 4,096 to its registered
    cap, in index order, and its development parents the integration namespace, both outside
    every held-out namespace. A parent whose stratum is the hardware holdout takes the holdout
    split first, whatever the split hash says, so every descendant of that parent (forks,
    continuations, variants) inherits the holdout."""
    from oal.program import f_corpus as F
    from oal.qwen.dataset import split_of

    cfg = F.load_config()
    prod = cfg["profiles"]["production"]
    dev = cfg["profiles"]["development"]
    assert (prod["stream"], prod["start"], prod["stop"]) == (
        "demonstrations",
        F_PRODUCTION.start,
        DEMONSTRATIONS.stop,
    )
    a, b, held = NAMESPACES["integration"]
    assert (dev["namespace"], dev["start"], dev["stop"], held) == ("integration", a, b, False)
    source = F.source_parents(cfg, "production")
    # The first and last absolute indices, each with its own seed: a position is not an index.
    assert len(source) == len(F_PRODUCTION) == 95_904
    assert source[0] == (4_096, int(demo_seeds([4_096])[0]))
    assert source[-1] == (99_999, int(demo_seeds([99_999])[0]))
    assert not {p for _, p in source} & {int(s) for s in demo_seeds(range(4_096))}
    parents = source[:3000]
    assert [p for _, p in parents] == [int(s) for s in demo_seeds(range(4_096, 7_096))]
    holdout = F.holdout_stratum(cfg)
    assert holdout is not None
    cache: dict = {}
    precedence = 0
    for _, p in parents:
        x = F.assign(cfg, str(p), cache)
        if x.stratum == holdout["name"]:
            assert x.split == F.holdout_split(holdout)
            precedence += split_of(str(p)) != x.split
        else:
            assert x.split == split_of(str(p))
        assert F.assign(cfg, str(p), cache) == x  # keyed on the parent alone
    assert precedence > 0


def _edited(tmp_path: Path) -> Path:
    """The reviewed registry with one practice namespace added: still disjoint, so only the
    pin can refuse it."""
    path = tmp_path / "seeds.toml"
    path.write_text(
        REGISTRY.read_text()
        + '\n[[namespace]]\nname = "practice"\npurpose = "rehearsal"\nexperiment = "C"\n'
        "held_out = false\nstart = 600000\nstop = 600016\n"
    )
    return path


def test_an_edited_registry_is_refused_even_when_run_and_checkout_agree(
    tmp_path, capsys, monkeypatch
):
    # Each namespace is expanded, and each registry checked, once (each takes seconds),
    # whatever reads it.
    real_expand, real_check, memo = seeds.expand, seeds.check, {}

    def expand(reg: dict, name: str) -> np.ndarray:
        key = (name, json.dumps(seeds._entry(reg, name), sort_keys=True))
        if key not in memo:
            memo[key] = real_expand(reg, name)
        return memo[key]

    def check(reg: dict) -> dict:
        key = json.dumps(reg, sort_keys=True)
        if key not in memo:
            memo[key] = real_check(reg)
        return memo[key]

    monkeypatch.setattr(seeds, "expand", expand)
    monkeypatch.setattr(seeds, "check", check)
    edited = _edited(tmp_path)
    assert seeds.check(seeds.load(edited))  # disjoint: the expansion alone accepts it
    # A refusal before anything runs (exit 2), never the blocked code 3 a launcher would take
    # for a final verdict (review R2).
    assert seeds.main(["--check", "--registry", str(edited)]) == 2
    assert "not the reviewed registry's" in capsys.readouterr().err
    assert seeds.main(["--check"]) == 0

    # The checklist: the checkout's registry is the edited one, and so is the one held by the
    # evaluation freeze of this commit: they agree, and the item fails.
    root = tmp_path / "root"
    (root / "experiments/program").mkdir(parents=True)
    (root / "experiments/program/seeds.toml").write_bytes(edited.read_bytes())
    runs = tmp_path / "runs"
    runs.mkdir()
    head = "a" * 40
    edited_sha = hashlib.sha256(edited.read_bytes()).hexdigest()
    freeze = {"git_revision": head, "seed_registry_sha256": edited_sha}
    (runs / "freeze.json").write_text(json.dumps(freeze))
    ctx = cl.Context(root, runs, head, run_tests=False)
    c = cl.seed_registry(ctx)
    assert c.status == cl.FAIL and "not the reviewed registry's" in c.detail
    (root / "experiments/program/seeds.toml").write_bytes(REGISTRY.read_bytes())
    c = cl.seed_registry(ctx)  # the checkout is reviewed, the run's registry is not
    assert c.status == cl.FAIL and "not the reviewed registry's" in c.detail
    (runs / "freeze.json").write_text(json.dumps({**freeze, "seed_registry_sha256": REVIEWED}))
    assert cl.seed_registry(ctx).status == cl.PASS

    # The evaluation freeze of a clean commit whose registry is the edited one is refused; a
    # development record says it is not the reviewed one.
    repo = tmp_path / "repo"
    for rel in (
        "Cargo.lock",
        "python/uv.lock",
        "experiments/program/a_policies.toml",
        "docs/preregistration.md",
        "docs/amendments.md",
        "docs/amendments-experiment-f.md",
        "docs/amendments-before-freeze.md",
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(rel + "\n")
    (repo / "experiments/program/seeds.toml").write_bytes(edited.read_bytes())
    layout = repo / "crates/oal-contract/fixtures/layout.json"
    layout.parent.mkdir(parents=True)
    layout.write_text(json.dumps({"schema": "oal.obs/2", "schema_digest": "oal.obs/2:feed"}))
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "fixture"]):
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
            check=True,
            capture_output=True,
        )
    native = {"available": True, "sha256": "0" * 64, "schema_digest": "oal.obs/2:feed"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fz, "native_module", lambda: native)
        with pytest.raises(fz.FreezeError, match="not the reviewed registry's"):
            fz.build_record("eval", root=repo)
        dev = fz.build_record("dev", root=repo)
        assert dev["seed_registry_reviewed"] is False
        assert dev["seed_registry_sha256"] == edited_sha


# Section 1.3's demonstration stream and section 5's RL training stream are keyed draws: the
# keys live in python/oal/env.py, outside the registry file, so the registry's hash cannot
# anchor them. Written out here: the key of each stream ("demo" and
# "tran" as big-endian ASCII), the draw (splitmix64 chained from the SHA-256 initial word, as
# reimplemented below, independently of oal.mock_env) and the top bit, plus expanded values.
DEMO_KEY, TRAIN_KEY, TOP_BIT = 0x64656D6F, 0x7472616E, 1 << 63
DEMO_LITERALS = {0: 0x989C19729FCA9CF7, 1: 0x89221383F6DEAB85, 99_999: 0xD780E2E56D95DE06}
TRAIN_LITERALS = {
    (3101, 0, 0): 0xDEAA179512EDE489,
    (3101, 0, 1): 0xF7F4BFBA3E68F7D4,
    (3103, 62_499, 15): 0xA7ACF1DF9894B485,
}


def _keyed(*parts: int) -> int:
    m = (1 << 64) - 1
    h = 0x6A09E667F3BCC909
    for p in parts:
        x = (h ^ (p & m)) + 0x9E3779B97F4A7C15 & m
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & m
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & m
        h = x ^ (x >> 31)
    return h


def test_the_stream_keys_are_anchored_by_literals():
    assert {i: _keyed(DEMO_KEY, i) | TOP_BIT for i in DEMO_LITERALS} == DEMO_LITERALS
    assert {k: _keyed(TRAIN_KEY, *k) | TOP_BIT for k in TRAIN_LITERALS} == TRAIN_LITERALS
    got = demo_seeds(list(DEMO_LITERALS))
    assert [int(x) for x in got] == list(DEMO_LITERALS.values())
    for (trainer, wave, slot), want in TRAIN_LITERALS.items():
        assert int(derive_seeds(trainer, wave, slot + 1)[slot]) == want
    # The registry's stream entries name exactly these functions and ranges.
    reg = tomllib.loads(REGISTRY.read_text())
    streams = {e["name"]: e for e in reg["stream"]}
    assert sorted(e["function"] for e in streams.values()) == ["demo_seeds", "derive_seeds"]


def test_the_report_can_check_a_runs_registry_against_the_pin(tmp_path):
    """seeds.record_pin_problem: the run's registry (its freeze record's hash) and the
    checkout's both have to be the reviewed one; a record without the hash is a problem, never
    replaced by the checkout's."""
    assert seeds.record_pin_problem({"seed_registry_sha256": REVIEWED}) is None
    assert "holds no seed registry hash" in seeds.record_pin_problem({})
    assert "holds no seed registry hash" in seeds.record_pin_problem(None)
    why = seeds.record_pin_problem({"seed_registry_sha256": "0" * 64})
    assert why.startswith("the run's") and "not the reviewed registry's" in why
    edited = _edited(tmp_path)
    why = seeds.record_pin_problem({"seed_registry_sha256": seeds.sha256(edited)}, edited)
    assert "the run's" in why and "the checkout's" in why
    assert "cannot be read" in seeds.record_pin_problem(
        {"seed_registry_sha256": REVIEWED}, tmp_path / "absent.toml"
    )


def test_the_plan_the_pilot_and_run_d_read_their_seeds_from_the_registry(monkeypatch):
    """The trainer seeds of D's tiers and the first held-out parents of A's and B's archive
    were copies of the registry in plan.py, pilot.py and run_d.sh: an edited registry would
    have been followed by the streams but not by the tiers. They are read from it now."""
    from oal.program import plan
    from oal.rl import pilot

    reg = tomllib.loads(REGISTRY.read_text())
    assert plan.TRAINER_SEEDS == pilot.TIERS["full"] == (3101, 3102, 3103)
    assert plan.ARCHIVE["a"][0] == NAMESPACES["split_eval"][0]
    assert plan.ARCHIVE["b"][0] == NAMESPACES["incident_eval"][0]

    for e in reg["stream"]:
        if e["name"] == "rl_interactions":
            e["trainer_seeds"] = [4201, 4202, 4203]
    for e in reg["namespace"]:
        if e["name"] == "split_eval":
            e["start"] = 120_000
    monkeypatch.setattr(seeds, "load", lambda path=None: reg)
    trainers, starts = plan._registered()
    assert trainers == (4201, 4202, 4203) and starts["split_eval"] == 120_000
    assert pilot._tiers() == {
        "full": (4201, 4202, 4203),
        "3101-3102": (4201, 4202),
        "3101": (4201,),
    }
    # run_d.sh maps OAL_D_SEEDS to a tier through pilot.TIERS, with no seed of its own.
    run_d = (REPO / "experiments" / "program" / "run_d.sh").read_text()
    assert "from oal.rl.pilot import TIERS" in run_d
    code = [ln for ln in run_d.splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if any(f"{t}," in ln or f",{t}" in ln for t in (3101, 3102))]
