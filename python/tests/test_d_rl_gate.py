"""Gate G3 of protocol OAL-CPU-01 for Experiment D, on the native engine.

The native `BatchEnv` runs complete randomized episodes of Experiment A's nine primary split
conditions, reports the actions actually applied (after revalidation and fallback), and the
learners train on them; terminal outcomes agree with a Rust-only `oal sweep` of the same
parents under a rule policy (split share and event digest); no reward or outcome is visible
before an episode ends; routing keys never reach a network; networks are sized from the
engine's shape metadata. Pinned are behaviours and invariants, never a score or a digest of a
randomized episode (the kernel fix wave moves both).

Generating split parents needs the `oal` binary (OAL_BIN, CARGO_TARGET_DIR/release/oal or
target/release/oal); without it these tests skip with that reason.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

oal_engine = pytest.importorskip("oal_engine")

from oal.env import RandomValidPolicy, collect_episodes, context_dim
from oal.rl import TRAINERS
from oal.rl import pilot as P
from oal.rl.ddqn import nstep_items
from oal.rl.ippo import advantages, applied_advantages
from oal.rl.mixture import (
    FAMILIES_DIR,
    ISLAND,
    PRIMARY_CONDITIONS,
    ManifestSource,
    MixtureEnv,
    condition_of,
    find_oal_bin,
    mixture_factory,
)
from oal.rl.networks import CandidateScorer, build_net, history_presence_column

torch.set_num_threads(2)
REPO = Path(__file__).resolve().parents[2]
OAL_BIN = find_oal_bin()
needs_bin = pytest.mark.skipif(
    OAL_BIN is None,
    reason="G3 needs the `oal` binary: cargo build --release -p oal-cli (or set OAL_BIN)",
)


def one_parent_per_condition() -> list[int]:
    """The first integration parent assigned to each of the nine conditions."""
    out: dict[int, int] = {}
    for s in range(1000, 2000):
        out.setdefault(condition_of(s), s)
        if len(out) == len(PRIMARY_CONDITIONS):
            break
    return [out[k] for k in sorted(out)]


@pytest.fixture(scope="module")
def source():
    if OAL_BIN is None:
        pytest.skip("no oal binary")
    s = ManifestSource(OAL_BIN, workers=2)
    yield s
    s.close()


@pytest.fixture(scope="module")
def random_rollout(source):
    """Random valid choices on 16 integration parents: complete episodes with real
    revalidation, so some proposals are replaced or not applied."""
    seeds = list(range(1000, 1016))
    env = MixtureEnv(len(seeds), source)
    pol = RandomValidPolicy(7)
    return env, collect_episodes(env, lambda b: (pol.act(b), {}), seeds), seeds


# ---------------------------------------------------------------------------------------------
# The training distribution
# ---------------------------------------------------------------------------------------------


def test_the_mixture_is_the_nine_primary_a_conditions_with_equal_weight():
    assert len(PRIMARY_CONDITIONS) == 9 and len(set(PRIMARY_CONDITIONS)) == 9
    import tomllib

    for fam, regime in PRIMARY_CONDITIONS:
        path = FAMILIES_DIR / f"{fam.replace('_', '-')}.toml"
        doc = tomllib.loads(path.read_text())
        assert doc["family"]["name"] == fam
        (r,) = [r for r in doc["regimes"] if r["label"] == regime]
        assert r["set"]["cut"] == "cut" and r["set"]["return_capacity_ppm"] == 1_250_000
        assert r["set"]["outage_s"] == 60 * int(regime[1:3])
    # The generator's development list (dev:N, from 1,000,000), outside every held-out
    # namespace: no draw at a held-out parent.
    counts = np.bincount([condition_of(s) for s in range(1_000_000, 1_018_000)], minlength=9)
    assert counts.min() > 1850 and counts.max() < 2150  # 2000 expected each
    # A parent's condition depends on its seed alone.
    assert [condition_of(s) for s in range(1000, 1050)] == [
        condition_of(s) for s in range(1000, 1050)
    ]


@needs_bin
def test_native_episodes_run_complete_from_every_primary_condition(source):
    seeds = one_parent_per_condition()
    env = MixtureEnv(len(seeds), source)
    pol = RandomValidPolicy(1)
    ro = collect_episodes(env, lambda b: (pol.act(b), {}), seeds)
    assert env.done.all()
    assert sorted(o["condition"] for o in ro.outcomes) == sorted(
        f"{f}/{r}" for f, r in PRIMARY_CONDITIONS
    )
    for o in ro.outcomes:
        assert o["seed"] == seeds[o["episode"]]
        assert o["cohort_jobs"] > 0 and o["decisions"] > 0
        assert 0.0 <= o["split_share"] <= 1.0
        assert o["hard_violations"] == 0
    # Only the island workers D, E and F are decided by the learner, each from its own
    # observation; every other node is answered inside the engine.
    for e in range(len(seeds)):
        island = {env.role_assets[e][r] for r in ISLAND}
        nodes = set(ro.transitions.node[ro.transitions.episode == e].tolist())
        assert nodes and nodes <= island, (e, nodes, island)


# ---------------------------------------------------------------------------------------------
# Native parity with a Rust-only run
# ---------------------------------------------------------------------------------------------


@needs_bin
def test_terminal_outcomes_agree_with_a_rust_only_sweep_of_the_same_parents(source, tmp_path):
    seeds = one_parent_per_condition()
    rule = "edf_pull"
    out = tmp_path / "rows.jsonl"
    cmd = [
        str(OAL_BIN),
        "sweep",
        "--families",
        str(FAMILIES_DIR),
        "--policies",
        rule,
        "--seeds",
        ",".join(map(str, seeds)),
        "--workers",
        "2",
        "--out",
        str(out),
    ]
    for _, regime in PRIMARY_CONDITIONS[:3]:
        cmd += ["--regime", regime]
    subprocess.run(cmd, check=True, capture_output=True)
    sweep = {
        (r["scenario_family"], r["regime"], r["seed"]): r
        for r in map(json.loads, out.read_text().splitlines())
        if r["policy"] == rule
    }
    # Rust decides every node inside the engine.
    rust = MixtureEnv(len(seeds), source, controlled=[], rule=rule)
    assert len(rust.reset(seeds)) == 0 and rust.done.all()
    a = rust.outcomes()
    # Python decides the island through step() with the same rule's choices; the engine
    # answers every other node with the rule.
    py = MixtureEnv(len(seeds), source, rule=rule)
    b = py.reset(seeds)
    while len(b):
        b = py.step(py.rule_choices(rule))
    c = py.outcomes()
    for i, s in enumerate(seeds):
        fam, regime = PRIMARY_CONDITIONS[condition_of(s)]
        row = sweep[(fam, regime, s)]
        assert a["seed"][i] == c["seed"][i] == s
        assert a["digest"][i] == row["digest"] == c["digest"][i]
        assert a["split_share"][i] == pytest.approx(row["split_share"], abs=1e-12)
        assert c["split_share"][i] == pytest.approx(row["split_share"], abs=1e-12)
        assert a["on_time_share"][i] == pytest.approx(row["on_time_share"], abs=1e-12)


# ---------------------------------------------------------------------------------------------
# Applied actions
# ---------------------------------------------------------------------------------------------


@needs_bin
def test_applied_actions_are_reported_and_are_menu_entries(random_rollout):
    _, ro, _ = random_rollout
    tr = ro.transitions
    assert len(tr.applied) == len(tr.proposed) == ro.num_transitions
    ok = tr.applied >= 0
    assert tr.valid[np.flatnonzero(ok), tr.applied[ok]].all()
    # Revalidation replaced or dropped some proposals: the harness sees them.
    assert (tr.applied != tr.proposed).any()


@needs_bin
def test_double_dqn_trains_on_the_applied_action(random_rollout):
    _, ro, _ = random_rollout
    tr = ro.transitions
    items = nstep_items(tr, n=5, gamma=1.0)
    keep = np.flatnonzero(tr.applied >= 0)
    assert np.array_equal(items["action"], tr.applied[keep])
    # Rows whose proposal was replaced enter replay with the replacement, and rows where
    # nothing was applied do not enter at all.
    assert len(items["action"]) == int((tr.applied >= 0).sum())


@needs_bin
def test_bootstraps_from_the_rollout_chain_equal_the_next_observations(source):
    """DDQN collects without the per-transition next observations and bootstraps from the
    chain's own later rows; the replay items equal those built from the next observations."""
    seeds = list(range(1000, 1016))
    pol = RandomValidPolicy(7)
    full = collect_episodes(MixtureEnv(len(seeds), source), lambda b: (pol.act(b), {}), seeds)
    pol = RandomValidPolicy(7)
    lean = collect_episodes(
        MixtureEnv(len(seeds), source), lambda b: (pol.act(b), {}), seeds, include_next_obs=False
    )
    assert len(lean.transitions.next_valid) == 0
    for n, gamma in ((1, 1.0), (5, 1.0), (3, 0.9)):
        a = nstep_items(full.transitions, n=n, gamma=gamma)
        b = nstep_items(lean.transitions, n=n, gamma=gamma)
        assert a.keys() == b.keys()
        for k in a:
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), (n, gamma, k)


@needs_bin
def test_a_reused_mixture_env_carries_nothing_from_the_previous_wave(source):
    """MixtureEnv reuses one native BatchEnv across waves; a wave after an interrupted one
    runs exactly as the same wave in a fresh environment (observations, applied actions,
    outcomes)."""

    def run(env, seeds, steps=None):
        log = []
        pol = RandomValidPolicy(11)
        b = env.reset(seeds)
        k = 0
        while len(b) and (steps is None or k < steps):
            log.append({f: np.array(getattr(b, f)) for f in ("keys", "self_job", "valid")})
            b = env.step(pol.act(b))
            log.append({"applied": np.array(env.last_applied)})
            k += 1
        return log, env.outcomes()

    assert source.can_load_episodes
    reused = MixtureEnv(8, source)
    run(reused, list(range(1300, 1308)), steps=3)  # a wave left unfinished
    run(reused, list(range(1310, 1318)))  # and a finished one
    a_log, a_out = run(reused, list(range(1320, 1328)))
    b_log, b_out = run(MixtureEnv(8, source), list(range(1320, 1328)))
    assert len(a_log) == len(b_log)
    for x, y in zip(a_log, b_log, strict=True):
        assert x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
    assert a_out.keys() == b_out.keys() and a_out
    assert all(repr(a_out[k]) == repr(b_out[k]) for k in a_out)


def test_a_training_run_uses_one_manifest_worker(tmp_path, monkeypatch):
    """Each trainer generates its parents with one background worker, the budget the
    calibration report declares (`manifest_workers_per_trainer`)."""
    import oal.rl.mixture as M

    seen = []

    class Stop(Exception):
        pass

    def fake_source(_bin, workers=1, cache_dir=None, **_kw):
        seen.append((workers, cache_dir))
        if len(seen) == 2:
            raise Stop
        return object()

    monkeypatch.setattr(M, "ManifestSource", fake_source)
    with pytest.raises(Stop):
        P.train_run(
            "ddqn", 3999, "calibrate", tmp_path, 20_000, P.evaluation_parents("calibrate", 4)
        )
    assert [w for w, _ in seen] == [1, 1]


def test_ppo_credits_only_actions_applied_as_sampled():
    ret = np.array([1.0, 0.0, 1.0, 0.5], np.float32)
    v = np.array([0.2, 0.4, 0.1, 0.5], np.float32)
    same = np.array([True, False, True, True])
    adv = applied_advantages(ret, v, same, normalize=True)
    assert adv[1] == 0.0
    assert np.allclose(adv[same], advantages(ret[same], v[same], True))
    assert np.allclose(applied_advantages(ret, v, np.ones(4, bool), True), advantages(ret, v, True))


# ---------------------------------------------------------------------------------------------
# No early reward; no routing keys in the network
# ---------------------------------------------------------------------------------------------


@needs_bin
def test_no_reward_or_outcome_is_visible_before_an_episode_ends(source):
    seeds = list(range(1100, 1108))
    env = MixtureEnv(len(seeds), source)
    pol = RandomValidPolicy(3)
    b = env.reset(seeds)
    reported: set[int] = set()
    while len(b):
        out = env.outcomes()
        for slot in out.get("episode", []):
            assert env.done[slot]
            reported.add(slot)
        live = set(b.keys[:, 0].tolist())
        assert not (live & reported)
        b = env.step(pol.act(b))
    out = env.outcomes()
    reported |= set(out.get("episode", []))
    assert reported == set(range(len(seeds)))
    # The rollout attaches the return only to each node's last transition.
    env2 = MixtureEnv(len(seeds), source)
    ro = collect_episodes(env2, lambda b: (pol.act(b), {}), seeds)
    tr = ro.transitions
    assert np.all(tr.reward[~tr.done] == 0.0)
    for o in ro.outcomes:
        last = tr.done & (tr.episode == o["episode"])
        assert np.allclose(tr.reward[last], o["split_share"])


@needs_bin
def test_routing_keys_never_reach_a_network(random_rollout, monkeypatch):
    env, _ro, _ = random_rollout
    shapes = env.shapes
    seen = []
    orig = CandidateScorer.forward

    def spy(self, *args):
        seen.append([tuple(a.shape[1:]) for a in args])
        return orig(self, *args)

    monkeypatch.setattr(CandidateScorer, "forward", spy)
    b = env.reset(list(range(1200, 1216)))
    expected = [shapes["self_job"], shapes["peers"], shapes["history"], shapes["candidates"]]
    for algo, cls in TRAINERS.items():
        t = cls(mixture_factory(env.source), P.method_config(algo, 10**6), 3999)
        seen.clear()
        t.act(b)
        assert seen and all(s == [tuple(e) for e in expected] for s in seen), algo
        # Scrambling the routing columns and the clock changes no choice.
        scrambled = b.__class__(
            keys=b.keys[::-1].copy(),
            self_job=b.self_job,
            peers=b.peers,
            history=b.history,
            candidates=b.candidates,
            valid=b.valid,
            time_us=b.time_us[::-1].copy(),
        )
        assert np.array_equal(t.policy().act(b), t.policy().act(scrambled))
        if algo == "ddqn":
            assert not any("key" in k or "time" in k for k in t.replay.data)


# ---------------------------------------------------------------------------------------------
# Networks and buffers sized from the engine's shape metadata
# ---------------------------------------------------------------------------------------------


def test_networks_and_buffers_are_sized_from_the_engine_layout():
    layout = json.loads((REPO / "crates/oal-contract/fixtures/layout.json").read_text())
    shapes = {k: tuple(v) for k, v in oal_engine.shapes().items()}
    for blk in layout["blocks"]:
        assert tuple(blk["shape"]) == shapes[blk["name"]]
    names = oal_engine.feature_names()
    net = build_net(0, 64, False, 32, shapes=shapes)
    flat = int(np.prod(shapes["self_job"]) + np.prod(shapes["peers"]) + np.prod(shapes["history"]))
    assert net.context[0].in_features == flat == context_dim(shapes)
    assert net.scorer[0].in_features == 64 + shapes["candidates"][1]
    rnet = build_net(0, 64, True, 32, feature_names=names, shapes=shapes)
    col = history_presence_column(names, shapes)
    assert col == list(names["history"]).index("present")
    assert int(rnet.presence_col) == col
    assert rnet.gru.input_size == shapes["history"][1]
    from oal.rl.ddqn import Replay

    r = Replay(4, shapes)
    assert r.data["candidates"].shape == (4, *shapes["candidates"])
    assert r.data["boot_valid"].shape == (4, *shapes["valid"])


def test_the_rl_package_holds_no_literal_layout_width():
    widths = {str(int(np.prod(v))) for v in oal_engine.shapes().values()} | {
        str(v[-1]) for v in oal_engine.shapes().values()
    }
    widths -= {"3", "8", "4"}  # key width, menu size and peer slots are also ordinary numbers
    pattern = re.compile(r"(?<![\w.])(" + "|".join(sorted(widths)) + r")(?![\w.])")
    for path in sorted((REPO / "python/oal/rl").glob("*.py")):
        code = "\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
        hits = pattern.findall(code)
        assert not hits, (path.name, hits)


# ---------------------------------------------------------------------------------------------
# Checkpoint restart equivalence and incomplete runs
# ---------------------------------------------------------------------------------------------


@needs_bin
def test_checkpoint_restart_is_equivalent_for_every_method(tmp_path):
    res = P.restart_check(tmp_path, OAL_BIN, waves=2)
    assert res["equivalent"], res
    assert res["evidence"] == "harness check"


@needs_bin
def test_a_capped_run_is_incomplete_unevaluated_and_resumes_to_the_same_result(tmp_path):
    parents = P.evaluation_parents("harness", 4)
    kw = {
        "mode": "harness",
        "budget": 3000,
        "eval_parents": parents,
        "oal_bin": OAL_BIN,
        "log": lambda *_: None,
    }
    whole = P.train_run("ddqn", 3999, out=tmp_path / "whole", **kw)
    assert whole["status"] == "complete" and whole["transitions"] >= 3000

    ticks = iter([0.0, 0.0] + [1e18] * 10_000)
    cut = P.train_run(
        "ddqn", 3999, out=tmp_path / "cut", deadline=1.0, clock=lambda: next(ticks), **kw
    )
    assert cut["status"] == "incomplete" and cut["waves"] == 2
    assert not (tmp_path / "cut" / "eval_final.jsonl").exists()
    assert not (tmp_path / "cut" / "checkpoints" / "final.pt").exists()
    resumed = P.train_run("ddqn", 3999, out=tmp_path / "cut", **kw)
    assert resumed["status"] == "complete" and resumed["restarts"] == 1

    def strip(rows):
        return [{k: v for k, v in r.items() if k != "wall_s"} for r in rows]

    a = P.read_jsonl(tmp_path / "whole" / "metrics.jsonl")
    b = P.read_jsonl(tmp_path / "cut" / "metrics.jsonl")
    assert strip(a) == strip(b)
    for tag in ("init", "final"):
        ea = P.read_jsonl(tmp_path / "whole" / f"eval_{tag}.jsonl")
        eb = P.read_jsonl(tmp_path / "cut" / f"eval_{tag}.jsonl")
        assert [r["digest"] for r in ea] == [r["digest"] for r in eb]
    for k in ("transitions", "episodes", "waves", "gradient_updates", "overshoot"):
        assert whole[k] == resumed[k], k


@needs_bin
def test_a_run_launched_again_after_its_training_finished_counts_no_restart(tmp_path):
    """A block launched again runs every method again. A method whose training had finished
    (final checkpoint written) redoes none of it, so it is no restart: neither after a
    complete run nor after a kill during its evaluation."""
    kw = {
        "mode": "harness",
        "budget": 3000,
        "eval_parents": P.evaluation_parents("harness", 4),
        "oal_bin": OAL_BIN,
        "log": lambda *_: None,
    }
    out = tmp_path / "run"
    first = P.train_run("ddqn", 3999, out=out, **kw)
    assert first["status"] == "complete" and first["restarts"] == 0
    again = P.train_run("ddqn", 3999, out=out, **kw)
    assert again["status"] == "complete" and again["restarts"] == 0
    # Killed during the evaluation: the final evaluation and the summary were never written.
    (out / "eval_final.jsonl").unlink()
    (out / "summary.json").unlink()
    after_kill = P.train_run("ddqn", 3999, out=out, **kw)
    assert after_kill["status"] == "complete" and after_kill["restarts"] == 0
    for k in ("transitions", "waves", "gradient_updates"):
        assert after_kill[k] == first[k], k


def _same_state(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_state(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b


@needs_bin
def test_a_trainer_killed_while_writing_resumes_to_the_uninterrupted_rows_and_checkpoint(
    tmp_path, monkeypatch
):
    """A trainer killed partway through a metrics line resumes from its checkpoint: the cut
    line and the rows written past the checkpoint are dropped and recomputed, so the run ends
    with exactly the uninterrupted run's rows (but their wall times), checkpoint and
    evaluation. A kill while the final checkpoint was copied, or between the first checkpoint
    and its progress file, is resumed too. A bad line before the last is still refused."""
    parents = P.evaluation_parents("harness", 4)
    kw = {
        "mode": "harness",
        "budget": 3000,
        "eval_parents": parents,
        "oal_bin": OAL_BIN,
        "log": lambda *_: None,
    }
    whole = P.train_run("ddqn", 3999, out=tmp_path / "whole", **kw)
    assert whole["status"] == "complete" and whole["waves"] >= 4
    lines = (tmp_path / "whole" / "metrics.jsonl").read_bytes().splitlines(keepends=True)

    def strip(rows):
        return [{k: v for k, v in r.items() if k != "wall_s"} for r in rows]

    def cut_at_wave_2(name):
        ticks = iter([0.0, 0.0] + [1e18] * 10_000)
        cut = P.train_run(
            "ddqn", 3999, out=tmp_path / name, deadline=1.0, clock=lambda: next(ticks), **kw
        )
        assert cut["status"] == "incomplete" and cut["waves"] == 2
        return tmp_path / name / "metrics.jsonl"

    # Killed in wave 4's row, after wave 3's row was written past the wave-2 checkpoint.
    metrics = cut_at_wave_2("cut")
    with metrics.open("ab") as fh:
        fh.write(lines[2] + lines[3][: len(lines[3]) // 2])
    # Killed while the final checkpoint was copied: the copy is never left as final.pt.
    real_copy = P.shutil.copyfile

    class Killed(Exception):
        pass

    def killed_copy(src, dst):
        Path(dst).write_bytes(Path(src).read_bytes()[:100])
        raise Killed

    monkeypatch.setattr(P.shutil, "copyfile", killed_copy)
    with pytest.raises(Killed):
        P.train_run("ddqn", 3999, out=tmp_path / "cut", **kw)
    monkeypatch.setattr(P.shutil, "copyfile", real_copy)
    assert not (tmp_path / "cut" / "eval_final.jsonl").exists()
    resumed = P.train_run("ddqn", 3999, out=tmp_path / "cut", **kw)
    assert resumed["status"] == "complete"
    a = P.read_jsonl(tmp_path / "whole" / "metrics.jsonl")
    b = P.read_jsonl(tmp_path / "cut" / "metrics.jsonl")
    assert strip(a) == strip(b) and len(b) == whole["waves"]
    assert (tmp_path / "cut" / "metrics.jsonl").read_bytes().endswith(b"\n")
    for tag in ("init", "final", "latest"):
        sa = torch.load(tmp_path / "whole" / "checkpoints" / f"{tag}.pt", weights_only=False)
        sb = torch.load(tmp_path / "cut" / "checkpoints" / f"{tag}.pt", weights_only=False)
        assert _same_state(sa, sb), tag
    for tag in ("init", "final"):
        ea = (tmp_path / "whole" / f"eval_{tag}.jsonl").read_bytes()
        assert ea == (tmp_path / "cut" / f"eval_{tag}.jsonl").read_bytes(), tag
    for k in ("transitions", "episodes", "waves", "gradient_updates", "training_totals"):
        assert whole[k] == resumed[k], k

    # Killed between the first checkpoint and its progress file: the resume still starts.
    cut_at_wave_2("noprogress")
    (tmp_path / "noprogress" / "progress.json").unlink()
    again = P.train_run("ddqn", 3999, out=tmp_path / "noprogress", **kw)
    b = P.read_jsonl(tmp_path / "noprogress" / "metrics.jsonl")
    assert again["status"] == "complete" and strip(a) == strip(b)

    # A bad line anywhere but at the end is refused, not skipped.
    metrics = cut_at_wave_2("bad")
    body = metrics.read_bytes().splitlines(keepends=True)
    metrics.write_bytes(body[0][:20] + b"\n" + b"".join(body[1:]))
    with pytest.raises(ValueError, match="line 1 "):
        P.train_run("ddqn", 3999, out=tmp_path / "bad", **kw)


@needs_bin
def test_resume_refuses_a_different_fingerprint(tmp_path):
    parents = P.evaluation_parents("harness", 2)
    P.train_run("ippo", 3999, "harness", tmp_path, 1, parents, oal_bin=OAL_BIN, log=lambda *_: None)
    with pytest.raises(RuntimeError, match="fingerprint"):
        P.train_run(
            "ippo", 3999, "harness", tmp_path, 2, parents, oal_bin=OAL_BIN, log=lambda *_: None
        )


def _single_slot(text, controlled, rule, seed):
    """The pre-mixing path: one single-slot native engine per parent."""
    kwargs = {"controlled": controlled, "workers": 1}
    if rule:
        kwargs["overrides"] = {"policy.default": rule}
    env = oal_engine.BatchEnv(text, 1, **kwargs)
    return env, env.reset(np.array([seed], np.uint64))


@needs_bin
def test_mixture_slots_match_single_slot_engines(source):
    """A wave is one native BatchEnv with one manifest per slot. Over 208 integration parents
    (13 waves of 16, every condition) each slot must equal the single-slot engine of its own
    manifest: the scenario (physics) digest, the chain digest and every outcome column, with
    the learner's roles under the rule inside Rust and with the island controlled by random
    valid choices (same rows, keys apart from the slot, and applied actions at every step)."""
    rule = P.rstar_spec()
    seeds = list(range(1000, 1208))
    for w in range(0, len(seeds), 16):
        wave = seeds[w : w + 16]
        env = MixtureEnv(16, source, controlled=[], rule=rule, step_workers=2)
        assert len(env.reset(wave)) == 0
        mixed = env.outcomes()
        assert [int(e) for e in mixed["episode"]] == list(range(16))
        texts = source.get_many([(*env.spec_of(s), s) for s in wave])
        for i, (text, s) in enumerate(zip(texts, wave)):
            one, b = _single_slot(text, [], rule, s)
            assert len(b) == 0
            assert env.physics_digests[i] == one.physics_digest
            ref = one.outcomes()
            for k, v in ref.items():
                if k in ("episode", "seed"):  # MixtureEnv labels these itself
                    continue
                assert repr(mixed[k][i]) == repr(v[0]), (k, s)
            assert str(mixed["digest"][i]) == str(ref["digest"][0])
            assert int(mixed["seed"][i]) == int(ref["seed"][0]) == s

    # Controlled island, random valid choices: step for step against the single-slot engines.
    wave = seeds[:16]
    env = MixtureEnv(16, source, rule=rule, step_workers=2)
    texts = source.get_many([(*env.spec_of(s), s) for s in wave])
    singles = [_single_slot(t, list(ISLAND), rule, s) for t, s in zip(texts, wave)]
    refs = [one for one, _ in singles]
    cur = [b for _, b in singles]
    batch = env.reset(wave)
    pol = RandomValidPolicy(11)
    while len(batch):
        rows = [len(b) for b in cur]
        assert len(batch) == sum(rows)
        start = 0
        for i, b in enumerate(cur):
            sl = slice(start, start + rows[i])
            assert (batch.keys[sl, 0] == i).all()
            assert np.array_equal(batch.keys[sl, 1:], np.asarray(b.keys)[:, 1:])
            for k in ("self_job", "peers", "history", "candidates", "valid", "time_us"):
                assert np.array_equal(getattr(batch, k)[sl], np.asarray(getattr(b, k))), k
            start += rows[i]
        choices = pol.act(batch)
        start, applied = 0, []
        for i, one in enumerate(refs):
            if rows[i]:
                cur[i] = one.step(choices[start : start + rows[i]])
                applied.append(np.asarray(one.last_applied, np.int16))
            start += rows[i]
        batch = env.step(choices)
        assert np.array_equal(env.last_applied, np.concatenate(applied))
    out = env.outcomes()
    for i, one in enumerate(refs):
        assert str(out["digest"][i]) == str(one.outcomes()["digest"][0])


@needs_bin
def test_native_generator_matches_oal_episode():
    """`oal_engine.SplitFamilies` prints exactly what `oal episode` prints, byte for byte, over
    208 integration parents covering every primary condition."""
    if not hasattr(oal_engine, "SplitFamilies"):
        pytest.skip("the native module has no in-process generator")
    native = ManifestSource(OAL_BIN, generator="native")
    binary = ManifestSource(OAL_BIN, generator="oal", workers=4)
    assert native.generator == "native" and binary.generator == "oal"
    keys = [(*PRIMARY_CONDITIONS[condition_of(s)], s) for s in range(1000, 1208)]
    assert {k[:2] for k in keys} == set(PRIMARY_CONDITIONS)
    try:
        assert native.get_many(keys) == binary.get_many(keys)
    finally:
        native.close()
        binary.close()
