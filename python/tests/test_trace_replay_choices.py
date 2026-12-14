"""The Python side of `oal trace replay`: a split24 episode driven by a rule through the Python
batch environment writes its `oal.choices/1` file, `oal trace replay` re-runs it with capture on
to the same chain head, and `oal trace verify --expect` binds the exported trace to the batch
digest. Needs the native module and the `oal` binary (OAL_BIN or CARGO_TARGET_DIR/release/oal)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from oal.choices import CHOICES_SCHEMA, choice_plans, override_strings, write_choices
from oal.env import collect_episodes, make_env, native_available
from oal.rl.mixture import find_oal_bin

REPO = Path(__file__).resolve().parents[2]
SPLIT24 = REPO / "scenarios" / "split24.toml"
OAL = find_oal_bin()

pytestmark = [
    pytest.mark.skipif(not native_available(), reason="oal_engine is not built"),
    pytest.mark.skipif(OAL is None, reason="the oal binary is not built (OAL_BIN)"),
]


def test_override_strings_match_the_native_module():
    assert override_strings({"b.x": True, "a.y": 12, "c": "edf_pull"}) == [
        "a.y=12",
        "b.x=true",
        "c=edf_pull",
    ]
    assert override_strings(None) == []


@pytest.mark.parametrize(("controlled", "rule"), [("all", "greedy_pull"), (["E"], "edf_pull")])
def test_a_rule_driven_batch_episode_replays_to_its_digest(tmp_path, controlled, rule):
    overrides = {"policy.default": "greedy_pull"}
    env = make_env(
        SPLIT24, 1, controlled=controlled, workers=1, backend="native", overrides=overrides
    )

    # The rule answers through Python on every controlled row; abstain on one row per
    # episode so the file must carry the submitted -1, not the applied fallback.
    state = {"abstained": False}

    def act(batch):
        c = np.asarray(env.rule_choices(rule), np.int16)
        if not state["abstained"] and len(c):
            c[0] = -1
            state["abstained"] = True
        return c, {}

    ro = collect_episodes(env, act, [7])
    assert len(ro.outcomes) == 1 and ro.num_transitions > 0
    assert int(np.sum(ro.transitions.proposed == -1)) == 1
    (plan,) = choice_plans(ro, SPLIT24, controlled=controlled, overrides=overrides)
    assert plan["schema"] == CHOICES_SCHEMA and plan["seed"] == 7 and plan["episode"] == 0
    assert plan["controlled"] == (None if controlled == "all" else controlled)
    assert len(plan["choices"]) == ro.num_transitions
    digest = plan["digest"]
    assert len(digest) == 64

    path = write_choices(tmp_path / "choices.json", plan)
    assert json.loads(path.read_text()) == plan
    out = tmp_path / "trace"
    rep = subprocess.run(
        [str(OAL), "trace", "replay", str(path), "--out", str(out)],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert rep.returncode == 0, rep.stderr + rep.stdout
    header = json.loads((out / "header.json").read_text())
    head = header.get("chain_head") or header.get("digest")
    assert head == digest, header
    ver = subprocess.run(
        [str(OAL), "trace", "verify", str(out), "--expect", digest],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ver.returncode == 0, ver.stderr + ver.stdout

    # A changed choice leaves the recorded run: the replay refuses to write a trace.
    bad = dict(plan, choices=[dict(c) for c in plan["choices"]])
    i = next(k for k, c in enumerate(bad["choices"]) if c["choice"] >= 0)
    bad["choices"][i]["choice"] = -1 if bad["choices"][i]["choice"] != -1 else 0
    bad_path = write_choices(tmp_path / "bad.json", bad)
    rep2 = subprocess.run(
        [str(OAL), "trace", "replay", str(bad_path), "--out", str(tmp_path / "bad")],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert rep2.returncode != 0
    assert not (tmp_path / "bad" / "header.json").exists()
