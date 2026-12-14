"""The RL command-line entry point writes a complete run directory."""

import json

import torch

from oal.train import rl as rl_cli
from oal.train.common import MOCK_NOTICE, parse_seeds

torch.set_num_threads(2)


def test_cli_run_directory_and_budget(tmp_path):
    out = tmp_path / "run"
    rc = rl_cli.main(
        [
            "--algo",
            "ddqn",
            "--episodes",
            "64",
            "--transitions",
            "500",
            "--seed",
            "4",
            "--out",
            str(out),
            "--backend",
            "mock",
            "--episodes-per-wave",
            "4",
            "--eval-seeds",
            "0:8",
            "--quiet",
            "--set",
            "learning_starts=50",
        ]
    )
    assert rc == 0
    for name in (
        "config.json",
        "metrics.jsonl",
        "summary.json",
        "eval.jsonl",
        "checkpoints/latest.pt",
    ):
        assert (out / name).exists(), name
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["backend"] == "mock" and cfg["notice"] == MOCK_NOTICE
    assert cfg["config"]["learning_starts"] == 50
    s = json.loads((out / "summary.json").read_text())
    assert s["transitions"] >= 500 and s["overshoot"] == s["transitions"] - 500
    assert s["notice"] == MOCK_NOTICE
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == s["waves"]
    evals = [json.loads(x) for x in (out / "eval.jsonl").read_text().splitlines()]
    assert {e["policy"] for e in evals} == {"ddqn", "rule", "random"}
    assert sorted(e["seed"] for e in evals if e["policy"] == "ddqn") == list(range(8))

    # Resume into the same directory with a larger budget.
    rc = rl_cli.main(
        [
            "--algo",
            "ddqn",
            "--episodes",
            "64",
            "--transitions",
            "900",
            "--seed",
            "4",
            "--out",
            str(out),
            "--backend",
            "mock",
            "--eval-seeds",
            "0:4",
            "--quiet",
            "--no-baselines",
            "--resume",
            str(out / "checkpoints" / "latest.pt"),
        ]
    )
    assert rc == 0
    s2 = json.loads((out / "summary.json").read_text())
    assert s2["transitions"] >= 900 and s2["waves"] > s["waves"]


def test_parse_seeds():
    assert parse_seeds("0:3,10") == [0, 1, 2, 10]
