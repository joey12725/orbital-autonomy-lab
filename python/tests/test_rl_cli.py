"""The RL command-line entry point writes a complete run directory."""

import json

import numpy as np
import pytest
import torch

from oal.env import demo_seeds, env_factory
from oal.rl import DDQNConfig, DDQNTrainer, run_training
from oal.train import ranker as ranker_cli
from oal.train import rl as rl_cli
from oal.train.common import MOCK_NOTICE, parse_seeds

torch.set_num_threads(2)


def labelled(line: dict) -> bool:
    return line.get("backend") == "mock" and line.get("notice") == MOCK_NOTICE


def test_cli_run_directory_and_budget(tmp_path, capsys):
    out = tmp_path / "run"
    rc = rl_cli.main(
        [
            "--algo",
            "ddqn",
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
            "--set",
            "learning_starts=50",
        ]
    )
    assert rc == 0
    printed = capsys.readouterr().out
    wave_lines = [json.loads(x) for x in printed.splitlines() if x.startswith('{"')]
    assert wave_lines and all(labelled(x) for x in wave_lines), "every wave line is labelled"
    final = json.loads(printed[printed.index("{\n") :])
    assert labelled(final), "the printed evaluation carries the notice"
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
    assert s["stopping_rule"] == "transitions"
    assert s["notice"] == MOCK_NOTICE
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == s["waves"]
    assert all(labelled(json.loads(x)) for x in lines)
    evals = [json.loads(x) for x in (out / "eval.jsonl").read_text().splitlines()]
    assert all(labelled(e) for e in evals)
    assert {e["policy"] for e in evals} == {"ddqn", "rule", "random"}
    assert sorted(e["seed"] for e in evals if e["policy"] == "ddqn") == list(range(8))

    # Resume into the same directory with a larger budget.
    rc = rl_cli.main(
        [
            "--algo",
            "ddqn",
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


def test_transition_budget_is_the_only_stopping_rule(tmp_path):
    """Episode length depends on the policy, so an episode cap would stop methods
    at different transition counts. Both budgets together are refused."""
    f = env_factory(backend="mock")
    with pytest.raises(ValueError, match="not both"):
        DDQNTrainer(f, DDQNConfig(max_episodes=8, max_transitions=10_000), seed=0)
    with pytest.raises(SystemExit):
        rl_cli.main(
            ["--algo", "ippo", "--episodes", "8", "--transitions", "400", "--seed", "0"]
            + ["--out", str(tmp_path / "x"), "--backend", "mock", "--quiet"]
        )
    with pytest.raises(SystemExit):  # one budget is required
        rl_cli.main(["--algo", "ippo", "--seed", "0", "--out", str(tmp_path / "y")])
    t = DDQNTrainer(f, DDQNConfig(episodes_per_wave=4, max_transitions=600), seed=0)
    m = run_training(t)
    last_wave = m["history"][-1]["transitions"] - m["history"][-2]["transitions"]
    assert 600 <= m["transitions"] < 600 + last_wave


def test_families_share_default_evaluation_seeds():
    """RL and ranker results pair seed by seed by default, and the ranker's
    demonstrations never use an evaluation seed."""
    rl_eval = rl_cli.build_parser().get_default("eval_seeds")
    rk = ranker_cli.build_parser()
    assert rk.get_default("eval_seeds") == rl_eval
    demo = demo_seeds(parse_seeds(rk.get_default("demo_episodes")))
    assert not set(demo.tolist()) & set(parse_seeds(rl_eval))
    assert np.all(demo >= np.uint64(1 << 63))
    # The default indices lie past the program's registered demonstration stream.
    from oal.program import seeds as registry

    reg = registry.load()
    stream = next(e for e in reg["stream"] if e["name"] == "demonstrations")
    assert min(parse_seeds(rk.get_default("demo_episodes"))) >= int(stream["stop"])
