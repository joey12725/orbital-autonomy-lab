"""Frozen manifest and the fail-closed preflight checklist."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime

import pytest
from qwen_helpers import LAMBDA_DIR, REHEARSAL_HOST_ENV, demo_row, lambda_module

from oal.qwen.canonical import canonical_sha256
from oal.qwen.dataset import build, write

freeze = lambda_module("freeze")
budget = lambda_module("budget")
mock_mod = lambda_module("mock_lambda")
KEY = "preflight-key-not-a-secret"


@pytest.fixture
def frozen(tmp_path):
    rows = [demo_row(f"p{i}", 0) for i in range(12)]
    write(build(list(enumerate(rows, 1)), max_length=10_000), tmp_path / "data")
    cfg = json.loads((LAMBDA_DIR / "configs" / "qwen3.5-2b.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(cfg, indent=2))
    manifest = tmp_path / "manifest.json"
    freeze.write(tmp_path / "config.json", tmp_path / "data", manifest, rehearsal=True)
    return tmp_path, manifest


def test_canonical_hash_matches_the_package(frozen):
    obj = {"b": [1, 2.5, None], "a": {"é": True}}
    assert freeze.canonical_sha256(obj) == canonical_sha256(obj)
    tmp, manifest = frozen
    m = json.loads(manifest.read_text())
    cfg = json.loads((tmp / "config.json").read_text())
    assert m["config"]["canonical_sha256"] == canonical_sha256(cfg)
    assert m["config"]["pinned"] is False
    assert set(m["lockfiles"]) == {
        "python/uv.lock",
        "Cargo.lock",
        "jobs/lambda/requirements-gpu.txt",
    }


def test_verify_detects_changed_data_config_and_rehearsal_use(frozen):
    tmp, manifest = frozen
    assert freeze.verify(manifest, allow_rehearsal=True) == []
    real = freeze.verify(manifest, allow_rehearsal=False)
    assert any("rehearsal" in p for p in real)
    assert any("TODO-PIN" in p for p in real)

    cfg = json.loads((tmp / "config.json").read_text())
    cfg["optim"]["lr"] = 0.001
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
    assert any("config" in p for p in freeze.verify(manifest, allow_rehearsal=True))

    with open(tmp / "data" / "dev.jsonl", "a") as f:
        f.write("\n")
    assert any("does not match" in p for p in freeze.verify(manifest, allow_rehearsal=True))


def test_real_freeze_refuses_unpinned_config(frozen, monkeypatch):
    tmp, _ = frozen
    monkeypatch.setattr(
        freeze, "git_state", lambda: {"revision": "0" * 40, "dirty": False, "dirty_paths": []}
    )
    with pytest.raises(freeze.FreezeError, match="TODO-PIN"):
        freeze.write(tmp / "config.json", tmp / "data", tmp / "m.json", rehearsal=False)
    cfg = json.loads((tmp / "config.json").read_text())
    cfg["model"].update(id="Org/Model", revision="a" * 40)
    (tmp / "config.json").write_text(json.dumps(cfg))
    m = freeze.write(tmp / "config.json", tmp / "data", tmp / "m.json", rehearsal=False)
    assert m["config"]["pinned"] and not m["rehearsal"]
    assert freeze.verify(tmp / "m.json") == []


def test_on_instance_verify_uses_revision_file_and_code_hash(frozen, tmp_path_factory):
    tmp, manifest = frozen
    root = tmp_path_factory.mktemp("instance")
    for rel in freeze.CODE_ROOTS + freeze.LOCKFILES:
        src = freeze.REPO / rel
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
                "__pycache__", "frozen", "runs"))  # fmt: skip
        else:
            shutil.copy2(src, dst)
    args = {"root": root, "config": tmp / "config.json", "data": tmp / "data", "on_instance": True}
    assert any("REVISION" in p for p in freeze.verify(manifest, allow_rehearsal=True, **args))
    rev = json.loads(manifest.read_text())["git"]["revision"]
    (root / "REVISION").write_text(rev + "\n")
    assert freeze.verify(manifest, allow_rehearsal=True, **args) == []
    (root / "jobs" / "lambda" / "budget.py").write_text("# tampered\n")
    assert "job code differs from the frozen code hash" in freeze.verify(
        manifest, allow_rehearsal=True, **args
    )


def test_preflight_fails_closed_without_key_or_pins(frozen, tmp_path):
    tmp, manifest = frozen
    rental = json.loads((LAMBDA_DIR / "rental.example.json").read_text())
    rental["config"] = str(tmp / "config.json")
    rental["export_dir"] = str(tmp_path / "export")
    (tmp_path / "rental.json").write_text(json.dumps(rental))
    env = {k: v for k, v in os.environ.items() if k != "LAMBDA_API_KEY"}
    out = subprocess.run(
        [sys.executable, str(LAMBDA_DIR / "preflight.py"), "--rental", str(tmp_path / "rental.json"),
         "--manifest", str(manifest), "--run-dir", str(tmp_path / "run")],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert out.returncode == 1
    report = json.loads((tmp_path / "run" / "preflight.json").read_text())
    failed = {i["item"] for i in report["items"] if not i["ok"]}
    assert {
        "rental fields pinned",
        "frozen manifest verifies",
        "rental config is the frozen, pinned config",
        "API key in environment",
        "budget plan inside $20 compute and $25 all-in",
    } <= failed
    assert not (tmp_path / "run" / "plan.json").exists()
    assert "PREFLIGHT FAILED" in out.stderr


def test_branch_or_tag_revision_and_invalid_configs_are_refused_at_the_desk(frozen):
    tmp, _ = frozen
    real_git = {"revision": "0" * 40, "dirty": False, "dirty_paths": []}
    cfg = json.loads((tmp / "config.json").read_text())
    for rev in ("main", "local", "v1.0", "A" * 40):
        cfg["model"].update(id="Org/Model", revision=rev)
        (tmp / "config.json").write_text(json.dumps(cfg))
        assert freeze.config_entry(tmp / "config.json", freeze.REPO)["pinned"] is False, rev
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(freeze, "git_state", lambda: real_git)
        with pytest.raises(freeze.FreezeError, match="40-character"):
            freeze.write(tmp / "config.json", tmp / "data", tmp / "m.json", rehearsal=False)
        cfg["model"].update(revision="a" * 40, backend="vllm")
        (tmp / "config.json").write_text(json.dumps(cfg))
        with pytest.raises(freeze.FreezeError, match="model.backend"):
            freeze.write(tmp / "config.json", tmp / "data", tmp / "m.json", rehearsal=False)
        with pytest.raises(freeze.FreezeError, match="model.backend"):
            freeze.write(tmp / "config.json", tmp / "data", tmp / "m.json", rehearsal=True)


# --- preflight against the mock API ----------------------------------------------


def preflight_rental(tmp, tmp_path, api_base: str, **over) -> object:
    rental = json.loads((LAMBDA_DIR / "rental.example.json").read_text())
    rental.update(
        {
            "config": str(tmp / "config.json"),
            "region": "us-test-1",
            "ssh_key_name": "k",
            "api_base": api_base,
            "export_dir": str(tmp_path / "export"),
            "min_training_minutes": 1,
            "quote": {"rate_usd_per_hour": "1.09", "quoted_at_utc": datetime.now(UTC).isoformat()},
            "tax_rate": "0.08",
            "prior_spend": {"compute_usd": "19.80", "all_in_usd": "21.40", "includes_runs": []},
            "reserves_minutes": {"startup": 1, "export": 1, "teardown": 2},
        }
    )
    rental.update(over)
    path = tmp_path / "rental.json"
    path.write_text(json.dumps(rental))
    return path


def run_preflight(rental, manifest, run_dir, *flags):
    env = dict(os.environ, LAMBDA_API_KEY=KEY, **REHEARSAL_HOST_ENV)
    out = subprocess.run(
        [sys.executable, str(LAMBDA_DIR / "preflight.py"), "--rental", str(rental),
         "--manifest", str(manifest), "--run-dir", str(run_dir), *flags],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    report = json.loads((run_dir / "preflight.json").read_text())
    return out, {i["item"]: i for i in report["items"]}


STRAY = "provider API reachable, no stray instances"
RATE = "listed rate equals the quoted rate"
BUDGET = "budget plan inside $20 compute and $25 all-in"


def test_online_preflight_refuses_stray_instances_and_a_changed_rate(frozen, tmp_path):
    tmp, manifest = frozen
    with mock_mod.MockLambda(KEY) as mock:
        rental = preflight_rental(tmp, tmp_path, mock.url)
        out, items = run_preflight(rental, manifest, tmp_path / "ok", "--online", "--rehearsal")
        assert out.returncode == 0, out.stdout + out.stderr
        assert items[STRAY]["ok"] and items[RATE]["ok"]

        mock.state.add_instance("forgotten-from-last-week")
        quote = {"rate_usd_per_hour": "1.10", "quoted_at_utc": datetime.now(UTC).isoformat()}
        rental = preflight_rental(tmp, tmp_path, mock.url, quote=quote)
        out, items = run_preflight(rental, manifest, tmp_path / "bad", "--online", "--rehearsal")
    assert out.returncode == 1 and not (tmp_path / "bad" / "plan.json").exists()
    assert not items[STRAY]["ok"] and "forgotten-from-last-week" in items[STRAY]["detail"]
    assert not items[RATE]["ok"] and "$1.09/h" in items[RATE]["detail"]


def test_rehearsal_preflight_requires_a_loopback_api_and_never_contacts_another(frozen, tmp_path):
    tmp, manifest = frozen
    rental = preflight_rental(tmp, tmp_path, "https://cloud.example.invalid/api/v1")
    out, items = run_preflight(rental, manifest, tmp_path / "run", "--online", "--rehearsal")
    assert out.returncode == 1
    assert not items["API base is safe"]["ok"] and "loopback" in items["API base is safe"]["detail"]
    assert not items[STRAY]["ok"] and "not contacted" in items[STRAY]["detail"]


def test_preflight_adds_unreconciled_ledger_runs_to_prior_spend(frozen, tmp_path):
    tmp, manifest = frozen
    rental = preflight_rental(tmp, tmp_path, "http://127.0.0.1:9/api/v1")
    out, items = run_preflight(rental, manifest, tmp_path / "first", "--rehearsal")
    assert out.returncode == 0, out.stdout + out.stderr
    plan = json.loads((tmp_path / "first" / "plan.json").read_text())
    assert plan["ledger"]["unreconciled_runs"] == []

    # The first rental launched and spent its plan; prior_spend was not updated.
    entry = budget.ledger_entry("oal-earlier", "planned", plan, plan["max_billable_minutes"],
                                unix=time.time() - 600, rehearsal=True)  # fmt: skip
    budget.append_ledger(tmp_path / "export" / "ledger.jsonl", entry)
    out, items = run_preflight(rental, manifest, tmp_path / "second", "--rehearsal")
    assert out.returncode == 1 and not items[BUDGET]["ok"], items[BUDGET]
    assert not (tmp_path / "second" / "plan.json").exists()

    # Once prior_spend includes that run, the operator lists it and may plan again.
    prior = {"compute_usd": "19.80", "all_in_usd": "21.40", "includes_runs": ["oal-earlier"]}
    rental = preflight_rental(tmp, tmp_path, "http://127.0.0.1:9/api/v1", prior_spend=prior)
    out, items = run_preflight(rental, manifest, tmp_path / "third", "--rehearsal")
    assert out.returncode == 0, items[BUDGET]


def test_real_preflight_refuses_a_branch_name_revision(frozen, tmp_path):
    tmp, _ = frozen
    cfg = json.loads((tmp / "config.json").read_text())
    cfg["model"].update(id="Org/Model", revision="main")
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
    manifest = tmp_path / "manifest.json"
    freeze.write(tmp / "config.json", tmp / "data", manifest, rehearsal=True)
    rental = preflight_rental(tmp, tmp_path, "https://cloud.example.invalid/api/v1")
    out, items = run_preflight(rental, manifest, tmp_path / "run")
    item = items["rental config is the frozen, pinned config"]
    assert out.returncode == 1 and not item["ok"]
    assert "40-character" in item["detail"]
