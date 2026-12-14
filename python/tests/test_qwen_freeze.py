"""Frozen manifest and the fail-closed preflight checklist."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest
from qwen_helpers import LAMBDA_DIR, demo_row, lambda_module

from oal.qwen.canonical import canonical_sha256
from oal.qwen.dataset import build, write

freeze = lambda_module("freeze")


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
