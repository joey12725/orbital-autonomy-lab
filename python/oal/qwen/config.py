"""Frozen training configuration: loading, validation and hashing.

Configurations live in `jobs/lambda/configs/` as JSON. Every hyperparameter the
trainer uses comes from the file. The Hugging Face repository ID and revision
are required fields. They ship as `TODO-PIN` and must be replaced with a
verified repository and a 40-character commit hash at rental time; validation
for launch fails until they are.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from oal.qwen.canonical import canonical_sha256

CONFIG_SCHEMA = "oal.qwen.train/1"
TODO_MARK = "TODO-PIN"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
BACKENDS = ("transformers", "unsloth")
LORA_TARGET_UNIVERSE = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "jobs" / "lambda" / "configs"


class ConfigError(ValueError):
    pass


def load(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: not a JSON object")
    return cfg


def config_sha256(cfg: dict) -> str:
    return canonical_sha256(cfg)


def _get(cfg: dict, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(dotted)
        cur = cur[part]
    return cur


def _is_int(v: Any, lo: int = 0) -> bool:
    return type(v) is int and v >= lo


def _is_num(v: Any, lo: float = 0.0, strict: bool = False) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return v > lo if strict else v >= lo


def unpinned_fields(cfg: dict) -> list[str]:
    out = []
    for key in ("model.id", "model.revision"):
        try:
            value = _get(cfg, key)
        except KeyError:
            out.append(key)
            continue
        if not isinstance(value, str) or not value or TODO_MARK in value:
            out.append(key)
    return out


def validate(cfg: dict, *, for_launch: bool) -> list[str]:
    """Return every problem with a training configuration. Empty means valid."""
    errors: list[str] = []

    def need(dotted: str, ok, what: str) -> None:
        try:
            value = _get(cfg, dotted)
        except KeyError:
            errors.append(f"{dotted}: missing")
            return
        if not ok(value):
            errors.append(f"{dotted}: {what}, got {value!r}")

    need("schema", lambda v: v == CONFIG_SCHEMA, f"must be {CONFIG_SCHEMA}")
    need("name", lambda v: isinstance(v, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]*", v), "slug")
    need("model.id", lambda v: isinstance(v, str) and v, "required string")
    need("model.revision", lambda v: isinstance(v, str) and v, "required string")
    need("model.backend", lambda v: v in BACKENDS, f"one of {BACKENDS}")
    need("model.trust_remote_code", lambda v: v is False, "must be false")
    need("chat.end_of_turn", lambda v: isinstance(v, str) and v, "non-empty string")
    need("chat.template_kwargs", lambda v: isinstance(v, dict), "object")
    need("lora.r", lambda v: _is_int(v, 1), "positive integer")
    need("lora.alpha", lambda v: _is_num(v, 0, strict=True), "positive number")
    need("lora.dropout", lambda v: _is_num(v) and v < 1, "in [0, 1)")
    need(
        "lora.allowlist",
        lambda v: isinstance(v, list) and v and set(v) <= LORA_TARGET_UNIVERSE,
        f"non-empty subset of {sorted(LORA_TARGET_UNIVERSE)}",
    )
    need(
        "lora.require",
        lambda v: isinstance(v, list) and set(v) <= set(cfg.get("lora", {}).get("allowlist", [])),
        "subset of lora.allowlist",
    )
    need("lora.exclude_substrings", lambda v: isinstance(v, list), "list of strings")
    need("optim.lr", lambda v: _is_num(v, 0, strict=True), "positive number")
    need("optim.betas", lambda v: isinstance(v, list) and len(v) == 2, "two numbers")
    need("optim.eps", lambda v: _is_num(v, 0, strict=True), "positive number")
    need("optim.weight_decay", lambda v: _is_num(v), "non-negative number")
    need("optim.max_grad_norm", lambda v: _is_num(v, 0, strict=True), "positive number")
    need(
        "optim.schedule", lambda v: v in ("cosine", "linear", "constant"), "cosine|linear|constant"
    )
    need("optim.warmup_updates", lambda v: _is_int(v), "non-negative integer")
    need("optim.min_lr_ratio", lambda v: _is_num(v) and v <= 1, "in [0, 1]")
    need("batch.effective", lambda v: _is_int(v, 1), "positive integer")
    need("batch.micro", lambda v: _is_int(v, 1), "positive integer")
    need("batch.bucket_window_updates", lambda v: _is_int(v, 1), "positive integer")
    try:
        if cfg["batch"]["effective"] % cfg["batch"]["micro"]:
            errors.append("batch.micro must divide batch.effective")
    except (KeyError, TypeError, ZeroDivisionError):
        pass
    need("sequence.max_tokens", lambda v: _is_int(v, 16), "integer >= 16")
    need("sequence.template_overhead_tokens", lambda v: _is_int(v), "non-negative integer")
    need("train.epochs", lambda v: _is_num(v, 0, strict=True), "positive number")
    need("train.max_updates", lambda v: v is None or _is_int(v, 1), "null or positive integer")
    need(
        "train.seeds",
        lambda v: isinstance(v, list) and v and all(_is_int(s) for s in v),
        "non-empty list of non-negative integers",
    )
    need("checkpoint.first_update", lambda v: _is_int(v, 1), "positive integer")
    need("checkpoint.every_updates", lambda v: _is_int(v, 1), "positive integer")
    need("checkpoint.keep_last", lambda v: _is_int(v, 1), "positive integer")
    need("precision.cuda", lambda v: v in ("bf16", "fp32"), "bf16|fp32")
    need("precision.cpu", lambda v: v == "fp32", "fp32")
    need("determinism.cpu", lambda v: v in ("strict", "warn"), "strict|warn")
    need("determinism.cuda", lambda v: v in ("strict", "warn"), "strict|warn")
    need("gradient_checkpointing", lambda v: isinstance(v, bool), "boolean")
    need("eval.max_new_tokens", lambda v: _is_int(v, 4), "integer >= 4")
    if for_launch:
        for key in unpinned_fields(cfg):
            errors.append(f"{key}: still {TODO_MARK}; verify online and pin before renting")
        rev = cfg.get("model", {}).get("revision")
        if isinstance(rev, str) and TODO_MARK not in rev and not REVISION_RE.match(rev):
            errors.append("model.revision: must be a 40-character lowercase commit hash")
    return errors


def require_valid(cfg: dict, *, for_launch: bool) -> dict:
    errors = validate(cfg, for_launch=for_launch)
    if errors:
        raise ConfigError("invalid training config:\n  " + "\n  ".join(errors))
    return cfg


def standard_configs() -> dict[str, Path]:
    return {p.stem: p for p in sorted(CONFIG_DIR.glob("qwen3.5-*.json"))}
