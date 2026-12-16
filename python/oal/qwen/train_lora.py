"""Supervised LoRA fine-tuning on rendered decision records, with exact resume.

The same code runs the CPU dry run and the rented CUDA job. Device and precision
follow the hardware: bf16 weights with bf16 autocast on CUDA, fp32 on CPU. Every
hyperparameter comes from a frozen config (see `oal.qwen.config`).

One update consumes `batch.effective` examples as `effective / micro`
microbatches. The loss is the weighted mean cross-entropy over response tokens
only; prompt and padding positions never contribute. Sequences are left padded
so the response always ends the row, and logits are computed only for the
response positions.

A checkpoint directory holds the adapter (safetensors plus a peft
adapter_config.json), optimizer and scheduler state, Python, NumPy and torch RNG
states, the sampler's epoch plan and cursor, the update count, the tokenizer and
a manifest of file hashes. Resuming in a fresh process from a checkpoint
reproduces the uninterrupted run: same example order, same losses, same
adapter. The CPU gate in `oal.qwen.dryrun` tests exactly that.

The optional Unsloth backend is imported only when the config selects it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from oal.qwen import config as qconfig
from oal.qwen.canonical import canonical_sha256, file_sha256
from oal.qwen.dataset import load_split
from oal.qwen.render import menu_ids, messages_for, response_text

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_DEADLINE = 3

TOKENIZER_PROBE = '{"kind":"placement","now_s":1500.0} {"action": 7}'


class TrainError(RuntimeError):
    pass


# --- tokenization ---------------------------------------------------------------


@dataclass(frozen=True)
class Encoded:
    example_id: str
    input_ids: tuple[int, ...]
    n_response: int
    weight: float
    target: int
    menu_ids: tuple[int, ...]

    @property
    def prompt_len(self) -> int:
        return len(self.input_ids) - self.n_response


def end_of_turn_ids(tok, cfg: dict) -> list[int]:
    eot = cfg["chat"]["end_of_turn"]
    ids = tok(eot, add_special_tokens=False)["input_ids"]
    if len(ids) != 1 or ids[0] != tok.convert_tokens_to_ids(eot):
        raise TrainError(f"end_of_turn {eot!r} is not a single special token in this tokenizer")
    return ids


def prompt_ids(tok, record: dict, cfg: dict) -> list[int]:
    text = tok.apply_chat_template(
        messages_for(record),
        tokenize=False,
        add_generation_prompt=True,
        **cfg["chat"]["template_kwargs"],
    )
    return tok(text, add_special_tokens=False)["input_ids"]


def response_ids(tok, action_id: int, cfg: dict) -> list[int]:
    body = tok(response_text(action_id), add_special_tokens=False)["input_ids"]
    return body + end_of_turn_ids(tok, cfg)


def encode_row(tok, row: dict, cfg: dict) -> Encoded:
    p = prompt_ids(tok, row["local"], cfg)
    r = response_ids(tok, row["target"], cfg)
    return Encoded(
        example_id=row["_example_id"],
        input_ids=tuple(p + r),
        n_response=len(r),
        weight=float(row["weight"]),
        target=row["target"],
        menu_ids=menu_ids(row["local"]),
    )


def tokenizer_fingerprint(tok, cfg: dict) -> str:
    return canonical_sha256(
        {
            "size": len(tok),
            "probe": tok(TOKENIZER_PROBE, add_special_tokens=False)["input_ids"],
            "eot": end_of_turn_ids(tok, cfg),
            "pad": tok.pad_token_id,
            "template": tok.chat_template or "",
        }
    )


def length_stats(lengths: list[int]) -> dict:
    if not lengths:
        return {"rows": 0}
    v = sorted(lengths)
    return {
        "rows": len(v),
        "min": v[0],
        "p50": v[len(v) // 2],
        "p95": v[min(len(v) - 1, math.ceil(0.95 * len(v)) - 1)],
        "max": v[-1],
    }


# --- sampler --------------------------------------------------------------------


class EpochPlanner:
    """Deterministic length-bucketed batches: updates -> microbatches -> row indices.

    Each epoch is a pure function of (seed, epoch): a permutation, cut into
    windows of `window_updates` updates, sorted by length inside each window,
    split into microbatches whose order is then shuffled within the window. The
    tail that cannot fill a whole update is left out of that epoch only.
    """

    def __init__(self, lengths: list[int], effective: int, micro: int, window: int, seed: int):
        if len(lengths) < effective:
            raise TrainError(f"{len(lengths)} training rows, fewer than one update of {effective}")
        self.lengths = lengths
        self.effective = effective
        self.micro = micro
        self.accum = effective // micro
        self.window = window
        self.seed = seed

    @property
    def updates_per_epoch(self) -> int:
        return len(self.lengths) // self.effective

    def plan(self, epoch: int) -> list[list[list[int]]]:
        rng = np.random.default_rng([self.seed, epoch, 0x0A1])
        perm = rng.permutation(len(self.lengths))[: self.updates_per_epoch * self.effective]
        updates: list[list[list[int]]] = []
        span = self.effective * self.window
        for start in range(0, len(perm), span):
            chunk = sorted((int(i) for i in perm[start : start + span]), key=self._key)
            micro = [chunk[j : j + self.micro] for j in range(0, len(chunk), self.micro)]
            order = rng.permutation(len(micro))
            micro = [micro[int(k)] for k in order]
            updates.extend(micro[u : u + self.accum] for u in range(0, len(micro), self.accum))
        return updates

    def _key(self, i: int) -> tuple[int, int]:
        return (self.lengths[i], i)


# --- batches and loss -------------------------------------------------------------


def collate(batch: list[Encoded], pad_id: int, device) -> dict[str, Any]:
    import torch

    t = max(len(e.input_ids) for e in batch)
    r = max(e.n_response for e in batch)
    ids = torch.full((len(batch), t), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), t), dtype=torch.long)
    resp = torch.zeros((len(batch), r), dtype=torch.bool)
    for i, e in enumerate(batch):
        n = len(e.input_ids)
        ids[i, t - n :] = torch.tensor(e.input_ids, dtype=torch.long)
        mask[i, t - n :] = 1
        resp[i, r - e.n_response :] = True
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    weights = torch.tensor([e.weight for e in batch], dtype=torch.float32)
    return {
        "input_ids": ids.to(device),
        "attention_mask": mask.to(device),
        "position_ids": pos.to(device),
        "targets": ids[:, t - r :].to(device),
        "response_mask": resp.to(device),
        "weights": weights.to(device),
        "r": r,
    }


def weighted_response_loss_sum(model, batch: dict, autocast_dtype) -> Any:
    """Sum over response tokens of weight * cross-entropy, in fp32."""
    import torch
    import torch.nn.functional as F

    ctx = (
        torch.autocast(device_type="cuda", dtype=autocast_dtype)
        if autocast_dtype is not None
        else _null()
    )
    with ctx:
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
            logits_to_keep=batch["r"] + 1,
            use_cache=False,
        )
    logits = out.logits[:, :-1, :].float()
    b, r, v = logits.shape
    if r != batch["r"]:
        raise TrainError("model ignored logits_to_keep; response alignment would be wrong")
    ce = F.cross_entropy(logits.reshape(-1, v), batch["targets"].reshape(-1), reduction="none")
    ce = ce.view(b, r) * batch["response_mask"]
    return (ce.sum(dim=1) * batch["weights"]).sum()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --- model ----------------------------------------------------------------------


def runtime(cfg: dict) -> tuple[Any, Any, Any]:
    """(device, weight dtype, autocast dtype or None) for this host."""
    import torch

    if torch.cuda.is_available():
        if cfg["precision"]["cuda"] == "bf16":
            return torch.device("cuda"), torch.bfloat16, torch.bfloat16
        return torch.device("cuda"), torch.float32, None
    return torch.device("cpu"), torch.float32, None


def set_determinism(cfg: dict, device, threads: int | None) -> None:
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    mode = cfg["determinism"]["cuda" if device.type == "cuda" else "cpu"]
    torch.use_deterministic_algorithms(True, warn_only=(mode == "warn"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if threads:
        torch.set_num_threads(threads)


def seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def source_kwargs(cfg: dict) -> dict:
    """Hugging Face loading arguments. Revision `local` means a local directory only."""
    rev = cfg["model"]["revision"]
    if rev == "local":
        return {"local_files_only": True}
    return {"revision": rev}


def load_base(cfg: dict, device, dtype):
    """Load tokenizer and base model with the configured backend."""
    if cfg["model"]["backend"] == "unsloth":
        from oal.qwen.backends import unsloth_backend

        return unsloth_backend.load_base(cfg, dtype)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    kw = source_kwargs(cfg)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["id"], trust_remote_code=False, **kw)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["id"],
        dtype=dtype,
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        trust_remote_code=False,
        **kw,
    )
    model.to(device)
    if tok.pad_token_id is None:
        raise TrainError("tokenizer has no pad token")
    return tok, model


def discover_targets(model, lora: dict) -> dict:
    """Find LoRA targets in this checkpoint and check them against the allowlist."""
    from torch import nn

    by_suffix: dict[str, list[str]] = {}
    excluded = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in lora["exclude_substrings"]):
            excluded += 1
            continue
        by_suffix.setdefault(name.rsplit(".", 1)[-1], []).append(name)
    allow = lora["allowlist"]
    missing = [s for s in lora["require"] if s not in by_suffix]
    if missing:
        raise TrainError(f"required LoRA targets not found in checkpoint: {missing}")
    targets = sorted(n for s in allow for n in by_suffix.get(s, []))
    if not targets:
        raise TrainError("no allowlisted linear modules found")
    outside = [n for n in targets if n.rsplit(".", 1)[-1] not in allow]
    if outside:
        raise TrainError(f"targets outside allowlist: {outside[:5]}")
    return {
        "targets": targets,
        "counts": {s: len(by_suffix.get(s, [])) for s in allow},
        "unadapted_linear_suffixes": sorted(s for s in by_suffix if s not in allow),
        "excluded_linear_modules": excluded,
    }


def attach_lora(cfg: dict, model, targets: list[str], seed: int):
    if cfg["model"]["backend"] == "unsloth":
        from oal.qwen.backends import unsloth_backend

        return unsloth_backend.attach_lora(cfg, model, targets, seed)
    from peft import LoraConfig, get_peft_model

    lora = cfg["lora"]
    pcfg = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, pcfg)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def make_optimizer(cfg: dict, model):
    import torch

    o = cfg["optim"]
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        params,
        lr=o["lr"],
        betas=tuple(o["betas"]),
        eps=o["eps"],
        weight_decay=o["weight_decay"],
        foreach=False,
        fused=False,
    )


class LRSchedule:
    """Warmup then cosine, linear or constant decay to min_lr_ratio, by update."""

    def __init__(self, o: dict, total: int):
        self.warmup = o["warmup_updates"]
        self.kind = o["schedule"]
        self.floor = o["min_lr_ratio"]
        self.total = max(total, 1)

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return (step + 1) / (self.warmup + 1)
        if self.kind == "constant":
            return 1.0
        span = max(self.total - self.warmup, 1)
        frac = min(max((step - self.warmup) / span, 0.0), 1.0)
        decay = 0.5 * (1 + math.cos(math.pi * frac)) if self.kind == "cosine" else 1 - frac
        return self.floor + (1 - self.floor) * decay


def make_scheduler(cfg: dict, optimizer, total: int):
    import torch

    return torch.optim.lr_scheduler.LambdaLR(optimizer, LRSchedule(cfg["optim"], total))


# --- checkpoints ----------------------------------------------------------------


def _numpy_state() -> dict:
    name, key, pos, has_gauss, gauss = np.random.get_state()
    return {"name": name, "key": key.tolist(), "pos": pos, "has_gauss": has_gauss, "gauss": gauss}


def _set_numpy_state(s: dict) -> None:
    np.random.set_state(
        (s["name"], np.array(s["key"], dtype=np.uint32), s["pos"], s["has_gauss"], s["gauss"])
    )


def _fsync_tree(root: Path) -> None:
    for p in sorted(root.rglob("*")):
        if p.is_file():
            with open(p, "rb") as f:
                os.fsync(f.fileno())


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def save_checkpoint(ctx: TrainContext) -> Path:
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    name = f"ckpt-{ctx.update:07d}"
    final = ctx.out / name
    tmp = ctx.out / f"{name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "adapter").mkdir(parents=True)
    state = {
        k: v.detach().to("cpu").contiguous()
        for k, v in get_peft_model_state_dict(ctx.model).items()
    }
    save_file(state, tmp / "adapter" / "adapter_model.safetensors")
    ctx.model.peft_config["default"].save_pretrained(str(tmp / "adapter"))
    torch.save(ctx.optimizer.state_dict(), tmp / "optimizer.pt")
    torch.save(ctx.scheduler.state_dict(), tmp / "scheduler.pt")
    cuda_states = torch.cuda.get_rng_state_all() if ctx.device.type == "cuda" else []
    torch.save(
        {
            "python": random.getstate(),
            "numpy": _numpy_state(),
            "torch": torch.get_rng_state(),
            "cuda": cuda_states,
        },
        tmp / "rng.pt",
    )
    plan = ctx.planner.plan(ctx.epoch)
    _write_json(
        tmp / "sampler.json",
        {
            "seed": ctx.seed,
            "epoch": ctx.epoch,
            "cursor": ctx.cursor,
            "plan_sha256": canonical_sha256(plan),
            "plan": plan,
        },
    )
    _write_json(tmp / "trainer_state.json", ctx.state_json())
    ctx.tok.save_pretrained(str(tmp / "tokenizer"))
    files = {str(p.relative_to(tmp)): file_sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    _write_json(tmp / "manifest.json", {"files": files})
    _fsync_tree(tmp)
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    latest = ctx.out / "LATEST"
    latest_tmp = ctx.out / "LATEST.tmp"
    latest_tmp.write_text(name + "\n")
    os.replace(latest_tmp, latest)
    _prune(ctx.out, ctx.cfg["checkpoint"]["keep_last"], keep=name)
    return final


def _prune(out: Path, keep_last: int, keep: str) -> None:
    ckpts = sorted(p for p in out.glob("ckpt-*") if p.is_dir() and not p.name.endswith(".tmp"))
    for p in ckpts[:-keep_last]:
        if p.name != keep:
            shutil.rmtree(p)


def verify_checkpoint(path: Path) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    for rel, digest in manifest["files"].items():
        if file_sha256(path / rel) != digest:
            raise TrainError(f"checkpoint file {path / rel} does not match its manifest")
    return manifest


def latest_checkpoint(out: Path) -> Path | None:
    latest = out / "LATEST"
    if not latest.exists():
        return None
    path = out / latest.read_text().strip()
    if not path.is_dir():
        raise TrainError(f"LATEST names missing checkpoint {path}")
    verify_checkpoint(path)
    return path


# --- training ---------------------------------------------------------------------


@dataclass
class TrainContext:
    cfg: dict
    out: Path
    seed: int
    seed_index: int
    device: Any
    autocast: Any
    tok: Any
    model: Any
    optimizer: Any
    scheduler: Any
    planner: EpochPlanner
    examples: list[Encoded]
    total_updates: int
    hashes: dict
    tok_fp: str
    update: int = 0
    epoch: int = 0
    cursor: int = 0
    last_loss: float | None = None

    def state_json(self) -> dict:
        return {
            "update": self.update,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "total_updates": self.total_updates,
            "seed": self.seed,
            "seed_index": self.seed_index,
            "tokenizer_fingerprint": self.tok_fp,
            "last_loss": self.last_loss,
            **self.hashes,
        }


def _append_log(out: Path, rec: dict) -> None:
    with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _truncate_log(out: Path, upto_update: int) -> None:
    """Keep the log's lines up to the checkpoint's update (the resumed run writes the rest
    again), through a temporary file and a rename. A last line cut short by a kill (no newline
    after it) is dropped; a line that does not parse anywhere else is refused."""
    path = out / "train_log.jsonl"
    if not path.exists():
        return
    text = path.read_text()
    lines = text.splitlines()
    if lines and not text.endswith("\n"):
        lines.pop()
    keep = [ln for ln in lines if json.loads(ln)["update"] <= upto_update]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(ln + "\n" for ln in keep))
    os.replace(tmp, path)


def load_dataset_hashes(data_dir: Path) -> dict:
    report = json.loads((data_dir / "report.json").read_text())
    return {
        "dataset_sha256": report["dataset_sha256"],
        "split_sha256": report["split_sha256"],
        "train_file_sha256": report["files"]["train.jsonl"],
    }


def prepare(args, cfg: dict) -> TrainContext:
    import torch

    device, dtype, autocast = runtime(cfg)
    set_determinism(cfg, device, args.threads)
    seeds = cfg["train"]["seeds"]
    if not 0 <= args.seed_index < len(seeds):
        raise TrainError(f"seed index {args.seed_index} outside the frozen seed list")
    seed = seeds[args.seed_index]
    data_dir = Path(args.data)
    hashes = {"config_sha256": qconfig.config_sha256(cfg), **load_dataset_hashes(data_dir)}
    rows = load_split(data_dir, "train")

    seed_all(seed)
    tok, base = load_base(cfg, device, dtype)
    fp = tokenizer_fingerprint(tok, cfg)
    examples = [encode_row(tok, row, cfg) for row in rows]
    limit = cfg["sequence"]["max_tokens"]
    over = [e.example_id for e in examples if len(e.input_ids) > limit]
    if over:
        raise TrainError(
            f"{len(over)} examples exceed {limit} tokens after real tokenization "
            f"(first: {over[:3]}); the freeze-time bound failed, refusing to truncate"
        )
    discovery = discover_targets(base, cfg["lora"])
    model = attach_lora(cfg, base, discovery["targets"], seed)
    optimizer = make_optimizer(cfg, model)
    b = cfg["batch"]
    planner = EpochPlanner(
        [len(e.input_ids) for e in examples], b["effective"], b["micro"],
        b["bucket_window_updates"], seed,
    )  # fmt: skip
    total = cfg["train"]["max_updates"] or math.ceil(
        cfg["train"]["epochs"] * planner.updates_per_epoch
    )
    scheduler = make_scheduler(cfg, optimizer, total)
    ctx = TrainContext(
        cfg=cfg, out=Path(args.out), seed=seed, seed_index=args.seed_index, device=device,
        autocast=autocast, tok=tok, model=model, optimizer=optimizer, scheduler=scheduler,
        planner=planner, examples=examples, total_updates=total, hashes=hashes, tok_fp=fp,
    )  # fmt: skip
    ctx.out.mkdir(parents=True, exist_ok=True)

    ckpt = None if args.resume == "never" else latest_checkpoint(ctx.out)
    if args.resume == "require" and ckpt is None:
        raise TrainError(f"--resume require but no checkpoint in {ctx.out}")
    if ckpt is None and (ctx.out / "train_log.jsonl").exists():
        raise TrainError(f"{ctx.out} has a training log but no checkpoint; use a fresh directory")
    if ckpt is not None:
        restore(ctx, ckpt)
    write_run_record(ctx, discovery, ckpt, args)
    torch.set_grad_enabled(True)
    return ctx


def restore(ctx: TrainContext, ckpt: Path) -> None:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = json.loads((ckpt / "trainer_state.json").read_text())
    for key in ("config_sha256", "dataset_sha256", "split_sha256", "train_file_sha256"):
        if state[key] != ctx.hashes[key]:
            raise TrainError(f"checkpoint {key} differs from this run; refusing to resume")
    if state["seed"] != ctx.seed or state["tokenizer_fingerprint"] != ctx.tok_fp:
        raise TrainError("checkpoint seed or tokenizer differs from this run")
    adapter = load_file(str(ckpt / "adapter" / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(ctx.model, adapter)
    if getattr(result, "unexpected_keys", None):
        raise TrainError(f"unexpected adapter keys: {result.unexpected_keys[:3]}")
    ctx.optimizer.load_state_dict(
        torch.load(ckpt / "optimizer.pt", map_location=ctx.device, weights_only=True)
    )
    ctx.scheduler.load_state_dict(torch.load(ckpt / "scheduler.pt", weights_only=True))
    sampler = json.loads((ckpt / "sampler.json").read_text())
    if canonical_sha256(ctx.planner.plan(sampler["epoch"])) != sampler["plan_sha256"]:
        raise TrainError("recomputed epoch plan differs from the checkpoint")
    ctx.update, ctx.epoch, ctx.cursor = state["update"], sampler["epoch"], sampler["cursor"]
    ctx.last_loss = state["last_loss"]
    rng = torch.load(ckpt / "rng.pt", weights_only=True)
    random.setstate(rng["python"])
    _set_numpy_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if ctx.device.type == "cuda" and rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    _truncate_log(ctx.out, ctx.update)


def write_run_record(ctx: TrainContext, discovery: dict, ckpt: Path | None, args) -> None:
    import peft
    import torch
    import transformers

    path = ctx.out / "run.json"
    record = json.loads(path.read_text()) if path.exists() else {"segments": []}
    record.update(
        {
            "config_name": ctx.cfg["name"],
            "model_id": ctx.cfg["model"]["id"],
            "model_revision": ctx.cfg["model"]["revision"],
            "backend": ctx.cfg["model"]["backend"],
            "lora_targets": discovery,
            "train_rows": len(ctx.examples),
            "train_tokens": length_stats([len(e.input_ids) for e in ctx.examples]),
            "response_tokens": length_stats([e.n_response for e in ctx.examples]),
            "updates_per_epoch": ctx.planner.updates_per_epoch,
            "total_updates": ctx.total_updates,
            **ctx.state_json(),
        }
    )
    record["segments"].append(
        {
            "started_unix": round(time.time(), 3),
            "resumed_from": ckpt.name if ckpt else None,
            "host": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "device": str(ctx.device),
            "device_name": torch.cuda.get_device_name(0) if ctx.device.type == "cuda" else "cpu",
            "threads": torch.get_num_threads(),
            "deadline_unix": args.deadline_unix,
        }
    )
    _write_json(path, record)


def run_update(ctx: TrainContext, microbatches: list[list[int]]) -> tuple[float, float]:
    import torch

    batch_rows = [[ctx.examples[i] for i in mb] for mb in microbatches]
    denom = sum(e.weight * e.n_response for mb in batch_rows for e in mb)
    total = 0.0
    ctx.model.train()
    for rows in batch_rows:
        batch = collate(rows, ctx.tok.pad_token_id, ctx.device)
        loss = weighted_response_loss_sum(ctx.model, batch, ctx.autocast) / denom
        loss.backward()
        total += float(loss.detach())
    params = [p for p in ctx.model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, ctx.cfg["optim"]["max_grad_norm"])
    ctx.optimizer.step()
    ctx.scheduler.step()
    ctx.optimizer.zero_grad(set_to_none=True)
    return total, float(grad_norm)


def train(ctx: TrainContext, *, stop_after: int | None, deadline: float | None) -> int:
    ck = ctx.cfg["checkpoint"]
    durations: list[float] = []
    saved_at = ctx.update
    while ctx.update < ctx.total_updates:
        plan = ctx.planner.plan(ctx.epoch)
        while ctx.cursor < len(plan) and ctx.update < ctx.total_updates:
            if deadline is not None:
                need = 2 * (max(durations[-5:]) if durations else 30.0) + 60.0
                if time.time() + need > deadline:
                    if saved_at != ctx.update:
                        save_checkpoint(ctx)
                    _emit({"event": "deadline", "update": ctx.update})
                    return EXIT_DEADLINE
            t0 = time.monotonic()
            lr = ctx.scheduler.get_last_lr()[0]
            mbs = plan[ctx.cursor]
            loss, grad_norm = run_update(ctx, mbs)
            ctx.update += 1
            ctx.cursor += 1
            ctx.last_loss = loss
            if ctx.cursor == len(plan):
                ctx.epoch, ctx.cursor = ctx.epoch + 1, 0
            durations.append(time.monotonic() - t0)
            _append_log(
                ctx.out,
                {
                    "update": ctx.update,
                    "epoch": ctx.epoch if ctx.cursor else ctx.epoch - 1,
                    "examples": [ctx.examples[i].example_id for mb in mbs for i in mb],
                    "loss": loss,
                    "loss_hex": float.hex(loss),
                    "lr": lr,
                    "grad_norm": grad_norm,
                    # Measured on this host; for throughput per dollar, not for comparison.
                    "seconds": round(durations[-1], 4),
                    "tokens": sum(len(ctx.examples[i].input_ids) for mb in mbs for i in mb),
                    "peak_mem_bytes": _peak_memory(ctx.device),
                },
            )
            due = ctx.update == ck["first_update"] or ctx.update % ck["every_updates"] == 0
            if due or ctx.update == ctx.total_updates or ctx.update == stop_after:
                path = save_checkpoint(ctx)
                saved_at = ctx.update
                _emit({"event": "checkpoint", "update": ctx.update, "path": path.name})
            if stop_after is not None and ctx.update >= stop_after:
                _emit({"event": "stopped", "update": ctx.update})
                return EXIT_OK
            if ctx.cursor == 0:
                break
    _write_json(
        ctx.out / "DONE.json",
        {"status": "complete", "updates": ctx.update, "final_checkpoint": f"ckpt-{ctx.update:07d}"},
    )
    _emit({"event": "complete", "update": ctx.update, "last_loss": ctx.last_loss})
    return EXIT_OK


def _peak_memory(device) -> int | None:
    import torch

    return int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None


def _emit(obj: dict) -> None:
    print(json.dumps(obj, sort_keys=True), flush=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LoRA SFT on rendered decision records.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="dataset directory written by oal.qwen.dataset")
    ap.add_argument("--out", required=True, help="run directory for this seed")
    ap.add_argument("--seed-index", type=int, default=0, help="index into train.seeds")
    ap.add_argument("--resume", choices=("auto", "never", "require"), default="auto")
    ap.add_argument("--stop-after-updates", type=int, default=None)
    ap.add_argument("--deadline-unix", type=float, default=None)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--for-launch", action="store_true", help="require pinned model fields")
    ap.add_argument("--expect-config-sha256", default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = qconfig.require_valid(qconfig.load(args.config), for_launch=args.for_launch)
    if args.expect_config_sha256 and qconfig.config_sha256(cfg) != args.expect_config_sha256:
        print("config hash does not match the frozen manifest", file=sys.stderr)
        return EXIT_FAIL
    try:
        ctx = prepare(args, cfg)
        code = train(ctx, stop_after=args.stop_after_updates, deadline=args.deadline_unix)
    except TrainError as exc:
        print(f"train_lora: {exc}", file=sys.stderr)
        return EXIT_FAIL
    _emit({"event": "imports", "unsloth": "unsloth" in sys.modules})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
