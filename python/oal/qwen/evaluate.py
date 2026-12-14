"""Decode decisions for a split and report exact match, invalid rate and latency.

Two decoders run on each record, one decision at a time:

- constrained: greedy decoding restricted at each step to tokens that continue
  one of the menu's valid responses `{"action": <id>}<end of turn>`. It always
  yields a listed ID.
- free: unconstrained greedy decoding up to `eval.max_new_tokens`, parsed by
  the strict parser in `oal.qwen.render`. Unparseable or unlisted replies are
  counted as invalid, separately from valid but wrong choices.

Exact match is agreement with the demonstration label on held-out parents. It
measures imitation, not mission performance; the policy comparison scores
deliveries in the engine. Latency is measured wall time per decision on the
evaluating host, including tokenization, and says nothing about onboard
latency or energy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from oal.qwen import config as qconfig
from oal.qwen.dataset import load_split
from oal.qwen.render import OK, parse_action
from oal.qwen.train_lora import (
    end_of_turn_ids,
    load_base,
    prompt_ids,
    response_ids,
    runtime,
    set_determinism,
)


def load_for_eval(cfg: dict, adapter: str | Path | None, threads: int | None):

    device, dtype, _ = runtime(cfg)
    set_determinism(cfg, device, threads)
    tok, model = load_base(cfg, device, dtype)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    # Gradients are disabled per call in `_logits`, never globally: a process-wide switch
    # would silently break any training that runs later in the same interpreter.
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model, device


def _cache_keyword(model) -> str:
    """transformers 5.x renamed `past_key_values` to `cache`; use what this model accepts."""
    import inspect

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(base.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _logits(model, ids, past, device):
    import torch

    kw = _cache_keyword(model)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=inp, use_cache=True, **{kw: past})
    return out.logits[0, -1].float(), getattr(out, kw)


def constrained_decode(model, device, prompt: list[int], candidates: dict[int, list[int]]) -> int:
    """Greedy decode restricted to the candidate token sequences; return the chosen id."""
    alive = dict(candidates)
    logits, past = _logits(model, prompt, None, device)
    pos = 0
    while len(alive) > 1:
        allowed = sorted({seq[pos] for seq in alive.values() if pos < len(seq)})
        best = max(allowed, key=lambda t: (float(logits[t]), -t))
        alive = {k: s for k, s in alive.items() if pos < len(s) and s[pos] == best}
        pos += 1
        if len(alive) > 1:
            logits, past = _logits(model, [best], past, device)
    (choice,) = alive
    return choice


def free_decode(model, device, tok, prompt: list[int], eot: int, max_new: int) -> str:
    logits, past = _logits(model, prompt, None, device)
    out: list[int] = []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        if nxt == eot:
            break
        out.append(nxt)
        logits, past = _logits(model, [nxt], past, device)
    return tok.decode(out, skip_special_tokens=False)


def _latency(values: list[float]) -> dict:
    if not values:
        return {}
    v = sorted(values)

    def q(p: float) -> float:
        return round(v[min(len(v) - 1, int(p * len(v)))] * 1000, 3)

    return {
        "mean_ms": round(sum(v) / len(v) * 1000, 3),
        "p50_ms": q(0.5),
        "p99_ms": q(0.99),
        "max_ms": round(v[-1] * 1000, 3),
    }


def evaluate(
    cfg: dict,
    data_dir: str | Path,
    split: str,
    adapter: str | Path | None,
    *,
    modes: tuple[str, ...] = ("constrained", "free"),
    limit: int | None = None,
    threads: int | None = None,
    deadline: float | None = None,
    predictions_path: str | Path | None = None,
) -> dict:
    rows = load_split(data_dir, split)
    if limit is not None:
        rows = rows[:limit]
    tok, model, device = load_for_eval(cfg, adapter, threads)
    (eot,) = end_of_turn_ids(tok, cfg)
    max_new = cfg["eval"]["max_new_tokens"]
    preds = []
    lat = {m: [] for m in modes}
    statuses: dict[str, int] = {}
    partial = False
    for row in rows:
        if deadline is not None and time.time() > deadline:
            partial = True
            break
        rec = {"example_id": row["_example_id"], "target": row["target"]}
        ids = [m["id"] for m in row["local"]["menu"]]
        if "constrained" in modes:
            t0 = time.perf_counter()
            prompt = prompt_ids(tok, row["local"], cfg)
            cands = {i: response_ids(tok, i, cfg) for i in ids}
            rec["constrained"] = constrained_decode(model, device, prompt, cands)
            lat["constrained"].append(time.perf_counter() - t0)
        if "free" in modes:
            t0 = time.perf_counter()
            prompt = prompt_ids(tok, row["local"], cfg)
            text = free_decode(model, device, tok, prompt, eot, max_new)
            parsed = parse_action(text, ids)
            lat["free"].append(time.perf_counter() - t0)
            rec["free_text"] = text
            rec["free"] = parsed.action
            rec["free_status"] = parsed.status
            statuses[parsed.status] = statuses.get(parsed.status, 0) + 1
        preds.append(rec)
    n = len(preds)
    report: dict = {
        "split": split,
        "adapter": str(adapter) if adapter else None,
        "model_id": cfg["model"]["id"],
        "model_revision": cfg["model"]["revision"],
        "decisions": n,
        "partial": partial,
        "device": str(device),
        "latency_note": "measured wall time per decision on this host; not onboard latency",
    }
    if "constrained" in modes and n:
        hits = sum(p["constrained"] == p["target"] for p in preds)
        report["constrained"] = {"exact_match": hits / n, "latency": _latency(lat["constrained"])}
    if "free" in modes and n:
        invalid = sum(p["free_status"] != OK for p in preds)
        hits = sum(p["free_status"] == OK and p["free"] == p["target"] for p in preds)
        report["free"] = {
            "exact_match": hits / n,
            "invalid_rate": invalid / n,
            "valid_wrong_rate": (n - invalid - hits) / n,
            "status_counts": dict(sorted(statuses.items())),
            "latency": _latency(lat["free"]),
        }
    if predictions_path is not None:
        with open(predictions_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, sort_keys=True) + "\n" for p in preds)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Constrained and free decoding over one split.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--adapter", default=None, help="adapter directory; omit for the untuned base")
    ap.add_argument("--modes", default="constrained,free")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--deadline-unix", type=float, default=None)
    ap.add_argument("--out", required=True, help="report JSON path")
    ap.add_argument("--predictions", default=None, help="per-decision JSONL path")
    ap.add_argument("--for-launch", action="store_true")
    args = ap.parse_args(argv)
    cfg = qconfig.require_valid(qconfig.load(args.config), for_launch=args.for_launch)
    report = evaluate(
        cfg,
        args.data,
        args.split,
        args.adapter,
        modes=tuple(m for m in args.modes.split(",") if m),
        limit=args.limit,
        threads=args.threads,
        deadline=args.deadline_unix,
        predictions_path=args.predictions,
    )
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    json.dump(report, sys.stdout, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
