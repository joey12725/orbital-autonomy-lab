"""Token fit of a frozen corpus under the pinned tokenizer (OAL-CPU-01 section 7 as amended:
"for each rental size verify every accepted prompt with every valid response, pinned template
and single end token fits 3,072 tokens").

The corpus screen before the tokenizer is pinned is a byte count: prompt plus the longest valid
response in UTF-8 bytes at most `max_tokens - template_overhead` (3,008). Byte-level BPE
gives at least one byte per token, so the screen assumes a bound of >= 1.0 UTF-8 byte per
token and reserves 64 tokens for the chat template and the end token. This module replaces
that assumption with the real count once `model.id` and `model.revision` are pinned. It runs
on the GPU host (or any host with the pinned tokenizer files) for each rental size:

    python -m oal.qwen.token_fit --config jobs/lambda/configs/qwen3.5-0.8b.json \\
        --data runs/program/f/eval/assembly-a/qwen [--out token_fit.json]

Every split (train, dev, test, holdout-*) and every valid menu ID of every row is encoded
exactly as the trainer encodes it (`train_lora.prompt_ids` with the configured chat template
and generation prompt, `train_lora.response_ids` with the single end-of-turn token). The check
fails if any sequence exceeds `sequence.max_tokens`; it never truncates. It also reports the
measured bytes per token, so the byte screen's assumption is checked on the real corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from oal.qwen import dataset


def fit(tok: Any, rows: list[dict], cfg: dict, max_tokens: int) -> dict:
    """Longest encoded prompt plus response over every row and valid ID; violations listed."""
    from oal.qwen.render import messages_for, response_text
    from oal.qwen.train_lora import prompt_ids, response_ids

    worst, worst_id, over = 0, None, []
    ratio_min = None
    overhead_max = 0
    for row in rows:
        p = prompt_ids(tok, row["local"], cfg)
        msg_bytes = len("".join(m["content"] for m in messages_for(row["local"])).encode())
        for c in row["local"]["candidates"]:
            r = response_ids(tok, c["id"], cfg)
            n = len(p) + len(r)
            body = msg_bytes + len(response_text(c["id"]).encode())
            ratio = body / n
            ratio_min = ratio if ratio_min is None else min(ratio_min, ratio)
            overhead_max = max(overhead_max, n - body)
            if n > worst:
                worst, worst_id = n, row.get("_example_id")
            if n > max_tokens:
                over.append({"example_id": row.get("_example_id"), "id": c["id"], "tokens": n})
    return {
        "rows": len(rows),
        "max_tokens": max_tokens,
        "longest": worst,
        "longest_example": worst_id,
        "over": over[:50],
        "over_count": len(over),
        "min_bytes_per_token": ratio_min,
        "max_tokens_beyond_body_bytes": overhead_max,
        "passed": not over and bool(rows),
    }


def all_rows(data: Path) -> list[dict]:
    report = json.loads((Path(data) / "report.json").read_text())
    rows = []
    for name in sorted(report["files"]):
        if name.endswith(".jsonl"):
            rows.extend(dataset.load_split(data, name[: -len(".jsonl")]))
    return rows


def main(argv: list[str] | None = None) -> int:
    from oal.qwen import config as qconfig

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = qconfig.load(args.config)
    from transformers import AutoTokenizer

    from oal.qwen.train_lora import source_kwargs

    tok = AutoTokenizer.from_pretrained(
        cfg["model"]["id"], trust_remote_code=False, **source_kwargs(cfg)
    )
    res = fit(tok, all_rows(args.data), cfg, int(cfg["sequence"]["max_tokens"]))
    res |= {
        "config": str(args.config),
        "model": cfg["model"]["id"],
        "revision": cfg["model"].get("revision"),
    }
    text = json.dumps(res, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
