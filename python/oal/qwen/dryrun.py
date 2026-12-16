"""CPU gate for the LoRA pipeline: interrupted training must equal uninterrupted training.

    python -m oal.qwen.dryrun [--work DIR] [--threads 2] [--data CORPUS_QWEN_DIR]

Builds a tiny character tokenizer and a tiny randomly initialized Qwen3-style
model locally (no downloads), synthetic demonstrations (or, with `--data`, the
real rows of a written corpus split directory such as Experiment F's
`assembly-a/qwen`, used unchanged and hash-checked), and a training config
derived from the frozen `jobs/lambda/configs/qwen3.5-0.8b.json` with only the
model source, update count and checkpoint cadence replaced. It then runs, each
in a fresh process through `python -m oal.qwen.train_lora`:

- A: 20 updates uninterrupted;
- B: 10 updates, checkpoint, exit; then a new process resumes and runs 10 more.

The gate passes only if A and B have identical sampled example IDs per update,
bit-identical losses, identical adapter tensors and optimizer state, and
identical decoded choices (constrained and free) on dev records.

This proves pipeline correctness only: data handling, the response-only loss,
LoRA attachment, optimizer, checkpointing and exact resume. It says nothing
about how well any Qwen checkpoint will choose actions.

Exit codes (the program's one convention, experiments/program/README.md): 0 the gate
passed; 2 refused before anything ran (an unreadable or empty `--data` directory); 3 the
gate ran and failed (a registered check, never retried); anything else, including a
training subprocess that crashed, is an infrastructure failure.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from oal.qwen import config as qconfig
from oal.qwen import dataset, tiny

EXIT_REFUSED, EXIT_BLOCKED = 2, 3
TOTAL_UPDATES = 20
INTERRUPT_AT = 10
BASE_CONFIG = "qwen3.5-0.8b"
EVAL_LIMIT = 24


def child_env(threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONHASHSEED": "0",
        }
    )
    return env


def corpus_rows(data: Path) -> list[dict]:
    """The train and dev rows of a written split directory, hash-checked."""
    rows = []
    for split in ("train", "dev"):
        for row in dataset.load_split(data, split):
            row.pop("_example_id", None)
            rows.append(row)
    return rows


def prepare_inputs(
    work: Path, *, total_updates: int = TOTAL_UPDATES, data: Path | None = None
) -> dict[str, Path]:
    """Data, tiny base model and a dry-run config. Returns their paths. With `data`, the
    written corpus directory is used as is; otherwise synthetic rows are built."""
    work.mkdir(parents=True, exist_ok=True)
    cfg = qconfig.load(qconfig.CONFIG_DIR / f"{BASE_CONFIG}.json")
    if data is not None:
        rows = corpus_rows(data)
        if not dataset.load_split(data, "dev"):
            raise ValueError(f"{data} has no dev rows to decode")
    else:
        rows = tiny.synthetic_rows(60, 4, seed=11, max_peers=2, max_history=2)
    base = tiny.build_base(work / "base", seed=0, rows=rows)
    cfg["name"] = "dryrun-tiny"
    cfg["model"].update(
        {"id": str(base), "revision": "local", "pin_note": "local tiny model for the CPU gate"}
    )
    cfg["train"]["max_updates"] = total_updates
    cfg["checkpoint"] = {"first_update": 5, "every_updates": 5, "keep_last": 3}
    qconfig.require_valid(cfg, for_launch=False)
    config_path = work / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    if data is not None:
        return {"config": config_path, "data": Path(data), "base": base}

    raw = tiny.write_jsonl(rows, work / "raw.jsonl")
    built = dataset.build(
        dataset.read_jsonl(raw),
        max_length=cfg["sequence"]["max_tokens"] - cfg["sequence"]["template_overhead_tokens"],
    )
    built.input_sha256 = dataset.file_sha256(raw)
    # A rental bundle holds the fitting splits only (jobs/lambda/freeze.py refuses any other).
    dataset.write(dataset.fitting_only(built), work / "data")
    return {"config": config_path, "data": work / "data", "base": base}


def train_cmd(paths: dict[str, Path], out: Path, threads: int, *extra: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "oal.qwen.train_lora",
        "--config",
        str(paths["config"]),
        "--data",
        str(paths["data"]),
        "--out",
        str(out),
        "--threads",
        str(threads),
        *extra,
    ]


def _run(cmds: list[list[str]], env: dict[str, str]) -> list[str]:
    procs = [
        subprocess.Popen(c, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for c in cmds
    ]
    outs = []
    for c, p in zip(cmds, procs, strict=True):
        out, err = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"{' '.join(c[2:4])} failed ({p.returncode}):\n{err[-3000:]}")
        outs.append(out)
    return outs


def _log(run: Path) -> list[dict]:
    return [json.loads(ln) for ln in (run / "train_log.jsonl").read_text().splitlines()]


def _tensors_equal(a: Path, b: Path) -> bool:
    import torch
    from safetensors.torch import load_file

    ta, tb = load_file(str(a)), load_file(str(b))
    return ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta)


def _optimizer_equal(a: Path, b: Path) -> bool:
    import torch

    sa = torch.load(a, weights_only=True)
    sb = torch.load(b, weights_only=True)
    if sa["param_groups"] != sb["param_groups"] or sa["state"].keys() != sb["state"].keys():
        return False
    for k in sa["state"]:
        for name, va in sa["state"][k].items():
            vb = sb["state"][k][name]
            if not torch.equal(torch.as_tensor(va), torch.as_tensor(vb)):
                return False
    return True


def run_gate(work: Path, threads: int = 2, data: Path | None = None) -> dict:
    t0 = time.monotonic()
    paths = prepare_inputs(work, data=data)
    env = child_env(threads)
    run_a, run_b = work / "run-a", work / "run-b"
    timings = {"prepare_s": round(time.monotonic() - t0, 2)}

    t = time.monotonic()
    outs = _run(
        [
            train_cmd(paths, run_a, threads, "--resume", "never"),
            train_cmd(
                paths,
                run_b,
                threads,
                "--resume",
                "never",
                "--stop-after-updates",
                str(INTERRUPT_AT),
            ),
        ],
        env,
    )
    timings["a_and_b1_parallel_s"] = round(time.monotonic() - t, 2)
    t = time.monotonic()
    outs += _run([train_cmd(paths, run_b, threads, "--resume", "require")], env)
    timings["b2_resume_s"] = round(time.monotonic() - t, 2)

    log_a, log_b = _log(run_a), _log(run_b)
    final = f"ckpt-{TOTAL_UPDATES:07d}"
    run_b_record = json.loads((run_b / "run.json").read_text())
    checks = {
        "updates": len(log_a) == TOTAL_UPDATES and len(log_b) == TOTAL_UPDATES,
        "resumed_in_fresh_process": [s["resumed_from"] for s in run_b_record["segments"]]
        == [None, f"ckpt-{INTERRUPT_AT:07d}"],
        "example_ids_identical": [r["examples"] for r in log_a] == [r["examples"] for r in log_b],
        "losses_bit_identical": [r["loss_hex"] for r in log_a] == [r["loss_hex"] for r in log_b],
        "adapter_identical": _tensors_equal(
            run_a / final / "adapter" / "adapter_model.safetensors",
            run_b / final / "adapter" / "adapter_model.safetensors",
        ),
        "optimizer_identical": _optimizer_equal(
            run_a / final / "optimizer.pt", run_b / final / "optimizer.pt"
        ),
        "unsloth_not_imported": all('"unsloth": false' in o for o in outs),
    }

    t = time.monotonic()
    os.environ.update({k: v for k, v in env.items() if k.startswith(("HF_", "TRANSFORMERS_"))})
    from oal.qwen.evaluate import evaluate

    cfg = qconfig.load(paths["config"])
    preds = {}
    reports = {}
    for name, run in (("a", run_a), ("b", run_b)):
        pred_path = work / f"predictions-{name}.jsonl"
        reports[name] = evaluate(
            cfg,
            paths["data"],
            "dev",
            run / final / "adapter",
            limit=EVAL_LIMIT,
            threads=threads,
            predictions_path=pred_path,
        )
        preds[name] = [json.loads(ln) for ln in pred_path.read_text().splitlines()]
    timings["eval_s"] = round(time.monotonic() - t, 2)
    checks["decoded_choices_identical"] = [
        (p["constrained"], p["free"], p["free_status"]) for p in preds["a"]
    ] == [(p["constrained"], p["free"], p["free_status"]) for p in preds["b"]]
    checks["unsloth_not_imported"] = checks["unsloth_not_imported"] and "unsloth" not in sys.modules

    timings["total_s"] = round(time.monotonic() - t0, 2)
    report = json.loads((paths["data"] / "report.json").read_text())
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "scope": "pipeline correctness only; a tiny random model says nothing about decision quality",
        "dataset": {
            "source": "corpus" if data is not None else "synthetic",
            "rows": {k: v["rows"] for k, v in report["statistics"]["splits"].items()},
            "dataset_sha256": report["dataset_sha256"],
            "split_sha256": report["split_sha256"],
        },
        "losses_first_last": [log_a[0]["loss"], log_a[-1]["loss"]],
        "eval_dev_a": {k: reports["a"].get(k) for k in ("decisions", "constrained", "free")},
        "timings_measured": timings,
        "threads": threads,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CPU gate: exact resume of the LoRA pipeline.")
    ap.add_argument("--work", default=None, help="work directory (default: a temporary one)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--data", type=Path, default=None, help="written split directory to use")
    args = ap.parse_args(argv)
    if args.data is not None:
        try:
            if not dataset.load_split(args.data, "dev"):
                raise ValueError(f"{args.data} has no dev rows to decode")
        except (OSError, KeyError, ValueError) as e:
            print(f"dryrun: refused: {e}", file=sys.stderr)
            return EXIT_REFUSED
    if args.work:
        result = run_gate(Path(args.work), args.threads, args.data)
    else:
        with tempfile.TemporaryDirectory(prefix="oal-dryrun-") as tmp:
            result = run_gate(Path(tmp), args.threads, args.data)
    print(json.dumps(result, indent=2, sort_keys=True))
    print("PASS" if result["passed"] else "FAIL", "- pipeline correctness only")
    return 0 if result["passed"] else EXIT_BLOCKED


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.qwen import dryrun as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
