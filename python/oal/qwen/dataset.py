"""Demonstration rows, whole-parent splits, hashes, statistics and explicit rejection.

A demonstration is one JSON line:

    {"schema": 1, "parent": <id>, "episode": <id>, "decision": <id>,
     "local": <canonical local record>, "target": <menu id>,
     "teacher": "rule/<name>" | "fork-v1" | "astra", "weight": <positive number>,
     "family": <optional string>, "stratum": <optional string>,
     "regime": <optional string>, "fork": <object, required for fork-v1>}

`local` is the record exactly as the engine's `to_json` writes it (schema 1:
`now`, `candidates[]` with `id`, `action`, `estimate`; see
crates/oal-contract/fixtures/README.md). Candidate ids must equal their index
(0, 1, 2, ...), as the engine contract requires, so an id the model emits is
the menu index the engine applies.

A `fork-v1` row carries the teacher's candidate-level numeric targets in
`fork` (`oal.ranker.demonstrations.validate_fork`): one entry per menu
candidate with its per-continuation split share, focal-job qualifying receipt,
executor reserve crossing and hard violation, plus the salt schedule. The
target must be the label the six-step tie-break of protocol OAL-CPU-01
section 7 derives from them; validation recomputes it. Nothing in `fork`
reaches a prompt. The target is one of those indices. The
contract also lets a policy abstain (choice -1, the manifest fallback applies);
the language-model policy cannot express that, so a row with target -1 is
rejected with its own reason, and the LM policy always picks a menu entry.

`parent`, `episode` and `decision` identify the row for splitting and audit.
They never reach a prompt: only `local` is rendered. `family` names an optional
held-out group (an incident family or hardware mix).

Splits are assigned per parent seed, never per row: sha256("oal.split/1:" +
parent) modulo 10000 gives train below 7000, dev below 8500, test otherwise.
A parent with any row in a named held-out family goes entirely to
`holdout-<name>`. Rows taught by `astra` on a test or held-out parent are
rejected so test states stay out of teacher data.

Rows are rejected, never truncated. Each rejection records the input line,
the example ID when known and the reason. A row is oversized when its rendered
prompt plus response exceeds the token budget under the chosen counter. The
default counter is UTF-8 bytes, an upper bound on the token count of any
byte-level BPE tokenizer such as Qwen's, so a row accepted here cannot exceed
the budget after real tokenization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oal.qwen.canonical import canonical_bytes, canonical_sha256, file_sha256, lines_sha256
from oal.qwen.render import (
    RenderError,
    action_type,
    is_forbidden_key,
    messages_for,
    render_record,
    response_text,
)

DEMO_SCHEMA = 1
ABSTAIN = -1  # crates/README.md: a choice is a menu index, or -1 to abstain
SPLIT_SCHEME = "oal.split/1"
SPLIT_BOUNDS = (7000, 8500, 10000)  # train < 7000 <= dev < 8500 <= test
MAX_MENU = 8  # crates/README.md: candidates [B,8], choice in 0..8
TEACHER_RE = re.compile(r"^(rule/[a-z0-9][a-z0-9._-]{0,63}|fork-v1|astra)$")
EVAL_ONLY_TEACHER_FORBIDDEN = {"astra"}
ROW_KEYS = {"schema", "parent", "episode", "decision", "local", "target", "teacher", "weight"}
OPTIONAL_ROW_KEYS = {"family", "stratum", "regime", "fork"}
LENGTH_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192)


@dataclass(frozen=True)
class Example:
    example_id: str
    parent: str
    row: dict  # the validated row, unchanged
    action_type: str
    kind: str
    menu_size: int
    length: int  # prompt plus response under the build's counter

    @property
    def local(self) -> dict:
        return self.row["local"]

    @property
    def target(self) -> int:
        return self.row["target"]

    @property
    def weight(self) -> float:
        return float(self.row["weight"])

    @property
    def teacher(self) -> str:
        return self.row["teacher"]


@dataclass
class Rejection:
    line: int
    example_id: str | None
    reason: str

    def to_json(self) -> dict:
        return {"line": self.line, "example_id": self.example_id, "reason": self.reason}


@dataclass
class HoldoutSpec:
    """Named held-out families: {name: [family values]}."""

    families: dict[str, list[str]] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {k: sorted(v) for k, v in sorted(self.families.items())}

    def family_to_name(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name, values in self.families.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
                raise ValueError(f"invalid holdout name {name!r}")
            for v in values:
                if v in out:
                    raise ValueError(f"family {v!r} listed in two holdouts")
                out[v] = name
        return out


def _id_text(value: Any, what: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"{what} must be a string or integer")
    text = str(value)
    if not text or ":" in text or len(text) > 128:
        raise ValueError(f"{what} must be 1..128 characters without ':'")
    return text


def example_id(row: dict) -> str:
    return ":".join(
        [
            _id_text(row.get("parent"), "parent"),
            _id_text(row.get("episode"), "episode"),
            _id_text(row.get("decision"), "decision"),
            str(row.get("teacher")),
        ]
    )


def _walk_keys(obj: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            yield p, k
            yield from _walk_keys(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_keys(v, f"{path}[{i}]")


def _finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_finite(v) for v in obj)
    return True


def validate_row(row: Any) -> list[str]:
    """Return every problem with one demonstration row. Empty means valid."""
    if not isinstance(row, dict):
        return ["row is not a JSON object"]
    errors: list[str] = []
    missing = ROW_KEYS - set(row)
    extra = set(row) - ROW_KEYS - OPTIONAL_ROW_KEYS
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"unknown keys: {sorted(extra)}")
    if row.get("schema") != DEMO_SCHEMA:
        errors.append(f"schema must be {DEMO_SCHEMA}")
    for key in ("parent", "episode", "decision"):
        try:
            _id_text(row.get(key), key)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    teacher = row.get("teacher")
    if not isinstance(teacher, str) or not TEACHER_RE.match(teacher):
        errors.append("teacher must be rule/<name>, fork-v1 or astra")
    weight = row.get("weight")
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight <= 0
    ):
        errors.append("weight must be a finite positive number")
    for key in ("family", "stratum", "regime"):
        value = row.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            errors.append(f"{key} must be a non-empty string when present")
    local = row.get("local")
    if not isinstance(local, dict):
        errors.append("local must be a JSON object")
        return errors
    if not _finite(local):
        errors.append("local contains a non-finite number")
    leaks = [p for p, k in _walk_keys(local) if isinstance(k, str) and is_forbidden_key(k)]
    if leaks:
        errors.append(f"local contains forbidden keys: {leaks[:5]}")
    try:
        rendered = render_record(local)
    except RenderError as exc:
        errors.append(f"local cannot be rendered: {exc}")
        return errors
    ids = rendered.menu_ids
    if len(ids) > MAX_MENU:
        errors.append(f"menu has {len(ids)} entries, more than {MAX_MENU}")
    if any(i >= MAX_MENU for i in ids):
        errors.append(f"menu ids must be below {MAX_MENU}")
    if list(ids) != list(range(len(ids))):
        errors.append(f"menu ids must equal their index 0..{len(ids) - 1}, got {list(ids)}")
    target = row.get("target")
    if type(target) is int and target == ABSTAIN:
        errors.append("target -1 (abstain) cannot be taught: the LM policy always picks an entry")
    elif type(target) is not int or target not in ids:
        errors.append("target is not a menu id")
    if not isinstance(local.get("kind"), str):
        errors.append("local.kind must be a string")
    if teacher == "fork-v1" or "fork" in row:
        if teacher != "fork-v1":
            errors.append("fork targets are only valid with teacher fork-v1")
        elif not errors:
            from oal.ranker.demonstrations import validate_fork

            errors.extend(validate_fork(row.get("fork"), list(ids), target))
    return errors


def byte_length(row: dict) -> int:
    """UTF-8 bytes of the rendered messages plus the longest valid response (any menu ID, not
    only the target, so the length screen never depends on the label). Template tokens
    excluded. Byte-level BPE gives at least one byte per token, so this bounds the token count
    of prompt and response."""
    msgs = messages_for(row["local"])
    ids = [c["id"] for c in row["local"]["candidates"]] or [row["target"]]
    longest = max(len(response_text(i).encode("utf-8")) for i in ids)
    return len("".join(m["content"] for m in msgs).encode("utf-8")) + longest


def split_of(parent: str) -> str:
    digest = hashlib.sha256(f"{SPLIT_SCHEME}:{parent}".encode()).digest()
    h = int.from_bytes(digest[:8], "big") % SPLIT_BOUNDS[2]
    if h < SPLIT_BOUNDS[0]:
        return "train"
    if h < SPLIT_BOUNDS[1]:
        return "dev"
    return "test"


@dataclass
class BuiltDataset:
    splits: dict[str, list[Example]]
    rejections: list[Rejection]
    holdout: HoldoutSpec
    counter: str
    max_length: int
    input_sha256: str | None = None

    def assignment(self) -> dict[str, list[str]]:
        return {name: [e.example_id for e in rows] for name, rows in sorted(self.splits.items())}

    def accepted(self) -> list[Example]:
        return [e for rows in self.splits.values() for e in rows]

    def dataset_sha256(self) -> str:
        """Hash of the accepted rows in input order, canonical bytes, split-independent."""
        order = sorted(self.accepted(), key=lambda e: e.row["_line"])
        return lines_sha256([canonical_bytes(_public_row(e.row)) for e in order])

    def split_sha256(self) -> str:
        return canonical_sha256(
            {
                "scheme": SPLIT_SCHEME,
                "bounds": list(SPLIT_BOUNDS),
                "holdout": self.holdout.to_json(),
                "assignment": self.assignment(),
            }
        )


def _public_row(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def build(
    rows: Iterable[tuple[int, Any]],
    *,
    holdout: HoldoutSpec | None = None,
    max_length: int,
    count: Callable[[dict], int] = byte_length,
    counter_name: str = "utf8_bytes",
) -> BuiltDataset:
    """Validate, deduplicate, size-check and split rows given as (line number, object)."""
    holdout = holdout or HoldoutSpec()
    fam_to_name = holdout.family_to_name()
    rejections: list[Rejection] = []
    valid: list[tuple[int, dict, str, int]] = []
    seen: dict[str, int] = {}
    for line, row in rows:
        if isinstance(row, dict) and "_parse_error" in row:
            rejections.append(Rejection(line, None, f"invalid JSON: {row['_parse_error']}"))
            continue
        eid = None
        try:
            eid = example_id(row) if isinstance(row, dict) else None
        except (TypeError, ValueError):
            eid = None
        errors = validate_row(row)
        if errors:
            rejections.append(Rejection(line, eid, "; ".join(errors)))
            continue
        assert eid is not None
        if eid in seen:
            rejections.append(Rejection(line, eid, f"duplicate of line {seen[eid]}"))
            continue
        seen[eid] = line
        length = count(row)
        if length > max_length:
            rejections.append(
                Rejection(line, eid, f"oversized: {length} > {max_length} ({counter_name})")
            )
            continue
        valid.append((line, row, eid, length))

    # Whole-parent holdout assignment.
    parent_holdouts: dict[str, set[str]] = {}
    for _, row, _, _ in valid:
        fam = row.get("family")
        if fam in fam_to_name:
            parent_holdouts.setdefault(str(row["parent"]), set()).add(fam_to_name[fam])
    splits: dict[str, list[Example]] = {"train": [], "dev": [], "test": []}
    for name in holdout.families:
        splits[f"holdout-{name}"] = []
    for line, row, eid, length in valid:
        parent = str(row["parent"])
        names = parent_holdouts.get(parent, set())
        if len(names) > 1:
            rejections.append(Rejection(line, eid, f"parent in several holdouts: {sorted(names)}"))
            continue
        split = f"holdout-{next(iter(names))}" if names else split_of(parent)
        if row["teacher"] in EVAL_ONLY_TEACHER_FORBIDDEN and split != "train" and split != "dev":
            rejections.append(Rejection(line, eid, f"teacher {row['teacher']} on {split} parent"))
            continue
        local = row["local"]
        menu = {m["id"]: m for m in local["candidates"]}
        action = action_type(menu[row["target"]])
        stored = dict(row)
        stored["_line"] = line
        splits[split].append(
            Example(
                example_id=eid,
                parent=parent,
                row=stored,
                action_type=action,
                kind=local["kind"],
                menu_size=len(menu),
                length=length,
            )
        )
    rejections.sort(key=lambda r: r.line)
    return BuiltDataset(splits, rejections, holdout, counter_name, max_length)


def read_jsonl(path: str | Path) -> list[tuple[int, Any]]:
    out: list[tuple[int, Any]] = []
    with open(path, encoding="utf-8") as f:
        for n, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                out.append((n, json.loads(raw, parse_constant=_reject_constant)))
            except ValueError as exc:
                out.append((n, {"_parse_error": str(exc)[:120]}))
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite constant {name}")


def _quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    v = sorted(values)

    def q(p: float) -> int:
        return v[min(len(v) - 1, math.ceil(p * len(v)) - 1)] if p > 0 else v[0]

    return {"min": v[0], "p50": q(0.5), "p95": q(0.95), "max": v[-1]}


def _bucket(length: int) -> str:
    for b in LENGTH_BUCKETS:
        if length <= b:
            return f"<={b}"
    return f">{LENGTH_BUCKETS[-1]}"


def statistics(built: BuiltDataset) -> dict:
    stats: dict[str, Any] = {"counter": built.counter, "max_length": built.max_length}
    per_split = {}
    for name, rows in sorted(built.splits.items()):
        buckets: dict[str, list[int]] = {}
        for e in rows:
            buckets.setdefault(_bucket(e.length), []).append(e.length)
        per_split[name] = {
            "rows": len(rows),
            "parents": len({e.parent for e in rows}),
            "teachers": dict(sorted(Counter(e.teacher for e in rows).items())),
            "kinds": dict(sorted(Counter(e.kind for e in rows).items())),
            "target_action": dict(sorted(Counter(e.action_type for e in rows).items())),
            "menu_size": {str(k): c for k, c in sorted(Counter(e.menu_size for e in rows).items())},
            "families": dict(sorted(Counter(str(e.row.get("family")) for e in rows).items())),
            "strata": dict(sorted(Counter(str(e.row.get("stratum")) for e in rows).items())),
            "examples_per_parent": {
                str(k): c
                for k, c in sorted(Counter(Counter(e.parent for e in rows).values()).items())
            },
            "teacher_decided_by": dict(
                sorted(
                    Counter(
                        e.row["fork"]["label"]["decided_by"] for e in rows if "fork" in e.row
                    ).items()
                )
            ),
            "length": _quantiles([e.length for e in rows]),
            "length_buckets": {
                b: {"rows": len(v), **_quantiles(v)}
                for b, v in sorted(buckets.items(), key=lambda kv: _bucket_rank(kv[0]))
            },
        }
    stats["splits"] = per_split
    reasons = Counter(r.reason.split(":")[0] for r in built.rejections)
    stats["rejected"] = {"rows": len(built.rejections), "by_reason": dict(sorted(reasons.items()))}
    return stats


def _bucket_rank(name: str) -> int:
    labels = [f"<={b}" for b in LENGTH_BUCKETS] + [f">{LENGTH_BUCKETS[-1]}"]
    return labels.index(name)


FIT_SPLITS = ("train", "dev")


def fitting_only(built: BuiltDataset) -> BuiltDataset:
    """The train and dev splits alone: all a fitting process or a rental bundle may hold
    (docs/amendments-before-freeze.md, ruling A). Test and held-out rows and the rejections
    are left out."""
    return BuiltDataset(
        {k: v for k, v in built.splits.items() if k in FIT_SPLITS},
        [],
        built.holdout,
        built.counter,
        built.max_length,
        input_sha256=built.input_sha256,
    )


def row_counts(built: BuiltDataset, count_splits: tuple[str, ...] | None = None) -> dict:
    """Row counts per split, without any label statistic (target actions, teacher decisions,
    lengths): the report of a corpus whose label statistics are sealed. With `count_splits`,
    only those splits' row counts appear; every other count (other splits, rejections) is
    sealed too."""
    names = sorted(built.splits) if count_splits is None else sorted(count_splits)
    return {
        "counter": built.counter,
        "max_length": built.max_length,
        "splits": {n: {"rows": len(built.splits.get(n, []))} for n in names},
        "rejected": {"rows": len(built.rejections)} if count_splits is None else "sealed",
        "label_statistics": "sealed",
    }


def write(
    built: BuiltDataset,
    out_dir: str | Path,
    *,
    label_statistics: bool = True,
    count_splits: tuple[str, ...] | None = None,
) -> dict:
    """Write one JSONL per split plus report.json. Returns the report. With
    `label_statistics=False` the report carries row counts only (`row_counts`, restricted to
    `count_splits` when given)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in sorted(built.splits.items()):
        path = out / f"{name}.jsonl"
        with open(path, "wb") as f:
            f.writelines(canonical_bytes(_public_row(e.row)) + b"\n" for e in rows)
        files[path.name] = file_sha256(path)
    with open(out / "rejections.jsonl", "wb") as f:
        f.writelines(canonical_bytes(r.to_json()) + b"\n" for r in built.rejections)
    files["rejections.jsonl"] = file_sha256(out / "rejections.jsonl")
    report = {
        "schema": "oal.qwen.dataset/1",
        "input_sha256": built.input_sha256,
        "dataset_sha256": built.dataset_sha256(),
        "split_sha256": built.split_sha256(),
        "split_scheme": {"name": SPLIT_SCHEME, "bounds": list(SPLIT_BOUNDS)},
        "holdout": built.holdout.to_json(),
        "files": files,
        "statistics": statistics(built) if label_statistics else row_counts(built, count_splits),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def load_split(data_dir: str | Path, split: str, *, verify: bool = True) -> list[dict]:
    """Read one written split, checking its file hash against report.json."""
    data_dir = Path(data_dir)
    report = json.loads((data_dir / "report.json").read_text())
    path = data_dir / f"{split}.jsonl"
    if verify:
        expected = report["files"].get(path.name)
        actual = file_sha256(path)
        if expected != actual:
            raise ValueError(f"{path} hash {actual} does not match report {expected}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            row = json.loads(raw)
            row["_example_id"] = example_id(row)
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate, split and hash demonstration rows.")
    ap.add_argument("input", help="demonstrations JSONL")
    ap.add_argument("out", help="output directory")
    ap.add_argument("--max-length", type=int, required=True, help="token budget per example")
    ap.add_argument(
        "--template-overhead",
        type=int,
        default=0,
        help="tokens reserved for the chat template; subtracted from --max-length",
    )
    ap.add_argument("--holdout", default=None, help='JSON: {"name": ["family", ...]}')
    args = ap.parse_args(argv)
    holdout = HoldoutSpec(json.loads(args.holdout) if args.holdout else {})
    built = build(
        read_jsonl(args.input),
        holdout=holdout,
        max_length=args.max_length - args.template_overhead,
    )
    built.input_sha256 = file_sha256(args.input)
    report = write(built, args.out)
    json.dump(
        {k: report[k] for k in ("dataset_sha256", "split_sha256")}
        | {"rows": {k: v["rows"] for k, v in report["statistics"]["splits"].items()}}
        | {"rejected": report["statistics"]["rejected"]},
        sys.stdout,
        indent=2,
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
