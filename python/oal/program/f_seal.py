"""Experiment F's disclosure boundary: sealed contents, commitments, the model lock and logged
unsealing (ruling C of docs/amendments-before-freeze.md, entries 84 and 85).

Until model lock the builder releases only pass or fail for every outcome-dependent gate,
together with non-outcome provenance, the fixed quotas, integrity status and commitments to the
sealed files. Everything else it computes goes into one sealed document:

    RUN/sealed/sealed.json     canonical JSON (oal.f.sealed/1): raw gate values, per-split and
                               pooled label statistics, action balance, ties, rule agreement,
                               the four-baseline table with its reconstructible subtotals,
                               check 8's pair counts, hashes and discrepancies, the detailed
                               audit logs, quota fill and rejection counts, held-out parent lists
    RUN/sealed/nonce           32 random bytes (hex), private
    RUN/sealed/unsealed.jsonl  one line per unsealing (append-only log)

The released freeze record holds the commitment

    SHA-256( "oal.f.commit/1" 0x00 nonce 0x00 canonical(sealed.json) )

so the sealed contents cannot be changed after the freeze, while a small enumerable summary
cannot be recovered from the commitment by trying candidate values (the nonce is private).
Large files (rows, tensors, ledger) are committed by their plain SHA-256. Sealed files, raw rows
and their assemblies are owner-only (mode 0600, directories 0700).

**Model lock** (`oal.f.model_lock/1`, written by `python -m oal.program.f_seal lock RUN
CONTENDERS.json --c-run C_RUN`): before any sealed value is shown, every planned contender has
either its final checkpoints, preprocessing, thresholds, decoding and scoring choices and its
declared prediction seed set recorded (`{"status": "locked", "checkpoints", "preprocessing",
"thresholds", "decoding", "scoring", "seeds": [distinct seeds]}`), or an irrevocable withdrawal
(`{"status": "withdrawn", "irrevocable": true, "reason": "..."}`). CONTENDERS.json maps each
name to its entry. The planned contenders are the ones the freeze record released
(`model_lock.planned_contenders` of freeze.json, written from `[model_lock] contenders` of
experiments/program/f_corpus.toml when the corpus was frozen: the full section 4 ranker and
every planned Qwen size), never a list a caller supplies later, and they must be the frozen
configuration's (`contender_plan_problems`), so an edited record opens nothing. The lock names
the freeze record it belongs to (its SHA-256 and the sealed commitment). Experiment C's entry
(`c_ranker`) is recomputed from C's own learner lock (`--c-run`, `c_entry_problems`), at the
lock and at every unsealing, and must have been fitted on this freeze. Experiment C's own lock
alone does not open F while another contender is pending.

**Unsealing** (`unseal`, used by `oal.program.f_score` for both scoring and baseline display)
requires that lock and the frozen configuration (the configuration file must hash to the
freeze record's `config.sha256`; any other is refused, so the scoring draws and seed are the
registered ones), verifies the commitment, appends the event to the log (with the
configuration's hash) and only then returns the sealed document. The first unsealing fixes the
lock: a later unsealing with any other lock file contents is refused, so a withdrawal cannot be
revoked and a locked choice cannot be revised after values were seen. Nothing here refills,
rebalances or tunes anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

from oal.program import write_atomic

COMMIT_SCHEME = "oal.f.commit/1"
SEALED_SCHEMA = "oal.f.sealed/1"
LOCK_SCHEMA = "oal.f.model_lock/1"
SEALED_DIR = "sealed"
SEALED_FILE = "sealed/sealed.json"
NONCE_FILE = "sealed/nonce"
UNSEAL_LOG = "sealed/unsealed.jsonl"
LOCK_FILE = "model_lock.json"
# What a locked contender records (ruling C: "final checkpoints, preprocessing, thresholds,
# decoding and scoring choices"), plus its declared prediction seed set.
LOCKED_FIELDS = ("checkpoints", "preprocessing", "thresholds", "decoding", "scoring")
# Experiment C's section 4 ranker: its entry is recomputed from C's own learner lock.
C_CONTENDER = "c_ranker"


class SealError(RuntimeError):
    """A refusal of the disclosure boundary."""


def canonical(obj: Any) -> bytes:
    from oal.qwen.canonical import canonical_bytes

    return canonical_bytes(obj)


def commitment(contents: bytes, nonce_hex: str) -> str:
    nonce = bytes.fromhex(nonce_hex)
    if len(nonce) < 32:
        raise SealError("the commitment nonce must be at least 32 bytes")
    h = hashlib.sha256()
    h.update(COMMIT_SCHEME.encode() + b"\x00" + nonce + b"\x00" + contents)
    return h.hexdigest()


def restrict(*paths: Path) -> None:
    """Owner-only access for raw rows, answer labels, sealed files and detailed audit logs."""
    for p in paths:
        p = Path(p)
        if p.is_dir():
            os.chmod(p, 0o700)
            for q in sorted(p.rglob("*")):
                os.chmod(q, 0o700 if q.is_dir() else 0o600)
        elif p.exists():
            os.chmod(p, 0o600)


def write_sealed(run_dir: Path, doc: dict) -> dict:
    """Seal `doc` with a fresh private nonce. Returns the released reference."""
    run_dir = Path(run_dir)
    d = run_dir / SEALED_DIR
    d.mkdir(exist_ok=True)
    body = canonical({"schema": SEALED_SCHEMA, **doc})
    nonce = secrets.token_hex(32)
    (run_dir / SEALED_FILE).write_bytes(body + b"\n")
    (run_dir / NONCE_FILE).write_text(nonce + "\n")
    restrict(d)
    return {
        "path": SEALED_FILE,
        "scheme": COMMIT_SCHEME,
        "commitment": commitment(body, nonce),
        "nonce": "private (sealed/nonce)",
    }


def read_sealed(run_dir: Path, released: dict) -> dict:
    """The sealed document, after checking it against the released commitment."""
    run_dir = Path(run_dir)
    ref = (released or {}).get("sealed") or {}
    if ref.get("scheme") != COMMIT_SCHEME or not ref.get("commitment"):
        raise SealError("the freeze record holds no sealed commitment")
    try:
        body = (run_dir / SEALED_FILE).read_bytes().rstrip(b"\n")
        nonce = (run_dir / NONCE_FILE).read_text().strip()
    except OSError as e:
        raise SealError(f"sealed files unreadable: {e}") from e
    if commitment(body, nonce) != ref["commitment"]:
        raise SealError("the sealed contents do not match the released commitment")
    doc = json.loads(body)
    if doc.get("schema") != SEALED_SCHEMA:
        raise SealError(f"sealed schema {doc.get('schema')!r} is not {SEALED_SCHEMA}")
    return doc


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------
# Model lock
# ----------------------------------------------------------------------------


def planned_contenders(cfg: dict) -> tuple[str, ...]:
    """The contenders `[model_lock]` of a configuration plans: what the sealed builder releases
    in the freeze record. Every later check reads them from that record (`frozen_contenders`)."""
    names = tuple((cfg.get("model_lock") or {}).get("contenders") or ())
    if not names or len(set(names)) != len(names):
        raise SealError("f_corpus.toml [model_lock] contenders must list distinct names")
    return names


def frozen_contenders(freeze_doc: dict) -> tuple[str, ...]:
    """The planned contenders the freeze record released (`model_lock.planned_contenders`)."""
    names = (freeze_doc.get("model_lock") or {}).get("planned_contenders")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n for n in names)
        or len(set(names)) != len(names)
    ):
        raise SealError("the freeze record releases no distinct planned contenders")
    return tuple(names)


def frozen_config_problems(freeze_doc: dict, cfg: Any) -> list[str]:
    """Why `cfg` is not the configuration this corpus was frozen with. Empty when it is: the
    loaded configuration's file hashes to the freeze record's `config.sha256`."""
    want = (freeze_doc.get("config") or {}).get("sha256")
    if not isinstance(want, str) or len(want) != 64:
        return ["the freeze record holds no configuration hash"]
    got = config_sha256(cfg)
    if got != want:
        why = (
            "the configuration is not the one the corpus was frozen with (sha256 "
            f"{str(got)[:16]} is not {want[:16]}): sealed values use the frozen configuration only"
        )
        return [why]
    return []


def config_sha256(cfg: Any) -> str | None:
    """SHA-256 of a loaded configuration's file (`f_corpus.config_sha256`), or None."""
    path = cfg.get("_path") if isinstance(cfg, dict) else None
    if not path:
        return None
    try:
        return file_sha256(Path(path))
    except OSError:
        return None


def lock_problems(
    lock: Any, freeze_doc: dict, freeze_sha: str, cfg: dict | None = None
) -> list[str]:
    """Why `lock` cannot open this freeze's sealed contents. Empty when it can.

    The planned contenders are the freeze record's own (`frozen_contenders`). `cfg` is consulted
    only for a record that releases none (a test fixture, never a schema /3 freeze: `unseal`
    and `write_lock` refuse such a record outright); when both name contenders they must
    agree."""
    if not isinstance(lock, dict):
        return ["no model lock: every planned contender must be locked or withdrawn first"]
    out = []
    if (freeze_doc.get("model_lock") or {}).get("planned_contenders") is not None or cfg is None:
        try:
            planned = frozen_contenders(freeze_doc)
        except SealError as e:
            return [str(e)]
        if (
            cfg is not None
            and (cfg.get("model_lock") or {}).get("contenders") is not None
            and planned_contenders(cfg) != planned
        ):
            out.append("the configuration plans other contenders than the freeze record")
    else:
        planned = planned_contenders(cfg)
    if lock.get("schema") != LOCK_SCHEMA:
        out.append(f"model lock schema {lock.get('schema')!r} is not {LOCK_SCHEMA}")
    corpus = lock.get("corpus") or {}
    if corpus.get("freeze_sha256") != freeze_sha:
        out.append("the model lock names another freeze record")
    if corpus.get("sealed_commitment") != ((freeze_doc.get("sealed") or {}).get("commitment")):
        out.append("the model lock names another sealed commitment")
    contenders = lock.get("contenders")
    contenders = contenders if isinstance(contenders, dict) else {}
    for name in planned:
        c = contenders.get(name)
        if not isinstance(c, dict):
            out.append(f"contender {name} is pending (neither locked nor withdrawn)")
            continue
        if c.get("status") == "withdrawn":
            if c.get("irrevocable") is not True or not str(c.get("reason") or "").strip():
                out.append(
                    f"contender {name}: a withdrawal must be irrevocable with a reason "
                    '(needs "irrevocable": true and a non-empty "reason")'
                )
        elif c.get("status") == "locked":
            missing = [k for k in LOCKED_FIELDS if not c.get(k)]
            if missing:
                out.append(f"contender {name}: lock lacks {missing}")
            seeds = c.get("seeds")
            if (
                not isinstance(seeds, list)
                or not seeds
                or len({json.dumps(s) for s in seeds}) != len(seeds)
            ):
                out.append(f"contender {name}: a declared, distinct prediction seed set is needed")
        else:
            out.append(f"contender {name}: status must be locked or withdrawn")
    extra = sorted(set(contenders) - set(planned))
    if extra:
        out.append(f"contenders not planned in the freeze record: {extra}")
    return out


def contender_plan_problems(freeze_doc: dict, cfg: Any) -> list[str]:
    """Why the configuration and the freeze record do not plan the same contenders. Unsealing
    and the lock compare them after `frozen_config_problems` passes, so a record whose
    `model_lock.planned_contenders` was edited after the freeze opens nothing."""
    try:
        planned = frozen_contenders(freeze_doc)
    except SealError as e:
        return [str(e)]
    try:
        want = planned_contenders(cfg if isinstance(cfg, dict) else {})
    except SealError as e:
        return [f"the frozen configuration: {e}"]
    if want != planned:
        why = (
            "the freeze record's planned contenders are not the frozen configuration's "
            f"({list(planned)} released, {list(want)} frozen)"
        )
        return [why]
    return []


def c_contender_entry(c_run: Path) -> tuple[dict, dict]:
    """Experiment C's entry recomputed from C's own learner lock in `c_run`
    (`c_lock.contender`), and that lock."""
    from oal.program import c_lock

    try:
        doc = c_lock.read(Path(c_run))
    except c_lock.LockRefused as e:
        raise SealError(str(e)) from e
    if doc is None:
        raise SealError(f"{c_run}: no {c_lock.LOCK_FILE} (C's learner lock)")
    try:
        return c_lock.contender(doc), doc
    except c_lock.LockRefused as e:
        raise SealError(str(e)) from e


def c_entry_problems(lock: Any, freeze_doc: dict, freeze_sha: str) -> list[str]:
    """Why the lock's `c_ranker` entry is not Experiment C's own: a locked entry must equal the
    entry recomputed from the learner lock the model lock names (`c_ranker_source`), and that
    learner lock must have been fitted on this freeze's corpus. Nothing for a withdrawn or
    absent entry."""
    from oal.program import c_lock

    if not isinstance(lock, dict):
        return []
    entry = (lock.get("contenders") or {}).get(C_CONTENDER)
    if not isinstance(entry, dict) or entry.get("status") != "locked":
        return []
    src = lock.get("c_ranker_source") or {}
    path = src.get("learner_lock")
    if not path:
        why = (
            f"contender {C_CONTENDER}: the lock names no learner lock of Experiment C to "
            "recompute its entry from (f_seal lock --c-run DIR)"
        )
        return [why]
    try:
        want, doc = c_contender_entry(Path(path).parent)
    except SealError as e:
        return [f"contender {C_CONTENDER}: {e}"]
    out = []
    if src.get("learner_lock_file_sha256") != c_lock.file_sha256(Path(path)):
        out.append(f"contender {C_CONTENDER}: C's learner lock changed after the model lock")
    diff = sorted(
        k for k in set(want) | set(entry) if canonical(want.get(k)) != canonical(entry.get(k))
    )
    if diff:
        out.append(
            f"contender {C_CONTENDER}: the entry differs from C's own learner lock in {diff}"
        )
    source = doc.get("source") or {}
    if source.get("freeze_sha256") != freeze_sha or source.get("sealed_commitment") != (
        (freeze_doc.get("sealed") or {}).get("commitment")
    ):
        out.append(
            f"contender {C_CONTENDER}: C's learner lock was not fitted on this freeze's corpus"
        )
    return out


def write_lock(
    run_dir: Path,
    contenders: dict,
    out: Path | None = None,
    *,
    cfg: dict | None = None,
    c_run: Path | None = None,
) -> Path:
    """Bind a contenders record to this corpus's freeze and write the lock (refusing an
    incomplete one). The planned contenders are the freeze record's, which must be the frozen
    configuration's (`cfg`, default the configuration file, which must hash to the record's
    `config.sha256`). C's entry is recomputed from C's own learner lock in `c_run`: an entry
    the contenders file gives must equal it, and one it omits is taken from it."""
    from oal.program import c_lock, f_audit
    from oal.program import f_corpus as F

    run_dir = Path(run_dir)
    freeze_path = run_dir / "freeze.json"
    freeze_doc = json.loads(freeze_path.read_text())
    if freeze_doc.get("schema") != f_audit.FREEZE_SCHEMA:
        raise SealError(
            f"freeze schema {freeze_doc.get('schema')!r} is refused: {f_audit.FREEZE_SCHEMA} "
            "is required"
        )
    if cfg is None:
        try:
            cfg = F.load_config()
        except (ValueError, KeyError, OSError) as e:
            raise SealError(f"the frozen configuration: {e}") from e
    contenders = dict(contenders)
    freeze_sha = file_sha256(freeze_path)
    lock = {
        "schema": LOCK_SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": {
            "freeze_sha256": freeze_sha,
            "sealed_commitment": (freeze_doc.get("sealed") or {}).get("commitment"),
            "profile": freeze_doc.get("profile"),
            "tier": freeze_doc.get("tier"),
        },
        "contenders": contenders,
    }
    problems = frozen_config_problems(freeze_doc, cfg)
    if not problems:
        problems += contender_plan_problems(freeze_doc, cfg)
    if c_run is not None:
        entry, _doc = c_contender_entry(Path(c_run))
        contenders.setdefault(C_CONTENDER, entry)
        path = (Path(c_run) / c_lock.LOCK_FILE).resolve()
        lock["c_ranker_source"] = {
            "learner_lock": str(path),
            "learner_lock_sha256": _doc.get("lock_sha256"),
            "learner_lock_file_sha256": c_lock.file_sha256(path),
        }
    problems += lock_problems(lock, freeze_doc, freeze_sha, cfg)
    problems += c_entry_problems(lock, freeze_doc, freeze_sha)
    if problems:
        raise SealError("model lock refused: " + "; ".join(problems))
    out = Path(out) if out else run_dir / LOCK_FILE
    if out.exists():
        raise SealError(f"{out} exists: a model lock is written once")
    write_atomic(out, json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return out


def _first_lock_sha(run_dir: Path) -> str | None:
    log = Path(run_dir) / UNSEAL_LOG
    if not log.exists():
        return None
    for line in log.read_text().splitlines(keepends=True):
        if line.strip() and line.endswith("\n"):  # not a last line cut short by a kill
            return json.loads(line).get("lock_sha256")
    return None


def unseal(
    run_dir: Path,
    cfg: dict,
    *,
    command: str,
    lock_path: Path | None = None,
    model: str | None = None,
    detail: dict | None = None,
) -> tuple[dict, dict]:
    """Open the sealed document for `command` (`baselines` or `score`): the freeze record must be
    the current schema, `cfg` the configuration it was frozen with (its file's SHA-256 is the
    record's `config.sha256`), the model lock complete for the record's planned contenders and
    bound to it (and the same lock as every earlier unsealing), the commitment must verify; the
    event is logged, with the configuration's hash, before anything is returned. Returns
    (sealed document, lock). For `score`, `model` must be a locked contender."""
    from oal.program import f_audit
    from oal.program.launch import append_rows

    run_dir = Path(run_dir)
    freeze_path = run_dir / "freeze.json"
    try:
        freeze_doc = json.loads(freeze_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SealError(f"no readable freeze record: {e}") from e
    if freeze_doc.get("schema") != f_audit.FREEZE_SCHEMA:
        raise SealError(
            f"freeze schema {freeze_doc.get('schema')!r} is refused: {f_audit.FREEZE_SCHEMA} "
            "is required"
        )
    lock_path = Path(lock_path) if lock_path else run_dir / LOCK_FILE
    try:
        lock = json.loads(lock_path.read_text())
    except (OSError, json.JSONDecodeError):
        lock = None
    problems = frozen_config_problems(freeze_doc, cfg)
    if not problems:
        # The frozen configuration's contenders, against the record's: an edited record opens
        # nothing.
        problems += contender_plan_problems(freeze_doc, cfg)
    freeze_sha = file_sha256(freeze_path)
    problems += lock_problems(lock, freeze_doc, freeze_sha, cfg)
    problems += c_entry_problems(lock, freeze_doc, freeze_sha)
    lock_sha = file_sha256(lock_path) if lock is not None else None
    first = _first_lock_sha(run_dir)
    if first is not None and lock_sha != first:
        problems.append("the model lock differs from the one the first unsealing used")
    if model is not None and lock is not None:
        c = (lock.get("contenders") or {}).get(model)
        if not isinstance(c, dict) or c.get("status") != "locked":
            problems.append(f"{model} is not a locked contender")
    if problems:
        raise SealError("unsealing refused: " + "; ".join(problems))
    doc = read_sealed(run_dir, freeze_doc)
    # The caller's detail never replaces a field of the event itself.
    entry = {
        **(detail or {}),
        "unsealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command,
        "model": model,
        "lock_sha256": lock_sha,
        "config_sha256": config_sha256(cfg),
        "freeze_sha256": file_sha256(freeze_path),
        "commitment": freeze_doc["sealed"]["commitment"],
    }
    log = run_dir / UNSEAL_LOG
    append_rows(log, [entry], sort_keys=True)
    restrict(log)
    return doc, lock


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment F model lock and sealed contents")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lk = sub.add_parser("lock", help="write the model lock of a frozen corpus")
    lk.add_argument("dir", type=Path)
    lk.add_argument("contenders", type=Path, help="JSON {name: {status, ...}} for every contender")
    lk.add_argument("--out", type=Path, default=None)
    lk.add_argument(
        "--c-run",
        type=Path,
        default=None,
        help="Experiment C's run directory: c_ranker's entry is recomputed from its "
        "learner_lock.json (taken from it when CONTENDERS omits c_ranker; any difference is "
        "refused)",
    )
    v = sub.add_parser("verify", help="check the sealed contents against the commitment")
    v.add_argument("dir", type=Path)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "lock":
            doc = json.loads(args.contenders.read_text())
            if not isinstance(doc, dict):
                raise SealError(f"{args.contenders}: a JSON object {{name: entry}} is needed")
            path = write_lock(args.dir, doc, args.out, c_run=args.c_run)
            print(json.dumps({"lock": str(path), "sha256": file_sha256(path)}))
            return 0
        freeze_doc = json.loads((args.dir / "freeze.json").read_text())
        read_sealed(args.dir, freeze_doc)
        print(json.dumps({"sealed": "commitment verified"}))
        return 0
    except (SealError, OSError, json.JSONDecodeError) as e:
        print(f"f_seal: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import f_seal as _module  # noqa: PLW0406

    sys.exit(_module.main())
