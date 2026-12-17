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
Large files (rows, tensors, ledger) are committed by their plain SHA-256. The sealed document
also holds the released record itself (`released`: freeze.json without its `sealed` reference),
so every released field that decides anything (check statuses, status, reasons, quotas, rental
bits, tier, the hashes of the inputs) is bound to the commitment: `read_sealed` refuses a
freeze.json whose released fields differ from the sealed copy, naming the fields only.

**Release and holdback** (`RELEASE_LIST`, printed by `python -m oal.program.f_seal holdback
[--runs RUNS/program]`): every path under runs/program, releasable or held back with the reason,
while the joint lock is pending. The held-back files F writes are owner-only (mode 0600,
directories 0700: `restrict`, applied by `f_audit.hold_back` before the decision is published);
C writes its own owner-only when fitted on F's corpus. With `--runs` it also lists the releasable
files that hold the runs root or the home directory; `python -m oal.program.f_seal release --runs
RUNS/program --out NEW_DIR` copies the releasable files, those paths replaced by fixed
placeholders, and refuses when a held-back file would be copied (`scrubbed_copy`).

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
import re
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
# The sealed copy of the released record (freeze.json without its `sealed` reference).
RELEASED_KEY = "released"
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
    if RELEASED_KEY in doc:
        differ = released_differences(doc[RELEASED_KEY], released)
        if differ:
            raise SealError(
                f"the released record differs from the decision sealed with it in {differ}"
            )
    return doc


def released_view(freeze_doc: dict) -> dict:
    """What the sealed document binds of a released record: all of it but the reference to the
    sealed document itself, as JSON (what freeze.json holds)."""
    view = {k: v for k, v in (freeze_doc or {}).items() if k != "sealed"}
    return json.loads(json.dumps(view))


def released_differences(sealed_copy: Any, freeze_doc: dict, depth: int = 4) -> list[str]:
    """The released fields (dotted paths, at most `depth` deep; names only, never a value) in
    which `freeze_doc` differs from the copy sealed with the decision. Empty when they agree."""

    def walk(a: Any, b: Any, prefix: str, left: int) -> list[str]:
        if canonical(a) == canonical(b):
            return []
        if left == 0 or not isinstance(a, dict) or not isinstance(b, dict):
            return [prefix or "(the whole record)"]
        out = []
        for k in sorted(set(a) | set(b)):
            path = f"{prefix}.{k}" if prefix else str(k)
            out += walk(a[k], b[k], path, left - 1) if k in a and k in b else [path]
        return out or [prefix or "(the whole record)"]

    return walk(sealed_copy, released_view(freeze_doc), "", depth)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------
# Release and holdback: every path under runs/program
# ----------------------------------------------------------------------------

RELEASE = "releasable"
HOLD = "held back"
# Until the joint lock and a logged unsealing (review of the operator sequence: "Publish
# report.html plus C's report.md"). Paths are relative to runs/program; `*` is one path
# segment or part of one, `**` any number of segments; the first pattern that matches decides.
# A study directory's own segment (`dev`, `eval`, a set-aside `dev.<time>`) is `*`. F's own
# held-back files are owner-only by the program (f_audit.hold_back); the others are listed for
# the releaser and their writers are unchanged. A path matching no pattern is a defect of this
# list (`python -m oal.program.f_seal holdback --runs DIR` exits 3).
_F_ROWS = "raw rows, answer labels and their order (reconstruct every sealed F statistic)"
_C_INTERNAL = (
    "learner-lock internals of C (thresholds, selection tables, F export memberships and rows "
    "by stratum): the report states C's lock status and digest"
)
_C_ANALYSIS = (
    "raw C analysis: calibration bins with counts, threshold tables, thresholds, fallback "
    "rates and per-seed detail (reconstructible F information)"
)
RELEASE_LIST: tuple[tuple[str, str, str], ...] = (
    # Anywhere: console logs and a runner's binding to the program freeze.
    ("**/*.log", HOLD, "console log (may print detail a released surface withholds)"),
    ("**/*.out", HOLD, "console output of a command (may print withheld detail)"),
    ("**/freeze-binding.json", RELEASE, "binding of a run directory to the program freeze"),
    ("**/freeze-binding.*.json", RELEASE, "an earlier binding a development rebinding set aside"),
    ("**/COMMIT", RELEASE, "the revision a runner ran"),
    # The program.
    ("report.html", RELEASE, "the program's report: the release surface"),
    ("freeze.json", RELEASE, "the program freeze record (build, fingerprint, revision)"),
    ("freeze-dev*.json", RELEASE, "the development freeze record and earlier ones"),
    ("gates*.json", RELEASE, "entry gate verdicts"),
    ("plan*.json", RELEASE, "the plan (immutable once frozen)"),
    ("steps*.jsonl", RELEASE, "the launcher's record of attempts, exits and costs"),
    ("steps*.jsonl.torn", RELEASE, "a steps line a crash cut short, kept with time and offset"),
    ("program.lock", RELEASE, "the empty file run_all.sh and the launcher lock (one writer)"),
    ("run_all.pid", RELEASE, "run_all.sh's pid while it runs, for the operator's stop"),
    ("run_all.pid.tmp", RELEASE, "run_all.sh's pid being written"),
    ("launches/*.json", RELEASE, "a launch's heartbeat: liveness and the attempts it ran"),
    ("launches/*.tmp", RELEASE, "a launch's heartbeat being written"),
    ("timings*.json", RELEASE, "measured costs"),
    ("contingency*.json", RELEASE, "the contingency record (window and drop order)"),
    ("f-decisions.jsonl", RELEASE, "F's program decision record: commitment, hash, pass bits"),
    ("checklist/*.json", RELEASE, "freeze checklist attestations (provenance)"),
    ("attic/*/freeze*.json", RELEASE, "a superseded freeze record"),
    ("attic/*/gates*.json", RELEASE, "superseded gate verdicts"),
    ("attic/*/plan*.json", RELEASE, "a superseded plan"),
    ("contenders.json", HOLD, "the operator's contenders for the model lock: " + _C_INTERNAL),
    # Records the report reads beside the six studies (report.PROGRAM_RECORDS): the section 8
    # profile (run_profile.sh) and ruling J's placement screen, on development parents only.
    ("profile/**", RELEASE, "the section 8 execution profile on the integration namespace"),
    ("placement/**", RELEASE, "ruling J's placement screen on development parents (exploratory)"),
    # Experiments A, B and E: rows, analyses, traces and reports hold no sealed F value and no
    # withheld C detail.
    ("a/**", RELEASE, "Experiment A's rows, analysis, sweeps and traces"),
    ("b/**", RELEASE, "Experiment B's rows and report"),
    ("e/**/*.jsonl.torn", RELEASE, "an invocation or batch line a crash cut short, kept"),
    ("e/**", RELEASE, "Experiment E's rows, trajectories, analysis and report"),
    # Experiment D: results releasable, trained weights held back.
    ("d/**/checkpoints/**", HOLD, "checkpoint internals: trained weights and optimiser state"),
    ("d/**/*.pt", HOLD, "checkpoint internals: trained weights"),
    ("d/**/*.pt.tmp", HOLD, "checkpoint internals: a checkpoint being written"),
    ("d/**", RELEASE, "Experiment D's runs, evaluations, curves and report"),
    # Experiment C (written by c_judgment and c_lock).
    ("c/*/report.md", RELEASE, "C's own report: a release surface"),
    ("c/*/manifest.json", RELEASE, "C's run manifest: provenance and status"),
    ("c/*/fit_cost.json", RELEASE, "measured costs and the fixed decision counts"),
    ("c/*/eval_rows.*", RELEASE, "C's judgment rows on its own parents (no F row)"),
    ("c/*/rstar_age_rows.*", RELEASE, "R*age's rows on C's own parents (no F row)"),
    ("c/*/policy_rows.jsonl", RELEASE, "the locked rankers' choices on C's own parents"),
    ("c/*/demo_rows.*", RELEASE, "C's development demonstrations (development only, no F row)"),
    ("c/*/analysis.json", HOLD, _C_ANALYSIS),
    ("c/*/learner_lock.json", HOLD, _C_INTERNAL),
    ("c/*/check8_learner.json", HOLD, "check 8 detail of the fitted rankers: " + _C_INTERNAL),
    ("c/*/blocked.json", HOLD, "the selection tables of a blocked threshold choice"),
    ("c/*/models/**", HOLD, "fitted ranker weights and their stage keys"),
    # Experiment F (f_corpus, f_audit, f_export, f_seal; the dry run's work directory).
    ("f/*/freeze.json", RELEASE, "F's released record: pass or fail, provenance, commitments"),
    ("f/*/.freeze.json.tmp", RELEASE, "F's released record being written (not yet a decision)"),
    ("f/*/c_admission.json", RELEASE, "whether F's corpus admits C, by property and pass bits"),
    ("f/*/generation.json", RELEASE, "the generation's binding and output hashes"),
    ("f/*/run.json", RELEASE, "the generation's provenance, fixed quotas and wall time"),
    ("f/*/wall.json", RELEASE, "wall times of the generation, audit and dry run"),
    ("f/*/run_sealed.json", HOLD, "sealed generation detail: shortfalls, stop measurements"),
    ("f/*/rows.jsonl", HOLD, _F_ROWS),
    ("f/*/ledger.jsonl", HOLD, "per-parent and per-decision ledger: sealed counts and order"),
    ("f/*/tensors.npz", HOLD, _F_ROWS),
    ("f/*/parents.json", HOLD, "train and dev memberships (equal to sealed split counts)"),
    ("f/*/assembly-*/**", HOLD, "assembled splits with labels, the test and holdout included"),
    ("f/*/audit/**", HOLD, "detailed audit logs"),
    ("f/*/exports/**", HOLD, "the train, dev and rental exports: every label, tie and rule action"),
    ("f/*/dryrun/**", HOLD, "the dry run's work: predictions with dev targets, checkpoints"),
    ("f/*/dryrun.json", HOLD, "the dry run's result with dev exact match (report: pass bit)"),
    ("f/*/sealed/unsealed.jsonl.torn", HOLD, "an unsealing line a crash cut short, kept"),
    ("f/*/sealed/**", HOLD, "the sealed document, the private nonce and the unsealing log"),
    ("f/*/model_lock.json", HOLD, "the joint model lock: " + _C_INTERNAL),
    ("f/*/answers/**", HOLD, "a contender's answers on sealed test examples"),
    ("f/*/scores/**", HOLD, "scores on sealed test examples (released through the report)"),
)


def _pattern_regex(pattern: str) -> re.Pattern:
    segs = pattern.split("/")
    out = []
    for i, seg in enumerate(segs):
        last = i == len(segs) - 1
        if seg == "**":
            out.append(".+" if last else "(?:[^/]+/)*")
        else:
            out.append(re.escape(seg).replace(r"\*", "[^/]*") + ("" if last else "/"))
    return re.compile("".join(out) + r"\Z")


_RELEASE_RE = tuple((_pattern_regex(p), s, w, p) for p, s, w in RELEASE_LIST)


def release_status(rel: str) -> tuple[str, str, str] | None:
    """(status, why, pattern) of a path relative to runs/program, or None when the list does
    not name it."""
    rel = Path(rel).as_posix()
    for rx, status, why, pattern in _RELEASE_RE:
        if rx.match(rel):
            return status, why, pattern
    return None


def release_listing(runs: Path) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Every file under `runs` (runs/program) with its status and reason, and the files the
    list does not name."""
    runs = Path(runs)
    rows, unlisted = [], []
    for p in sorted(runs.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(runs).as_posix()
        got = release_status(rel)
        if got is None:
            unlisted.append(rel)
        else:
            rows.append((rel, got[0], got[1]))
    return rows, unlisted


# This machine's paths in releasable files (run manifests, freeze records, trace headers):
# replaced, in the scrubbed copy a releaser publishes, by fixed placeholders.
RUNS_PLACEHOLDER = "<runs-root>"
HOME_PLACEHOLDER = "<home>"


class ReleaseRefused(SealError):
    """The scrubbed release copy is refused before anything is written."""


def path_markers(runs: Path) -> list[tuple[bytes, bytes]]:
    """(path, placeholder) pairs no released file may hold, most specific first: the runs
    root (the directory holding ``runs/program``) and the home directory, each as given and
    resolved."""
    runs = Path(runs)
    pairs = [(str(r), RUNS_PLACEHOLDER) for r in (runs.absolute().parent, runs.resolve().parent)]
    pairs += [(str(h), HOME_PLACEHOLDER) for h in (Path.home(), Path.home().resolve())]
    out: list[tuple[bytes, bytes]] = []
    for text, ph in sorted(pairs, key=lambda x: -len(x[0])):
        if len(text) > 1 and text.encode() not in [t for t, _ in out]:
            out.append((text.encode(), ph.encode()))
    return out


def releasable_with_paths(runs: Path) -> list[tuple[str, list[str]]]:
    """Every releasable file under ``runs`` that holds the runs root or the home directory,
    with the placeholders that would replace them."""
    markers = path_markers(runs)
    rows, _ = release_listing(runs)
    out = []
    for rel, status, _why in rows:
        if status != RELEASE:
            continue
        data = (Path(runs) / rel).read_bytes()
        hit = list(dict.fromkeys(ph.decode() for t, ph in markers if t in data))
        if hit:
            out.append((rel, hit))
    return out


def scrubbed_copy(runs: Path, out: Path) -> dict:
    """Copy every releasable file under ``runs`` (runs/program) to the new directory ``out``,
    at the same relative path, with the runs root and the home directory replaced by
    :data:`RUNS_PLACEHOLDER` and :data:`HOME_PLACEHOLDER`. Refused (:class:`ReleaseRefused`,
    nothing written) when ``out`` exists and is not empty or lies inside ``runs``, when a file is
    not in the list, when a releasable path is a link to a held-back or outside file (a
    held-back file would be copied), and when a file that is not text holds such a path."""
    runs, out = Path(runs), Path(out)
    if not runs.is_dir():
        raise ReleaseRefused(f"{runs} is not a directory")
    real = runs.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ReleaseRefused(f"{out} exists and is not an empty directory: give a new one")
    if out.resolve() == real or real in out.resolve().parents:
        raise ReleaseRefused(f"{out} lies inside {runs}")
    rows, unlisted = release_listing(runs)
    if unlisted:
        raise ReleaseRefused(
            f"{len(unlisted)} files the list does not name (e.g. {unlisted[0]}): classify them "
            "first (holdback --runs)"
        )
    markers = path_markers(runs)
    plan: list[tuple[str, bytes]] = []
    for rel, status, _why in rows:
        if status != RELEASE:
            continue
        p = runs / rel
        target = p.resolve()
        if p.is_symlink() or target != real / rel:
            inside = real in target.parents
            st = release_status(target.relative_to(real).as_posix()) if inside else None
            if st is None or st[0] != RELEASE:
                raise ReleaseRefused(
                    f"{rel} links to {'a held-back' if inside else 'an outside'} file "
                    f"({target}): a held-back file would be copied"
                )
        data = p.read_bytes()
        if any(t in data for t, _ in markers):
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                raise ReleaseRefused(
                    f"{rel} is not text and holds this machine's path: it cannot be scrubbed"
                ) from None
            for t, ph in markers:
                data = data.replace(t, ph)
        plan.append((rel, data))
    scrubbed = 0
    for rel, data in plan:
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        scrubbed += data != (runs / rel).read_bytes()
    return {"out": str(out), "files": len(plan), "scrubbed": scrubbed}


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
    try:  # a lock is never bound to a record that differs from the decision sealed with it
        read_sealed(run_dir, freeze_doc)
    except (SealError, ValueError) as e:
        problems.append(str(e))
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
    from oal.program.launch import append_rows, torn_path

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
    restrict(log, torn_path(log))  # a line a kill cut short is kept beside it, held back too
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
    h = sub.add_parser(
        "holdback",
        help="print what a releaser may publish and what is held back while the joint lock is "
        "pending (status, pattern, reason); with --runs, every file of a run directory",
    )
    h.add_argument(
        "--runs",
        type=Path,
        default=None,
        help="runs/program: print status and path of every file under it; exit 3 when a file "
        "is not in the list",
    )
    rel = sub.add_parser(
        "release",
        help="copy every releasable file of a run directory into a new directory, with the "
        "runs root and the home directory replaced by fixed placeholders; refused (exit 2, "
        "nothing written) when a held-back file would be copied",
    )
    rel.add_argument("--runs", type=Path, required=True, help="runs/program")
    rel.add_argument("--out", type=Path, required=True, help="a new (or empty) directory")
    args = ap.parse_args(argv)
    if args.cmd == "holdback":
        return _holdback_main(args.runs)
    if args.cmd == "release":
        try:
            done = scrubbed_copy(args.runs, args.out)
        except (ReleaseRefused, OSError) as e:
            print(f"f_seal release: refused: {e}", file=sys.stderr)
            return 2
        print(json.dumps(done))
        return 0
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


def _holdback_main(runs: Path | None) -> int:
    if runs is None:
        for pattern, status, why in RELEASE_LIST:
            print(f"{status}\t{pattern}\t{why}")
        return 0
    if not Path(runs).is_dir():
        print(f"f_seal holdback: refused: {runs} is not a directory", file=sys.stderr)
        return 2
    rows, unlisted = release_listing(runs)
    for rel, status, _why in rows:
        print(f"{status}\t{rel}")
    for rel in unlisted:
        print(f"not listed\t{rel}")
    # Releasable files that hold this machine's paths: publish the scrubbed copy (release).
    paths = releasable_with_paths(runs)
    for rel, hit in paths:
        print(f"releasable, holds a path\t{rel}\t{','.join(hit)}")
    held = sum(1 for r in rows if r[1] == HOLD)
    print(
        json.dumps(
            {
                "files": len(rows) + len(unlisted),
                "held_back": held,
                "not_listed": unlisted,
                "releasable_with_paths": len(paths),
            }
        ),
        file=sys.stderr,
    )
    if paths:
        print(
            f"{len(paths)} releasable files hold the runs root or the home directory: publish "
            f"the copy `python -m oal.program.f_seal release --runs {runs} --out NEW_DIR` writes",
            file=sys.stderr,
        )
    return 3 if unlisted else 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import f_seal as _module  # noqa: PLW0406

    sys.exit(_module.main())
