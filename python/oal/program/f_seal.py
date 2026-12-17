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
while the joint lock is pending. In `attic/` only the superseded freeze, gate and plan records
and the freeze bindings are releasable; everything else of the development runs and rehearsals
set aside there is held back. The held-back files F writes are owner-only (mode 0600,
directories 0700: `restrict`, applied by `f_audit.hold_back` before the decision is published);
C writes its own owner-only when fitted on F's corpus. With `--runs` it also lists the releasable
files that hold this machine's paths and whatever of this machine would remain after the scrub;
`python -m oal.program.f_seal release --runs RUNS/program --out NEW_DIR` copies the releasable
files, those paths replaced by fixed placeholders, with a record of each altered file's original
and published hashes, and refuses when a held-back file would be copied or anything of this
machine remains (`scrubbed_copy`): the host name as a whole word anywhere (reword a file that
names it) and the login name as a path component (`remaining`). The login name as a word
outside a path is only a warning of holdback (`login_words`).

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
import shutil
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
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
    # Everything else run_all.sh set aside before the freeze: development runs (a-dev.*,
    # c-dev.*) and rehearsals. They predate the held-out run, so none holds a sealed value,
    # but none is a registered result, and a rehearsal of F and C holds F's development rows.
    (
        "attic/**",
        HOLD,
        "development runs and rehearsals set aside before the freeze: not registered results",
    ),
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


# This machine's paths in releasable files (run manifests, freeze records, gate commands, trace
# headers): replaced, in the scrubbed copy a releaser publishes, by fixed placeholders. The
# markers come from this process and from the run's own records, because release may run later,
# from another shell or another checkout. Most specific first: a longer path is replaced before
# a shorter one it lies in.
RUNS_PLACEHOLDER = "<runs-root>"
CHECKOUT_PLACEHOLDER = "<checkout>"
PYTHON_PLACEHOLDER = "<python-env>"
TARGET_PLACEHOLDER = "<target>"
NATIVE_PLACEHOLDER = "<native-module>"
TMP_PLACEHOLDER = "<tmp>"
HOME_PLACEHOLDER = "<home>"
PLACEHOLDERS = {
    RUNS_PLACEHOLDER: "the directory holding runs/program",
    CHECKOUT_PLACEHOLDER: "the repository checkout the run used",
    PYTHON_PLACEHOLDER: "the Python interpreter's environment (sys.prefix)",
    TARGET_PLACEHOLDER: "the cargo target directory (CARGO_TARGET_DIR)",
    NATIVE_PLACEHOLDER: "the directory of the loaded oal_engine extension",
    TMP_PLACEHOLDER: "the temporary directory",
    HOME_PLACEHOLDER: "the home directory",
}
# The record the copy carries of what the scrub changed: every altered file with the SHA-256 of
# its original bytes (the hashes the report and the other records state) and of its published
# bytes, and the placeholders used.
SCRUB_RECORD = "RELEASE_SCRUB.json"
SCRUB_SCHEMA = "oal.release.scrub/1"
# Repository paths whose absolute form in a record names the checkout the run used.
CHECKOUT_ANCHORS = ("experiments/program", "experiments/fleet", "scenarios/families")
# Characters that continue a path component: a marker followed by one is another path.
_PATH_CHAR = rb"A-Za-z0-9._~+-"
# Characters that end a path token in text, JSON, HTML or a command line.
_TOKEN_END = b" \t\r\n\"'<>`,;|()[]{}="
# Files whose text is HTML or XML: a placeholder is written there escaped.
_MARKUP = (".html", ".htm", ".svg", ".xml")


class ReleaseRefused(SealError):
    """The scrubbed release copy is refused before anything is written."""


def _paths_of(p: str) -> list[str]:
    """``p`` as given (absolute) and resolved."""
    return list(dict.fromkeys((os.path.abspath(p), os.path.realpath(p))))


def _deep_enough(p: str) -> bool:
    # A top-level directory (/usr, /tmp, /opt) names nothing of this machine.
    return len(Path(p).parts) >= 3


def _env_root(python: str) -> str:
    """The environment an interpreter path lies in: the directory above its bin/ (Scripts/)."""
    d = os.path.dirname(python)
    return os.path.dirname(d) if os.path.basename(d) in ("bin", "Scripts") else d


def _target_of(native: str) -> str | None:
    """The cargo target directory above a native module built into ``program-pyext``."""
    parts = Path(native).parts
    if "program-pyext" in parts[1:]:
        return str(Path(*parts[: parts.index("program-pyext")]))
    return None


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def recorded_paths(runs: Path) -> dict[str, list[str]]:
    """What the run's own records say about the machine: the freeze record's path (whose
    runs/program gives the runs root), the interpreter the gates ran, the native module, the
    repository-relative files the freeze hashed (whose absolute form in a record names the
    checkout) and the host names C and the dry run recorded."""
    runs = Path(runs)
    out: dict[str, list[str]] = {"freeze": [], "python": [], "native": [], "repo": [], "host": []}
    for rel in ("freeze*.json", "attic/*/freeze*.json"):
        for p in sorted(runs.glob(rel)):
            doc = _load_json(p)
            if not isinstance(doc, dict):
                continue
            out["native"].append((doc.get("native_module") or {}).get("path"))
            for key in ("frozen_files", "decision_records_sha256"):
                out["repo"] += list((doc.get(key) or {}).keys())
    for rel in ("gates*.json", "attic/*/gates*.json"):
        for p in sorted(runs.glob(rel)):
            doc = _load_json(p)
            if isinstance(doc, dict):
                out["freeze"].append(doc.get("freeze"))
                out["python"].append(doc.get("python"))
                out["native"].append(doc.get("native_module_path"))
    for p in sorted(runs.rglob("freeze-binding*.json")):
        doc = _load_json(p)
        if isinstance(doc, dict):
            out["freeze"].append(doc.get("freeze"))
    for p in sorted(runs.glob("c/*/analysis.json")):
        doc = _load_json(p)
        if isinstance(doc, dict):
            out["host"].append((doc.get("timings_measured") or {}).get("host"))
    for p in sorted(runs.glob("f/*/dryrun/*/run.json")):
        doc = _load_json(p)
        if isinstance(doc, dict):
            out["host"] += [(s or {}).get("host") for s in doc.get("segments") or []]
    return {
        k: list(dict.fromkeys(str(v) for v in vs if isinstance(v, str) and v))
        for k, vs in out.items()
    }


def _home_of(p: str) -> str | None:
    parts = Path(p).parts
    if len(parts) >= 3 and parts[1] in ("home", "Users"):
        return str(Path(*parts[:3]))
    if len(parts) >= 2 and parts[1] == "root":
        return "/root"
    return None


def _token_before(data: bytes, end: int) -> bytes:
    """The path token in ``data`` that ends at ``end``."""
    start = end
    while start > 0 and data[start - 1] not in _TOKEN_END:
        start -= 1
    return data[start:end]


def _checkouts_in(data: bytes, anchors: list[str]) -> set[str]:
    """Absolute paths in ``data`` that hold a repository path below them: the checkouts."""
    out = set()
    for a in anchors:
        needle = b"/" + a.encode()
        i = data.find(needle)
        while i != -1:
            after = data[i + len(needle) : i + len(needle) + 1]
            if not after or not re.match(rb"[" + _PATH_CHAR + rb"]", after):
                tok = _token_before(data, i)
                if tok.startswith(b"/"):
                    out.add(tok.decode("utf-8", "replace"))
            i = data.find(needle, i + 1)
    return out


def _runs_roots_in(data: bytes, runs: Path) -> set[str]:
    """Absolute paths in ``data`` that hold ``program/`` followed by a file or directory of
    this run (``runs`` is runs/program): where the run's root was when a record was written
    (a run directory moved or copied since)."""
    out = set()
    needle = b"/program/"
    i = data.find(needle)
    while i != -1:
        tok = _token_before(data, i)
        end = j = i + len(needle)
        while end < len(data) and data[end] not in _TOKEN_END:
            end += 1
        rest = data[j:end].decode("utf-8", "replace").strip("/")
        if tok.startswith(b"/") and not tok.endswith(b"/experiments") and rest:
            first = rest.split("/")[0]
            if first and first not in (".", "..") and (runs / first).exists():
                out.add(tok.decode("utf-8", "replace"))
        i = data.find(needle, i + 1)
    return out


@dataclass
class Markers:
    """This machine's identifying strings for a run: paths with their placeholders (most
    specific first), home directories, login names and host names."""

    paths: list[tuple[str, str]]
    homes: list[str]
    logins: list[str]
    hosts: list[str]
    _variants: dict = field(default_factory=dict, repr=False)

    def needles(self) -> list[bytes]:
        """Every form of every marker path, for a quick test."""
        if "needles" not in self._variants:
            self._variants["needles"] = list(
                dict.fromkeys(f for m, _ in self.paths for f, _k in _forms(m))
            )
        return self._variants["needles"]

    def variants(self, markup: bool) -> list[tuple[str, list[tuple[re.Pattern, bytes]]]]:
        if markup not in self._variants:
            self._variants[markup] = [(ph, _variants(m, ph, markup)) for m, ph in self.paths]
        return self._variants[markup]


def machine_markers(runs: Path, texts: Iterable[bytes] = ()) -> Markers:
    """The markers of ``runs`` (runs/program), from this process and from the run's records:
    the runs root (as given, resolved, as the freeze path its records hold and wherever a
    record names a file of this run under another root), the checkout
    (this code's and every one a record names), the interpreter's environment (sys.prefix and
    the interpreter the gates ran), the cargo target and native module directories
    (CARGO_TARGET_DIR and the freeze and gate records), the temporary directory and the home
    directory, each as given and resolved; ``texts`` are the releasable records' bytes, searched
    for runs roots and checkouts."""
    import getpass
    import socket
    import tempfile

    runs = Path(runs)
    rec = recorded_paths(runs)
    pairs: list[tuple[str, str]] = []
    homes = {str(Path.home()), os.path.realpath(Path.home())}
    try:
        import pwd

        homes.add(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError):
        pass
    # Where the records name the runs root (a path followed by program/ and a file of this run:
    # the run was moved or copied since) and the checkout (a path ending in a file the freeze hashed or in one of the
    # program's directories).
    checkouts = {str(Path(__file__).resolve().parents[3])}
    roots = [str(runs.absolute().parent), str(runs.resolve().parent)]
    roots += [os.path.dirname(os.path.dirname(f)) for f in rec["freeze"]]
    anchors = sorted(set(rec["repo"]) | set(CHECKOUT_ANCHORS), key=len, reverse=True)
    for data in texts:
        data = data.replace(b"\\/", b"/")
        checkouts |= _checkouts_in(data, anchors)
        roots += sorted(_runs_roots_in(data, runs))
    # The runs root.
    pairs += [(p, RUNS_PLACEHOLDER) for r in roots for p in _paths_of(r)]
    # The checkout, unless it lies in a runs root.
    root_set = {p for p, _ in pairs}
    for c in checkouts:
        if not any(c == r or c.startswith(r + "/") for r in root_set):
            pairs += [(p, CHECKOUT_PLACEHOLDER) for p in _paths_of(c)]
    # The interpreter's environment.
    envs = [sys.prefix, sys.exec_prefix, _env_root(sys.executable)]
    for py in [sys.executable, *rec["python"]]:
        envs += [_env_root(p) for p in _paths_of(py)]
    pairs += [(p, PYTHON_PLACEHOLDER) for e in envs for p in _paths_of(e)]
    # The cargo target and the native module.
    targets = [os.environ.get("CARGO_TARGET_DIR", "")]
    natives = []
    for n in rec["native"]:
        for p in _paths_of(n):
            t = _target_of(p)
            targets.append(t or "")
            if t is None:
                natives.append(os.path.dirname(p))
    pairs += [(p, TARGET_PLACEHOLDER) for t in targets if t for p in _paths_of(t)]
    pairs += [(p, NATIVE_PLACEHOLDER) for n in natives for p in _paths_of(n)]
    # The temporary directory.
    for t in (tempfile.gettempdir(), os.environ.get("TMPDIR", "")):
        if t:
            pairs += [(p, TMP_PLACEHOLDER) for p in _paths_of(t)]
    # The home directory, this process's and the one the records' paths lie in.
    for p in [*rec["freeze"], *rec["python"], *rec["native"], *checkouts]:
        if (h := _home_of(p)) is not None:
            homes.add(h)
    homes = {h for h in homes if h and h != "/"}
    pairs += [(p, HOME_PLACEHOLDER) for h in homes for p in _paths_of(h)]
    seen: dict[str, str] = {}
    for text, ph in pairs:
        text = text.rstrip("/")
        if not text or text in seen:
            continue
        if ph in (RUNS_PLACEHOLDER, HOME_PLACEHOLDER) or _deep_enough(text):
            seen[text] = ph
    paths = sorted(seen.items(), key=lambda x: (-len(x[0]), x[0]))
    logins = set()
    for get in (getpass.getuser, lambda: os.environ.get("USER", ""), os.getlogin):
        try:
            logins.add(get())
        except (OSError, KeyError, ImportError):
            pass
    logins |= {Path(h).name for h in homes}
    hosts = {socket.gethostname(), *rec["host"]}
    hosts |= {h.split(".")[0] for h in hosts}
    hosts = {h for h in hosts if len(h) > 1 and h.lower() != "localhost"}
    return Markers(
        paths,
        sorted(homes, key=len, reverse=True),
        sorted(n for n in logins if n and n != "/"),
        sorted(hosts),
    )


def _forms(text: str) -> list[tuple[bytes, bytes]]:
    """``text`` (a marker) as plain text and as JSON, URL and HTML escape it, each with the
    kind of escape its placeholder takes."""
    import html
    from urllib.parse import quote

    return [
        (text.encode(), b""),
        (text.replace("/", "\\/").encode(), b""),
        (json.dumps(text)[1:-1].encode(), b""),
        (quote(text, safe="/").encode(), b"url"),
        (quote(text, safe="").encode(), b"url0"),
        (html.escape(text).encode(), b"html"),
    ]


def _variants(marker: str, ph: str, markup: bool) -> list[tuple[re.Pattern, bytes]]:
    """The patterns of ``marker``'s forms (each ending where a path component ends) with the
    placeholder ``ph`` escaped alike; in HTML or XML (``markup``) the plain form's placeholder
    is HTML-escaped. A form equal to an earlier one is skipped."""
    import html
    from urllib.parse import quote

    out, seen = [], set()
    for form, kind in _forms(marker):
        if kind == b"url":
            rep = quote(ph, safe="/").encode()
        elif kind == b"url0":
            rep = quote(ph, safe="").encode()
        elif kind == b"html" or markup:
            rep = html.escape(ph).encode()
        else:
            rep = ph.encode()
        if form in seen:
            continue
        seen.add(form)
        rx = re.compile(re.escape(form) + rb"(?![" + _PATH_CHAR + rb"])")
        out.append((rx, rep))
    return out


def scrub(data: bytes, rel: str, markers: Markers) -> tuple[bytes, list[str]]:
    """``data`` with every marker path replaced by its placeholder, in each form a text file
    may hold it (plain, JSON-escaped, URL-quoted, HTML-escaped), and the placeholders used. A
    file that is not UTF-8 text, or is compressed, is returned unchanged: what it holds stays
    and is reported by :func:`remaining`."""
    if _compressed(data) or not any(n in data for n in markers.needles()):
        return data, []
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return data, []
    used = []
    for ph, variants in markers.variants(rel.lower().endswith(_MARKUP)):
        for rx, rep in variants:
            data, n = rx.subn(rep, data)
            if n:
                used.append(ph)
    return data, list(dict.fromkeys(used))


def _compressed(data: bytes) -> bool:
    return (
        data[:2] == b"\x1f\x8b"
        or data[:3] == b"BZh"
        or data[:6] == b"\xfd7zXZ\x00"
        or (data[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"\x28\xb5\x2f\xfd"))
    )


def _inflated(data: bytes, name: str, depth: int = 0) -> list[tuple[str, bytes]]:
    """``data`` and, for a compressed file (zip and npz members, gzip, bzip2, xz), what it
    holds, each with a name; a compressed file that cannot be read is named with its reason."""
    import bz2
    import gzip
    import io
    import lzma
    import zipfile

    out = [(name, data)]
    if depth > 2 or not _compressed(data):
        return out
    try:
        if data[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    out += _inflated(z.read(info), f"{name}:{info.filename}", depth + 1)
        elif data[:2] == b"\x1f\x8b":
            out += _inflated(gzip.decompress(data), f"{name}:gunzip", depth + 1)
        elif data[:3] == b"BZh":
            out += _inflated(bz2.decompress(data), f"{name}:bunzip2", depth + 1)
        elif data[:6] == b"\xfd7zXZ\x00":
            out += _inflated(lzma.decompress(data), f"{name}:unxz", depth + 1)
        else:
            out.append((f"{name}: zstd-compressed, cannot be read here", b"\x00unreadable"))
    except (OSError, EOFError, ValueError, zipfile.BadZipFile, lzma.LZMAError):
        out.append((f"{name}: compressed and cannot be read", b"\x00unreadable"))
    return out


def _views(data: bytes) -> list[bytes]:
    """``data`` and its JSON-unescaped, URL-unquoted and HTML-unescaped readings (each only
    when the file holds such an escape)."""
    import html
    from urllib.parse import unquote_to_bytes

    out = [data]
    j = data
    if b"\\" in data:
        j = re.sub(
            rb"\\u([0-9a-fA-F]{4})",
            lambda m: chr(int(m.group(1), 16)).encode("utf-8", "replace"),
            data.replace(b"\\/", b"/"),
        )
        out.append(j)
    u = unquote_to_bytes(j) if b"%" in j else j
    if u is not j:
        out.append(u)
    if b"&" in u:
        out.append(html.unescape(u.decode("utf-8", "replace")).encode())
    return out


def remaining(data: bytes, rel: str, markers: Markers) -> list[str]:
    """What of this machine a (scrubbed) file still holds, in any form: the home directory,
    the login name as a path component, the host name, a ``<home>/`` remainder (a private
    path under the home directory no other marker covers), a path written from the home
    directory (``~/``, ``$HOME/``), also JSON-escaped, URL-quoted, HTML-escaped and inside
    compressed files. Each item names the path or word found.

    The host name counts as a whole word anywhere, in any case (not only in a path): a file
    that names it, in prose too, is refused, and the only remedy is to reword the file. The
    login name counts only as a path component (after ``/`` or ``\\``, or as ``~login/``): a
    login that is also an ordinary word would otherwise refuse ordinary text. Elsewhere it is
    not refused; ``holdback`` warns of it (:func:`login_words`)."""
    found: list[str] = []
    rxs = []
    if markers.homes:
        alt = b"|".join(re.escape(h.encode()) for h in markers.homes)
        rxs.append(
            ("the home directory", re.compile(rb"(?:" + alt + rb")(?![" + _PATH_CHAR + rb"])"))
        )
    if markers.logins:
        alt = b"|".join(re.escape(n.encode()) for n in markers.logins)
        rxs.append(
            (
                "the login name as a path component",
                re.compile(rb"(?<=[/\\])(?:" + alt + rb")(?![" + _PATH_CHAR + rb"])"),
            )
        )
    if markers.hosts:
        alt = b"|".join(re.escape(h.encode()) for h in markers.hosts)
        rxs.append(
            (
                "the host name",
                re.compile(rb"(?<![A-Za-z0-9-])(?:" + alt + rb")(?![A-Za-z0-9-])", re.IGNORECASE),
            )
        )
    rxs.append(("a private path under the home directory", re.compile(re.escape(b"<home>/"))))
    # The shell's spellings of the home directory, which no absolute marker matches.
    short = b"|".join([rb"\$HOME", rb"\$\{HOME\}", *(b"~" + re.escape(n.encode()) for n in ("", *markers.logins))])  # fmt: skip
    rxs.append(
        (
            "a path written from the home directory",
            re.compile(rb"(?<![" + _PATH_CHAR + rb"/])(?:" + short + rb")/"),
        )
    )
    for name, blob in _inflated(data, rel):
        if blob == b"\x00unreadable":
            found.append(name)
            continue
        for view in _views(blob):
            for what, rx in rxs:
                for m in rx.finditer(view):
                    end = m.end()
                    while end < len(view) and view[end] not in _TOKEN_END:
                        end += 1
                    tok = _token_before(view, m.start()) + view[m.start() : end]
                    item = f"{name}: {what}: {tok.decode('utf-8', 'replace')}"
                    if item not in found:
                        found.append(item)
    return found


def login_words(data: bytes, rel: str, markers: Markers) -> list[str]:
    """Where a releasable text file names the login name as a whole word outside a path (any
    case; a word in a token holding ``/`` or ``\\``, or starting with ``~``, is part of a path).
    Release does not refuse these (:func:`remaining` refuses the login only as a path
    component): ``holdback`` prints them as a warning, so a releaser can reword the file.
    Compressed and non-UTF-8 files are not read. Each item names the file and the token."""
    logins = [n for n in markers.logins if len(n) > 1]
    if not logins or _compressed(data):
        return []
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return []
    alt = b"|".join(re.escape(n.encode()) for n in logins)
    rx = re.compile(rb"(?<![A-Za-z0-9_-])(?:" + alt + rb")(?![A-Za-z0-9_-])", re.IGNORECASE)
    found: list[str] = []
    for view in _views(data):
        for m in rx.finditer(view):
            end = m.end()
            while end < len(view) and view[end] not in _TOKEN_END:
                end += 1
            tok = _token_before(view, m.start()) + view[m.start() : end]
            if b"/" in tok or b"\\" in tok or tok.startswith(b"~"):
                continue
            item = f"{rel}: the login name as a word: {tok.decode('utf-8', 'replace')}"
            if item not in found:
                found.append(item)
    return found


def _releasable(runs: Path) -> list[str]:
    rows, _ = release_listing(runs)
    return [rel for rel, status, _why in rows if status == RELEASE]


# Files larger than this are rows, not records: they are not searched for a checkout (what they
# hold is still scrubbed and checked).
_RECORD_MAX_BYTES = 64 << 20


def release_plan(runs: Path) -> tuple[list[tuple[str, str, bytes | None, list[str]]], list[str]]:
    """Every releasable file under ``runs``: (path, SHA-256 of its original bytes, its scrubbed
    bytes when the scrub altered it, else None, placeholders used), and every occurrence of this
    machine that remains after the scrub (``remaining``), each prefixed with its file."""
    plan, left, _warn = _release_plan(runs)
    return plan, left


def _release_plan(
    runs: Path,
) -> tuple[list[tuple[str, str, bytes | None, list[str]]], list[str], list[str]]:
    """:func:`release_plan`, and the login name as a word outside a path in what would be
    published (:func:`login_words`)."""
    runs = Path(runs)
    rels = _releasable(runs)
    markers = machine_markers(
        runs,
        (
            (runs / rel).read_bytes()
            for rel in rels
            if (runs / rel).stat().st_size <= _RECORD_MAX_BYTES
        ),
    )
    plan, left, warn = [], [], []
    for rel in rels:
        orig = (runs / rel).read_bytes()
        data, used = scrub(orig, rel, markers)
        sha = hashlib.sha256(orig).hexdigest()
        plan.append((rel, sha, data if data != orig else None, used))
        left += remaining(data, rel, markers)
        warn += login_words(data, rel, markers)
        del orig, data
    return plan, left, warn


def releasable_with_paths(runs: Path) -> list[tuple[str, list[str]]]:
    """Every releasable file under ``runs`` that holds this machine's paths, with the
    placeholders that would replace them."""
    plan, _ = release_plan(runs)
    return [(rel, used) for rel, _s, data, used in plan if data is not None]


def scrubbed_copy(runs: Path, out: Path) -> dict:
    """Copy every releasable file under ``runs`` (runs/program) to the new directory ``out``,
    at the same relative path, with this machine's paths (:func:`machine_markers`) replaced by
    fixed placeholders (:data:`PLACEHOLDERS`), and write :data:`SCRUB_RECORD` there: each
    altered file with the SHA-256 of its original and of its published bytes. Refused
    (:class:`ReleaseRefused`, nothing written) when ``out`` exists and is not empty or lies
    inside ``runs``, when a file is not in the list, when a releasable path is a link to a
    held-back or outside file (a held-back file would be copied), and while anything of this
    machine remains after the scrub (:func:`remaining`: the home directory, the login name as a
    path component, the host name, a ``<home>/`` remainder or a path written from the home
    directory, ``~/`` or ``$HOME/``, in any form), naming each file and what it holds."""
    runs, out = Path(runs), Path(out)
    if not runs.is_dir():
        raise ReleaseRefused(f"{runs} is not a directory")
    real = runs.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ReleaseRefused(f"{out} exists and is not an empty directory: give a new one")
    if out.resolve() == real or real in out.resolve().parents:
        raise ReleaseRefused(f"{out} lies inside {runs}")
    _rows, unlisted = release_listing(runs)
    if unlisted:
        raise ReleaseRefused(
            f"{len(unlisted)} files the list does not name (e.g. {unlisted[0]}): classify them "
            "first (holdback --runs)"
        )
    if (runs / SCRUB_RECORD).exists():
        raise ReleaseRefused(f"{runs / SCRUB_RECORD} exists: the copy writes its own")
    for rel in _releasable(runs):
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
    plan, left = release_plan(runs)
    if left:
        raise ReleaseRefused(
            f"{len(left)} occurrences of this machine remain after the scrub (remove or "
            "rewrite them in the run directory, then release again):\n  " + "\n  ".join(left)
        )
    files = [
        {
            "path": rel,
            "original_sha256": sha,
            "published_sha256": hashlib.sha256(data).hexdigest(),
            "placeholders": used,
        }
        for rel, sha, data, used in plan
        if data is not None
    ]
    used_all = list(dict.fromkeys(ph for f in files for ph in f["placeholders"]))
    record = {
        "schema": SCRUB_SCHEMA,
        "what": "files of this copy whose machine paths were replaced by placeholders; every "
        "SHA-256 the report and the run's records state is of the original bytes "
        "(original_sha256), published_sha256 is of the file in this copy",
        "placeholders": {ph: PLACEHOLDERS[ph] for ph in used_all},
        "files": files,
    }
    for rel, _sha, data, _used in plan:
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if data is None:
            shutil.copyfile(runs / rel, dest)
        else:
            dest.write_bytes(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / SCRUB_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return {"out": str(out), "files": len(plan), "scrubbed": len(files), "record": SCRUB_RECORD}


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
        help="copy every releasable file of a run directory into a new directory, with this "
        "machine's paths replaced by fixed placeholders, and write RELEASE_SCRUB.json there "
        "(each altered file's original and published SHA-256); refused (exit 2, nothing "
        "written) when a held-back file would be copied or anything of this machine remains",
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
    # What would remain after the scrub (the home directory, the login name as a path
    # component, the host name as a whole word anywhere, a <home>/ remainder, a ~/ or $HOME/
    # path) is listed: release refuses while any remains. The login name as a word outside a
    # path is a warning only (login_words): release does not refuse it.
    plan, left, warn = _release_plan(runs) if not unlisted else ([], [], [])
    paths = [(rel, used) for rel, _sha, data, used in plan if data is not None]
    for rel, hit in paths:
        print(f"releasable, holds a path\t{rel}\t{','.join(hit)}")
    for item in left:
        print(f"remains after the scrub\t{item}")
    for item in warn:
        print(f"warning, names the login\t{item}")
    held = sum(1 for r in rows if r[1] == HOLD)
    print(
        json.dumps(
            {
                "files": len(rows) + len(unlisted),
                "held_back": held,
                "not_listed": unlisted,
                "releasable_with_paths": len(paths),
                "remaining_after_scrub": len(left),
                "login_name_warnings": len(warn),
            }
        ),
        file=sys.stderr,
    )
    if paths:
        print(
            f"{len(paths)} releasable files hold this machine's paths: publish the copy "
            f"`python -m oal.program.f_seal release --runs {runs} --out NEW_DIR` writes",
            file=sys.stderr,
        )
    if left:
        print(
            f"{len(left)} occurrences of this machine would remain after the scrub (listed as "
            "'remains after the scrub'): release refuses until they are gone. A file that "
            "names the host name, in prose too, is refused: reword it",
            file=sys.stderr,
        )
    if warn:
        print(
            f"warning: {len(warn)} places in releasable text files name the login name as a "
            "word outside a path (listed as 'warning, names the login'): release does not "
            "refuse them; reword them if the name should not be published",
            file=sys.stderr,
        )
    return 3 if unlisted else 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import f_seal as _module  # noqa: PLW0406

    sys.exit(_module.main())
