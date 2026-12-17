"""The freeze checklist of ``docs/amendments-before-freeze.md``, item by item::

    python -m oal.program.checklist [--runs runs/program] [--no-tests] [--json OUT]

Every item is a list of checks. A check either **observes** something now (the work tree, the
toolchain, the seed registry, a named test it runs) or reads **recorded evidence** (the freeze
record, the gate record, the eligibility mask, a rule file), naming the file it read. Each
check reports ``pass``, ``fail`` or ``missing``:

- ``pass`` only for what the check itself observed, or a record it read that states a pass for
  this commit;
- ``fail`` for an observed failure or a record that states one;
- ``missing`` for everything else: no record, a record of another commit, a check that could
  not run, or a requirement no check here can observe. Such a requirement passes only through
  an attestation file ``<runs>/checklist/<item>.json`` written by the operator who did the work
  or directly verified it from inspectable records, a person or an identified agent (then
  agent-recorded): ``{"status": "pass", "git_revision": HEAD, "scope": ..., "commands":
  [{"command": ..., "exit_status": N}, ...], "artifacts": [{"path": ..., "sha256": ...}, ...],
  "results": ..., "limitations": ..., "operator": ..., "recorded_by": "person" | "agent"}``
  (:data:`ATTESTATION_FIELDS`), with ``agent_id`` when an agent recorded it, and optionally
  ``work_revisions`` (where the work was done when that commit is earlier than HEAD, each with
  the reason the result still holds) and ``custodian_records``. One that lacks any of these is
  refused (missing): a nonempty evidence string alone satisfies a parser only. Every artifact
  must be present here with its recorded SHA-256 (absent: unverified, missing; another hash:
  fail), and a pass over a command that failed fails unless the record states that failure as
  expected (``expected_exit``). It is reported as recorded, never as observed.
  ``--attestations`` prints the slots and a template.

An item is ``fail`` if any check fails, else ``missing`` if any is missing, else ``pass``. The
command exits 0 only when every item required before the freeze passes, and 3 otherwise; a
partial run (``--only``) is never a go-ahead: it prints PARTIAL and exits 3. The items after the
program freeze are listed but do not decide the exit status.

The frozen pins (``frozen/rstar.json``, ``frozen/rstar_age.json`` and the E eligibility mask)
are compared with the binaries this tree builds (the checklist builds them with the program's
one build, ``program_cargo_env``; ``--no-build`` leaves them missing) and, when an evaluation
freeze record of this commit exists, with the binaries it holds. A stale pin is reported with
the command that refreezes it; the checklist never refreezes anything.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PASS, FAIL, MISSING = "pass", "fail", "missing"
SCHEMA = "oal.program.checklist/1"


@dataclass
class Check:
    what: str
    status: str
    detail: str
    source: str  # "observed", "recorded: <path>" or "none"


@dataclass
class Item:
    id: str
    phase: str  # "before freeze" or "after freeze"
    title: str
    checks: list[Check] = field(default_factory=list)

    @property
    def status(self) -> str:
        states = {c.status for c in self.checks}
        if FAIL in states:
            return FAIL
        if MISSING in states or not self.checks:
            return MISSING
        return PASS


@dataclass
class Context:
    root: Path
    runs: Path
    head: str
    run_tests: bool = True
    python: str = sys.executable
    # {name: sha256} of the binaries this tree builds, or None when they were not built.
    binaries: dict | None = None


def _git(root: Path, *args: str) -> tuple[int, str]:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
    return r.returncode, r.stdout


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ----- check primitives -------------------------------------------------------------------


def clean_tree(ctx: Context) -> Check:
    code, out = _git(ctx.root, "status", "--porcelain")
    if code != 0:
        return Check("clean committed tree", MISSING, "git status could not run", "none")
    if out.strip():
        n = len(out.strip().splitlines())
        return Check("clean committed tree", FAIL, f"{n} uncommitted paths", "observed")
    return Check("clean committed tree", PASS, f"HEAD {ctx.head[:12]}, no changes", "observed")


# Machine-specific paths and private worktree names that must not appear in tracked files or
# commit messages of a public repository.
PRIVATE_PATTERN = r"/home/[a-z][a-z0-9_-]*/|/Users/[A-Za-z][A-Za-z0-9_-]*/|worktrees/w[f]_"  # [f]: this line must not match itself


def no_private_paths(ctx: Context) -> Check:
    what = "no home paths or worktree ids in tracked files and commit messages"
    code, out = _git(ctx.root, "grep", "-lE", PRIVATE_PATTERN, "HEAD", "--", ".")
    if code not in (0, 1):
        return Check(what, MISSING, "git grep could not run", "none")
    files = [x for x in out.splitlines() if x]
    code2, log = _git(ctx.root, "log", "--format=%B")
    import re

    msgs = len(re.findall(PRIVATE_PATTERN, log)) if code2 == 0 else None
    if files or msgs:
        return Check(
            what,
            FAIL,
            f"{len(files)} files ({', '.join(files[:3])}), {msgs or 0} commit-message matches",
            "observed",
        )
    if msgs is None:
        return Check(what, MISSING, "git log could not run", "none")
    return Check(what, PASS, "no match in tracked files or commit messages", "observed")


def toolchain(ctx: Context) -> Check:
    from oal.program.freeze import pinned_channel, rust_toolchain

    what = "the pinned Rust toolchain is the compiler in use"
    pin = pinned_channel(ctx.root)
    try:
        release = (rust_toolchain(ctx.root).get("rustc") or {}).get("release")
    except Exception as e:  # noqa: BLE001 - any failure to run rustc is missing evidence
        return Check(what, MISSING, f"rustc -vV could not run: {e}", "none")
    if not pin or not release:
        return Check(what, MISSING, f"pin {pin!r}, rustc {release!r}", "none")
    ok = pin == release
    return Check(what, PASS if ok else FAIL, f"pin {pin}, rustc {release}", "observed")


def seed_registry(ctx: Context) -> Check:
    """The checkout's registry, expanded and disjoint, is the reviewed one (its SHA-256 is
    ``seeds.REVIEWED_SHA256``), and so is the one the evaluation freeze of this commit holds:
    an edited registry fails even when the run and the checkout agree on it."""
    from oal.program import seeds

    what = "the reviewed seed registry, expanded and disjoint"
    path = ctx.root / "experiments/program/seeds.toml"
    try:
        sizes = seeds.check(seeds.load(path))
        pins = [seeds.pin_problem(path)]
    except ValueError as e:
        return Check(what, FAIL, str(e), "observed")
    except Exception as e:  # noqa: BLE001 - an unreadable registry is missing evidence
        return Check(what, MISSING, f"registry could not be read: {e}", "none")
    fr = _eval_freeze(ctx)
    if fr is not None:
        held = fr.get("seed_registry_sha256")
        pins.append(None if held is None else seeds.pin_problem(digest=held))
        if held is None:
            pins.append("the evaluation freeze record holds no seed registry hash")
    bad = [p for p in pins if p]
    if bad:
        return Check(what, FAIL, "; ".join(bad), "observed")
    where = " and the evaluation freeze of this commit" if fr is not None else ""
    return Check(
        what,
        PASS,
        f"{len(sizes)} namespaces, no overlap; SHA-256 {seeds.REVIEWED_SHA256[:16]} of the "
        f"reviewed registry in the checkout{where}",
        "observed",
    )


def _eval_freeze(ctx: Context) -> dict | None:
    """The evaluation freeze record of this commit, or None."""
    rec = _json(ctx.runs / "freeze.json")
    return rec if rec is not None and rec.get("git_revision") == ctx.head else None


def gate(ctx: Context, name: str) -> Check:
    path = ctx.runs / "gates.json"
    what = f"gate {name} passed on this commit's frozen build"
    rec = _json(path)
    if rec is None:
        return Check(what, MISSING, "no evaluation gate record", f"recorded: {path}")
    g = (rec.get("gates") or {}).get(name) or {}
    status = g.get("status", "not attempted")
    if rec.get("git_revision") != ctx.head:
        return Check(
            what,
            MISSING,
            f"recorded for {str(rec.get('git_revision'))[:12]}, not HEAD",
            f"recorded: {path}",
        )
    fr = _eval_freeze(ctx)
    if fr is None:
        return Check(
            what, MISSING, "no evaluation freeze record of this commit", f"recorded: {path}"
        )
    if rec.get("complete") is not True or rec.get("freeze_fingerprint") != fr.get("fingerprint"):
        return Check(
            what, MISSING, "not a complete gates record of this freeze", f"recorded: {path}"
        )
    if rec.get("native_module_sha256") != fr.get("native_module_sha256"):
        return Check(
            what,
            FAIL,
            f"run with native module {str(rec.get('native_module_sha256'))[:12]}, the freeze "
            f"holds {str(fr.get('native_module_sha256'))[:12]}",
            f"recorded: {path}",
        )
    if status == "passed":
        return Check(what, PASS, "passed", f"recorded: {path}")
    if status == "failed":
        return Check(what, FAIL, "failed", f"recorded: {path}")
    return Check(what, MISSING, status, f"recorded: {path}")


def freeze_record(ctx: Context) -> Check:
    from oal.program.freeze import BINARIES

    path = ctx.runs / "freeze.json"
    what = "evaluation freeze record of this commit with every build hash"
    rec = _json(path)
    if rec is None:
        return Check(what, MISSING, "no evaluation freeze record", f"recorded: {path}")
    if rec.get("git_revision") != ctx.head:
        return Check(what, MISSING, "recorded for another commit", f"recorded: {path}")
    problems = []
    if not rec.get("frozen"):
        problems.append("not frozen (dirty tree)")
    absent = [b for b in BINARIES if not (rec.get("binaries_sha256") or {}).get(b)]
    if absent:
        problems.append(f"no hash for {', '.join(absent)}")
    if not rec.get("native_module_sha256"):
        problems.append("no hash for the loaded oal_engine extension")
    tc = rec.get("rust_toolchain") or {}
    if (tc.get("rustc") or {}).get("release") != tc.get("pinned_channel"):
        problems.append("not built with the pinned toolchain")
    if problems:
        return Check(what, FAIL, "; ".join(problems), f"recorded: {path}")
    return Check(what, PASS, f"fingerprint {str(rec.get('fingerprint'))[:12]}", f"recorded: {path}")


def eval_plan(ctx: Context) -> Check:
    path = ctx.runs / "plan.json"
    what = "immutable full evaluation plan, uncapped (ruling G)"
    rec = _json(path)
    if rec is None:
        return Check(what, MISSING, "no evaluation plan", f"recorded: {path}")
    from oal.program.plan import ORDER, SPECS, layout_problems
    from oal.program.plan import SCHEMA as PLAN_SCHEMA

    exps = rec.get("experiments") or {}
    short = [x for x in ORDER if (exps.get(x) or {}).get("tier") != SPECS[x].tiers[0].name]
    fr = _eval_freeze(ctx)
    bound = fr is not None and rec.get("freeze_fingerprint") == fr.get("fingerprint")
    # Ruling G's 20-thread total ceiling, every configured pool counted.
    layout = layout_problems(rec)
    ok = (
        rec.get("schema") == PLAN_SCHEMA
        and rec.get("uncapped") is True
        and not short
        and not layout
    )
    detail = (
        f"schema {rec.get('schema')}, uncapped {rec.get('uncapped')}, "
        f"not at full tier: {', '.join(x.upper() for x in short) or 'none'}, "
        f"thread layout: {'; '.join(layout) or 'every study within the ceiling'}, "
        f"bound to this commit's freeze: {bound}"
    )
    if not ok:
        return Check(what, FAIL, detail, f"recorded: {path}")
    if not bound:
        return Check(what, MISSING, detail, f"recorded: {path}")
    return Check(what, PASS, detail, f"recorded: {path}")


def _binary_sources(ctx: Context, name: str) -> list[tuple[str, str]]:
    """``(source, sha256)`` of ``name`` as this tree builds it now and as the evaluation freeze
    record of this commit holds it, whichever exist."""
    out = []
    if ctx.binaries and ctx.binaries.get(name):
        out.append(("built from this tree", ctx.binaries[name]))
    fr = _eval_freeze(ctx)
    if fr and (fr.get("binaries_sha256") or {}).get(name):
        out.append(("the evaluation freeze record", fr["binaries_sha256"][name]))
    return out


PIN_BINARY = {"rstar": "oal", "rstar_age": "oal-judgment", "mask": "oal-mission"}


def pin(ctx: Context, name: str) -> Check:
    """One frozen pin against the binaries of this tree (built now and, if any, held by the
    evaluation freeze of this commit); a stale pin names the command that refreezes it."""
    from oal.program import freeze as fz

    what = fz.PIN_WHAT[name]
    sources = _binary_sources(ctx, PIN_BINARY[name])
    if not sources:
        return Check(
            what,
            MISSING,
            "no binaries of this tree to compare (not built, and no evaluation freeze record "
            "of this commit)",
            "none",
        )
    worst, details = PASS, []
    for src, sha in sources:
        status, detail = fz.pin_check(name, ctx.root, ctx.runs, {PIN_BINARY[name]: sha}, ctx.head)
        details.append(f"{src}: {detail}")
        if status == "fail" or (status == "missing" and worst == PASS):
            worst = FAIL if status == "fail" else MISSING
    detail = "; ".join(details)
    if worst != PASS:
        detail += f"; refreeze: {fz.PIN_REFREEZE[name]}"
    source = "observed" if ctx.binaries else f"recorded: {ctx.runs / 'freeze.json'}"
    return Check(what, worst, detail, source)


def mask(ctx: Context) -> Check:
    from oal.program import e_mission as em

    d = ctx.runs / "e" / "dev"
    what = "E eligibility mask locked from the eight-parent test of this commit (ruling F)"
    m, why = em.read_mask(d)
    if why:
        return Check(what, MISSING, why, f"recorded: {d / em.MASK_FILE}")
    fp = m.get("fingerprint") or {}
    if fp.get("revision") != ctx.head or fp.get("tree_dirty", True):
        return Check(
            what,
            MISSING,
            f"locked on {str(fp.get('revision'))[:12]} "
            f"(clean {not fp.get('tree_dirty', True)}), not on a clean HEAD",
            f"recorded: {d / em.MASK_FILE}",
        )
    build = pin(ctx, "mask")
    if build.status != PASS:
        return Check(what, build.status, build.detail, f"recorded: {d / em.MASK_FILE}")
    return Check(
        what,
        PASS,
        f"mask {json.dumps(m['mask'])}; {build.detail}",
        f"recorded: {d / em.MASK_FILE}",
    )


def age_pin(ctx: Context) -> Check:
    """The frozen R*age record pins the oal-judgment that computed it; this tree's build must be
    that binary, or the rule is refitted on it (run_c.sh dev)."""
    return pin(ctx, "rstar_age")


def rstar_pin(ctx: Context) -> Check:
    """frozen/rstar.json hashes A's development rows; they must be the rows this tree's oal
    writes (run_a.sh dev --refreeze)."""
    return pin(ctx, "rstar")


def files_exist(ctx: Context, what: str, *rels: str) -> Check:
    absent = [r for r in rels if not (ctx.root / r).exists()]
    src = "recorded: " + ", ".join(rels)
    if absent:
        return Check(what, MISSING, f"absent: {', '.join(absent)}", src)
    return Check(what, PASS, "present", src)


def decision_records_bound(ctx: Context) -> Check:
    """The evaluation freeze of this commit binds the registration and its three decision
    records by SHA-256, its one digest covers those hashes, and each equals the file now."""
    from oal.program.freeze import BOUND_RECORDS, decision_record_digest, decision_records

    path = ctx.runs / "freeze.json"
    what = "registration and decision records bound by the evaluation freeze (SHA-256)"
    rec = _eval_freeze(ctx)
    if rec is None:
        return Check(
            what, MISSING, "no evaluation freeze record of this commit", f"recorded: {path}"
        )
    held = rec.get("decision_records_sha256") or {}
    bound = rec.get("decision_record_sha256")
    here = decision_records(ctx.root)
    problems = []
    if not bound:
        problems.append("the freeze binds no digest (decision_record_sha256 is null)")
    elif bound != decision_record_digest(held):
        problems.append("the freeze's digest does not cover the file hashes it holds")
    unbound = [r for r in BOUND_RECORDS if not held.get(r)]
    if unbound:
        problems.append(f"not bound: {', '.join(unbound)}")
    changed = [r for r in BOUND_RECORDS if held.get(r) and held[r] != here.get(r)]
    if changed:
        problems.append(f"differs from the bound hash: {', '.join(changed)}")
    if problems:
        return Check(what, FAIL, "; ".join(problems), f"recorded: {path}")
    return Check(
        what, PASS, f"{len(BOUND_RECORDS)} files, digest {str(bound)[:12]}", f"recorded: {path}"
    )


def tests(ctx: Context, what: str, *nodes: str) -> Check:
    """Run named pytest tests now (observed); ``--no-tests`` leaves them missing."""
    if not ctx.run_tests:
        return Check(what, MISSING, "not run (--no-tests)", "none")
    r = subprocess.run(
        [ctx.python, "-m", "pytest", "-p", "no:cacheprovider", "-rN", *nodes],
        cwd=ctx.root / "python",
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    lines = r.stdout.strip().splitlines() or ["no output"]
    tail = next((x.strip("= ") for x in reversed(lines) if " in " in x), lines[-1])
    if r.returncode == 0:
        return Check(what, PASS, tail, "observed")
    if r.returncode in (4, 5):  # usage error or no tests collected: the check did not run
        return Check(what, MISSING, f"pytest exit {r.returncode}: {tail}", "none")
    return Check(what, FAIL, tail, "observed")


# ----- after the program: what the run directory shows -------------------------------------

# The held-out matrices at full size (rows: parents x cells).
HELD_OUT_ROWS = {"a": ("A 1,024 x 216", 1_024 * 216), "b": ("B 640 x 192", 640 * 192)}
# F's registered production quotas by split (sections 4 and 7).
F_SPLIT_QUOTAS = {"train": 3_584, "dev": 768, "test": 768, "holdout-hardware": 512}


def registered_run_problems(ctx: Context, letter: str, run_dir: Path) -> list[str]:
    """Why a held-out run directory is not a registered result of this freeze, with the
    report's own functions: the seed registry pin (``report.registry_problem``), the registered
    held-out seeds (``report.seed_problem``), and the run's binding to the fingerprint and the
    commit of runs/program/freeze.json (``report._binding``, ``report.run_revision``)."""
    from oal.program import report

    freeze = _json(ctx.runs / "freeze.json")
    if freeze is None:
        return ["no program freeze record (runs/program/freeze.json)"]
    out = []
    if why := report.registry_problem(freeze):
        out.append(why)
    if why := report.seed_problem(letter, run_dir):
        out.append(f"not a registered result: {why}")
    b = report._binding(letter, run_dir)
    if b is None:
        out.append("the run is not bound to the program freeze's fingerprint")
    elif b.get("fingerprint") != freeze.get("fingerprint"):
        out.append("the run was bound to another build's freeze")
    elif b.get("mode") != "eval" or b.get("frozen") is not True:
        out.append(
            "the run was bound by an invocation that was not frozen "
            f"(mode {b.get('mode')}, frozen {b.get('frozen')})"
        )
    rev = report.run_revision(letter, run_dir)
    if rev != freeze.get("git_revision"):
        out.append(
            f"run commit {str(rev)[:12]} differs from the frozen commit "
            f"{str(freeze.get('git_revision'))[:12]}"
            if rev
            else "the run records no commit"
        )
    return out


def held_out_complete(ctx: Context, letter: str) -> Check:
    """A's or B's held-out run complete at full size with its analysis, as the report reads it
    (``report.study_for(letter).status``: the confirmatory analysis of every row), and a
    registered result of this freeze (``registered_run_problems``)."""
    from oal.program import report

    label, want = HELD_OUT_ROWS[letter]
    run_dir = ctx.runs / letter / "eval"
    what = f"{label} held-out rows complete with their analysis"
    st = report.study_for(letter).status(run_dir)
    rows = st.counts.get("rows")
    got = f"{rows:,}" if isinstance(rows, int) else "no"
    detail = f"{st.state}: {st.reason}; {got} rows of {want:,}"
    if st.state == "not_run":
        return Check(what, MISSING, detail, f"recorded: {run_dir}")
    bad = registered_run_problems(ctx, letter, run_dir)
    if bad:
        return Check(what, FAIL, "; ".join([detail, *bad]), f"recorded: {run_dir}")
    ok = st.state == "complete" and rows == want
    return Check(what, PASS if ok else FAIL, detail, f"recorded: {run_dir}")


def f_production(ctx: Context) -> Check:
    """F's production corpus under the evaluation freeze: the released record of the full tier
    with the registered quotas met (3,584/768/768/512), bound to its sealed commitment
    (``f_seal.read_sealed``, which also compares every released field with the sealed copy),
    and a registered result of this freeze (``registered_run_problems``)."""
    from oal.program import f_seal

    run_dir = ctx.runs / "f" / "eval"
    what = "F's production counts under the evaluation freeze (3,584/768/768/512)"
    doc = _json(run_dir / "freeze.json")
    if doc is None:
        return Check(what, MISSING, "no production corpus record", f"recorded: {run_dir}")
    bad = []
    for key, want in (("schema", "oal.f.freeze/3"), ("profile", "production"), ("tier", "full")):
        if doc.get(key) != want:
            bad.append(f"{key} {doc.get(key)!r}, not {want!r}")
    sums: dict[str, int] = {}
    for cell, n in (doc.get("quotas") or {}).items():
        split = str(cell).split("/")[0]
        sums[split] = sums.get(split, 0) + int(n)
    if sums != F_SPLIT_QUOTAS:
        bad.append(f"quotas {sums}, not {F_SPLIT_QUOTAS}")
    if (doc.get("quotas_met") or {}).get("all") is not True:
        bad.append("the quotas are not all met")
    try:
        f_seal.read_sealed(run_dir, doc)
    except (f_seal.SealError, OSError) as e:
        bad.append(f"the record does not verify against its commitment: {e}")
    bad += registered_run_problems(ctx, "f", run_dir)
    if bad:
        return Check(what, FAIL, "; ".join(bad), f"recorded: {run_dir}/freeze.json")
    return Check(
        what,
        PASS,
        "production, tier full, quotas met, released record bound to its sealed commitment",
        f"recorded: {run_dir}/freeze.json",
    )


def c_learner_lock(ctx: Context) -> Check:
    """C's learner lock of the held-out run: intact (``c_lock.problems``), every locked model
    file with its hash, fitted on F's production corpus of this run (the same sealed
    commitment), and a registered result of this freeze (``registered_run_problems``)."""
    import hashlib

    from oal.program import c_corpus, c_lock

    run_dir = ctx.runs / "c" / "eval"
    what = "C's learner lock, intact and fitted on F's production corpus"
    path = run_dir / c_lock.LOCK_FILE
    doc = _json(path)
    if doc is None:
        return Check(what, MISSING, "no learner lock", f"recorded: {path}")
    bad = c_lock.problems(doc)
    for name, m in (doc.get("models") or {}).items():
        f = run_dir / str((m or {}).get("path"))
        try:
            ok = hashlib.sha256(f.read_bytes()).hexdigest() == (m or {}).get("sha256")
        except OSError:
            ok = False
        if not ok:
            bad.append(f"model {name} is missing or differs from the lock")
    src = doc.get("source") or {}
    fdoc = _json(ctx.runs / "f" / "eval" / "freeze.json") or {}
    if src.get("source") != c_corpus.F_CORPUS_SOURCE or src.get("profile") != "production":
        bad.append("not fitted on F's production corpus")
    elif src.get("sealed_commitment") != (fdoc.get("sealed") or {}).get("commitment"):
        bad.append("fitted on another F corpus than runs/program/f/eval")
    bad += registered_run_problems(ctx, "c", run_dir)
    if bad:
        return Check(what, FAIL, "; ".join(bad), f"recorded: {path}")
    return Check(
        what,
        PASS,
        f"lock {str(doc.get('lock_sha256'))[:16]}, {len(doc.get('models') or {})} models",
        f"recorded: {path}",
    )


# What an attestation must record (the provenance a checklist slot needs, whoever did the
# work): field -> what it holds.
ATTESTATION_FIELDS = {
    "git_revision": "the revision attested: HEAD, the commit the checklist runs on",
    "scope": "what was done or verified, and what was not",
    "commands": 'every command run, each {"command": ..., "exit_status": N}; a command expected '
    'to fail also states "expected_exit": N',
    "artifacts": 'every artifact, each {"path": ..., "sha256": ...}, present here',
    "results": "the results observed",
    "limitations": "the limitations of this evidence",
    "operator": "the responsible operator",
    "recorded_by": '"person", or "agent" when an agent did or verified the work',
}
# Required when recorded_by is "agent": the agent's identity (model and run), never a person's.
AGENT_FIELD = "agent_id"
# Optional fields. work_revisions: where the work was done when that commit is earlier than
# HEAD, each {"revision": ..., "reason": why the result still holds at HEAD, for example that
# only a pin file changed since}; each must be an ancestor of HEAD, and the check names the
# files changed since. custodian_records: for gaps outside the operator's own evidence, each
# {"custodian": ..., "record": ...}.
OPTIONAL_FIELDS = ("work_revisions", "custodian_records")
# The nine attestation slots required before the freeze; after-ab, after-f and after-c later.
ATTESTATION_SLOTS = ("history", "build", "gate", "repairs", "a", "b", "age", "cdf", "registry")


def attestation_problems(rec: dict, root: Path | None = None) -> tuple[list[str], list[str]]:
    """``(lacking, changed)``: the :data:`ATTESTATION_FIELDS` an attestation lacks or holds
    malformed, and the artifacts that exist (absolute, or under ``root``) with another SHA-256
    than the one recorded."""
    import hashlib
    import re

    lacking = [
        k
        for k in ("scope", "results", "limitations", "operator")
        if not isinstance(rec.get(k), str) or not rec[k].strip()
    ]
    cmds = rec.get("commands")
    if not (
        isinstance(cmds, list)
        and cmds
        and all(
            isinstance(c, dict)
            and isinstance(c.get("command"), str)
            and c["command"].strip()
            and type(c.get("exit_status")) is int
            for c in cmds
        )
    ):
        lacking.append("commands (each a command with its exit_status)")
    arts = rec.get("artifacts")
    sha = re.compile(r"[0-9a-f]{64}")
    if not (
        isinstance(arts, list)
        and arts
        and all(
            isinstance(a, dict)
            and isinstance(a.get("path"), str)
            and a["path"].strip()
            and isinstance(a.get("sha256"), str)
            and sha.fullmatch(a["sha256"])
            for a in arts
        )
    ):
        lacking.append("artifacts (each a path with its sha256)")
        arts = []
    if rec.get("recorded_by") not in ("person", "agent"):
        lacking.append('recorded_by ("person" or "agent")')
    if rec.get("recorded_by") == "agent" and not (
        isinstance(rec.get(AGENT_FIELD), str) and rec[AGENT_FIELD].strip()
    ):
        lacking.append(f"{AGENT_FIELD} (the agent's identity, for an agent-recorded attestation)")
    for key, parts in (
        ("work_revisions", ("revision", "reason")),
        ("custodian_records", ("custodian", "record")),
    ):
        v = rec.get(key)
        if v is not None and not (
            isinstance(v, list)
            and v
            and all(
                isinstance(x, dict)
                and all(isinstance(x.get(k), str) and x[k].strip() for k in parts)
                for x in v
            )
        ):
            lacking.append(f"{key} (each {' and '.join(parts)})")
    changed = []
    for a in arts:
        f = Path(a["path"]) if Path(a["path"]).is_absolute() or root is None else root / a["path"]
        if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() != a["sha256"]:
            changed.append(a["path"])
    return lacking, changed


def _unverified_artifacts(rec: dict, root: Path) -> list[str]:
    """Recorded artifacts that are not present here to verify (absolute, or under ``root``)."""
    out = []
    for a in rec.get("artifacts") or []:
        f = Path(a["path"]) if Path(a["path"]).is_absolute() else root / a["path"]
        if not f.is_file():
            out.append(a["path"])
    return out


def _failed_commands(rec: dict) -> list[str]:
    """Commands recorded with a nonzero exit status that the record does not state as an
    expected failure (``expected_exit`` equal to it)."""
    return [
        f"{c['command']} (exit {c['exit_status']})"
        for c in rec.get("commands") or []
        if c["exit_status"] != 0 and c.get("expected_exit") != c["exit_status"]
    ]


def _work_revisions(ctx: Context, rec: dict) -> tuple[str, list[str], list[str]]:
    """``(status, notes, problems)`` of the record's ``work_revisions``: each an ancestor of
    HEAD (fail when it is not, missing when git cannot tell), noted with the files changed
    since it and the reason the record gives why the result still holds."""
    notes, bad, unknown = [], [], []
    for w in rec.get("work_revisions") or []:
        rev = w["revision"]
        code, _ = _git(ctx.root, "merge-base", "--is-ancestor", rev, ctx.head)
        if code == 1:
            bad.append(f"work revision {rev[:12]} is not an ancestor of HEAD")
            continue
        if code != 0:
            unknown.append(f"work revision {rev[:12]} cannot be verified here")
            continue
        _, files = _git(ctx.root, "diff", "--name-only", rev, ctx.head)
        changed = [x for x in files.splitlines() if x] or ["nothing"]
        notes.append(
            f"work at {rev[:12]} (changed since: {', '.join(changed[:6])}"
            f"{', ...' if len(changed) > 6 else ''}; why it holds: {w['reason']})"
        )
    if bad:
        return FAIL, notes, bad
    if unknown:
        return MISSING, notes, unknown
    return PASS, notes, []


def attested(ctx: Context, item: str, what: str) -> Check:
    """A requirement no check here observes: missing unless the operator who did the work, or
    verified it directly, recorded it for this commit with every field of
    :data:`ATTESTATION_FIELDS`. A pass recorded over a command that failed (a nonzero exit
    status not stated as an expected failure) fails; an artifact not present here is
    unverified (missing); work done at an earlier commit needs its ``work_revisions``."""
    path = ctx.runs / "checklist" / f"{item}.json"
    rec = _json(path)
    if rec is None:
        return Check(what, MISSING, "no check observes this; no attestation recorded", "none")
    if rec.get("git_revision") != ctx.head:
        return Check(what, MISSING, "attestation recorded for another commit", f"recorded: {path}")
    if rec.get("status") == FAIL:
        why = rec.get("results") or rec.get("evidence")
        return Check(what, FAIL, f"attested failure: {why}", f"recorded: {path}")
    if rec.get("status") != PASS:
        return Check(what, MISSING, "attestation without status pass", f"recorded: {path}")
    lacking, changed = attestation_problems(rec, ctx.root)
    if lacking:
        return Check(
            what,
            MISSING,
            f"attestation refused: it lacks {', '.join(lacking)}",
            f"recorded: {path}",
        )
    if changed:
        return Check(
            what,
            FAIL,
            f"attested artifacts changed since: {', '.join(changed)}",
            f"recorded: {path}",
        )
    failed = _failed_commands(rec)
    if failed:
        return Check(
            what,
            FAIL,
            "a pass attested over a failed command, not stated as an expected failure: "
            + ", ".join(failed),
            f"recorded: {path}",
        )
    gone = _unverified_artifacts(rec, ctx.root)
    if gone:
        return Check(
            what,
            MISSING,
            f"attested artifacts not present here, unverified: {', '.join(gone)}",
            f"recorded: {path}",
        )
    state, notes, problems = _work_revisions(ctx, rec)
    if state != PASS:
        return Check(what, state, "; ".join(problems), f"recorded: {path}")
    who = (
        f"agent-recorded by {rec[AGENT_FIELD]}"
        if rec["recorded_by"] == "agent"
        else "recorded by a person"
    )
    extra = "".join(f"; {n}" for n in notes)
    custodians = rec.get("custodian_records") or []
    if custodians:
        extra += "; custodian records: " + ", ".join(
            f"{c['custodian']} ({c['record']})" for c in custodians
        )
    return Check(
        what,
        PASS,
        f"attested ({who}, operator {rec['operator']}): {rec['results']}; scope: {rec['scope']}; "
        f"limitations: {rec['limitations']}; {len(rec['commands'])} commands, "
        f"{len(rec['artifacts'])} artifacts{extra}",
        f"recorded: {path}",
    )


def attestation_template(runs: Path, head: str) -> str:
    """The attestation slots, the file each goes in and a template of the record."""
    slots = [
        f"  {i:9} ({phase}) {title}: {runs / 'checklist' / (i + '.json')}"
        for i, phase, title, fn in ITEMS
        if i in ATTESTATION_SLOTS or i.startswith("after-") and i != "after-g6"
    ]
    template = {
        "status": "pass",
        "git_revision": head or "HEAD",
        **{k: f"<{v}>" for k, v in ATTESTATION_FIELDS.items() if k != "git_revision"},
        "commands": [{"command": "<command>", "exit_status": 0}],
        "artifacts": [{"path": "<path present here>", "sha256": "<64 hex digits>"}],
        "recorded_by": "person | agent",
        AGENT_FIELD: "<the agent's identity (model and run); only when recorded_by is agent>",
        "work_revisions": [
            {"revision": "<an earlier commit where the work was done>", "reason": "<why it holds>"}
        ],
        "custodian_records": [{"custodian": "<who>", "record": "<their record>"}],
    }
    return (
        "attestation slots (each file of this commit; work_revisions and custodian_records are "
        "optional):\n" + "\n".join(slots) + "\n" + json.dumps(template, indent=1)
    )


# ----- the checklist ----------------------------------------------------------------------

T = "tests/"
REPAIR_TESTS = (
    T + "test_program_plan.py::test_both_reduced_mission_launches_run_through_a_real_timeout",
    T + "test_d_rl_program.py::test_the_uncapped_pilot_reaches_the_trainers_with_no_deadline",
    T + "test_d_rl_program.py::test_run_d_passes_no_cap_to_the_pilot_unless_given_one",
    T + "test_program_runners.py::test_the_binaries_are_built_the_one_path_independent_way",
)

Spec = tuple[str, str, str, Callable[[Context], list[Check]]]

ITEMS: tuple[Spec, ...] = (
    (
        "history",
        "before freeze",
        "Publication history, archived decisions, dagger items",
        lambda c: [
            no_private_paths(c),
            files_exist(
                c,
                "registration and decision records archived",
                "docs/preregistration.md",
                "docs/amendments.md",
                "docs/amendments-experiment-f.md",
                "docs/amendments-before-freeze.md",
            ),
            decision_records_bound(c),
            attested(
                c,
                "history",
                "every applicable dagger item resolved with evidence or marked blocked",
            ),
        ],
    ),
    (
        "build",
        "before freeze",
        "Clean locked release build, hashed, reproduced elsewhere",
        lambda c: [
            clean_tree(c),
            toolchain(c),
            freeze_record(c),
            attested(c, "build", "pinned identity reproduced from a second clean location"),
        ],
    ),
    (
        "gate",
        "before freeze",
        "Repository gate, native conformance and G0 on that build",
        lambda c: [
            gate(c, "G0"),
            attested(
                c,
                "gate",
                "full repository gate (check.sh) and lean/full ledger comparison on this build",
            ),
        ],
    ),
    (
        "repairs",
        "before freeze",
        "Review repairs, refusals and the uncapped D invocation",
        lambda c: [
            tests(c, "reduced launches, uncapped D, portable binary identity", *REPAIR_TESTS),
            attested(
                c,
                "repairs",
                "C partition membership, fixed versus scalable C costs, "
                "lean staging parity and refusal rehearsals",
            ),
        ],
    ),
    (
        "a",
        "before freeze",
        "A's development sweep, grid selection and frozen rule",
        lambda c: [
            gate(c, "G1"),
            files_exist(c, "frozen rule record", "experiments/program/frozen/rstar.json"),
            rstar_pin(c),
            attested(c, "a", "30 x 36 x 14 sweep, sizing and declared underpowered decisions"),
        ],
    ),
    (
        "b",
        "before freeze",
        "B's development matrix and G2",
        lambda c: [gate(c, "G2"), attested(c, "b", "30 x 192 development matrix under the rule")],
    ),
    (
        "age",
        "before freeze",
        "Age grid refit and byte-identical replay",
        lambda c: [
            files_exist(
                c,
                "both rule records",
                "experiments/program/frozen/rstar.json",
                "experiments/program/frozen/rstar_age.json",
            ),
            age_pin(c),
            attested(c, "age", "128 x 8 refit, fork parity, ablations, identical replay"),
        ],
    ),
    (
        "cdf",
        "before freeze",
        "G3, G4, D calibration and restart, F-to-C rehearsal",
        lambda c: [
            gate(c, "G3"),
            gate(c, "G4"),
            attested(
                c,
                "cdf",
                "D calibration and restart; F-to-C handoff rehearsal; no "
                "protected statistic on any release surface",
            ),
        ],
    ),
    (
        "e",
        "before freeze",
        "G5 and the ruling F eight-parent test with its mask",
        lambda c: [gate(c, "G5"), mask(c)],
    ),
    (
        "registry",
        "before freeze",
        "Disjoint registry and archived inputs",
        lambda c: [
            seed_registry(c),
            attested(
                c,
                "registry",
                "archived mappings, scenarios, hardware, schemas, "
                "costs; generation rules committed",
            ),
        ],
    ),
    (
        "freeze",
        "before freeze",
        "Evaluation fingerprint, gate evidence, immutable full plan",
        lambda c: [freeze_record(c), gate(c, "G0"), eval_plan(c)],
    ),
    (
        "after-ab",
        "after freeze",
        "A and B at full size with their analyses",
        lambda c: [
            held_out_complete(c, "a"),
            held_out_complete(c, "b"),
            attested(
                c,
                "after-ab",
                "the rest: A's 15 adjusted comparisons, B's exact bands, 627/640 and contiguous "
                "prefixes, bootstrap draws, adverse outcomes, missingness, traces, worker counts "
                "and timings",
            ),
        ],
    ),
    (
        "after-f",
        "after freeze",
        "F generated under the evaluation freeze",
        lambda c: [
            f_production(c),
            attested(c, "after-f", "the rest: F's salts, screens, mixtures and labels"),
        ],
    ),
    (
        "after-c",
        "after freeze",
        "Leakage passes, F production, C lock, E and D evidence",
        lambda c: [
            c_learner_lock(c),
            attested(c, "after-c", "the rest: ten leakage passes, regeneration, seals"),
            mask(c),
        ],
    ),
    (
        "after-g6",
        "after freeze",
        "G6 recorded separately; no rental authorized",
        lambda c: [gate(c, "G6")],
    ),
)


def evaluate(ctx: Context, only: Sequence[str] | None = None) -> list[Item]:
    out = []
    for item_id, phase, title, fn in ITEMS:
        if only and item_id not in only:
            continue
        item = Item(item_id, phase, title)
        try:
            item.checks = fn(ctx)
        except Exception as e:  # noqa: BLE001 - a check that cannot run is missing, never pass
            item.checks = [Check("check could not run", MISSING, repr(e), "none")]
        out.append(item)
    return out


def ready(items: Sequence[Item]) -> bool:
    """Every item required before the freeze was evaluated and passes. A partial set (``--only``)
    is never ready."""
    want = {i for i, phase, *_ in ITEMS if phase == "before freeze"}
    before = [i for i in items if i.phase == "before freeze"]
    return {i.id for i in before} >= want and bool(before) and all(i.status == PASS for i in before)


def this_tree_binaries(root: Path) -> dict | str:
    """``{name: sha256}`` of the release binaries this tree builds, built now the one way the
    program builds them (``program_cargo_env`` of experiments/program/common.sh), or why not."""
    from oal.program.freeze import build_identity

    script = (
        "source experiments/program/common.sh && program_cargo_env && "
        'cargo build --release -q -p oal-cli --bins && echo "$CARGO_TARGET_DIR/release/oal"'
    )
    env = {**os.environ, "PATH": f"{Path.home() / '.cargo' / 'bin'}:{os.environ.get('PATH', '')}"}
    try:
        r = subprocess.run(
            ["bash", "-c", script], cwd=root, capture_output=True, text=True, env=env, check=False
        )
    except OSError as e:
        return f"the build could not run: {e}"
    if r.returncode != 0:
        tail = (r.stderr.strip().splitlines() or ["no output"])[-1]
        return f"the build failed (exit {r.returncode}): {tail}"
    return build_identity(r.stdout.strip().splitlines()[-1])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_runs = Path(os.environ.get("OAL_RUNS") or REPO / "runs") / "program"
    ap.add_argument("--runs", type=Path, default=default_runs)
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--no-tests", action="store_true", help="do not run the named tests")
    ap.add_argument(
        "--no-build",
        action="store_true",
        help="do not build this tree's binaries (the frozen pins are then compared only with "
        "an evaluation freeze record of this commit, if any)",
    )
    ap.add_argument("--only", default="", help="comma-separated item ids")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument(
        "--attestations",
        action="store_true",
        help="print the attestation slots, where each file goes and a template, and exit",
    )
    args = ap.parse_args(argv)
    _, head = _git(args.root, "rev-parse", "HEAD")
    if args.attestations:
        print(attestation_template(args.runs, head.strip()))
        return 0
    ctx = Context(args.root, args.runs, head.strip(), run_tests=not args.no_tests)
    if not args.no_build:
        built = this_tree_binaries(args.root)
        if isinstance(built, dict):
            ctx.binaries = built
        else:
            print(f"   this tree's binaries were not built: {built}", file=sys.stderr)
    only = [x for x in args.only.split(",") if x]
    items = evaluate(ctx, only or None)
    for it in items:
        print(f"[{it.status.upper():7}] {it.id:9} ({it.phase}) {it.title}")
        for c in it.checks:
            print(f"    {c.status:7} {c.what}: {c.detail}  [{c.source}]")
    ok = ready(items)
    if only:
        verdict = f"PARTIAL ({', '.join(only)} only): not a freeze go-ahead"
    else:
        verdict = "all items before the freeze pass" if ok else "NOT READY"
    print(f"freeze checklist: {verdict}")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "git_revision": ctx.head,
                    "ready": ok,
                    "partial": bool(only),
                    "items": [{**asdict(i), "status": i.status} for i in items],
                },
                indent=1,
            )
            + "\n"
        )
    return 0 if ok else 3


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import checklist as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
