"""The program's parent seed registry: load, expand and prove disjoint.

``experiments/program/seeds.toml`` declares every namespace of protocol OAL-CPU-01
(docs/preregistration.md, section 1.3). This module expands all of them, including the keyed
demonstration stream ``demo_seeds(0:100000)`` and every RL training seed
``derive_seeds(trainer, wave, slot)`` up to the declared wave bound, and checks that no seed
appears in two of them. The protocol warns against relying on the top bit: demonstrations and
RL training seeds both carry it, so they are compared by full expansion::

    python -m oal.program.seeds --check
    python -m oal.program.seeds --list split_dev        # comma-separated, for oal sweep

The registry is pinned: its SHA-256 must be :data:`REVIEWED_SHA256`, the reviewed registry's.
``--check`` (exit 2; an overlap its own check finds is a failed check, exit 3), the evaluation
freeze (``oal.program.freeze``) and the freeze checklist refuse any other file, so an edited
or rehearsal registry is refused even when a run and its checkout agree on it. The registered namespaces themselves (sections 1.3 and 5 of the registration)
are written out as literals in ``python/tests/test_program_seed_registry.py``, independently.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
REGISTRY = REPO / "experiments" / "program" / "seeds.toml"
# The SHA-256 of the reviewed registry, experiments/program/seeds.toml as reviewed before the
# freeze. Never updated to follow an edit: a changed registry needs a new review.
REVIEWED_SHA256 = "c0a1065ccce2a869ae255ebe5d5ac31c80a5faaa656a9452c9c48d298b5ff06e"


def sha256(path: Path = REGISTRY) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_problem(path: Path = REGISTRY, digest: str | None = None) -> str | None:
    """Why the registry at ``path`` (or the one whose SHA-256 is ``digest``) is not the
    reviewed registry, or None when it is. A registry that cannot be read is not it either.
    To check a record that may lack its hash, use :func:`record_pin_problem`."""
    if digest is None:
        try:
            got = sha256(path)
        except OSError as e:
            return f"the seed registry {path} cannot be read ({e.strerror or e})"
    else:
        got = digest
    if got == REVIEWED_SHA256:
        return None
    return (
        f"the seed registry's SHA-256 is {str(got)[:16]}, not the reviewed registry's "
        f"{REVIEWED_SHA256[:16]}: an edited or rehearsal registry is refused, even when the run "
        "and the checkout agree on it"
    )


def record_pin_problem(record: Mapping | None, path: Path = REGISTRY) -> str | None:
    """For a reader of a run (the report): why the run whose freeze ``record`` this is, or
    the checkout at ``path``, does not use the reviewed registry, or None when both do. A
    record that holds no ``seed_registry_sha256`` is a problem, never a pass: the checkout's
    registry is not taken in its place."""
    problems = []
    held = (record or {}).get("seed_registry_sha256")
    if not isinstance(held, str):
        problems.append("the freeze record holds no seed registry hash")
    else:
        why = pin_problem(digest=held)
        if why:
            problems.append(f"the run's {why.removeprefix('the ')}")
    why = pin_problem(path)
    if why:
        problems.append(f"the checkout's {why.removeprefix('the ')}")
    return "; ".join(problems) or None


@dataclass(frozen=True)
class Namespace:
    name: str
    purpose: str
    kind: str  # "namespace", "stream" or "legacy"
    held_out: bool
    experiment: str


def load(path: Path = REGISTRY) -> dict:
    with Path(path).open("rb") as fh:
        reg = tomllib.load(fh)
    if reg.get("schema") != 1:
        raise ValueError(f"{path}: schema must be 1")
    mapping = reg.get("mapping", {})
    for gen in ("split_generator", "incident_generator", "mission_generator"):
        if mapping.get(gen) != "identity":
            raise ValueError(f"{path}: only the identity mapping onto the {gen} is supported")
    names = [e["name"] for k in ("namespace", "stream", "legacy") for e in reg.get(k, [])]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: a namespace name is used twice")
    return reg


def _entry(reg: dict, name: str) -> tuple[str, dict]:
    for kind in ("namespace", "stream", "legacy"):
        for e in reg.get(kind, []):
            if e["name"] == name:
                return kind, e
    raise KeyError(f"no namespace {name!r} in the registry")


def expand(reg: dict, name: str) -> np.ndarray:
    """Every parent seed of one namespace, as uint64, in declared order."""
    kind, e = _entry(reg, name)
    if kind in ("namespace", "legacy"):
        start, stop = int(e["start"]), int(e["stop"])
        if stop <= start:
            raise ValueError(f"{name}: empty range")
        return np.arange(start, stop, dtype=np.uint64)
    from oal.env import demo_seeds, derive_seeds

    if e["function"] == "demo_seeds":
        return demo_seeds(range(int(e["start"]), int(e["stop"])))
    if e["function"] == "derive_seeds":
        parts = [
            derive_seeds(int(t), w, int(e["episodes_per_wave"]))
            for t in e["trainer_seeds"]
            for w in range(int(e["max_waves"]))
        ]
        return np.concatenate(parts)
    raise ValueError(f"{name}: unknown stream function {e['function']!r}")


def all_names(reg: dict) -> list[str]:
    return [e["name"] for k in ("namespace", "stream", "legacy") for e in reg.get(k, [])]


def check(reg: dict) -> dict[str, int]:
    """Expanded size of every namespace. Raises ``ValueError`` on any overlap, within a
    namespace (a repeated seed) or between two of them."""
    sizes: dict[str, int] = {}
    owner_arrays = []
    for name in all_names(reg):
        s = expand(reg, name)
        if len(np.unique(s)) != len(s):
            raise ValueError(f"{name}: a seed repeats within the namespace")
        sizes[name] = len(s)
        owner_arrays.append((name, s))
    seeds = np.concatenate([s for _, s in owner_arrays])
    owner = np.concatenate([np.full(len(s), i) for i, (_, s) in enumerate(owner_arrays)])
    order = np.argsort(seeds, kind="stable")
    ss = seeds[order]
    dup = np.flatnonzero(ss[1:] == ss[:-1])
    if len(dup):
        i = dup[0]
        a = owner_arrays[owner[order[i]]][0]
        b = owner_arrays[owner[order[i + 1]]][0]
        raise ValueError(f"seed {int(ss[i])} is in both {a} and {b} ({len(dup)} collisions)")
    return sizes


def namespace_of(reg: dict, seed: int) -> str | None:
    """The integer-range namespace holding ``seed``, or ``None``."""
    for e in reg.get("namespace", []):
        if int(e["start"]) <= seed < int(e["stop"]):
            return e["name"]
    return None


def is_held_out(reg: dict, name: str) -> bool:
    kind, e = _entry(reg, name)
    return kind == "namespace" and bool(e.get("held_out", False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="expand every namespace, prove disjoint")
    g.add_argument("--list", metavar="NAME", help="print one namespace, comma-separated")
    ap.add_argument("--registry", type=Path, default=REGISTRY)
    a = ap.parse_args(argv)
    reg = load(a.registry)
    if a.list:
        print(",".join(str(int(s)) for s in expand(reg, a.list)))
        return 0
    # An overlap the check finds is a failed registered check (exit 3). A registry that passes
    # it but is not the reviewed one is refused before anything runs (exit 2).
    try:
        sizes = check(reg)
    except ValueError as e:
        print(f"seed registry: {e}", file=sys.stderr)
        return 3
    pin = pin_problem(a.registry)
    if pin:
        print(f"seed registry: {pin}", file=sys.stderr)
        return 2
    total = sum(sizes.values())
    for n, k in sizes.items():
        print(f"{n:18s} {k:>10,d}")
    print(f"{len(sizes)} namespaces, {total:,} seeds, pairwise disjoint")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import seeds as _module  # noqa: PLW0406

    sys.exit(_module.main())
