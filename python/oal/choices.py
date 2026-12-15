"""Recorded batch choices for `oal trace replay` (`oal.choices/1`).

The batch environment runs its engines without capture, so an episode a Python policy drove
cannot be exported as it runs. It can be re-run: `oal trace replay CHOICES --out DIR` answers
each controlled decision with the choice recorded here, every other node with the manifest's
rule policy, and writes the trace only when the replay's chain head equals the batch digest
(`crates/oal-eval/src/trace/replay.rs` defines the format).

For each batch slot the file lists every row the driver passed to `step`, by the `keys`
columns (node, node-local sequence), with the choice the driver *submitted* for it, not
`last_applied`: an abstention and a pick of the fallback's own entry apply the same action but
log different outcomes, so only the submitted choice reproduces the digest. It also records
the manifest, the `key=value` overrides exactly as the native module passes them to the
engine, the seed, the slot, the controlled roles (`null` for every node) and the slot's
`EpisodeOutcome.digest`.

`choice_plans` builds the files from a `Rollout` of `oal.env.collect_episodes`, which already
keeps the submitted (`proposed`) and the applied choice of every row. Snapshots, restores,
`reset_episodes` and `reseed_future` are not replayable and are not recorded.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from oal.env import Rollout

CHOICES_SCHEMA = "oal.choices/1"


def override_strings(overrides: Mapping[str, Any] | None) -> list[str]:
    """`key=value` strings as `oal_engine.BatchEnv` builds them from its `overrides` dict:
    booleans as `true`/`false`, everything else by `str`, sorted."""
    out = []
    for k, v in (overrides or {}).items():
        value = ("true" if v else "false") if isinstance(v, bool) else str(v)
        out.append(f"{k}={value}")
    return sorted(out)


def choice_plans(
    rollout: Rollout,
    manifest: str | Path,
    *,
    controlled: str | Sequence[str] = "all",
    overrides: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One `oal.choices/1` document per finished episode slot of `rollout`, in slot order.

    `manifest`, `controlled` and `overrides` must be the arguments the environment was built
    with. Rows keep the order in which they were submitted."""
    tr = rollout.transitions
    roles = None if controlled == "all" else [str(r) for r in controlled]
    sets = override_strings(overrides)
    per_slot: dict[int, list[dict[str, int]]] = {}
    for ep, node, seq, choice in zip(tr.episode, tr.node, tr.seq, tr.proposed, strict=True):
        per_slot.setdefault(int(ep), []).append(
            {"node": int(node), "seq": int(seq), "choice": int(np.int16(choice))}
        )
    plans = []
    for row in sorted(rollout.outcomes, key=lambda r: int(r["episode"])):
        slot = int(row["episode"])
        plans.append(
            {
                "schema": CHOICES_SCHEMA,
                "manifest": str(manifest),
                "overrides": list(sets),
                "seed": int(row["seed"]),
                "episode": slot,
                "controlled": roles,
                "digest": str(row["digest"]),
                "choices": per_slot.get(slot, []),
            }
        )
    return plans


def write_choices(path: str | Path, plan: Mapping[str, Any]) -> Path:
    """Write one choice document; returns its path."""
    if plan.get("schema") != CHOICES_SCHEMA:
        raise ValueError(f"not an {CHOICES_SCHEMA} document")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan, indent=1) + "\n")
    return p
