"""What power-aware scheduling could be worth in the mission study (exploratory, outside
OAL-CPU-01).

Nothing is optimized here. An E1 arm makes tens of thousands of placement decisions and costs
about 70 CPU seconds, so no oracle was run; this module only reads the ledger of arms already
run (``rows.jsonl`` of ``run_e.sh dev``) and states two ceilings for the tight-cooling arm of
each parent and storage factor, in points of the experiment's own endpoint (split delivery
share of the affected cohort):

- ``to_full``: every cohort job delivered (1 - share). No scheduler can exceed it.
- ``to_nominal``: the share of the nominal-cooling arm of the same parent and factor minus
  the tight arm's. Scheduling cannot add cooling, so undoing the whole cost of tight cooling is
  a generous ceiling for work that only moves jobs around the eclipse.

It also reports how much of the island's compute time in the cut was thermally throttled, the
time at reserve and the energy deficit: where those are zero there is nothing for a
power-aware scheduler to avoid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oal.explore import LABEL
from oal.explore.tables import read_jsonl

DEV_PARENTS = (500000, 500008)


def ledger(rows: list[dict]) -> dict:
    by = {(r["seed"], r["arm"]): r for r in rows}
    out = []
    for (seed, arm), r in sorted(by.items()):
        if not arm.startswith("E1-tight-"):
            continue
        if not DEV_PARENTS[0] <= seed < DEV_PARENTS[1]:
            raise SystemExit(f"parent {seed} is not a mission development parent")
        nominal = by.get((seed, arm.replace("tight", "nominal")))
        m, lay = r["mission"], r["layout"]
        cut_s = lay["cut_end_s"] - lay["cut_start_s"]
        nodes = len(lay["island_compute"])
        e = {
            "seed": seed,
            "arm": arm,
            "placement": r["placement"],
            "split_share": r["split_share"],
            "cohort_jobs": r["score"]["cohort_jobs"],
            "cohort_delivered": r["score"]["split_delivered"],
            "ceiling_to_full_pp": 100 * (1 - r["split_share"]),
            "nominal_split_share": None if nominal is None else nominal["split_share"],
            "ceiling_to_nominal_pp": None
            if nominal is None
            else 100 * (nominal["split_share"] - r["split_share"]),
            "island_throttle_share_of_cut": m["throttle_time"]["island_cut_s"] / (cut_s * nodes),
            "island_reserve_s_in_cut": m["reserve_time"]["island_cut_s"],
            "island_energy_deficit_j_incident": m["island_energy_incident"]["deficit_j"],
            "island_curtailed_j_incident": m["island_energy_incident"]["curtailed_j"],
            "return_window_utilisation": m["return_window_utilisation"],
            "decisions": r["decisions"],
            "converged_at_incident": r["convergence"]["at_incident"],
        }
        out.append(e)
    return {"evidence": LABEL, "arms": out}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    res = ledger(read_jsonl(args.rows))
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
