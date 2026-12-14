"""The three Experiment A scenario families, written from one table.

Protocol OAL-CPU-01 (docs/preregistration.md, section 2) asks for three randomized families,
A1 compute surprise, A2 communication uncertainty and A3 coupled resources, each crossed with
cuts of 2, 10 and 30 minutes and four return conditions. This module renders the family
manifests the ``split`` generator reads (``scenarios/families/prereg-a/``) so that every
protocol number lives in one place and the checked-in files can be verified against it::

    python -m oal.program.a_families --check   # exit 1 if a file differs
    python -m oal.program.a_families --write

The evaluation variants under ``eval/`` are the development manifests plus the test-only
combined configuration (``combined = "quarter"``). Every number is synthetic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
FAMILY_DIR = REPO / "scenarios" / "families" / "prereg-a"

# (minutes, seconds)
CUTS = ((2, 120), (10, 600), (30, 1800))
# Return condition -> generator settings. Ample and scarce are 125% and 50% of the offered
# result bytes; impossible keeps the ample window but cannot carry one result; uncut opens the
# return link from the start.
RETURNS = (
    ("ample", 'return_capacity_ppm = 1250000, cut = "cut"'),
    ("scarce", 'return_capacity_ppm = 500000, cut = "cut"'),
    ("impossible", 'return_capacity_ppm = 1250000, cut = "impossible"'),
    ("uncut", 'return_capacity_ppm = 1250000, cut = "uncut"'),
)
# A3 thermal headroom below the 330 K hot limit, mK, by cut length.
A3_HEADROOM = {
    2: "{ min = 200, max = 1000 }",
    10: "{ min = 500, max = 4000 }",
    30: "{ min = 1000, max = 10000 }",
}


def batch_size(minutes: int) -> int:
    """``max(6, round(2.4 x cut minutes))``: 6, 24 and 72 jobs."""
    return max(6, round(2.4 * minutes))


COMMON = """\
# Shared by A1, A2 and A3 (protocol section 2, "The following numerical choices").
# Median reference service 60 s; each island worker's service time is multiplied by an
# independent draw from 0.85 to 1.15.
service_s = 60
bottleneck_ppm = 1000000
service_jitter_ppm = { min = 850000, max = 1150000 }
# One independently chosen worker is derated to 40-70% of nominal speed 1 s into the cut,
# after the first placement decisions.
derate = true
derate_at_s = 1
derate_ppm = { min = 400000, max = 700000 }
# Concentrated holder in half of parents, inputs spread over D, E and F in the other half.
placement = { choice = ["concentrated", "spread"] }
input_ratio = { choice = [2, 5, 10] }
# 30 s of return opportunity, then 600 s of observation for recovery diagnostics.
return_window_s = 30
post_s = 600
# Equal simulated decision latency for every policy (protocol section 1.4): 10 ms, no cost.
decision_delay_ms = 10
"""

STALE = """\
# A2 and A3: advertisement ages and transfer-receipt loss, drawn once per parent.
stale_age_s = { choice = [2, 30, 90, 180] }
stale_all = true
stale_load_jobs = 0
fresh_load_jobs = 0
receipt_loss_ppm = { choice = [0, 50000, 150000] }
"""

FAMILIES = {
    "prereg-a1": (
        "prereg_a1",
        (
            "A1 compute surprise: uneven placement, a worker derated after placement, "
            "reliable links, fresh adverts."
        ),
        (
            "# Protocol OAL-CPU-01, Experiment A, family A1 (compute surprise). Reliable 1 MB/s\n"
            "# peer links and fresh adverts (generator defaults).\n"
        ),
        COMMON,
    ),
    "prereg-a2": (
        "prereg_a2",
        (
            "A2 communication uncertainty: asymmetric links, stale adverts, lost receipts, "
            "a peer link down for the middle third of the cut."
        ),
        "# Protocol OAL-CPU-01, Experiment A, family A2 (communication uncertainty).\n",
        COMMON
        + STALE
        + """\
# A2 only. Asymmetric links: each direction of each island link draws its own rate.
island_rate_out = { min = 200000, max = 2000000 }
island_rate_back = { min = 200000, max = 2000000 }
# In half of parents one peer link goes down for the middle third of the cut (a private fault
# at one endpoint) and rejoins afterwards.
interrupt = { p = 0.5 }
""",
    ),
    "prereg-a3": (
        "prereg_a3",
        (
            "A3 coupled resources: fleet hardware, eclipse reserves and thermal headroom, "
            "competing relay traffic, post-placement derating."
        ),
        "# Protocol OAL-CPU-01, Experiment A, family A3 (coupled resources).\n",
        COMMON
        + STALE
        + """\
# A3 only. Island assets and service rates from the parent fleet, modelled battery and heat.
hardware = "fleet"
power = "modelled"
thermal = "modelled"
radio_mw = 20000
# Each island node is eclipsed from the start of the cut for 30-100% of it, starts a drawn
# 0.25-1.25 of the nominal cut drain above its payload reserve, and has cooling scaled to
# 0.78-0.88 of sampled (headroom below the hot limit is set per cut length below).
energy = "eclipse_cut"
eclipse_end_ppm = { min = 300000, max = 1000000 }
soc_margin_ppm = { min = 250000, max = 1250000 }
cooling_ppm = { min = 780000, max = 880000 }
# Return through the relay. The cut closes the relay's gateway; the island can stage results
# in the relay's finite store. Connected-side traffic (one far job per far node, released at
# the start) takes 25% of the gross return capacity; ample and scarce size the net.
relay = "relay"
relay_staging = true
competing_ppm = 250000
far_holders = "all"
far_jobs = 1
far_release = "start"
""",
    ),
}


def render(split: str) -> dict[str, str]:
    """File name -> manifest text, for ``split`` ``dev`` or ``eval``."""
    if split not in ("dev", "eval"):
        raise ValueError("split is dev or eval")
    out = {}
    for fname, (name, desc, head, base) in FAMILIES.items():
        text = head
        text += (
            "# docs/preregistration.md, section 2. Rendered by python/oal/program/a_families.py;\n"
        )
        text += "# edit that table, not this file. All numbers are synthetic.\n"
        text += "# Regime labels are cNN_<return>: cut minutes and return condition.\n"
        text += "# Batch size max(6, round(2.4 x cut minutes)): 6, 24 and 72 jobs.\n"
        if split == "eval":
            text += (
                f"#\n# EVALUATION VARIANT: ../{fname}.toml plus the test-only combined configuration\n"
                "# on exactly one parent in every aligned block of four seeds. Never run on\n"
                "# development seeds; experiments/program/run_a.sh selects it for `eval` only.\n"
            )
        text += (
            f'\n[family]\nversion = 1\nname = "{name}"\ndescription = "{desc}"\n'
            'generator = "split"\nsuccess_floor = 0.5\n\n[base]\n'
        )
        text += base
        if split == "eval":
            text += (
                "# Test-only combined configuration: D-side return, broken E-F link (triangle),\n"
                "# jobs released in mixed-size batches at 0, 1/3 and 2/3 of the cut.\n"
                'combined = "quarter"\n'
            )
        k = 0
        for minutes, secs in CUTS:
            for label, settings in RETURNS:
                k += 1
                p = "0.083337" if k == len(CUTS) * len(RETURNS) else "0.083333"
                extra = (
                    f", temp_headroom_mk = {A3_HEADROOM[minutes]}" if name == "prereg_a3" else ""
                )
                jobs = batch_size(minutes)
                text += (
                    f'\n[[regimes]]\nlabel = "c{minutes:02d}_{label}"\nprobability = {p}\n'
                    f"set = {{ outage_s = {secs}, jobs_min = {jobs}, jobs_max = {jobs}, "
                    f"{settings}{extra} }}\n"
                )
        out[fname + ".toml" if split == "dev" else f"eval/{fname}.toml"] = text
    return out


def stale_files(root: Path = FAMILY_DIR) -> list[str]:
    """Rendered files that are missing or differ on disk."""
    bad = []
    for split in ("dev", "eval"):
        for rel, text in render(split).items():
            p = root / rel
            if not p.exists() or p.read_text() != text:
                bad.append(rel)
    return bad


def write(root: Path = FAMILY_DIR) -> None:
    for split in ("dev", "eval"):
        for rel, text in render(split).items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        write()
        return 0
    bad = stale_files()
    for b in bad:
        print(f"stale: {FAMILY_DIR / b}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
