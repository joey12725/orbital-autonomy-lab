"""Budget arithmetic and the launch plan for one Lambda rental. Standard library only.

docs/scale-and-validation.md sets two limits for the month: at most $20 of
compute charges and at most $25 in total including tax and every fee. This
module computes the largest number of billable minutes that keeps both, after
previous spend, tax, startup, export and teardown reserves and other fees, and
turns it into a launch plan with deadlines measured from the launch request.

Billing model assumed: Lambda bills a running instance per minute from launch
until termination, including idle time (docs.lambda.ai, billing). A started
minute is counted as a whole minute. Tax, when it applies, is charged on all
charges. Every amount is exact (fractions of a dollar), and projected charges
are rounded up to the cent for display.

The plan is refused, with every reason listed, when an input or a control is
missing: an explicit tax rate and prior spend, a fresh rate quote, a watchdog
self-test that passed recently, an off-instance export target, termination
confirmation and no persistent volumes.

Prior spend is typed by hand from the billing page, so launch.sh also keeps a
local ledger (EXPORT_DIR/ledger.jsonl): one `planned` line per run before its
launch request, at the plan's maximum, and one `finished` line with the
local-clock upper bound. `ledger_unreconciled` totals this calendar month's
(UTC) runs that `prior_spend.includes_runs` in rental.json does not list, and
the preflight adds that total to the prior spend before planning.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from fractions import Fraction
from pathlib import Path

COMPUTE_CEILING_USD = Fraction(20)
ALL_IN_CAP_USD = Fraction(25)
MAX_QUOTE_AGE_S = 3600
MAX_SELFTEST_AGE_S = 24 * 3600
MIN_STARTUP_MIN = 1
MIN_EXPORT_MIN = 1
MIN_TEARDOWN_MIN = 2
TODO_MARK = "TODO-PIN"


class LaunchRefused(RuntimeError):
    def __init__(self, reasons: list[str]):
        super().__init__("launch refused:\n  " + "\n  ".join(reasons))
        self.reasons = reasons


def money(value: str | int | Fraction | Decimal) -> Fraction:
    """Exact dollars from a decimal string or number. Floats are refused."""
    if isinstance(value, float):
        raise TypeError("use a decimal string for money, not a float")
    if isinstance(value, Fraction):
        return value
    return Fraction(Decimal(str(value)))


def cents_up(x: Fraction) -> str:
    """Dollars rounded up to the cent, as a string."""
    d = Decimal(x.numerator) / Decimal(x.denominator)
    return str(d.quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def compute_cost(minutes: int, rate_per_hour: Fraction) -> Fraction:
    return Fraction(minutes) * rate_per_hour / 60


def all_in_cost(minutes: int, rate_per_hour: Fraction, tax: Fraction, fees: Fraction) -> Fraction:
    return (compute_cost(minutes, rate_per_hour) + fees) * (1 + tax)


def equal_cost_throughput_ratio(cheaper_rate: Fraction, dearer_rate: Fraction) -> Fraction:
    """Useful-throughput ratio the dearer GPU needs to match cost per unit of work."""
    return dearer_rate / cheaper_rate


@dataclass(frozen=True)
class Inputs:
    instance_type: str
    rate_usd_per_hour: Fraction
    quoted_at_unix: float
    tax_rate: Fraction
    prior_compute_usd: Fraction
    prior_all_in_usd: Fraction
    other_fees_usd: Fraction
    startup_minutes: int
    export_minutes: int
    teardown_minutes: int


@dataclass(frozen=True)
class Controls:
    watchdog_selftest_passed_unix: float | None
    watchdog_off_instance: bool
    export_target: str | None
    termination_confirmation: bool
    persistent_volumes: tuple[str, ...]
    api_key_present: bool


def input_problems(i: Inputs, now: float) -> list[str]:
    p = []
    if i.rate_usd_per_hour <= 0:
        p.append("hourly rate must be positive")
    if not 0 <= i.tax_rate < 1:
        p.append("tax rate must be in [0, 1)")
    if i.prior_compute_usd < 0 or i.prior_all_in_usd < i.prior_compute_usd:
        p.append("prior spend must satisfy 0 <= compute <= all-in")
    if i.other_fees_usd < 0:
        p.append("other fees must be non-negative")
    if i.startup_minutes < MIN_STARTUP_MIN:
        p.append(f"startup reserve must be at least {MIN_STARTUP_MIN} minute")
    if i.export_minutes < MIN_EXPORT_MIN:
        p.append(f"export reserve must be at least {MIN_EXPORT_MIN} minute")
    if i.teardown_minutes < MIN_TEARDOWN_MIN:
        p.append(f"teardown reserve must be at least {MIN_TEARDOWN_MIN} minutes")
    age = now - i.quoted_at_unix
    if age > MAX_QUOTE_AGE_S:
        p.append(f"rate quote is {int(age)} s old; requote (limit {MAX_QUOTE_AGE_S} s)")
    if age < -300:
        p.append("rate quote is dated in the future")
    return p


def control_problems(c: Controls, now: float) -> list[str]:
    p = []
    t = c.watchdog_selftest_passed_unix
    if t is None or not (0 <= now - t <= MAX_SELFTEST_AGE_S):
        p.append("watchdog self-test has not passed in the last 24 h")
    if not c.watchdog_off_instance:
        p.append("termination timer must run off the instance, independent of training")
    if not c.export_target:
        p.append("no off-instance export target")
    if not c.termination_confirmation:
        p.append("termination confirmation is not available")
    if c.persistent_volumes:
        p.append(f"persistent volumes requested: {list(c.persistent_volumes)}")
    if not c.api_key_present:
        p.append("API key is not present in the launching environment")
    return p


def max_billable_minutes(i: Inputs) -> tuple[int, str, dict[str, Fraction]]:
    """Largest whole number of billable minutes inside both limits."""
    rate = i.rate_usd_per_hour
    by_compute = (COMPUTE_CEILING_USD - i.prior_compute_usd) * 60 / rate
    by_all_in = ((ALL_IN_CAP_USD - i.prior_all_in_usd) / (1 + i.tax_rate) - i.other_fees_usd) * 60
    by_all_in /= rate
    limits = {"compute_ceiling": by_compute, "all_in_cap": by_all_in}
    binding = min(limits, key=lambda k: (limits[k], k))
    return max(0, math.floor(limits[binding])), binding, limits


def plan(i: Inputs, c: Controls, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    reasons = input_problems(i, now) + control_problems(c, now)
    if reasons:
        raise LaunchRefused(reasons)
    total, binding, _ = max_billable_minutes(i)
    training = total - i.startup_minutes - i.export_minutes - i.teardown_minutes
    if training < 1:
        raise LaunchRefused([f"no training time left: {total} billable minutes before reserves"])
    compute = compute_cost(total, i.rate_usd_per_hour)
    all_in = all_in_cost(total, i.rate_usd_per_hour, i.tax_rate, i.other_fees_usd)
    period_compute = i.prior_compute_usd + compute
    period_all_in = i.prior_all_in_usd + all_in
    assert period_compute <= COMPUTE_CEILING_USD and period_all_in <= ALL_IN_CAP_USD
    return {
        "schema": "oal.lambda.plan/1",
        "created_unix": round(now, 3),
        "instance_type": i.instance_type,
        "rate_usd_per_hour": str(
            Decimal(i.rate_usd_per_hour.numerator) / i.rate_usd_per_hour.denominator
        ),
        "tax_rate": str(Decimal(i.tax_rate.numerator) / i.tax_rate.denominator),
        "other_fees_usd": str(Decimal(i.other_fees_usd.numerator) / i.other_fees_usd.denominator),
        "max_billable_minutes": total,
        "binding_limit": binding,
        "minutes": {
            "startup": i.startup_minutes,
            "training": training,
            "export": i.export_minutes,
            "teardown": i.teardown_minutes,
        },
        # Seconds after the launch request (the start of billing).
        "offsets_s": {
            "training_deadline": (total - i.export_minutes - i.teardown_minutes) * 60,
            "watchdog_fire": (total - i.teardown_minutes) * 60,
            "billing_limit": total * 60,
        },
        "projected_usd": {
            "this_rental_compute": cents_up(compute),
            "this_rental_all_in": cents_up(all_in),
            "period_compute": cents_up(period_compute),
            "period_all_in": cents_up(period_all_in),
            "compute_ceiling": cents_up(COMPUTE_CEILING_USD),
            "all_in_cap": cents_up(ALL_IN_CAP_USD),
        },
    }


# --- rental file ------------------------------------------------------------------


def _pinned(value, name: str, problems: list[str]):
    if value is None or (isinstance(value, str) and (not value or TODO_MARK in value)):
        problems.append(f"{name} is not set")
        return None
    return value


def parse_utc(text: str) -> float:
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError("timestamp needs a UTC offset")
    return dt.timestamp()


def inputs_from_rental(rental: dict) -> Inputs:
    problems: list[str] = []
    q = rental.get("quote", {})
    prior = rental.get("prior_spend", {})
    res = rental.get("reserves_minutes", {})
    fields = {
        "instance_type": _pinned(rental.get("instance_type"), "instance_type", problems),
        "rate": _pinned(q.get("rate_usd_per_hour"), "quote.rate_usd_per_hour", problems),
        "quoted": _pinned(q.get("quoted_at_utc"), "quote.quoted_at_utc", problems),
        "tax": _pinned(rental.get("tax_rate"), "tax_rate", problems),
        "pc": _pinned(prior.get("compute_usd"), "prior_spend.compute_usd", problems),
        "pa": _pinned(prior.get("all_in_usd"), "prior_spend.all_in_usd", problems),
        "fees": _pinned(rental.get("other_fees_usd"), "other_fees_usd", problems),
    }
    for k in ("startup", "export", "teardown"):
        if type(res.get(k)) is not int:
            problems.append(f"reserves_minutes.{k} must be an integer")
    if problems:
        raise LaunchRefused(problems)
    try:
        return Inputs(
            instance_type=fields["instance_type"],
            rate_usd_per_hour=money(fields["rate"]),
            quoted_at_unix=parse_utc(fields["quoted"]),
            tax_rate=money(fields["tax"]),
            prior_compute_usd=money(fields["pc"]),
            prior_all_in_usd=money(fields["pa"]),
            other_fees_usd=money(fields["fees"]),
            startup_minutes=res["startup"],
            export_minutes=res["export"],
            teardown_minutes=res["teardown"],
        )
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise LaunchRefused([f"rental input is malformed: {exc}"]) from None


# --- ledger of this month's runs ---------------------------------------------------

LEDGER_SCHEMA = "oal.lambda.ledger/1"
LEDGER_EVENTS = ("planned", "finished")


def month_of(unix: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(unix))


def ledger_entry(
    run: str,
    event: str,
    plan_obj: dict,
    minutes: int,
    *,
    unix: float,
    rehearsal: bool,
    termination_confirmed: bool | None = None,
) -> dict:
    """One ledger line: the cost of `minutes` billed minutes at the plan's rate, tax and fees."""
    if event not in LEDGER_EVENTS:
        raise ValueError(f"ledger event must be one of {LEDGER_EVENTS}")
    if type(minutes) is not int or minutes < 0:
        raise ValueError("minutes must be a non-negative integer")
    rate = money(plan_obj["rate_usd_per_hour"])
    tax = money(plan_obj["tax_rate"])
    fees = money(plan_obj.get("other_fees_usd", "0"))
    entry = {
        "schema": LEDGER_SCHEMA,
        "run": run,
        "event": event,
        "unix": round(unix, 3),
        "month": month_of(unix),
        "rehearsal": rehearsal,
        "billed_minutes_upper_bound": minutes,
        "compute_usd": cents_up(compute_cost(minutes, rate)),
        "all_in_usd": cents_up(all_in_cost(minutes, rate, tax, fees)),
    }
    if termination_confirmed is not None:
        entry["termination_confirmed"] = termination_confirmed
    return entry


def append_ledger(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()


def ledger_unreconciled(
    path: Path, *, now: float, rehearsal: bool, reconciled: set[str] | frozenset[str]
) -> dict:
    """This month's runs in the ledger that the rental's prior spend does not include.

    A run counts at its `finished` estimate when termination was confirmed, and
    otherwise at the larger of its planned maximum and its finished estimate.
    Runs of the other mode (rehearsal or real) are ignored. A malformed line is
    an error: the ledger fails closed.
    """
    runs: dict[str, dict[str, dict]] = {}
    if path.exists():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            e = json.loads(line)
            if not isinstance(e, dict) or e.get("schema") != LEDGER_SCHEMA:
                raise ValueError(f"{path}:{n}: not a {LEDGER_SCHEMA} entry")
            if e.get("event") not in LEDGER_EVENTS or not isinstance(e.get("run"), str):
                raise ValueError(f"{path}:{n}: bad run or event")
            runs.setdefault(e["run"], {})[e["event"]] = e
    month = month_of(now)
    compute = Fraction(0)
    all_in = Fraction(0)
    names = []
    for run, events in sorted(runs.items()):
        first = events.get("planned") or events["finished"]
        if first["month"] != month or bool(first.get("rehearsal")) != rehearsal:
            continue
        if run in reconciled:
            continue
        finished = events.get("finished")
        if finished is not None and finished.get("termination_confirmed") is True:
            counted = [finished]
        else:
            counted = list(events.values())
        compute += max(money(e["compute_usd"]) for e in counted)
        all_in += max(money(e["all_in_usd"]) for e in counted)
        names.append(run)
    return {"runs": names, "compute_usd": compute, "all_in_usd": all_in}


def controls_from_json(obj: dict) -> Controls:
    return Controls(
        watchdog_selftest_passed_unix=obj.get("watchdog_selftest_passed_unix"),
        watchdog_off_instance=bool(obj.get("watchdog_off_instance")),
        export_target=obj.get("export_target") or None,
        termination_confirmation=bool(obj.get("termination_confirmation")),
        persistent_volumes=tuple(obj.get("persistent_volumes", ())),
        api_key_present=bool(obj.get("api_key_present")),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Budget arithmetic and launch plan.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cost", help="compute charge for a duration")
    c.add_argument("--rate", required=True, help="USD per hour, decimal string")
    c.add_argument("--hours", required=True)
    c.add_argument("--tax-rate", default="0")
    p = sub.add_parser("plan", help="launch plan from a rental file and controls")
    p.add_argument("--rental", required=True)
    p.add_argument("--controls", required=True)
    p.add_argument("--out", default=None)
    lg = sub.add_parser("ledger-append", help="record a run's planned or finished cost")
    lg.add_argument("--ledger", required=True)
    lg.add_argument("--run", required=True)
    lg.add_argument("--event", choices=LEDGER_EVENTS, required=True)
    lg.add_argument("--plan", required=True)
    lg.add_argument("--minutes", type=int, required=True)
    lg.add_argument("--unix", type=float, default=None)
    lg.add_argument("--rehearsal", action="store_true")
    lg.add_argument("--termination-confirmed", choices=("true", "false"), default=None)
    args = ap.parse_args(argv)
    if args.cmd == "ledger-append":
        confirmed = (
            None if args.termination_confirmed is None else args.termination_confirmed == "true"
        )
        entry = ledger_entry(
            args.run,
            args.event,
            json.loads(Path(args.plan).read_text()),
            args.minutes,
            unix=time.time() if args.unix is None else args.unix,
            rehearsal=args.rehearsal,
            termination_confirmed=confirmed,
        )
        append_ledger(Path(args.ledger), entry)
        return 0
    if args.cmd == "cost":
        minutes = Fraction(Decimal(args.hours)) * 60
        if minutes.denominator != 1:
            print("duration must be a whole number of minutes", file=sys.stderr)
            return 2
        rate = money(args.rate)
        compute = compute_cost(int(minutes), rate)
        print(json.dumps({
            "minutes": int(minutes),
            "compute_usd": cents_up(compute),
            "all_in_usd": cents_up(compute * (1 + money(args.tax_rate))),
        }))  # fmt: skip
        return 0
    rental = json.loads(Path(args.rental).read_text())
    controls = controls_from_json(json.loads(Path(args.controls).read_text()))
    try:
        result = plan(inputs_from_rental(rental), controls)
    except LaunchRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
