"""Budget arithmetic for jobs/lambda/budget.py, including the worked examples in the docs."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from fractions import Fraction

import pytest
from qwen_helpers import LAMBDA_DIR, lambda_module

budget = lambda_module("budget")
NOW = 1_800_000_000.0


def inputs(**over):
    base = {
        "instance_type": "gpu_1x_a6000",
        "rate_usd_per_hour": budget.money("1.09"),
        "quoted_at_unix": NOW - 60,
        "tax_rate": budget.money("0"),
        "prior_compute_usd": budget.money("0"),
        "prior_all_in_usd": budget.money("0"),
        "other_fees_usd": budget.money("0"),
        "startup_minutes": 20,
        "export_minutes": 10,
        "teardown_minutes": 5,
    }
    base.update(over)
    return budget.Inputs(**base)


def controls(**over):
    base = {
        "watchdog_selftest_passed_unix": NOW - 30,
        "watchdog_off_instance": True,
        "export_target": "/tmp/export",
        "termination_confirmation": True,
        "persistent_volumes": (),
        "api_key_present": True,
    }
    base.update(over)
    return budget.Controls(**base)


def test_worked_examples_from_scale_and_validation():
    # docs/scale-and-validation.md: 18 h of A6000 at $1.09/h = $19.62,
    # 10 h of A100 40 GB at $1.99/h = $19.90, both before tax.
    assert budget.compute_cost(18 * 60, budget.money("1.09")) == Fraction("19.62")
    assert budget.compute_cost(10 * 60, budget.money("1.99")) == Fraction("19.90")
    a6000, _, _ = budget.max_billable_minutes(inputs())
    a100, _, _ = budget.max_billable_minutes(inputs(rate_usd_per_hour=budget.money("1.99")))
    assert a6000 == 1100 and a6000 >= 18 * 60  # 1100 min = $19.98
    assert a100 == 603 and a100 >= 10 * 60  # 603 min = $19.99
    ratio = budget.equal_cost_throughput_ratio(budget.money("1.09"), budget.money("1.99"))
    assert round(float(ratio), 2) == 1.83


def test_all_in_cap_binds_with_tax_and_prior_spend():
    i = inputs(
        tax_rate=budget.money("0.25"),
        prior_compute_usd=budget.money("2"),
        prior_all_in_usd=budget.money("10"),
        other_fees_usd=budget.money("1"),
    )
    minutes, binding, limits = budget.max_billable_minutes(i)
    # all-in: ((25 - 10) / 1.25 - 1) * 60 / 1.09 = 605.5; compute: 18 * 60 / 1.09 = 990.8
    assert binding == "all_in_cap" and minutes == 605
    assert limits["compute_ceiling"] == Fraction(18 * 60) / Fraction("1.09")
    over = budget.all_in_cost(minutes + 1, i.rate_usd_per_hour, i.tax_rate, i.other_fees_usd)
    assert i.prior_all_in_usd + over > 25


def test_plan_never_exceeds_either_limit_for_random_inputs():
    rng = random.Random(42)
    for _ in range(500):
        pc = Fraction(rng.randrange(0, 1500), 100)
        i = inputs(
            rate_usd_per_hour=Fraction(rng.randrange(50, 400), 100),
            tax_rate=Fraction(rng.randrange(0, 15), 100),
            prior_compute_usd=pc,
            prior_all_in_usd=pc + Fraction(rng.randrange(0, 300), 100),
            other_fees_usd=Fraction(rng.randrange(0, 50), 100),
            startup_minutes=1,
            export_minutes=1,
            teardown_minutes=2,
        )
        m, _, _ = budget.max_billable_minutes(i)
        compute = i.prior_compute_usd + budget.compute_cost(m, i.rate_usd_per_hour)
        all_in = i.prior_all_in_usd + budget.all_in_cost(
            m, i.rate_usd_per_hour, i.tax_rate, i.other_fees_usd
        )
        assert compute <= 20 and all_in <= 25
        nxt_c = i.prior_compute_usd + budget.compute_cost(m + 1, i.rate_usd_per_hour)
        nxt_a = i.prior_all_in_usd + budget.all_in_cost(
            m + 1, i.rate_usd_per_hour, i.tax_rate, i.other_fees_usd
        )
        assert nxt_c > 20 or nxt_a > 25


def test_plan_reserves_and_deadlines():
    p = budget.plan(inputs(), controls(), now=NOW)
    assert p["max_billable_minutes"] == 1100
    assert p["minutes"] == {"startup": 20, "training": 1065, "export": 10, "teardown": 5}
    assert p["offsets_s"] == {
        "training_deadline": (1100 - 15) * 60,
        "watchdog_fire": (1100 - 5) * 60,
        "billing_limit": 1100 * 60,
    }
    assert p["projected_usd"]["this_rental_compute"] == "19.99"  # 19.9833 rounded up
    assert p["projected_usd"]["period_all_in"] == "19.99"


@pytest.mark.parametrize(
    ("ctl", "reason"),
    [
        ({"watchdog_selftest_passed_unix": None}, "self-test"),
        ({"watchdog_selftest_passed_unix": NOW - 2 * 86400}, "self-test"),
        ({"watchdog_off_instance": False}, "off the instance"),
        ({"export_target": None}, "export target"),
        ({"termination_confirmation": False}, "termination confirmation"),
        ({"persistent_volumes": ("vol",)}, "persistent volumes"),
        ({"api_key_present": False}, "API key"),
    ],
)
def test_plan_refused_when_a_control_is_missing(ctl, reason):
    with pytest.raises(budget.LaunchRefused) as exc:
        budget.plan(inputs(), controls(**ctl), now=NOW)
    assert any(reason in r for r in exc.value.reasons)


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"quoted_at_unix": NOW - 7200}, "requote"),
        ({"rate_usd_per_hour": Fraction(0)}, "rate must be positive"),
        ({"tax_rate": Fraction(-1, 10)}, "tax rate"),
        ({"prior_compute_usd": Fraction(5)}, "prior spend"),
        ({"teardown_minutes": 1}, "teardown reserve"),
        (
            {"prior_compute_usd": Fraction("19.95"), "prior_all_in_usd": Fraction("20")},
            "no training time",
        ),
    ],
)
def test_plan_refused_for_bad_inputs(over, reason):
    with pytest.raises(budget.LaunchRefused) as exc:
        budget.plan(inputs(**over), controls(), now=NOW)
    assert any(reason in r for r in exc.value.reasons)


def test_rental_file_requires_every_money_field_explicitly():
    rental = json.loads((LAMBDA_DIR / "rental.example.json").read_text())
    with pytest.raises(budget.LaunchRefused) as exc:
        budget.inputs_from_rental(rental)
    text = " ".join(exc.value.reasons)
    for field in ("quote.rate_usd_per_hour", "quote.quoted_at_utc", "tax_rate", "prior_spend"):
        assert field in text
    with pytest.raises(TypeError):
        budget.money(1.09)


def test_cli_refuses_a_fractional_duration_with_exit_2():
    # a refusal exits 2, never 1 (which reads as an infrastructure failure)
    out = subprocess.run(
        [sys.executable, str(LAMBDA_DIR / "budget.py"), "cost", "--rate", "1.09", "--hours", "0.01"],
        check=False, capture_output=True, text=True,
    )  # fmt: skip
    assert out.returncode == 2
    assert "whole number of minutes" in out.stderr
    assert out.stdout == ""


def test_cli_cost_and_plan(tmp_path):
    out = subprocess.run(
        [sys.executable, str(LAMBDA_DIR / "budget.py"), "cost", "--rate", "1.09", "--hours", "18"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert json.loads(out.stdout) == {
        "minutes": 1080,
        "compute_usd": "19.62",
        "all_in_usd": "19.62",
    }
    rental = json.loads((LAMBDA_DIR / "rental.example.json").read_text())
    quoted = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    rental.update(
        tax_rate="0", other_fees_usd="0", prior_spend={"compute_usd": "0", "all_in_usd": "0"},
        quote={"rate_usd_per_hour": "1.99", "quoted_at_utc": quoted},
    )  # fmt: skip
    (tmp_path / "rental.json").write_text(json.dumps(rental))
    (tmp_path / "controls.json").write_text(json.dumps({"watchdog_off_instance": True}))
    refused = subprocess.run(
        [sys.executable, str(LAMBDA_DIR / "budget.py"), "plan", "--rental",
         str(tmp_path / "rental.json"), "--controls", str(tmp_path / "controls.json")],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert refused.returncode == 2 and "launch refused" in refused.stderr


def test_ledger_counts_this_months_unreconciled_runs(tmp_path):
    plan = budget.plan(inputs(tax_rate=budget.money("0.08")), controls(), now=NOW)
    ledger = tmp_path / "ledger.jsonl"
    last_month = NOW - 40 * 86400

    def add(run, event, minutes, *, unix=NOW - 3600, rehearsal=False, confirmed=None):
        budget.append_ledger(
            ledger,
            budget.ledger_entry(run, event, plan, minutes, unix=unix, rehearsal=rehearsal,
                                termination_confirmed=confirmed),
        )  # fmt: skip

    full = plan["max_billable_minutes"]
    add("done-ok", "planned", full)
    add("done-ok", "finished", 60, confirmed=True)  # counts its finished estimate
    add("crashed", "planned", full)  # no finished line: counts the planned maximum
    add("unconfirmed", "planned", 30)
    add("unconfirmed", "finished", 45, confirmed=False)  # the larger of the two
    add("billed", "planned", full)  # already in prior spend
    add("old", "planned", full, unix=last_month)
    add("mock", "planned", full, rehearsal=True)

    got = budget.ledger_unreconciled(ledger, now=NOW, rehearsal=False, reconciled={"billed"})
    rate = budget.money("1.09")
    want = budget.compute_cost(60, rate) + budget.compute_cost(full, rate)
    want += budget.compute_cost(45, rate)
    assert got["runs"] == ["crashed", "done-ok", "unconfirmed"]
    # Each line is rounded up to the cent, so the total is within a cent per run above.
    assert want <= got["compute_usd"] <= want + Fraction(3, 100)
    assert got["all_in_usd"] >= got["compute_usd"] * Fraction(108, 100)
    first = json.loads(ledger.read_text().splitlines()[0])
    assert first["compute_usd"] == plan["projected_usd"]["this_rental_compute"]
    assert first["all_in_usd"] == plan["projected_usd"]["this_rental_all_in"]

    with open(ledger, "a") as f:
        f.write('{"not": "a ledger line"}\n')
    with pytest.raises(ValueError, match="ledger"):
        budget.ledger_unreconciled(ledger, now=NOW, rehearsal=False, reconciled=set())
    assert budget.ledger_unreconciled(
        tmp_path / "absent.jsonl", now=NOW, rehearsal=False, reconciled=set()
    ) == {"runs": [], "compute_usd": 0, "all_in_usd": 0}
