"""Preflight checklist for one rental. Fails closed. Standard library only.

    LAMBDA_API_KEY=... python3 jobs/lambda/preflight.py --rental R --manifest M \
        --run-dir D [--online] [--rehearsal]

Every item must pass. An item that raises is a failure, not a skip. On success
it writes D/controls.json, D/plan.json (the budget plan) and D/preflight.json
(every item and its detail); on failure it writes D/preflight.json and exits 1.
The API key is checked for presence and, with --online, for acceptance; it is
never printed or written.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import budget
import freeze
from lambda_api import API_KEY_ENV, LambdaAPI, check_base

TODO_MARK = "TODO-PIN"
MIN_EXPORT_FREE_BYTES = 5 * 1024**3
# Rehearsal only: the free space the export check sees, in bytes, instead of the host's. The
# tests set it so their outcome does not depend on how full the machine's temporary disk is.
# A real launch ignores it and always measures the export directory.
REHEARSAL_FREE_ENV = "OAL_REHEARSAL_EXPORT_FREE_BYTES"


class Checklist:
    def __init__(self):
        self.items: list[dict] = []

    def check(self, name: str, fn) -> object:
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001  (fail closed on anything unexpected)
            ok, detail = False, f"{type(exc).__name__}: {exc}"
            if os.environ.get("OAL_PREFLIGHT_DEBUG"):
                traceback.print_exc()
        self.items.append({"item": name, "ok": bool(ok), "detail": detail})
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}: {detail}", flush=True)
        return ok

    @property
    def passed(self) -> bool:
        return bool(self.items) and all(i["ok"] for i in self.items)


def _unpinned(value) -> bool:
    return value is None or (isinstance(value, str) and (not value.strip() or TODO_MARK in value))


def rental_fields(rental: dict, rehearsal: bool) -> tuple[bool, str]:
    missing = []
    for key in ("instance_type", "region", "ssh_key_name", "api_base", "config"):
        if _unpinned(rental.get(key)):
            missing.append(key)
    torch = rental.get("torch", {})
    if not rehearsal:
        for key in ("version", "index_url"):
            if _unpinned(torch.get(key)):
                missing.append(f"torch.{key}")
        key_path = Path(os.path.expanduser(str(rental.get("ssh_private_key_path", ""))))
        if not key_path.is_file():
            missing.append("ssh_private_key_path (file not found)")
    if rental.get("file_system_names"):
        missing.append("file_system_names must be empty (no persistent volumes)")
    seeds = rental.get("seed_indices")
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int for s in seeds):
        missing.append("seed_indices must be a non-empty list of integers")
    if type(rental.get("export_every_seconds")) is not int or rental["export_every_seconds"] < 60:
        missing.append("export_every_seconds must be an integer >= 60")
    includes = rental.get("prior_spend", {}).get("includes_runs", [])
    if not isinstance(includes, list) or not all(isinstance(r, str) for r in includes):
        missing.append("prior_spend.includes_runs must be a list of run names")
    resume = rental.get("resume_from")
    if resume is not None:
        path = Path(os.path.expanduser(str(resume)))
        path = path if path.is_absolute() else freeze.REPO / path
        if not any(path.glob("seed-*/LATEST")):
            missing.append("resume_from has no seed-*/LATEST checkpoint")
        if not rehearsal:
            problem = resume_torch_problem(path, str(torch.get("version", "")))
            if problem:
                missing.append(problem)
    if missing:
        return False, "missing or invalid: " + ", ".join(missing)
    return True, f"{rental['instance_type']} in {rental['region']}"


def resume_torch_problem(export: Path, pinned: str) -> str | None:
    """A resumed run must use the torch build that wrote its checkpoints.

    Resume is bit-exact only on CPU (established by the dry run); on CUDA it at
    least needs the same torch version. The earlier run's env/torch.json records it.
    """
    try:
        used = str(json.loads((export / "env" / "torch.json").read_text())["torch"])
    except (OSError, ValueError, KeyError, TypeError):
        return "resume_from has no readable env/torch.json to compare the torch version"
    same = used == pinned if "+" in pinned else used.split("+")[0] == pinned
    return None if same else f"resume_from was trained with torch {used}, rental pins {pinned}"


def export_root(rental: dict) -> Path:
    d = Path(os.path.expanduser(str(rental.get("export_dir", ""))))
    return (d if d.is_absolute() else freeze.REPO / d).resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed preflight checklist.")
    ap.add_argument("--rental", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--online", action="store_true", help="query the provider API")
    ap.add_argument("--rehearsal", action="store_true", help="mock API, dirty tree allowed")
    ap.add_argument("--allow-existing-instances", action="store_true")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cl = Checklist()
    ctx: dict = {}

    def load_rental():
        ctx["rental"] = json.loads(Path(args.rental).read_text())
        return True, args.rental

    if not cl.check("rental file readable", load_rental):
        return finish(cl, run_dir)
    rental = ctx["rental"]
    cl.check("rental fields pinned", lambda: rental_fields(rental, args.rehearsal))

    def manifest_ok():
        problems = freeze.verify(Path(args.manifest), allow_rehearsal=args.rehearsal)
        m = json.loads(Path(args.manifest).read_text())
        ctx["manifest"] = m
        if m["rehearsal"] and not args.rehearsal:
            problems.append("rehearsal manifest")
        return (not problems, "; ".join(problems) or f"revision {m['git']['revision'][:12]}")

    cl.check("frozen manifest verifies", manifest_ok)

    def rental_corpus():
        # Spelled out on its own line: a real launch trains only on Experiment F's frozen
        # production corpus (full tier, every rental condition true, hashes matching).
        m = ctx["manifest"]
        rec = m.get("f_freeze") if isinstance(m.get("f_freeze"), dict) else {}
        s = rec.get("summary") or {}
        what = (
            f"F freeze {s.get('profile')}/{s.get('tier')}/{s.get('status')}"
            if s
            else "no Experiment F freeze record"
        )
        if args.rehearsal:
            return True, f"rehearsal, not a rental corpus check: {what}"
        problems = freeze.corpus_problems(m, freeze.REPO, None, on_instance=False)
        return not problems, "; ".join(problems) or f"{what}, every rental condition true"

    cl.check("training corpus is F's frozen production corpus", rental_corpus)

    def no_sealed_split():
        # Ruling A, for rehearsals too: the shipped directory holds train and dev rows only.
        d = Path(ctx["manifest"]["dataset"]["path"])
        d = d if d.is_absolute() else freeze.REPO / d
        report = json.loads((d / "report.json").read_text())
        sealed = freeze.sealed_split_files(d, report)
        return not sealed, ("holds " + ", ".join(sealed[:5])) if sealed else "train and dev only"

    cl.check("dataset holds no sealed split", no_sealed_split)

    def config_matches():
        m = ctx["manifest"]
        cfg_path = (freeze.REPO / rental["config"]).resolve()
        same = freeze.file_sha256(cfg_path) == m["config"]["sha256"]
        pinned = freeze.config_entry(cfg_path, freeze.REPO)["pinned"] or args.rehearsal
        errors = freeze.config_problems(
            json.loads(cfg_path.read_text()), for_launch=not args.rehearsal
        )
        detail = (
            f"{m['config']['name']} model {m['config']['model_id']}@{m['config']['model_revision']}"
        )
        if not same:
            detail = "rental config is not the frozen config"
        elif errors:
            detail = "trainer would refuse the config: " + "; ".join(errors)
        elif not pinned:
            detail = "model id or revision not pinned (revision must be a 40-character hash)"
        return same and pinned and not errors, detail

    cl.check("rental config is the frozen, pinned config", config_matches)

    def key_present():
        return bool(os.environ.get(API_KEY_ENV, "").strip()), f"{API_KEY_ENV} present (not shown)"

    cl.check("API key in environment", key_present)

    def base_ok():
        # A rehearsal must never reach a real provider: it would rent a real GPU
        # while the job runs in a local directory.
        base = check_base(rental["api_base"], require_loopback=args.rehearsal)
        if not args.rehearsal and not base.startswith("https://"):
            return False, "real launch requires an https API base"
        return True, base

    base_passed = cl.check("API base is safe", base_ok)

    def tools():
        need = ["python3", "setsid"] + ([] if args.rehearsal else ["ssh", "rsync", "git"])
        missing = [t for t in need if shutil.which(t) is None]
        return not missing, "missing: " + ", ".join(missing) if missing else "all present"

    cl.check("local tools", tools)

    def export_dir():
        d = Path(os.path.expanduser(rental.get("export_dir", "")))
        d = (d if d.is_absolute() else freeze.REPO / d).resolve()
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write-probe"
        probe.write_text("ok")
        probe.unlink()
        free = shutil.disk_usage(d).free
        note = ""
        injected = os.environ.get(REHEARSAL_FREE_ENV)
        if args.rehearsal and injected:
            free = int(injected)
            note = f" ({REHEARSAL_FREE_ENV}, rehearsal)"
        ctx["export_dir"] = str(d)
        ok = free >= MIN_EXPORT_FREE_BYTES
        return ok, f"{d} writable, {free / 1024**3:.1f} GiB free (need 5){note}"

    cl.check("off-instance export target", export_dir)

    def watchdog_selftest():
        out = subprocess.run(
            [sys.executable, str(HERE / "watchdog.py"), "selftest"],
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        result = json.loads(out.stdout.strip().splitlines()[-1])
        ctx["selftest"] = result
        return result["passed"] and out.returncode == 0, json.dumps(result["results"])

    cl.check("watchdog self-test against mock API", watchdog_selftest)

    if args.online:

        def api_online():
            if not base_passed:
                return False, "not contacted: the API base failed its check"
            api = LambdaAPI(
                rental["api_base"], os.environ[API_KEY_ENV], auth=rental.get("api_auth", "basic")
            )
            ctx["api"] = api
            instances = api.list_instances()
            live = [i for i in instances if i.get("status") != "terminated"]
            if live and not args.allow_existing_instances:
                names = [f"{i.get('name')}:{i.get('status')}" for i in live]
                return False, f"account already has running instances: {names}"
            return True, f"key accepted, {len(live)} running instances"

        cl.check("provider API reachable, no stray instances", api_online)

        def quote_matches():
            if "api" not in ctx:
                return False, "not checked: the provider API was not reached"
            cents = ctx["api"].price_cents_per_hour(rental["instance_type"])
            quoted = budget.money(rental["quote"]["rate_usd_per_hour"])
            listed = budget.Fraction(cents, 100)
            return listed == quoted, f"listed ${float(listed):.2f}/h, quoted ${float(quoted):.2f}/h"

        cl.check("listed rate equals the quoted rate", quote_matches)

    def budget_plan():
        selftest = ctx.get("selftest", {})
        controls = {
            "watchdog_selftest_passed_unix": selftest.get("unix")
            if selftest.get("passed")
            else None,
            "watchdog_off_instance": True,
            "export_target": ctx.get("export_dir"),
            "termination_confirmation": bool(selftest.get("passed")),
            "persistent_volumes": list(rental.get("file_system_names") or []),
            "api_key_present": bool(os.environ.get(API_KEY_ENV, "").strip()),
        }
        ctx["controls"] = controls
        ledger_path = export_root(rental) / "ledger.jsonl"
        ledger = budget.ledger_unreconciled(
            ledger_path,
            now=time.time(),
            rehearsal=args.rehearsal,
            reconciled=frozenset(rental.get("prior_spend", {}).get("includes_runs", [])),
        )
        inputs = budget.inputs_from_rental(rental)
        inputs = dataclasses.replace(
            inputs,
            prior_compute_usd=inputs.prior_compute_usd + ledger["compute_usd"],
            prior_all_in_usd=inputs.prior_all_in_usd + ledger["all_in_usd"],
        )
        plan = budget.plan(inputs, budget.controls_from_json(controls))
        plan["ledger"] = {
            "path": str(ledger_path),
            "unreconciled_runs": ledger["runs"],
            "added_compute_usd": budget.cents_up(ledger["compute_usd"]),
            "added_all_in_usd": budget.cents_up(ledger["all_in_usd"]),
        }
        need = int(rental.get("min_training_minutes", 1))
        ctx["plan"] = plan
        ok = plan["minutes"]["training"] >= need
        added = ""
        if ledger["runs"]:
            added = (
                f"; prior spend raised by ${plan['ledger']['added_compute_usd']} compute / "
                f"${plan['ledger']['added_all_in_usd']} all-in for {len(ledger['runs'])} "
                "ledger run(s) not in prior_spend.includes_runs"
            )
        return ok, (
            f"{plan['max_billable_minutes']} billable min ({plan['binding_limit']}), "
            f"{plan['minutes']['training']} training min (need {need}), projected "
            f"${plan['projected_usd']['period_compute']} compute / "
            f"${plan['projected_usd']['period_all_in']} all-in this period{added}"
        )

    cl.check("budget plan inside $20 compute and $25 all-in", budget_plan)
    return finish(cl, run_dir, ctx)


def finish(cl: Checklist, run_dir: Path, ctx: dict | None = None) -> int:
    ctx = ctx or {}
    report = {"passed": cl.passed, "unix": round(time.time(), 3), "items": cl.items}
    (run_dir / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    if cl.passed:
        (run_dir / "controls.json").write_text(json.dumps(ctx["controls"], indent=2) + "\n")
        (run_dir / "plan.json").write_text(json.dumps(ctx["plan"], indent=2) + "\n")
        print("PREFLIGHT PASSED")
        return 0
    print("PREFLIGHT FAILED: do not rent", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
