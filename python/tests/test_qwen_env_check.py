"""jobs/lambda/check_env.py: the installed GPU environment must match the frozen pins."""

from __future__ import annotations

from qwen_helpers import LAMBDA_DIR, lambda_module

check_env = lambda_module("check_env")
REQ = (LAMBDA_DIR / "requirements-gpu.txt").read_text()


def freeze_of_pins(torch: str = "2.9.1+cu128") -> list[str]:
    pins = check_env.parse_requirements(REQ)
    lines = [f"{n}=={v}" for n, (v, marker) in sorted(pins.items()) if not marker]
    return lines + [f"torch=={torch}", "unsloth==2099.1.1"]


def test_exact_pins_pass_and_extra_packages_are_allowed():
    pins = check_env.parse_requirements(REQ)
    assert pins["transformers"][0] == "5.27.1" and pins["peft"][0] == "0.22.0"
    assert pins["colorama"][1] is True  # win32-only pin: checked only when installed
    assert check_env.problems("\n".join(freeze_of_pins()), REQ, "2.9.1") == []
    assert check_env.problems("\n".join(freeze_of_pins()), REQ, "2.9.1+cu128") == []


def test_moved_missing_or_wrong_torch_pins_are_reported():
    lines = [ln.replace("transformers==5.27.1", "transformers==5.30.0") for ln in freeze_of_pins()]
    lines = [ln for ln in lines if not ln.startswith("peft==")]
    found = check_env.problems("\n".join(lines), REQ, "2.9.0")
    assert any(p.startswith("transformers: pinned 5.27.1, installed 5.30.0") for p in found)
    assert any(p.startswith("peft: pinned 0.22.0, not installed") for p in found)
    assert any(p.startswith("torch:") for p in found)
    assert check_env.problems("\n".join(freeze_of_pins()), REQ, "2.9.1+cu126") != []


def test_constraints_hold_every_pin_and_torch():
    text = check_env.constraints(REQ, "2.9.1")
    assert "transformers==5.27.1" in text.splitlines()
    assert text.splitlines()[-1] == "torch==2.9.1"
    assert "--hash" not in text
