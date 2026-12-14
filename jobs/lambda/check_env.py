"""Check an installed GPU environment against the hashed pins. Standard library only.

    python3 jobs/lambda/check_env.py constraints --requirements R --torch-version V
    python3 jobs/lambda/check_env.py check --freeze F --requirements R --torch-version V

`constraints` prints `name==version` for every pin in requirements-gpu.txt plus
torch, for `uv pip install --constraint` when an extra package (Unsloth) is
installed with dependency resolution: the resolver may add packages but cannot
move a pinned one. `check` compares `uv pip freeze` output with the pins after
setup and exits 1 on any difference, so a run never trains on an environment
other than the frozen one. A pin without an environment marker must be
installed at exactly its version; a pin with a marker (platform-specific) must
match when it is installed. torch must match the rental's `torch.version`
(the local build label, such as `+cu128`, is compared only when the rental
gives one).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)\s*(;[^\\]*)?")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(text: str) -> dict[str, tuple[str, bool]]:
    """{name: (version, has_marker)} from a hashed requirements file."""
    pins: dict[str, tuple[str, bool]] = {}
    for line in text.splitlines():
        m = PIN_RE.match(line)
        if m:
            pins[norm(m.group(1))] = (
                m.group(2),
                bool(m.group(3) and m.group(3).strip(";").strip()),
            )
    return pins


def parse_freeze(text: str) -> dict[str, str | None]:
    """{name: version} from `pip freeze`; None for a direct reference (`name @ url`)."""
    out: dict[str, str | None] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            name, version = line.split("==", 1)
            out[norm(name)] = version.strip()
        elif " @ " in line:
            out[norm(line.split(" @ ", 1)[0])] = None
    return out


def torch_matches(installed: str | None, pinned: str) -> bool:
    if installed is None:
        return False
    return installed == pinned if "+" in pinned else installed.split("+")[0] == pinned


def problems(freeze_text: str, requirements_text: str, torch_version: str) -> list[str]:
    pins = parse_requirements(requirements_text)
    installed = parse_freeze(freeze_text)
    out = []
    for name, (version, has_marker) in sorted(pins.items()):
        if name not in installed:
            if not has_marker:
                out.append(f"{name}: pinned {version}, not installed")
        elif installed[name] != version:
            out.append(f"{name}: pinned {version}, installed {installed[name]}")
    if not torch_matches(installed.get("torch"), torch_version):
        out.append(f"torch: pinned {torch_version}, installed {installed.get('torch')}")
    return out


def constraints(requirements_text: str, torch_version: str) -> str:
    pins = parse_requirements(requirements_text)
    lines = [f"{name}=={version}" for name, (version, _) in sorted(pins.items())]
    return "\n".join(lines + [f"torch=={torch_version}"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the GPU environment against the pins.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("constraints")
    k = sub.add_parser("check")
    k.add_argument("--freeze", required=True)
    for p in (c, k):
        p.add_argument("--requirements", required=True)
        p.add_argument("--torch-version", required=True)
    args = ap.parse_args(argv)
    req = Path(args.requirements).read_text()
    if args.cmd == "constraints":
        sys.stdout.write(constraints(req, args.torch_version))
        return 0
    found = problems(Path(args.freeze).read_text(), req, args.torch_version)
    if found:
        print("environment differs from the frozen pins:\n  " + "\n  ".join(found), file=sys.stderr)
        return 1
    print("environment matches the frozen pins")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
