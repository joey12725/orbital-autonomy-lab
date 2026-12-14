"""Render one canonical local decision record as chat messages, and parse the reply.

The renderer walks the record JSON generically. It does not depend on the full
record schema, which is still being finalized in `crates/oal-contract`. Its only
structural requirements are a `menu` list whose entries carry unique integer
`id` values and, for relative times, an integer `now_us`.

Rules, applied at every depth:

- Keys that could carry routing keys, global identifiers, outcomes, labels or
  hidden causes are never rendered (`FORBIDDEN_KEYS`, and any key ending in
  `_id` or `_ids`). They are reported in `RenderedRecord.dropped`; dataset
  validation rejects a record that contains one.
- Keys are emitted in a declared order per object context (`KEY_ORDER`).
  Unknown keys follow the declared ones in sorted order, so an added field
  changes the text only by its own appearance.
- Integer quantities with a unit suffix are converted with integer arithmetic
  to a fixed number of decimals (`UNIT_RULES`). Absolute times become seconds
  relative to `now_us` (negative is the past). `now_us` itself is rendered as
  seconds since the scenario epoch. The same record always yields the same
  text on every platform.

Identical facts. `facts()` returns every rendered leaf in text order with the
same value and precision as the text. A numerical learner that builds its
tensor row from `numeric_view()` sees the same fields at the same precision as
the language model, which is what the policy comparison requires. The engine's
own tensors (the `oal.obs/2` layout) are scaled differently; a comparison that claims
identical inputs must use this view or show that the engine tensors carry the
same fields.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

SYSTEM_INSTRUCTION = "Select one listed action ID. Return JSON only."

UNITS_LEGEND = (
    "Units: *_s seconds, times relative to now (negative is past), now_s since scenario epoch; "
    "*_pct percent; *_k kelvin; *_mb megabytes; *_mbps megabits per second; "
    "value in job value units."
)

RESPONSE_TEMPLATE = '{{"action": {id}}}'

# Never rendered. Routing keys travel beside the record; outcomes, labels and
# hidden causes belong to the scoring log.
FORBIDDEN_KEYS = frozenset(
    {
        "keys",
        "key",
        "routing",
        "decision_key",
        "episode",
        "node",
        "asset",
        "parent",
        "seed",
        "seq",
        "sequence",
        "global",
        "outcome",
        "outcomes",
        "label",
        "labels",
        "target",
        "teacher",
        "weight",
        "reward",
        "return",
        "score",
        "truth",
        "private",
        "hidden",
        "cause",
        "fault_label",
        "split",
    }
)

# Metadata that is not a fact about the decision.
METADATA_KEYS = frozenset({"schema"})

# (suffix, replacement suffix, divisor, decimal places)
UNIT_RULES: tuple[tuple[str, str, int, int], ...] = (
    ("_us", "_s", 1_000_000, 1),
    ("_ppm", "_pct", 10_000, 1),
    ("_mk", "_k", 1_000, 1),
    ("_bps", "_mbps", 1_000_000, 2),
    ("_bytes", "_mb", 1_000_000, 3),
    ("_milli", "", 1_000, 3),
)
EXACT_UNIT_KEYS: dict[str, tuple[str, int, int]] = {"bytes": ("mb", 1_000_000, 3)}

# Microsecond fields that are instants rather than durations. They are rendered
# relative to `now_us`. Classified from the provisional record; any other `_us`
# field is treated as a duration. Recheck against crates/oal-contract.
ABSOLUTE_TIME_KEYS = frozenset(
    {
        "due_us",
        "deadline_us",
        "sent_us",
        "evidence_us",
        "heard_us",
        "sampled_us",
        "received_us",
        "open_us",
        "close_us",
        "at_us",
        "staged_us",
    }
)

# Declared key order per object context. A context is the path of object keys
# with list elements written as `[]`.
KEY_ORDER: dict[str, tuple[str, ...]] = {
    "": (
        "kind",
        "trigger",
        "now_us",
        "due_us",
        "own",
        "job",
        "attempts",
        "peers",
        "contacts",
        "history",
        "menu",
    ),
    "own": (
        "mode",
        "generation",
        "workers",
        "busy",
        "queue",
        "backlog_us",
        "service_us",
        "throttle_ppm",
        "soc_ppm",
        "reserve_ppm",
        "temp_mk",
        "hot_mk",
        "terminals_free",
        "staged",
    ),
    "job": (
        "alias",
        "value_milli",
        "deadline_us",
        "input_bytes",
        "result_bytes",
        "work_us",
        "held_us",
        "copies",
    ),
    "attempts[]": ("peer", "sent_us", "state", "evidence_us"),
    "peers[]": ("alias", "link", "rate_bps", "heard_us", "advert"),
    "peers[].advert": (
        "sampled_us",
        "received_us",
        "spare",
        "queue",
        "backlog_us",
        "service_us",
        "ground_eta_us",
    ),
    "contacts[]": ("via", "open_us", "close_us", "bytes", "sampled_us"),
    "history[]": ("at_us", "kind", "peer", "job"),
    "menu[]": ("id", "action", "peer", "dup", "est"),
    "menu[].est": ("staged_us", "slack_us"),
}


class RenderError(ValueError):
    """The record cannot be rendered deterministically."""


@dataclass(frozen=True)
class Fact:
    path: str
    value: str  # exactly as it appears in the rendered text


@dataclass(frozen=True)
class RenderedRecord:
    text: str
    facts: tuple[Fact, ...]
    menu_ids: tuple[int, ...]
    dropped: tuple[str, ...]


def is_forbidden_key(key: str) -> bool:
    return key in FORBIDDEN_KEYS or key.endswith(("_id", "_ids"))


def _fixed(value: float, divisor: int, places: int) -> str:
    """Exact fixed-point rendering of value / divisor, rounding half away from zero."""
    if isinstance(value, bool):
        raise RenderError("boolean where a quantity was expected")
    frac = Fraction(value) if isinstance(value, int) else Fraction(repr(float(value)))
    scaled = frac * (10**places) / divisor
    num, den = abs(scaled.numerator), scaled.denominator
    q, r = divmod(num, den)
    if 2 * r >= den:
        q += 1
    sign = "-" if scaled < 0 and q != 0 else ""
    if places == 0:
        return f"{sign}{q}"
    digits = str(q).rjust(places + 1, "0")
    return f"{sign}{digits[:-places]}.{digits[-places:]}"


def _plain_number(value: float) -> str:
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise RenderError("non-finite number in record")
    return repr(float(value))


def rename_key(key: str) -> str:
    """Rendered name of a quantity key: the unit suffix is replaced."""
    if key in EXACT_UNIT_KEYS:
        return EXACT_UNIT_KEYS[key][0]
    for suffix, repl, _, _ in UNIT_RULES:
        if key.endswith(suffix) and len(key) > len(suffix):
            return key[: -len(suffix)] + repl
    return key


def _convert(key: str, value: float, now_us: int | None) -> str:
    """Render a numeric leaf stored under the original `key`."""
    if key in EXACT_UNIT_KEYS:
        _, div, places = EXACT_UNIT_KEYS[key]
        return _fixed(value, div, places)
    for suffix, _, div, places in UNIT_RULES:
        if key.endswith(suffix) and len(key) > len(suffix):
            if suffix == "_us" and key in ABSOLUTE_TIME_KEYS and now_us is not None:
                value = value - now_us
            return _fixed(value, div, places)
    return _plain_number(value)


def _ordered_keys(obj: dict, context: str) -> list[str]:
    declared = KEY_ORDER.get(context, ())
    first = [k for k in declared if k in obj]
    rest = sorted(k for k in obj if k not in declared)
    return first + rest


class _Renderer:
    def __init__(self, now_us: int | None):
        self.now_us = now_us
        self.facts: list[Fact] = []
        self.dropped: list[str] = []

    def value(self, v: Any, key: str, path: str, context: str) -> str:
        """Render a value stored under the original `key` at rendered `path`."""
        if isinstance(v, dict):
            return self.obj(v, path, context)
        if isinstance(v, list):
            parts = [
                self.value(item, key, f"{path}[{i}]", f"{context}[]") for i, item in enumerate(v)
            ]
            return "[" + ",".join(parts) + "]"
        if isinstance(v, bool):
            text = "true" if v else "false"
        elif v is None:
            text = "null"
        elif isinstance(v, (int, float)):
            text = _convert(key, v, self.now_us)
        elif isinstance(v, str):
            text = json.dumps(v, ensure_ascii=False)
        else:
            raise RenderError(f"unsupported value at {path}: {type(v).__name__}")
        self.facts.append(Fact(path, text))
        return text

    def obj(self, obj: dict, path: str, context: str) -> str:
        parts: list[str] = []
        seen: set[str] = set()
        for key in _ordered_keys(obj, context):
            if not isinstance(key, str):
                raise RenderError(f"non-string key at {path}")
            if is_forbidden_key(key):
                self.dropped.append(f"{path}.{key}" if path else key)
                continue
            if key in METADATA_KEYS and not path:
                continue
            value = obj[key]
            new_key = key if isinstance(value, dict) else rename_key(key)
            if new_key in seen:
                raise RenderError(f"rendered key collision at {path or '<root>'}: {new_key}")
            seen.add(new_key)
            child = f"{path}.{new_key}" if path else new_key
            child_ctx = f"{context}.{key}" if context else key
            parts.append(json.dumps(new_key) + ":" + self.value(value, key, child, child_ctx))
        return "{" + ",".join(parts) + "}"


def menu_ids(record: dict) -> tuple[int, ...]:
    menu = record.get("menu")
    if not isinstance(menu, list) or not menu:
        raise RenderError("record has no non-empty menu")
    ids = []
    for entry in menu:
        if not isinstance(entry, dict):
            raise RenderError("menu entry is not an object")
        mid = entry.get("id")
        if type(mid) is not int or mid < 0:
            raise RenderError(f"menu id must be a non-negative integer, got {mid!r}")
        ids.append(mid)
    if len(set(ids)) != len(ids):
        raise RenderError("duplicate menu ids")
    return tuple(ids)


def render_record(record: dict) -> RenderedRecord:
    if not isinstance(record, dict):
        raise RenderError("record is not a JSON object")
    ids = menu_ids(record)
    now = record.get("now_us")
    now_us = now if type(now) is int else None
    r = _Renderer(now_us)
    text = r.obj(record, "", "")
    return RenderedRecord(text, tuple(r.facts), ids, tuple(r.dropped))


def user_message(rendered: RenderedRecord) -> str:
    ids = ",".join(str(i) for i in rendered.menu_ids)
    return f'{UNITS_LEGEND}\nRecord: {rendered.text}\nValid IDs: {ids}. Answer {{"action": <id>}}.'


def messages_for(record: dict) -> list[dict[str, str]]:
    """Chat messages for one decision. The assistant turn is not included."""
    rendered = render_record(record)
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_message(rendered)},
    ]


def response_text(action_id: int) -> str:
    if type(action_id) is not int:
        raise RenderError("action id must be an integer")
    return RESPONSE_TEMPLATE.format(id=action_id)


def facts(record: dict) -> tuple[Fact, ...]:
    return render_record(record).facts


def numeric_view(record: dict) -> list[tuple[str, float | None]]:
    """Numeric leaves in text order, at rendered precision. Booleans map to 0 or 1."""
    out: list[tuple[str, float | None]] = []
    for f in render_record(record).facts:
        if f.value == "null":
            out.append((f.path, None))
        elif f.value in ("true", "false"):
            out.append((f.path, 1.0 if f.value == "true" else 0.0))
        elif not f.value.startswith('"'):
            out.append((f.path, float(f.value)))
    return out


# --- strict output parser -------------------------------------------------

OK = "ok"
INVALID_JSON = "invalid_json"
INVALID_SHAPE = "invalid_shape"
INVALID_ID = "invalid_id"


@dataclass(frozen=True)
class ParsedAction:
    status: str
    action: int | None
    detail: str = ""

    @property
    def valid(self) -> bool:
        return self.status == OK


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite constant {name}")


def parse_action(text: str, valid_ids: tuple[int, ...] | list[int]) -> ParsedAction:
    """Parse a model reply. Only a JSON object {"action": <listed id>} is valid.

    Surrounding whitespace is ignored. Anything else (prose, code fences, extra
    keys, a string or float id, an id not on the menu) is invalid and is
    counted separately from a wrong but valid choice.
    """
    stripped = text.strip()
    try:
        obj = json.loads(
            stripped, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError) as exc:
        return ParsedAction(INVALID_JSON, None, str(exc)[:80])
    if not isinstance(obj, dict) or set(obj) != {"action"}:
        return ParsedAction(INVALID_SHAPE, None, "expected exactly one key: action")
    value = obj["action"]
    if type(value) is not int:
        return ParsedAction(INVALID_SHAPE, None, "action must be an integer")
    if value not in set(valid_ids):
        return ParsedAction(INVALID_ID, None, f"{value} is not a listed id")
    return ParsedAction(OK, value)
