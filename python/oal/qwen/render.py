"""Render one canonical local decision record as chat messages, and parse the reply.

The input is the record exactly as the engine's `to_json` writes it
(`oal_engine.BatchEnv.records_json`; field names in crates/README.md, "The
record in each codec", and crates/oal-contract/fixtures/README.md): the
decision time is `now`, the menu is `candidates`, each entry `{"id",
"action", "estimate"}` with `id` equal to its index. Every time and duration is
an integer count of microseconds without a unit suffix in the key.

The renderer is schema-aware and strict (revision `RENDER_REVISION`):

- It names every field of record schema 1. A field it does not know, or a
  missing one, raises `RenderError`, so a contract change cannot silently add
  or drop a fact from the prompt. Keys that could carry routing keys, global
  identifiers, outcomes, labels or hidden causes (`FORBIDDEN_KEYS`, and any key
  ending in `_id` or `_ids`) are never rendered; they are reported in
  `RenderedRecord.dropped` and dataset validation rejects a record that has one.
- One line per object, in a fixed order: the decision, the node itself, the job
  in hand, each attempt, each peer (by local alias `p0`..`p3`), each ground
  contact forecast, each history event, and each menu option (`option N`, N the
  menu index a reply names).
- Instants are seconds relative to `now` (negative is the past), with three
  decimals; `now` itself is seconds since the scenario epoch. Durations are
  seconds. Bytes are megabytes, byte rates megabytes per second, parts per
  million percent with two decimals, millikelvin kelvin, milliwatts watts,
  microjoules joules, work units of one reference job; each with three
  decimals. Conversions use exact integer arithmetic and round half away from
  zero, so the same record gives the same text on every platform.
- An absent optional value is `-`. A paused worker's span (`Dur::MAX`) is
  `unbounded`.

Identical facts. `facts()` returns every rendered leaf with its JSON path, in
text order, at the precision of the text; `numeric_view()` turns them into
numbers. A numerical learner that builds its input from `numeric_view()` sees
the same fields at the same precision as the language model. The engine's own
tensors (the `oal.obs/2` layout) use a different, squashed scale; a comparison
claiming identical inputs must use this view or show that the tensors carry the
same facts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

RENDER_REVISION = "oal.render/2"
RECORD_SCHEMA = 1

SYSTEM_INSTRUCTION = "Select one listed action ID. Return JSON only."

UNITS_LEGEND = (
    "Units: times in s relative to now (negative is past), now in s since epoch; "
    "sizes MB; rates MB/s; shares %; temperatures K; power W; energy J; "
    "work in reference jobs; - unknown; unbounded = worker paused."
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

DUR_MAX = 9_223_372_036_854_775_807  # Dur::MAX: an unbounded (paused) span

# Every field of record schema 1, per object, in rendering order.
FIELDS: dict[str, tuple[str, ...]] = {
    "": (
        "schema",
        "kind",
        "trigger",
        "now",
        "due",
        "own",
        "job",
        "attempts",
        "peers",
        "forecasts",
        "history",
        "candidates",
    ),
    "own": (
        "mode",
        "config_gen",
        "workers",
        "busy",
        "queue_len",
        "backlog",
        "service",
        "throttle_ppm",
        "soc_ppm",
        "reserve_ppm",
        "temp_mk",
        "hot_limit_mk",
        "storage_free",
        "terminals_free",
        "staged_results",
        "unplaced",
        "lease",
        "payload_mw",
        "radio_mw",
    ),
    "job": (
        "alias",
        "value",
        "deadline",
        "input_bytes",
        "result_bytes",
        "work",
        "held_since",
        "copies_outstanding",
    ),
    "attempts[]": ("peer", "sent", "state", "evidence_at", "query_pending"),
    "peers[]": (
        "alias",
        "link",
        "rate_out",
        "rate_in",
        "delay",
        "out_queue_bytes",
        "inflight",
        "pending",
        "pending_bytes",
        "last_heard",
        "advert",
    ),
    "peers[].advert": (
        "sampled",
        "received",
        "workers",
        "spare_slots",
        "queue",
        "reserved",
        "backlog",
        "service",
        "ground_eta",
        "ground_hops",
    ),
    "forecasts[]": ("issued", "opens", "closes", "rate"),
    "history[]": ("at", "kind", "peer", "job"),
    "candidates[]": ("id", "action", "estimate"),
    "candidates[].estimate": (
        "finish",
        "staged",
        "slack",
        "info_age",
        "energy_uj",
        "displaces_local",
    ),
}

# Rendered name and unit of each leaf, by context and key. Units:
#   at    instant, seconds relative to now     dur   duration in seconds
#   span  duration, `unbounded` at Dur::MAX    mb    bytes as MB
#   rate  bytes/s as MB/s                      pct   ppm as percent
#   k     mK as K                              w     mW as W
#   j     uJ as J                              work  reference-job micro-units
#   int   integer      bool  0/1      word  enum string      peer  alias pN      job  alias jN
LEAVES: dict[str, dict[str, tuple[str, str]]] = {
    "own": {
        "mode": ("mode", "word"),
        "config_gen": ("gen", "int"),
        "workers": ("workers", "int"),
        "busy": ("busy", "int"),
        "queue_len": ("queue", "int"),
        "backlog": ("backlog", "span"),
        "service": ("service", "span"),
        "throttle_ppm": ("throttle", "pct"),
        "soc_ppm": ("soc", "pct"),
        "reserve_ppm": ("reserve", "pct"),
        "temp_mk": ("temp", "k"),
        "hot_limit_mk": ("hot_limit", "k"),
        "storage_free": ("storage_free", "mb"),
        "terminals_free": ("terminals_free", "int"),
        "staged_results": ("staged", "int"),
        "unplaced": ("unplaced", "int"),
        "lease": ("lease", "int"),
        "payload_mw": ("payload", "w"),
        "radio_mw": ("radio", "w"),
    },
    "job": {
        "value": ("value", "int"),
        "deadline": ("deadline", "at"),
        "input_bytes": ("input", "mb"),
        "result_bytes": ("result", "mb"),
        "work": ("work", "work"),
        "held_since": ("held_since", "at"),
        "copies_outstanding": ("copies", "int"),
    },
    "attempts[]": {
        "sent": ("sent", "at"),
        "state": ("state", "word"),
        "evidence_at": ("evidence", "at"),
        "query_pending": ("query_pending", "bool"),
    },
    "peers[]": {
        "link": ("link", "word"),
        "rate_out": ("out", "rate"),
        "rate_in": ("in", "rate"),
        "delay": ("delay", "dur"),
        "out_queue_bytes": ("queued", "mb"),
        "inflight": ("inflight", "int"),
        "pending": ("pending", "int"),
        "pending_bytes": ("pending_bytes", "mb"),
        "last_heard": ("heard", "at"),
    },
    "peers[].advert": {
        "sampled": ("sampled", "at"),
        "received": ("received", "at"),
        "workers": ("workers", "int"),
        "spare_slots": ("spare", "int"),
        "queue": ("queue", "int"),
        "reserved": ("reserved", "int"),
        "backlog": ("backlog", "span"),
        "service": ("service", "span"),
        "ground_eta": ("eta", "at"),
        "ground_hops": ("hops", "int"),
    },
    "forecasts[]": {
        "issued": ("issued", "at"),
        "opens": ("opens", "at"),
        "closes": ("closes", "at"),
        "rate": ("rate", "rate"),
    },
    "history[]": {
        "at": ("at", "at"),
        "kind": ("kind", "word"),
        "peer": ("peer", "peer"),
        "job": ("job", "job"),
    },
    "candidates[].estimate": {
        "finish": ("finish", "at"),
        "staged": ("staged", "at"),
        "slack": ("slack", "dur"),
        "info_age": ("age", "dur"),
        "energy_uj": ("energy", "j"),
        "displaces_local": ("displaces", "bool"),
    },
}

# (divisor, decimal places) of each fixed-point unit
SCALES = {
    "at": (1_000_000, 3),
    "dur": (1_000_000, 3),
    "span": (1_000_000, 3),
    "mb": (1_000_000, 3),
    "rate": (1_000_000, 3),
    "pct": (10_000, 2),
    "k": (1_000, 3),
    "w": (1_000, 3),
    "j": (1_000_000, 3),
    "work": (1_000_000, 3),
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


def _fixed(value: int, divisor: int, places: int) -> str:
    """Exact fixed-point rendering of value / divisor, rounding half away from zero."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RenderError(f"expected an integer quantity, got {value!r}")
    scaled = Fraction(value) * (10**places) / divisor
    num, den = abs(scaled.numerator), scaled.denominator
    q, r = divmod(num, den)
    if 2 * r >= den:
        q += 1
    sign = "-" if scaled < 0 and q != 0 else ""
    if places == 0:
        return f"{sign}{q}"
    digits = str(q).rjust(places + 1, "0")
    return f"{sign}{digits[:-places]}.{digits[-places:]}"


def _int(v: Any, path: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise RenderError(f"{path}: expected an integer, got {v!r}")
    return v


def _alias(v: Any, path: str, prefix: str) -> str:
    if v is None:
        return "-"
    a = _int(v, path)
    if a < 0:
        raise RenderError(f"{path}: negative alias")
    return f"{prefix}{a}"


class _Renderer:
    def __init__(self, now: int):
        self.now = now
        self.facts: list[Fact] = []
        self.dropped: list[str] = []

    def leaf(self, v: Any, unit: str, path: str) -> str:
        if v is None:
            text = "-"
        elif unit == "word":
            if not isinstance(v, str) or not v or any(c.isspace() for c in v):
                raise RenderError(f"{path}: expected a word, got {v!r}")
            text = v
        elif unit == "bool":
            if not isinstance(v, bool):
                raise RenderError(f"{path}: expected a boolean, got {v!r}")
            text = "1" if v else "0"
        elif unit == "int":
            text = str(_int(v, path))
        elif unit == "peer":
            text = _alias(v, path, "p")
        elif unit == "job":
            text = _alias(v, path, "j")
        elif unit == "span" and _int(v, path) == DUR_MAX:
            text = "unbounded"
        elif unit in SCALES:
            x = _int(v, path)
            if unit == "at":
                x -= self.now
            text = _fixed(x, *SCALES[unit])
        else:  # pragma: no cover - table error
            raise RenderError(f"{path}: unknown unit {unit}")
        self.facts.append(Fact(path, text))
        return text

    def check_keys(self, obj: Any, context: str, path: str) -> dict:
        if not isinstance(obj, dict):
            raise RenderError(f"{path or '<root>'}: expected an object")
        declared = FIELDS[context]
        clean = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise RenderError(f"{path or '<root>'}: non-string key")
            if is_forbidden_key(k):
                self.dropped.append(f"{path}.{k}" if path else k)
                continue
            if k not in declared:
                raise RenderError(
                    f"{path or '<root>'}: unknown field {k!r}; renderer {RENDER_REVISION} "
                    "names every field of record schema 1"
                )
            clean[k] = v
        missing = [k for k in declared if k not in clean]
        if missing:
            raise RenderError(f"{path or '<root>'}: missing fields {missing}")
        return clean

    def fields(self, obj: dict, context: str, path: str, skip: tuple[str, ...] = ()) -> str:
        parts = []
        for k in FIELDS[context]:
            if k in skip:
                continue
            name, unit = LEAVES[context][k]
            parts.append(f"{name}={self.leaf(obj[k], unit, f'{path}.{k}')}")
        return " ".join(parts)

    def lst(self, v: Any, path: str) -> list:
        if not isinstance(v, list):
            raise RenderError(f"{path}: expected a list")
        return v

    def record(self, rec: dict) -> tuple[str, tuple[int, ...]]:
        lines = []
        kind = self.leaf(rec["kind"], "word", "kind")
        trig = self.leaf(rec["trigger"], "word", "trigger")
        now_s = _fixed(self.now, 1_000_000, 3)
        self.facts.append(Fact("now", now_s))
        due = self.leaf(rec["due"], "at", "due")
        lines.append(f"decision {kind} trigger={trig} now={now_s} due={due}")

        own = self.check_keys(rec["own"], "own", "own")
        lines.append("self " + self.fields(own, "own", "own"))

        job = self.check_keys(rec["job"], "job", "job")
        alias = _alias(job["alias"], "job.alias", "j")
        self.facts.append(Fact("job.alias", alias))
        lines.append(f"job {alias} " + self.fields(job, "job", "job", skip=("alias",)))

        for i, a in enumerate(self.lst(rec["attempts"], "attempts")):
            p = f"attempts[{i}]"
            a = self.check_keys(a, "attempts[]", p)
            at = "self" if a["peer"] is None else _alias(a["peer"], f"{p}.peer", "p")
            self.facts.append(Fact(f"{p}.peer", at))
            lines.append(f"attempt at={at} " + self.fields(a, "attempts[]", p, skip=("peer",)))

        for i, peer in enumerate(self.lst(rec["peers"], "peers")):
            p = f"peers[{i}]"
            peer = self.check_keys(peer, "peers[]", p)
            alias = _alias(peer["alias"], f"{p}.alias", "p")
            self.facts.append(Fact(f"{p}.alias", alias))
            line = f"peer {alias} " + self.fields(peer, "peers[]", p, skip=("alias", "advert"))
            adv = peer["advert"]
            if adv is None:
                self.facts.append(Fact(f"{p}.advert", "-"))
                line += " advert=-"
            else:
                adv = self.check_keys(adv, "peers[].advert", f"{p}.advert")
                line += " advert(" + self.fields(adv, "peers[].advert", f"{p}.advert") + ")"
            lines.append(line)

        for i, f in enumerate(self.lst(rec["forecasts"], "forecasts")):
            p = f"forecasts[{i}]"
            f = self.check_keys(f, "forecasts[]", p)
            lines.append("forecast " + self.fields(f, "forecasts[]", p))

        for i, h in enumerate(self.lst(rec["history"], "history")):
            p = f"history[{i}]"
            h = self.check_keys(h, "history[]", p)
            lines.append("event " + self.fields(h, "history[]", p))

        ids = []
        for i, c in enumerate(self.lst(rec["candidates"], "candidates")):
            p = f"candidates[{i}]"
            c = self.check_keys(c, "candidates[]", p)
            cid = _int(c["id"], f"{p}.id")
            ids.append(cid)
            self.facts.append(Fact(f"{p}.id", str(cid)))
            action = self.action(c["action"], f"{p}.action")
            est = self.check_keys(c["estimate"], "candidates[].estimate", f"{p}.estimate")
            lines.append(
                f"option {cid} {action} "
                + self.fields(est, "candidates[].estimate", f"{p}.estimate")
            )
        return "\n".join(lines), tuple(ids)

    def action(self, a: Any, path: str) -> str:
        """`run_local`, `defer`, `offer pN duplicate=0|1`, `query pN` or `procedure N`."""
        if isinstance(a, str):
            if a not in ("run_local", "defer"):
                raise RenderError(f"{path}: unknown action {a!r}")
            self.facts.append(Fact(path, a))
            return a
        if not isinstance(a, dict) or len(a) != 1:
            raise RenderError(f"{path}: an action is a word or a one-key object")
        ((tag, body),) = a.items()
        if tag == "offer":
            if not isinstance(body, dict) or set(body) != {"peer", "duplicate"}:
                raise RenderError(f"{path}: offer needs exactly peer and duplicate")
            peer = _alias(body["peer"], f"{path}.offer.peer", "p")
            if not isinstance(body["duplicate"], bool):
                raise RenderError(f"{path}: duplicate must be a boolean")
            dup = "1" if body["duplicate"] else "0"
            self.facts.append(Fact(path, "offer"))
            self.facts.append(Fact(f"{path}.offer.peer", peer))
            self.facts.append(Fact(f"{path}.offer.duplicate", dup))
            return f"offer {peer} duplicate={dup}"
        if tag == "query":
            if not isinstance(body, dict) or set(body) != {"peer"}:
                raise RenderError(f"{path}: query needs exactly peer")
            peer = _alias(body["peer"], f"{path}.query.peer", "p")
            self.facts.append(Fact(path, "query"))
            self.facts.append(Fact(f"{path}.query.peer", peer))
            return f"query {peer}"
        if tag == "procedure":
            n = str(_int(body, f"{path}.procedure"))
            self.facts.append(Fact(path, "procedure"))
            self.facts.append(Fact(f"{path}.procedure", n))
            return f"procedure {n}"
        raise RenderError(f"{path}: unknown action {tag!r}")


def action_type(entry: dict) -> str:
    """The action word of one menu entry: run_local, defer, offer, query or procedure."""
    a = entry.get("action")
    if isinstance(a, str):
        return a
    if isinstance(a, dict) and len(a) == 1:
        return next(iter(a))
    return "unknown"


def menu_ids(record: dict) -> tuple[int, ...]:
    menu = record.get("candidates") if isinstance(record, dict) else None
    if not isinstance(menu, list) or not menu:
        raise RenderError("record has no non-empty candidates menu")
    ids = []
    for entry in menu:
        if not isinstance(entry, dict):
            raise RenderError("candidate entry is not an object")
        mid = entry.get("id")
        if type(mid) is not int or mid < 0:
            raise RenderError(f"candidate id must be a non-negative integer, got {mid!r}")
        ids.append(mid)
    if len(set(ids)) != len(ids):
        raise RenderError("duplicate candidate ids")
    return tuple(ids)


def render_record(record: dict) -> RenderedRecord:
    if not isinstance(record, dict):
        raise RenderError("record is not a JSON object")
    ids = menu_ids(record)
    probe = _Renderer(0)
    rec = probe.check_keys(record, "", "")
    if rec["schema"] != RECORD_SCHEMA:
        raise RenderError(f"record schema must be {RECORD_SCHEMA}, got {rec['schema']!r}")
    now = _int(rec["now"], "now")
    r = _Renderer(now)
    r.dropped = probe.dropped
    text, rendered_ids = r.record(rec)
    assert rendered_ids == ids
    return RenderedRecord(text, tuple(r.facts), ids, tuple(r.dropped))


def user_message(rendered: RenderedRecord) -> str:
    ids = ",".join(str(i) for i in rendered.menu_ids)
    return f'{UNITS_LEGEND}\n{rendered.text}\nValid IDs: {ids}. Answer {{"action": <id>}}.'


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
    """Numeric leaves in text order, at rendered precision.

    Booleans are 0 or 1 already; an absent value is None; `unbounded` is +inf;
    aliases (`p2`, `j0`) are their integer; enumeration words are skipped.
    """
    out: list[tuple[str, float | None]] = []
    for f in render_record(record).facts:
        v = f.value
        if v == "-":
            out.append((f.path, None))
        elif v == "unbounded":
            out.append((f.path, float("inf")))
        elif v[:1] in ("p", "j") and v[1:].isdigit():
            out.append((f.path, float(v[1:])))
        else:
            try:
                out.append((f.path, float(v)))
            except ValueError:
                continue  # an enumeration word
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
