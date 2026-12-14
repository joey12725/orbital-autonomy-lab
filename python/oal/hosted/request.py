"""One Responses API request per virtual satellite.

Each request contains the common instructions and exactly one satellite's local record
text. No other node's record or transcript, no tools, no stored conversation and no
teacher feedback. The output is constrained by one action-ID schema shared by every
model: a menu index from 0 to 7 or -1 to abstain, evidence IDs and an optional
confidence (docs/policy-comparison.md: "a bounded choice, evidence IDs and an optional
confidence, never an unbounded command string").

The schema admits every index 0..7 so that it is identical for every request. Whether
the chosen entry is valid for this record is checked after the response, and an invalid
choice becomes an abstention logged with its own reason.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

MENU_SIZE = 8
ABSTAIN = -1

INSTRUCTIONS = (
    "You choose one action for one satellite in a simulated constellation.\n"
    "The user message is that satellite's local decision record in JSON. It holds the "
    "satellite's own clock, resources and queue, dated messages it has actually received, "
    "and a menu of candidate actions numbered from 0. It is everything this satellite "
    "knows. Other satellites' state, the ground's view and future events are not "
    "available, and information in the record may be stale.\n"
    "Pick the menu entry most likely to get the greatest value of distinct valid results "
    "to ground by their deadlines without exceeding an energy, thermal or storage limit. "
    "Only entries the record marks as valid can be chosen.\n"
    "Reply with: action, the chosen menu index, or -1 to abstain and let the satellite's "
    "local fallback decide; evidence, the record field names or message IDs the choice "
    "relies on; confidence, your probability that the choice delivers on time, or null."
)

ACTION_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "evidence", "confidence"],
    "properties": {
        "action": {
            "type": "integer",
            "enum": [ABSTAIN, *range(MENU_SIZE)],
            "description": "Menu index of the chosen candidate, or -1 to abstain.",
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Record field names or message IDs the choice relies on.",
        },
        "confidence": {
            "type": ["number", "null"],
            "description": "Probability in [0, 1] that the choice delivers on time, or null.",
        },
    },
}

SCHEMA_NAME = "oal_action"
MAX_EVIDENCE = 8


def build_request(model: str, record_text: str, *, effort: str, max_output_tokens: int) -> dict:
    """The full request body. Everything that can change a response is in here, so its
    hash identifies the response in the cache."""
    return {
        "model": model,
        "instructions": INSTRUCTIONS,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": record_text}]}],
        "reasoning": {"effort": effort},
        "max_output_tokens": max_output_tokens,
        "text": {
            "format": {
                "type": "json_schema",
                "name": SCHEMA_NAME,
                "strict": True,
                "schema": ACTION_SCHEMA,
            }
        },
        "store": False,
    }


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_hash(request: Mapping) -> str:
    """SHA-256 of the canonical JSON of the full request body."""
    return hashlib.sha256(canonical_json(request).encode("utf-8")).hexdigest()


def cache_key(request: Mapping, replicate: int = 0) -> str:
    """Cache key of one call. Replicate 0 is the request hash. A repeated call of the same
    request (to estimate hosted variability) gets its own key from the request hash and
    the replicate index. The index never enters the API body."""
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError("replicate must be a non-negative integer")
    h = request_hash(request)
    if replicate == 0:
        return h
    tagged = canonical_json({"replicate": replicate, "request_hash": h})
    return hashlib.sha256(tagged.encode("utf-8")).hexdigest()


def input_token_bound(request: Mapping) -> int:
    """An upper bound on billed input tokens: the UTF-8 byte count of the instructions,
    the record and the schema, plus a fixed allowance for message framing. A BPE token
    covers at least one byte, so tokens never exceed bytes."""
    text = (
        request["instructions"] + canonical_json(request["input"]) + canonical_json(request["text"])
    )
    return len(text.encode("utf-8")) + 256


def menu_validity(record_text: str) -> set[int] | None:
    """Valid menu indices if the record states them, else ``None`` (accept 0..7).

    Recognized forms: a top-level ``"valid"`` list of booleans (the mock environment), a
    ``"menu"`` or ``"candidates"`` list whose entries carry a boolean ``"valid"``, or a
    ``"candidates"`` list of offered entries with integer ``"id"`` menu indices (the
    contract record). The canonical record
    format is fixed by crates/oal-contract; pass a different extractor to
    :class:`~oal.hosted.client.HostedClient` if it differs.
    """
    try:
        rec = json.loads(record_text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(rec, dict):
        return None
    valid = rec.get("valid")
    if isinstance(valid, list) and all(isinstance(v, bool) for v in valid):
        return {i for i, v in enumerate(valid[:MENU_SIZE]) if v}
    for key in ("menu", "candidates"):
        menu = rec.get(key)
        if (
            isinstance(menu, list)
            and menu
            and all(isinstance(m, dict) and isinstance(m.get("valid"), bool) for m in menu)
        ):
            return {i for i, m in enumerate(menu[:MENU_SIZE]) if m["valid"]}
    # The contract record (crates/oal-contract, oal.record/1) lists only offered
    # candidates, each with its menu index in "id".
    cands = rec.get("candidates")
    if (
        isinstance(cands, list)
        and cands
        and all(isinstance(c, dict) and type(c.get("id")) is int for c in cands)
    ):
        return {c["id"] for c in cands if 0 <= c["id"] < MENU_SIZE}
    return None


@dataclass(frozen=True)
class ParsedAction:
    action: int
    reason: str
    evidence: tuple[str, ...] = ()
    confidence: float | None = None


def parse_action(
    output_text: str | None,
    record_text: str,
    validity: Callable[[str], set[int] | None] = menu_validity,
) -> ParsedAction:
    """Turn a structured output into a menu index. Anything other than a valid choice
    becomes an abstention (-1) with a reason: ``unparseable``, ``schema`` (wrong shape)
    or ``invalid_choice`` (index not valid for this record). ``abstained`` marks a
    deliberate -1 from the model."""
    if not output_text:
        return ParsedAction(ABSTAIN, "unparseable")
    try:
        obj = json.loads(output_text)
    except json.JSONDecodeError:
        return ParsedAction(ABSTAIN, "unparseable")
    if not isinstance(obj, dict):
        return ParsedAction(ABSTAIN, "schema")
    action = obj.get("action")
    if isinstance(action, bool) or not isinstance(action, int):
        return ParsedAction(ABSTAIN, "schema")
    ev = obj.get("evidence")
    evidence = tuple(str(e) for e in ev[:MAX_EVIDENCE]) if isinstance(ev, list) else ()
    conf = obj.get("confidence")
    confidence = (
        float(conf)
        if isinstance(conf, (int, float)) and not isinstance(conf, bool) and 0 <= conf <= 1
        else None
    )
    if action == ABSTAIN:
        return ParsedAction(ABSTAIN, "abstained", evidence, confidence)
    if not 0 <= action < MENU_SIZE:
        return ParsedAction(ABSTAIN, "schema", evidence, confidence)
    valid = validity(record_text)
    if valid is not None and action not in valid:
        return ParsedAction(ABSTAIN, "invalid_choice", evidence, confidence)
    return ParsedAction(action, "ok", evidence, confidence)
