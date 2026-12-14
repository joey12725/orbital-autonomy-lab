"""Transports: how a request reaches a model.

A transport takes a request body and a timeout and returns a normalized response
mapping (see :func:`normalize_response`). :class:`MockTransport` is deterministic and
used by every test. :class:`OpenAITransport` calls the network and can only be created
with ``live=True`` and an API key in the environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Mapping
from typing import Protocol

from .request import ABSTAIN, MENU_SIZE, canonical_json, menu_validity, request_hash


class TransportError(Exception):
    """A request failed."""

    def __init__(self, message: str, *, billed_unknown: bool = False) -> None:
        super().__init__(message)
        # True when the request may have reached the model and been billed (a timeout or
        # a dropped connection). The spend ledger then charges the worst case.
        self.billed_unknown = billed_unknown


class TransientTransportError(TransportError):
    """Worth retrying: timeout, rate limit, connection or server error."""


class PermanentTransportError(TransportError):
    """Not worth retrying this request: for example a bad request."""


class FatalTransportError(PermanentTransportError):
    """No request in the run can succeed: authentication, permission or unknown model.

    The client releases the attempt and re-raises, so the run stops instead of turning
    every later decision into a fallback abstention."""


# Where responses come from. Cache entries are kept apart by source, so a mock answer
# is never served as a model's answer.
LIVE = "live"
MOCK = "mock"
SOURCES = (LIVE, MOCK)


class Transport(Protocol):
    kind: str  # LIVE or MOCK

    def send(self, request: Mapping, timeout_s: float) -> dict: ...


def normalize_response(raw: Mapping) -> dict:
    """Reduce a Responses API object (as a dict) to the fields the harness uses.

    ``output_text`` concatenates the ``output_text`` parts of message items; ``refusal``
    holds any refusal text. ``model`` is the resolved model revision the API reports.
    """
    texts: list[str] = []
    refusals: list[str] = []
    for item in raw.get("output") or []:
        if item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if part.get("type") == "output_text":
                texts.append(part.get("text") or "")
            elif part.get("type") == "refusal":
                refusals.append(part.get("refusal") or "")
    incomplete = raw.get("incomplete_details") or {}
    return {
        "id": raw.get("id"),
        "model": raw.get("model"),
        "status": raw.get("status"),
        "incomplete_reason": incomplete.get("reason"),
        "output_text": "".join(texts) if texts else None,
        "refusal": "".join(refusals) if refusals else None,
        "usage": dict(raw.get("usage") or {}),
    }


def _record_text(request: Mapping) -> str:
    return request["input"][0]["content"][0]["text"]


def default_mock_policy(record_text: str, model: str, effort: str) -> int:
    """Deterministic stand-in for a model: a hash of the inputs picks a valid entry."""
    valid = menu_validity(record_text)
    options = sorted(valid) if valid is not None else list(range(MENU_SIZE))
    if not options:
        return ABSTAIN
    h = hashlib.sha256(f"{model}|{effort}|{record_text}".encode()).digest()
    return options[h[0] % len(options)]


class MockTransport:
    """Deterministic transport for tests and dry runs. Never touches the network.

    ``choose(record_text, model, effort) -> int`` picks the action. Usage is derived
    from the request size so cost accounting can be exercised. ``failures`` maps a
    request hash to a list of exceptions to raise on successive attempts, so failure
    injection does not depend on call order. Responses are synthetic, so ``kind`` is
    ``"mock"``: they are cached apart from live responses and labeled illustrative. ``output_override`` maps a request hash to a
    raw output text (for malformed outputs). ``status_override`` maps a request hash to
    ``"incomplete"`` to simulate hitting the output ceiling.
    """

    def __init__(
        self,
        choose: Callable[[str, str, str], int] = default_mock_policy,
        *,
        failures: Mapping[str, list[Exception]] | None = None,
        output_override: Mapping[str, str] | None = None,
        status_override: Mapping[str, str] | None = None,
        reasoning_tokens: Mapping[str, int] | None = None,
        revision_suffix: str = "-mock",
    ) -> None:
        self.kind = MOCK
        self.choose = choose
        self.failures = {k: list(v) for k, v in (failures or {}).items()}
        self.output_override = dict(output_override or {})
        self.status_override = dict(status_override or {})
        self.reasoning_tokens = dict(reasoning_tokens or {"low": 64, "medium": 256})
        self.revision_suffix = revision_suffix
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def send(self, request: Mapping, timeout_s: float) -> dict:
        h = request_hash(request)
        with self._lock:
            self.calls.append(h)
            pending = self.failures.get(h)
            if pending:
                raise pending.pop(0)
        record = _record_text(request)
        model = request["model"]
        effort = request["reasoning"]["effort"]
        if h in self.output_override:
            text = self.output_override[h]
        else:
            action = self.choose(record, model, effort)
            text = json.dumps({"action": action, "evidence": ["menu"], "confidence": None})
        status = self.status_override.get(h, "completed")
        input_tokens = (len(request["instructions"]) + len(canonical_json(request["input"]))) // 4
        reasoning = self.reasoning_tokens.get(effort, 64)
        output_tokens = reasoning + len(text) // 4
        if status == "incomplete":
            output_tokens = int(request["max_output_tokens"])
        raw = {
            "id": "resp_mock_" + h[:16],
            "model": model + self.revision_suffix,
            "status": status,
            "incomplete_details": {"reason": "max_output_tokens"}
            if status == "incomplete"
            else None,
            "output": []
            if status == "incomplete"
            else [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": output_tokens,
                "output_tokens_details": {"reasoning_tokens": reasoning},
                "total_tokens": input_tokens + output_tokens,
            },
        }
        return normalize_response(raw)


class OpenAITransport:
    """The OpenAI Responses API. Created only for an explicitly requested live run.

    The API key is read from the environment variable ``api_key_env`` and nowhere else.
    The SDK's own retries are disabled; the harness retries so every attempt is counted.
    ``client`` lets tests inject a stand-in without network access. Authentication,
    permission and not-found errors raise :class:`FatalTransportError`.
    """

    kind = LIVE

    def __init__(
        self,
        *,
        live: bool,
        api_key_env: str = "OPENAI_API_KEY",
        client: object | None = None,
    ) -> None:
        if not live:
            raise RuntimeError(
                "OpenAITransport needs live=True; tests and replays must not use the network"
            )
        if client is None:
            key = os.environ.get(api_key_env)
            if not key:
                raise RuntimeError(
                    f"{api_key_env} is not set; a live run reads the key only from the environment"
                )
            import openai

            client = openai.OpenAI(api_key=key, max_retries=0)
        self._client = client

    def send(self, request: Mapping, timeout_s: float) -> dict:
        import openai

        try:
            response = self._client.responses.create(**request, timeout=timeout_s)
        except openai.APITimeoutError as exc:
            raise TransientTransportError(f"timeout: {exc}", billed_unknown=True) from exc
        except openai.APIConnectionError as exc:
            raise TransientTransportError(f"connection: {exc}", billed_unknown=True) from exc
        except openai.RateLimitError as exc:
            raise TransientTransportError(f"rate limited: {exc}") from exc
        except openai.InternalServerError as exc:
            raise TransientTransportError(f"server error: {exc}", billed_unknown=True) from exc
        except (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.NotFoundError,
        ) as exc:
            raise FatalTransportError(f"status {exc.status_code}: {exc}") from exc
        except openai.APIStatusError as exc:
            raise PermanentTransportError(f"status {exc.status_code}: {exc}") from exc
        raw = response.model_dump() if hasattr(response, "model_dump") else dict(response)
        return normalize_response(raw)
