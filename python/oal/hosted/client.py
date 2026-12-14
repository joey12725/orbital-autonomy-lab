"""One hosted model answering one satellite's record at a time.

:class:`HostedClient` builds the request, consults the recorded-response cache, enforces
the spend cap, retries transient failures with capped exponential backoff, parses the
structured output and logs the result. :class:`HostedRunLog` keeps full hosted responses
in a private log and writes a public summary with counts, usage and cost only.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .budget import SpendLedger
from .cache import CacheMiss, ResponseCache
from .config import HostedConfig, Usage
from .request import (
    ABSTAIN,
    build_request,
    cache_key,
    contract_record_text,
    input_token_bound,
    is_contract_record,
    menu_validity,
    parse_action,
    request_hash,
)
from .transport import (
    LIVE,
    MOCK,
    SOURCES,
    FatalTransportError,
    PermanentTransportError,
    TransientTransportError,
    Transport,
)

# Reason of a decision whose request was abandoned by an exception that stopped the run
# (spend cap on a retry, fatal transport error, unexpected error). It is logged so its
# cost reaches the summary, and it never reaches the evaluation loop.
ABORTED = "aborted"
TRANSPORT_FAILURE = "transport_failure"

EVIDENCE = {
    LIVE: "measured usage and latency of hosted API calls; costs computed from the rates "
    "dated {rates}",
    MOCK: "illustrative: mock transport, a deterministic stand-in for a hosted model; "
    "usage, latency and costs are synthetic and were not measured",
}


@dataclass(frozen=True)
class Decision:
    """The outcome of one request. ``action`` is a menu index or -1."""

    model: str
    effort: str
    request_hash: str
    action: int
    reason: str
    cached: bool
    attempts: int
    latency_s: float | None
    usage: Usage
    cost_usd: float
    recorded_cost_usd: float
    response_id: str | None = None
    revision: str | None = None
    evidence: tuple[str, ...] = ()
    confidence: float | None = None
    errors: tuple[str, ...] = field(default=())
    source: str = LIVE
    replicate: int = 0


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class HostedRunLog:
    """Private response log plus public counters.

    The private log is JSONL under ``private_dir`` and holds record text and full
    responses. The public summary holds no record or response text.
    """

    def __init__(self, private_dir: str | Path | None, run_date: str | None = None) -> None:
        self.private_dir = Path(private_dir).resolve() if private_dir is not None else None
        self.run_date = run_date or _utc_now()
        self.decisions: list[Decision] = []
        self._lock = threading.Lock()
        if self.private_dir is not None:
            self.private_dir.mkdir(parents=True, exist_ok=True)

    @property
    def private_log(self) -> Path | None:
        return None if self.private_dir is None else self.private_dir / "hosted-responses.jsonl"

    def record(self, decision: Decision, record_text: str, response: dict | None) -> None:
        with self._lock:
            self.decisions.append(decision)
            if self.private_log is None:
                return
            line = {
                "run_date": self.run_date,
                "model": decision.model,
                "effort": decision.effort,
                "request_hash": decision.request_hash,
                "replicate": decision.replicate,
                "source": decision.source,
                "record_text": record_text,
                "response": response,
                "action": decision.action,
                "reason": decision.reason,
                "cached": decision.cached,
                "attempts": decision.attempts,
                "latency_s": decision.latency_s,
                "usage": decision.usage.as_dict(),
                "cost_usd": decision.cost_usd,
                "errors": list(decision.errors),
            }
            with self.private_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, sort_keys=True) + "\n")

    def public_summary(self, config: HostedConfig, ledger: SpendLedger) -> dict:
        sources = sorted({d.source for d in self.decisions}) or [LIVE]
        evidence = "; ".join(
            (f"{s} decisions: " if len(sources) > 1 else "")
            + EVIDENCE[s].format(rates=config.rates_as_of)
            for s in sources
        )
        out: dict = {
            "schema": "oal.hosted-summary/1",
            "evidence": evidence,
            "sources": sources,
            "run_date": self.run_date,
            "rates_as_of": config.rates_as_of,
            "spend_cap_usd": ledger.cap_usd,
            "spent_usd": round(ledger.spent_usd, 6),
            "uncertain_spend_usd": round(ledger.uncertain_usd, 6),
            "bound_overruns": ledger.bound_overruns,
            "models": {},
        }
        by_model: dict[tuple[str, str, str], list[Decision]] = {}
        for d in self.decisions:
            by_model.setdefault((d.model, d.effort, d.source), []).append(d)
        for (model, effort, source), ds in sorted(by_model.items()):
            live = [d for d in ds if not d.cached and d.latency_s is not None]
            lat = np.array([d.latency_s for d in live]) if live else np.array([])
            usage = Counter()
            for d in ds:
                usage.update(d.usage.as_dict())
            name = f"{model}@{effort}" + ("" if source == LIVE else f" ({source})")
            out["models"][name] = {
                "model": model,
                "source": source,
                "evidence": EVIDENCE[source].format(rates=config.rates_as_of),
                "display_name": config.models[model].display_name
                if model in config.models
                else model,
                "effort": effort,
                "max_output_tokens": config.max_output_tokens,
                "timeout_s": config.timeout_s,
                "max_retries": config.max_retries,
                "decisions": len(ds),
                "cache_hits": sum(d.cached for d in ds),
                "live_requests": len(ds) - sum(d.cached for d in ds),
                "attempts": sum(d.attempts for d in ds),
                "replicates": sorted({d.replicate for d in ds}),
                "reasons": dict(sorted(Counter(d.reason for d in ds).items())),
                "revisions": sorted({d.revision for d in ds if d.revision}),
                "usage": dict(sorted(usage.items())),
                "cost_charged_usd": round(sum(d.cost_usd for d in ds), 6),
                "cost_recorded_usd": round(sum(d.recorded_cost_usd for d in ds), 6),
                "latency_p50_s": float(np.quantile(lat, 0.5)) if len(lat) else None,
                "latency_p99_s": float(np.quantile(lat, 0.99)) if len(lat) else None,
            }
        return out

    def write_public_summary(
        self, path: str | Path, config: HostedConfig, ledger: SpendLedger
    ) -> Path:
        p = Path(path).resolve()
        if self.private_dir is not None and (
            p == self.private_dir or self.private_dir in p.parents
        ):
            raise ValueError("the public summary must be written outside the private log directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.public_summary(config, ledger), indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return p


class HostedClient:
    """Decisions from one hosted model at one effort level.

    ``transport=None`` means replay only: every request must be in ``cache`` under
    ``source`` (``"live"`` unless given), or :class:`~oal.hosted.cache.CacheMiss` is
    raised. With a transport the source is the transport's ``kind``, so mock and live
    responses never share cache entries.

    A request that still fails after its retries, or fails permanently, becomes an
    abstention with reason ``transport_failure``. The failure is recorded in the cache
    only so that a replay reproduces it: a client with a transport ignores a recorded
    failure and sends the request again, replacing the entry if it succeeds.
    :class:`~oal.hosted.transport.FatalTransportError` (bad key, no permission, unknown
    model) and :class:`~oal.hosted.budget.SpendCapExceeded` propagate and stop the run.
    Any exception that escapes a send charges that attempt at the worst case, because
    the request may have been billed.

    ``replicate`` repeats a request under a separate cache key, to estimate hosted
    variability; the index is not sent to the API.
    """

    def __init__(
        self,
        model: str,
        *,
        config: HostedConfig,
        ledger: SpendLedger,
        transport: Transport | None = None,
        cache: ResponseCache | None = None,
        log: HostedRunLog | None = None,
        effort: str | None = None,
        validity: Callable[[str], set[int] | None] = menu_validity,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], str] = _utc_now,
        replicate: int = 0,
        source: str | None = None,
    ) -> None:
        config.rate(model)  # unknown models fail here, before any spend
        self.model = model
        self.config = config
        self.effort = effort or config.default_effort
        if self.effort not in config.allowed_efforts:
            raise ValueError(f"effort {self.effort!r} not in {config.allowed_efforts}")
        if transport is None and cache is None:
            raise ValueError("need a transport, a cache to replay from, or both")
        if transport is not None:
            kind = getattr(transport, "kind", None)
            if kind not in SOURCES:
                raise ValueError(f"transport must declare kind as one of {SOURCES}, got {kind!r}")
            if source is not None and source != kind:
                raise ValueError(f"source {source!r} does not match the {kind} transport")
            source = kind
        self.source = source or LIVE
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
            raise ValueError("replicate must be a non-negative integer")
        self.replicate = replicate
        self.ledger = ledger
        self.transport = transport
        self.cache = cache
        self.log = log
        self.validity = validity
        self.sleep = sleep
        self.clock = clock
        self.now = now

    def request_for(self, record_text: str) -> dict:
        """The request for one record. Anything claiming to be an engine record is checked
        first (`contract_record_text`): the engine's field names, and no routing key, asset
        ID or seed anywhere in it."""
        try:
            parsed = json.loads(record_text)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if is_contract_record(parsed):
            record_text = contract_record_text(record_text)
        return build_request(
            self.model,
            record_text,
            effort=self.effort,
            max_output_tokens=self.config.max_output_tokens,
        )

    def worst_case_usd(self, request: dict) -> float:
        rate = self.config.rate(self.model)
        return (
            input_token_bound(request) * rate.input_per_million
            + request["max_output_tokens"] * rate.output_per_million
        ) / 1e6

    def decide(self, record_text: str) -> Decision:
        request = self.request_for(record_text)
        h = request_hash(request)
        key = cache_key(request, self.replicate)
        if self.cache is not None:
            entry = self.cache.get(self.source, self.model, key)
            # A recorded failure is replayed only when there is no transport to ask again.
            if entry is not None and (entry.get("response") is not None or self.transport is None):
                return self._finish(record_text, h, entry, cached=True)
        if self.transport is None:
            raise CacheMiss(
                f"{self.model} {key}: no {self.source} recording and no transport (replay only)"
            )
        entry = self._call(request, h, key, record_text)
        if self.cache is not None:
            self.cache.put(entry)
        return self._finish(record_text, h, entry, cached=False)

    def _call(self, request: dict, h: str, key: str, record_text: str) -> dict:
        state: dict = {"attempts": 0, "cost": 0.0, "errors": []}
        try:
            response, latency = self._attempt_all(request, state)
        except BaseException as exc:
            # The run stops here. Log what this request already cost, so the summary's
            # per-model cost matches the ledger, then let the exception through.
            if state["attempts"] and self.log is not None:
                state["errors"].append(f"aborted: {type(exc).__name__}: {exc}")
                self.log.record(self._aborted(h, state), record_text, None)
            raise
        return {
            "source": self.source,
            "model": self.model,
            "key": key,
            "request_hash": h,
            "replicate": self.replicate,
            "request": request,
            "response": response,
            "attempts": state["attempts"],
            "latency_s": latency,
            "cost_usd": state["cost"],
            "errors": state["errors"],
            "recorded_at": self.now(),
        }

    def _attempt_all(self, request: dict, state: dict) -> tuple[dict | None, float | None]:
        cfg = self.config
        worst = self.worst_case_usd(request)
        errors: list[str] = state["errors"]
        for attempt in range(cfg.max_retries + 1):
            reservation = self.ledger.reserve(worst)
            state["attempts"] += 1
            t0 = self.clock()
            try:
                response = self.transport.send(request, cfg.timeout_s)
            except FatalTransportError as exc:
                state["cost"] += self._charge_failure(reservation, exc)
                errors.append(f"fatal: {exc}")
                raise
            except TransientTransportError as exc:
                state["cost"] += self._charge_failure(reservation, exc)
                errors.append(f"transient: {exc}")
                if attempt < cfg.max_retries:
                    self.sleep(min(cfg.backoff_cap_s, cfg.backoff_base_s * 2**attempt))
                continue
            except PermanentTransportError as exc:
                state["cost"] += self._charge_failure(reservation, exc)
                errors.append(f"permanent: {exc}")
                return None, None
            except BaseException:
                # Not a classified transport error (an SDK validation error, an
                # interrupt, a bug): the request may have reached the API and been
                # billed, so charge the worst case rather than leak the reservation.
                state["cost"] += self.ledger.charge_uncertain(reservation)
                raise
            latency = self.clock() - t0
            usage = Usage.from_api(response.get("usage"))
            state["cost"] += self.ledger.settle(reservation, cfg.cost_usd(self.model, usage))
            return response, latency
        return None, None

    def _charge_failure(self, reservation, exc: Exception) -> float:
        if getattr(exc, "billed_unknown", False):
            return self.ledger.charge_uncertain(reservation)
        self.ledger.release(reservation)
        return 0.0

    def _aborted(self, h: str, state: dict) -> Decision:
        return Decision(
            model=self.model,
            effort=self.effort,
            request_hash=h,
            action=ABSTAIN,
            reason=ABORTED,
            cached=False,
            attempts=state["attempts"],
            latency_s=None,
            usage=Usage(),
            cost_usd=state["cost"],
            recorded_cost_usd=state["cost"],
            errors=tuple(state["errors"]),
            source=self.source,
            replicate=self.replicate,
        )

    def _finish(self, record_text: str, h: str, entry: dict, *, cached: bool) -> Decision:
        response = entry.get("response")
        if response is None:
            action, reason, evidence, confidence = ABSTAIN, TRANSPORT_FAILURE, (), None
            usage = Usage()
        else:
            usage = Usage.from_api(response.get("usage"))
            if response.get("status") == "incomplete":
                action, reason, evidence, confidence = ABSTAIN, "incomplete", (), None
            elif response.get("refusal"):
                action, reason, evidence, confidence = ABSTAIN, "refusal", (), None
            else:
                parsed = parse_action(response.get("output_text"), record_text, self.validity)
                action, reason = parsed.action, parsed.reason
                evidence, confidence = parsed.evidence, parsed.confidence
        decision = Decision(
            model=self.model,
            effort=self.effort,
            request_hash=h,
            action=action,
            reason=reason,
            cached=cached,
            attempts=0 if cached else int(entry.get("attempts", 0)),
            latency_s=None if cached else entry.get("latency_s"),
            usage=usage,
            cost_usd=0.0 if cached else float(entry.get("cost_usd", 0.0)),
            recorded_cost_usd=float(entry.get("cost_usd", 0.0)),
            response_id=(response or {}).get("id"),
            revision=(response or {}).get("model"),
            evidence=evidence,
            confidence=confidence,
            errors=tuple(entry.get("errors", ())),
            source=self.source,
            replicate=self.replicate,
        )
        if self.log is not None:
            self.log.record(decision, record_text, response)
        return decision
