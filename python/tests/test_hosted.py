"""Hosted reference harness. Every test uses the mock transport or a stand-in client;
the network is blocked for the whole module."""

import json
import socket

import numpy as np
import pytest

from oal.hosted import (
    ACTION_SCHEMA,
    INSTRUCTIONS,
    CacheMiss,
    FatalTransportError,
    HostedClient,
    HostedPolicy,
    HostedRunLog,
    MockTransport,
    OpenAITransport,
    PermanentTransportError,
    RecordsFromEnv,
    ResponseCache,
    SpendCapExceeded,
    SpendLedger,
    TransientTransportError,
    Usage,
    build_request,
    cache_key,
    load_config,
    load_subset,
    menu_validity,
    normalize_response,
    parse_action,
    request_hash,
    save_subset,
    stratified_subset,
)
from oal.hosted.__main__ import main as hosted_main

CFG = load_config()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def record(valid=(True, True, False, True, False, False, False, False), tag="a"):
    return json.dumps({"schema": "oal.obs/1", "tag": tag, "valid": list(valid)}, sort_keys=True)


class FakeClock:
    def __init__(self, step=0.25):
        self.t = 0.0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t


class LiveStandIn(MockTransport):
    """A transport that reports itself as live, standing in for the API."""

    def __init__(self, **kw):
        super().__init__(revision_suffix="-2026-11-01", **kw)
        self.kind = "live"


class Raising:
    """A live transport whose every send raises ``exc``."""

    kind = "live"

    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

    def send(self, request, timeout_s):
        self.calls += 1
        raise self.exc


def replay_client(tmp_path, **kw):
    return HostedClient(
        "gpt-6-luna",
        config=CFG,
        ledger=SpendLedger(0.0),
        transport=None,
        cache=ResponseCache(tmp_path / "cache"),
        **kw,
    )


def req_hash(rec, model="gpt-6-luna", effort="low"):
    return request_hash(
        build_request(model, rec, effort=effort, max_output_tokens=CFG.max_output_tokens)
    )


def make_client(tmp_path, transport, cap=1.0, model="gpt-6-luna", ledger=None, **kw):
    ledger = SpendLedger(cap) if ledger is None else ledger
    sleeps = []
    client = HostedClient(
        model,
        config=CFG,
        ledger=ledger,
        transport=transport,
        cache=ResponseCache(tmp_path / "cache"),
        log=HostedRunLog(tmp_path / "private", run_date="2026-12-14T00:00:00+00:00"),
        sleep=sleeps.append,
        clock=FakeClock(),
        now=lambda: "2026-12-14T00:00:00+00:00",
        **kw,
    )
    return client, ledger, sleeps


# ------------------------------------------------------------------ rates and requests


def test_rates_reproduce_the_docs_pilot_budget_table():
    assert CFG.rates_as_of == "2026-12-14"
    per_1000 = {m: 1000 * CFG.estimate_usd(m, 800, 200) for m in CFG.models}
    assert per_1000 == pytest.approx(
        {"gpt-6-luna": 0.18, "gpt-6.2-sol": 3.60, "gpt-6.3-astra": 14.40}
    )


def test_cost_from_measured_usage_including_cached_input():
    u = Usage(input_tokens=1000, cached_input_tokens=400, output_tokens=300, reasoning_tokens=200)
    # (600 * 2 + 400 * 2 + 300 * 10) / 1e6
    assert CFG.cost_usd("gpt-6.2-sol", u) == pytest.approx(0.005)
    assert (
        Usage.from_api(
            {
                "input_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": 2},
                "output_tokens": 3,
            }
        ).reasoning_tokens
        == 2
    )
    with pytest.raises(KeyError):
        CFG.rate("gpt-unknown")


def test_one_request_per_record_with_common_instructions_and_schema():
    rec = record()
    reqs = {
        m: build_request(m, rec, effort="low", max_output_tokens=CFG.max_output_tokens)
        for m in CFG.models
    }
    for r in reqs.values():
        assert r["instructions"] == INSTRUCTIONS
        assert r["text"]["format"]["schema"] == ACTION_SCHEMA
        assert r["text"]["format"]["strict"] is True
        assert r["reasoning"] == {"effort": "low"}
        assert r["max_output_tokens"] == CFG.max_output_tokens
        assert "tools" not in r and r["store"] is False
        assert r["input"] == [{"role": "user", "content": [{"type": "input_text", "text": rec}]}]
        others = {k: v for k, v in r.items() if k != "model"}
        assert others == {k: v for k, v in reqs["gpt-6-luna"].items() if k != "model"}
    h = request_hash(reqs["gpt-6-luna"])
    assert h == request_hash(json.loads(json.dumps(reqs["gpt-6-luna"])))
    assert h != request_hash(
        build_request("gpt-6-luna", rec, effort="medium", max_output_tokens=CFG.max_output_tokens)
    )
    assert h != request_hash(
        build_request(
            "gpt-6-luna", record(tag="b"), effort="low", max_output_tokens=CFG.max_output_tokens
        )
    )


def test_menu_validity_forms():
    assert menu_validity(record()) == {0, 1, 3}
    assert menu_validity(json.dumps({"menu": [{"valid": False}, {"valid": True}]})) == {1}
    assert menu_validity(json.dumps({"candidates": [{"x": 1}]})) is None
    assert menu_validity(json.dumps({"candidates": [{"id": 0}, {"id": 3}]})) == {0, 3}
    assert menu_validity("not json") is None


def test_parse_action_cases():
    rec = record()
    assert parse_action('{"action": 3, "evidence": ["q"], "confidence": 0.7}', rec).action == 3
    p = parse_action('{"action": 2, "evidence": [], "confidence": null}', rec)
    assert (p.action, p.reason) == (-1, "invalid_choice")
    assert (
        parse_action('{"action": -1, "evidence": [], "confidence": null}', rec).reason
        == "abstained"
    )
    assert parse_action('{"action": 9}', rec).reason == "schema"
    assert parse_action('{"action": true}', rec).reason == "schema"
    assert parse_action("[1]", rec).reason == "schema"
    assert parse_action("{oops", rec).reason == "unparseable"
    assert parse_action(None, rec).reason == "unparseable"
    p = parse_action('{"action": 0, "evidence": ["a"], "confidence": 7}', rec)
    assert p.confidence is None and p.evidence == ("a",)


def test_normalize_response_shapes():
    raw = {
        "id": "resp_1",
        "model": "gpt-6-luna-2026-11-01",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": '{"action": 1'},
                    {"type": "output_text", "text": "}"},
                ],
            },
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    n = normalize_response(raw)
    assert n["output_text"] == '{"action": 1}' and n["model"] == "gpt-6-luna-2026-11-01"
    refusal = normalize_response(
        {
            "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}],
            "status": "completed",
        }
    )
    assert refusal["refusal"] == "no" and refusal["output_text"] is None
    inc = normalize_response(
        {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    )
    assert inc["incomplete_reason"] == "max_output_tokens"


# --------------------------------------------------------------- client and the cache


def test_decide_charges_measured_usage_and_replays_without_network(tmp_path):
    transport = MockTransport()
    client, ledger, _ = make_client(tmp_path, transport)
    recs = [record(tag=str(i)) for i in range(5)]
    first = [client.decide(r) for r in recs]
    assert len(transport.calls) == 5
    assert all(d.reason == "ok" and d.action in {0, 1, 3} for d in first)
    assert all(d.attempts == 1 and d.latency_s == pytest.approx(0.25) for d in first)
    expected = sum(CFG.cost_usd("gpt-6-luna", d.usage) for d in first)
    assert ledger.spent_usd == pytest.approx(expected)
    assert sum(d.cost_usd for d in first) == pytest.approx(expected)
    assert first[0].revision == "gpt-6-luna-mock"

    # A replay must not need any budget. These were mock answers, so only a replay that
    # asks for mock recordings finds them.
    replay = replay_client(tmp_path, source="mock")
    again = [replay.decide(r) for r in recs]
    assert [d.action for d in again] == [d.action for d in first]
    assert all(d.cached and d.cost_usd == 0 for d in again)
    assert sum(d.recorded_cost_usd for d in again) == pytest.approx(expected)
    with pytest.raises(CacheMiss):
        replay.decide(record(tag="never seen"))


def test_cache_is_keyed_by_model_and_full_request(tmp_path):
    transport = MockTransport()
    luna, _, _ = make_client(tmp_path, transport)
    sol, _, _ = make_client(tmp_path, transport, model="gpt-6.2-sol")
    medium, _, _ = make_client(tmp_path, transport, effort="medium")
    rec = record()
    for c in (luna, sol, medium, luna):
        c.decide(rec)
    assert len(transport.calls) == 3
    assert len(ResponseCache(tmp_path / "cache")) == 3


def test_retries_with_backoff_and_uncertain_billing(tmp_path):
    rec = record()
    req = build_request("gpt-6-luna", rec, effort="low", max_output_tokens=CFG.max_output_tokens)
    h = request_hash(req)
    transport = MockTransport(
        failures={
            h: [
                TransientTransportError("timeout", billed_unknown=True),
                TransientTransportError("rate limited"),
            ]
        }
    )
    client, ledger, sleeps = make_client(tmp_path, transport)
    d = client.decide(rec)
    assert d.reason == "ok" and d.attempts == 3
    assert sleeps == [2.0, 4.0]
    worst = client.worst_case_usd(req)
    assert ledger.uncertain_usd == pytest.approx(worst)
    assert ledger.spent_usd == pytest.approx(worst + CFG.cost_usd("gpt-6-luna", d.usage))
    assert ledger.reserved_usd == pytest.approx(0.0)
    assert ledger.bound_overruns == 0


def test_exhausted_retries_abstain_replay_as_recorded_and_are_asked_again_live(tmp_path):
    rec = record()
    h = req_hash(rec)
    transport = LiveStandIn(failures={h: [TransientTransportError("503")] * 4})
    client, ledger, sleeps = make_client(tmp_path, transport)
    d = client.decide(rec)
    assert (d.action, d.reason, d.attempts) == (-1, "transport_failure", 4)
    assert sleeps == [2.0, 4.0, 8.0]
    assert ledger.spent_usd == 0.0
    # A replay reproduces the failure that happened.
    assert replay_client(tmp_path).decide(rec).reason == "transport_failure"
    # A later run with a transport does not reuse it: it asks again and records the answer.
    working = LiveStandIn()
    later, _, _ = make_client(tmp_path, working)
    again = later.decide(rec)
    assert (again.reason, again.cached, len(working.calls)) == ("ok", False, 1)
    assert replay_client(tmp_path).decide(rec).reason == "ok"


def test_permanent_error_is_not_retried_and_not_replayed_to_a_live_run(tmp_path):
    rec = record()
    h = req_hash(rec)
    transport = LiveStandIn(failures={h: [PermanentTransportError("status 400")]})
    client, _, sleeps = make_client(tmp_path, transport)
    d = client.decide(rec)
    assert (d.reason, d.attempts, sleeps) == ("transport_failure", 1, [])
    working = LiveStandIn()
    later, _, _ = make_client(tmp_path, working)
    assert later.decide(rec).reason == "ok" and len(working.calls) == 1


def test_fatal_error_stops_the_run_and_is_not_cached(tmp_path):
    rec = record()
    bad_key = Raising(FatalTransportError("status 401: invalid api key"))
    client, ledger, sleeps = make_client(tmp_path, bad_key)
    with pytest.raises(FatalTransportError):
        HostedPolicy(client).act([rec, record(tag="b")])
    assert bad_key.calls == 1 and sleeps == []
    assert ledger.spent_usd == 0.0 and ledger.reserved_usd == 0.0
    assert ResponseCache(tmp_path / "cache").count() == 0
    [aborted] = client.log.decisions
    assert aborted.reason == "aborted" and aborted.attempts == 1
    # Fixing the key is enough: nothing was recorded.
    working = LiveStandIn()
    fixed, _, _ = make_client(tmp_path, working)
    assert fixed.decide(rec).reason == "ok" and len(working.calls) == 1


def test_openai_auth_permission_and_not_found_are_fatal():
    import httpx2
    import openai

    req = httpx2.Request("POST", "https://api.invalid/v1/responses")

    class Client:
        def __init__(self, exc):
            class Responses:
                def create(self, **kwargs):
                    raise exc

            self.responses = Responses()

    for cls, code in (
        (openai.AuthenticationError, 401),
        (openai.PermissionDeniedError, 403),
        (openai.NotFoundError, 404),
    ):
        exc = cls("no", response=httpx2.Response(code, request=req), body=None)
        with pytest.raises(FatalTransportError, match=str(code)):
            OpenAITransport(live=True, client=Client(exc)).send({}, 1.0)


def test_unclassified_exception_charges_worst_case_and_reaches_the_summary(tmp_path):
    rec = record()
    transport = Raising(ValueError("response failed validation"))
    client, ledger, _ = make_client(tmp_path, transport)
    worst = client.worst_case_usd(client.request_for(rec))
    with pytest.raises(ValueError, match="validation"):
        client.decide(rec)
    assert ledger.reserved_usd == pytest.approx(0.0)
    assert ledger.spent_usd == pytest.approx(worst)
    assert ledger.uncertain_usd == pytest.approx(worst)
    summary = client.log.public_summary(CFG, ledger)
    m = summary["models"]["gpt-6-luna@low"]
    assert m["reasons"] == {"aborted": 1}
    assert m["cost_charged_usd"] == pytest.approx(summary["spent_usd"], abs=1e-6)


def test_spend_cap_on_a_retry_keeps_the_charged_attempt_in_the_summary(tmp_path):
    rec = record()
    h = req_hash(rec)
    probe, _, _ = make_client(tmp_path / "probe", LiveStandIn())
    worst = probe.worst_case_usd(probe.request_for(rec))
    transport = LiveStandIn(failures={h: [TransientTransportError("timeout", billed_unknown=True)]})
    client, ledger, _ = make_client(tmp_path, transport, cap=1.5 * worst)
    with pytest.raises(SpendCapExceeded):
        client.decide(rec)
    assert ledger.spent_usd == pytest.approx(worst) and ledger.reserved_usd == 0.0
    m = client.log.public_summary(CFG, ledger)["models"]["gpt-6-luna@low"]
    assert m["cost_charged_usd"] == pytest.approx(worst, abs=1e-6)


def test_spend_cap_holds_under_concurrency_and_a_shared_ledger(tmp_path):
    probe, _, _ = make_client(tmp_path / "probe", LiveStandIn())
    worst = probe.worst_case_usd(probe.request_for(record(tag="00")))
    ledger = SpendLedger(6.5 * worst)
    luna, _, _ = make_client(tmp_path / "a", LiveStandIn(), ledger=ledger)
    sol, _, _ = make_client(tmp_path / "b", LiveStandIn(), ledger=ledger, model="gpt-6.2-sol")
    recs = [record(tag=f"{i:02d}") for i in range(200)]
    for client in (luna, sol):
        policy = HostedPolicy(client, max_workers=8)
        with pytest.raises(SpendCapExceeded):
            policy.act(recs)
        # The completed decisions for the leading rows survive the exception.
        assert len(policy.last_decisions) <= len(client.log.decisions)
    assert ledger.spent_usd <= ledger.cap_usd + 1e-12
    assert ledger.reserved_usd == pytest.approx(0.0, abs=1e-15)
    charged = sum(d.cost_usd for c in (luna, sol) for d in c.log.decisions)
    assert charged == pytest.approx(ledger.spent_usd)


def test_mock_answers_are_never_served_to_a_live_or_plain_replay_run(tmp_path):
    rec = record()
    mock, _, _ = make_client(tmp_path, MockTransport())
    assert mock.decide(rec).revision == "gpt-6-luna-mock"
    with pytest.raises(CacheMiss, match="no live recording"):
        replay_client(tmp_path).decide(rec)
    live_transport = LiveStandIn()
    live, _, _ = make_client(tmp_path, live_transport)
    d = live.decide(rec)
    assert (d.cached, d.revision, len(live_transport.calls)) == (False, "gpt-6-luna-2026-11-01", 1)
    cache = ResponseCache(tmp_path / "cache")
    assert (cache.count("mock"), cache.count("live")) == (1, 1)
    with pytest.raises(ValueError, match="does not match"):
        HostedClient(
            "gpt-6-luna",
            config=CFG,
            ledger=SpendLedger(1),
            transport=MockTransport(),
            cache=cache,
            source="live",
        )
    with pytest.raises(ValueError, match="kind"):
        make_client(tmp_path, object())


def test_replicates_are_separate_calls_with_separate_cache_entries(tmp_path):
    rec = record()
    transport = LiveStandIn()
    first, _, _ = make_client(tmp_path, transport)
    second, _, _ = make_client(tmp_path, transport, replicate=1)
    a, b, a_again = first.decide(rec), second.decide(rec), first.decide(rec)
    assert len(transport.calls) == 2  # replicate 1 is asked; replicate 0 hits the cache
    assert (a.cached, b.cached, a_again.cached) == (False, False, True)
    assert (a.request_hash == b.request_hash) and (a.replicate, b.replicate) == (0, 1)
    req = first.request_for(rec)
    assert cache_key(req, 0) == request_hash(req) != cache_key(req, 1)
    assert "replicate" not in json.dumps(req)
    assert replay_client(tmp_path, replicate=1).decide(rec).cached
    with pytest.raises(CacheMiss):
        replay_client(tmp_path, replicate=2).decide(rec)
    with pytest.raises(ValueError):
        make_client(tmp_path, transport, replicate=-1)


def test_spend_cap_stops_before_sending(tmp_path):
    transport = MockTransport()
    client, _, _ = make_client(tmp_path, transport, cap=0.0)
    with pytest.raises(SpendCapExceeded):
        client.decide(record())
    assert transport.calls == []
    # Cap = 1.5 worst cases. Measured cost per call is far below the worst case, so
    # several calls fit, and the run stops at the first request whose worst case could
    # push spend over the cap.
    req0 = build_request(
        "gpt-6-luna", record(tag="00"), effort="low", max_output_tokens=CFG.max_output_tokens
    )
    probe, _, _ = make_client(tmp_path / "probe", MockTransport())
    worst = probe.worst_case_usd(req0)
    transport2 = MockTransport()
    client2, ledger2, _ = make_client(tmp_path / "b", transport2, cap=1.5 * worst)
    policy = HostedPolicy(client2)
    with pytest.raises(SpendCapExceeded):
        policy.act([record(tag=f"{i:02d}") for i in range(50)])
    calls = len(client2.log.decisions)
    per_call = ledger2.spent_usd / calls
    assert calls == len(transport2.calls) and 1 < calls < 50
    assert ledger2.spent_usd <= ledger2.cap_usd
    assert ledger2.spent_usd + worst > ledger2.cap_usd  # the next call could not fit
    assert ledger2.spent_usd - per_call + worst <= ledger2.cap_usd  # the last one did


def test_invalid_incomplete_and_refusal_become_logged_abstentions(tmp_path):
    rec = record()
    h = request_hash(
        build_request("gpt-6-luna", rec, effort="low", max_output_tokens=CFG.max_output_tokens)
    )
    bad = MockTransport(choose=lambda r, m, e: 2)  # 2 is not valid in this record
    client, _, _ = make_client(tmp_path / "a", bad)
    assert client.decide(rec).reason == "invalid_choice"
    inc = MockTransport(status_override={h: "incomplete"})
    client, _, _ = make_client(tmp_path / "b", inc)
    d = client.decide(rec)
    assert (d.action, d.reason) == (-1, "incomplete")
    assert d.usage.output_tokens == CFG.max_output_tokens
    junk = MockTransport(output_override={h: "I would run it locally."})
    client, _, _ = make_client(tmp_path / "c", junk)
    assert client.decide(rec).reason == "unparseable"


def test_private_log_and_public_summary_are_separate(tmp_path):
    transport = MockTransport()
    client, ledger, _ = make_client(tmp_path, transport)
    recs = [record(tag=f"secret-{i}") for i in range(4)]
    HostedPolicy(client).act(recs)
    private = (tmp_path / "private" / "hosted-responses.jsonl").read_text()
    assert "secret-0" in private and '"output_text"' in private
    out = client.log.write_public_summary(tmp_path / "public" / "summary.json", CFG, ledger)
    text = out.read_text()
    assert "secret" not in text and "output_text" not in text and 'evidence": [' not in text
    summary = json.loads(text)
    # Mock decisions are labeled as such, never as measured API usage.
    assert summary["sources"] == ["mock"] and summary["evidence"].startswith("illustrative")
    assert "measured usage" not in text
    m = summary["models"]["gpt-6-luna@low (mock)"]
    assert m["source"] == "mock" and m["replicates"] == [0]
    assert m["decisions"] == 4 and m["live_requests"] == 4 and m["reasons"] == {"ok": 4}
    assert m["latency_p50_s"] == pytest.approx(0.25)
    assert summary["spent_usd"] == pytest.approx(ledger.spent_usd, abs=1e-6)
    with pytest.raises(ValueError, match="outside"):
        client.log.write_public_summary(tmp_path / "private" / "s.json", CFG, ledger)


def test_policy_returns_int16_in_row_order_with_any_concurrency(tmp_path):
    recs = [record(tag=str(i)) for i in range(12)]
    c1, _, _ = make_client(tmp_path / "a", MockTransport())
    c4, _, _ = make_client(tmp_path / "b", MockTransport())
    a = HostedPolicy(c1).act(recs)
    b = HostedPolicy(c4, max_workers=4)(recs)
    assert a.dtype == np.int16 and a.shape == (12,)
    np.testing.assert_array_equal(a, b)
    assert HostedPolicy(c1).name == "gpt-6-luna@low"


def test_unknown_model_or_effort_fails_before_spending(tmp_path):
    with pytest.raises(KeyError):
        make_client(tmp_path, MockTransport(), model="gpt-unknown")
    with pytest.raises(ValueError):
        make_client(tmp_path, MockTransport(), effort="high")


# ------------------------------------------------------------------- live transport


def test_openai_transport_refuses_without_live_flag_or_key(monkeypatch):
    with pytest.raises(RuntimeError, match="live=True"):
        OpenAITransport(live=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAITransport(live=True)


def test_openai_transport_maps_errors_with_a_stand_in_client():
    import httpx2
    import openai

    req = httpx2.Request("POST", "https://api.invalid/v1/responses")

    class Responses:
        def __init__(self, exc=None):
            self.exc = exc
            self.kwargs = None

        def create(self, **kwargs):
            self.kwargs = kwargs
            if self.exc:
                raise self.exc

            class R:
                def model_dump(self):
                    return {
                        "id": "r",
                        "model": "gpt-6-luna-rev",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "content": [{"type": "output_text", "text": '{"action": 0}'}],
                            }
                        ],
                        "usage": {"input_tokens": 3, "output_tokens": 2},
                    }

            return R()

    class Client:
        def __init__(self, exc=None):
            self.responses = Responses(exc)

    ok = Client()
    t = OpenAITransport(live=True, client=ok)
    out = t.send({"model": "gpt-6-luna"}, 12.0)
    assert out["output_text"] == '{"action": 0}' and ok.responses.kwargs["timeout"] == 12.0
    cases = [
        (openai.APITimeoutError(request=req), TransientTransportError, True),
        (openai.APIConnectionError(request=req), TransientTransportError, True),
        (
            openai.RateLimitError("slow", response=httpx2.Response(429, request=req), body=None),
            TransientTransportError,
            False,
        ),
        (
            openai.InternalServerError("x", response=httpx2.Response(500, request=req), body=None),
            TransientTransportError,
            True,
        ),
        (
            openai.APIStatusError("bad", response=httpx2.Response(400, request=req), body=None),
            PermanentTransportError,
            False,
        ),
    ]
    for exc, kind, billed in cases:
        with pytest.raises(kind) as info:
            OpenAITransport(live=True, client=Client(exc)).send({}, 1.0)
        assert info.value.billed_unknown is billed


# ----------------------------------------------------------------- subsets and loop


def test_stratified_subset_is_prespecified_and_order_free(tmp_path):
    keys = [("split", r, s) for r in ("ample", "stressed") for s in range(20)]
    strata = [k[1] for k in keys]
    a = stratified_subset(keys, strata, 5, seed=7)
    b = stratified_subset(keys[::-1], strata[::-1], 5, seed=7)
    assert a == b and len(a) == 10
    assert sum(k[1] == "ample" for k in a) == 5
    assert stratified_subset(keys, strata, 5, seed=8) != a
    digest = save_subset(tmp_path / "subset.json", a, purpose="medium effort", seed=7)
    assert len(digest) == 64 and load_subset(tmp_path / "subset.json") == a


def test_adapter_runs_inside_the_common_evaluation_loop(tmp_path):
    env_mod = pytest.importorskip("oal.env")
    evaluate_mod = pytest.importorskip("oal.train.evaluate")
    client, ledger, _ = make_client(tmp_path, MockTransport(), cap=5.0)
    adapter = RecordsFromEnv(HostedPolicy(client))
    factory = adapter.wrap_factory(env_mod.env_factory(backend="mock"))
    rows = evaluate_mod.evaluate(adapter, factory, [11, 12])
    assert [r["seed"] for r in rows] == [11, 12]
    assert all(r["policy_fallbacks"] == 0 for r in rows)
    decisions = client.log.decisions
    assert decisions and all(d.reason == "ok" for d in decisions)
    assert ledger.spent_usd > 0
    labeled = adapter.label_rows(rows)
    assert all(r["hosted"] is True and r["policy"] == "gpt-6-luna@low" for r in labeled)
    assert all(r["evidence"] == "illustrative" for r in labeled)
    assert labeled[0]["policy_revision"] == "gpt-6-luna-mock"
    # The same loop replays the mock recordings with no transport and no budget.
    replay = replay_client(tmp_path, source="mock")
    adapter2 = RecordsFromEnv(HostedPolicy(replay))
    rows2 = evaluate_mod.evaluate(
        adapter2, adapter2.wrap_factory(env_mod.env_factory(backend="mock")), [11, 12]
    )
    assert [r["digest"] for r in rows2] == [r["digest"] for r in rows]


# ------------------------------------------------------------------------------ CLI


def _cli_common(tmp_path, n=6):
    recs = tmp_path / "records.jsonl"
    recs.write_text("\n".join(record(tag=str(i)) for i in range(n)) + "\n", encoding="utf-8")
    return recs, [
        "run",
        "--model",
        "gpt-6-luna",
        "--records",
        str(recs),
        "--cache",
        str(tmp_path / "cache"),
        "--private-dir",
        str(tmp_path / "private"),
    ]


def _outs(tmp_path, name):
    return ["--out", str(tmp_path / f"{name}.jsonl"), "--summary", str(tmp_path / f"{name}.json")]


def _lines(tmp_path, name):
    return [json.loads(x) for x in (tmp_path / f"{name}.jsonl").read_text().splitlines()]


def test_cli_estimate_and_mock_runs_stay_out_of_replay(tmp_path, capsys):
    assert hosted_main(["estimate"]) == 0
    out = capsys.readouterr().out
    assert "$0.18" in out and "$3.60" in out and "$14.40" in out and "illustrative" in out
    recs, common = _cli_common(tmp_path)
    assert hosted_main([*common, *_outs(tmp_path, "a"), "--mock"]) == 0
    s1 = json.loads((tmp_path / "a.json").read_text())
    assert s1["evidence"].startswith("illustrative") and "measured usage" not in s1["evidence"]
    # A plain replay reads live recordings only, so the mock answers are not found.
    assert hosted_main([*common, *_outs(tmp_path, "b")]) == 4
    # Rerunning the mock run reuses its own recordings.
    assert hosted_main([*common, *_outs(tmp_path, "c"), "--mock"]) == 0
    a, c = _lines(tmp_path, "a"), _lines(tmp_path, "c")
    assert [x["action"] for x in a] == [x["action"] for x in c] and all(x["cached"] for x in c)
    assert json.loads((tmp_path / "c.json").read_text())["spent_usd"] == 0
    # The spend cap stops a run; its outputs are still written.
    recs.write_text(record(tag="new") + "\n", encoding="utf-8")
    assert hosted_main([*common, *_outs(tmp_path, "d"), "--mock", "--spend-cap", "0"]) == 3
    assert _lines(tmp_path, "d") == [] and (tmp_path / "d.json").exists()


def test_cli_exits_nonzero_when_decisions_fail_or_the_key_is_bad(tmp_path, monkeypatch, capsys):
    import oal.hosted.__main__ as cli

    _, common = _cli_common(tmp_path, n=5)
    monkeypatch.setattr(
        cli, "MockTransport", lambda: Raising(PermanentTransportError("status 400"))
    )
    assert hosted_main([*common, *_outs(tmp_path, "a"), "--mock"]) == 5
    assert "transport failure" in capsys.readouterr().err
    assert [x["reason"] for x in _lines(tmp_path, "a")] == ["transport_failure"] * 5
    # A bad key stops at the first request; the choices file and summary are written.
    monkeypatch.setattr(
        cli, "MockTransport", lambda: Raising(FatalTransportError("status 401: bad key"))
    )
    assert hosted_main([*common, *_outs(tmp_path, "b"), "--mock"]) == 6
    assert _lines(tmp_path, "b") == []
    summary = json.loads((tmp_path / "b.json").read_text())
    assert next(iter(summary["models"].values()))["reasons"] == {"aborted": 1}
    # An unexpected error still writes the decisions already made, then propagates.
    rec_hashes = []

    class FailsThird(MockTransport):
        def send(self, request, timeout_s):
            rec_hashes.append(request_hash(request))
            if len(rec_hashes) == 3:
                raise RuntimeError("unexpected")
            return super().send(request, timeout_s)

    monkeypatch.setattr(cli, "MockTransport", FailsThird)
    with pytest.raises(RuntimeError):
        hosted_main([*common, *_outs(tmp_path, "c"), "--mock", "--replicate", "1"])
    lines = _lines(tmp_path, "c")
    assert len(lines) == 2 and all(x["replicate"] == 1 for x in lines)
    summary = json.loads((tmp_path / "c.json").read_text())
    assert summary["spent_usd"] > 0
