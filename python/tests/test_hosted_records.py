"""The hosted request builder against the engine's real records (offline: no transport
that reaches a network is ever constructed here)."""

import json
from pathlib import Path

import pytest

from oal.hosted import (
    INSTRUCTIONS,
    HostedClient,
    MockTransport,
    RecordError,
    SpendLedger,
    build_record_request,
    contract_record_text,
    menu_validity,
    parse_action,
)
from oal.hosted.config import DEFAULT_CONFIG, load_config
from oal.hosted.request import FORBIDDEN_KEYS

RECORDS = Path(__file__).resolve().parents[2] / "crates" / "oal-contract" / "fixtures" / "records"
NAMES = sorted(p.name[: -len(".json")] for p in RECORDS.glob("*.json") if ".tensors" not in p.name)
CFG = load_config(DEFAULT_CONFIG)


def _record(name: str) -> str:
    return (RECORDS / f"{name}.json").read_text().strip()


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_all_six_fixture_records_are_present():
    assert NAMES == [
        "bounds",
        "job42_minute25",
        "no_route",
        "paused_peer",
        "paused_self",
        "split24_first_offer",
    ]


@pytest.mark.parametrize("name", NAMES)
def test_builder_accepts_every_real_record_and_keeps_it_byte_for_byte(name):
    text = _record(name)
    req = build_record_request("gpt-6-luna", text, effort="low", max_output_tokens=64)
    assert req["input"][0]["content"][0]["text"] == text
    assert req["instructions"] == INSTRUCTIONS
    rec = json.loads(text)
    # The real field names: `now` and `candidates[].id` equal to the index.
    assert "now" in rec and "now_us" not in rec and "menu" not in rec
    assert [c["id"] for c in rec["candidates"]] == list(range(len(rec["candidates"])))
    assert menu_validity(text) == {c["id"] for c in rec["candidates"]}


@pytest.mark.parametrize("name", NAMES)
def test_prompt_has_no_routing_key_asset_id_or_seed(name):
    text = _record(name)
    req = build_record_request("gpt-6-luna", text, effort="low", max_output_tokens=64)
    prompt = json.loads(req["input"][0]["content"][0]["text"])
    assert not {k.lower() for k in _keys(prompt)} & FORBIDDEN_KEYS
    # The instructions name none of them as a field either.
    for word in ("routing", "asset", "seed", "episode"):
        assert word not in INSTRUCTIONS.lower()


@pytest.mark.parametrize(
    "inject",
    [
        {"node": 4},
        {"episode": 0},
        {"seq": 3},
        {"seed": 10000},
        {"asset_id": 893},
    ],
)
def test_a_record_carrying_routing_identity_or_seed_is_refused(inject):
    rec = json.loads(_record("split24_first_offer"))
    rec.update(inject)
    with pytest.raises(RecordError, match="routing, identity or seed"):
        contract_record_text(json.dumps(rec))
    nested = json.loads(_record("split24_first_offer"))
    nested["own"].update(inject)
    with pytest.raises(RecordError):
        contract_record_text(nested)


def test_provisional_field_names_are_refused():
    rec = json.loads(_record("bounds"))
    rec["now_us"] = rec.pop("now")
    with pytest.raises(RecordError, match="provisional"):
        contract_record_text(rec)
    rec = json.loads(_record("bounds"))
    rec["menu"] = rec.pop("candidates")
    with pytest.raises(RecordError, match="provisional"):
        contract_record_text(rec)


def test_candidate_ids_must_equal_their_index():
    rec = json.loads(_record("bounds"))
    rec["candidates"][0]["id"] = 5
    with pytest.raises(RecordError, match="must equal its index"):
        contract_record_text(rec)


def test_client_checks_engine_records_and_answers_offline(tmp_path):
    client = HostedClient(
        "gpt-6-luna",
        config=CFG,
        ledger=SpendLedger(1.0),
        transport=MockTransport(),
        sleep=lambda s: None,
    )
    for name in NAMES:
        d = client.decide(_record(name))
        rec = json.loads(_record(name))
        assert d.action == -1 or d.action in {c["id"] for c in rec["candidates"]}
    leaky = json.loads(_record("no_route"))
    leaky["seed"] = 1
    with pytest.raises(RecordError):
        client.decide(json.dumps(leaky))


def test_an_answer_naming_an_unlisted_candidate_becomes_an_abstention():
    text = _record("job42_minute25")  # candidates 0..2
    out = parse_action(json.dumps({"action": 5, "evidence": [], "confidence": None}), text)
    assert out.action == -1 and out.reason == "invalid_choice"
    ok = parse_action(json.dumps({"action": 2, "evidence": ["now"], "confidence": 0.5}), text)
    assert ok.action == 2 and ok.reason == "ok"
