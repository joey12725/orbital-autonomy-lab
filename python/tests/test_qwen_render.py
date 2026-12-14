"""Renderer and strict parser for the language-model policy (record schema 1)."""

from __future__ import annotations

import random

import pytest
from qwen_helpers import example_record, fixture_records

from oal.qwen import render
from oal.qwen.render import (
    INVALID_ID,
    INVALID_JSON,
    INVALID_SHAPE,
    OK,
    RenderError,
    action_type,
    menu_ids,
    messages_for,
    numeric_view,
    parse_action,
    render_record,
    response_text,
)


def _shuffled(obj, rng):
    if isinstance(obj, dict):
        items = list(obj.items())
        rng.shuffle(items)
        return {k: _shuffled(v, rng) for k, v in items}
    if isinstance(obj, list):
        return [_shuffled(v, rng) for v in obj]
    return obj


def test_example_record_renders_units_relative_times_and_fixed_precision():
    lines = render_record(example_record()).text.splitlines()
    assert lines[0] == "decision placement trigger=advert now=1500.000 due=0.000"
    assert lines[1].startswith("self mode=limited gen=18 workers=1 busy=0 queue=0 ")
    assert "backlog=unbounded service=unbounded throttle=0.00 soc=- reserve=20.00" in lines[1]
    assert lines[2] == (
        "job j0 value=1 deadline=5730.000 input=300.000 result=60.000 work=1.000 "
        "held_since=-1500.000 copies=1"
    )
    assert "attempt at=self sent=-1500.000 state=denied evidence=-780.000 query_pending=0" in lines
    assert any(ln.startswith("peer p0 link=up out=1.000 ") and "advert(sampled=-600.000" in ln
               for ln in lines)  # fmt: skip
    assert "forecast issued=-1500.000 opens=5700.000 closes=5730.000 rate=3.000" in lines
    assert "event at=-600.000 kind=advert peer=p0 job=-" in lines
    assert lines[-3:] == [
        (
            "option 0 offer p1 duplicate=1 finish=4500.000 staged=4560.000 slack=10.000 "
            "age=0.000 energy=0.000 displaces=0"
        ),
        "option 1 query p0 finish=- staged=- slack=- age=600.000 energy=0.000 displaces=0",
        "option 2 defer finish=- staged=- slack=- age=- energy=0.000 displaces=0",
    ]


def test_every_fixture_renders_within_the_byte_budget():
    for name, rec in fixture_records().items():
        msgs = messages_for(rec)
        size = sum(len(m["content"].encode()) for m in msgs)
        assert size < 3072 - 64, name
        assert menu_ids(rec) == tuple(range(len(rec["candidates"])))


def test_messages_have_fixed_instruction_and_listed_ids():
    msgs = messages_for(example_record())
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == "Select one listed action ID. Return JSON only."
    assert msgs[1]["content"].startswith(render.UNITS_LEGEND + "\n")
    assert msgs[1]["content"].endswith('Valid IDs: 0,1,2. Answer {"action": <id>}.')
    assert response_text(2) == '{"action": 2}'


def test_action_types():
    rec = example_record()
    assert [action_type(c) for c in rec["candidates"]] == ["offer", "query", "defer"]


def test_rendering_ignores_input_key_order():
    base = render_record(example_record()).text
    rng = random.Random(3)
    for _ in range(5):
        assert render_record(_shuffled(example_record(), rng)).text == base


def test_unknown_or_missing_fields_are_refused():
    rec = example_record()
    rec["own"]["radiator_mk"] = 290000
    with pytest.raises(RenderError, match="unknown field 'radiator_mk'"):
        render_record(rec)
    rec = example_record()
    del rec["job"]["work"]
    with pytest.raises(RenderError, match="missing fields"):
        render_record(rec)


def test_routing_keys_ids_outcomes_and_labels_are_never_rendered():
    rec = example_record()
    rec["episode"] = 7
    rec["node_id"] = 4026531841
    rec["keys"] = [7, 5, 12]
    rec["outcome"] = "delivered"
    rec["job"]["label"] = "fault-b"
    rec["peers"][0]["asset_id"] = 99
    rec["candidates"][0]["target"] = True
    rendered = render_record(rec)
    assert rendered.text == render_record(example_record()).text
    assert set(rendered.dropped) == {
        "episode", "node_id", "keys", "outcome", "job.label", "peers[0].asset_id",
        "candidates[0].target",
    }  # fmt: skip


def test_fixed_point_rounding_is_exact_and_half_away_from_zero():
    f = render._fixed
    assert f(812345, 10_000, 1) == "81.2"
    assert f(815000, 10_000, 1) == "81.5"
    assert f(50_000, 1_000_000, 1) == "0.1"
    assert f(-50_000, 1_000_000, 1) == "-0.1"
    assert f(-40_000, 1_000_000, 1) == "0.0"
    assert f(1, 3, 3) == "0.333"
    assert f(2, 3, 0) == "1"
    with pytest.raises(RenderError, match="integer"):  # engine quantities are integers
        f(0.25, 1, 1)


def test_text_and_numeric_view_carry_identical_facts():
    for name, rec in fixture_records().items():
        rendered = render_record(rec)
        tokens = set(rendered.text.replace("(", " ").replace(")", " ").replace("=", " ").split())
        for fact in rendered.facts:
            assert fact.value in tokens, (name, fact)
        numeric = dict(numeric_view(rec))
        for fact in rendered.facts:
            v = fact.value
            if v == "-":
                assert numeric[fact.path] is None
            elif v == "unbounded":
                assert numeric[fact.path] == float("inf")
            elif v[:1] in "pj" and v[1:].isdigit():
                assert numeric[fact.path] == float(v[1:])
            else:
                try:
                    expected = float(v)
                except ValueError:
                    assert fact.path not in numeric
                else:
                    assert numeric[fact.path] == expected


def test_render_errors_are_explicit():
    with pytest.raises(RenderError, match="candidates"):
        render_record({"kind": "placement"})
    dup = example_record()
    dup["candidates"][1]["id"] = 0
    with pytest.raises(RenderError, match="duplicate"):
        render_record(dup)
    bad = example_record()
    bad["schema"] = 2
    with pytest.raises(RenderError, match="schema"):
        render_record(bad)
    bad = example_record()
    bad["candidates"][2]["action"] = "teleport"
    with pytest.raises(RenderError, match="unknown action"):
        render_record(bad)


@pytest.mark.parametrize(
    ("text", "status", "action"),
    [
        ('{"action": 1}', OK, 1),
        ('  {"action":2}\n', OK, 2),
        ('{"action": 5}', INVALID_ID, None),
        ('{"action": "1"}', INVALID_SHAPE, None),
        ('{"action": 1.0}', INVALID_SHAPE, None),
        ('{"action": true}', INVALID_SHAPE, None),
        ('{"action": 1, "why": "x"}', INVALID_SHAPE, None),
        ("[1]", INVALID_SHAPE, None),
        ('{"action": 1, "action": 2}', INVALID_JSON, None),
        ('```json\n{"action": 1}\n```', INVALID_JSON, None),
        ('I choose {"action": 1}', INVALID_JSON, None),
        ('{"action": NaN}', INVALID_JSON, None),
        ("", INVALID_JSON, None),
    ],
)
def test_strict_parser(text, status, action):
    parsed = parse_action(text, (0, 1, 2))
    assert (parsed.status, parsed.action) == (status, action)
    assert parsed.valid == (status == OK)
