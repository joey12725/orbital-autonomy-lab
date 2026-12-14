"""Renderer and strict parser for the language-model policy."""

from __future__ import annotations

import json
import random

import pytest
from qwen_helpers import example_record

from oal.qwen import render
from oal.qwen.render import (
    INVALID_ID,
    INVALID_JSON,
    INVALID_SHAPE,
    OK,
    RenderError,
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
    text = render_record(example_record()).text
    assert text.startswith(
        '{"kind":"placement","trigger":"peer_advert","now_s":1500.0,"due_s":0.0,'
    )
    for fragment in (
        '"soc_pct":81.2',
        '"throttle_pct":100.0',
        '"temp_k":301.5',
        '"service_s":null',
        '"value":1.000',
        '"deadline_s":5730.0',
        '"input_mb":5.000',
        '"work_s":4200.0',
        '"sent_s":-600.0',
        '"rate_mbps":8.00',
        '"heard_s":-300.0',
        '"sampled_s":-2.0',
        '"mb":30.000',
        '"at_s":-600.0',
        '{"id":1,"action":"offer","peer":1,"dup":true,"est":{"staged_s":4560.0,"slack_s":1140.0}}',
    ):
        assert fragment in text, fragment
    assert "schema" not in text and "_us" not in text and "_ppm" not in text


def test_messages_have_fixed_instruction_and_listed_ids():
    msgs = messages_for(example_record())
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == "Select one listed action ID. Return JSON only."
    assert msgs[1]["content"].endswith('Valid IDs: 0,1,2. Answer {"action": <id>}.')
    assert response_text(2) == '{"action": 2}'


def test_rendering_ignores_input_key_order():
    base = render_record(example_record()).text
    rng = random.Random(3)
    for _ in range(5):
        assert render_record(_shuffled(example_record(), rng)).text == base


def test_added_field_appends_without_changing_the_rest():
    base = render_record(example_record()).text
    rec = example_record()
    rec["own"]["radiator_mk"] = 290000
    rec["new_block"] = {"z": 1, "a_us": 1600000000}
    text = render_record(rec).text
    assert '"staged":0,"radiator_k":290.0}' in text
    assert text.endswith(',"new_block":{"a_s":1600.0,"z":1}}')
    assert (
        text.replace(',"radiator_k":290.0', "").replace(',"new_block":{"a_s":1600.0,"z":1}', "")
        == base
    )


def test_routing_keys_ids_outcomes_and_labels_are_never_rendered():
    rec = example_record()
    rec["episode"] = 7
    rec["node_id"] = 4026531841
    rec["keys"] = [7, 5, 12]
    rec["outcome"] = "delivered"
    rec["job"]["label"] = "fault-b"
    rec["peers"][0]["asset_id"] = 99
    rec["menu"][0]["target"] = True
    rendered = render_record(rec)
    assert rendered.text == render_record(example_record()).text
    assert set(rendered.dropped) == {
        "episode", "node_id", "keys", "outcome", "job.label", "peers[0].asset_id", "menu[0].target",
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
    assert f(0.25, 1, 1) == "0.3"


def test_text_and_numeric_view_carry_identical_facts():
    rec = example_record()
    rendered = render_record(rec)
    parsed = json.loads(rendered.text)

    def flat(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from flat(v, f"{path}.{k}" if path else k)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from flat(v, f"{path}[{i}]")
        else:
            yield path, obj

    leaves = list(flat(parsed))
    assert [p for p, _ in leaves] == [f.path for f in rendered.facts]
    numeric = dict(numeric_view(rec))
    for path, value in leaves:
        if isinstance(value, bool):
            assert numeric[path] == float(value)
        elif value is None:
            assert numeric[path] is None
        elif isinstance(value, (int, float)):
            assert numeric[path] == float(value)
        else:
            assert path not in numeric


def test_render_errors_are_explicit():
    rec = example_record()
    rec["own"]["x_us"] = 1
    rec["own"]["x_s"] = 2
    with pytest.raises(RenderError, match="collision"):
        render_record(rec)
    with pytest.raises(RenderError, match="menu"):
        render_record({"kind": "placement"})
    dup = example_record()
    dup["menu"][1]["id"] = 0
    with pytest.raises(RenderError, match="duplicate"):
        render_record(dup)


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
