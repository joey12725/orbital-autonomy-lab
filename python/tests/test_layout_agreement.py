"""The mock and the native environment speak one layout: the committed contract
document crates/oal-contract/fixtures/layout.json."""

import json

import numpy as np
import pytest

from oal.env import (
    FEATURE_BLOCKS,
    LAYOUT_FIXTURE,
    OBS_SCHEMA,
    column_scale,
    contract_layout,
    layout_feature_names,
    layout_shapes,
    make_env,
    native_available,
)
from oal.mock_env import MOCK_SCHEMA, MockSplitEnv

LAYOUT = json.loads(LAYOUT_FIXTURE.read_text())
SPLIT24 = LAYOUT_FIXTURE.parents[3] / "scenarios" / "split24.toml"


def test_the_mock_reads_the_committed_layout():
    env = MockSplitEnv(2)
    assert contract_layout() == LAYOUT
    assert MOCK_SCHEMA == LAYOUT["schema"] == OBS_SCHEMA
    assert env.shapes == layout_shapes(LAYOUT)
    assert env.feature_names == layout_feature_names(LAYOUT)
    assert env.layout == LAYOUT


def test_the_mock_writes_only_in_range_values_in_layout_form():
    env = MockSplitEnv(3)
    batch = env.reset([11, 12, 13])
    seen = 0
    while len(batch):
        batch.validate(env.shapes)
        for k in FEATURE_BLOCKS:
            arr = getattr(batch, k)
            lo, hi = LAYOUT["value_range"]
            assert np.isfinite(arr).all() and arr.min() >= lo and arr.max() <= hi, k
        seen += len(batch)
        batch = env.step(np.full(len(batch), -1, np.int16))
    assert seen > 0


def test_every_declared_scale_has_an_encoder():
    for block in LAYOUT["blocks"]:
        for col in block["columns"]:
            enc = column_scale(col["scale"])
            assert enc(None) == 0.0


@pytest.mark.skipif(not native_available(), reason="oal_engine is not built")
def test_mock_and_native_agree_on_shapes_and_feature_names():
    mock = MockSplitEnv(1)
    native = make_env(SPLIT24, 1, backend="native")
    assert type(mock.shapes) is type(native.shapes)
    assert mock.shapes == native.shapes
    assert all(type(v) is tuple for v in mock.shapes.values())
    assert all(type(v) is tuple for v in native.shapes.values())
    assert dict(native.feature_names) == mock.feature_names
    assert list(native.feature_names) == list(mock.feature_names) == list(FEATURE_BLOCKS)
    assert all(type(v) is list for v in native.feature_names.values())
    assert all(type(v) is list for v in mock.feature_names.values())
    assert native.layout == mock.layout == LAYOUT
    assert native.schema_digest == LAYOUT["schema_digest"]
    assert mock.schema_digest.startswith("mock-")  # never mistaken for the engine
