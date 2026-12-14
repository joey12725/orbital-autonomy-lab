"""The CPU gate: 20 uninterrupted updates equal 10 + checkpoint + fresh-process resume + 10.

Pipeline correctness only. The tiny random model says nothing about how well any
Qwen checkpoint chooses actions.
"""

from __future__ import annotations

from oal.qwen.dryrun import run_gate


def test_interrupted_training_equals_uninterrupted(tmp_path):
    result = run_gate(tmp_path, threads=2)
    assert result["checks"] == {
        "updates": True,
        "resumed_in_fresh_process": True,
        "example_ids_identical": True,
        "losses_bit_identical": True,
        "adapter_identical": True,
        "optimizer_identical": True,
        "unsloth_not_imported": True,
        "decoded_choices_identical": True,
    }
    assert result["passed"]
    first, last = result["losses_first_last"]
    assert first != last  # the adapter actually trained
    assert result["eval_dev_a"]["decisions"] > 0
