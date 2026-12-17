"""Trainer components on the tiny local model: config, sampler, collator, loss mask, targets."""

from __future__ import annotations

import itertools
import json
import os
import resource
import subprocess
import sys

import pytest
from qwen_helpers import REPO, demo_row

from oal.qwen import config as qconfig
from oal.qwen import tiny
from oal.qwen.train_lora import (
    EpochPlanner,
    LRSchedule,
    TrainError,
    collate,
    discover_targets,
    encode_row,
    weighted_response_loss_sum,
)

torch = pytest.importorskip("torch")
torch.set_num_threads(2)


@pytest.fixture(scope="module")
def tiny_parts(tmp_path_factory):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work = tmp_path_factory.mktemp("tiny")
    rows = tiny.synthetic_rows(6, 2, seed=5, max_peers=2, max_history=2)
    base = tiny.build_base(work / "base", seed=0, rows=rows)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, local_files_only=True)
    cfg = qconfig.load(qconfig.CONFIG_DIR / "qwen3.5-0.8b.json")
    for r in rows:
        r["_example_id"] = f"{r['parent']}:{r['decision']}"
    return tok, model, cfg, rows, base


def test_frozen_configs_are_valid_but_not_launchable_until_pinned():
    configs = qconfig.standard_configs()
    assert set(configs) == {"qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"}
    for path in configs.values():
        cfg = qconfig.load(path)
        assert qconfig.validate(cfg, for_launch=False) == []
        assert cfg["lora"]["r"] == 8 and cfg["lora"]["alpha"] == 16
        assert cfg["batch"]["effective"] == 32
        errors = qconfig.validate(cfg, for_launch=True)
        assert any("model.id" in e and "TODO-PIN" in e for e in errors)
        assert any("model.revision" in e for e in errors)
        cfg["model"]["id"] = "Org/Model"
        cfg["model"]["revision"] = "main"
        assert any("40-character" in e for e in qconfig.validate(cfg, for_launch=True))
        cfg["model"]["revision"] = "0123456789abcdef0123456789abcdef01234567"
        assert qconfig.validate(cfg, for_launch=True) == []
        cfg["batch"]["micro"] = 5
        assert any("divide" in e for e in qconfig.validate(cfg, for_launch=False))


def test_epoch_planner_is_deterministic_bucketed_and_covers_each_epoch():
    lengths = [((i * 37) % 101) + 10 for i in range(200)]
    p = EpochPlanner(lengths, effective=32, micro=8, window=2, seed=4)
    e0, e0b, e1 = p.plan(0), p.plan(0), p.plan(1)
    assert e0 == e0b and e0 != e1
    assert len(e0) == 200 // 32
    flat = [i for u in e0 for mb in u for i in mb]
    assert len(flat) == len(set(flat)) == 6 * 32
    assert all(len(u) == 4 and all(len(mb) == 8 for mb in u) for u in e0)
    spreads = [max(lengths[i] for i in mb) - min(lengths[i] for i in mb) for u in e0 for mb in u]
    assert sum(spreads) / len(spreads) < 30  # bucketing: random microbatches spread about 80
    with pytest.raises(TrainError):
        EpochPlanner([10] * 31, 32, 8, 1, 0)


def test_lr_schedule_warmup_then_decay_to_floor():
    s = LRSchedule({"warmup_updates": 2, "schedule": "cosine", "min_lr_ratio": 0.1}, total=12)
    vals = [s(i) for i in range(13)]
    assert vals[0] < vals[1] < vals[2] == 1.0
    assert all(a >= b for a, b in itertools.pairwise(vals[2:]))
    assert vals[12] == pytest.approx(0.1)


def test_loss_counts_only_response_tokens_and_is_padding_invariant(tiny_parts):
    tok, model, cfg, rows, _ = tiny_parts
    model.eval()
    encoded = [encode_row(tok, r, cfg) for r in rows[:3]]
    assert all(e.n_response == len(tok('{"action": 0}')["input_ids"]) + 1 for e in encoded)
    eot = tok.convert_tokens_to_ids(cfg["chat"]["end_of_turn"])
    assert all(e.input_ids[-1] == eot for e in encoded)

    def manual(e):
        ids = torch.tensor([e.input_ids])
        logits = model(input_ids=ids).logits[0].float()
        start = len(e.input_ids) - e.n_response
        ce = torch.nn.functional.cross_entropy(
            logits[start - 1 : -1], ids[0, start:], reduction="sum"
        )
        return float(ce) * e.weight

    with torch.no_grad():
        batched = weighted_response_loss_sum(model, collate(encoded, tok.pad_token_id, "cpu"), None)
        singles = [
            float(weighted_response_loss_sum(model, collate([e], tok.pad_token_id, "cpu"), None))
            for e in encoded
        ]
        expected = [manual(e) for e in encoded]
    assert singles == pytest.approx(expected, rel=1e-5)
    assert float(batched) == pytest.approx(sum(expected), rel=1e-5)


def test_dropout_is_active_so_rng_state_matters(tiny_parts):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    tok, _, cfg, rows, base = tiny_parts
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, local_files_only=True)
    torch.manual_seed(0)
    peft_model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.5, target_modules=["q_proj"])
    )
    batch = collate([encode_row(tok, rows[0], cfg)], tok.pad_token_id, "cpu")
    peft_model.train()
    with torch.no_grad():
        for _, mod in peft_model.named_modules():
            if hasattr(mod, "lora_B"):
                for layer in mod.lora_B.values():
                    layer.weight.fill_(0.5)
        a = float(weighted_response_loss_sum(peft_model, batch, None))
        b = float(weighted_response_loss_sum(peft_model, batch, None))
        torch.manual_seed(9)
        c = float(weighted_response_loss_sum(peft_model, batch, None))
        torch.manual_seed(9)
        d = float(weighted_response_loss_sum(peft_model, batch, None))
    assert a != b and c == d


def test_target_discovery_respects_allowlist_require_and_exclusions(tiny_parts):
    _, model, cfg, _, _ = tiny_parts
    found = discover_targets(model, cfg["lora"])
    assert found["counts"] == {s: 2 for s in cfg["lora"]["allowlist"]}
    assert found["excluded_linear_modules"] == 1  # lm_head
    lora = dict(cfg["lora"], allowlist=["q_proj", "v_proj"], require=["q_proj"])
    assert {t.rsplit(".", 1)[-1] for t in discover_targets(model, lora)["targets"]} == {
        "q_proj", "v_proj",
    }  # fmt: skip
    assert discover_targets(model, lora)["unadapted_linear_suffixes"] == [
        "down_proj", "gate_proj", "k_proj", "o_proj", "up_proj",
    ]  # fmt: skip
    with pytest.raises(TrainError, match="required"):
        discover_targets(model, dict(lora, require=["q_proj"], exclude_substrings=["self_attn"]))


def test_constrained_decode_always_returns_a_listed_id(tiny_parts):
    from oal.qwen.evaluate import constrained_decode
    from oal.qwen.train_lora import prompt_ids, response_ids

    tok, model, cfg, rows, _ = tiny_parts
    model.eval()
    with torch.no_grad():
        for row in rows[:4]:
            ids = [m["id"] for m in row["local"]["candidates"]]
            cands = {i: response_ids(tok, i, cfg) for i in ids}
            choice = constrained_decode(model, "cpu", prompt_ids(tok, row["local"], cfg), cands)
            assert choice in ids


def test_importing_the_pipeline_never_imports_unsloth():
    code = (
        "import sys, oal.qwen.train_lora, oal.qwen.evaluate, oal.qwen.dryrun, oal.qwen.dataset;"
        "print('unsloth' in sys.modules, 'oal.qwen.backends.unsloth_backend' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO / "python",
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["False", "False"]


def test_demo_row_encodes_within_byte_bound(tiny_parts):
    from oal.qwen.dataset import byte_length

    tok, _, cfg, _, _ = tiny_parts
    row = demo_row()
    row["_example_id"] = "x"
    enc = encode_row(tok, row, cfg)
    assert len(enc.input_ids) <= byte_length(row) + cfg["sequence"]["template_overhead_tokens"]
    assert json.loads(tok.decode(list(enc.input_ids[-enc.n_response : -1]))) == {"action": 1}


def test_token_fit_checks_every_valid_response_against_the_token_limit(tiny_parts):
    """The GPU-host token check (oal.qwen.token_fit), here with the tiny local tokenizer: every
    row with every valid response, the chat template and one end token."""
    from oal.qwen.token_fit import fit

    tok, _, cfg, rows, _ = tiny_parts
    res = fit(tok, rows, cfg, 3072)
    assert res["passed"] and res["rows"] == len(rows) and res["longest"] <= 3072
    assert res["min_bytes_per_token"] is not None
    tight = fit(tok, rows, cfg, res["longest"] - 1)
    assert not tight["passed"] and tight["over_count"] >= 1


def test_a_resume_drops_the_log_line_cut_by_a_kill_and_the_lines_past_its_checkpoint(tmp_path):
    """A run killed while it appended a log line resumes from its checkpoint at update 3: the
    cut line and the lines past the checkpoint go (the resumed run writes them again), the
    lines up to it are kept byte for byte, and a kill during that rewrite loses none of them. A
    line that does not parse anywhere but at the end is refused."""
    from oal.qwen.train_lora import _truncate_log

    rows = [json.dumps({"update": u, "loss": 1.0 / u}, sort_keys=True) + "\n" for u in range(1, 6)]
    log = tmp_path / "train_log.jsonl"
    log.write_text("".join(rows) + rows[0][:9])
    _truncate_log(tmp_path, 3)
    assert log.read_text() == "".join(rows[:3])
    # Killed while the kept lines were written back (the file size limit cuts the write).
    log.write_text("".join(rows) + rows[0][:9])
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (len(rows[0]), hard))
    try:
        with pytest.raises(OSError):
            _truncate_log(tmp_path, 3)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    for p in tmp_path.glob("*.tmp"):
        os.unlink(p)
    _truncate_log(tmp_path, 3)
    assert log.read_text() == "".join(rows[:3])
    log.write_text(rows[0][:9] + "\n" + "".join(rows[1:]))
    with pytest.raises(ValueError):
        _truncate_log(tmp_path, 3)
