"""Unsloth loading and LoRA attachment for the CUDA job.

Selected by `"model": {"backend": "unsloth"}`. This module is imported only from
inside `train_lora.load_base` and `train_lora.attach_lora` when that backend is
selected, so the CPU dry run never imports it. Unsloth patches transformers at
import time and must be imported before transformers in the process; this
module checks that order and refuses to continue otherwise.

Status: written against Unsloth's documented `FastLanguageModel` interface and
not executed here, because Unsloth requires a CUDA device. The training loop,
loss, checkpoint and resume code are shared with the tested transformers
backend. Run the GPU smoke step in jobs/README.md before relying on this path.
"""

from __future__ import annotations

import sys


def _import_unsloth():
    if "transformers" in sys.modules and "unsloth" not in sys.modules:
        raise RuntimeError(
            "transformers was imported before unsloth; start a fresh process with the "
            "unsloth backend so its patches apply"
        )
    import unsloth  # noqa: F401  (patches transformers on import)
    from unsloth import FastLanguageModel

    return FastLanguageModel


def load_base(cfg: dict, dtype):
    fast = _import_unsloth()
    rev = cfg["model"]["revision"]
    model, tok = fast.from_pretrained(
        model_name=cfg["model"]["id"],
        revision=None if rev == "local" else rev,
        max_seq_length=cfg["sequence"]["max_tokens"],
        dtype=dtype,
        load_in_4bit=False,
        trust_remote_code=False,
    )
    if tok.pad_token_id is None:
        raise RuntimeError("tokenizer has no pad token")
    return tok, model


def attach_lora(cfg: dict, model, targets: list[str], seed: int):
    fast = _import_unsloth()
    lora = cfg["lora"]
    suffixes = sorted({t.rsplit(".", 1)[-1] for t in targets})
    return fast.get_peft_model(
        model,
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=suffixes,
        bias="none",
        use_gradient_checkpointing="unsloth" if cfg["gradient_checkpointing"] else False,
        random_state=seed,
    )
