"""A tiny tokenizer, a tiny randomly initialized causal transformer, and synthetic rows.

These exist only for the CPU dry run and the tests. Nothing is downloaded. The
tokenizer is character level with Qwen-style chat markers, and the model is a
two-layer `Qwen3ForCausalLM` with the same projection names as the real
checkpoints, so the trainer's target discovery, LoRA, collator and checkpoint
code run unchanged. The synthetic demonstrations follow record schema 1 (the
native engine's record JSON); their labels come from a simple illustrative rule
and carry no meaning about mission performance. The dry run can instead read real
corpus rows (`oal.qwen.dryrun --data`).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

PAD = "<|pad|>"
UNK = "<|unk|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
SPECIALS = (PAD, UNK, IM_START, IM_END)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


WORD_PATTERN = r"[A-Za-z_]+|[0-9]|\s|[^A-Za-z_0-9\s]"


def corpus_words(texts) -> list[str]:
    """Distinct multi-character words in `texts`, sorted, for the tiny vocabulary."""
    import re

    words = set()
    for t in texts:
        words.update(w for w in re.findall(r"[A-Za-z_]+", t) if len(w) > 1)
    return sorted(words)


def build_tokenizer(out_dir: str | Path, words: list[str] = ()):
    """Write a word-and-character fast tokenizer to `out_dir` and return it.

    Words seen in the corpus are single tokens; digits, punctuation and
    whitespace are single characters. A word outside the vocabulary maps to the
    unknown token, so build `words` from every text the run will tokenize.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {tok: i for i, tok in enumerate([*SPECIALS, *chars, *words])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token=UNK))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(WORD_PATTERN), behavior="isolated")
    tk.decoder = decoders.Fuse()
    tk.add_special_tokens(list(SPECIALS))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token=PAD, unk_token=UNK, eos_token=IM_END
    )
    tok.chat_template = CHAT_TEMPLATE
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out)
    return tok


def build_model(out_dir: str | Path, vocab_size: int, *, seed: int = 0, pad_id: int = 0):
    """Write a tiny randomly initialized Qwen3 causal LM to `out_dir`."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        pad_token_id=pad_id,
        eos_token_id=SPECIALS.index(IM_END),
        bos_token_id=None,
    )
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config)
    model.save_pretrained(out_dir)
    return model


def build_base(out_dir: str | Path, *, seed: int = 0, rows: list[dict] = ()) -> Path:
    """Tokenizer and model in one local directory, loadable by the Auto classes.

    The vocabulary covers every word in the rendered prompts of `rows`, the
    chat roles and the response format.
    """
    from oal.qwen.render import SYSTEM_INSTRUCTION, messages_for

    texts = [SYSTEM_INSTRUCTION, "system user assistant action"]
    for row in rows:
        texts.extend(m["content"] for m in messages_for(row["local"]))
    out = Path(out_dir)
    tok = build_tokenizer(out, corpus_words(texts))
    build_model(out, len(tok), seed=seed, pad_id=tok.pad_token_id)
    return out


# --- synthetic demonstrations -------------------------------------------------

ACTIONS = ("run_local", "offer", "query", "defer")
S = 1_000_000  # microseconds per second


def synthetic_record(rng: random.Random, max_peers: int = 4, max_history: int = 4) -> dict:
    """A record of schema 1 (the native engine's record JSON; crates/oal-contract/fixtures),
    with random but well-formed values. Times are absolute microseconds."""
    now = rng.randrange(600, 6000) * S
    n_peers = rng.randint(1, max_peers)
    peers = []
    for alias in range(n_peers):
        advert = None
        if rng.random() < 0.7:
            age = rng.choice([2, 10, 45, 90, 300]) * S
            advert = {
                "sampled": now - age,
                "received": now - age // 2,
                "workers": 1,
                "spare_slots": rng.randint(0, 2),
                "queue": rng.randint(0, 4),
                "reserved": rng.randint(0, 1),
                "backlog": rng.randint(0, 3600) * S,
                "service": rng.choice([None, rng.randint(600, 5000) * S]),
                "ground_eta": None,
                "ground_hops": rng.randint(0, 2),
            }
        rate = rng.choice([2_000_000, 8_000_000, 20_000_000])
        peers.append(
            {
                "alias": alias,
                "link": rng.choice(["up", "up", "up", "down"]),
                "rate_out": rate,
                "rate_in": rate,
                "delay": rng.choice([0, 250_000]),
                "out_queue_bytes": 0,
                "inflight": rng.randint(0, 1),
                "pending": 0,
                "pending_bytes": 0,
                "last_heard": now - rng.randint(0, 600) * S,
                "advert": advert,
            }
        )
    deadline = now + rng.randint(300, 8000) * S
    work = rng.randint(300, 5000) * S
    backlog = rng.randint(0, 7200) * S
    candidates: list[dict] = []

    def add(action, finish):
        est = {
            "finish": finish,
            "staged": None if finish is None else finish + rng.randint(1, 60) * S,
            "slack": None if finish is None else deadline - finish,
            "info_age": rng.choice([None, rng.randint(0, 300) * S]),
            "energy_uj": rng.randint(0, 10**9),
            "displaces_local": action == "run_local" and rng.random() < 0.5,
        }
        candidates.append({"id": len(candidates), "action": action, "estimate": est})

    if rng.random() < 0.8:
        add("run_local", now + backlog + work)
    for p in peers:
        if p["link"] == "up" and len(candidates) < 6:
            if rng.random() < 0.6:
                offer = {"peer": p["alias"], "duplicate": rng.random() < 0.3}
                add({"offer": offer}, now + rng.randint(60, 5000) * S)
            elif rng.random() < 0.5:
                add({"query": {"peer": p["alias"]}}, None)
    add("defer", None)
    history = [
        {
            "at": now - rng.randint(1, 1200) * S,
            "kind": rng.choice(["input_sent", "accepted", "receipt_timeout", "advert"]),
            "peer": rng.randrange(n_peers),
            "job": rng.choice([None, 1]),
        }
        for _ in range(rng.randint(0, max_history))
    ]
    history.sort(key=lambda h: h["at"])
    return {
        "schema": 1,
        "kind": "placement",
        "trigger": rng.choice(["advert", "release", "receipt_timeout"]),
        "now": now,
        "due": now,
        "own": {
            "mode": rng.choice(["nominal", "limited"]),
            "config_gen": rng.randint(1, 40),
            "workers": 1,
            "busy": rng.randint(0, 1),
            "queue_len": rng.randint(0, 5),
            "backlog": backlog,
            "service": rng.choice([None, rng.randint(600, 5000) * S]),
            "throttle_ppm": rng.choice([1_000_000, 750_000, 500_000]),
            "soc_ppm": rng.randint(150_000, 1_000_000),
            "reserve_ppm": 200_000,
            "temp_mk": rng.randint(280_000, 335_000),
            "hot_limit_mk": 330_000,
            "storage_free": 10**11,
            "terminals_free": rng.randint(0, 2),
            "staged_results": rng.randint(0, 2),
            "unplaced": rng.randint(0, 20),
            "lease": rng.randint(0, 2),
            "payload_mw": rng.randint(0, 10**8),
            "radio_mw": 0,
        },
        "job": {
            "alias": 1,
            "value": rng.choice([1, 2, 3]),
            "deadline": deadline,
            "input_bytes": rng.choice([1_000_000, 5_000_000, 20_000_000]),
            "result_bytes": rng.choice([100_000, 1_000_000]),
            "work": work,
            "held_since": now - rng.randint(0, 1200) * S,
            "copies_outstanding": rng.randint(0, 1),
        },
        "attempts": [],
        "peers": peers,
        "forecasts": [
            {
                "issued": 0,
                "opens": now + rng.randint(0, 6000) * S,
                "closes": now + rng.randint(6000, 9000) * S,
                "rate": rng.choice([1_000_000, 8_000_000]),
            }
        ],
        "history": history,
        "candidates": candidates,
    }


def illustrative_rule(record: dict) -> int:
    """Pick a target for a synthetic record. Illustrative only, not a tuned policy: run
    locally when the local estimate meets the deadline with charge to spare, else the
    offer with the largest positive slack to a peer with a fresh advert and a spare slot,
    else defer."""
    own = record["own"]
    now = record["now"]
    peers = {p["alias"]: p for p in record["peers"]}
    best = None
    by_action: dict[str, int] = {}
    for entry in record["candidates"]:
        action = entry["action"]
        kind = action if isinstance(action, str) else next(iter(action))
        by_action.setdefault(kind, entry["id"])
        if kind != "offer":
            continue
        advert = peers[action["offer"]["peer"]]["advert"]
        slack = entry["estimate"]["slack"]
        fresh = advert and advert["spare_slots"] > 0 and now - advert["sampled"] <= 60 * S
        if fresh and slack is not None and slack > 0 and (best is None or slack > best[0]):
            best = (slack, entry["id"])
    if "run_local" in by_action:
        local = record["candidates"][by_action["run_local"]]["estimate"]
        if local["slack"] is not None and local["slack"] >= 0 and own["soc_ppm"] > 300_000:
            return by_action["run_local"]
    if best is not None:
        return best[1]
    return by_action["defer"]


def synthetic_rows(
    n_parents: int, decisions: int, *, seed: int, max_peers: int = 4, max_history: int = 4
) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for p in range(n_parents):
        for d in range(decisions):
            record = synthetic_record(rng, max_peers, max_history)
            rows.append(
                {
                    "schema": 1,
                    "parent": f"p{p:04d}",
                    "episode": 0,
                    "decision": d,
                    "local": record,
                    "target": illustrative_rule(record),
                    "teacher": "rule/illustrative-dryrun",
                    "weight": 1.0,
                }
            )
    return rows


def write_jsonl(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    return path
