"""A tiny tokenizer, a tiny randomly initialized causal transformer, and synthetic rows.

These exist only for the CPU dry run and the tests. Nothing is downloaded. The
tokenizer is character level with Qwen-style chat markers, and the model is a
two-layer `Qwen3ForCausalLM` with the same projection names as the real
checkpoints, so the trainer's target discovery, LoRA, collator and checkpoint
code run unchanged. The synthetic demonstrations follow the provisional local
record shape; their labels come from a simple illustrative rule and carry no
meaning about mission performance.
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

ACTIONS = ("run", "offer", "query", "defer")


def synthetic_record(rng: random.Random, max_peers: int = 4, max_history: int = 4) -> dict:
    s = 1_000_000
    now = rng.randrange(600, 6000) * s
    n_peers = rng.randint(1, max_peers)
    peers = []
    for alias in range(n_peers):
        advert = None
        if rng.random() < 0.7:
            age = rng.choice([2, 10, 45, 90, 300]) * s
            advert = {
                "sampled_us": now - age,
                "received_us": now - age // 2,
                "spare": rng.randint(0, 2),
                "queue": rng.randint(0, 4),
                "backlog_us": rng.randint(0, 3600) * s,
                "service_us": rng.choice([None, rng.randint(600, 5000) * s]),
                "ground_eta_us": None,
            }
        peers.append(
            {
                "alias": alias,
                "link": rng.choice(["up", "up", "up", "down"]),
                "rate_bps": rng.choice([2_000_000, 8_000_000, 20_000_000]),
                "advert": advert,
                "heard_us": now - rng.randint(0, 600) * s,
            }
        )
    menu: list[dict] = []
    if rng.random() < 0.8:
        menu.append({"id": len(menu), "action": "run"})
    for p in peers:
        if p["link"] == "up" and len(menu) < 6:
            if rng.random() < 0.6:
                menu.append(
                    {
                        "id": len(menu),
                        "action": "offer",
                        "peer": p["alias"],
                        "dup": rng.random() < 0.3,
                        "est": {
                            "staged_us": now + rng.randint(60, 5000) * s,
                            "slack_us": rng.randint(-600, 3000) * s,
                        },
                    }
                )
            elif rng.random() < 0.5:
                menu.append({"id": len(menu), "action": "query", "peer": p["alias"]})
    menu.append({"id": len(menu), "action": "defer"})
    history = [
        {
            "at_us": now - rng.randint(1, 1200) * s,
            "kind": rng.choice(["input_sent", "ack", "offer_rejected", "advert"]),
            "peer": rng.randrange(n_peers),
            "job": 0,
        }
        for _ in range(rng.randint(0, max_history))
    ]
    history.sort(key=lambda h: h["at_us"])
    return {
        "schema": "oal.record/1",
        "kind": "placement",
        "trigger": rng.choice(["peer_advert", "job_arrival", "timer"]),
        "now_us": now,
        "due_us": now,
        "own": {
            "mode": rng.choice(["nominal", "limited"]),
            "generation": rng.randint(1, 40),
            "workers": 1,
            "busy": rng.randint(0, 1),
            "queue": rng.randint(0, 5),
            "backlog_us": rng.randint(0, 7200) * s,
            "service_us": rng.choice([None, rng.randint(600, 5000) * s]),
            "throttle_ppm": rng.choice([1_000_000, 750_000, 500_000]),
            "soc_ppm": rng.randint(150_000, 1_000_000),
            "reserve_ppm": 200_000,
            "temp_mk": rng.randint(280_000, 335_000),
            "hot_mk": 330_000,
            "terminals_free": rng.randint(0, 2),
            "staged": rng.randint(0, 2),
        },
        "job": {
            "alias": 0,
            "value_milli": rng.choice([500, 1000, 2000]),
            "deadline_us": now + rng.randint(300, 8000) * s,
            "input_bytes": rng.choice([1_000_000, 5_000_000, 20_000_000]),
            "result_bytes": rng.choice([100_000, 1_000_000]),
            "work_us": rng.randint(300, 5000) * s,
            "held_us": rng.randint(0, 1200) * s,
            "copies": rng.randint(1, 2),
        },
        "attempts": [],
        "peers": peers,
        "contacts": [
            {
                "via": "self",
                "open_us": now + rng.randint(0, 6000) * s,
                "close_us": now + rng.randint(6000, 9000) * s,
                "bytes": rng.choice([10_000_000, 30_000_000]),
                "sampled_us": 0,
            }
        ],
        "history": history,
        "menu": menu,
    }


def illustrative_rule(record: dict) -> int:
    """Pick a target for a synthetic record. Illustrative only, not a tuned policy."""
    own = record["own"]
    job = record["job"]
    now = record["now_us"]
    peers = {p["alias"]: p for p in record["peers"]}
    best = None
    for entry in record["menu"]:
        if entry["action"] != "offer":
            continue
        advert = peers[entry["peer"]]["advert"]
        if advert and advert["spare"] > 0 and now - advert["sampled_us"] <= 60_000_000:
            slack = entry["est"]["slack_us"]
            if slack > 0 and (best is None or slack > best[0]):
                best = (slack, entry["id"])
    local_finish = now + own["backlog_us"] + job["work_us"]
    by_action = {e["action"]: e["id"] for e in reversed(record["menu"])}
    if "run" in by_action and local_finish <= job["deadline_us"] and own["soc_ppm"] > 300_000:
        return by_action["run"]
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
