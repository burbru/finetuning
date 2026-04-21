"""
Build train.jsonl and valid.jsonl in ./data/ for mlx-lm LoRA training.

Sources (all local):
  - Crownelius/Opus-4.6-Reasoning-3300x   → reasoning with thinking blocks
  - zake7749/Qwen-3.6-plus-agent-...       → tool-calling with thinking blocks
  - ajibawa-2023/Go-Code-Large             → raw Go code
"""

import json
import random
import re
import os
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

SEED = 42
random.seed(SEED)

DATA_OUT = "./data"
os.makedirs(DATA_OUT, exist_ok=True)

MAX_SEQ_LEN = 2048   # must match lora_config.yaml max_seq_length

# Loaded once and reused for length filtering
_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained("./models/LFM2.5-1.2B-Thinking")
    return _tokenizer


def within_length(sample: dict) -> bool:
    """Return True if the sample tokenizes to <= MAX_SEQ_LEN tokens.

    Samples that exceed the limit will be truncated during training, and if
    the truncation cuts off all assistant tokens (with mask_prompt=True) the
    batch loss becomes NaN, poisoning the gradient update.
    """
    tok = get_tokenizer()
    text = tok.apply_chat_template(
        sample["messages"], tokenize=False, add_generation_prompt=False
    )
    return len(tok.encode(text)) <= MAX_SEQ_LEN

# ---------------------------------------------------------------------------
# Crownelius/Opus-4.6-Reasoning-3300x
# Columns: id, problem, thinking, solution, difficulty, category, timestamp, hash
# ---------------------------------------------------------------------------

def load_crownelius(limit=2000):
    path = "./Crownelius/Opus-4.6-Reasoning-3300x/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(path)
    samples = []
    for _, row in df.iterrows():
        problem = str(row["problem"]).strip()
        thinking = str(row["thinking"]).strip()
        solution = str(row["solution"]).strip()
        if not problem or not solution:
            continue
        assistant_content = f"<think>\n{thinking}\n</think>\n{solution}" if thinking else solution
        samples.append({
            "messages": [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": assistant_content},
            ]
        })
    random.shuffle(samples)
    return samples[:limit]


# ---------------------------------------------------------------------------
# zake7749/Qwen-3.6-plus-agent-tool-calling-trajectory
# Columns: id, domain, score, reward, num_turns, messages, tools
# Filter: score > 0.5 for quality
# ---------------------------------------------------------------------------

def _serialize_tool_calls(tool_calls):
    """Convert tool_calls (numpy array / list of dicts) to a JSON string."""
    if tool_calls is None:
        return None
    if isinstance(tool_calls, np.ndarray):
        tool_calls = tool_calls.tolist()
    if not tool_calls:
        return None
    normalized = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            normalized.append(tc)
        else:
            normalized.append(dict(tc))
    return json.dumps(normalized, ensure_ascii=False)


def load_zake7749(limit=1000):
    path = "./zake7749/Qwen-3.6-plus-agent-tool-calling-trajectory/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(path)
    # Only keep high-quality trajectories
    df = df[df["score"] > 0.5].copy()

    samples = []
    for _, row in df.iterrows():
        raw_msgs = row["messages"]
        if isinstance(raw_msgs, np.ndarray):
            raw_msgs = raw_msgs.tolist()

        messages = []
        for m in raw_msgs:
            m = dict(m)
            role = m.get("role", "")
            content = str(m.get("content") or "").strip()
            reasoning = str(m.get("reasoning_content") or "").strip()
            tool_calls = m.get("tool_calls")
            tool_call_id = m.get("tool_call_id")

            if role == "system":
                # These system messages are full policy documents (2000+ tokens).
                # Dropping them lets conversations fit within 2048 tokens while
                # preserving the actual tool-calling and reasoning behavior.
                continue

            elif role == "user":
                if tool_call_id:
                    # Tool result — embed as a user turn with clear framing
                    messages.append({
                        "role": "user",
                        "content": f"<tool_result>\n{content}\n</tool_result>",
                    })
                else:
                    messages.append({"role": "user", "content": content})

            elif role == "assistant":
                # Prepend reasoning as <think> block if present
                tc_str = _serialize_tool_calls(tool_calls)
                if reasoning:
                    body = f"<think>\n{reasoning}\n</think>\n"
                else:
                    body = ""
                if tc_str:
                    body += f"<tool_call>\n{tc_str}\n</tool_call>"
                    if content:
                        body += f"\n{content}"
                else:
                    body += content
                messages.append({"role": "assistant", "content": body.strip()})

        # Must have at least one user and one assistant turn
        roles = {m["role"] for m in messages}
        if "user" not in roles or "assistant" not in roles:
            continue
        samples.append({"messages": messages})

    random.shuffle(samples)
    return samples[:limit]


# ---------------------------------------------------------------------------
# ajibawa-2023/Go-Code-Large
# Columns: code, language
# Wrap raw Go code in a simple instruction-response pair.
# ---------------------------------------------------------------------------

def _extract_description(code: str) -> str:
    """Pull the first doc-comment block as a task description."""
    lines = code.strip().splitlines()
    comment_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("//"):
            comment_lines.append(stripped.lstrip("/ ").strip())
        elif comment_lines:
            break  # stop at first non-comment after comments started
    if comment_lines:
        desc = " ".join(comment_lines)
        return desc[:300]
    # Fallback: use package/func name
    for line in lines:
        m = re.match(r"^(package|func|type)\s+(\w+)", line.strip())
        if m:
            return f"{m.group(1)} {m.group(2)}"
    return "the following task"


def load_gocode(limit=1500):
    base = "./ajibawa-2023/Go-Code-Large/data"
    shards = sorted(f for f in os.listdir(base) if f.endswith(".jsonl"))
    samples = []
    for shard in shards:
        with open(os.path.join(base, shard)) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                code = str(obj.get("code", "")).strip()
                if not code or len(code) < 50:
                    continue
                desc = _extract_description(code)
                samples.append({
                    "messages": [
                        {"role": "user", "content": f"Write idiomatic Go code for: {desc}"},
                        {"role": "assistant", "content": f"```go\n{code}\n```"},
                    ]
                })
        if len(samples) >= limit * 3:  # over-sample then shuffle+trim
            break
    random.shuffle(samples)
    return samples[:limit]


# ---------------------------------------------------------------------------
# Main: mix, split, write
# ---------------------------------------------------------------------------

def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(records):,} records → {path}")


def length_filter(samples: list, label: str) -> list:
    print(f"  Filtering {label} by token length (<= {MAX_SEQ_LEN})...")
    kept = [s for s in samples if within_length(s)]
    dropped = len(samples) - len(kept)
    print(f"    kept {len(kept):,} / {len(samples):,}  (dropped {dropped:,} over-length)")
    return kept


if __name__ == "__main__":
    print("Loading datasets...")
    reasoning = load_crownelius(limit=2000)
    print(f"  Crownelius:  {len(reasoning):,} samples (pre-filter)")

    toolcalling = load_zake7749(limit=1000)
    print(f"  zake7749:    {len(toolcalling):,} samples (pre-filter)")

    gocode = load_gocode(limit=1500)
    print(f"  Go-Code:     {len(gocode):,} samples (pre-filter)")

    print()
    reasoning   = length_filter(reasoning,   "Crownelius")
    toolcalling = length_filter(toolcalling, "zake7749")
    gocode      = length_filter(gocode,      "Go-Code")

    combined = reasoning + toolcalling + gocode
    random.shuffle(combined)

    split = int(0.9 * len(combined))
    train = combined[:split]
    valid = combined[split:]

    print()
    write_jsonl(f"{DATA_OUT}/train.jsonl", train)
    write_jsonl(f"{DATA_OUT}/valid.jsonl", valid)
    print(f"\nTotal: {len(combined):,}  (train={len(train):,}, valid={len(valid):,})")
