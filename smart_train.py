"""
Adaptive LoRA training wrapper with per-category plateau detection.

Strategy:
  - Training runs in rounds of ROUND_ITERS iterations each.
  - After every round, each active category is evaluated on its own held-out
    eval split.
  - A category is "plateaued" when its eval loss improvement over the last
    PLATEAU_WINDOW rounds falls below PLATEAU_THRESHOLD.
  - Plateaued categories are removed from the training mix; their eval loss
    is still tracked but they no longer consume training budget.
  - Training stops when every category has plateaued OR total iterations
    exceed MAX_ITERS.

Category eval sets are written once at startup to:
  ./data/eval_<category>/test.jsonl
"""

import json
import os
import re
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

MODEL_PATH     = "./models/LFM2.5-1.2B-Thinking"
ADAPTER_PATH   = "./checkpoints/go_thinker_v1"
DATA_DIR       = "./data"
LOG_FILE       = "./checkpoints/smart_train_log.jsonl"

ROUND_ITERS    = 200      # training iterations per round
MAX_ITERS      = 2400     # hard ceiling across all rounds
MAX_SEQ_LEN    = 2048

BATCH_SIZE     = 4
GRAD_ACCUM     = 2
LEARNING_RATE  = 1e-4
NUM_LORA_LAYERS = 16
EVAL_BATCHES   = -1       # -1 = full eval split per category

PLATEAU_WINDOW    = 3     # rounds of history to consider
PLATEAU_THRESHOLD = 0.02  # min loss drop over window to NOT be plateaued
MIN_ROUNDS_BEFORE_PLATEAU = 3  # don't plateau-detect before this many rounds

SEED = 42
random.seed(SEED)

# Category sample budgets (pre-filter counts; actual kept after length filter)
CATEGORY_BUDGETS = {
    "reasoning":   2000,
    "toolcalling": 1000,
    "gocode":      1500,
}
EVAL_PER_CATEGORY = 100  # held-out samples per category for eval

# ─────────────────────────────────────────────────────────────────────────────
# Dataset loaders (same logic as prepare_dataset.py)
# ─────────────────────────────────────────────────────────────────────────────

_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    return _tokenizer


def within_length(sample):
    tok = get_tokenizer()
    text = tok.apply_chat_template(
        sample["messages"], tokenize=False, add_generation_prompt=False
    )
    return len(tok.encode(text)) <= MAX_SEQ_LEN


def _serialize_tool_calls(tool_calls):
    if tool_calls is None:
        return None
    if isinstance(tool_calls, np.ndarray):
        tool_calls = tool_calls.tolist()
    if not tool_calls:
        return None
    return json.dumps([dict(tc) if not isinstance(tc, dict) else tc for tc in tool_calls],
                      ensure_ascii=False)


def load_all_reasoning(limit):
    path = "./Crownelius/Opus-4.6-Reasoning-3300x/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(path)
    samples = []
    for _, row in df.iterrows():
        problem  = str(row["problem"]).strip()
        thinking = str(row["thinking"]).strip()
        solution = str(row["solution"]).strip()
        if not problem or not solution:
            continue
        assistant = f"<think>\n{thinking}\n</think>\n{solution}" if thinking else solution
        samples.append({"messages": [
            {"role": "user",      "content": problem},
            {"role": "assistant", "content": assistant},
        ]})
    random.shuffle(samples)
    return [s for s in samples[:limit] if within_length(s)]


def load_all_toolcalling(limit):
    path = ("./zake7749/Qwen-3.6-plus-agent-tool-calling-trajectory"
            "/data/train-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    df = df[df["score"] > 0.5]
    samples = []
    for _, row in df.iterrows():
        raw_msgs = row["messages"]
        if isinstance(raw_msgs, np.ndarray):
            raw_msgs = raw_msgs.tolist()
        messages = []
        for m in raw_msgs:
            m = dict(m)
            role      = m.get("role", "")
            content   = str(m.get("content") or "").strip()
            reasoning = str(m.get("reasoning_content") or "").strip()
            tool_calls = m.get("tool_calls")
            tool_call_id = m.get("tool_call_id")
            if role == "system":
                continue
            elif role == "user":
                msg_content = f"<tool_result>\n{content}\n</tool_result>" if tool_call_id else content
                messages.append({"role": "user", "content": msg_content})
            elif role == "assistant":
                tc_str = _serialize_tool_calls(tool_calls)
                body = f"<think>\n{reasoning}\n</think>\n" if reasoning else ""
                if tc_str:
                    body += f"<tool_call>\n{tc_str}\n</tool_call>"
                    if content:
                        body += f"\n{content}"
                else:
                    body += content
                messages.append({"role": "assistant", "content": body.strip()})
        roles = {m["role"] for m in messages}
        if "user" not in roles or "assistant" not in roles:
            continue
        samples.append({"messages": messages})
    random.shuffle(samples)
    return [s for s in samples[:limit] if within_length(s)]


def load_all_gocode(limit):
    import re as _re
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
                # Extract first comment block as description
                lines = code.splitlines()
                comment_lines = []
                for ln in lines:
                    s = ln.strip()
                    if s.startswith("//"):
                        comment_lines.append(s.lstrip("/ ").strip())
                    elif comment_lines:
                        break
                if comment_lines:
                    desc = " ".join(comment_lines)[:300]
                else:
                    m = _re.search(r"^(package|func|type)\s+(\w+)", code, _re.MULTILINE)
                    desc = f"{m.group(1)} {m.group(2)}" if m else "the following task"
                samples.append({"messages": [
                    {"role": "user",      "content": f"Write idiomatic Go code for: {desc}"},
                    {"role": "assistant", "content": f"```go\n{code}\n```"},
                ]})
        if len(samples) >= limit * 3:
            break
    random.shuffle(samples)
    return [s for s in samples[:limit] if within_length(s)]


LOADERS = {
    "reasoning":   load_all_reasoning,
    "toolcalling": load_all_toolcalling,
    "gocode":      load_all_gocode,
}

# ─────────────────────────────────────────────────────────────────────────────
# State
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CategoryState:
    name: str
    all_samples: list       # full filtered pool
    eval_samples: list      # held-out eval split
    train_samples: list     # remaining training pool
    loss_history: list = field(default_factory=list)
    plateaued: bool = False
    plateau_round: int = -1


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def write_jsonl(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def rebuild_train_valid(active_states):
    """Rebuild train.jsonl and valid.jsonl from currently active categories."""
    combined = []
    for state in active_states:
        combined.extend(state.train_samples)
    random.shuffle(combined)
    split = int(0.9 * len(combined))
    write_jsonl(f"{DATA_DIR}/train.jsonl", combined[:split])
    write_jsonl(f"{DATA_DIR}/valid.jsonl", combined[split:])
    return len(combined[:split]), len(combined[split:])


def run_training_round(round_num, iters, resume):
    """Run one round of mlx_lm.lora training."""
    cmd = [
        "mlx_lm.lora",
        "--model", MODEL_PATH,
        "--train",
        "--data", DATA_DIR,
        "--fine-tune-type", "lora",
        "--num-layers", str(NUM_LORA_LAYERS),
        "--batch-size", str(BATCH_SIZE),
        "--iters", str(iters),
        "--learning-rate", str(LEARNING_RATE),
        "--grad-accumulation-steps", str(GRAD_ACCUM),
        "--max-seq-length", str(MAX_SEQ_LEN),
        "--mask-prompt",
        "--grad-checkpoint",
        "--steps-per-report", "50",
        "--steps-per-eval", str(iters),   # eval only at end of round
        "--val-batches", "20",
        "--save-every", str(iters),       # save once at end of round
        "--adapter-path", ADAPTER_PATH,
        "--seed", str(SEED + round_num),
    ]
    if resume:
        cmd += ["--resume-adapter-file",
                f"{ADAPTER_PATH}/adapters.safetensors"]

    print(f"\n  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr

    # Parse final train loss from output
    train_losses = re.findall(r"Train loss ([\d.nan]+)", output)
    val_losses   = re.findall(r"Val loss ([\d.nan]+)",   output)

    train_loss = float(train_losses[-1]) if train_losses else float("nan")
    val_loss   = float(val_losses[-1])   if val_losses   else float("nan")

    # Print key lines from training output
    for line in output.splitlines():
        if any(kw in line for kw in ["Iter", "loss", "Error", "Traceback", "WARNING"]):
            print(f"    {line}")

    if result.returncode != 0:
        print(f"\nERROR: training round {round_num} failed (exit {result.returncode})")
        print(output[-2000:])
        sys.exit(1)

    return train_loss, val_loss


def eval_category(state: CategoryState) -> float:
    """Evaluate the current adapter on a category's held-out test split."""
    eval_dir = f"{DATA_DIR}/eval_{state.name}"
    write_jsonl(f"{eval_dir}/test.jsonl", state.eval_samples)

    cmd = [
        "mlx_lm.lora",
        "--model", MODEL_PATH,
        "--test",
        "--data", eval_dir,
        "--adapter-path", ADAPTER_PATH,
        "--max-seq-length", str(MAX_SEQ_LEN),
        "--test-batches", str(EVAL_BATCHES),
        "--mask-prompt",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr

    m = re.search(r"Test loss ([\d.nan]+)", output)
    if not m:
        print(f"    [WARN] Could not parse test loss for {state.name}")
        print(f"    {output[-500:]}")
        return float("nan")
    return float(m.group(1))


def is_plateaued(state: CategoryState, round_num: int) -> bool:
    if round_num < MIN_ROUNDS_BEFORE_PLATEAU:
        return False
    history = state.loss_history
    if len(history) < PLATEAU_WINDOW:
        return False
    window = history[-PLATEAU_WINDOW:]
    improvement = window[0] - window[-1]
    return improvement < PLATEAU_THRESHOLD


def log_round(round_num, total_iters, states, train_loss, val_loss):
    entry = {
        "round": round_num,
        "total_iters": total_iters,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "categories": {
            s.name: {
                "eval_loss": s.loss_history[-1] if s.loss_history else None,
                "plateaued": s.plateaued,
                "plateau_round": s.plateau_round,
            }
            for s in states
        },
    }
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Smart training — adaptive plateau detection")
    print("=" * 60)

    # ── Load all data once ──────────────────────────────────────────────────
    print("\n[1/3] Loading and filtering datasets...")
    states = []
    for name, budget in CATEGORY_BUDGETS.items():
        print(f"  Loading {name}...")
        all_samples = LOADERS[name](budget)
        random.shuffle(all_samples)
        eval_samples  = all_samples[:EVAL_PER_CATEGORY]
        train_samples = all_samples[EVAL_PER_CATEGORY:]
        print(f"    {len(all_samples):,} total  →  {len(eval_samples)} eval, "
              f"{len(train_samples):,} train")
        states.append(CategoryState(
            name=name,
            all_samples=all_samples,
            eval_samples=eval_samples,
            train_samples=train_samples,
        ))

    # ── Baseline eval before any training ──────────────────────────────────
    print("\n[2/3] Baseline eval (pre-training)...")
    # Need an initial adapter checkpoint for the eval command to load.
    # Run 1 iter just to create the adapter files.
    rebuild_train_valid([s for s in states])
    Path(ADAPTER_PATH).mkdir(parents=True, exist_ok=True)
    if not Path(f"{ADAPTER_PATH}/adapters.safetensors").exists():
        print("  Initialising adapter (1 iter)...")
        run_training_round(round_num=0, iters=1, resume=False)

    for state in states:
        loss = eval_category(state)
        state.loss_history.append(loss)
        print(f"  {state.name:>12}  baseline loss: {loss:.4f}")

    # ── Training loop ───────────────────────────────────────────────────────
    print("\n[3/3] Starting adaptive training loop...")
    print(f"  Round size: {ROUND_ITERS} iters  |  Max total: {MAX_ITERS} iters")
    print(f"  Plateau: < {PLATEAU_THRESHOLD} improvement over {PLATEAU_WINDOW} rounds\n")

    total_iters = 1   # already did 1 init iter
    round_num   = 1
    first_round = False  # init round already ran, next resumes

    while total_iters < MAX_ITERS:
        active = [s for s in states if not s.plateaued]
        if not active:
            print("\nAll categories plateaued. Stopping.")
            break

        print(f"\n{'─'*60}")
        print(f"  Round {round_num}  |  total iters so far: {total_iters}  "
              f"|  active: {[s.name for s in active]}")

        # Rebuild training data from active categories only
        n_train, n_valid = rebuild_train_valid(active)
        print(f"  Train mix: {n_train:,} samples  |  Valid: {n_valid:,} samples")

        # Run training round
        iters_this_round = min(ROUND_ITERS, MAX_ITERS - total_iters)
        train_loss, val_loss = run_training_round(
            round_num=round_num,
            iters=iters_this_round,
            resume=True,
        )
        total_iters += iters_this_round

        # Evaluate each category (including plateaued ones, for tracking)
        print(f"\n  Category eval after round {round_num}:")
        for state in states:
            loss = eval_category(state)
            state.loss_history.append(loss)
            delta = (state.loss_history[-2] - loss) if len(state.loss_history) >= 2 else 0.0
            status = ""
            if state.plateaued:
                status = "[plateaued]"
            elif is_plateaued(state, round_num):
                state.plateaued    = True
                state.plateau_round = round_num
                status = ">>> PLATEAU DETECTED — removing from training mix"
            print(f"    {state.name:>12}  loss: {loss:.4f}  (Δ {delta:+.4f})  {status}")

        log_round(round_num, total_iters, states, train_loss, val_loss)
        round_num += 1

    # ── Final summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training complete.  Total iters: {total_iters}")
    print(f"  Final category losses:")
    for state in states:
        if state.loss_history:
            baseline = state.loss_history[0]
            final    = state.loss_history[-1]
            pround   = f"round {state.plateau_round}" if state.plateaued else "still active"
            print(f"    {state.name:>12}  {baseline:.4f} → {final:.4f}  "
                  f"(Δ {baseline-final:+.4f})  [{pround}]")
    print(f"\n  Adapter saved to: {ADAPTER_PATH}/adapters.safetensors")
    print(f"  Training log:     {LOG_FILE}")
    print(f"\n  Next step: python merge_and_convert.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
