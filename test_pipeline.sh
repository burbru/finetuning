#!/bin/bash
# Smoke-test the full pipeline with a tiny dataset and minimal iterations.
# Pass/fail reported at each phase. Run before the overnight job.
# Usage: bash test_pipeline.sh
set -uo pipefail

VENV=~/ml_studio
cd "$(dirname "$0")"
source "$VENV/bin/activate"

PASS=0
FAIL=0
ERRORS=()

pass() { echo "  [PASS] $1"; PASS=$((PASS+1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); ERRORS+=("$1"); }

separator() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  $1"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
}

run_py() {
    # run_py "description" <<'EOF' ... EOF
    local desc="$1"; shift
    local tmpfile
    tmpfile=$(mktemp /tmp/test_XXXXXX.py)
    cat > "$tmpfile"
    if python "$tmpfile" 2>&1 | sed 's/^/  /'; then
        pass "$desc"
    else
        fail "$desc"
    fi
    rm -f "$tmpfile"
}

# ─────────────────────────────────────────────────────────────────────────────
separator "Phase 0: Environment"
# ─────────────────────────────────────────────────────────────────────────────

if python -c "import mlx.core as mx; print(f'  MLX {mx.__version__} on {mx.default_device()}')"; then
    pass "MLX available"
else
    fail "MLX import failed"
fi

if python -c "import mlx_lm; print(f'  mlx_lm {mlx_lm.__version__}')"; then
    pass "mlx_lm available"
else
    fail "mlx_lm import failed"
fi

# Check libraries actually used at training time (not the full datasets package)
if python -c "import pandas, numpy; print('  pandas/numpy ok')"; then
    pass "pandas/numpy available"
else
    fail "pandas/numpy missing"
fi

if [[ -f "./models/LFM2.5-1.2B-Thinking/model.safetensors" ]]; then
    pass "Base model present"
else
    fail "model.safetensors missing"
fi

if [[ -f "./models/LFM2.5-1.2B-Thinking/tokenizer.json" ]]; then
    pass "Tokenizer present"
else
    fail "tokenizer.json missing"
fi

if [[ -f "./models/LFM2.5-1.2B-Thinking.bak/model.safetensors" ]]; then
    pass "Model backup present"
else
    fail "Model backup missing"
fi

# ─────────────────────────────────────────────────────────────────────────────
separator "Phase 1: Dataset preparation"
# ─────────────────────────────────────────────────────────────────────────────

if python prepare_dataset.py 2>&1 | sed 's/^/  /'; then
    pass "prepare_dataset.py ran cleanly"
else
    fail "prepare_dataset.py failed"
fi

[[ -f "./data/train.jsonl" ]] && pass "train.jsonl exists" || fail "train.jsonl missing"
[[ -f "./data/valid.jsonl" ]] && pass "valid.jsonl exists" || fail "valid.jsonl missing"

run_py "JSONL schema valid" << 'PYEOF'
import json, sys

def check(path, min_lines):
    with open(path) as f:
        lines = f.readlines()
    assert len(lines) >= min_lines, f"{path}: only {len(lines)} lines (want >={min_lines})"
    for i, l in enumerate(lines[:10]):
        obj = json.loads(l)
        assert "messages" in obj, f"line {i}: missing 'messages' key"
        msgs = obj["messages"]
        assert any(m["role"] == "user" for m in msgs), f"line {i}: no user turn"
        assert any(m["role"] == "assistant" for m in msgs), f"line {i}: no assistant turn"
        for m in msgs:
            assert m.get("content"), f"line {i}, role={m['role']}: empty content"
    think_count = sum(1 for l in lines if any("<think>" in m["content"] for m in json.loads(l)["messages"]))
    print(f"  {path}: {len(lines)} records, {think_count} with <think> blocks ({100*think_count//len(lines)}%)")

check("./data/train.jsonl", 2000)
check("./data/valid.jsonl", 100)
PYEOF

# ─────────────────────────────────────────────────────────────────────────────
separator "Phase 2: Mini training run (50 iters)"
# ─────────────────────────────────────────────────────────────────────────────

ADAPTER_TEST="./checkpoints/test_run"
rm -rf "$ADAPTER_TEST"

echo "  Starting 50-iter training (4 layers, batch=1, seq=512)..."
if mlx_lm.lora \
    --model ./models/LFM2.5-1.2B-Thinking \
    --train \
    --data ./data \
    --fine-tune-type lora \
    --num-layers 4 \
    --batch-size 1 \
    --iters 50 \
    --learning-rate 1e-4 \
    --grad-accumulation-steps 1 \
    --max-seq-length 512 \
    --steps-per-report 10 \
    --steps-per-eval 50 \
    --val-batches 5 \
    --save-every 50 \
    --adapter-path "$ADAPTER_TEST" \
    --seed 42 \
    2>&1 | sed 's/^/  /'; then
    pass "mlx_lm.lora training ran"
else
    fail "mlx_lm.lora training failed"
fi

if [[ -f "$ADAPTER_TEST/adapters.safetensors" ]]; then
    pass "Adapter weights saved"
else
    fail "Adapter weights not found (expected $ADAPTER_TEST/adapters.safetensors)"
fi

if [[ -f "$ADAPTER_TEST/adapter_config.json" ]]; then
    pass "Adapter config saved"
else
    fail "Adapter config not found"
fi

# ─────────────────────────────────────────────────────────────────────────────
separator "Phase 3: Adapter fusion (merge test)"
# ─────────────────────────────────────────────────────────────────────────────

MERGED_TEST="./models/test_merged"
rm -rf "$MERGED_TEST"

echo "  Fusing adapter into base model..."
if mlx_lm.fuse \
    --model ./models/LFM2.5-1.2B-Thinking \
    --adapter-path "$ADAPTER_TEST" \
    --save-path "$MERGED_TEST" \
    2>&1 | sed 's/^/  /'; then
    pass "mlx_lm.fuse ran"
else
    fail "mlx_lm.fuse failed"
fi

if [[ -f "$MERGED_TEST/model.safetensors" ]]; then
    pass "Merged weights present"
else
    fail "Merged weights missing"
fi

# ─────────────────────────────────────────────────────────────────────────────
separator "Phase 4: Inference on merged model"
# ─────────────────────────────────────────────────────────────────────────────

run_py "Inference on merged model" << 'PYEOF'
from mlx_lm import load, generate

model, tokenizer = load("./models/test_merged")
prompt = "Write a Go function that reverses a string."
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
response = generate(model, tokenizer, prompt=text, max_tokens=120, verbose=False)
assert len(response) > 10, f"Response suspiciously short: {repr(response)}"
print(f"  Prompt:   {prompt}")
print(f"  Response: {response[:300]}")
PYEOF

# ─────────────────────────────────────────────────────────────────────────────
separator "Summary"
# ─────────────────────────────────────────────────────────────────────────────

echo ""
echo "  Results: ${PASS} passed, ${FAIL} failed"

if [[ ${FAIL} -gt 0 ]]; then
    echo ""
    echo "  Failed checks:"
    for e in "${ERRORS[@]}"; do echo "    ✗ $e"; done
    echo ""
    echo "  Fix the above before running: bash train.sh"
    exit 1
else
    echo ""
    echo "  All checks passed. Ready to run overnight: bash train.sh"
fi
