#!/bin/bash
# Serve the fine-tuned model via an OpenAI-compatible API on localhost:8080
#
# Test with:
#   curl http://localhost:8080/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#       "model": "go-thinker",
#       "messages": [{"role":"user","content":"Write a concurrent rate limiter in Go with backoff"}],
#       "max_tokens": 1024
#     }'
set -euo pipefail

VENV=~/ml_studio
MODEL="./models/go_thinker_merged"
PORT=8080

cd "$(dirname "$0")"
source "$VENV/bin/activate"

if [[ ! -f "$MODEL/model.safetensors" ]]; then
    echo "Merged model not found at $MODEL"
    echo "Run: bash train.sh  (or just: python merge_and_convert.py)"
    exit 1
fi

echo "Starting go-thinker on http://localhost:${PORT}"
echo "Press Ctrl+C to stop."
echo ""

mlx_lm.server \
    --model "$MODEL" \
    --port "$PORT" \
    --host "127.0.0.1"
