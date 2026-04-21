#!/bin/bash
# Full fine-tuning pipeline: prepare → train → merge → serve
# Run from the finetuning/ directory: bash train.sh
set -euo pipefail

VENV=~/ml_studio
cd "$(dirname "$0")"

echo "=== Activating environment ==="
source "$VENV/bin/activate"

echo ""
echo "=== Phase 1: Prepare datasets ==="
python prepare_dataset.py

echo ""
echo "=== Phase 2: Adaptive LoRA fine-tuning ==="
python smart_train.py

echo ""
echo "=== Phase 3: Merge adapter + convert to GGUF ==="
python merge_and_convert.py

echo ""
echo "=== Phase 4: Register with Ollama ==="
ollama create go-thinker -f Modelfile

echo ""
echo "=== Done! Test with: ==="
echo "  ollama run go-thinker 'Write a concurrent rate limiter in Go with backoff'"
