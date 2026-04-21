#!/bin/bash
set -e

# Install Python 3.11+ via pyenv (cleaner than system Python)
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"

if ! command -v pyenv &> /dev/null; then
    git clone https://github.com/pyenv/pyenv.git ~/.pyenv
    cd ~/.pyenv && src/configure && make -C src && cd -
fi

eval "$(pyenv init -)"
pyenv install -s 3.11.9
pyenv local 3.11.9

# Create isolated venv
python -m venv ~/ml_studio
source ~/ml_studio/bin/activate

# Core ML stack for Apple Silicon
pip install --upgrade pip setuptools wheel

# MLX ecosystem (this is the foundation)
pip install mlx mlx-lm

# Dataset & training utilities
pip install datasets transformers huggingface-hub peft tiktoken numpy pandas tqdm

# Quantization & conversion (for GGUF)
pip install llama-cpp-python

# Optional but useful: tensorboard, wandb for monitoring
pip install tensorboard

# Verification
python -c "
import mlx.core as mx
print(f'MLX available: {mx.__version__}')
print(f'Device: {mx.default_device()}')
"

echo "✓ Environment ready at ~/ml_studio"