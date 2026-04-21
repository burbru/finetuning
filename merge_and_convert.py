"""
Phase 3: Fuse LoRA adapter → HF weights → f16 GGUF → Q5_K_M GGUF → Ollama.

Steps:
  1. mlx_lm.fuse          — merges adapter into base weights (safetensors)
  2. convert_hf_to_gguf   — converts merged HF model to f16 GGUF
                            (llama.cpp supports Lfm2ForCausalLM natively)
  3. llama_model_quantize — quantizes f16 → Q5_K_M via llama-cpp-python bindings
                            (no llama-quantize binary or cmake required)
  4. Updates Modelfile    — points FROM at the Q5_K_M GGUF
"""

import os
import sys
import subprocess
from pathlib import Path

BASE_MODEL   = "./models/LFM2.5-1.2B-Thinking"
ADAPTER_PATH = "./checkpoints/go_thinker_v1"
MERGED_PATH  = "./models/go_thinker_merged"
GGUF_F16     = "./models/go_thinker_f16.gguf"
GGUF_Q5      = "./models/go_thinker_q5km.gguf"
MODELFILE    = "./Modelfile"
LLAMA_CPP    = os.path.expanduser("~/llama.cpp")


def run(cmd, **kwargs):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    subprocess.run(cmd, check=True, **kwargs)


# ─── Step 1: Fuse LoRA adapter ───────────────────────────────────────────────

def fuse_adapter():
    print("\n=== Step 1: Fusing LoRA adapter ===")
    os.makedirs("./models", exist_ok=True)
    run([
        "mlx_lm.fuse",
        "--model",        BASE_MODEL,
        "--adapter-path", ADAPTER_PATH,
        "--save-path",    MERGED_PATH,
        "--dequantize",
    ])
    size = sum(f.stat().st_size for f in Path(MERGED_PATH).rglob("*") if f.is_file()) / 1e9
    print(f"Merged model: {MERGED_PATH}  ({size:.2f} GB)")


# ─── Step 2: Convert merged model to f16 GGUF ────────────────────────────────

def convert_to_f16_gguf():
    print("\n=== Step 2: Converting to f16 GGUF ===")
    convert_script = Path(LLAMA_CPP) / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        print(f"  Cloning llama.cpp to {LLAMA_CPP}...")
        run(["git", "clone", "--depth=1",
             "https://github.com/ggerganov/llama.cpp.git", LLAMA_CPP])

    run([
        sys.executable, str(convert_script),
        MERGED_PATH,
        "--outfile", GGUF_F16,
        "--outtype", "f16",
    ])
    size = Path(GGUF_F16).stat().st_size / 1e9
    print(f"f16 GGUF: {GGUF_F16}  ({size:.2f} GB)")


# ─── Step 3: Quantize f16 GGUF → Q5_K_M ─────────────────────────────────────

def quantize_to_q5km():
    print("\n=== Step 3: Quantizing f16 → Q5_K_M ===")
    from llama_cpp import llama_cpp

    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q5_K_M
    params.nthread = 0   # use all cores
    params.pure = False  # allow mixed precision for embeddings

    ret = llama_cpp.llama_model_quantize(
        GGUF_F16.encode(),
        GGUF_Q5.encode(),
        params,
    )
    if ret != 0:
        sys.exit(f"Quantization failed with code {ret}")

    size = Path(GGUF_Q5).stat().st_size / 1e9
    print(f"Q5_K_M GGUF: {GGUF_Q5}  ({size:.2f} GB)")


# ─── Step 4: Update Modelfile ─────────────────────────────────────────────────

def update_modelfile():
    print(f"\n=== Step 4: Updating Modelfile → {GGUF_Q5} ===")
    text = Path(MODELFILE).read_text()
    lines = []
    for line in text.splitlines():
        lines.append(f"FROM {GGUF_Q5}" if line.strip().startswith("FROM ") else line)
    Path(MODELFILE).write_text("\n".join(lines) + "\n")
    print("  Modelfile updated.")


# ─── Validate ────────────────────────────────────────────────────────────────

def validate():
    print("\n=== Validation ===")
    checks = {
        MERGED_PATH + "/model.safetensors": "Merged weights",
        GGUF_F16:  "f16 GGUF",
        GGUF_Q5:   "Q5_K_M GGUF",
    }
    ok = True
    for path, label in checks.items():
        p = Path(path)
        if p.exists() and p.stat().st_size > 1e6:
            print(f"  ✓ {label}: {path}  ({p.stat().st_size/1e9:.2f} GB)")
        else:
            print(f"  ✗ {label} MISSING: {path}")
            ok = False
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    fuse_adapter()
    convert_to_f16_gguf()
    quantize_to_q5km()
    update_modelfile()
    validate()
    print("\n✓ Done.  Next: ollama create go-thinker -f Modelfile")
