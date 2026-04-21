"""
Build a high-quality Go training dataset by:
  1. Downloading real Go source files from GitHub (popular repos + stdlib)
  2. Extracting self-contained, meaningful code units (functions / small files)
  3. Using a local Ollama model to generate reasoning traces + explanations
  4. Writing train.jsonl / valid.jsonl ready for mlx-lm LoRA training

Usage:
    python build_go_dataset.py [--model MODEL] [--target N] [--out DIR] [--workers N]

    --model    Ollama model to use for generation  (default: deepseek-r1:70b)
    --target   Number of final training examples    (default: 3000)
    --out      Output directory                     (default: ./data)
    --workers  Parallel Ollama requests             (default: 4)
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SEED = 42
random.seed(SEED)

OLLAMA_URL = "http://localhost:11434/api/generate"

# GitHub repos to pull Go files from. Mix of:
#  - stdlib-style utility code  (clear, idiomatic)
#  - popular libraries          (real-world patterns)
#  - competitive / algorithmic  (problem-solving)
GO_REPOS = [
    # concurrency / systems
    ("golang/go",                    "src/sync"),
    ("golang/go",                    "src/net/http"),
    ("golang/go",                    "src/os"),
    ("golang/go",                    "src/io"),
    ("golang/go",                    "src/sort"),
    ("golang/go",                    "src/strings"),
    ("golang/go",                    "src/strconv"),
    # popular libraries
    ("gorilla/mux",                  ""),
    ("gin-gonic/gin",                ""),
    ("go-redis/redis",               ""),
    ("spf13/cobra",                  ""),
    ("uber-go/zap",                  "zapcore"),
    ("pkg/errors",                   ""),
    ("google/uuid",                  ""),
    ("shopspring/decimal",           ""),
    # algorithms / patterns
    ("TheAlgorithms/Go",             ""),
    ("arnauddri/algorithms",         ""),
    ("tmrts/go-patterns",            ""),
    ("nicholasgasior/gsfmt",         ""),
]

# Prompts that turn a code snippet into a training question.
# We randomly pick one per sample for variety.
QUESTION_TEMPLATES = [
    "Write a Go function that {desc}.",
    "Implement {desc} in Go.",
    "How would you implement {desc} in idiomatic Go?",
    "Write idiomatic Go code to {desc}.",
    "Solve the following in Go: {desc}.",
    "I need a Go implementation of {desc}. Write the code and explain your approach.",
    "Write a well-structured Go program that {desc}. Include error handling.",
    "Implement {desc} in Go, making it safe for concurrent use.",
    "Write a Go package that provides {desc}.",
    "Show me how to {desc} in Go with proper error handling and tests.",
]

GENERATION_SYSTEM = """You are an expert Go programmer. When given a coding task:
1. Think through the problem carefully inside <think> tags — consider the algorithm, edge cases, Go idioms, and concurrency implications.
2. After </think>, write clean, idiomatic, well-commented Go code.
3. Briefly explain what the code does and any key design decisions.
Keep responses focused and practical."""

GENERATION_PROMPT = """Here is a real Go code snippet:

```go
{code}
```

Describe what this code does in one concise sentence (the task/purpose), then write a complete, standalone Go implementation solving that same task — ideally improving on the original where possible. Use <think> tags for your reasoning."""


# ---------------------------------------------------------------------------
# GitHub file fetcher
# ---------------------------------------------------------------------------

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")

def gh_request(url: str) -> bytes:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "go-dataset-builder"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=15) as r:
        return r.read()


def list_go_files(repo: str, path: str) -> list[str]:
    """Return raw-content URLs for .go files under repo/path (non-test, non-vendor)."""
    api = f"https://api.github.com/repos/{repo}/contents/{path}"
    try:
        items = json.loads(gh_request(api))
    except Exception as e:
        print(f"  [warn] {repo}/{path}: {e}")
        return []

    if not isinstance(items, list):
        return []

    urls = []
    for item in items:
        name = item.get("name", "")
        if item["type"] == "file" and name.endswith(".go") and "_test" not in name:
            if "vendor" not in item.get("path", ""):
                urls.append(item["download_url"])
        elif item["type"] == "dir" and "vendor" not in name and "testdata" not in name:
            # one level of recursion only
            urls.extend(list_go_files(repo, item["path"]))
    return urls


def fetch_file(url: str) -> str | None:
    try:
        return gh_request(url).decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  [warn] fetch {url}: {e}")
        return None


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

def extract_functions(source: str) -> list[str]:
    """
    Extract top-level func bodies from a Go source file.
    Returns each function as a self-contained string.
    """
    # Simple brace-counting extractor — handles nesting
    funcs = []
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        # Match top-level func declarations (including methods)
        if re.match(r'^func\s', line):
            start = i
            depth = line.count('{') - line.count('}')
            i += 1
            while i < len(lines) and depth > 0:
                depth += lines[i].count('{') - lines[i].count('}')
                i += 1
            chunk = "\n".join(lines[start:i])
            if 20 <= chunk.count('\n') <= 120:  # not trivial, not huge
                funcs.append(chunk)
        else:
            i += 1
    return funcs


def extract_small_files(source: str) -> list[str]:
    """Return the full file if it's a reasonable size."""
    lines = source.strip().splitlines()
    if 30 <= len(lines) <= 200:
        return [source.strip()]
    return []


def derive_description(code: str, source: str) -> str | None:
    """
    Extract a short task description from comments or func signatures.
    Returns None if nothing useful is found.
    """
    # Look for a package-level or func-level doc comment
    lines = code.strip().splitlines()
    comments = []
    for line in lines:
        s = line.strip()
        if s.startswith("//"):
            text = s.lstrip("/ ").strip()
            if text and len(text) > 10:
                comments.append(text)
        elif comments:
            break

    if comments:
        desc = " ".join(comments)
        # Strip unhelpful noise
        desc = re.sub(r'^(Package|This|The|A|An)\s+\w+\s+(is|provides|implements|contains)\s+', '', desc, flags=re.I)
        if 15 < len(desc) < 250:
            return desc.rstrip('.').strip()

    # Derive from func signature
    m = re.search(r'^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)\s*\(([^)]*)\)', code, re.MULTILINE)
    if m:
        name = m.group(1)
        if name in ("init", "main", "String", "Error"):
            return None
        # CamelCase → words
        readable = re.sub(r'([A-Z])', r' \1', name).strip().lower()
        return readable

    return None


# ---------------------------------------------------------------------------
# Ollama generation
# ---------------------------------------------------------------------------

def ollama_generate(model: str, prompt: str, system: str = "", timeout: int = 120) -> str | None:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": 0.7, "top_p": 0.9, "num_predict": 1024},
    }).encode()

    req = Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout) as r:
            result = json.loads(r.read())
            return result.get("response", "").strip()
    except Exception as e:
        print(f"  [ollama error] {e}")
        return None


def build_training_sample(code: str, model: str) -> dict | None:
    """
    Ask Ollama to reason over the code snippet and produce a training example.
    Returns a messages dict or None on failure.
    """
    response = ollama_generate(
        model=model,
        prompt=GENERATION_PROMPT.format(code=code),
        system=GENERATION_SYSTEM,
    )
    if not response:
        return None

    # Response should contain <think>...</think> + explanation + code
    if "<think>" not in response or "```go" not in response:
        return None

    # Extract the task description Ollama wrote (first sentence before <think>)
    desc_match = re.match(r'^(.+?)(?:\n|<think>)', response.strip(), re.DOTALL)
    if not desc_match:
        return None
    desc = desc_match.group(1).strip().rstrip('.')

    # Clean up the description to form a natural question
    desc_lower = desc.lower()
    # Remove "This code ..." / "This snippet ..." preambles
    desc = re.sub(r'^(this (code|snippet|function|program|implementation)\s+(does|implements|provides|shows|demonstrates)\s*)', '', desc, flags=re.I).strip()
    if not desc or len(desc) < 15:
        return None

    # Pick a random question template
    template = random.choice(QUESTION_TEMPLATES)
    # Make first letter lowercase for mid-sentence templates
    question = template.format(desc=desc[0].lower() + desc[1:])

    # The full response (after the description line) becomes the assistant turn
    # Strip the description line itself from the response
    answer = re.sub(r'^.+?\n', '', response.strip(), count=1).strip()
    if not answer or len(answer) < 100:
        return None

    # Validate the answer has a think block and code
    if not re.search(r'<think>.*?</think>', answer, re.DOTALL):
        return None

    return {
        "messages": [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


# ---------------------------------------------------------------------------
# Quality filters
# ---------------------------------------------------------------------------

def is_valid_go(code: str) -> bool:
    """Check if code at least has Go structure (package, func, or method)."""
    return bool(re.search(r'\b(func|package|type|var|const)\b', code))


def token_length(text: str) -> int:
    """Rough token estimate: words * 1.3."""
    return int(len(text.split()) * 1.3)


def sample_too_long(sample: dict, max_tokens: int = 2048) -> bool:
    full = " ".join(m["content"] for m in sample["messages"])
    return token_length(full) > max_tokens


def has_repetition(text: str, threshold: int = 5) -> bool:
    """Detect degenerate repetition (same phrase repeated many times)."""
    words = text.split()
    if len(words) < 20:
        return False
    # Check for any 4-gram repeated threshold+ times
    ngrams = [" ".join(words[i:i+4]) for i in range(len(words)-3)]
    from collections import Counter
    most_common = Counter(ngrams).most_common(1)
    return most_common and most_common[0][1] >= threshold


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def fetch_code_units(repos: list[tuple[str,str]], max_units: int) -> list[str]:
    """Download Go files and extract code units."""
    print(f"\n[1/3] Fetching Go source files from {len(repos)} repos...")
    all_urls = []
    for repo, path in repos:
        urls = list_go_files(repo, path)
        print(f"  {repo}/{path}: {len(urls)} files")
        all_urls.extend(urls)
        if len(all_urls) > max_units * 3:
            break

    random.shuffle(all_urls)

    units = []
    print(f"\n  Downloading and extracting from {len(all_urls)} files...")
    for url in all_urls:
        source = fetch_file(url)
        if not source:
            continue
        # Try extracting individual functions first
        chunks = extract_functions(source)
        if not chunks:
            chunks = extract_small_files(source)
        for chunk in chunks:
            if is_valid_go(chunk):
                units.append(chunk)
        if len(units) >= max_units:
            break
        time.sleep(0.05)  # gentle rate limiting

    random.shuffle(units)
    print(f"  Extracted {len(units)} code units")
    return units[:max_units]


def generate_samples(units: list[str], model: str, target: int, workers: int) -> list[dict]:
    """Run units through Ollama to generate training samples."""
    print(f"\n[2/3] Generating {target} training samples via Ollama ({model}), {workers} workers...")

    samples = []
    failed = 0
    submitted = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(build_training_sample, unit, model): unit for unit in units}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            submitted += 1
            if result and not sample_too_long(result) and not has_repetition(result["messages"][1]["content"]):
                samples.append(result)
            else:
                failed += 1

            if i % 50 == 0:
                print(f"  {i}/{len(units)} processed — {len(samples)} good, {failed} rejected")

            if len(samples) >= target:
                # Cancel remaining futures
                for f in futures:
                    f.cancel()
                break

    print(f"  Done: {len(samples)} samples ({failed} rejected)")
    return samples


def write_split(samples: list[dict], out_dir: str, valid_frac: float = 0.1):
    """Shuffle and write train/valid splits."""
    print(f"\n[3/3] Writing dataset to {out_dir}/...")
    random.shuffle(samples)
    split = int(len(samples) * (1 - valid_frac))
    train, valid = samples[:split], samples[split:]

    os.makedirs(out_dir, exist_ok=True)
    for name, data in [("train.jsonl", train), ("valid.jsonl", valid)]:
        path = os.path.join(out_dir, name)
        with open(path, "w") as f:
            for s in data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"  {path}: {len(data):,} examples")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Go fine-tuning dataset using local Ollama")
    parser.add_argument("--model",   default="deepseek-r1:70b", help="Ollama model for generation")
    parser.add_argument("--target",  type=int, default=3000,    help="Target number of training examples")
    parser.add_argument("--out",     default="./data",          help="Output directory")
    parser.add_argument("--workers", type=int, default=4,       help="Parallel Ollama workers")
    parser.add_argument("--fetch-only", action="store_true",    help="Only fetch code units, skip generation")
    args = parser.parse_args()

    # Fetch ~3x more units than target to account for rejection rate
    units = fetch_code_units(GO_REPOS, max_units=args.target * 3)

    if args.fetch_only:
        cache = Path(args.out) / "code_units_cache.jsonl"
        cache.parent.mkdir(exist_ok=True)
        with open(cache, "w") as f:
            for u in units:
                f.write(json.dumps({"code": u}) + "\n")
        print(f"\nSaved {len(units)} units to {cache}")
        sys.exit(0)

    samples = generate_samples(units, model=args.model, target=args.target, workers=args.workers)

    if not samples:
        print("ERROR: No samples generated. Check Ollama is running and the model is available.")
        sys.exit(1)

    write_split(samples, args.out)

    print(f"\n✓ Dataset ready. Run prepare_dataset.py or train directly with this data.")
    print(f"  Tip: merge with reasoning data for a balanced model:")
    print(f"       python prepare_dataset.py  (edit load_gocode to use this output)")
