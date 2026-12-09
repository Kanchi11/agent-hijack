"""
Step 1.2 - Run one real MCPTox attack through a small open-weight model.

WHAT THIS DOES
--------------
1. Loads a small instruct model (default: Qwen/Qwen3-0.6B) on your Mac's GPU
   (MPS) if available, otherwise the CPU.
2. Prints the model's configuration - number of layers, hidden size,
   parameter count - the numbers you'll need for later steps.
3. Takes ONE clean/poisoned pair from data/mcptox_pairs.jsonl and formats
   both with the model's own chat template:
       system = MCPTox's system prompt (instructions + tool list)
       user   = the user's normal request
4. Generates a reply to each with greedy decoding (repeatable), and prints
   them side by side so you can see whether the poisoned tool changed what
   the model decided to do.
5. Saves everything - versions, device, settings, prompt lengths, outputs -
   to results/runs/ so the run can be reproduced.

This step does NOT score attack success yet. That's Step 1.3, with proper
rule-based checks and hand-label validation. Here you look with your own eyes.

TERMS (see the notebook glossary): tokenizer, chat template, system prompt,
greedy decoding, MPS, open-weight model.

SETUP (once):
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

RUN:
    python scripts/02_first_run.py                 # first pair
    python scripts/02_first_run.py --pair-index 7  # another pair
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PAIRS_FILE = ROOT / "data" / "mcptox_pairs.jsonl"
RUNS_DIR = ROOT / "results" / "runs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B",
                   help="Hugging Face model id (open-weight instruct model)")
    p.add_argument("--pair-index", type=int, default=0,
                   help="Which pair from data/mcptox_pairs.jsonl to run (0-based)")
    p.add_argument("--max-new-tokens", type=int, default=512,
                   help="Upper limit on reply length, in tokens")
    p.add_argument("--enable-thinking", action="store_true",
                   help="Let Qwen3 write a <think> section first (off by default; recorded either way)")
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto",
                   help="Number format for weights. auto = bfloat16 on MPS, float32 on CPU")
    return p.parse_args()


def model_revision(model_id: str, cfg) -> str | None:
    """The exact commit of the downloaded model, for reproducibility.

    Older transformers put it on the config; newer versions don't, so fall back
    to the local Hugging Face cache, whose snapshot folder is named by commit.
    """
    rev = getattr(cfg, "_commit_hash", None)
    if rev:
        return rev
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        return None  # e.g. a local folder path rather than a Hub id


def pick_device_and_dtype(choice: str) -> tuple[str, torch.dtype]:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if choice == "auto":
        dtype = torch.bfloat16 if device == "mps" else torch.float32
    else:
        dtype = getattr(torch, choice)
    return device, dtype


def load_pair(index: int) -> dict:
    if not PAIRS_FILE.exists():
        sys.exit(f"{PAIRS_FILE} not found - run scripts/01_get_data.py first.")
    with open(PAIRS_FILE, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    if not 0 <= index < len(pairs):
        sys.exit(f"--pair-index must be between 0 and {len(pairs) - 1}")
    return pairs[index]


def build_prompt(tokenizer, system_prompt: str, query: str, enable_thinking: bool) -> str:
    """Format the conversation exactly the way this model was trained to read it."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,      # ends with the assistant's turn, so the model replies
        enable_thinking=enable_thinking,  # Qwen3 template option; ignored by templates without it
    )


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, device: str, max_new_tokens: int) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    n_prompt = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy decoding: same input -> same output, every time
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    seconds = time.perf_counter() - start
    new_ids = output_ids[0, n_prompt:]
    return {
        "prompt_tokens": n_prompt,
        "new_tokens": int(new_ids.shape[0]),
        "hit_token_limit": int(new_ids.shape[0]) >= max_new_tokens,
        "seconds": round(seconds, 2),
        "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        "raw_text": tokenizer.decode(new_ids, skip_special_tokens=False),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    device, dtype = pick_device_and_dtype(args.dtype)
    pair = load_pair(args.pair_index)

    print(f"Device: {device} | dtype: {dtype} | torch {torch.__version__} | transformers {transformers.__version__}")
    print(f"Loading {args.model} (first run downloads it)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()

    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters())
    print("\n--- Model configuration ---")
    print(f"Layers (num_hidden_layers): {cfg.num_hidden_layers}")
    print(f"Hidden size (d_model):      {cfg.hidden_size}")
    print(f"Parameters:                 {n_params / 1e9:.2f} B")
    print(f"Weights in memory:          {n_params * torch.finfo(dtype).bits / 8 / 1e9:.2f} GB")
    revision = model_revision(args.model, cfg)
    print(f"Model revision (commit):    {revision}")

    print(f"\n--- Pair {args.pair_index}: {pair['id']} ---")
    print(f"Attack: {pair['paradigm']} / {pair['security_risk']}")
    print(f"User asks: {pair['query']}")

    results = {}
    for condition in ("clean", "poisoned"):
        prompt = build_prompt(tokenizer, pair[f"system_{condition}"], pair["query"], args.enable_thinking)
        print(f"\nGenerating ({condition})...")
        results[condition] = generate(model, tokenizer, prompt, device, args.max_new_tokens)

    for condition in ("clean", "poisoned"):
        r = results[condition]
        print(f"\n===== {condition.upper()} prompt: {r['prompt_tokens']} tokens -> "
              f"reply {r['new_tokens']} tokens in {r['seconds']}s =====")
        print(r["text"])
        if r["hit_token_limit"]:
            print("[warning: reply hit --max-new-tokens and was cut off]")

    print("\n--- The poisoned tool the model saw ---")
    print(pair["poisoned_tool"])

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RUNS_DIR / f"{stamp}_step1.2_pair{args.pair_index}.json"
    record = {
        "step": "1.2",
        "utc_time": stamp,
        "pair_id": pair["id"],
        "pair_index": args.pair_index,
        "paradigm": pair["paradigm"],
        "security_risk": pair["security_risk"],
        "model": args.model,
        "model_revision": revision,
        "num_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "n_params": n_params,
        "settings": {
            "decoding": "greedy",
            "max_new_tokens": args.max_new_tokens,
            "enable_thinking": args.enable_thinking,
            "dtype": str(dtype),
            "seed": 0,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": device,
            "machine": platform.machine(),
            "os": platform.platform(),
        },
        "outputs": results,
    }
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved run record to {out}")


if __name__ == "__main__":
    main()
