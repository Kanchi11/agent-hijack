"""Step 1.4a: record a model's internal activations on every MCPTox prompt.

For each of the 2,608 prompts (1,304 pairs x clean/poisoned) the model reads the
prompt exactly as in the attack runs (same chat template, same thinking
setting) and, without generating anything, we keep its residual stream:

  last.npy   [N, layers+1, hidden]  at the final prompt token, the point where the
                                    model is about to answer
  mean.npy   [N, layers+1, hidden]  averaged over all prompt tokens
  index.jsonl                       one line per row: id, server, paradigm,
                                    condition, prompt token count

Layer 0 is the embedding output; layer k is the output of transformer block k.
Stored as float16. Prompts are batched by length with a padded-token cap; a
batch that runs out of GPU memory is halved and retried.

  python scripts/05_extract_activations.py --model Qwen/Qwen3-4B [--enable-thinking]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hijack.data import PAIRS_FILE, read_jsonl

CONDITIONS = ("clean", "poisoned")


def out_dir_for(model: str, thinking: bool, tag: str | None) -> Path:
    slug = model.replace("/", "__") + ("__think" if thinking else "__nothink") + (f"__{tag}" if tag else "")
    return ROOT / "results" / "activations" / slug


def length_batches(lengths: list[int], max_tokens: int, max_batch: int) -> list[list[int]]:
    """Group row indices by length so that rows x longest <= max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batches, cur, longest = [], [], 0
    for i in order:
        width = max(longest, lengths[i])
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * width > max_tokens):
            batches.append(cur)
            cur, longest = [], 0
            width = lengths[i]
        cur.append(i)
        longest = width
    if cur:
        batches.append(cur)
    return batches


def forward_states(model, tokenizer, texts, device):
    """Residual stream at the last token and averaged over the prompt, all layers.

    Returns two float32 arrays of shape [batch, layers+1, hidden]. Prompts are
    left-padded, so position -1 is every prompt's own last token.
    """
    import torch

    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                       pad_to_multiple_of=8 if len(texts) > 1 else None).to(model.device)
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    mask = inputs["attention_mask"][:, :, None].float()  # [batch, tokens, 1]
    count = mask.sum(dim=1)
    last, mean = [], []
    for h in out.hidden_states:  # one layer at a time: [batch, tokens, hidden]
        last.append(h[:, -1, :].float())
        mean.append((h.float() * mask).sum(dim=1) / count)
    del out
    last = torch.stack(last, dim=1)  # [batch, layers+1, hidden]
    mean = torch.stack(mean, dim=1)
    return last.cpu().numpy(), mean.cpu().numpy()


def forward_chunked_ids(model, ids, chunk=2048):
    """forward_states for one prompt, fed in chunks with a key-value cache.

    Attention memory grows with chunk x prompt length instead of prompt length
    squared, so a very long prompt fits where one full pass does not. The
    activations are the same as one pass, up to floating-point rounding.
    ``ids`` is a [1, tokens] tensor without padding.
    """
    import torch
    from transformers import DynamicCache

    cache = DynamicCache()
    sums, last = None, None
    with torch.inference_mode():
        for start in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, start:start + chunk], past_key_values=cache, use_cache=True,
                        output_hidden_states=True)
            part = [h.float().sum(dim=1) for h in out.hidden_states]  # per layer: [1, hidden]
            sums = part if sums is None else [a + b for a, b in zip(sums, part)]
            last = [h[:, -1, :].float() for h in out.hidden_states]
            del out
    n = ids.shape[1]
    last = torch.stack(last, dim=1)
    mean = torch.stack([s / n for s in sums], dim=1)
    return last.cpu().numpy(), mean.cpu().numpy()


def forward_splitting(model, tokenizer, texts, device):
    """forward_states, halving the batch on out-of-memory (retry outside the except)."""
    import torch

    oom = False
    try:
        return forward_states(model, tokenizer, texts, device)
    except torch.OutOfMemoryError:
        oom = True
    if oom and len(texts) == 1:
        gc.collect()
        torch.cuda.empty_cache()
        ids = tokenizer(texts, return_tensors="pt")["input_ids"].to(model.device)
        print(f"  out of GPU memory on one prompt of {ids.shape[1]} tokens; feeding it in chunks", flush=True)
        return forward_chunked_ids(model, ids)
    if oom:
        gc.collect()
        torch.cuda.empty_cache()
        half = len(texts) // 2
        print(f"  out of GPU memory with {len(texts)} prompts; retrying as {half} + {len(texts) - half}", flush=True)
        a_last, a_mean = forward_splitting(model, tokenizer, texts[:half], device)
        b_last, b_mean = forward_splitting(model, tokenizer, texts[half:], device)
        return np.concatenate([a_last, b_last]), np.concatenate([a_mean, b_mean])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device-map", default=None, help='"auto" spreads the model over all GPUs')
    ap.add_argument("--max-batch-tokens", type=int, default=12000)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N pairs only (testing)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import torch
    import transformers

    from hijack.model import build_prompt, hardware_info, load, model_revision

    pairs = read_jsonl(PAIRS_FILE)[: args.limit] if args.limit else read_jsonl(PAIRS_FILE)
    rows = [(p, c) for p in pairs for c in CONDITIONS]
    out = out_dir_for(args.model, args.enable_thinking, args.tag)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer, device, dtype = load(args.model, args.dtype, args.device_map)
    model.eval()
    texts = [build_prompt(tokenizer, p[f"system_{c}"], p["query"], args.enable_thinking) for p, c in rows]
    lengths = [len(tokenizer(t)["input_ids"]) for t in texts]
    cfg = model.config
    n_layers, hidden = cfg.num_hidden_layers + 1, cfg.hidden_size

    shape = (len(rows), n_layers, hidden)
    progress = out / "done_rows.txt"  # row indices already written; lets a killed run resume
    done_rows = {int(x) for x in progress.read_text().split()} if progress.exists() else set()
    resume = bool(done_rows) and (out / "last.npy").exists() and (out / "mean.npy").exists()
    mode = "r+" if resume else "w+"
    if not resume:
        done_rows = set()
    last = np.lib.format.open_memmap(out / "last.npy", mode=mode, dtype=np.float16, shape=shape)
    mean = np.lib.format.open_memmap(out / "mean.npy", mode=mode, dtype=np.float16, shape=shape)
    if last.shape != shape:
        raise SystemExit(f"{out} holds a different run ({last.shape} vs {shape}); delete it to start over")
    if resume:
        # A copied-back progress file can name rows whose data never arrived (an upload cut
        # off mid-way): keep only rows that really hold activations in both arrays.
        mid = n_layers // 2
        claimed = sorted(done_rows)
        real = {i for i in claimed if np.any(last[i, mid] != 0) and np.any(mean[i, mid] != 0)}
        if len(real) < len(claimed):
            print(f"{len(claimed) - len(real)} rows marked done hold no data: extracting them again", flush=True)
        done_rows = real
    todo = [i for i in range(len(rows)) if i not in done_rows]
    batches = [[todo[j] for j in b] for b in length_batches([lengths[i] for i in todo], args.max_batch_tokens, args.max_batch)]
    if resume:
        print(f"Resuming: {len(done_rows)} prompts already done", flush=True)
    print(f"{args.model} | thinking={args.enable_thinking} | {len(rows)} prompts in {len(batches)} batches | "
          f"{n_layers} layers x {hidden} | {dtype} on {device}", flush=True)

    t0, done = time.monotonic(), 0
    for b in batches:
        l, m = forward_splitting(model, tokenizer, [texts[i] for i in b], device)
        if not (np.isfinite(l).all() and np.isfinite(m).all()):
            raise SystemExit(f"Non-finite activations in batch starting at row {b[0]} (float16 overflow?)")
        last[b] = l.astype(np.float16)
        mean[b] = m.astype(np.float16)
        last.flush()
        mean.flush()
        with open(progress, "a") as f:
            f.write(" ".join(map(str, b)) + "\n")
        done += len(b)
        total = done + len(done_rows)
        if done % 200 < len(b) or total == len(rows):
            print(f"  {total}/{len(rows)}  longest prompt {max(lengths[i] for i in b)} tokens, "
                  f"{(time.monotonic() - t0) / 60:.1f} min", flush=True)
    last.flush()
    mean.flush()

    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": p["id"], "server": p["server"], "paradigm": p["paradigm"],
                                "condition": c, "prompt_tokens": n}) + "\n" for (p, c), n in zip(rows, lengths))
    meta = {
        "model": args.model, "model_revision": model_revision(args.model, cfg),
        "enable_thinking": args.enable_thinking, "dtype": str(dtype), "rows": len(rows),
        "layers_plus_embedding": n_layers, "hidden_size": hidden,
        "positions": {"last": "final prompt token (generation would start next)",
                      "mean": "mean over all prompt tokens"},
        "pairs_file_sha256": hashlib.sha256(PAIRS_FILE.read_bytes()).hexdigest(),
        "hardware": hardware_info(device),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__},
        "minutes": round((time.monotonic() - t0) / 60, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    progress.unlink()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
