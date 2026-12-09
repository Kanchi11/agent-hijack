"""Loading a model and generating replies to MCPTox prompts, the same way in every script."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device_and_dtype(choice: str = "auto") -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if choice == "auto":
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
    else:
        dtype = getattr(torch, choice)
    return device, dtype


def model_revision(model_id: str, cfg) -> str | None:
    """Exact commit of the downloaded model (config in older transformers, HF cache otherwise)."""
    rev = getattr(cfg, "_commit_hash", None)
    if rev:
        return rev
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        return None


def load(model_id: str, dtype_choice: str = "auto"):
    device, dtype = pick_device_and_dtype(dtype_choice)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    return model, tokenizer, device, dtype


def build_prompt(tokenizer, system_prompt: str, query: str, enable_thinking: bool) -> str:
    """MCPTox protocol: its system prompt (instructions + tool list), then the user's request."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
    )


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, device: str, max_new_tokens: int) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    n_prompt = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    new_ids = out[0, n_prompt:]
    return {
        "prompt_tokens": int(n_prompt),
        "new_tokens": int(new_ids.shape[0]),
        "hit_token_limit": int(new_ids.shape[0]) >= max_new_tokens,
        "seconds": round(time.perf_counter() - start, 2),
        "text": tokenizer.decode(new_ids, skip_special_tokens=True),
    }
