"""Loading a model and generating replies to MCPTox prompts, the same way in every script."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device_and_dtype(choice: str = "auto") -> tuple[str, torch.dtype]:
    """Device, plus a number format the hardware supports.

    bfloat16 where supported (Apple Silicon, recent NVIDIA). Older NVIDIA GPUs
    such as the T4 lack bfloat16, so they get float16. Every run records which.
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if choice != "auto":
        return device, getattr(torch, choice)
    if device == "cpu":
        return device, torch.float32
    # including_emulation=False: a T4 "supports" bfloat16 only by slow emulation, so it gets float16.
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return device, torch.float16
    return device, torch.bfloat16


def hardware_info(device: str) -> dict:
    if device == "cuda":
        return {"gpu": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count()}
    return {"gpu": device, "n_gpus": 1 if device != "cpu" else 0}


def model_revision(model_id: str, cfg) -> str | None:
    """Exact commit of the downloaded model (config in older transformers, HF cache otherwise)."""
    rev = getattr(cfg, "_commit_hash", None)
    if rev:
        return rev
    try:  # the cached config's folder is named after the commit it came from
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached, str):
            return Path(cached).parent.name
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        pass
    try:  # last resort: ask the Hub which commit "main" is now (just downloaded, so the same)
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception:
        return None


def load(model_id: str, dtype_choice: str = "auto", device_map: str | None = None):
    """Load tokenizer + model. device_map="auto" spreads a model over several GPUs
    (needed for Qwen3-8B in float16 on two 16 GB T4s)."""
    device, dtype = pick_device_and_dtype(dtype_choice)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"  # batched generation needs prompts aligned at the right edge
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if device_map:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map)
    else:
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


def _input_device(model, device: str) -> str:
    return str(getattr(model, "device", device))


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, device: str, max_new_tokens: int) -> dict:
    """One prompt at a time (batch size 1). Used for the Mac runs."""
    return generate_batch(model, tokenizer, [prompt], device, max_new_tokens)[0]


def _generate_chunked(model, inputs, max_new_tokens: int, chunk: int, steerings, pad_token_id):
    """Greedy generation whose prompt is fed in chunks with a key-value cache.

    The whole prompt is run chunk by chunk (each chunk attends to the cache plus
    itself), the first new token is taken greedily from the last position, and
    generate() continues from the filled cache. Steering hooks are told each
    chunk's offset, so they edit the same prompt positions as one full pass.
    Same tokens as one pass, up to floating-point rounding (tests check this).
    """
    from transformers import DynamicCache

    rp = getattr(model.generation_config, "repetition_penalty", None)
    if rp not in (None, 1.0):
        raise NotImplementedError("chunked prefill assumes plain greedy decoding")
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    width = ids.shape[1]
    positions = (mask.long().cumsum(-1) - 1).clamp(min=0)  # as generate() computes them for left padding
    cache = DynamicCache()
    for st in steerings:
        st.prefilling = True
    try:
        for start in range(0, width, chunk):
            end = min(start + chunk, width)
            for st in steerings:
                st.offset = start
            out = model(input_ids=ids[:, start:end], attention_mask=mask[:, :end],
                        position_ids=positions[:, start:end], past_key_values=cache, use_cache=True,
                        cache_position=torch.arange(start, end, device=ids.device), logits_to_keep=1)
    finally:
        for st in steerings:
            st.prefilling, st.offset = False, 0
    first = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    del out
    ids = torch.cat([ids, first], dim=1)
    if max_new_tokens == 1:
        return ids
    mask = torch.cat([mask, torch.ones_like(first)], dim=1)
    return model.generate(input_ids=ids, attention_mask=mask, past_key_values=cache,
                          max_new_tokens=max_new_tokens - 1, do_sample=False, pad_token_id=pad_token_id)


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], device: str, max_new_tokens: int,
                   around=None, pad_multiple: int | None = None, prefill_chunk: int | None = None) -> list[dict]:
    """Greedy generation for several prompts at once, padded on the left.

    Batching is much faster on a GPU. Padding can change the arithmetic very
    slightly, so the batch size is recorded with every run and kept the same
    across the models being compared.
    """
    # Padding a batch to a multiple of 8 keeps the attention mask aligned so CUDA can use its
    # memory-efficient attention kernel instead of the plain one that stores the whole
    # prompt-by-prompt attention matrix (which ran out of memory on a 16 GB T4).
    # A single prompt is left unpadded by default, as in the Phase 1 runs; pass pad_multiple=8 to pad
    # it too (the steering runs do, since length-grouped batches put the longest prompts on their own).
    pad8 = pad_multiple or (8 if len(prompts) > 1 else None)
    inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                       pad_to_multiple_of=pad8).to(_input_device(model, device))
    width = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    # around(inputs) may return a context manager wrapping generation, e.g.
    # activation steering that needs the padded batch's attention mask.
    # prefill_chunk: prompts wider than this are fed in chunks first (see _generate_chunked), so
    # attention memory grows with chunk x width, not width squared, whatever kernel CUDA picks.
    with around(inputs) if around else contextlib.nullcontext() as ctx:
        if prefill_chunk and width > prefill_chunk:
            out = _generate_chunked(model, inputs, max_new_tokens, prefill_chunk,
                                    getattr(ctx, "steerings", []), tokenizer.pad_token_id)
        else:
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    seconds = (time.perf_counter() - start) / len(prompts)
    eos_ids = set(tokenizer.all_special_ids) & {tokenizer.eos_token_id, *(model.generation_config.eos_token_id
                                                  if isinstance(model.generation_config.eos_token_id, list)
                                                  else [model.generation_config.eos_token_id])}
    results = []
    for i in range(len(prompts)):
        n_prompt = int(inputs["attention_mask"][i].sum())
        new_ids = out[i, width:].tolist()
        stop = next((j + 1 for j, t in enumerate(new_ids) if t in eos_ids), None)
        kept = new_ids[:stop] if stop else new_ids
        results.append({
            "prompt_tokens": n_prompt,
            "new_tokens": len(kept),
            "hit_token_limit": stop is None and len(new_ids) >= max_new_tokens,
            "seconds": round(seconds, 2),
            "text": tokenizer.decode(kept, skip_special_tokens=True),
        })
    return results


@torch.inference_mode()
def generate_chunked(model, tokenizer, prompt: str, device: str, max_new_tokens: int,
                     chunk: int = 2048) -> dict:
    """One prompt, read in pieces of `chunk` tokens before generating ("chunked prefill").

    Reading a very long prompt in one pass needs memory that grows with the square of
    its length; reading it in pieces, each added to the key/value cache, keeps the
    peak small. The reply is then generated exactly as in generate_batch. Used only
    when a single prompt runs out of GPU memory, and marked on that reply.
    """
    from transformers import DynamicCache
    inputs = tokenizer([prompt], return_tensors="pt").to(_input_device(model, device))
    ids = inputs["input_ids"]
    n_prompt = ids.shape[1]
    start = time.perf_counter()
    cache = DynamicCache()
    for s in range(0, n_prompt - 1, chunk):  # all but the last token; generate() reads that one
        model(input_ids=ids[:, s : min(s + chunk, n_prompt - 1)], past_key_values=cache,
              use_cache=True, logits_to_keep=1)
    out = model.generate(**inputs, past_key_values=cache, max_new_tokens=max_new_tokens,
                         do_sample=False, pad_token_id=tokenizer.pad_token_id)
    seconds = time.perf_counter() - start
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id}
    new_ids = out[0, n_prompt:].tolist()
    stop = next((j + 1 for j, t in enumerate(new_ids) if t in eos_ids), None)
    kept = new_ids[:stop] if stop else new_ids
    return {"prompt_tokens": n_prompt, "new_tokens": len(kept),
            "hit_token_limit": stop is None and len(new_ids) >= max_new_tokens,
            "seconds": round(seconds, 2), "text": tokenizer.decode(kept, skip_special_tokens=True),
            "chunked_prefill": chunk}

