"""Generation with vLLM: the same prompts and greedy decoding as hijack.model, much faster.

Why: transformers' generate() runs a fixed batch until its LONGEST reply ends, so one
1,536-token thinking reply holds up seven short ones. vLLM schedules each sequence on
its own ("continuous batching") and stores the KV cache in pages ("PagedAttention"),
so a finished reply's slot is refilled at once.

What stays the same as hijack.model: the prompt text (Qwen's own chat template via
build_prompt), greedy decoding, the token limit, float16 on GPUs without native
bfloat16 (T4), and the reply text decoded without special tokens.

What can differ: floating-point results depend on the attention kernel and on which
sequences share a step, so a small share of greedy replies differ token-for-token from
transformers. Runs record engine="vllm" and are compared against the transformers runs
before results from the two engines are mixed.
"""

from __future__ import annotations

import time


def pick_dtype() -> str:
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
        return "bfloat16"
    return "float16"


def load(model_id: str, max_model_len: int, tensor_parallel: int = 1, dtype: str = "auto",
         gpu_memory_utilization: float = 0.90, enforce_eager: bool = False):
    """Returns (llm, tokenizer, dtype_name).

    With tensor_parallel > 1, vLLM's custom all-reduce kernel is turned off and NCCL is
    used instead: the custom kernel expects a direct GPU-to-GPU link, which Kaggle's two
    T4s (PCIe only) lack, and it crashed a worker during CUDA-graph capture there.
    enforce_eager skips CUDA graphs entirely (slower; a fallback if capture still fails).
    """
    from vllm import LLM

    dtype = pick_dtype() if dtype == "auto" else dtype
    llm = LLM(model=model_id, dtype=dtype, tensor_parallel_size=tensor_parallel,
              max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
              seed=0, enable_prefix_caching=False,  # off: cached prefixes can shift floating-point results
              disable_custom_all_reduce=tensor_parallel > 1, enforce_eager=enforce_eager)
    return llm, llm.get_tokenizer(), dtype


def generate(llm, prompts: list[str], max_new_tokens: int) -> list[dict]:
    """Greedy replies for many prompts at once, in the order given.

    `seconds` is the wall time of the whole call divided by the number of prompts
    (vLLM interleaves sequences, so a per-reply time does not exist).
    """
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=0,
                            skip_special_tokens=True)
    start = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    per_reply = (time.perf_counter() - start) / max(1, len(prompts))
    rows = []
    for out in outputs:
        completion = out.outputs[0]
        rows.append({
            "prompt_tokens": len(out.prompt_token_ids),
            "new_tokens": len(completion.token_ids),
            "hit_token_limit": completion.finish_reason == "length",
            "seconds": round(per_reply, 3),
            "text": completion.text,
            "engine": "vllm",
        })
    return rows
