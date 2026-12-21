import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_chunked_pass_matches_one_pass():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("extract", ROOT / "scripts" / "05_extract_activations.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "src"))
    spec.loader.exec_module(mod)

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=1024)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 300, (1, 333))
    with torch.inference_mode():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    full_last = np.stack([h[0, -1].float().numpy() for h in out.hidden_states])
    full_mean = np.stack([h[0].float().mean(dim=0).numpy() for h in out.hidden_states])
    last, mean = mod.forward_chunked_ids(model, ids, chunk=100)  # 4 chunks, the last one short
    assert last.shape == (1, 4, 64)
    np.testing.assert_allclose(last[0], full_last, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(mean[0], full_mean, rtol=1e-4, atol=1e-4)
