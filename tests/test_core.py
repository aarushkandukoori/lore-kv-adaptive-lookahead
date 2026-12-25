"""CPU checks with a tiny random Qwen3 model (no download). Run: python -m pytest -q tests"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import adaptive as A  # noqa: E402
from lorekv_core import select_chunks  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=512)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = A.capture_attention
    A.STATE["window"] = 8
    m = Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa", dtype=torch.float32)
    return m.eval()


def reference_greedy(model, ids, steps):
    A.STATE["phase"] = None
    out, cache = [], None
    x = ids
    for _ in range(steps):
        o = model(input_ids=x, past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        x = o.logits[:, -1:].argmax(-1)
        out.append(int(x))
    return out


def test_full_cache_decode_matches_hf_greedy():
    model = tiny_model()
    ids = torch.randint(0, 97, (1, 90))
    ref = reference_greedy(model, ids, 6)
    last, c, h, *_ = A.prefill_and_lookahead(model, ids, m_max=2, T=3, seed=1, prefill_chunk=40)
    got, _ = A.decode(model, None, last, 90, 6, eos_ids=set(), window=8, chunk=4)
    assert got == ref


def test_budget_above_prompt_keeps_everything():
    model = tiny_model()
    ids = torch.randint(0, 97, (1, 64))
    ref = reference_greedy(model, ids, 5)
    last, c, h, *_ = A.prefill_and_lookahead(model, ids, m_max=2, T=3, seed=1)
    scores = A.score_layers(2)
    masks = A.picked_masks(scores, c, h, budget=64, window=8, chunk=4, m_max=2)
    for m in range(3):
        got, kept = A.decode(model, masks[m], last, 64, 5, eos_ids=set(), window=8, chunk=4)
        assert kept == 64 and got == ref


def test_select_chunks_budget_and_protection():
    s = torch.rand(3, 50)
    keep, picked = select_chunks(s, budget=24, window=8, chunk=4)
    assert keep[:, 0].all() and keep[:, -2:].all()
    assert (picked.sum(-1) == 24 // 4 - (8 // 4 + 1)).all()


def test_stopping_rules_in_range():
    model = tiny_model()
    ids = torch.randint(0, 97, (1, 120))
    last, c, h, *_ = A.prefill_and_lookahead(model, ids, m_max=4, T=3, seed=2)
    scores = A.score_layers(4)
    masks = A.picked_masks(scores, c, h, budget=32, window=8, chunk=4, m_max=4)
    assert A.overlap(masks[4], masks[4]) == 1.0
    assert 2 <= A.stability_stop(masks, 4, tau=0.9) <= 4
    assert A.stability_stop(masks, 4, tau=0.0) == 2
    assert 2 <= A.confidence_stop(scores, 32, 8, 4, 4, delta=0.5) <= 4
