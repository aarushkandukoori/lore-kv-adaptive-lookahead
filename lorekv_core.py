"""LORE-KV scoring and selection, ported from the public LORE-KV code.

Source: https://github.com/AhsanBilal7/train_free_kv (MIT License,
Copyright (c) 2026 The LORE-KV authors, Copyright (c) 2024 Zijie Geng),
file lorekv/monkeypatch/scoring.py. The functions below keep the math of
step_stats, reliability_weights, TestTimeLookaheadKVCluster._project_and_score
(objective "projected", psi = mean) and TestTimeLookaheadKVCluster._select_chunks
(uniform head budgets, tau = 0). They are rewritten as plain functions so they run
on a Mac without the CUDA kernel. See LICENSE-LORE-KV for the full notice.
"""
import math

import torch
import torch.nn.functional as F


def step_stats(logits, y, temperature=1.0):
    """Centered score c, entropy H and varentropy V of one sampled token (paper Eqs. 2, 9)."""
    z = logits.float() / max(float(temperature), 1e-5)
    logq = torch.log_softmax(z, dim=-1)
    q = logq.exp()
    zeros = torch.zeros_like(q)
    qlogq = torch.where(q > 0, q * logq, zeros)
    qlogq2 = torch.where(q > 0, q * logq.pow(2), zeros)
    H = -qlogq.sum(-1)
    V = (qlogq2.sum(-1) - H.pow(2)).clamp_min(0)
    lp = logq.gather(-1, y.reshape(-1, 1).to(logq.device)).squeeze(-1)
    return lp, H, V, lp + H


def reliability_weights(c, H, beta=1.0, gamma=1.3):
    """Trajectory weights omega = softmax(beta * c_bar - gamma * H_bar) (Eqs. 3-4, LORE-KV /E)."""
    R = beta * c.mean(-1) - gamma * H.mean(-1)
    return torch.softmax(R, dim=0)


def project_and_score(key, value, o_weight, query_sets, causal_flags, eps=1e-6):
    """Projected leave-one-out deletion score, averaged over each query set (Eqs. 5-7).

    key, value: [H, n, D] float32, already repeated to the query-head count.
    o_weight: [hidden, H * D] output projection of the layer.
    query_sets: list of [H, Q_b, D] query tensors (Q_W first, then each trajectory).
    Returns a list of [H, n] float32 tensors, one per query set.
    """
    H, n, D = key.shape
    out = [torch.zeros(H, n, device=key.device, dtype=torch.float32) for _ in query_sets]
    for h in range(H):
        v_h, k_h = value[h], key[h]
        Wo_h = o_weight[:, h * D:(h + 1) * D].float()
        Pv_h = v_h @ Wo_h.T
        normsq_v = (Pv_h * Pv_h).sum(-1)
        for b, (qs, causal) in enumerate(zip(query_sets, causal_flags)):
            q_h = qs[h].float()
            Q = q_h.shape[0]
            if Q == 0:
                continue
            logits = (q_h @ k_h.T) / math.sqrt(D)
            if causal:
                w = min(Q, n)
                mask = torch.full((w, w), float("-inf"), device=key.device)
                mc = torch.arange(w, device=key.device)
                mask.masked_fill_(mc <= mc.view(-1, 1), 0.0)
                logits[:, -w:] = logits[:, -w:] + mask
            a = F.softmax(logits, dim=-1)
            Py = (a @ v_h) @ Wo_h.T
            normsq_y = (Py * Py).sum(-1)
            c = a / (1.0 - a + eps)
            dist = (normsq_y.unsqueeze(1) + normsq_v.unsqueeze(0) - 2 * (Py @ Pv_h.T)).clamp_min(0).sqrt()
            out[b][h] = (c.abs() * dist).mean(0)
    return out


def chunk_normalized(token_score, window, chunk, eps=1e-6):
    """Chunk scores (max over each chunk), divided by the mean droppable score of the head.

    Returns (normalized [H, n_chunk] with -inf on protected chunks, drop mask [H, n_chunk]).
    """
    H, n = token_score.shape
    pad = (chunk - (n % chunk)) % chunk
    s = F.pad(token_score, (0, pad), value=float("-inf"))
    n_chunk = (n + pad) // chunk
    cs = s.view(H, n_chunk, chunk).amax(-1)
    drop = torch.ones((H, n_chunk), dtype=torch.bool, device=cs.device)
    drop[:, 0] = False
    drop[:, -window // chunk:] = False
    mean = torch.where(drop, cs, torch.zeros_like(cs)).sum(-1) / drop.sum(-1).clamp(min=1)
    norm = cs / (mean.abs().unsqueeze(-1) + eps)
    return norm.masked_fill(~drop, float("-inf")), drop


def select_chunks(token_score, budget, window, chunk):
    """Retention mask over chunks (Eq. 8): sink + window + each head's top chunks (uniform budgets).

    Returns (keep [H, n_chunk] bool, picked [H, n_chunk] bool = the chunks chosen by score).
    """
    norm, drop = chunk_normalized(token_score, window, chunk)
    H = norm.shape[0]
    per_head = budget // chunk - (window // chunk + 1)
    picked = torch.zeros_like(drop)
    if per_head > 0:
        idx = torch.topk(norm, k=per_head, dim=-1).indices
        picked.scatter_(1, idx, True)
    return picked | ~drop, picked
