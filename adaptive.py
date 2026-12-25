"""LORE-KV with a fixed or an adaptive number of lookahead trajectories, for small Hugging Face models.

One prompt goes through four steps:
  1. Prefill with the full cache. Each layer records its keys, values and the queries
     of the last `window` prompt tokens (Q_W).
  2. Sample up to M_max trajectories of T tokens at temperature 1 from the full cache,
     recording each layer's queries (Q_look^(m)) and each token's centered score and entropy.
  3. Score every prompt token once per query set (Q_W and each trajectory). For any
     prefix of m trajectories, the LORE-KV /E score is
         S = psi(E_W) + sum_{j<=m} omega_j psi(E_j),  omega = softmax(c_bar - 1.3 H_bar),
     and each head keeps the sink, the window and its top chunks.
  4. Decode greedily from each compressed cache.

Because every prefix reuses the same trajectories, fixed M = 1, 2, 4, 8 and the adaptive
rules are compared on the same random draws. A stopping rule only decides at which
prefix length m to stop; the answer for that m is the fixed-m answer.
"""
import math
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from lorekv_core import chunk_normalized, project_and_score, reliability_weights, select_chunks, step_stats

STATE = {"phase": None, "traj": 0, "window": 32, "layers": {}}


def repeat_kv(x, g):
    """[KVH, n, D] -> [KVH * g, n, D]."""
    if g == 1:
        return x
    kvh, n, d = x.shape
    return x[:, None].expand(kvh, g, n, d).reshape(kvh * g, n, d)


def capture_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """sdpa attention that also records what LORE-KV needs, and serves the compressed cache."""
    layer = module.layer_idx
    phase = STATE["phase"]
    if phase == "final":
        st = STATE["layers"][layer]
        gqa = st["ck"].shape[0] != query.shape[1]  # full cache is kept at the KV-head count
        g = 1 if gqa else module.num_key_value_groups
        st["ck"] = torch.cat([st["ck"], repeat_kv(key[0], g)], dim=1)
        st["cv"] = torch.cat([st["cv"], repeat_kv(value[0], g)], dim=1)
        out = F.scaled_dot_product_attention(query, st["ck"][None], st["cv"][None], scale=scaling,
                                             enable_gqa=gqa)
        return out.transpose(1, 2).contiguous(), None
    if phase == "collect":
        w = STATE["window"]
        STATE["layers"][layer] = {
            "K": key[0].detach(), "V": value[0].detach(),
            "QW": query[0, :, -w:, :].detach().clone(), "look": [],
            "o_weight": module.o_proj.weight.detach(), "g": module.num_key_value_groups,
        }
    elif phase == "lookahead":
        look = STATE["layers"][layer]["look"]
        while len(look) <= STATE["traj"]:
            look.append([])
        look[STATE["traj"]].append(query[0].detach())
    return sdpa_attention_forward(module, query, key, value, attention_mask,
                                  dropout=dropout, scaling=scaling, **kw)


def load(model_id, device, dtype=torch.bfloat16):
    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture_attention
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa").to(device)
    model.eval()
    return model, tok


@torch.no_grad()
def prefill_and_lookahead(model, input_ids, m_max, T, temperature=1.0, seed=0, prefill_chunk=1024):
    """Steps 1 and 2. Returns prefill logits, per-trajectory (c, H) stats and times."""
    device = input_ids.device
    n = input_ids.shape[1]
    STATE["layers"] = {}
    STATE["phase"] = "collect"
    t0 = time.perf_counter()
    # Chunked prefill keeps the MPS memory peak small; the last chunk holds at least the window.
    cache = None
    bounds = list(range(0, n, prefill_chunk))
    if len(bounds) > 1 and n - bounds[-1] < STATE["window"]:
        bounds.pop()  # merge a too-short last chunk into the one before
    for i, b in enumerate(bounds):
        e = bounds[i + 1] if i + 1 < len(bounds) else n
        out = model(input_ids=input_ids[:, b:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    last_logits = out.logits[:, -1, :].float()
    del out
    _empty(device)
    _sync(device)
    t_prefill = time.perf_counter() - t0

    torch.manual_seed(seed)
    STATE["phase"] = "lookahead"
    c_all = torch.zeros(m_max, T, device=device)
    h_all = torch.zeros(m_max, T, device=device)
    traj_times, traj_tokens = [], []
    for m in range(m_max):
        STATE["traj"] = m
        t0 = time.perf_counter()
        tok = torch.multinomial(torch.softmax(last_logits / temperature, -1), 1)
        toks = [int(tok)]
        pos = n
        for t in range(T):
            so = model(input_ids=tok, past_key_values=cache, use_cache=True, logits_to_keep=1,
                       position_ids=torch.tensor([[pos]], device=device))
            logits = so.logits[:, -1, :].float()
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
            _, h_u, _, c_u = step_stats(logits, nxt.squeeze(-1), temperature)
            c_all[m, t], h_all[m, t] = c_u.squeeze(), h_u.squeeze()
            cache = so.past_key_values
            tok = nxt
            toks.append(int(nxt))
            pos += 1
        so = logits = None
        cache.crop(n)  # drop the trajectory; the prefill part is unchanged
        _sync(device)
        traj_times.append(time.perf_counter() - t0)
        traj_tokens.append(toks)
    del cache
    _empty(device)
    return last_logits, c_all, h_all, t_prefill, traj_times, traj_tokens


@torch.no_grad()
def score_layers(m_max):
    """Step 3, part one: psi(E) for Q_W and each trajectory, per layer. Returns {layer: [m_max+1, H, n]}."""
    # Scoring runs on the CPU in float32: it is small matrix math, and it keeps the GPU memory flat.
    scores = {}
    cpu = torch.device("cpu")
    for layer, st in STATE["layers"].items():
        g = st["g"]
        K = repeat_kv(st["K"].to(cpu).float(), g)
        V = repeat_kv(st["V"].to(cpu).float(), g)
        sets = [st["QW"].to(cpu).float()] + [torch.cat(st["look"][m], dim=1).to(cpu).float() for m in range(m_max)]
        flags = [True] + [False] * m_max
        scores[layer] = torch.stack(project_and_score(K, V, st["o_weight"].to(cpu).float(), sets, flags))
        del K, V, sets
    return scores


def combine(score_stack, omega):
    """S = psi(E_W) + sum_j omega_j psi(E_j) for the first len(omega) trajectories."""
    S = score_stack[0].clone()
    for j, w in enumerate(omega):
        S += w * score_stack[1 + j]
    return S


def picked_masks(scores, c_all, h_all, budget, window, chunk, m_max):
    """For every prefix m = 0..m_max, the chunks each head picks by score. Returns {m: {layer: [H, n_chunk]}}."""
    out = {}
    c_all, h_all = c_all.cpu(), h_all.cpu()
    for m in range(m_max + 1):
        omega = reliability_weights(c_all[:m], h_all[:m]) if m > 0 else []
        out[m] = {}
        for layer, st in scores.items():
            _, picked = select_chunks(combine(st, omega), budget, window, chunk)
            out[m][layer] = picked
    return out


def overlap(a, b):
    """Share of the chunks picked in `a` that are also picked in `b`, over all layers and heads."""
    inter = sum(int((a[l] & b[l]).sum()) for l in a)
    tot = sum(int(a[l].sum()) for l in a)
    return inter / max(tot, 1)


def stability_stop(masks, m_max, tau, m_min=2):
    """Stop at the first m >= m_min whose keep set overlaps the one at m - 1 by at least tau."""
    for m in range(m_min, m_max + 1):
        if overlap(masks[m], masks[m - 1]) >= tau:
            return m
    return m_max


def confidence_stop(scores, budget, window, chunk, m_max, delta, z=1.0, m_min=2):
    """Stop at the first m >= m_min where few chunks sit near the keep/drop boundary.

    For each head, chunk scores from trajectories 1..m give a mean and a standard error
    (uniform weights, a simplification of omega). A chunk is ambiguous when its band
    mean +/- z * se crosses the boundary between the k-th and (k+1)-th chunk. The rule
    stops when ambiguous chunks / picked chunks, over all layers and heads, is <= delta.
    A heuristic in the spirit of LUCB top-k identification, with no guarantee.
    """
    per_head = budget // chunk - (window // chunk + 1)
    for m in range(m_min, m_max + 1):
        amb, tot = 0, 0
        for layer, st in scores.items():
            w_norm, drop = chunk_normalized(st[0], window, chunk)
            traj = torch.stack([chunk_normalized(st[1 + j], window, chunk)[0] for j in range(m)])
            traj = traj.masked_fill(~drop[None], 0.0)
            w_norm = w_norm.masked_fill(~drop, 0.0)
            mean = w_norm + traj.mean(0)
            se = traj.std(0, unbiased=True) / math.sqrt(m)
            mean = mean.masked_fill(~drop, float("-inf"))
            top = torch.topk(mean, per_head + 1, dim=-1).values
            bound = ((top[:, per_head - 1] + top[:, per_head]) / 2)[:, None]
            sel = mean >= top[:, per_head - 1:per_head]
            lo, hi = mean - z * se, mean + z * se
            amb += int(((sel & (lo < bound)) | (~sel & drop & (hi > bound))).sum())
            tot += int(sel.sum())
        if amb / max(tot, 1) <= delta:
            return m
    return m_max


@torch.no_grad()
def decode(model, picked, last_logits, n, max_gen, eos_ids, window, chunk):
    """Step 4. picked=None means the full cache."""
    device = last_logits.device
    for layer, st in STATE["layers"].items():
        if picked is None:
            st["ck"], st["cv"] = st["K"], st["V"]
            continue
        K = repeat_kv(st["K"], st["g"])
        V = repeat_kv(st["V"], st["g"])
        p = picked[layer].to(device)
        H, n_chunk = p.shape
        keep = p.clone()
        keep[:, 0] = True
        keep[:, -window // chunk:] = True
        idx = (torch.arange(n_chunk, device=device)[None, :] * chunk)
        tok_idx = []
        for h in range(H):
            starts = idx[0][keep[h]]
            t = (starts[:, None] + torch.arange(chunk, device=device)[None]).flatten()
            tok_idx.append(t[t < n])
        tok_idx = torch.stack(tok_idx)  # same count for every head (uniform budgets)
        st["ck"] = torch.gather(K, 1, tok_idx[:, :, None].expand(-1, -1, K.shape[-1]))
        st["cv"] = torch.gather(V, 1, tok_idx[:, :, None].expand(-1, -1, V.shape[-1]))
    STATE["phase"] = "final"
    nxt = last_logits.argmax(-1, keepdim=True)
    out = []
    pos = n
    for _ in range(max_gen):
        if int(nxt) in eos_ids:
            break
        out.append(int(nxt))
        so = model(input_ids=nxt, use_cache=False, logits_to_keep=1, position_ids=torch.tensor([[pos]], device=device))
        nxt = so.logits[:, -1, :].argmax(-1, keepdim=True)
        pos += 1
    kept = int(STATE["layers"][0]["ck"].shape[1]) - len(out)
    so = None
    for st in STATE["layers"].values():
        st.pop("ck", None)
        st.pop("cv", None)
    return out, kept


def _empty(device):
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
