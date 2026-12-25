"""Pilot - fixed M versus adaptive stopping for LORE-KV lookahead on a small model.

Writes one JSON line per prompt to results/pilot.jsonl (resumes if the file exists).
Example:
    python run_pilot.py --n 40 --layouts end start --budget 128
"""
import argparse
import json
import os
import resource
import time

import torch

import adaptive as A
from task import make_example

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B")
p.add_argument("--n", type=int, default=40, help="prompts per layout")
p.add_argument("--layouts", nargs="+", default=["end", "start"])
p.add_argument("--budget", type=int, default=128)
p.add_argument("--window", type=int, default=32)
p.add_argument("--chunk", type=int, default=4)
p.add_argument("--m_max", type=int, default=8)
p.add_argument("--T", type=int, default=8)
p.add_argument("--max_gen", type=int, default=20)
p.add_argument("--taus", type=float, nargs="+", default=[0.85, 0.9, 0.95])
p.add_argument("--deltas", type=float, nargs="+", default=[0.25, 0.5])
p.add_argument("--out", default="results/pilot.jsonl")
p.add_argument("--max_gpu_gb", type=float, default=3.6)
args = p.parse_args()

def memlog(tag):
    if device.type == "mps":
        print(f"  [mem] {tag}: tensors {torch.mps.current_allocated_memory()/1e9:.2f} GB, "
              f"driver {torch.mps.driver_allocated_memory()/1e9:.2f} GB", flush=True)


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
A.STATE["window"] = args.window
model, tok = A.load(args.model, device)
memlog("model loaded")
eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

done = set()
if os.path.exists(args.out):
    for line in open(args.out):
        r = json.loads(line)
        done.add((r["layout"], r["seed"]))

os.makedirs(os.path.dirname(args.out), exist_ok=True)
for layout in args.layouts:
    for i in range(args.n):
        seed = 1000 + i
        if (layout, seed) in done:
            continue
        ex = make_example(seed, layout)
        msgs = [{"role": "user", "content": ex["user"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt").input_ids.to(device)
        n = ids.shape[1]

        t0 = time.perf_counter()
        last, c_all, h_all, t_pre, t_traj, traj_toks = A.prefill_and_lookahead(
            model, ids, args.m_max, args.T, seed=seed)
        memlog("after lookahead")
        t1 = time.perf_counter()
        scores = A.score_layers(args.m_max)
        memlog("after scoring")
        masks = A.picked_masks(scores, c_all, h_all, args.budget, args.window, args.chunk, args.m_max)
        A._sync(device)
        t_score = time.perf_counter() - t1

        answers = {}
        full_ids, _ = A.decode(model, None, last, n, args.max_gen, eos, args.window, args.chunk)
        answers["full"] = tok.decode(full_ids, skip_special_tokens=True)
        kept = None
        for m in range(args.m_max + 1):
            out_ids, kept = A.decode(model, masks[m], last, n, args.max_gen, eos, args.window, args.chunk)
            answers[f"M{m}"] = tok.decode(out_ids, skip_special_tokens=True)

        memlog("after decodes")
        t2 = time.perf_counter()
        stops = {}
        for tau in args.taus:
            stops[f"stable{tau}"] = A.stability_stop(masks, args.m_max, tau)
        for d in args.deltas:
            stops[f"conf{d}"] = A.confidence_stop(scores, args.budget, args.window, args.chunk, args.m_max, d)
        t_rules = time.perf_counter() - t2

        ref = masks[args.m_max]
        rec = {
            "layout": layout, "seed": seed, "n_tokens": n, "kept_per_head": kept,
            "answer": ex["answer"], "key": ex["key"],
            "correct": {k: ex["answer"] in v for k, v in answers.items()},
            "outputs": answers,
            "stops": stops,
            "overlap_with_ref": {m: A.overlap(masks[m], ref) for m in range(args.m_max + 1)},
            "overlap_with_prev": {m: A.overlap(masks[m], masks[m - 1]) for m in range(1, args.m_max + 1)},
            "omega_final": [float(x) for x in A.reliability_weights(c_all, h_all)],
            "drafts": [tok.decode(t) for t in traj_toks],
            "time_prefill_s": t_pre, "time_traj_s": t_traj, "time_score_s": t_score,
            "time_rules_s": t_rules, "time_total_s": time.perf_counter() - t0,
            "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
            "mps_driver_gb": (torch.mps.driver_allocated_memory() / 1e9) if device.type == "mps" else None,
        }
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        A._empty(device)
        if rec["mps_driver_gb"] and rec["mps_driver_gb"] > args.max_gpu_gb:
            raise SystemExit(f"stopping: MPS memory {rec['mps_driver_gb']:.1f} GB is over {args.max_gpu_gb} GB")
        print(f"{layout} {seed} n={n} full={rec['correct']['full']} M0={rec['correct']['M0']} "
              f"M1={rec['correct']['M1']} M4={rec['correct']['M4']} stops={stops} "
              f"t={rec['time_total_s']:.1f}s rss={rec['peak_rss_gb']:.2f}GB mps={rec['mps_driver_gb']:.2f}GB", flush=True)
