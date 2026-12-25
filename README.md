# Adaptive lookahead for LORE-KV (pilot)

LORE-KV ([Bilal et al., arXiv 2610.07643](https://arxiv.org/abs/2610.07643), [code](https://github.com/AhsanBilal7/train_free_kv)) samples a fixed number M of short lookahead drafts before it evicts the KV cache. This repo tests a simple adaptive version: draw drafts one at a time and stop when the set of kept tokens stops changing.

This is a small pilot on one model and one synthetic task. The scoring is a plain PyTorch port of the LORE-KV /E scoring from the authors' public code (MIT), so it runs on a laptop without their CUDA kernel.

## Result (pilot)

Qwen3-0.6B, budget B = 128 tokens per head, prompts of about 3,160 tokens, 80 RULER-style multi-key retrieval prompts (40 with the question after the text, 40 with it before).

| | Full cache | M=0 | M=1 | M=2 | M=4 | Stability rule, tau=0.9 |
|---|---:|---:|---:|---:|---:|---:|
| Correct (of 80) | 71 | 3 | 68 | 70 | 71 | 70 |
| Drafts per prompt | - | 0 | 1 | 2 | 4 | 2.04 (mean) |

- The stability rule gave the same answer as fixed M=4 on 79 of 80 prompts.
- It drew a third draft on 3 prompts. All 3 are prompts where M=1 was wrong and M=8 was right, but two drafts were already right on them. The one prompt that needed three drafts is the one it missed.
- The task is easy: one draft gave the same answer as M=8 on 75 of 80 prompts, and two drafts on 79 of 80. Harder tasks and bigger models are the next step.

![accuracy vs drafts](figures/accuracy_vs_drafts.png)

![overlap and stops](figures/overlap_and_stops.png)

The write-up is in [note.pdf](note.pdf).

## Files

- `lorekv_core.py` - projected leave-one-out score, reliability weights and chunk selection, ported from the LORE-KV code.
- `adaptive.py` - prefill, lookahead drafts, scoring for every draft count, the two stopping rules, and decoding from the compressed cache.
- `task.py` - the synthetic retrieval task.
- `run_pilot.py` - runs the pilot and writes `results/pilot.jsonl`.
- `analyze.py` - writes `results/summary.json` and the figures.
- `tests/` - CPU checks with a tiny random model (no download).

## Run

```
pip install -r requirements.txt
python -m pytest -q tests
python run_pilot.py --n 40
python analyze.py
```

The pilot uses about 3.3 GB of GPU memory on an Apple M4 and about 12 seconds per prompt.

## Stopping rules

- Stability - after draft m (m >= 2), compare the chunks each head keeps with m drafts and with m-1 drafts. Stop when at least a share tau of them is unchanged.
- Confidence band - per head, the mean and standard error of each chunk's score across drafts. Stop when few chunks have a band that crosses the keep/drop line. A heuristic, with no guarantee.

Made by Aarush Kandukoori
