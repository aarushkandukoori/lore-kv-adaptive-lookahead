"""Summarize results/pilot.jsonl into results/summary.json and figures/*.png."""
import json
import math
import random
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "results/pilot.jsonl"
rows = [json.loads(l) for l in open(path)]
FIXED = [0, 1, 2, 4, 8]
COLORS = {"end": "#0072B2", "start": "#D55E00"}  # Okabe-Ito, colorblind safe
MARK = {"stable0.85": "s", "stable0.9": "D", "stable0.95": "^", "conf0.25": "v", "conf0.5": "P"}


import re


def num(text):
    m = re.search(r"\d{5,}", text)
    return m.group(0) if m else None


def agree(r, cfg):
    return float(num(r["outputs"][cfg]) is not None and num(r["outputs"][cfg]) == num(r["outputs"]["full"]))


def boot_ci(xs, reps=2000, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    ms = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps)]


summary = {"n_prompts": len(rows), "by_layout": {}}
for layout in sorted({r["layout"] for r in rows}):
    R = [r for r in rows if r["layout"] == layout]
    d = {"n": len(R), "mean_tokens": sum(r["n_tokens"] for r in R) / len(R),
         "kept_per_head": R[0]["kept_per_head"]}
    d["acc_full"] = sum(r["correct"]["full"] for r in R) / len(R)
    d["fixed"] = {}
    for m in range(0, 9):
        xs = [float(r["correct"][f"M{m}"]) for r in R]
        lo, hi = boot_ci(xs)
        ag = [agree(r, f"M{m}") for r in R]
        d["fixed"][m] = {"acc": sum(xs) / len(xs), "ci95": [lo, hi], "agree_full": sum(ag) / len(ag),
                         "overlap_with_M8": sum(r["overlap_with_ref"][str(m)] for r in R) / len(R)}
    d["adaptive"] = {}
    for rule in R[0]["stops"]:
        stops = [r["stops"][rule] for r in R]
        xs = [float(r["correct"][f"M{r['stops'][rule]}"]) for r in R]
        lo, hi = boot_ci(xs)
        ag = [agree(r, f"M{r['stops'][rule]}") for r in R]
        d["adaptive"][rule] = {"acc": sum(xs) / len(xs), "ci95": [lo, hi], "agree_full": sum(ag) / len(ag),
                               "mean_drafts": sum(stops) / len(stops),
                               "stop_counts": dict(sorted(Counter(stops).items())),
                               "overlap_with_M8": sum(r["overlap_with_ref"][str(s)] for r, s in zip(R, stops)) / len(R)}
    d["mean_time_per_draft_s"] = sum(sum(r["time_traj_s"]) / len(r["time_traj_s"]) for r in R) / len(R)
    d["mean_prefill_s"] = sum(r["time_prefill_s"] for r in R) / len(R)
    d["max_peak_rss_gb"] = max(r["peak_rss_gb"] for r in R)
    summary["by_layout"][layout] = d

json.dump(summary, open("results/summary.json", "w"), indent=1)

layouts = list(summary["by_layout"])
fig, axes = plt.subplots(1, len(layouts), figsize=(5.2 * len(layouts), 3.8), sharey=True)
if len(layouts) == 1:
    axes = [axes]
for ax, layout in zip(axes, layouts):
    d = summary["by_layout"][layout]
    c = COLORS.get(layout, "black")
    xs = FIXED
    ys = [100 * d["fixed"][m]["acc"] for m in xs]
    ax.plot(xs, ys, "-o", color=c, label="fixed M")
    ax.axhline(100 * d["acc_full"], ls="--", color="gray", label="full cache")
    for rule, a in d["adaptive"].items():
        ax.plot(a["mean_drafts"], 100 * a["acc"], MARK.get(rule, "x"), color="black", ms=8,
                mfc="white", label=rule.replace("stable", "stable tau=").replace("conf", "band delta="))
    ax.set_title(f"question at the {layout} (n={d['n']})")
    ax.set_xlabel("lookahead drafts used per prompt (mean)")
    ax.set_xticks([0, 1, 2, 4, 8])
    ax.grid(alpha=0.3)
axes[0].set_ylabel("answer accuracy (%)")
axes[-1].legend(fontsize=7, loc="lower right")
fig.suptitle("Pilot - Qwen3-0.6B, budget B = 128 tokens per head, 8-token drafts", fontsize=10)
fig.tight_layout()
fig.savefig("figures/accuracy_vs_drafts.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for layout in layouts:
    d = summary["by_layout"][layout]
    ms = list(range(0, 9))
    axes[0].plot(ms, [100 * d["fixed"][m]["overlap_with_M8"] for m in ms], "-o",
                 color=COLORS.get(layout), label=f"question at the {layout}")
axes[0].set_xlabel("drafts M")
axes[0].set_ylabel("chunks shared with the M=8 keep set (%)")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)
rule = "stable0.9"
width = 0.4
for k, layout in enumerate(layouts):
    cnt = summary["by_layout"][layout]["adaptive"][rule]["stop_counts"]
    xs = [int(x) for x in cnt]
    axes[1].bar([x + (k - 0.5) * width for x in xs], list(cnt.values()), width=width,
                color=COLORS.get(layout), label=f"question at the {layout}")
axes[1].set_xlabel("drafts drawn before the stability rule stopped (tau = 0.9)")
axes[1].set_ylabel("prompts")
axes[1].set_xticks(range(2, 9))
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/overlap_and_stops.png", dpi=200)
print(json.dumps(summary, indent=1))
