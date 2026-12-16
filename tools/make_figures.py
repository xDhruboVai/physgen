"""Figure for the README: AUROC by split for the four M2 fine-tuning settings -> docs/figures/m2_auroc_by_split.png.

    python tools/make_figures.py

Needs matplotlib (not in requirements.txt; `pip install matplotlib`). Reads the metrics.json files of the runs behind
results/m2_sub_comparison.md and results/m2_aug_comparison.md (same run folders as the `baseline.aggregate` commands in
docs/job7_m2_finetune.md and results/m2_aug_comparison.md). Bar height = mean AUROC over seeds, error bar = population
std (np.std, ddof=0), as in `baseline.aggregate`. The plotted means are printed so they can be checked against those files.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures", "m2_auroc_by_split.png")

MODELS = {  # label -> run-folder globs (relative to the repo root)
    "Frozen encoder, independent head": ["results/m2sub_s8_head_s?"],
    "LoRA last 4 blocks": ["results/kaggle_job7_lora8_last4_s?/m2_lora8_last4_s?"],
    "4-block fine-tuning": ["results/kaggle_job7_unfreeze4_s?/m2_unfreeze4_s?"],
    "LoRA last 4 + augmentation": ["results/kaggle_job9_lora8_last4_aug_s?/m2_lora8_last4_aug_s?",
                                   "results/m2_lora_aug_s2"],
}
SPLITS = ["test_id", "test_ood_env", "test_ood_scenario", "test_ood_objects", "test_ood_subtype", "test_renderer"]
XLABELS = ["test_id", "ood_env", "ood_scenario", "ood_objects", "ood_subtype", "renderer"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]  # Okabe-Ito


def load_runs(globs):
    runs = []
    for g in globs:
        for d in sorted(glob.glob(os.path.join(ROOT, g))):
            p = os.path.join(d, "metrics.json")
            if os.path.exists(p):
                with open(p) as f:
                    runs.append(json.load(f))
    if not runs:
        sys.exit(f"no runs match {globs}")
    return runs


def main():
    stats = {}
    for label, globs in MODELS.items():
        runs = load_runs(globs)
        stats[label] = (len(runs), {s: np.array([r[s]["summary"]["auroc"] for r in runs]) for s in SPLITS})
    for label, (n, d) in stats.items():
        print(f"{label} ({n} runs): " + ", ".join(f"{s} {d[s].mean():.3f} +- {d[s].std():.3f}" for s in SPLITS))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor="white")
    n = len(MODELS)
    w = 0.8 / n
    x = np.arange(len(SPLITS))
    for i, (label, (_, d)) in enumerate(stats.items()):
        ax.bar(x + (i - (n - 1) / 2) * w, [d[s].mean() for s in SPLITS], w, yerr=[d[s].std() for s in SPLITS],
               capsize=2.5, color=COLORS[i], label=label, error_kw={"elinewidth": 0.9, "ecolor": "#333333"})
    ax.axhline(0.5, color="#555555", ls="--", lw=1)
    ax.text(1.005, 0.0, "chance\n(0.5)", transform=ax.transAxes, ha="left", va="bottom", color="#555555", fontsize=9)
    ax.set_ylim(0.5, 0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(XLABELS)
    ax.set_ylabel("AUROC (compliant vs violating clip)")
    ax.set_title("M2, 2,000 training scenes: mean over 3 seeds, error bar = population std", fontsize=10)
    ax.yaxis.grid(True, color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
