"""Mean and standard deviation over seeds of runs written by `baseline evaluate` / `baseline finetune`.

python -m baseline.aggregate --out results/pilot_s8_summary.md \
    "independent=results/pilot_s8_head_s*" "pairwise=results/pilot_s8_pairwise_s*" [--ref "stride 16=results/pilot_head"]
Each argument is label=glob of run folders (each holding metrics.json); repeating a label adds the runs of every glob
under it. --ref runs are shown without a std.
"""
import argparse
import glob
import json
import os

import numpy as np

KEYS = [("auroc", "AUROC"), ("pairwise_ranking_acc", "Ranking acc"), ("macro_f1_4class", "4-class F1"),
        ("mean_tiou", "Mean tIoU"), ("segment_f1@0.5", "Seg F1@0.5")]
SPLITS = ["val", "test_id", "test_ood_env", "test_ood_scenario", "test_ood_objects", "test_ood_subtype",
          "test_renderer"]


def load(pattern):
    runs = [json.load(open(os.path.join(d, "metrics.json"))) for d in sorted(glob.glob(pattern))
            if os.path.exists(os.path.join(d, "metrics.json"))]
    if not runs:
        raise SystemExit(f"no runs match {pattern}")
    return runs


def cell(runs, split, key):
    v = np.array([r[split]["summary"][key] for r in runs if split in r])
    if not len(v):
        return "n/a"
    return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f} ± {v.std():.3f}"


def table(groups):
    out = []
    for split in SPLITS:
        if not any(split in r for runs in groups.values() for r in runs):
            continue
        out += [f"**{split}**", "", "| model (runs) | " + " | ".join(n for _, n in KEYS) + " |",
                "|---|" + "---|" * len(KEYS)]
        for label, runs in groups.items():
            out.append(f"| {label} ({len(runs)}) | " + " | ".join(cell(runs, split, k) for k, _ in KEYS) + " |")
        out.append("")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=glob")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    groups = {}
    for spec in a.runs:
        label, pattern = spec.split("=", 1)
        groups.setdefault(label, []).extend(load(pattern))  # a repeated label adds its runs (seeds in different folder layouts)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(table(groups) + "\n")
    print(table(groups))


if __name__ == "__main__":
    main()
