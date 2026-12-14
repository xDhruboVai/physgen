"""A4: collect results/score_{real,ai}_<tag>/summary.json into results/a4_before_summary.md and a4_before.csv.

python tools/a4_summary.py head_s0 head_s1 head_s2 lora8_last4_s0
"""
import csv
import json
import statistics as st
import sys

tags = sys.argv[1:] or ["head_s0", "head_s1", "head_s2", "lora8_last4_s0"]
L = ["# A4: \"before\" figures on real and AI video", "",
     "Scored with `python -m baseline score`; thresholds come from synthetic validation (stored in each run.json), "
     "nothing is tuned on these videos. No video failed or was padded.", "",
     "- **Real**: the 295 held-out WISA clips (`docs/a3/split.csv`, split == test), all treated as violation-free, so the "
     "only figure is the false-alarm rate (lower is better).",
     "- **AI**: 1,000 Physion-Eval clips (100 glitchy + 100 clean per generator, seed 0, `tools/a4_prepare_eval.py`). "
     "Physion only says glitch or no glitch, so only detection figures are meaningful.", "",
     "| Run | Real false alarms | AI false alarms | AI detection | AI AUROC |", "|---|---|---|---|---|"]
rows, by = [], []
for t in tags:
    rs = json.load(open(f"results/score_real_{t}/summary.json"))
    as_ = json.load(open(f"results/score_ai_{t}/summary.json"))
    assert not rs["failed"] and not as_["failed"], t
    r, a = rs["metrics"]["all"], as_["metrics"]["all"]
    L.append(f"| {t} | {r['false_alarm_rate']:.3f} | {a['false_alarm_rate']:.3f} | {a['detection_rate']:.3f} | {a['auroc']:.3f} |")
    rows.append([t, r["false_alarm_rate"], a["false_alarm_rate"], a["detection_rate"], a["auroc"]])
    by.append(as_["metrics"]["by_source"])
h = [x for x in rows if x[0].startswith("head")]
if len(h) > 1:
    def ms(i):
        return f"{st.mean(x[i] for x in h):.3f} +- {st.stdev(x[i] for x in h):.3f}"
    L.append(f"| frozen heads, mean +- sd ({len(h)} seeds) | {ms(1)} | {ms(2)} | {ms(3)} | {ms(4)} |")
L += ["", "AI AUROC by generator:", "", "| Generator | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
for g in sorted(by[0]):
    L.append(f"| {g} | " + " | ".join(f"{b[g]['auroc']:.3f}" for b in by) + " |")
L += ["", "## Reading", "",
      "- On clean real clips every run raises a false alarm on roughly a quarter to two fifths of clips. This is the "
      "figure the augmentation and real-mixing work should bring down.",
      "- On AI video, detection is close to chance (AUROC about 0.56 to 0.58). Only Veo 3.1 Fast is clearly above chance "
      "(about 0.62 to 0.67); Sora 2 is near 0.5. The LoRA run is not better than the frozen heads here, even though it is "
      "better on the synthetic splits.",
      "- The seed spread in real false alarms is large (0.27 to 0.38 across three heads), so differences of a few points "
      "between single runs mean little.",
      "- Physion glitches are not our three classes, so class accuracy and localisation are not reported.",
      "- Missing: Maidul's 4-block seed 0 run (no weights here). Score it with the same commands once its best.pt is "
      "available, then rerun this script with its tag added."]
open("results/a4_before_summary.md", "w", encoding="utf8").write("\n".join(L) + "\n")
w = csv.writer(open("results/a4_before.csv", "w", newline=""))
w.writerow(["run", "real_false_alarm", "ai_false_alarm", "ai_detection", "ai_auroc"])
w.writerows(rows)
print("\n".join(L[:16]))
