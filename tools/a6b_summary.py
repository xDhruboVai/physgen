"""A6b: does appearance augmentation change the real-clip false alarms and the AI-clip figures?

Reads results/score_{real,ai}_<tag>/summary.json (made by `python -m baseline score`, see docs/tasks/aman.md A4/A6b)
and writes results/a6b_aug_summary.md and results/a6b_aug.csv.

python tools/a6b_summary.py
"""
import csv
import json
import statistics as st

GROUPS = {
    "LoRA last 4 (no augmentation)": ["lora8_last4_s0", "lora8_last4_s1", "lora8_last4_s2"],
    "LoRA last 4 + augmentation (strength 1.0)": ["lora8_last4_aug_s0", "lora8_last4_aug_s1", "lora_aug_s2"],
}
KEYS = ["real_false_alarm", "ai_false_alarm", "ai_detection", "ai_auroc"]


def load(tag):
    r = json.load(open(f"results/score_real_{tag}/summary.json"))
    a = json.load(open(f"results/score_ai_{tag}/summary.json"))
    assert not r["failed"] and not a["failed"], tag
    x, y = r["metrics"]["all"], a["metrics"]["all"]
    gen = {g: v["auroc"] for g, v in a["metrics"]["by_source"].items()}
    return dict(real_false_alarm=x["false_alarm_rate"], ai_false_alarm=y["false_alarm_rate"],
                ai_detection=y["detection_rate"], ai_auroc=y["auroc"], thr_clip=r["thr_clip"], gen=gen)


def ms(vals):
    return f"{st.mean(vals):.3f} +- {st.stdev(vals):.3f}"


data = {t: load(t) for g in GROUPS.values() for t in g}
names = list(GROUPS)
L = ["# A6b: augmentation, real and AI video (3 seeds each)", "",
     "Scored with `python -m baseline score` (thresholds from synthetic validation, stored in each run.json; nothing tuned on "
     "these videos). Real = the 295 held-out WISA clips, all treated as violation-free; AI = 1,000 Physion-Eval clips "
     "(`tools/a4_prepare_eval.py`). Every run uses 2,000 training scenes, LoRA rank 8 on the last 4 blocks, 6 epochs.", "",
     "| Run | Real false alarms | AI false alarms | AI detection | AI AUROC |", "|---|---|---|---|---|"]
for n, tags in GROUPS.items():
    for t in tags:
        d = data[t]
        L.append(f"| {t} | {d['real_false_alarm']:.3f} | {d['ai_false_alarm']:.3f} | {d['ai_detection']:.3f} | {d['ai_auroc']:.3f} |")
L += ["", "Mean +- sample sd (n-1) over 3 seeds:", "", "| Setup | Real false alarms | AI false alarms | AI detection | AI AUROC |", "|---|---|---|---|---|"]
stats = {}
for n, tags in GROUPS.items():
    stats[n] = {k: [data[t][k] for t in tags] for k in KEYS}
    L.append(f"| {n} | " + " | ".join(ms(stats[n][k]) for k in KEYS) + " |")
a, b = names
L += ["", "Difference (augmentation minus plain), and whether it is larger than the seed spread (sample sd (n-1) of either group):", "",
      "| Figure | Difference | Larger than both sample sds (n-1)? |", "|---|---|---|"]
verdict = {}
for k in KEYS:
    diff = st.mean(stats[b][k]) - st.mean(stats[a][k])
    big = abs(diff) > max(st.stdev(stats[a][k]), st.stdev(stats[b][k]))
    verdict[k] = (diff, big)
    L.append(f"| {k} | {diff:+.3f} | {'yes' if big else 'no'} |")
gens = sorted(data[GROUPS[a][0]]["gen"])
L += ["", "AI AUROC by generator, mean over 3 seeds:", "", "| Generator | plain | augmentation |", "|---|---|---|"]
for g in gens:
    L.append(f"| {g} | {st.mean(data[t]['gen'][g] for t in GROUPS[a]):.3f} | {st.mean(data[t]['gen'][g] for t in GROUPS[b]):.3f} |")


def word(k):
    return "larger" if verdict[k][1] else "not larger"


L += ["", "## Reading", "",
      f"- Real clean clips flagged: {st.mean(stats[a]['real_false_alarm']):.3f} without and "
      f"{st.mean(stats[b]['real_false_alarm']):.3f} with augmentation (difference {verdict['real_false_alarm'][0]:+.3f}; "
      f"{word('real_false_alarm')} than the seed spread, sample sd (n-1)).",
      f"- AI AUROC: {st.mean(stats[a]['ai_auroc']):.3f} without and {st.mean(stats[b]['ai_auroc']):.3f} with augmentation "
      f"(difference {verdict['ai_auroc'][0]:+.3f}; {word('ai_auroc')} than the seed spread, sample sd (n-1)). AUROC does not depend on the "
      "threshold, so it is the fairer figure for detection.",
      f"- AI false alarms ({verdict['ai_false_alarm'][0]:+.3f}) and AI detection ({verdict['ai_detection'][0]:+.3f}) move in "
      "the same direction, which is what a change of the effective threshold does; they do not show a better or worse "
      "detector on their own.",
      "- Three seeds per setup and one training subset (2,000 scenes): the differences are indications, not proof.",
      "- The augmented seeds 0 and 1 were trained on Kaggle (`results/kaggle_job9_*`), seed 2 locally (`results/m2_lora_aug_s2`); "
      "the plain runs were trained on Kaggle (`results/kaggle_job7_lora8_last4_s?`)."]
open("results/a6b_aug_summary.md", "w", encoding="utf8", newline="\n").write("\n".join(L) + "\n")
with open("results/a6b_aug.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["setup", "run"] + KEYS)
    for n, tags in GROUPS.items():
        for t in tags:
            w.writerow([n, t] + [data[t][k] for k in KEYS])
print("\n".join(L))
