"""A4: build the two folders that `python -m baseline score` reads.

python tools/a4_prepare_eval.py   (run from the repo root)

- datasets/real_wisa_test/   the 295 held-out real clips (docs/a3/split.csv, split == test); score with --all-clean
- datasets/ai_physion/       a balanced sample of Physion-Eval: 100 glitchy + 100 clean clips per generator (seed 0),
                             plus labels.csv (class 0 = no glitch, 1 = glitch; Physion has no 3-way class, so only
                             detection figures mean anything; source = generator)
"""
import csv
import json
import os
import random
import shutil
import zipfile

SEED, PER = 0, 100

# real test clips
os.makedirs("datasets/real_wisa_test", exist_ok=True)
n = 0
for r in csv.DictReader(open("docs/a3/split.csv")):
    if r["split"] == "test":
        shutil.copy2(os.path.join("datasets/real_wisa", r["name"]), "datasets/real_wisa_test")
        n += 1
print("real test clips:", n)

# AI sample
meta = json.load(open("downloads/a3/physion/Physion_Eval_20260322.json", encoding="utf8"))
rng = random.Random(SEED)
chosen = []
for gen in sorted({m["model"] for m in meta}):
    for g in (0, 1):
        pool = sorted((m for m in meta if m["model"] == gen and m["has_glitches"] == g), key=lambda m: m["filename"])
        chosen += rng.sample(pool, min(PER, len(pool)))
os.makedirs("datasets/ai_physion", exist_ok=True)
with zipfile.ZipFile("downloads/a3/physion/videos.zip") as z:
    have = set(z.namelist())
    rows = []
    for m in chosen:
        member = f"videos/{m['filename']}.mp4"
        if member not in have:
            print("missing in zip:", member)
            continue
        with z.open(member) as src, open(os.path.join("datasets/ai_physion", m["filename"] + ".mp4"), "wb") as dst:
            shutil.copyfileobj(src, dst)
        rows.append(dict(clip_file=m["filename"] + ".mp4", source=m["model"], class_=int(m["has_glitches"]),
                         severity=m.get("glitch_severity", ""), category=m.get("Glitch_Category", "")))
with open("datasets/ai_physion/labels.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["clip_file", "source", "class", "severity", "category"])
    for r in rows:
        w.writerow([r["clip_file"], r["source"], r["class_"], r["severity"], r["category"]])
print("AI clips:", len(rows), "glitchy:", sum(r["class_"] for r in rows))
