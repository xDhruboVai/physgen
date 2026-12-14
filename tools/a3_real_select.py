"""A3: screen the downloaded WISA videos for a static camera and cut real clips.

python tools/a3_real_select.py scan  <videos dir> <out.csv>
python tools/a3_real_select.py cut   <scan.csv> <videos dir> <out dir> [--n 1000] [--seed 0] [--test-frac 0.3]

scan: per video, resolution, fps, duration, scene cuts, camera shift (phase correlation of
      consecutive frames sampled at 5 fps, robust to a moving object because the median is used).
cut:  keeps videos with no scene cut and a static camera, writes a 2.7 s clip (first valid
      window starting at 0.5 s, 16 fps preserved at source fps), and splits into train/test
      by hash of the file name BEFORE anything trains on them. Writes split.csv and excluded.csv.
"""
import csv
import hashlib
import os
import sys

import cv2
import numpy as np

CLIP_S = 2.7


def scan_one(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or n <= 0:
        return dict(ok=0, why="unreadable")
    step = max(1, int(round(fps / 8)))
    prev = None
    shifts, diffs = [], []
    lo, hi = int(0.5 * fps), min(n, int((0.5 + CLIP_S) * fps) + 1)  # only the window that gets cut
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for i in range(lo, hi):
        ok = cap.grab()
        if not ok:
            break
        if (i - lo) % step:
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        g =cv2.cvtColor(cv2.resize(f, (160, int(160 * h / w))), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g)
            shifts.append(float(np.hypot(dx, dy)))
            diffs.append(float(np.abs(prev - g).mean()))
        prev = g
    cap.release()
    if len(shifts) < 5:
        return dict(ok=0, why="too short")
    return dict(ok=1, why="", fps=round(fps, 2), frames=n, w=w, h=h, dur=round(n / fps, 2),
                shift_med=round(float(np.median(shifts)), 3),
                shift_p90=round(float(np.percentile(shifts, 90)), 3),
                diff_max=round(max(diffs), 2), diff_med=round(float(np.median(diffs)), 2))


def _job(a):
    cv2.setNumThreads(1)
    return a[1], scan_one(os.path.join(a[0], a[1]))


def scan(vdir, out):
    names = sorted(x for x in os.listdir(vdir) if x.endswith(".mp4"))
    # skip videos wider than 1920 px (4K/8K decode too slowly; 1080p and below leave plenty to choose from)
    import json
    meta = {x["video_name"]: x.get("width", 0) for x in json.load(open("downloads/a3/wisa/data/wisa-80k.json", encoding="utf8"))}
    big = [x for x in names if meta.get(x, 0) > 1920]
    names = [x for x in names if meta.get(x, 0) <= 1920]
    with open(os.path.splitext(out)[0] + "_skipped_large.txt", "w") as f:
        f.write("\n".join(big))
    print(f"skipping {len(big)} videos wider than 1920 px")
    rows = []
    from multiprocessing import Pool
    with Pool(6) as pool:
        for k, (nme, r) in enumerate(pool.imap(_job, [(vdir, x) for x in names], chunksize=4)):
            r["name"] = nme
            rows.append(r)
            if k % 25 == 0:
                w = 40
                f = int(w * k / len(names))
                print(f"\r[{'#' * f}{'-' * (w - f)}] {100 * k / len(names):5.1f}%  {k}/{len(names)}", end="", flush=True)
    keys = ["name", "ok", "why", "fps", "frames", "w", "h", "dur", "shift_med", "shift_p90", "diff_max", "diff_med"]
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nscanned {len(rows)} -> {out}")


def static(r):
    """No scene cut and little global camera shift."""
    if not int(r["ok"]):
        return "unreadable"
    if float(r["dur"]) < CLIP_S + 0.5:
        return "too short"
    if float(r["diff_max"]) > 40 and float(r["diff_max"]) > 6 * max(float(r["diff_med"]), 1.0):
        return "scene cut"
    if float(r["shift_med"]) > 0.15 or float(r["shift_p90"]) > 0.6:
        return "camera motion"
    return ""


def cut(scan_csv, vdir, out, n=1000, seed=0, test_frac=0.3):
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(scan_csv)))
    good, bad = [], []
    for r in rows:
        why = static(r)
        (bad if why else good).append((r, why))
    good.sort(key=lambda t: hashlib.sha256(f"{seed}{t[0]['name']}".encode()).hexdigest())
    good = good[:n]
    keep = []
    for r, _ in good:
        src = os.path.join(vdir, r["name"])
        dst = os.path.join(out, r["name"])
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(3)), int(cap.get(4))
        nf = int(round(CLIP_S * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(0.5 * fps))
        vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        c = 0
        while c < nf:
            ok, f = cap.read()
            if not ok:
                break
            vw.write(f)
            c += 1
        vw.release()
        cap.release()
        if c == nf:
            keep.append(r["name"])
        else:
            os.remove(dst)
            bad.append((r, "short after cut"))
    # split by name hash, before any training
    def is_test(nme):
        return int(hashlib.sha256(("split" + nme).encode()).hexdigest(), 16) % 1000 < test_frac * 1000
    with open(os.path.join(out, "split.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", "split"])
        for nme in sorted(keep):
            wr.writerow([nme, "test" if is_test(nme) else "train"])
    with open(os.path.join(out, "excluded.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", "reason"])
        for r, why in sorted(bad, key=lambda t: t[0]["name"]):
            wr.writerow([r["name"], why])
    nt = sum(is_test(x) for x in keep)
    print(f"kept {len(keep)} (train {len(keep) - nt}, test {nt}); excluded {len(bad)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "scan":
        scan(a[1], a[2])
    else:
        kw = {}
        for i, x in enumerate(a):
            if x in ("--n", "--seed"):
                kw[x[2:]] = int(a[i + 1])
            if x == "--test-frac":
                kw["test_frac"] = float(a[i + 1])
        cut(a[1], a[2], a[3], **kw)
