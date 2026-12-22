"""M3a: turn raw generator outputs and real clips into the blind test set (docs/real_test_protocol.md, sections 1, 2, 4, 6).

Each input folder holds the raw videos and one `metadata.csv` with a row per video:

    original_name,generator,version,prompt_id,date,seed,terms
    kling_007.mp4,Kling,2.5,7,2026-12-28,1234,"paid plan, research use allowed (terms of 2026-12-01)"
    clip_0412.mp4,real,Physics-IQ,,2026-12-29,,"dataset licence, as stated by the authors"

`version` is the model version, or the dataset (or recording device) for generator `real`. `seed` may hold the settings instead.
`seed` and `prompt_id` may only be empty for `real`. `prompt` is filled in from docs/test_ai/prompts.csv.

    python tools/m3_ingest.py check  raw/kling raw/real                             each person, on their own clips; writes nothing
    python tools/m3_ingest.py ingest raw/* --out datasets/own_test                  once, with the folders of ALL FOUR people

Ingest all folders in ONE run: ids are shuffled within a run, so separate runs would repeat ids and their order would show the
generator. For the same reason `ingest` refuses an output folder that is not empty.

Every video is cut to its first 6 s, rejected if it is shorter than 2 s, and written as H.264 MP4 at its native frame rate and
resolution. Sound and embedded metadata are removed, because both can give the generator away. Output:

    clips/v0001.mp4 ...            the only folder the annotators get
    private/sources.csv            clip_file,generator,version,prompt_id,prompt,date,seed,original_name,terms
    private/private_mapping.csv    random id -> original path; NEVER commit it
    private/near_duplicates.csv    pairs to look at by hand (perceptual hash); nothing is removed
    private/rejected.csv           videos left out, with the reason

sources.csv also shows which generator made each clip: keep it from the annotators, and out of this public repository, until both
label files are in. Needs opencv and imageio-ffmpeg (requirements.txt), or an `ffmpeg` on PATH.
"""
import argparse
import csv
import datetime
import hashlib
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

MIN_S, MAX_S = 2, 6
PROMPTS = Path(__file__).resolve().parent.parent / "docs" / "test_ai" / "prompts.csv"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".gif"}
META = ["original_name", "generator", "version", "prompt_id", "date", "seed", "terms"]
SOURCES = ["clip_file", "generator", "version", "prompt_id", "prompt", "date", "seed", "original_name", "terms"]
RATES = [Fraction(n) for n in (8, 10, 12, 15, 16, 20, 24, 25, 30, 48, 50, 60)] + \
        [Fraction(n, 1001) for n in (24000, 30000, 60000)]
HASH_FRAMES = 5
NEAR_DUP_BITS = 8  # mean number of differing bits (of 64) per compared frame


# ---- metadata ----

def read_prompts(path=PROMPTS):
    with open(path, encoding="utf-8", newline="") as f:
        return {int(r["prompt_id"]): r["prompt"] for r in csv.DictReader(f)}


def read_folder(folder, prompts):
    """Rows of folder/metadata.csv plus `path` and `prompt`, and a list of problems."""
    folder = Path(folder)
    meta = folder / "metadata.csv"
    if not meta.is_file():
        return [], [f"{folder}: no metadata.csv"]
    with open(meta, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in META if c not in (reader.fieldnames or [])]
        if missing:
            return [], [f"{meta}: missing column(s) {', '.join(missing)}"]
        raw = [{k: (v or "").strip() for k, v in r.items() if isinstance(k, str)} for r in reader]
    rows, problems, listed = [], [], set()
    for line, r in enumerate(raw, start=2):
        where = f"{meta} line {line}"
        name = r["original_name"]
        path = folder / name
        if not name or Path(name).name != name:
            problems.append(f"{where}: original_name must be a file name in this folder, got {name!r}")
            continue
        if name.lower() in listed:
            problems.append(f"{where}: {name} is listed twice")
        listed.add(name.lower())
        if not path.is_file():
            problems.append(f"{where}: {name} is not in the folder")
        if r["generator"].lower() == "real":
            r["generator"] = "real"
        for c in ("generator", "version", "date", "terms") + (() if r["generator"] == "real" else ("seed",)):
            if not r[c]:
                hint = " (the dataset or recording device)" if c == "version" and r["generator"] == "real" else ""
                problems.append(f"{where}: {c} is empty{hint}")
        if r["date"]:
            try:
                datetime.datetime.strptime(r["date"], "%Y-%m-%d")
            except ValueError:
                problems.append(f"{where}: date must be YYYY-MM-DD, got {r['date']!r}")
        pid = int(r["prompt_id"]) if r["prompt_id"].isdecimal() else None
        if r["generator"] == "real" and not r["prompt_id"]:
            pass  # clips from an existing dataset do not follow our prompts
        elif pid not in prompts:
            problems.append(f"{where}: prompt_id {r['prompt_id']!r} is not in prompts.csv")
        elif r.get("prompt") and r["prompt"] != prompts[pid]:
            problems.append(f"{where}: prompt differs from prompts.csv id {pid}; all generators must use the same prompts")
        rows.append({**{c: r[c] for c in META}, "prompt_id": "" if pid is None else pid, "prompt": prompts.get(pid, ""), "path": path})
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in VIDEO_EXT and p.name.lower() not in listed:
            problems.append(f"{folder}: {p.name} has no row in metadata.csv")
    return rows, problems


def collect(folders, prompts):
    rows, problems = [], []
    seen_folders = set()
    for f in folders:
        key = Path(f).resolve()
        if key in seen_folders:
            problems.append(f"{f}: folder given twice")
            continue
        seen_folders.add(key)
        r, p = read_folder(f, prompts)
        rows += r
        problems += p
    seen = {}
    for r in rows:  # the design is one clip per generator and prompt
        key = (r["generator"].lower(), r["prompt_id"])
        if r["prompt_id"] != "" and key in seen:
            problems.append(f"{r['path']}: generator {r['generator']} already has a clip for prompt {r['prompt_id']} "
                            f"({seen[key]})")
        seen.setdefault(key, r["path"])
    return rows, problems


# ---- video ----

def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise SystemExit("ffmpeg not found: pip install imageio-ffmpeg")


def snap_rate(fps):
    """The exact standard rate next to a measured one. Phones vary their rate slightly (29.9 for 30), so 1 % is allowed."""
    best = min(RATES, key=lambda r: abs(float(r) - fps))
    return best if abs(float(best) - fps) <= 0.01 * fps else Fraction(fps).limit_denominator(1001)


def native_rate(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    return snap_rate(fps) if math.isfinite(fps) and 1 <= fps <= 240 else None


def uneven_timing(path):
    """None if the frames we keep are evenly spaced, otherwise the rate given by their usual spacing (the average is pulled down
    by missing frames). Filling gaps repeats frames, which can look like a stall, so the caller warns about it."""
    cap = cv2.VideoCapture(str(path))
    times = []
    while cap.grab() and (not times or times[-1] < MAX_S * 1000):
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    gaps = np.diff(times)
    if len(gaps) < 2:
        return None
    mid = np.median(gaps)
    return snap_rate(1000 / mid) if mid > 0 and (gaps.max() > 1.5 * mid or gaps.min() < 0.5 * mid) else None


def encode(ffmpeg, src, dst, rate):
    """First MAX_S seconds of src as constant-rate H.264. Returns (error or None, HDR yes/no)."""
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn",
           "-map_metadata", "-1", "-map_chapters", "-1",
           "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-fps_mode", "cfr", "-r", str(rate),
           "-frames:v", str(math.floor(MAX_S * rate)),
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-bf", "0", "-g", "12",  # no reordered frames and frequent keyframes: exact, quick stepping for the annotators
           "-fflags", "+bitexact", "-flags:v", "+bitexact", "-movflags", "+faststart", str(dst)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0 or not os.path.exists(dst):
        return (p.stderr.strip().splitlines() or ["unknown ffmpeg error"])[-1], False
    return None, bool(re.search(r"arib-std-b67|smpte2084", p.stderr.split("Output #0")[0]))


def phash(frame):
    """64-bit perceptual hash: signs of the low DCT frequencies of a 32x32 grey image against their median."""
    grey = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(grey.astype(np.float32))[:8, :8].flatten()
    return low > np.median(low[1:])


def scan(path):
    """Decode a finished clip: number of frames and the hashes of HASH_FRAMES evenly spaced frames."""
    cap = cv2.VideoCapture(str(path))
    hashes = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hashes.append(phash(frame))
    cap.release()
    if not hashes:
        return 0, None
    pick = np.linspace(0, len(hashes) - 1, HASH_FRAMES).round().astype(int)
    return len(hashes), np.stack([hashes[i] for i in pick])


def convert(ffmpeg, src, dst):
    """Convert one video. Returns a dict with `error` (None if the clip is usable), `fps`, `frames`, `hash`, `hdr`, `uneven`."""
    out = dict(error=None, fps=None, frames=0, hash=None, hdr=False, uneven=False)
    rate = native_rate(src)
    if rate is None:
        return {**out, "error": "cannot be read as a video"}
    usual = uneven_timing(src)
    rate = usual or rate
    out["fps"], out["uneven"] = rate, usual is not None
    err, out["hdr"] = encode(ffmpeg, src, dst, rate)
    if err:
        return {**out, "error": f"ffmpeg: {err}"}
    out["frames"], out["hash"] = scan(dst)
    if out["frames"] < math.floor(MIN_S * rate):
        out["error"] = f"shorter than {MIN_S} s ({out['frames'] / float(rate):.2f} s)"
    return out


def near_duplicates(items, max_bits=NEAR_DUP_BITS):
    """[(key, hash)] -> [(key_a, key_b, mean differing bits per frame)], closest first."""
    pairs = []
    for i, (a, ha) in enumerate(items):
        for b, hb in items[i + 1:]:
            d = float((ha != hb).sum(axis=1).mean())
            if d <= max_bits:
                pairs.append((a, b, d))
    return sorted(pairs, key=lambda p: p[2])


# ---- commands ----

def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def process(rows, tmp):
    ffmpeg = find_ffmpeg()
    for n, r in enumerate(rows):
        r["tmp"] = Path(tmp) / f"{n:05d}.mp4"
        r.update(convert(ffmpeg, r["path"], r["tmp"]))
        print(f"\r{n + 1}/{len(rows)} videos converted", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return [r for r in rows if not r["error"]], [r for r in rows if r["error"]]


def load_or_stop(folders, prompts_path):
    rows, problems = collect(folders, read_prompts(prompts_path))
    if problems:
        raise SystemExit("\n".join(problems) + f"\n{len(problems)} problem(s) in the metadata; nothing converted")
    if not rows:
        raise SystemExit("no videos listed")
    return rows


def check(folders, prompts_path=PROMPTS):
    """Convert into a temporary folder and report, for the person who made the clips. Returns the number of rejected videos."""
    rows = load_or_stop(folders, prompts_path)
    with tempfile.TemporaryDirectory() as tmp:
        good, bad = process(rows, tmp)
    for r in good:
        note = "  WARNING: HDR recording, colours will look washed out; record in SDR" if r["hdr"] else ""
        if r["uneven"]:
            note += "  WARNING: uneven frame times, some frames are repeated or dropped; use a constant frame rate"
        print(f"ok        {r['path'].name}: {float(r['fps']):.3f} fps, {r['frames'] / float(r['fps']):.2f} s kept{note}")
    for r in bad:
        print(f"REJECTED  {r['path'].name}: {r['error']}")
    for a, b, d in near_duplicates([(r["path"].name, r["hash"]) for r in good]):
        print(f"similar   {a} and {b} ({d:.1f} of 64 bits differ): check they are not the same clip")
    print(f"{len(good)} ok, {len(bad)} rejected")
    return len(bad)


def ingest(folders, out, prompts_path=PROMPTS, seed=None):
    """Write the blind set. Prints totals only: whoever runs this may also annotate. Returns the number of rejected videos."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"{out} is not empty. Ingest everything in one run into a new folder")
    rows = load_or_stop(folders, prompts_path)
    clips, private = out / "clips", out / "private"
    clips.mkdir(parents=True)
    private.mkdir()
    # shuffle before converting too, so that file times do not follow the input order
    rng = random.Random(secrets.randbits(64) if seed is None else seed)
    rng.shuffle(rows)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        good, bad = process(rows, tmp)
        for n, r in enumerate(good, start=1):
            r["clip_file"] = f"v{n:04d}.mp4"
            os.replace(r["tmp"], clips / r["clip_file"])
    write_csv(private / "sources.csv", SOURCES, [[r.get(c, "") if c != "original_name" else r["path"].name for c in SOURCES]
                                                 for r in good])
    write_csv(private / "private_mapping.csv", ["clip_file", "original_path", "original_sha256"],
              [[r["clip_file"], r["path"].resolve(), hashlib.sha256(r["path"].read_bytes()).hexdigest()] for r in good])
    dups = near_duplicates([(r["clip_file"], r["hash"]) for r in good])
    write_csv(private / "near_duplicates.csv", ["clip_a", "clip_b", "mean_bits_different"], [[a, b, f"{d:.1f}"] for a, b, d in dups])
    write_csv(private / "rejected.csv", ["original_path", "generator", "prompt_id", "reason"],
              [[r["path"].resolve(), r["generator"], r["prompt_id"], r["error"]] for r in bad])
    print(f"{len(good)} clips in {clips}")
    print(f"{len(bad)} rejected, {len(dups)} near-duplicate pair(s), {sum(r['hdr'] for r in good)} HDR, "
          f"{sum(r['uneven'] for r in good)} with uneven frame times: see {private}")
    print("Annotators: use clips/ only and do not open private/ before both label files are in.")
    if bad:
        print("To replace rejected videos, fix them and run again into a new folder, before any annotation starts.")
    return len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "ingest"):
        p = sub.add_parser(name)
        p.add_argument("folders", nargs="+", help="folders with raw videos and a metadata.csv")
        p.add_argument("--prompts", default=PROMPTS)
        if name == "ingest":
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    bad = check(a.folders, a.prompts) if a.cmd == "check" else ingest(a.folders, a.out, a.prompts)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
