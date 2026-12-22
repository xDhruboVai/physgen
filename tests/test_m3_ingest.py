"""tools/m3_ingest.py on small made-up videos and metadata files."""
import csv
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import m3_ingest as m3  # noqa: E402

PROMPTS = m3.read_prompts()


def have_ffmpeg():
    try:
        m3.find_ffmpeg()
        return True
    except SystemExit:
        return False


needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="no ffmpeg (pip install imageio-ffmpeg)")


def video(path, seconds, fps=24, scene=0, size=(160, 120)):
    """A blurred random background with a moving square."""
    w, h = size
    rng = np.random.default_rng(scene)
    bg = cv2.resize(rng.integers(0, 255, (6, 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert out.isOpened()
    for t in range(round(seconds * fps)):
        f = bg.copy()
        x = 5 + (t * 4) % (w - 40)
        f[40:60, x:x + 20] = (0, 0, 255)
        out.write(f)
    out.release()


def row(name, generator="GenA", prompt_id=1, **kw):
    return {**dict(original_name=name, generator=generator, version="1.0", prompt_id=prompt_id, date="2026-12-28",
                   seed="7", terms="research use allowed"), **kw}


def folder(path, rows, videos=()):
    path.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["original_name"] not in videos:
            (path / r["original_name"]).write_bytes(b"")
    with open(path / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def table(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def frames(path):
    return m3.scan(path)[0]


# ---- metadata (no ffmpeg needed) ----

def test_good_metadata_gets_the_prompt_text(tmp_path):
    f = folder(tmp_path / "a", [row("x.mp4", prompt_id=5), row("y.mov", "Real", 51, version="Pixel 8", seed="")])
    rows, problems = m3.collect([f], PROMPTS)
    assert problems == []
    assert rows[0]["prompt"] == PROMPTS[5]
    assert rows[1]["generator"] == "real"


@pytest.mark.parametrize("change, expected", [
    (dict(prompt_id=101), "not in prompts.csv"),
    (dict(prompt_id=""), "not in prompts.csv"),
    (dict(date="28/12/2026"), "YYYY-MM-DD"),
    (dict(terms=""), "terms is empty"),
    (dict(seed=""), "seed is empty"),
    (dict(generator="real", version=""), "dataset or recording device"),
    (dict(prompt="another prompt"), "differs from prompts.csv"),
])
def test_bad_metadata_is_reported(tmp_path, change, expected):
    _, problems = m3.collect([folder(tmp_path / "a", [row("x.mp4", **change)])], PROMPTS)
    assert len(problems) == 1 and expected in problems[0]


def test_real_clips_from_a_dataset_need_no_prompt(tmp_path):
    kw = dict(version="Physics-IQ", seed="", terms="dataset licence")
    f = folder(tmp_path / "a", [row("x.mp4", "real", "", **kw), row("y.mp4", "real", "", **kw)])
    rows, problems = m3.collect([f], PROMPTS)
    assert problems == [] and [(r["prompt_id"], r["prompt"]) for r in rows] == [("", ""), ("", "")]


def test_files_and_rows_must_match(tmp_path):
    f = folder(tmp_path / "a", [row("x.mp4"), row("gone.mp4", prompt_id=2)])
    (f / "gone.mp4").unlink()
    (f / "extra.mp4").write_bytes(b"")
    text = "\n".join(m3.collect([f], PROMPTS)[1])
    assert "gone.mp4 is not in the folder" in text and "extra.mp4 has no row" in text


def test_original_name_cannot_leave_the_folder(tmp_path):
    f = folder(tmp_path / "a", [row("x.mp4")])
    (f / "metadata.csv").write_text(",".join(m3.META) + "\n../x.mp4,G,1,1,2026-12-28,7,ok\n", encoding="utf-8")
    assert any("must be a file name" in p for p in m3.collect([f], PROMPTS)[1])


def test_one_clip_per_generator_and_prompt_across_folders(tmp_path):
    a = folder(tmp_path / "a", [row("x.mp4", "GenA", 3)])
    b = folder(tmp_path / "b", [row("x.mp4", "gena", 3), row("y.mp4", "GenB", 3)])
    problems = m3.collect([a, b], PROMPTS)[1]
    assert len(problems) == 1 and "already has a clip for prompt 3" in problems[0]


def test_metadata_problems_stop_before_anything_is_written(tmp_path):
    f = folder(tmp_path / "a", [row("x.mp4", terms="")])
    with pytest.raises(SystemExit, match="nothing converted"):
        m3.ingest([f], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_frame_rates_snap_to_the_exact_standard_rate():
    assert m3.snap_rate(29.97) == Fraction(30000, 1001)
    assert m3.snap_rate(23.976) == Fraction(24000, 1001)
    assert m3.snap_rate(24.0) == 24 and m3.snap_rate(30.0) == 30 and m3.snap_rate(16.0) == 16
    assert m3.snap_rate(18.0) == 18  # not a standard rate: kept


def test_near_duplicates_need_most_bits_equal():
    rng = np.random.default_rng(0)
    a, c = rng.random((5, 64)) > 0.5, rng.random((5, 64)) > 0.5
    b = a.copy()
    b[:, :3] ^= True
    assert m3.near_duplicates([("a", a), ("b", b), ("c", c)]) == [("a", "b", 3.0)]


# ---- conversion ----

@needs_ffmpeg
@pytest.mark.parametrize("fps, seconds, kept", [(24, 3, 72), (30, 8, 180), (16, 5, 80), (30000 / 1001, 7, 179)])
def test_native_rate_and_trim(tmp_path, fps, seconds, kept):
    video(tmp_path / "in.mp4", seconds, fps)
    r = m3.convert(m3.find_ffmpeg(), tmp_path / "in.mp4", tmp_path / "out.mp4")
    assert r["error"] is None and r["frames"] == kept
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(fps, abs=1e-3)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode().lower()
    assert fourcc in ("avc1", "h264")
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (160, 120)


@needs_ffmpeg
def test_no_frame_is_dropped_or_repeated(tmp_path):
    video(tmp_path / "in.mp4", 3, 30)
    m3.convert(m3.find_ffmpeg(), tmp_path / "in.mp4", tmp_path / "out.mp4")
    a, b = cv2.VideoCapture(str(tmp_path / "in.mp4")), cv2.VideoCapture(str(tmp_path / "out.mp4"))
    A, B = [[c.read()[1].astype(float) for _ in range(90)] for c in (a, b)]
    for t in range(90):  # every output frame looks like its own input frame, not like the one before or after
        near = [n for n in (t - 1, t, t + 1) if 0 <= n < 90]
        assert min(near, key=lambda n: np.abs(B[t] - A[n]).mean()) == t


@needs_ffmpeg
def test_uneven_frame_times_are_noticed(tmp_path):
    video(tmp_path / "even.mp4", 3, 30)
    subprocess.run([m3.find_ffmpeg(), "-y", "-i", str(tmp_path / "even.mp4"), "-vf", "select='not(eq(mod(n,37),5))'",
                    "-fps_mode", "vfr", "-c:v", "libx264", str(tmp_path / "gaps.mp4")], check=True, capture_output=True)
    ff = m3.find_ffmpeg()
    even = m3.convert(ff, tmp_path / "even.mp4", tmp_path / "o1.mp4")
    gaps = m3.convert(ff, tmp_path / "gaps.mp4", tmp_path / "o2.mp4")
    assert not even["uneven"] and gaps["uneven"]
    assert gaps["fps"] == 30 and abs(gaps["frames"] - 90) <= 1  # real time is kept


@needs_ffmpeg
def test_length_limits(tmp_path):
    video(tmp_path / "short.mp4", 1.5)
    video(tmp_path / "just.mp4", 2)
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    ff = m3.find_ffmpeg()
    assert "shorter than 2 s (1.50 s)" in m3.convert(ff, tmp_path / "short.mp4", tmp_path / "o1.mp4")["error"]
    assert m3.convert(ff, tmp_path / "just.mp4", tmp_path / "o2.mp4")["error"] is None
    assert "cannot be read" in m3.convert(ff, tmp_path / "broken.mp4", tmp_path / "o3.mp4")["error"]


@needs_ffmpeg
def test_sound_and_metadata_are_removed_and_odd_sizes_work(tmp_path):
    video(tmp_path / "v.mp4", 3)
    ff = m3.find_ffmpeg()
    subprocess.run([ff, "-y", "-i", str(tmp_path / "v.mp4"), "-f", "lavfi", "-i", "sine=duration=3", "-vf", "scale=161:121",
                    "-c:v", "ffv1", "-c:a", "aac", "-metadata", "title=SecretGenerator", str(tmp_path / "in.mkv")],
                   check=True, capture_output=True)
    assert m3.convert(ff, tmp_path / "in.mkv", tmp_path / "out.mp4")["error"] is None
    info = subprocess.run([ff, "-i", str(tmp_path / "out.mp4")], capture_output=True, text=True).stderr
    assert "Audio:" not in info and "160x120" in info
    data = (tmp_path / "out.mp4").read_bytes()
    assert b"SecretGenerator" not in data


@needs_ffmpeg
def test_ingest_end_to_end(tmp_path, capsys):
    a, b = tmp_path / "raw_a", tmp_path / "raw_real"
    a.mkdir()
    b.mkdir()
    for i in range(1, 5):
        video(a / f"a{i}.mp4", 2.5, scene=i)
    video(a / "short.mp4", 1, scene=9)
    folder(a, [row(f"a{i}.mp4", prompt_id=i) for i in range(1, 5)] + [row("short.mp4", prompt_id=5)],
           videos=os.listdir(a))
    video(b / "r1.mp4", 7, 30, scene=20)
    shutil.copy(a / "a1.mp4", b / "copy.mp4")
    folder(b, [row("r1.mp4", "real", 51, version="Pixel 8", seed="", terms="own recording"),
               row("copy.mp4", "real", 52, version="Pixel 8", seed="", terms="own recording")], videos=os.listdir(b))
    out = tmp_path / "out"
    assert m3.ingest([a, b], out, seed=3) == 1
    printed = capsys.readouterr().out
    assert "a1.mp4" not in printed and "GenA" not in printed  # whoever runs it may annotate

    names = [f"v{i:04d}.mp4" for i in range(1, 7)]
    assert sorted(os.listdir(out / "clips")) == names
    assert sorted(os.listdir(out)) == ["clips", "private"]  # temporary files are gone
    src = table(out / "private" / "sources.csv")
    assert list(src[0]) == m3.SOURCES
    assert [r["clip_file"] for r in src] == names
    order = [r["original_name"] for r in src]
    assert sorted(order) == ["a1.mp4", "a2.mp4", "a3.mp4", "a4.mp4", "copy.mp4", "r1.mp4"] and order != sorted(order)
    assert all(r["prompt"] == PROMPTS[int(r["prompt_id"])] for r in src)
    # the row really describes that file: r1 is the only 6 s, 30 fps clip
    r1 = next(r["clip_file"] for r in src if r["original_name"] == "r1.mp4")
    assert [n for n in names if frames(out / "clips" / n) == 180] == [r1]
    mapping = table(out / "private" / "private_mapping.csv")
    assert [os.path.basename(r["original_path"]) for r in mapping] == order
    dup = table(out / "private" / "near_duplicates.csv")
    ids = {r["original_name"]: r["clip_file"] for r in src}
    assert [{d["clip_a"], d["clip_b"]} for d in dup] == [{ids["a1.mp4"], ids["copy.mp4"]}]
    rejected = table(out / "private" / "rejected.csv")
    assert len(rejected) == 1 and rejected[0]["prompt_id"] == "5" and "shorter" in rejected[0]["reason"]

    with pytest.raises(SystemExit, match="not empty"):
        m3.ingest([a, b], out)


@needs_ffmpeg
def test_check_reports_and_leaves_the_folder_unchanged(tmp_path, capsys):
    a = tmp_path / "raw"
    a.mkdir()
    video(a / "ok.mp4", 3)
    video(a / "short.mp4", 1)
    folder(a, [row("ok.mp4"), row("short.mp4", prompt_id=2)], videos=["ok.mp4", "short.mp4"])
    before = sorted(os.listdir(a))
    assert m3.main(["check", str(a)]) == 1
    printed = capsys.readouterr().out
    assert "ok.mp4: 24.000 fps, 3.00 s kept" in printed and "REJECTED  short.mp4" in printed
    assert sorted(os.listdir(a)) == before


def test_limits_match_the_protocol():
    assert (m3.MIN_S, m3.MAX_S) == (2, 6) and math.floor(m3.MIN_S * Fraction(30000, 1001)) == 59
