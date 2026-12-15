"""tools/compare_packs.py on tiny generated packs."""
import io
import lzma
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_packs as cp  # noqa: E402


def _tar(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _pack(path, members, preset=4):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in members.items():
            z.writestr(name, lzma.compress(data, preset=preset) if name.endswith(".xz") else data)
    return str(path)


SHARD = _tar({"c0.json": b'{"scene_seed": 1}', "c0.mp4": b"frames" * 100})
BASE = {"m2/shards/train/shard-000.tar.xz": SHARD, "m2/manifest/parts/train-000.parquet": b"PAR1",
        "m2/splits/train.json": b"[1]"}


def test_identical_packs(tmp_path):
    a, b = _pack(tmp_path / "a.pack", BASE), _pack(tmp_path / "b.pack", BASE)
    res = cp.compare(a, b, workers=1)
    md, same = cp.report(res, "A", "B", a, b, True)
    assert same and len(res["same"]) == 3 and not res["diff"]
    assert "holds the same data" in md


def test_recompressed_shard_counts_as_same_data(tmp_path):
    a, b = _pack(tmp_path / "a.pack", BASE, preset=1), _pack(tmp_path / "b.pack", BASE, preset=9)
    res = cp.compare(a, b, workers=1)
    md, same = cp.report(res, "A", "B", a, b, True)
    assert res["diff"] == ["m2/shards/train/shard-000.tar.xz"]  # xz bytes differ
    assert same and "differ only in their xz compression" in md


def test_changed_clip_and_missing_manifest_are_reported(tmp_path):
    changed = dict(BASE)
    changed["m2/shards/train/shard-000.tar.xz"] = _tar({"c0.json": b'{"scene_seed": 2}', "c0.mp4": b"frames" * 100})
    del changed["m2/manifest/parts/train-000.parquet"]
    changed["m2/README.txt"] = b"note"
    a, b = _pack(tmp_path / "a.pack", BASE), _pack(tmp_path / "b.pack", changed)
    res = cp.compare(a, b, workers=1)
    md, same = cp.report(res, "A", "B", a, b, True)
    assert not same
    assert res["only_a"] == ["m2/manifest/parts/train-000.parquet"] and res["only_b"] == ["m2/README.txt"]
    assert res["deep"]["m2/shards/train/shard-000.tar.xz"][2]["differ"] == ["c0.json"]
    assert "must not be mixed" in md
