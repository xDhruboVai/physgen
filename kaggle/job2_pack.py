"""Pack / unpack the part of the pilot dataset that job 2 needs.

    python kaggle/job2_pack.py pack                              # writes datasets/job2_pilot.zip
    python kaggle/job2_pack.py unpack job2_pilot.zip <dest>      # writes <dest>/pilot/ (about 16 GB)

Each shard is stored xz-compressed inside the zip (a 64 MB window finds the frames that clips of a scene share), so
the zip is far smaller than the data and unpacking gives byte-identical shards. A normal unzip is not enough: use
`unpack`. Standard library only. The data is shared privately, never in git.
"""
import lzma
import os
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("datasets/pilot")
OUT = Path("datasets/job2_pilot.zip")
TMP = Path("datasets/job2_xz")
FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 4, "dict_size": 1 << 26}]


def compress(src):
    dst = TMP / src.relative_to(ROOT).with_name(src.name + ".xz")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with open(src, "rb") as f, lzma.open(part, "wb", filters=FILTERS) as g:
            shutil.copyfileobj(f, g, 1 << 22)
        os.replace(part, dst)
    print(f"{dst.name}: {dst.stat().st_size / src.stat().st_size:.1%}", flush=True)
    return dst


def pack():
    shards = sorted(ROOT.glob("shards/*/*.tar"))
    if not shards:
        sys.exit("no shards found: run from the repository root")
    with ProcessPoolExecutor(3) as pool:  # 3 workers: shared laptop
        packed = list(pool.map(compress, shards))
    files = [(p, p.relative_to(TMP)) for p in packed]
    for pat in ("manifest/parts/*.parquet", "splits/*.json", "config-*.json"):
        files += [(p, p.relative_to(ROOT)) for p in sorted(ROOT.glob(pat))]
    part = OUT.with_name(OUT.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for path, rel in files:
            z.write(path, (Path("pilot") / rel).as_posix())
    os.replace(part, OUT)
    shutil.rmtree(TMP)
    print(f"{OUT}: {len(files)} files, {OUT.stat().st_size / 1e9:.2f} GB")


def unpack(archive, dest):
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]  # folder entries are not files
        for i, name in enumerate(names, 1):
            xz = name.endswith(".tar.xz")
            out = Path(dest) / (name[:-3] if xz else name)
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_name(out.name + ".part")
            with z.open(name) as f, open(part, "wb") as g:
                shutil.copyfileobj(lzma.open(f) if xz else f, g, 1 << 22)
            os.replace(part, out)
            print(f"[{i}/{len(names)}] {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack()
    elif len(sys.argv) == 4 and sys.argv[1] == "unpack":
        unpack(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
