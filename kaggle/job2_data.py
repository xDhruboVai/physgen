"""Job 2 data: the pilot dataset as GitHub Release assets (too large for git itself).

    python kaggle/job2_data.py fetch --out /tmp/pilot     # groupmate: download and lay out the pilot root
    python kaggle/job2_data.py pack                       # data owner: write datasets/job2_meta.zip, list files to upload

Standard library only. `fetch` resumes: files already there with the right size are skipped.
"""
import argparse
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://github.com/xDhruboVai/physgen/releases/download/pilot-data/"
META = "job2_meta.zip"
INDEX = "shards.json"  # inside META: [[asset name, path under the pilot root, size in bytes]]


def pack(root=Path("datasets/pilot"), out=Path("datasets") / META):
    shards = sorted(root.glob("shards/*/*.tar"))
    names = [p.name for p in shards]
    if not shards or len(set(names)) != len(names):
        sys.exit("no shards, or two shards share a file name")
    index = [[p.name, p.relative_to(root).as_posix(), p.stat().st_size] for p in shards]
    small = [*root.glob("manifest/parts/*.parquet"), *root.glob("splits/*.json"), *root.glob("config-*.json")]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(INDEX, json.dumps(index))
        for p in small:
            z.write(p, p.relative_to(root).as_posix())
    print(out.as_posix())
    for p in shards:
        print(p.as_posix())


def download(url, path, size=None):
    if size is not None and path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, part)
    if size is not None and part.stat().st_size != size:
        sys.exit(f"{path.name}: incomplete download, run the same command again")
    os.replace(part, path)


def fetch(out, base=BASE):
    out = Path(out)
    meta = out / META
    download(base + META, meta)
    with zipfile.ZipFile(meta) as z:
        index = json.loads(z.read(INDEX))
        z.extractall(out, [n for n in z.namelist() if n != INDEX])
    for i, (name, rel, size) in enumerate(index, 1):
        download(base + name, out / rel, size)
        print(f"[{i}/{len(index)}] {rel}", flush=True)
    print(f"pilot root ready: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["fetch", "pack"])
    ap.add_argument("--out", default="datasets/pilot")
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args()
    fetch(a.out, a.base) if a.cmd == "fetch" else pack()
