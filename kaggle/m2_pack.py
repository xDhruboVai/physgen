"""Pack / unpack the part of M2 that the Kaggle training runs need.

    python kaggle/m2_pack.py pack                          # writes datasets/m2_subset.pack
    python kaggle/m2_pack.py pack --train-scenes 40 --list # only show what would be packed
    python kaggle/m2_pack.py unpack m2_subset.pack <dest>  # writes <dest>/m2/

The subset is every shard holding one of the first --train-scenes train scenes (by scene seed, the ones
`baseline finetune --max-train-scenes` keeps) plus all of val and the test splits. A shard is taken whole, so it may
hold a few more train scenes: always train with `--max-train-scenes` set to the same number.

Same format as job2_pack.py (xz-compressed shards in a zip, named .pack so Kaggle does not unzip it). Standard
library only. The data is shared privately, never in git.
"""
import argparse
import json
import lzma
import os
import shutil
import sys
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from job2_pack import FILTERS, unpack

EVAL_SPLITS = ("val", "test_id", "test_ood_objects", "test_ood_env", "test_ood_scenario", "test_ood_subtype",
               "test_renderer")


def committed_shards(root, split):
    """[(shard tar, manifest part)] of a split. A shard without its manifest part was never committed."""
    out = []
    for part in sorted((root / "manifest/parts").glob(f"{split}-*.parquet")):
        shard = root / "shards" / split / f"shard-{part.stem[len(split) + 1:]}.tar"
        if not shard.is_file():
            sys.exit(f"{part.name} has no shard {shard}")
        out.append((shard, part))
    if not out:
        sys.exit(f"no committed shards for split {split} under {root}")
    return out


def shard_clips(shard):
    """Scene seed of every clip in a shard, from the clips' json members."""
    with tarfile.open(shard) as tf:
        return [json.load(tf.extractfile(m))["scene_seed"] for m in tf if m.name.endswith(".json")]


def select(root, train_scenes):
    train = [(shard, part, shard_clips(shard)) for shard, part in committed_shards(root, "train")]
    seeds = sorted({s for _, _, clips in train for s in clips})
    if len(seeds) < train_scenes:
        sys.exit(f"asked for {train_scenes} train scenes, {root} has {len(seeds)}")
    keep = set(seeds[:train_scenes])
    chosen = [(shard, part) for shard, part, clips in train if keep & set(clips)]
    n_clips = sum(s in keep for _, _, clips in train for s in clips)
    print(f"train: {train_scenes} of {len(seeds)} scenes, {n_clips} clips, {len(chosen)} of {len(train)} shards")
    for split in EVAL_SPLITS:
        shards = committed_shards(root, split)
        print(f"{split}: {sum(len(shard_clips(s)) for s, _ in shards)} clips, {len(shards)} shards")
        chosen += shards
    return chosen


def compress(src, dst):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with open(src, "rb") as f, lzma.open(part, "wb", filters=FILTERS) as g:
            shutil.copyfileobj(f, g, 1 << 22)
        os.replace(part, dst)
    print(f"{dst.name}: {dst.stat().st_size / src.stat().st_size:.1%}", flush=True)
    return dst


def pack(root, out, train_scenes, workers, list_only):
    chosen = select(root, train_scenes)
    shards = [s for s, _ in chosen]
    print(f"total: {len(shards)} shards, {sum(s.stat().st_size for s in shards) / 1e9:.1f} GB before compression",
          flush=True)
    if list_only:
        return
    tmp = out.with_name(out.stem + "_xz")  # kept on failure: a rerun skips the shards already compressed
    targets = [tmp / s.relative_to(root).with_name(s.name + ".xz") for s in shards]
    with ProcessPoolExecutor(workers) as pool:
        packed = list(pool.map(compress, shards, targets))
    files = [(p, p.relative_to(tmp)) for p in packed]
    extra = [part for _, part in chosen] + sorted(root.glob("splits/*.json")) + sorted(root.glob("config-*.json"))
    files += [(p, p.relative_to(root)) for p in extra]
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for path, rel in files:
            z.write(path, (Path("m2") / rel).as_posix())
    os.replace(part, out)
    shutil.rmtree(tmp)
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e9:.2f} GB")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--root", type=Path, default=Path("datasets/m2"))
    a.add_argument("--out", type=Path, default=Path("datasets/m2_subset.pack"))
    a.add_argument("--train-scenes", type=int, default=2000)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--list", action="store_true", help="show the selection and its size, write nothing")
    a = sub.add_parser("unpack")
    a.add_argument("archive")
    a.add_argument("dest")
    a = p.parse_args()
    if a.cmd == "unpack":
        unpack(a.archive, a.dest)
    else:
        pack(a.root, a.out, a.train_scenes, a.workers, a.list)


if __name__ == "__main__":
    main()
