"""A5: shortcut probes (P1-P6) on original frames vs. appearance-augmented frames -> results/m2_aug_probes.csv.

Reconstruction of the script behind results/m2_aug_probes.csv (the original was never committed). The settings of that
run, confirmed by Aman (who ran it) and reproduced on 15 December: split train, 2,000 clips, seed 0 (sampling and
augmentation seed), epoch 0, strength 1.0. These are the defaults below. With them this script reproduces 23 of the 24
values (every non-empty cell of the four metric columns) exactly; the augmented P6 four-class value is 0.2614 here and 0.2645 in the committed file. The original took the
P6 byte sizes of augmented clips from the stored (unaugmented) JPEGs; this script re-encodes the augmented frames, which
is the more faithful measurement.

Both columns use the SAME clips (scenes sampled once with default_rng(seed), as audit._features does). The augmented
pass runs every clip through baseline.augment with the scene's parameters. P4, P5 and P5b do not look at pixels, so
they are identical in both columns.

python tools/a5_aug_probes.py --root /path/to/dataset [--split train] [--max-clips 2000] [--seed 0] [--strength 1.0]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from baseline.augment import augment_frames, sample_params  # noqa: E402
from physgen import audit, config, writer  # noqa: E402

COLS = ["probe", "input", "binary_bal_acc_orig", "four_class_bal_acc_orig", "chance_binary", "chance_classes",
        "binary_bal_acc_aug", "four_class_bal_acc_aug"]


def make_transform(seed, epoch, strength):
    q = config.load(None)["output"]["jpeg_quality"]
    cfg = dict(output=dict(format="jpeg", jpeg_quality=q))

    def transform(frames, row):
        out = augment_frames(frames, sample_params(seed, epoch, int(row["scene_seed"]), strength))
        # P6 "hf" uses the byte sizes of the stored frames, so re-encode the augmented frames the way the writer does
        sizes = [len(b) for _, b in sorted(writer.encode(out, cfg).items())]
        return out, sizes
    return transform


def probe_rows(keep, F):
    """Same inputs and probes as audit.run_probes, from precomputed features F."""
    ids = keep["clip_id"].tolist()
    y4 = keep["class"].to_numpy()
    yb = (y4 > 0).astype(int)
    g = keep["scene_seed"].to_numpy()
    rows = {}
    for pid, key in (("P1", "single"), ("P2", "early"), ("P3", "motion"), ("P6", "hf")):
        X = np.stack([F[i][key] for i in ids])
        rows[pid] = (audit._probe(X, yb, g), audit._probe(X, y4, g))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="dataset root (with manifest/ and shards/)")
    ap.add_argument("--split", default="train", help="only manifest rows with this split ('' = all clips)")
    ap.add_argument("--max-clips", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--out", default="results/m2_aug_probes.csv")
    a = ap.parse_args(argv)

    clips, _ = audit._load(a.root)
    if a.split:
        clips = clips[clips["split"] == a.split]
    # pass 1: original frames; pass 2: augmented frames. Same seed -> same sampled scenes.
    keep, F0 = audit._features(a.root, clips, a.max_clips, np.random.default_rng(a.seed))
    keep2, F1 = audit._features(a.root, clips, a.max_clips, np.random.default_rng(a.seed),
                                transform=make_transform(a.seed, a.epoch, a.strength))
    assert keep["clip_id"].tolist() == keep2["clip_id"].tolist()
    p0, p1 = probe_rows(keep, F0), probe_rows(keep, F1)

    # probes that do not depend on pixels (as in audit.run_probes)
    import json
    y4 = keep["class"].to_numpy()
    g = keep["scene_seed"].to_numpy()
    yb = (y4 > 0).astype(int)
    meta = pd.get_dummies(pd.DataFrame(dict(
        scenario=keep["scenario"],
        floor=keep["environment"].map(lambda e: json.loads(e)["floor_texture"]),
        hdri=keep["environment"].map(lambda e: json.loads(e)["hdri"]),
        shapes=keep["objects"].map(lambda o: "+".join(sorted(x["shape"] for x in json.loads(o) if x["role"] == "dynamic"))),
        materials=keep["objects"].map(lambda o: "+".join(sorted(x["material"] for x in json.loads(o) if x["role"] == "dynamic"))),
    ))).to_numpy(float)
    p4 = (audit._probe(meta, yb, g), audit._probe(meta, y4, g))
    v = keep[keep["class"] > 0]
    T = v["num_frames"].to_numpy(float)
    yv, gv = v["class"].to_numpy(), v["scene_seed"].to_numpy()
    p5 = audit._probe((v["onset_frame"] / T).to_numpy()[:, None], yv, gv)
    p5b = audit._probe(((v["offset_frame"] - v["onset_frame"]) / T).to_numpy()[:, None], yv, gv)

    nan, c4 = float("nan"), 1 / len(np.unique(y4))
    names = dict(P1="single frame", P2="first 8 frames (pre-onset)", P3="motion energy / optical flow",
                 P4="metadata (scenario, shapes, materials, floor, hdri)", P6="high-frequency / compression stats")
    rows = []
    for pid in ("P1", "P2", "P3", "P4", "P6"):
        o = p4 if pid == "P4" else p0[pid]
        u = p4 if pid == "P4" else p1[pid]
        rows.append([pid, names[pid], o[0], o[1], 0.5, c4, u[0], u[1]])
    for pid, name, val in (("P5", "onset position only (violating clips, 3-class)", p5),
                           ("P5b", "interval duration (informational: c3 is short by definition)", p5b)):
        rows.append([pid, name, nan, val, 0.5, 1 / 3, nan, val])
    res = pd.DataFrame(rows, columns=COLS)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res.to_csv(a.out, index=False)
    print(res.to_string(index=False))
    return res


if __name__ == "__main__":
    main()
