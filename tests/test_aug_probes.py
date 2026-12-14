"""tools/a5_aug_probes.py on a tiny generated dataset."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import a5_aug_probes  # noqa: E402
from physgen import writer  # noqa: E402

CFG = dict(output=dict(format="jpeg", jpeg_quality=95))
T = 12


def make_root(root, n_scenes=12):
    w = writer.ShardWriter(root, "train", 10**6)
    rng = np.random.default_rng(0)
    for s in range(n_scenes):
        clips = []
        for c in range(4):
            frames = rng.integers(0, 255, (T, 32, 32, 3), dtype=np.uint8)
            meta = dict(
                clip_id=f"s{s}_c{c}", pair_id=f"s{s}_c0_c{c}", scene_seed=1000 + s, split="train", **{"class": c},
                subtype="a" if c else None, severity="mild" if c else None, timing="early" if c else None,
                scenario="drop" if s % 2 else "slide", num_frames=T, onset_frame=3 if c else -1,
                offset_frame=3 + 2 * c if c else -1, resolution=[32, 32], involved_objects=[],
                environment=dict(floor_texture="wood" if s % 3 else "tile", hdri="h%d" % (s % 2)),
                objects=[dict(role="dynamic", shape="cube" if s % 2 else "ball", material="metal", texture="none")],
                light={}, camera={}, violation_params={})
            clips.append((meta, writer.encode(frames, CFG)))
        w.write_scene(dict(scene_seed=1000 + s), clips)
    w.close()


def run(tmp_path, *extra):
    root = str(tmp_path / "ds")
    make_root(root)
    out = str(tmp_path / "out.csv")
    a5_aug_probes.main(["--root", root, "--out", out, *extra])
    return pd.read_csv(out)


def test_output_shape_and_pixel_free_probes(tmp_path):
    df = run(tmp_path)
    assert list(df.columns) == ["probe", "input", "binary_bal_acc_orig", "four_class_bal_acc_orig", "chance_binary",
                                "chance_classes", "binary_bal_acc_aug", "four_class_bal_acc_aug"]
    assert df["probe"].tolist() == ["P1", "P2", "P3", "P4", "P6", "P5", "P5b"]
    for p in ("P4", "P5", "P5b"):
        r = df[df["probe"] == p].iloc[0]
        assert r["four_class_bal_acc_orig"] == r["four_class_bal_acc_aug"] or (
            np.isnan(r["four_class_bal_acc_orig"]) and np.isnan(r["four_class_bal_acc_aug"]))


def test_strength_zero_is_identity_for_pixel_probes(tmp_path):
    df = run(tmp_path, "--strength", "0")
    for p in ("P1", "P2", "P3"):
        r = df[df["probe"] == p].iloc[0]
        assert abs(r["binary_bal_acc_orig"] - r["binary_bal_acc_aug"]) < 0.1  # strength 0 may still re-encode at JPEG q100, so allow a flipped clip
        assert abs(r["four_class_bal_acc_orig"] - r["four_class_bal_acc_aug"]) < 0.1  # strength 0 may still re-encode at JPEG q100, so allow a flipped clip
