"""Video scoring on a tiny random VideoMAE and generated videos (CPU, no dataset, no downloads).
Run: python tests/test_score.py"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from physgen import features  # noqa: E402  (must precede huggingface_hub imports)
import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import VideoMAEConfig, VideoMAEModel  # noqa: E402

from baseline import finetune, score  # noqa: E402
from baseline.model import TemporalHead  # noqa: E402

WIN, STRIDE = 16, 8


def tiny_backbone(model_id=None):
    cfg = VideoMAEConfig(image_size=score.SIZE, patch_size=112, num_channels=3, num_frames=WIN, tubelet_size=2,
                         hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         use_mean_pooling=True)
    torch.manual_seed(0)
    return (VideoMAEModel(cfg).eval(), torch.nn.LayerNorm(32),
            features.TensorVideoProcessor(score.SIZE, [0.5] * 3, [0.5] * 3), 2)


def write_video(path, frames, fps, size=(320, 240)):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened()
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), (i * 3) % 255, np.uint8))
    w.release()


def make_run(folder, kind):
    os.makedirs(folder)
    torch.manual_seed(1)
    head = TemporalHead(32, score.CLIP // 2)
    run = dict(thr_clip=0.0, thr_frame=0.5)
    if kind == "frozen":
        run["features"] = f"tiny__model-w{WIN}-s{STRIDE}"
        torch.save(head.state_dict(), os.path.join(folder, "model.pt"))
    else:
        lora = 2 if kind == "lora" else 0
        enc = finetune.Encoder(*tiny_backbone(), 1, amp=False, lora=lora)
        with torch.no_grad():
            for p in enc.trainable():
                p.add_(0.05)
        run.update(features=f"end-to-end tiny/model w{WIN}-s{STRIDE}, x", window=WIN, stride=STRIDE,
                   unfreeze=0 if lora else 1, lora=lora, lora_blocks=2 if lora else 0)
        torch.save(dict(head=head.state_dict(), enc=enc.trainable_state()), os.path.join(folder, "best.pt"))
    with open(os.path.join(folder, "run.json"), "w") as f:
        json.dump(run, f)


def test_resampling_and_clip_starts(tmp):
    for fps, n, want in ((24, 48, 48), (48, 96, 48), (12, 24, 48), (30, 150, 120)):
        path = os.path.join(tmp, f"r{fps}.mp4")
        write_video(path, n, fps)
        frames, got_fps = score.read_video(path)
        assert abs(got_fps - fps) < 0.1 and abs(len(frames) - want) <= 1, (fps, len(frames), want)
        assert frames.shape[1:] == (score.SIZE, score.SIZE, 3)
    assert score.clip_starts(40) == [0] and score.clip_starts(64) == [0]
    assert score.clip_starts(128) == [0, 32, 64] and score.clip_starts(150) == [0, 32, 64, 86]


def test_scoring_end_to_end(tmp):
    videos = os.path.join(tmp, "videos")
    os.makedirs(os.path.join(videos, "sub"))
    write_video(os.path.join(videos, "short.mp4"), 40, 24)
    write_video(os.path.join(videos, "sub", "long.mp4"), 150, 24)
    with open(os.path.join(videos, "broken.mp4"), "wb") as f:
        f.write(b"not a video")
    labels = os.path.join(tmp, "labels.csv")
    pd.DataFrame([dict(clip_file="short.mp4", source="real", **{"class": 0}),
                  dict(clip_file="long.mp4", source="ai", onset_frame=20, offset_frame=60, **{"class": 2}),
                  dict(clip_file="broken.mp4", source="ai", **{"class": 1})]).to_csv(labels, index=False)
    for kind in ("frozen", "tuned", "lora"):
        run, out = os.path.join(tmp, kind), os.path.join(tmp, "out_" + kind)
        make_run(run, kind)
        s = score.score(run, videos, out, labels=labels, device="cpu")
        assert s["videos"] == 2 and [f["clip_file"] for f in s["failed"]] == ["broken.mp4"], s
        assert s["padded"] == 1 and s["metrics"]["all"]["clean"] == 1 and "auroc" in s["metrics"]["all"], s
        P = pd.read_csv(os.path.join(out, "scores.csv")).set_index("clip_file")
        assert P.loc["short.mp4", "frames"] == 40 and P.loc["sub/long.mp4", "clips"] == 4, P
        with open(os.path.join(out, "frames.json")) as f:
            probs = json.load(f)
        assert len(probs["short.mp4"]) == 40 and len(probs["sub/long.mp4"]) == 150
    s = score.score(os.path.join(tmp, "frozen"), videos, os.path.join(tmp, "clean"), all_clean=True, device="cpu")
    assert "false_alarm_rate" in s["metrics"]["all"] and "detection_rate" not in s["metrics"]["all"], s


def test_mismatched_weights_are_refused(tmp):
    run = os.path.join(tmp, "mismatch")
    make_run(run, "lora")
    path = os.path.join(run, "run.json")
    with open(path) as f:
        cfg = json.load(f)
    cfg.update(lora=0, unfreeze=1)
    with open(path, "w") as f:
        json.dump(cfg, f)
    try:
        score.load_run(run, "cpu")
    except SystemExit as e:
        assert "do not match" in str(e)
    else:
        raise AssertionError("mismatched weights were loaded")


if __name__ == "__main__":
    features.load_backbone = tiny_backbone
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as tmp:
                fn(tmp)
            print("ok", name)
