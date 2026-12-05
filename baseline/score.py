"""Score ordinary video files (real or AI-generated) with a trained run: the "before" and "after" figures.

    python -m baseline score --run results/pilot_ft_u4 --videos data/real --out results/score_real --all-clean
    python -m baseline score --run results/m2_head_s0 --videos data/ai --labels data/ai/labels.csv --out results/score_ai

--run is a fine-tuned or LoRA run (best.pt + run.json) or a frozen-head run (model.pt + run.json). Thresholds are the
ones tuned on synthetic validation data and stored in run.json; nothing is tuned on the scored videos.

Each video is resampled to 24 fps, resized (shortest edge) and centre-cropped to 224 px, and read as 64-frame clips,
as in training. Longer videos use overlapping clips (the video's score is the highest clip score, so compare videos of
similar length). Shorter videos are padded with their last frame, which can itself look like a violation: they are
marked `padded` and the padded frames are not scored.

--labels is a CSV as in docs/real_test_protocol.md: clip_file and class (0 = none), optionally onset_frame and
offset_frame (frames at 24 fps, offset exclusive), source and artefact. Outputs: scores.csv, frames.json (violation
probability per frame) and summary.json.
"""
import json
import os
import re

from physgen import features  # first: it fixes the Hugging Face cache path

import numpy as np
import pandas as pd
import torch

from . import metrics
from .finetune import Encoder, scene_slots
from .model import TemporalHead

FPS, CLIP, CLIP_STRIDE, SIZE = 24, 64, 32, 224
EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def load_run(run_dir, device, amp=True):
    """-> (encoder, head, run settings) for a fine-tuned/LoRA run or a frozen-head run."""
    with open(os.path.join(run_dir, "run.json")) as f:
        run = json.load(f)
    tuned = os.path.exists(os.path.join(run_dir, "best.pt"))
    if tuned:
        model_id = run["features"].split()[1]  # "end-to-end <model> w16-s8, ..."
        window, stride = run["window"], run["stride"]
        unfreeze, lora, lora_blocks = run["unfreeze"], run.get("lora", 0), run.get("lora_blocks") or None
        state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=True)
        head_state, enc_state = state["head"], state["enc"]
    else:
        path = os.path.join(run_dir, "model.pt")
        if not os.path.exists(path):
            raise SystemExit(f"{run_dir} has neither best.pt nor model.pt (weights are not stored in git)")
        m = re.fullmatch(r"(.+)-w(\d+)-s(\d+)", run["features"])
        model_id, window, stride = m[1].replace("__", "/"), int(m[2]), int(m[3])
        unfreeze, lora, lora_blocks = 0, 0, None
        head_state, enc_state = torch.load(path, map_location="cpu", weights_only=True), {}
    model, post, proc, tubelet = features.load_backbone(model_id)
    enc = Encoder(model, post, proc, tubelet, unfreeze, amp=amp, lora=lora, lora_blocks=lora_blocks)
    unknown = set(enc_state) - set(enc.state_dict())
    missing = {n for n, p in enc.named_parameters() if p.requires_grad} - set(enc_state)
    if unknown or (tuned and missing):  # never score with silently half-loaded weights
        raise SystemExit(f"encoder weights do not match run.json: unknown {sorted(unknown)[:3]}, "
                         f"missing {sorted(missing)[:3]}")
    enc.load_state_dict(enc_state, strict=False)
    head = TemporalHead(model.config.hidden_size, CLIP // tubelet)
    head.load_state_dict(head_state)
    settings = dict(model=model_id, window=window, stride=stride, tubelet=tubelet,
                    thr_clip=run["thr_clip"], thr_frame=run["thr_frame"])
    return enc.to_device(device).eval(), head.to(device).eval(), settings


def crop(frame):
    """Shortest edge to SIZE, then centre crop."""
    import cv2
    h, w = frame.shape[:2]
    if min(h, w) != SIZE:
        s = SIZE / min(h, w)
        h, w = max(SIZE, round(h * s)), max(SIZE, round(w * s))
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    top, left = (h - SIZE) // 2, (w - SIZE) // 2
    return frame[top:top + SIZE, left:left + SIZE]


def read_video(path):
    """-> (frames (T, SIZE, SIZE, 3) uint8 RGB at FPS, source fps)."""
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 1000:
            raise ValueError("cannot open the video or read its frame rate")
        out, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # output frame n shows the source frame nearest to time n / FPS (repeated or dropped as needed)
            n = 0
            while int(len(out) * fps / FPS + 0.5) == i:
                if not n:
                    small, n = crop(frame)[..., ::-1].copy(), 1
                out.append(small)
            i += 1
    finally:
        cap.release()
    if not out:
        raise ValueError("no frames decoded")
    return np.stack(out), fps


def clip_starts(T):
    """Start frames of the CLIP-long clips covering T frames; the last one ends at the last frame."""
    if T <= CLIP:
        return [0]
    starts = list(range(0, T - CLIP + 1, CLIP_STRIDE))
    if starts[-1] != T - CLIP:
        starts.append(T - CLIP)
    return starts


@torch.no_grad()
def score_video(enc, head, settings, frames):
    """-> dict(score, per-frame violation probability, per-frame class probabilities, clips, padded)."""
    T, tub = len(frames), settings["tubelet"]
    padded = T < CLIP
    if padded:
        frames = np.concatenate([frames, np.repeat(frames[-1:], CLIP - T, 0)])
    total = len(frames)
    viol, cls, count = np.zeros(total), np.zeros((total, 3)), np.zeros(total)
    best = -np.inf
    starts = clip_starts(total)
    for s in starts:
        group = [({"class": 0}, np.array(frames[s:s + CLIP]))]
        x = scene_slots(enc, group, settings["window"], settings["stride"], tub)[0]
        logits = head(x[None])[0]
        lp = logits.log_softmax(-1)
        odds = torch.logsumexp(lp[:, 1:], -1) - lp[:, 0]  # as model.clip_scores, per slot
        if not torch.isfinite(odds).all():
            raise RuntimeError("the model returned NaN or inf; try --no-amp")
        real = -(-min(T - s, CLIP) // tub)  # slots that hold at least one real frame
        best = max(best, float(odds[:real].max()))
        viol[s:s + CLIP] += np.repeat(odds.sigmoid().cpu().numpy(), tub)
        cls[s:s + CLIP] += np.repeat(logits[:, 1:].softmax(-1).cpu().numpy(), tub, axis=0)
        count[s:s + CLIP] += 1
    return dict(score=best, viol=(viol / count)[:T], cls=(cls / count[:, None])[:T], clips=len(starts), padded=padded)


def predict(r, thr_clip, thr_frame):
    seg = metrics.best_segment(r["viol"], thr_frame)
    flag = r["score"] > thr_clip
    cls = r["cls"][seg[0]:seg[1]].mean(0) if seg else r["cls"].max(0)
    return dict(pred_violation=flag, pred_class=int(cls.argmax()) + 1 if flag else 0,
                pred_onset=seg[0] if seg else None, pred_offset=seg[1] if seg else None)


def find_videos(folder):
    out = []
    for base, _, names in os.walk(folder):
        out += [os.path.relpath(os.path.join(base, n), folder).replace(os.sep, "/")
                for n in names if n.lower().endswith(EXTENSIONS)]
    return sorted(out)


def match_labels(path, files):
    """Label rows indexed like `files` (by relative path, else by unique file name). Every video needs a label."""
    L = pd.read_csv(path)
    if not {"clip_file", "class"} <= set(L.columns):
        raise SystemExit(f"{path} needs the columns clip_file and class")
    rows = {str(r["clip_file"]).replace("\\", "/"): r for _, r in L.iterrows()}
    if len(rows) != len(L):
        raise SystemExit(f"{path} lists a clip_file twice")
    names = [os.path.basename(f) for f in files]
    out, absent = {}, []
    for f, name in zip(files, names):
        if f in rows:
            out[f] = rows[f]
        elif name in rows and names.count(name) == 1:
            out[f] = rows[name]
        else:
            absent.append(f)
    if absent:
        raise SystemExit(f"{len(absent)} videos have no label, for example {absent[:3]}")
    unused = len(L) - len(out)
    if unused:
        print(f"warning: {unused} label rows match no video")
    return out


def _group_summary(P):
    from sklearn.metrics import roc_auc_score
    clean, bad = P[P["class"] == 0], P[P["class"] > 0]
    out = dict(videos=len(P), clean=len(clean), violating=len(bad))
    if len(clean):
        out["false_alarm_rate"] = float(clean["pred_violation"].mean())
    if len(bad):
        out["detection_rate"] = float(bad["pred_violation"].mean())
        out["class_accuracy"] = float((bad["pred_class"] == bad["class"]).mean())
    if len(clean) and len(bad):
        out["auroc"] = float(roc_auc_score(P["class"] > 0, P["score"]))
    if {"onset_frame", "offset_frame"} <= set(P.columns):
        timed = bad.dropna(subset=["onset_frame", "offset_frame"])
        if len(timed):
            out["mean_tiou"] = float(timed.apply(metrics._iou, axis=1).mean())
    return out


def summarize(P):
    """Overall and per-source figures for labelled videos. Rendering artefacts (artefact = 1) are kept apart."""
    art = P["artefact"].fillna(0).astype(int) == 1 if "artefact" in P.columns else pd.Series(False, index=P.index)
    main = P[~art]
    out = dict(all=_group_summary(main))
    if "source" in main.columns:
        out["by_source"] = {str(k): _group_summary(g) for k, g in main.groupby("source")}
    if art.any():
        out["artefacts"] = dict(videos=int(art.sum()), flagged=float(P[art]["pred_violation"].mean()))
    return out


def score(run_dir, videos, out, labels=None, all_clean=False, amp=True, device=None):
    if labels and all_clean:
        raise SystemExit("use --labels or --all-clean, not both")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    files = find_videos(videos)
    if not files:
        raise SystemExit(f"no videos under {videos}")
    truth = match_labels(labels, files) if labels else None  # fail on bad labels before the slow part
    enc, head, settings = load_run(run_dir, device, amp)
    rows, frames_out, failed = [], {}, []
    for i, name in enumerate(files, 1):
        try:
            frames, fps = read_video(os.path.join(videos, name))
        except Exception as e:  # one broken file must not lose the run; it is reported
            failed.append(dict(clip_file=name, error=str(e)))
            print(f"[{i}/{len(files)}] {name}: FAILED {e}", flush=True)
            continue
        r = score_video(enc, head, settings, frames)
        row = dict(clip_file=name, source_fps=round(fps, 3), frames=len(frames), clips=r["clips"], padded=r["padded"],
                   score=r["score"], **predict(r, settings["thr_clip"], settings["thr_frame"]))
        if truth:
            t = truth[name]
            row.update({k: t[k] for k in ("class", "onset_frame", "offset_frame", "source", "artefact") if k in t.index})
        elif all_clean:
            row["class"] = 0
        rows.append(row)
        frames_out[name] = [round(float(p), 4) for p in r["viol"]]
        print(f"[{i}/{len(files)}] {name}: score {r['score']:.2f} flagged {row['pred_violation']}", flush=True)
    if not rows:
        raise SystemExit("no video could be read")
    P = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    P.to_csv(os.path.join(out, "scores.csv"), index=False)
    with open(os.path.join(out, "frames.json"), "w") as f:
        json.dump(frames_out, f)
    summary = dict(run=run_dir, **settings, videos=len(P), failed=failed, flagged=float(P["pred_violation"].mean()),
                   padded=int(P["padded"].sum()))
    if "class" in P.columns:
        summary["metrics"] = summarize(P)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return summary


def main(a):
    score(a.run, a.videos, a.out, a.labels, a.all_clean, amp=not a.no_amp)
