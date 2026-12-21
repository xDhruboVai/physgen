"""A8a: zero-shot vision-language model (VLM) baseline on ordinary video files.

    python -m baseline vlm-score --videos datasets/real_wisa_test --out results/vlm0_real --all-clean
    python -m baseline vlm-score --videos datasets/ai_physion --labels datasets/ai_physion/labels.csv --out results/vlm0_ai

The VLM sees N frames of the clip (resampled to 24 fps, centre-cropped as in `baseline.score`), each labelled with its
frame number, and is asked two things:
  1. a yes/no question; the score is logit("yes") - logit("no") of the first answer token (used for AUROC);
  2. a JSON answer {violation, class, onset_frame, offset_frame} (greedy decoding); the flag, class and segment come from it.
The VLM has no trained threshold: the flag is whatever the model answers. Nothing is tuned on the scored videos; fix the
prompt wording on synthetic validation clips before scoring any AI clip. Frames are labelled with indices into the sampled
list and mapped back to frames of the 24 fps clip. Outputs match `baseline.score`: scores.csv, summary.json, run.json.
"""
import json
import os
import re

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # do not download and run prebuilt kernels from the Hub (also needs triton)

from physgen import features  # noqa: F401  first: it fixes the Hugging Face cache path

import numpy as np
import pandas as pd

from . import score as S

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
N_FRAMES = 16
PROMPT_VERSION = "v1"

INTRO = ("These are {n} frames, in time order, from one short video of everyday rigid objects (a ball, box, cup, dominoes "
         "or similar) filmed by a static camera. Each frame is preceded by its number.")
YESNO = (INTRO + " Does the video show anything that physics does not allow? Examples: an object passing through "
         "another, moving or stopping with nothing touching it, floating or falling upwards, a shadow that points the "
         "wrong way or does not follow its object, or an effect that happens before its cause. Answer with one word: "
         "yes or no.")
JSON_Q = (INTRO + " Decide whether the video breaks physics. Classes: 1 = shadow or lighting is inconsistent, 2 = mechanics "
          "(passing through objects, motion without contact, floating, impossible bounce), 3 = causality (an effect "
          "before its cause). Reply with only JSON: {{\"violation\": true or false, \"class\": 0 to 3 (0 if none), "
          "\"onset_frame\": frame number where it first appears or null, \"offset_frame\": frame number after which it "
          "is no longer visible or null}}. Frame numbers are those printed before the frames.")


def sample_indices(T, n=N_FRAMES):
    """n frame indices spread evenly over T frames (fewer if the clip is shorter)."""
    n = min(n, T)
    return [int(i) for i in np.linspace(0, T - 1, n).round()]


def parse_answer(text, idx):
    """JSON reply -> (violation, class, onset, offset) with onset/offset mapped to frames of the 24 fps clip.
    `idx` are the clip frame numbers of the sampled frames; the model names sampled-frame numbers (0..len-1).
    A reply that cannot be read counts as 'no violation' and is flagged by ok = False."""
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0))
    except (AttributeError, ValueError):
        return dict(ok=False, violation=False, cls=0, onset=None, offset=None)

    def frame(v, last):
        try:
            k = int(round(float(v)))
        except (TypeError, ValueError):
            return None
        k = min(max(k, 0), len(idx) - 1)
        return idx[k] + (1 if last else 0)  # offset is exclusive, like the labels

    violation = d.get("violation") is True or str(d.get("violation")).lower() == "true"
    try:
        cls = int(d.get("class", 0))
    except (TypeError, ValueError):
        cls = 0
    if not violation or cls not in (1, 2, 3):
        cls = cls if violation and cls in (1, 2, 3) else 0
    on, off = frame(d.get("onset_frame"), False), frame(d.get("offset_frame"), True)
    if not violation:
        on = off = None
    elif on is not None and off is not None and off <= on:
        off = on + 1
    return dict(ok=True, violation=violation and cls > 0, cls=cls, onset=on, offset=off)


def build_messages(frames, idx, question):
    from PIL import Image
    content = []
    for k, i in enumerate(idx):
        content += [{"type": "text", "text": f"Frame {k}:"}, {"type": "image", "image": Image.fromarray(frames[i])}]
    content.append({"type": "text", "text": question.format(n=len(idx))})
    return [{"role": "user", "content": content}]


class VLM:
    def __init__(self, model_id=MODEL, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device,
                                                               low_cpu_mem_usage=True).eval()  # weights go straight to the GPU, not through RAM
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes", "YES")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No", "NO")]

    def _inputs(self, messages):
        return self.proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                             return_tensors="pt").to(self.device)

    def yes_no_score(self, frames, idx):
        t = self.torch
        with t.no_grad():
            out = self.model(**self._inputs(build_messages(frames, idx, YESNO)))
        lp = out.logits[0, -1].float().log_softmax(-1)
        return float(t.logsumexp(lp[self.yes], 0) - t.logsumexp(lp[self.no], 0))

    def answer(self, frames, idx):
        t = self.torch
        inp = self._inputs(build_messages(frames, idx, JSON_Q))
        with t.no_grad():
            out = self.model.generate(**inp, max_new_tokens=80, do_sample=False)
        return self.proc.tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)


def run(videos, out, labels=None, all_clean=False, model_id=MODEL, n_frames=N_FRAMES, limit=None):
    import torch
    if labels and all_clean:
        raise SystemExit("use --labels or --all-clean, not both")
    files = S.find_videos(videos)
    if not files:
        raise SystemExit(f"no videos under {videos}")
    if limit:
        files = files[:limit]
    truth = S.match_labels(labels, files) if labels else None
    vlm = VLM(model_id)
    rows, failed = [], []
    for i, name in enumerate(files, 1):
        try:
            frames, fps = S.read_video(os.path.join(videos, name))
        except Exception as e:
            failed.append(dict(clip_file=name, error=str(e)))
            print(f"[{i}/{len(files)}] {name}: FAILED {e}", flush=True)
            continue
        idx = sample_indices(len(frames), n_frames)
        score = vlm.yes_no_score(frames, idx)
        text = vlm.answer(frames, idx)
        a = parse_answer(text, idx)
        row = dict(clip_file=name, source_fps=round(fps, 3), frames=len(frames), score=score, reply_ok=a["ok"],
                   pred_violation=a["violation"], pred_class=a["cls"], pred_onset=a["onset"], pred_offset=a["offset"],
                   padded=False, reply=text.replace("\n", " ")[:300])
        if truth:
            t = truth[name]
            row.update({k: t[k] for k in ("class", "onset_frame", "offset_frame", "source", "artefact") if k in t.index})
        elif all_clean:
            row["class"] = 0
        rows.append(row)
        print(f"[{i}/{len(files)}] {name}: score {score:+.2f} flagged {a['violation']} class {a['cls']}", flush=True)
    if not rows:
        raise SystemExit("no video could be read")
    P = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    P.to_csv(os.path.join(out, "scores.csv"), index=False)
    settings = dict(model=model_id, prompt_version=PROMPT_VERSION, n_frames=n_frames, yes_no_prompt=YESNO, json_prompt=JSON_Q,
                    peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None)
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(settings, f, indent=1)
    summary = dict(videos=len(P), failed=failed, flagged=float(P["pred_violation"].mean()),
                   unreadable_replies=int((~P["reply_ok"]).sum()), **{k: v for k, v in settings.items() if "prompt" not in k})
    if "class" in P.columns:
        summary["metrics"] = S.summarize(P)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    return summary


def main(a):
    run(a.videos, a.out, a.labels, a.all_clean, a.model, a.frames, a.limit)
