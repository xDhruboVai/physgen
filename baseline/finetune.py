"""End-to-end fine-tuning of VideoMAE V2 + temporal head (doc section 10: frozen vs fine-tuned encoder).

Same input as the frozen baseline: 16-frame windows (stride 8 by default) over the whole clip, one feature per
tubelet (2 frames), overlapping windows averaged per time slot, the same TemporalHead on top, the same splits
and metrics. Differences: frames are read from the WebDataset shards and the encoder is trained.

Fits in 8 GB by (a) running the frozen first blocks in bf16 without gradients, (b) training only the last
`unfreeze` blocks (plus the final norm) with bf16 autocast and gradient checkpointing, and (c) sharing the
windows that are identical between a violating clip and its c0 partner (everything before the onset).

    python -m baseline finetune --root datasets/pilot --out results/ft_pilot --unfreeze 4
    python -m baseline finetune --root datasets/pilot --out results/ft_pilot --eval-only
    python -m baseline finetune --root datasets/pilot --out results/ft_lora --lora 8

`--lora R` is the lightweight alternative to `--unfreeze`: all encoder weights stay frozen and a rank-R correction
(LoRA) is trained on every linear layer of the last `--lora-blocks` blocks (default: all), plus the final norm.
The correction starts at zero, so training starts from the pretrained encoder.

Training resumes from out/ckpt.pt. `--max-minutes` and `--stop-file` stop cleanly (exit code 3) so that a shared
GPU can be handed over; rerun the same command to continue.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from physgen import features, writer  # noqa: F401  (features first: it fixes the Hugging Face cache path)
from physgen.audit import _load, iter_clips

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from . import metrics
from .augment import augment_scene, sample_params
from .model import TemporalHead, clip_scores
from .train import report, tune_thresholds, _val_metric

MODEL = "OpenGVLab/VideoMAEv2-Base"
PAUSED = 3  # exit code: stopped on request, rerun to continue


def _out(x):
    return x[0] if isinstance(x, tuple) else x


def amp_dtype():
    """bf16 where the GPU has it natively (Ampere and newer); fp16 on older cards such as Kaggle's T4, which only
    emulate bf16 and are several times slower with it."""
    old = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8
    return torch.float16 if old else torch.bfloat16


class LoRA(nn.Module):
    """weight -> weight + B @ A, with B zero at the start. Applied to the weight itself (not the layer's forward)
    because VideoMAE attention reads query/key/value weights directly."""

    def __init__(self, weight, rank):
        super().__init__()
        out_features, in_features = weight.shape
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, weight):
        return weight + (self.B @ self.A).to(weight.dtype)


class Encoder(nn.Module):
    """VideoMAE split into a frozen prefix (no gradients, half precision) and trainable last blocks: either the
    last `unfreeze` blocks in full, or (lora > 0) rank-`lora` adapters on the last `lora_blocks` blocks."""

    def __init__(self, model, post, proc, tubelet, unfreeze, amp=True, ckpt=True, lora=0, lora_blocks=None):
        super().__init__()
        self.model, self.post, self.tubelet, self.amp, self.ckpt = model, post, tubelet, amp, ckpt
        self.dtype = amp_dtype()
        layers = model.encoder.layer
        n = (len(layers) if lora_blocks is None else lora_blocks) if lora > 0 else unfreeze
        self.k = len(layers) - max(0, min(n, len(layers)))
        for p in self.parameters():
            p.requires_grad = False
        for layer in layers[self.k:]:
            if lora > 0:
                for lin in [m for m in layer.modules() if isinstance(m, nn.Linear)]:
                    parametrize.register_parametrization(lin, "weight", LoRA(lin.weight, lora))
            else:
                for p in layer.parameters():
                    p.requires_grad = True
        if n > 0 and post is not None:
            for p in post.parameters():
                p.requires_grad = True
        self.size = proc.size
        self.register_buffer("mean", proc.mean.clone(), persistent=False)
        self.register_buffer("std", proc.std.clone(), persistent=False)
        self.proc = proc

    def to_device(self, device):
        self.to(device)
        if self.amp and str(device).startswith("cuda"):  # frozen part in half precision: half the memory and no casts
            self.model.embeddings.to(self.dtype)
            for layer in self.model.encoder.layer[:self.k]:
                layer.to(self.dtype)
        return self

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_state(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in names}

    def normalize(self, windows):
        """(W, T, H, W, 3) uint8 on the device -> (W, T, 3, size, size) float, as TensorVideoProcessor."""
        if windows.shape[2] != self.size or windows.shape[3] != self.size:
            x = self.proc(list(windows.cpu().numpy()))["pixel_values"]
            return x.to(windows.device)
        x = windows.permute(0, 1, 4, 2, 3).float() / 255
        return (x - self.mean) / self.std

    def _tail(self, h):
        for layer in self.model.encoder.layer[self.k:]:
            if self.training and self.ckpt and torch.is_grad_enabled():
                h = checkpoint(lambda t, l=layer: _out(l(t)), h, use_reentrant=False)
            else:
                h = _out(layer(h))
        return h

    def forward(self, windows, chunk=16):
        """uint8 windows (W, T, H, W, 3) -> (W, slots, D) float32, one vector per tubelet slot."""
        outs = []
        slots = windows.shape[1] // self.tubelet
        for a in range(0, len(windows), chunk):
            x = self.normalize(windows[a:a + chunk])
            dev = x.device.type
            with torch.autocast(dev, dtype=self.dtype, enabled=self.amp and dev == "cuda"):
                with torch.no_grad():
                    h = self.model.embeddings(x.to(next(self.model.embeddings.parameters()).dtype), None)
                    for layer in self.model.encoder.layer[:self.k]:
                        h = _out(layer(h))
                h = self._tail(h)
                if self.model.layernorm is not None:
                    h = self.model.layernorm(h)
                t = features.temporal_tokens(h, slots)
                if self.post is not None:
                    t = self.post(t)
            outs.append(t.float())
        return torch.cat(outs)


def scene_slots(enc, group, window, stride, fps_slot):
    """group: [(row, frames uint8 (T,H,W,3))] of one scene -> list of (slots, D) tensors, one per clip.
    Windows ending before a violating clip's onset are identical to its c0 partner's: encoded once, shared."""
    device = next(enc.model.parameters()).device
    c0 = next((g for g, (row, _) in enumerate(group) if int(row["class"]) == 0), None)
    starts = lambda T: list(range(0, max(T - window, 0) + 1, stride))
    src, jobs = {}, []
    for g, (row, frames) in enumerate(group):
        for k, s in enumerate(starts(len(frames))):
            if c0 is not None and g != c0 and s + window <= int(row["onset_frame"]):
                src[g, k] = (c0, k)
            else:
                src[g, k] = (g, k)
                jobs.append((g, k, s))
    batch = torch.from_numpy(np.stack([group[g][1][s:s + window] for g, _, s in jobs])).to(device)
    feat = enc(batch)
    res = {(g, k): feat[i] for i, (g, k, _) in enumerate(jobs)}
    sp = feat.shape[1]
    out = []
    for g, (row, frames) in enumerate(group):
        n = len(frames) // fps_slot
        acc, cnt = feat.new_zeros(n, feat.shape[-1]), feat.new_zeros(n, 1)
        for k, s in enumerate(starts(len(frames))):
            a = s // fps_slot
            acc = acc + F.pad(res[src[g, k]], (0, 0, a, n - a - sp))
            cnt = cnt + F.pad(feat.new_ones(sp, 1), (0, 0, a, n - a - sp))
        out.append(acc / cnt.clamp(min=1))
    return out


def meta_row(row):
    return dict(clip_id=row.name, **{c: row[c] for c in (
        "pair_id", "scene_seed", "class", "subtype", "severity", "timing", "scenario", "split",
        "onset_frame", "offset_frame", "num_frames", "renderer")},
        camera_mode=json.loads(row["camera"]).get("mode", "static"))


def slot_labels(row, fps_slot):
    fc = np.asarray(row["frame_classes"])
    return fc.reshape(len(fc) // fps_slot, fps_slot).max(1)


def stream_scenes(root, clips, rng=None, pool=None, depth=3):
    """Decoded scenes [(row, frames)], shard by shard (shards in random order when rng is given), with JPEG
    decoding on a thread pool and the next scenes prepared in the background."""
    shards = list(clips["shard"].unique())
    if rng is not None:
        shards = [shards[i] for i in rng.permutation(len(shards))]
    own = pool is None
    pool = pool or ThreadPoolExecutor(4)

    def gen():
        for sh in shards:
            group, seed = [], None
            for row, sample in iter_clips(root, clips[clips["shard"] == sh]):
                if group and row["scene_seed"] != seed:
                    yield group
                    group = []
                seed = row["scene_seed"]
                group.append((row, sample))
            if group:
                yield group

    def decode(g):
        frames = list(pool.map(lambda rs: writer.decode(rs[1]), g))
        return [(r, f) for (r, _), f in zip(g, frames)]

    try:
        yield from features._prefetch((decode(g) for g in gen()), depth)
    finally:
        if own:
            pool.shutdown(wait=False)


def batches(it, n):
    buf = []
    for g in it:
        buf.append(g)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def forward_scenes(enc, head, scenes, window, stride, fps_slot):
    """-> logits (B, S, 4), labels (B, S), rows, (violating, c0) index pairs within the batch."""
    X, Y, rows, pairs = [], [], [], []
    for group in scenes:
        xs = scene_slots(enc, group, window, stride, fps_slot)
        c0 = next((i for i, (r, _) in enumerate(group) if int(r["class"]) == 0), None)
        for i, (row, _) in enumerate(group):
            if c0 is not None and i != c0:
                pairs.append((len(X) + i, len(X) + c0))
        X += xs
        Y += [slot_labels(r, fps_slot) for r, _ in group]
        rows += [r for r, _ in group]
    return head(torch.stack(X)), torch.as_tensor(np.stack(Y), device=X[0].device).long(), rows, pairs


@torch.no_grad()
def score_split(enc, head, root, clips, window, stride, fps_slot, scenes_per_step=2):
    enc.eval(), head.eval()
    M, S, V, C = [], [], [], []
    for scenes in batches(stream_scenes(root, clips), scenes_per_step):
        lg, _, rows, _ = forward_scenes(enc, head, scenes, window, stride, fps_slot)
        s, v = clip_scores(lg)
        S.append(s.cpu()), V.append(v.cpu()), C.append(lg[..., 1:].softmax(-1).cpu())
        M += [meta_row(r) for r in rows]
    return pd.DataFrame(M), torch.cat(S).numpy(), torch.cat(V).numpy(), torch.cat(C).numpy()


def _save(obj, path):
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


def finetune(root, out, model_id=MODEL, unfreeze=4, window=16, stride=8, epochs=6, lr_head=3e-4, lr_backbone=3e-5,
             scenes_per_step=2, accum=2, pairwise=False, margin=1.0, seed=0, max_minutes=None, stop_file=None,
             max_train_scenes=None, eval_only=False, amp=True, device=None, lora=0, lora_blocks=None, lr_lora=1e-4,
             augment=False, aug_strength=1.0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    clips, _ = _load(root)
    model, post, proc, tubelet = features.load_backbone(model_id)
    enc = Encoder(model, post, proc, tubelet, unfreeze, amp=amp, lora=lora, lora_blocks=lora_blocks).to_device(device)
    T = int(clips["num_frames"].iloc[0])
    fps_slot = tubelet
    head = TemporalHead(model.config.hidden_size, T // fps_slot).to(device)
    train_clips = clips[clips["split"] == "train"]
    if max_train_scenes:
        keep = sorted(train_clips["scene_seed"].unique())[:max_train_scenes]
        train_clips = train_clips[train_clips["scene_seed"].isin(keep)]
    freq = np.ones(4)
    for _, r in train_clips.iterrows():
        freq += np.bincount(slot_labels(r, fps_slot), minlength=4)
    weight = torch.tensor((freq.sum() / (4 * freq)) ** 0.5, dtype=torch.float32, device=device)
    groups = [dict(params=head.parameters(), lr=lr_head, weight_decay=0.05)]
    if enc.trainable():
        groups.append(dict(params=enc.trainable(), lr=lr_lora if lora > 0 else lr_backbone, weight_decay=0.01))
    opt = torch.optim.AdamW(groups)
    # fp16 gradients underflow without loss scaling; a no-op for bf16 and on CPU
    scaler = torch.amp.GradScaler("cuda", enabled=amp and str(device).startswith("cuda") and enc.dtype == torch.float16)
    n_scenes = train_clips["scene_seed"].nunique()
    total = epochs * max(1, n_scenes // (scenes_per_step * accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    os.makedirs(out, exist_ok=True)
    ck_path, best_path = os.path.join(out, "ckpt.pt"), os.path.join(out, "best.pt")
    state = dict(epoch=0, history=[], best_score=-1.0, best_epoch=-1, seconds=0.0)
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        head.load_state_dict(ck["head"])
        enc.load_state_dict(ck["enc"], strict=False)
        opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        state = ck["state"]
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        print(f"resumed after epoch {state['epoch']}", flush=True)
    started = t0 = time.time()  # t0: unsaved training time; started: the --max-minutes limit
    step = 0
    val_clips = clips[clips["split"] == "val"]

    def stop_requested():
        return (stop_file and os.path.exists(stop_file)) or (max_minutes and (time.time() - started) / 60 > max_minutes)

    def checkpoint_now():
        state["seconds"] += time.time() - t0
        _save(dict(head=head.state_dict(), enc=enc.trainable_state(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                   state=state, rng=rng.bit_generator.state), ck_path)

    while not eval_only and state["epoch"] < epochs:
        ep = state["epoch"]
        enc.train(), head.train()
        losses, micro = [], 0
        opt.zero_grad()
        stopped = False
        pool = ThreadPoolExecutor(4)
        stream = stream_scenes(root, train_clips, rng, pool)
        if augment:  # same parameters for every clip of a scene; training only; prepared in the background like decoding
            stream = features._prefetch((augment_scene(g, sample_params(seed, ep, g[0][0]["scene_seed"], aug_strength))
                                         for g in stream), 3)
        for scenes in batches(stream, scenes_per_step):
            lg, y, rows, pairs = forward_scenes(enc, head, scenes, window, stride, fps_slot)
            loss = F.cross_entropy(lg.reshape(-1, 4), y.reshape(-1), weight=weight)
            if pairwise and pairs:
                s, _ = clip_scores(lg)
                a, b = torch.tensor(pairs, device=device).T
                loss = loss + F.relu(margin - (s[a] - s[b])).mean()
            scaler.scale(loss / accum).backward()
            losses.append(loss.item())
            micro += 1
            if micro % accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(list(head.parameters()) + enc.trainable(), 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"epoch {ep} step {step} loss {np.mean(losses[-40:]):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
                if stop_requested():
                    stopped = True
                    break
        pool.shutdown(wait=False)
        if stopped:  # weights so far are kept; the unfinished epoch restarts on resume
            checkpoint_now()
            print("paused on request", flush=True)
            return PAUSED
        peak = torch.cuda.max_memory_allocated() / 2**30 if str(device).startswith("cuda") else 0.0
        print(f"epoch {ep} trained in {(time.time() - t0) / 60:.1f} min, peak GPU memory {peak:.1f} GB, {enc.dtype}", flush=True)
        Mv, sv, vv, cv = score_split(enc, head, root, val_clips, window, stride, fps_slot, scenes_per_step)
        m = metrics.summarize(metrics.predictions(Mv, sv, vv, cv, fps_slot, 0.0, 0.5))
        state["history"].append(dict(epoch=ep, loss=float(np.mean(losses)),
                                     **{k: m.get(k) for k in ("auroc", "segment_f1@0.5", "mean_tiou")}))
        if _val_metric(m) > state["best_score"]:
            state["best_score"], state["best_epoch"] = _val_metric(m), ep
            _save(dict(head=head.state_dict(), enc=enc.trainable_state()), best_path)
        state["epoch"] = ep + 1
        checkpoint_now()
        t0 = time.time()
        print(f"epoch {ep:2d} loss {np.mean(losses):.4f} val auroc {m.get('auroc', 0):.3f} "
              f"segF1@0.5 {m.get('segment_f1@0.5', 0):.3f} tIoU {m.get('mean_tiou', 0):.3f}", flush=True)
        if stop_requested() and state["epoch"] < epochs:
            print("paused on request", flush=True)
            return PAUSED

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    head.load_state_dict(best["head"])
    enc.load_state_dict(best["enc"], strict=False)
    per = {}
    for split in [s for s in ("val", "test_id", "test_ood_objects", "test_ood_env", "test_ood_scenario",
                              "test_ood_subtype", "test_renderer") if s in set(clips["split"])]:
        sc = clips[clips["split"] == split]
        per[split] = score_split(enc, head, root, sc, window, stride, fps_slot, scenes_per_step)
        print(f"scored {split}: {len(per[split][0])} clips", flush=True)
    Mv, sv, vv, cv = per["val"]
    thr_clip, thr_frame = tune_thresholds(Mv, sv, vv, cv, fps_slot)
    M = pd.concat([p[0] for p in per.values()], ignore_index=True)
    S, V, C = (np.concatenate([p[i] for p in per.values()]) for i in (1, 2, 3))
    n_blocks = len(model.encoder.layer) - enc.k
    what = f"LoRA rank {lora} on last {n_blocks} blocks" if lora > 0 else f"last {unfreeze} blocks trainable"
    run = dict(features=f"end-to-end {model_id} w{window}-s{stride}, {what}",
               pairwise=pairwise, unfreeze=0 if lora > 0 else unfreeze, lora=lora,
               lora_blocks=n_blocks if lora > 0 else 0, lr_lora=lr_lora if lora > 0 else None, window=window, stride=stride, epochs=epochs,
               lr_head=lr_head, lr_backbone=lr_backbone, scenes_per_step=scenes_per_step, accum=accum, seed=seed,
               augment=augment, aug_strength=aug_strength, amp=amp, amp_dtype=str(enc.dtype), best_epoch=state["best_epoch"], train_minutes=state["seconds"] / 60, thr_clip=thr_clip,
               thr_frame=thr_frame, history=state["history"], trainable_params=int(sum(p.numel() for p in enc.trainable())))
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(run, f, indent=1)
    report(out, run, M, fps_slot, lambda sel: (S[sel], V[sel], C[sel]))
    return 0


def main(a):
    code = finetune(a.root, a.out, a.model, a.unfreeze, a.window, a.stride, a.epochs, a.lr_head, a.lr_backbone,
                    a.scenes_per_step, a.accum, a.pairwise, seed=a.seed, max_minutes=a.max_minutes,
                    stop_file=a.stop_file, max_train_scenes=a.max_train_scenes, eval_only=a.eval_only,
                    lora=a.lora, lora_blocks=a.lora_blocks, lr_lora=a.lr_lora,
                    augment=a.augment, aug_strength=a.aug_strength)
    sys.exit(code)
