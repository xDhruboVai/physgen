"""A8b: LoRA fine-tuning of the vision-language model that A8a scored zero-shot (baseline/vlm.py).

    python -m baseline vlm-finetune --root datasets/m2 --out results/vlm_lora_s0 --seed 0 --epochs 3
    torchrun --nproc_per_node=2 -m baseline vlm-finetune ...        # two GPUs, same result
    python -m baseline vlm-score --m2 datasets/m2 --split test_id --adapter results/vlm_lora_s0/best_adapter --out ...

Same frames, frame labels, prompts (v1) and scoring code as A8a; the only difference afterwards is the adapter.
Training data: the first --max-train-scenes train scenes (those of the other runs), one clip per scene and epoch
(half violation-free, half violating, classes 1-3 balanced), each with one of the two questions. LoRA on the
language model's attention and MLP layers; the vision tower is frozen. The loss is on the answer tokens and the
end-of-turn token only: their mean cross-entropy (--loss mean, the default), or with --loss decision the sum over the
decision tokens (yes/no; in the JSON answer the values of "violation" and "class") plus 0.1 times the mean of the rest.
After each epoch a fixed synthetic val subset is scored; the adapter with the best val AUROC is kept and scored on a
fixed subset of every synthetic test split. Real and AI-generated clips are never read.

--max-minutes pauses cleanly (exit code 3, and a file out/PAUSED, because torchrun does not pass the code on);
the same command resumes from out/ckpt.pt, in the middle of an epoch if necessary.
"""
import contextlib
import json
import math
import os
import platform
import re
import sys
import time
from datetime import timedelta

from . import vlm  # first: it sets USE_HUB_KERNELS and the Hugging Face cache path

import numpy as np
import pandas as pd

from physgen import features, writer
from physgen.audit import _load, iter_clips

from . import score as S
from .data import first_train_scenes

PAUSED = 3  # as baseline.finetune
TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
TEST_SPLITS = ("test_id", "test_ood_objects", "test_ood_env", "test_ood_scenario", "test_ood_subtype", "test_renderer")
SUBSET_COLUMNS = ["clip_id", "class", "scenario", "shard"]
REST_WEIGHT = 0.1  # --loss decision: weight of the mean cross-entropy of the other answer tokens


# ---- targets -----------------------------------------------------------------------------------------------------

def answer_frames(onset, offset, idx):
    """True onset and exclusive offset (24 fps clip frames) -> sampled-frame numbers that `vlm.parse_answer` maps back
    closest to them: onset -> idx[k], offset -> idx[k] + 1. The offset number is never before the onset number, so a
    violation lying wholly between two sampled frames becomes a one-frame segment at the sampled frame nearest its
    onset (the clip is still labelled violating)."""
    on = min(range(len(idx)), key=lambda k: abs(idx[k] - onset))
    off = min(range(len(idx)), key=lambda k: abs(idx[k] + 1 - offset))
    return on, max(off, on)


def json_target(cls, onset, offset, num_frames, idx):
    """The compact JSON answer the v1 JSON question asks for."""
    if int(cls) == 0:
        on = off = None
    else:
        on, off = answer_frames(float(onset), num_frames if pd.isna(offset) else float(offset), idx)
    return json.dumps(dict(violation=int(cls) > 0, **{"class": int(cls)}, onset_frame=on, offset_frame=off),
                      separators=(",", ":"))


def yesno_target(cls):
    return "yes" if int(cls) > 0 else "no"  # the lower-case tokens VLM.yes_no_score reads first


def target_text(row, num_frames, idx):
    """The answer to the row's question."""
    if row["question"] == "yesno":
        return yesno_target(row["class"])
    return json_target(row["class"], row["onset_frame"], row["offset_frame"], num_frames, idx)


def decision_weights(tok, text):
    """--loss decision: one weight per answer token and one for end-of-turn. 1 for a token that overlaps a decision
    value (the whole of "yes"/"no"; the values of "violation" and "class" in the JSON answer), REST_WEIGHT shared
    equally among the others."""
    if text in ("yes", "no"):
        spans = [(0, len(text))]
    else:
        found = [re.search(p, text) for p in (r'"violation":(true|false)', r'"class":(\d+)')]
        spans = [m.span(1) for m in found if m]
        if len(spans) != len(found):
            raise ValueError(f"no decision value in the answer {text!r}")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != tok.encode(text, add_special_tokens=False):
        raise ValueError(f"token offsets do not belong to the trained ids of {text!r}")
    hit = [any(a < end and start < b for start, end in spans) for a, b in enc["offset_mapping"]] + [False]
    if not any(hit):
        raise ValueError(f"no decision token in the answer {text!r}")
    rest = REST_WEIGHT / (len(hit) - sum(hit))
    return [1.0 if h else rest for h in hit]


# ---- which clip, which question, in which order ------------------------------------------------------------------

def epoch_plan(clips, seed, epoch):
    """One clip per scene of `clips`, in training order, with its question ("yesno" or "json"); depends only on
    (clips, seed, epoch). Half the scenes give their violation-free clip, half a violating one, classes 1-3 as equal
    as the scenes allow. The order goes shard by shard (shards shuffled, clips shuffled inside each) so that a shard
    is read once."""
    rng = np.random.default_rng([seed, epoch])
    clips = clips.sort_values("clip_id")
    scenes = [g for _, g in clips.groupby("scene_seed", sort=True)]
    scenes = [scenes[i] for i in rng.permutation(len(scenes))]
    want = len(scenes) // 2 + (len(scenes) % 2) * int(rng.integers(2))
    # scenes without a clean clip must give a violating one, scenes without violating clips a clean one
    scenes.sort(key=lambda g: 0 if not (g["class"] == 0).any() else (2 if not (g["class"] > 0).any() else 1))
    count, picked, n_viol = {1: 0, 2: 0, 3: 0}, [], 0
    for g in scenes:
        classes = sorted(set(int(c) for c in g["class"]) - {0})
        clean = (g["class"] == 0).any()
        if classes and (n_viol < want or not clean):
            low = min(count[c] for c in classes)
            options = [c for c in classes if count[c] == low]
            cls = options[rng.integers(len(options))]
            count[cls] += 1
            n_viol += 1
        else:
            cls = 0
        pool = g[g["class"] == cls]
        picked.append(pool.iloc[rng.integers(len(pool))])
    P = pd.DataFrame(picked).reset_index(drop=True)
    P["question"] = np.where(rng.permutation(len(P)) < (len(P) + int(rng.integers(2))) // 2, "yesno", "json")
    shards = sorted(P["shard"].unique())
    order = {s: i for i, s in zip(rng.permutation(len(shards)), shards)}
    P["_shard"], P["_in"] = P["shard"].map(order), rng.permutation(len(P))
    return P.sort_values(["_shard", "_in"]).drop(columns=["_shard", "_in"]).reset_index(drop=True)


def lr_at(step, total, warmup, lr):
    """Linear warm-up, then cosine to zero at `total` optimizer steps (step counts from 0)."""
    warmup = max(1, min(warmup, total // 10))
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def too_many_nonfinite(count, in_a_row, steps):
    return in_a_row >= 10 or (count >= 20 and count > 0.1 * steps)


# ---- fixed evaluation subsets ------------------------------------------------------------------------------------

def check_reference(sub, path):
    """The test_id subset must be the one A8a scored, so that before and after are compared on the same clips."""
    ref = pd.read_csv(path)
    a = sub[SUBSET_COLUMNS].astype(str).reset_index(drop=True)
    b = ref[SUBSET_COLUMNS].astype(str).reset_index(drop=True)
    a["shard"], b["shard"] = a["shard"].str.replace("\\", "/"), b["shard"].str.replace("\\", "/")
    if not a.equals(b):
        raise SystemExit(f"the test_id subset differs from {path} ({len(a)} vs {len(b)} rows): wrong dataset?")


def eval_subsets(root, per_class, splits):
    """split -> fixed subset (seed 0 whatever the training seed)."""
    have = set(pd.read_parquet(os.path.join(root, "manifest", "clips.parquet"))["split"])
    return {s: vlm.m2_subset(root, s, per_class) for s in ("val",) + TEST_SPLITS if s in have and s in splits}


# ---- model -------------------------------------------------------------------------------------------------------

def add_lora(model, rank, alpha):
    """LoRA (fp32) on the language model's attention and MLP linear layers; everything else is frozen."""
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", target_modules=TARGETS)
    model = get_peft_model(model, cfg, autocast_adapter_dtype=True)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and "language_model" in n and "visual" not in n for n in names), names[:5]
    return model


def save_adapter(model, path):
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    readme = os.path.join(path, "README.md")  # an empty model card template
    if os.path.exists(readme):
        os.remove(readme)


def example(proc, frames, row, idx):
    """(processor inputs ending in the generation prompt, answer token ids ending in end-of-turn)."""
    question = vlm.PROMPTS["v1"][0 if row["question"] == "yesno" else 1]
    inputs = proc.apply_chat_template(vlm.build_messages(frames, idx, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True, return_tensors="pt")
    text = target_text(row, len(frames), idx)
    tok = proc.tokenizer
    ids = tok.encode(text, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
    return inputs, ids


def answer_loss(model, inputs, ids, device, weights=None):
    """Cross-entropy of the answer tokens (and end-of-turn) after the prompt: their mean, or with `weights` (one per
    id) the weighted sum."""
    import torch
    n, L = len(ids), inputs["input_ids"].shape[1]
    target = torch.tensor([ids])
    batch = {}
    for k, v in inputs.items():
        if k not in ("pixel_values", "image_grid_thw") and v.ndim == 2 and v.shape[1] == L:
            tail = target if k == "input_ids" else torch.full((1, n), int(k == "attention_mask"), dtype=v.dtype)
            v = torch.cat([v, tail], 1)
        batch[k] = v.to(device)
    logits = model(**batch, logits_to_keep=n + 1, use_cache=False).logits[0, -(n + 1):-1].float()
    if weights is None:
        return torch.nn.functional.cross_entropy(logits, target[0].to(device))
    ce = torch.nn.functional.cross_entropy(logits, target[0].to(device), reduction="none")
    return (ce * ce.new_tensor(weights)).sum()


def stream_examples(proc, root, items, loss_kind="mean"):
    """items: plan rows in training order -> (inputs, answer ids, token weights or None for the mean) per row."""
    cache, shard = {}, None
    for j, (_, row) in enumerate(items.iterrows()):
        if row["shard"] != shard:
            shard = row["shard"]
            rest = items.iloc[j:]
            cache = {r.name: s for r, s in iter_clips(root, rest[rest["shard"] == shard])}
        frames = writer.decode(cache.pop(row["clip_id"]))
        idx = vlm.sample_indices(len(frames))
        weights = (decision_weights(proc.tokenizer, target_text(row, len(frames), idx))
                   if loss_kind == "decision" else None)
        yield (*example(proc, frames, row, idx), weights)


# ---- scoring -----------------------------------------------------------------------------------------------------

def score_subset(model, proc, device, root, sub, log=False):
    model.eval()
    scorer = vlm.VLM.wrap(proc, model, device)
    t = time.time()
    rows = vlm.score_items(scorer, vlm.iter_m2(root, sub), len(sub), log=log)
    return rows, (time.time() - t) / max(1, len(rows))


def _json(obj, path):
    with open(path + ".part", "w", newline="\n") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".part", path)


def _csv(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n")


# ---- training ----------------------------------------------------------------------------------------------------

def finetune(root, out, seed=0, epochs=3, max_train_scenes=2000, max_minutes=None, model_id=vlm.MODEL, rank=8,
             alpha=16, lr=1e-4, accum=8, warmup=50, per_class=25, test_reference=None, check_reload=False,
             device=None, ckpt_every=50, pause_after=None, loss_kind="mean"):
    assert loss_kind in ("mean", "decision"), loss_kind
    import torch
    import torch.distributed as dist
    from peft import __version__ as peft_version, set_peft_model_state_dict
    from safetensors.torch import load_file
    import transformers
    from .finetune import _save, amp_dtype

    started = time.time()
    world, me = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    n_gpus = world
    if device is None:
        device = f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if torch.cuda.is_available() else "cpu"
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:  # long timeout: the other GPU waits while rank 0 scores
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    barrier = lambda: dist.barrier() if world > 1 else None
    lead = me == 0
    say = lambda *a: print(*a, flush=True) if lead else None

    ck_path, best_dir = os.path.join(out, "ckpt.pt"), os.path.join(out, "best_adapter")
    paused_path = os.path.join(out, "PAUSED")
    if lead:
        os.makedirs(out, exist_ok=True)
        if os.path.exists(paused_path):
            os.remove(paused_path)
        _load(root)  # writes manifest/clips.parquet once
    barrier()
    clips = pd.read_parquet(os.path.join(root, "manifest", "clips.parquet"))
    train_clips = first_train_scenes(clips, max_train_scenes)
    n_scenes = train_clips["scene_seed"].nunique()
    subsets = eval_subsets(root, per_class, ("val",) + TEST_SPLITS)  # before hours of training: fail here
    if "val" not in subsets or "test_id" not in subsets:
        raise SystemExit("the dataset needs the val and test_id splits")
    if test_reference and test_reference != "none" and per_class == 25:
        check_reference(subsets["test_id"], test_reference)
    steps_per_epoch = math.ceil(n_scenes / accum)
    total_steps = epochs * steps_per_epoch

    dtype = amp_dtype() if cuda else torch.float32
    torch.manual_seed(seed)
    proc, model = vlm.load_model(model_id, device, dtype)
    model = add_lora(model, rank, alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all(p.dtype == torch.float32 for p in params.values())
    n_trainable = int(sum(p.numel() for p in params.values()))
    initial = {n: p.detach().cpu().clone() for n, p in params.items()} if lead else None
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16, init_scale=2.0 ** 12)

    settings = dict(model=model_id, model_revision=vlm.REVISION if model_id == vlm.MODEL else None, seed=seed,
                    epochs=epochs, max_train_scenes=max_train_scenes, train_scenes=int(n_scenes), lora=rank,
                    lora_alpha=alpha, lr=lr, weight_decay=0.01, warmup=warmup, accum=accum, per_class=per_class,
                    amp_dtype=str(dtype))
    if loss_kind != "mean":  # not stored for the mean, so that earlier checkpoints still resume
        settings["loss"] = loss_kind
    if os.path.basename(str(model_id)) != str(model_id) and os.path.isdir(model_id):
        settings["model"] = os.path.basename(os.path.normpath(model_id))  # no local paths in a public repository
    state = dict(epoch=0, step=0, global_step=0, loss_sum=0.0, loss_n=0, history=[], best_score=-1.0, best_epoch=-1,
                 val_auroc_zero_shot=None, seconds=0.0, step_seconds=0.0, timed_clips=0, nonfinite=0,
                 nonfinite_in_a_row=0, sec_per_scored_clip=None, peak_gpu_gb=None)
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["settings"] != settings:
            diff = {k: (ck["settings"].get(k), settings.get(k)) for k in {**ck["settings"], **settings}
                    if ck["settings"].get(k) != settings.get(k)}
            raise SystemExit(f"{ck_path} was made with other settings (saved, now): {diff}")
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(ck["adapter"][n])
        opt.load_state_dict(ck["opt"])
        if ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        say(f"resumed at epoch {state['epoch']} step {state['step']}")
    t_save = [time.time()]

    def checkpoint_now():
        if not lead:
            return
        now = time.time()
        state["seconds"] += now - t_save[0]
        t_save[0] = now
        if cuda:
            state["peak_gpu_gb"] = round(max(state["peak_gpu_gb"] or 0, torch.cuda.max_memory_allocated(device) / 2**30), 2)
        _save(dict(adapter={n: p.detach().cpu().clone() for n, p in params.items()}, opt=opt.state_dict(),
                   scaler=scaler.state_dict(), state=state, settings=settings), ck_path)

    def write_run(complete=False, **extra):
        if not lead:
            return
        _json(dict(features=f"Qwen3-VL LoRA rank {rank} on language-model attention and MLP, {vlm.N_FRAMES} frames",
                   **settings, prompt_version="v1", n_frames=vlm.N_FRAMES, augment=False, aug_strength=0.0,
                   lora_targets=TARGETS, trainable_params=n_trainable,
                   world_size=n_gpus, steps_per_epoch=steps_per_epoch, history=state["history"],
                   best_epoch=state["best_epoch"], best_val_auroc=state["best_score"],
                   val_auroc_zero_shot=state["val_auroc_zero_shot"], train_minutes=state["seconds"] / 60,
                   # seconds for one full optimizer step of `accum` clips
                   sec_per_step=accum * state["step_seconds"] / state["timed_clips"] if state["timed_clips"] else None,
                   sec_per_scored_clip=state["sec_per_scored_clip"], peak_gpu_gb=state["peak_gpu_gb"],
                   nonfinite_steps=state["nonfinite"], complete=complete,
                   versions=dict(python=platform.python_version(), torch=torch.__version__,
                                 transformers=transformers.__version__, peft=peft_version), **extra),
              os.path.join(out, "run.json"))

    def out_of_time():
        flag = torch.tensor(float(bool(max_minutes) and (time.time() - started) / 60 > max_minutes), device=device)
        if world > 1:  # all ranks stop at the same step
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return flag.item() > 0

    def pause():
        checkpoint_now()
        write_run()
        if lead:
            open(paused_path, "w").close()
        say("paused: run the same command again to resume")
        barrier()
        if world > 1:
            dist.destroy_process_group()
        return PAUSED

    def validate():
        rows, spc = score_subset(model, proc, device, root, subsets["val"])
        state["sec_per_scored_clip"] = spc
        return S.summarize(pd.DataFrame(rows))["all"]

    if state["val_auroc_zero_shot"] is None and state["global_step"] == 0:
        if lead:  # the adapter is still zero here, so this is the zero-shot figure in the same precision
            state["val_auroc_zero_shot"] = validate()["auroc"]
            say(f"val AUROC before training {state['val_auroc_zero_shot']:.3f}")
        barrier()

    while state["epoch"] < epochs:
        ep = state["epoch"]
        plan = epoch_plan(train_clips, seed, ep)
        assert len(plan) == n_scenes
        batches = [plan.iloc[s * accum:(s + 1) * accum] for s in range(steps_per_epoch)]
        rest = batches[state["step"]:]
        mine = pd.concat([b.iloc[me::world] for b in rest]) if rest else plan.iloc[:0]
        stream = features._prefetch(stream_examples(proc, root, mine, loss_kind), 2) if len(mine) else iter(())
        model.train()
        t = time.time()
        first = True
        while state["step"] < steps_per_epoch:
            if out_of_time() or (pause_after is not None and state["global_step"] >= pause_after):
                return pause()
            batch = batches[state["step"]]
            for p in params.values():
                p.grad = torch.zeros_like(p)
            stats = torch.zeros(2, device=device)  # sum of losses, clips
            for _ in range(len(batch.iloc[me::world])):
                inputs, ids, weights = next(stream)
                loss = answer_loss(model, inputs, ids, device, weights)
                scaler.scale(loss / len(batch)).backward()
                stats += torch.stack([loss.detach(), loss.new_tensor(1.0)])
            if world > 1:  # sum of the clips' gradients, as if one GPU had seen the whole batch
                flat = torch.cat([p.grad.flatten() for p in params.values()])
                dist.all_reduce(flat)
                dist.all_reduce(stats)
                a = 0
                for p in params.values():
                    p.grad.copy_(flat[a:a + p.numel()].view_as(p))
                    a += p.numel()
            for g in opt.param_groups:
                g["lr"] = lr_at(state["global_step"], total_steps, warmup, lr)
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            finite = bool(torch.isfinite(norm)) and bool(torch.isfinite(stats[0]))
            if finite or scaler.is_enabled():
                scaler.step(opt)  # an fp16 scaler skips a step with non-finite gradients itself
            scaler.update()
            state["global_step"] += 1
            state["step"] += 1
            if finite:
                state["loss_sum"] += float(stats[0])
                state["loss_n"] += int(stats[1])
                state["nonfinite_in_a_row"] = 0
            else:
                state["nonfinite"] += 1
                state["nonfinite_in_a_row"] += 1
                say(f"step {state['global_step']}: non-finite loss or gradient, skipped ({state['nonfinite']} so far)")
                if too_many_nonfinite(state["nonfinite"], state["nonfinite_in_a_row"], state["global_step"]):
                    raise SystemExit(f"STOPPED: {state['nonfinite']} non-finite steps of {state['global_step']} "
                                     f"({dtype}); the run is not usable as it is")
            if not first:  # the first step of a process includes start-up costs
                state["step_seconds"] += time.time() - t
                state["timed_clips"] += len(batch)
            first, t = False, time.time()
            if state["step"] % 10 == 0 or state["step"] == steps_per_epoch:
                say(f"epoch {ep} step {state['step']}/{steps_per_epoch} loss "
                    f"{state['loss_sum'] / max(1, state['loss_n']):.4f} {(time.time() - started) / 60:.1f} min")
            if state["step"] % ckpt_every == 0:
                checkpoint_now()

        checkpoint_now()  # all steps done: a failure while scoring does not repeat the epoch
        if lead:
            m = validate()
            mean_loss = state["loss_sum"] / state["loss_n"] if state["loss_n"] else None
            state["history"].append(dict(epoch=ep, loss=mean_loss, val_auroc=m["auroc"],
                                         val_false_alarm_rate=m["false_alarm_rate"],
                                         val_detection_rate=m["detection_rate"]))
            if m["auroc"] > state["best_score"]:
                state["best_score"], state["best_epoch"] = m["auroc"], ep
                save_adapter(model, best_dir)
            say(f"epoch {ep} loss {mean_loss} val AUROC {m['auroc']:.3f} (best {state['best_score']:.3f}, "
                f"epoch {state['best_epoch']})")
        state.update(epoch=ep + 1, step=0, loss_sum=0.0, loss_n=0)
        checkpoint_now()
        write_run()
        barrier()

    if world > 1:  # the final scoring runs on one GPU
        barrier()
        dist.destroy_process_group()
        world = 1
        if not lead:
            return 0
    set_peft_model_state_dict(model, load_file(os.path.join(best_dir, "adapter_model.safetensors")))
    changed = max(float((p.detach().cpu() - initial[n]).abs().max()) for n, p in params.items())
    best = vlm.adapter_info(best_dir)
    jobs = [(s, s, False) for s in TEST_SPLITS if s in subsets] + [("test_id_zero_shot", "test_id", True)]
    for name, split, zero_shot in jobs:
        folder = os.path.join(out, "eval", name)
        done = os.path.join(folder, "metrics.json")
        if os.path.exists(done):
            continue
        if max_minutes and (time.time() - started) / 60 > max_minutes:
            return pause()
        with model.disable_adapter() if zero_shot else contextlib.nullcontext():
            rows, spc = score_subset(model, proc, device, root, subsets[split])
        os.makedirs(folder, exist_ok=True)
        _csv(subsets[split][SUBSET_COLUMNS], os.path.join(folder, "subset.csv"))
        summary = vlm.write_results(folder, rows, settings["model"], "v1", vlm.N_FRAMES,
                                    extra=None if zero_shot else best)
        state["sec_per_scored_clip"] = spc
        say(f"scored {name}: {len(rows)} clips, AUROC {summary['metrics']['all']['auroc']:.3f}")

    names = [j[0] for j in jobs]
    _json({n: json.load(open(os.path.join(out, "eval", n, "metrics.json"))) for n in names},
          os.path.join(out, "metrics.json"))
    for file in ("scores.csv", "subset.csv"):  # the test splits together; per split under eval/
        parts = [pd.read_csv(os.path.join(out, "eval", s, file), dtype=str).assign(split=s)
                 for s in names if s != "test_id_zero_shot"]
        _csv(pd.concat(parts, ignore_index=True), os.path.join(out, file))
    checks = dict(adapter_max_change=changed, **best)
    if check_reload:
        one = subsets["val"].iloc[:1]
        _, frames, _, _ = next(vlm.iter_m2(root, one))
        idx = vlm.sample_indices(len(frames))
        model.eval()
        before = vlm.VLM.wrap(proc, model, device).yes_no_score(frames, idx)
        del model, params, opt
        if cuda:
            torch.cuda.empty_cache()
        again = vlm.VLM(model_id, device=device, adapter=best_dir, dtype=dtype).yes_no_score(frames, idx)
        checks.update(reload_score=again, reload_score_diff=abs(again - before))
    write_run(complete=True, **checks)
    say("TRAINING AND SCORING COMPLETE")
    return 0


def main(a):
    sys.exit(finetune(a.root, a.out, a.seed, a.epochs, a.max_train_scenes, a.max_minutes, a.model, a.rank, a.alpha,
                      a.lr, a.accum, a.warmup, a.per_class, a.test_reference, a.check_reload,
                      loss_kind=a.loss))
