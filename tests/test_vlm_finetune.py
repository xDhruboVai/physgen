"""A8b (VLM LoRA fine-tuning). Run: python tests/test_vlm_finetune.py

The first tests need no model and no downloads. The last one trains a tiny randomly initialised Qwen3-VL on a few
synthetic clips (CPU, about a minute); it is skipped unless peft is installed and the Qwen3-VL-2B processor and
tokenizer files are already in the Hugging Face cache (no weights are needed and nothing is downloaded)."""
import functools
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from baseline import vlm, vlm_finetune as V  # noqa: E402
from baseline.data import first_train_scenes  # noqa: E402
from physgen import writer  # noqa: E402

REFERENCE = os.path.join(ROOT, "results", "vlm0_v1_synth_test_id", "subset.csv")


def fake_clips(n_scenes=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_scenes):
        classes = [0] + sorted(rng.choice([1, 2, 3], size=int(rng.integers(2, 4)), replace=False).tolist())
        if s == 0:
            classes = [0]  # no violating clip
        if s == 1:
            classes = [2]  # no clean clip
        rows += [dict(clip_id=f"s{s:03d}_c{c}", scene_seed=s, split="train", **{"class": c}, shard=f"sh{s // 7}")
                 for c in classes]
    return pd.DataFrame(rows)


def test_train_scenes_are_those_of_the_other_runs():
    clips = pd.concat([fake_clips(30), fake_clips(5).assign(split="val", scene_seed=lambda d: d["scene_seed"] - 100)])
    got = first_train_scenes(clips, 10)
    train = clips[clips["split"] == "train"]
    want = train[train["scene_seed"].isin(sorted(train["scene_seed"].unique())[:10])]  # finetune.py, train.py, m2_pack
    assert got.equals(want) and sorted(got["scene_seed"].unique()) == list(range(10))
    assert len(first_train_scenes(clips, None)) == len(train)
    for module in ("finetune.py", "vlm_finetune.py"):
        with open(os.path.join(ROOT, "baseline", module)) as f:
            assert "first_train_scenes(clips, max_train_scenes)" in f.read()


def test_epoch_plan():
    clips = fake_clips()
    P = V.epoch_plan(clips, seed=0, epoch=0)
    assert len(P) == 60 and P["scene_seed"].nunique() == 60 and P["clip_id"].isin(clips["clip_id"]).all()
    n = P["class"].value_counts()
    assert n[0] == 30 and max(n[1], n[2], n[3]) - min(n[1], n[2], n[3]) <= 1, n
    assert P.loc[P["scene_seed"] == 0, "class"].item() == 0 and P.loc[P["scene_seed"] == 1, "class"].item() == 2
    assert (P["question"] == "yesno").sum() == 30 and (P["question"] == "json").sum() == 30
    assert P["shard"].ne(P["shard"].shift()).sum() == P["shard"].nunique()  # every shard read once
    assert P.equals(V.epoch_plan(clips.sample(frac=1, random_state=3), 0, 0))  # seeded, not row order
    for other in (V.epoch_plan(clips, 0, 1), V.epoch_plan(clips, 1, 0)):
        assert not P["clip_id"].equals(other["clip_id"])


def parsed(cls, onset, offset, T, idx):
    return vlm.parse_answer(V.json_target(cls, onset, offset, T, idx), idx)


@pytest.mark.parametrize("T", [5, 16, 24, 48, 64, 97])
def test_json_round_trip(T):
    idx = vlm.sample_indices(T)
    gap = max(b - a for a, b in zip(idx, idx[1:]))
    for onset in range(T):
        for offset in sorted({onset + 1, min(T, onset + 3), min(T, onset + 9), T}):
            a = parsed(2, onset, offset, T, idx)
            assert a["ok"] and a["violation"] and a["cls"] == 2 and a["offset"] > a["onset"]
            assert abs(a["onset"] - onset) == min(abs(i - onset) for i in idx) <= gap // 2
            best = min(abs(i + 1 - offset) for i in idx if i >= a["onset"])
            assert abs(a["offset"] - offset) == best, (T, onset, offset, a)
    a = parsed(1, 0, float("nan"), T, idx)  # no offset: visible to the end
    assert a["onset"] == 0 and a["offset"] == T


def test_violation_between_two_sampled_frames():
    idx = vlm.sample_indices(64)  # 0, 4, 8, 13, ...
    assert idx[2] == 8 and idx[3] == 13
    a = parsed(2, 9, 11, 64, idx)  # frames 9 and 10: none of them is shown
    assert a["violation"] and (a["onset"], a["offset"]) == (8, 9)  # one frame at the sampled frame nearest the onset


def test_clean_and_yesno_targets():
    idx = vlm.sample_indices(64)
    text = V.json_target(0, float("nan"), float("nan"), 64, idx)
    assert text == '{"violation":false,"class":0,"onset_frame":null,"offset_frame":null}'
    a = vlm.parse_answer(text, idx)
    assert a["ok"] and not a["violation"] and a["onset"] is None and a["cls"] == 0
    assert V.yesno_target(0) == "no" and [V.yesno_target(c) for c in (1, 2, 3)] == ["yes"] * 3


def test_learning_rate_and_nonfinite_limit():
    lr = [V.lr_at(s, 750, 50, 1e-4) for s in range(751)]
    assert lr[0] == pytest.approx(1e-4 / 50) and max(lr) == pytest.approx(1e-4) and lr[-1] == pytest.approx(0)
    assert all(a >= b for a, b in zip(lr[50:], lr[51:]))
    assert V.lr_at(0, 3, 50, 1e-4) == pytest.approx(1e-4)  # a three-step smoke run still moves
    assert not V.too_many_nonfinite(5, 5, 6) and V.too_many_nonfinite(10, 10, 10)
    assert not V.too_many_nonfinite(20, 1, 500) and V.too_many_nonfinite(60, 1, 500)


def test_reference_subset_is_enforced(tmp):
    ref = pd.read_csv(REFERENCE)
    assert len(ref) == 100 and (ref["class"].value_counts() == 25).all()
    V.check_reference(ref, REFERENCE)
    V.check_reference(ref.assign(shard=ref["shard"].str.replace("/", "\\")), REFERENCE)
    with pytest.raises(SystemExit):
        V.check_reference(ref.iloc[1:], REFERENCE)


def test_vlm_score_without_adapter_is_unchanged():
    assert vlm.VLM.__init__.__defaults__[0] == vlm.MODEL and vlm.run.__defaults__[-1] is None
    assert len(vlm.REVISION) == 40


def weighted_tokens(tok, text):
    """The decision tokens of `text`, decoded."""
    ids, w = tok.encode(text, add_special_tokens=False), V.decision_weights(tok, text)
    assert len(w) == len(ids) + 1 and w[-1] < 1  # end-of-turn is never a decision
    assert [x for x in w if x != 1] == pytest.approx([V.REST_WEIGHT / w.count(w[-1])] * w.count(w[-1]))
    return [tok.decode([i]) for i, x in zip(ids, w) if x == 1]


def test_decision_tokens():
    tok = cached_processor().tokenizer
    idx = vlm.sample_indices(64)
    for cls, yesno, value in ((0, "no", "false"), (2, "yes", "true")):
        assert "".join(weighted_tokens(tok, V.yesno_target(cls))) == yesno
        onset, offset = (9, 30) if cls else (float("nan"), float("nan"))
        got = weighted_tokens(tok, V.json_target(cls, onset, offset, 64, idx))
        assert len(got) == 2 and value in got[0] and str(cls) in got[1], got
        assert not any(c in "".join(got) for c in "_violationframe" if c not in value), got
    with pytest.raises(ValueError):
        V.decision_weights(tok, '{"class":1}')


def test_answer_loss_mean_and_decision():
    import torch
    from types import SimpleNamespace
    ids, logits = [1, 2, 3], torch.randn(1, 4, 5, generator=torch.Generator().manual_seed(0))
    model = lambda **kw: SimpleNamespace(logits=logits)
    inputs = {"input_ids": torch.tensor([[0, 4]])}
    ce = [float(torch.logsumexp(logits[0, k], 0) - logits[0, k, i]) for k, i in enumerate(ids)]
    mean = V.answer_loss(model, inputs, ids, "cpu")
    assert torch.equal(mean, torch.nn.functional.cross_entropy(logits[0, :3], torch.tensor(ids)))
    assert float(mean) == pytest.approx(sum(ce) / 3)
    got = V.answer_loss(model, inputs, ids, "cpu", [1.0, 0.05, 0.05])
    assert float(got) == pytest.approx(ce[0] + 0.1 * (ce[1] + ce[2]) / 2)


# ---- tiny model, end to end --------------------------------------------------------------------------------------

def cached_processor():
    pytest.importorskip("peft")
    try:
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(vlm.MODEL, revision=vlm.REVISION, local_files_only=True)
    except Exception as e:  # not cached on this machine
        pytest.skip(f"Qwen3-VL processor files not cached: {type(e).__name__}")


def tiny_model(folder, proc):
    """A randomly initialised two-layer Qwen3-VL with the real token ids, plus the real processor files (with the
    images made small, so that it runs in seconds on a CPU)."""
    import torch
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    cfg = AutoConfig.from_pretrained(vlm.MODEL, revision=vlm.REVISION, local_files_only=True)
    cfg.text_config.hidden_size, cfg.text_config.num_hidden_layers = 32, 2
    cfg.text_config.num_attention_heads = cfg.text_config.num_key_value_heads = 2
    cfg.text_config.head_dim, cfg.text_config.intermediate_size, cfg.text_config.dtype = 16, 64, "float32"
    cfg.text_config.rope_parameters["mrope_section"] = [2, 3, 3]
    v = cfg.vision_config
    v.depth, v.hidden_size, v.num_heads, v.intermediate_size, v.out_hidden_size = 2, 32, 2, 64, 32
    v.deepstack_visual_indexes = [0]
    cfg.tie_word_embeddings = cfg.text_config.tie_word_embeddings = False
    torch.manual_seed(0)
    model = Qwen3VLForConditionalGeneration(cfg)
    with torch.no_grad():  # LoRA does not reach the output layer; large enough for a few adapters to steer it,
        model.lm_head.weight *= 30  # and picture features as large as the word embeddings
        for merger in [model.model.visual.merger, *model.model.visual.deepstack_merger_list]:
            merger.linear_fc2.weight *= 10
    model.save_pretrained(folder)
    proc.image_processor.size = {"shortest_edge": 64 * 64, "longest_edge": 64 * 64}
    proc.save_pretrained(folder)


def tiny_dataset(root, scenes_per_split):
    """Clips of 16 noisy dark frames; a violating clip turns bright from frame 6 to 11 (easy to overfit)."""
    seed = 0
    for split, n in scenes_per_split.items():
        w = writer.ShardWriter(root, split, 1000)
        for _ in range(n):
            seed += 1
            base = np.random.default_rng(seed).integers(30, 80, (16, 64, 64, 3)).astype(np.uint8)
            clips = []
            for c in (0, 1, 2, 3):
                frames = base.copy()
                if c:
                    frames[6:12] = 250
                meta = dict(clip_id=f"s{seed:09d}_c{c}", pair_id=f"s{seed:09d}_c0_c{c}", scene_seed=seed, split=split,
                            scenario="stack", num_frames=16, fps=24, resolution=[64, 64], onset_frame=6 if c else None,
                            offset_frame=12 if c else None, subtype="x", severity="x", timing="x", **{"class": c})
                clips.append((meta, writer.encode(frames, {"output": {"format": "png"}})))
            w.write_scene(dict(scene_seed=seed), clips)
        w.close()


def score_with(model, data, adapter, out):
    """`vlm-score --adapter` on the tiny test_id subset, on the CPU in the training precision."""
    import torch
    cls = vlm.VLM
    vlm.VLM = functools.partial(cls, device="cpu", dtype=torch.float32)
    try:
        vlm.run(None, out, model_id=model, m2=data, split="test_id", per_class=2, adapter=adapter)
    finally:
        vlm.VLM = cls
    return pd.read_csv(os.path.join(out, "scores.csv")), json.load(open(os.path.join(out, "run.json")))


def test_tiny_model_overfits_resumes_and_reloads(tmp):
    proc = cached_processor()
    import torch
    from safetensors.torch import load_file, save_file
    model, data = os.path.join(tmp, "model"), os.path.join(tmp, "data")
    tiny_model(model, proc)
    tiny_dataset(data, {"train": 12, "val": 2, "test_id": 4, "test_renderer": 1})
    kw = dict(max_train_scenes=8, accum=4, lr=1e-2, warmup=2, per_class=2, model_id=model, device="cpu",
              test_reference="none", ckpt_every=1)
    adapter = lambda out: load_file(os.path.join(out, "best_adapter", "adapter_model.safetensors"))
    state = lambda out: torch.load(os.path.join(out, "ckpt.pt"), weights_only=False)

    # --loss decision is part of the settings; the default adds nothing to them
    dec = os.path.join(tmp, "dec")
    assert V.finetune(data, dec, epochs=1, pause_after=1, loss_kind="decision", **kw) == V.PAUSED
    assert state(dec)["settings"]["loss"] == "decision"
    assert json.load(open(os.path.join(dec, "run.json")))["loss"] == "decision"
    with pytest.raises(SystemExit, match="loss"):
        V.finetune(data, dec, epochs=1, **kw)

    # overfit, then the saved adapter gives the same score after reloading
    full = os.path.join(tmp, "full")
    assert V.finetune(data, full, epochs=15, check_reload=True, **kw) == 0
    run = json.load(open(os.path.join(full, "run.json")))
    loss = [h["loss"] for h in run["history"]]
    print("loss by epoch", [round(x, 3) for x in loss])
    assert "loss" not in run and "loss" not in state(full)["settings"]
    assert run["complete"] and run["adapter_max_change"] > 0 and run["reload_score_diff"] < 1e-5
    assert np.mean(loss[-3:]) < 0.5 * loss[0]
    m = json.load(open(os.path.join(full, "metrics.json")))
    assert set(m) == {"test_id", "test_renderer", "test_id_zero_shot"} and m["test_id"]["all"]["auroc"] == 1.0
    assert set(pd.read_csv(os.path.join(full, "scores.csv"))["split"]) == {"test_id", "test_renderer"}

    # paused in the middle of an epoch, twice (once between training and validation), then resumed: same result
    whole, parts = os.path.join(tmp, "whole"), os.path.join(tmp, "parts")
    assert V.finetune(data, whole, epochs=3, **kw) == 0
    assert V.finetune(data, parts, epochs=3, pause_after=1, **kw) == V.PAUSED
    assert os.path.exists(os.path.join(parts, "PAUSED")) and state(parts)["state"]["step"] == 1
    assert V.finetune(data, parts, epochs=3, pause_after=4, **kw) == V.PAUSED
    assert state(parts)["state"]["epoch"] == 2 and state(parts)["state"]["step"] == 0
    assert V.finetune(data, parts, epochs=3, **kw) == 0 and not os.path.exists(os.path.join(parts, "PAUSED"))
    a, b = state(whole), state(parts)
    assert all(torch.equal(a["adapter"][k], b["adapter"][k]) for k in a["adapter"])
    assert a["state"]["history"] == b["state"]["history"]
    assert all(torch.equal(x, y) for x, y in zip(adapter(whole).values(), adapter(parts).values()))
    with pytest.raises(SystemExit):  # other settings than the checkpoint's
        V.finetune(data, parts, epochs=4, **kw)

    # vlm-score --adapter is the same scoring path: it reproduces the training run's test_id scores
    again, settings = score_with(model, data, os.path.join(full, "best_adapter"), os.path.join(tmp, "best"))
    trained = pd.read_csv(os.path.join(full, "eval", "test_id", "scores.csv"))
    assert np.allclose(again["score"], trained["score"], atol=1e-4)
    assert settings["adapter_sha256"] == run["adapter_sha256"]

    # after all 15 epochs (val AUROC ties keep an earlier adapter here) yes and no are learnt
    last = os.path.join(tmp, "last")
    shutil.copytree(os.path.join(full, "best_adapter"), last)
    save_file({k.replace(".default.", "."): v for k, v in state(full)["adapter"].items()},
              os.path.join(last, "adapter_model.safetensors"))
    scores, _ = score_with(model, data, last, os.path.join(tmp, "final"))
    clean, bad = scores[scores["class"] == 0]["score"], scores[scores["class"] > 0]["score"]
    print("yes-no score after 15 epochs: clean", clean.round(2).tolist(), "violating", bad.round(2).tolist())
    assert clean.max() < 0 < bad.min()


if __name__ == "__main__":
    import tempfile
    for n, f in list(globals().items()):
        if n == "test_json_round_trip":
            for T in (5, 16, 24, 48, 64, 97):
                f(T)
        elif n.startswith("test_"):
            try:
                f(*([tempfile.mkdtemp()] if f.__code__.co_argcount else []))
            except pytest.skip.Exception as e:
                print("skip", n, e)
                continue
        else:
            continue
        print("ok", n)
