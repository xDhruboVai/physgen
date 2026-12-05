"""Fine-tuning module checks on a tiny random VideoMAE (CPU, no dataset, no downloads).
Run: python tests/test_finetune.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from physgen import features  # noqa: E402,F401  (must precede huggingface_hub imports)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import VideoMAEConfig, VideoMAEModel  # noqa: E402

from baseline import finetune  # noqa: E402
from baseline.model import TemporalHead, clip_scores  # noqa: E402
from physgen.features import TensorVideoProcessor  # noqa: E402

SIZE, WIN, STRIDE, T, FPS_SLOT = 32, 8, 4, 16, 2


def tiny(layers=3):
    cfg = VideoMAEConfig(image_size=SIZE, patch_size=16, num_channels=3, num_frames=WIN, tubelet_size=2,
                         hidden_size=32, num_hidden_layers=layers, num_attention_heads=2, intermediate_size=64,
                         use_mean_pooling=True)
    torch.manual_seed(0)
    model = VideoMAEModel(cfg).eval()
    post = torch.nn.LayerNorm(32)
    proc = TensorVideoProcessor(SIZE, [0.5] * 3, [0.5] * 3)
    return model, post, proc


def fake_scene(rng, onset=10):
    """c0 plus one violating clip: identical frames before `onset`, different after."""
    base = rng.integers(0, 255, (T, SIZE, SIZE, 3), dtype=np.uint8)
    viol = base.copy()
    viol[onset:] = rng.integers(0, 255, (T - onset, SIZE, SIZE, 3), dtype=np.uint8)
    import pandas as pd
    r0 = pd.Series(dict(**{"class": 0}, onset_frame=-1), name="c0")
    r1 = pd.Series(dict(**{"class": 2}, onset_frame=onset), name="c2")
    return [(r0, base), (r1, viol)]


def test_split_forward_matches_plain_model():
    model, post, proc = tiny()
    enc = finetune.Encoder(model, post, proc, 2, unfreeze=1, amp=False)
    x = torch.from_numpy(np.random.default_rng(1).integers(0, 255, (3, WIN, SIZE, SIZE, 3), dtype=np.uint8))
    enc.eval()
    with torch.no_grad():
        got = enc(x)
        h = model(pixel_values=enc.normalize(x)).last_hidden_state
        want = post(features.temporal_tokens(h, WIN // 2))
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_only_last_blocks_get_gradients():
    model, post, proc = tiny(layers=3)
    enc = finetune.Encoder(model, post, proc, 2, unfreeze=1, amp=False)
    enc.train()
    x = torch.from_numpy(np.random.default_rng(2).integers(0, 255, (2, WIN, SIZE, SIZE, 3), dtype=np.uint8))
    enc(x).square().mean().backward()
    layers = model.encoder.layer
    assert all(p.grad is None for p in layers[0].parameters()) and all(p.grad is None for p in layers[1].parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layers[2].parameters())
    assert all(p.grad is not None for p in post.parameters())
    assert all(p.grad is None for p in model.embeddings.parameters())
    assert set(enc.trainable_state()) == {n for n, p in enc.named_parameters() if p.requires_grad}
    # checkpointing does not change gradients
    g1 = [p.grad.clone() for p in layers[2].parameters()]
    for p in enc.trainable():
        p.grad = None
    enc.ckpt = False
    enc(x).square().mean().backward()
    assert all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(g1, layers[2].parameters()))


def test_pre_onset_windows_are_shared_and_slots_assembled():
    model, post, proc = tiny()
    enc = finetune.Encoder(model, post, proc, 2, unfreeze=0, amp=False).eval()
    group = fake_scene(np.random.default_rng(3), onset=10)
    calls = []
    orig = enc.forward
    enc.forward = lambda w, chunk=16: (calls.append(len(w)), orig(w, chunk))[1]
    with torch.no_grad():
        xs = finetune.scene_slots(enc, group, WIN, STRIDE, FPS_SLOT)
    starts = list(range(0, T - WIN + 1, STRIDE))  # 0, 4, 8
    shared = [s for s in starts if s + WIN <= 10]  # window 0 only
    assert calls == [2 * len(starts) - len(shared)], calls
    assert xs[0].shape == xs[1].shape == (T // FPS_SLOT, 32)
    # slots covered only by the shared window (frames 0-3) are identical; the window starting at 4 reaches the
    # violation, so every slot it contributes to differs
    assert torch.allclose(xs[0][:2], xs[1][:2], atol=1e-6)
    assert not torch.allclose(xs[0][2:4], xs[1][2:4], atol=1e-3)
    assert not torch.allclose(xs[0][-2:], xs[1][-2:], atol=1e-3)


def test_lora_starts_identical_and_trains_only_adapters():
    x = torch.from_numpy(np.random.default_rng(5).integers(0, 255, (2, WIN, SIZE, SIZE, 3), dtype=np.uint8))
    model, post, proc = tiny(layers=3)
    with torch.no_grad():
        plain = finetune.Encoder(model, post, proc, 2, unfreeze=0, amp=False).eval()(x)
    enc = finetune.Encoder(model, post, proc, 2, unfreeze=4, amp=False, lora=2, lora_blocks=2)
    assert enc.k == 1  # lora_blocks decides which blocks, unfreeze is ignored
    with torch.no_grad():
        assert torch.allclose(enc.eval()(x), plain, atol=1e-6)  # zero correction at the start
    enc.train()
    enc(x).square().mean().backward()
    names = {n for n, p in enc.named_parameters() if p.requires_grad}
    assert all(n.startswith("post.") or n.endswith((".0.A", ".0.B")) for n in names), names
    assert not any(n.startswith("model.encoder.layer.0.") for n in names)
    b = {n: p for n, p in enc.named_parameters() if n.endswith(".0.B")}
    linears = sum(isinstance(m, torch.nn.Linear) for m in tiny(layers=3)[0].encoder.layer[0].modules())
    assert len(b) == 2 * linears, (len(b), linears)
    # every adapter is really used by the forward pass (attention included)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in b.values()), b.keys()
    assert all(p.grad is None for n, p in enc.named_parameters() if n not in names)
    # a saved adapter state restores the same outputs in a fresh encoder
    with torch.no_grad():
        for p in b.values():
            p.add_(0.05)
        changed = enc.eval()(x)
    assert not torch.allclose(changed, plain, atol=1e-4)
    torch.manual_seed(1)
    fresh = finetune.Encoder(*tiny(layers=3), 2, unfreeze=0, amp=False, lora=2, lora_blocks=2).eval()
    fresh.load_state_dict(enc.trainable_state(), strict=False)
    assert set(enc.trainable_state()) <= set(fresh.state_dict())
    with torch.no_grad():
        assert torch.allclose(fresh(x), changed, atol=1e-6)


def test_training_step_reduces_loss():
    model, post, proc = tiny()
    enc = finetune.Encoder(model, post, proc, 2, unfreeze=2, amp=False).train()
    head = TemporalHead(32, T // FPS_SLOT, d=32, layers=1, heads=2)
    opt = torch.optim.AdamW(list(head.parameters()) + enc.trainable(), lr=3e-3)
    group = fake_scene(np.random.default_rng(4), onset=8)
    y = torch.zeros(2, T // FPS_SLOT, dtype=torch.long)
    y[1, 8 // FPS_SLOT:] = 2
    first = last = None
    for i in range(25):
        lg = torch.stack([head(x[None])[0] for x in finetune.scene_slots(enc, group, WIN, STRIDE, FPS_SLOT)])
        loss = F.cross_entropy(lg.reshape(-1, 4), y.reshape(-1))
        opt.zero_grad(), loss.backward(), opt.step()
        first = first if first is not None else loss.item()
        last = loss.item()
    assert last < 0.5 * first, (first, last)
    s, _ = clip_scores(lg)
    assert s[1] > s[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
