"""The pure parts of kaggle/gen_ltx.py. No GPU, no model. The sampler tests need diffusers 0.43.0 and are skipped without it."""
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "kaggle"))
sys.path.insert(0, str(REPO / "tools"))
import gen_ltx as L  # noqa: E402
import gen_wan22 as g  # noqa: E402

PROMPTS = g.read_prompts()


def diffusers_or_skip():
    diffusers = pytest.importorskip("diffusers")
    if diffusers.__version__ != L.DIFFUSERS:
        pytest.skip(f"written for diffusers {L.DIFFUSERS}")


def test_validate_and_seed():
    L.validate(1216, 704, 97, [1, 100], PROMPTS)
    for args in ((1216, 720, 97, [1]), (1216, 704, 96, [1]), (1216, 704, 41, [1]), (1216, 704, 153, [1]),
                 (1216, 704, 97, [101])):
        with pytest.raises(ValueError):
            L.validate(*args, PROMPTS)
    assert L.seed_of(7) == 2007


def test_official_schedule():
    """allowed_inference_steps in the checkpoint's metadata, which are rounded to 4 places."""
    official = [1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725, 0.4219]
    assert [round(float(np.float32(s)), 4) for s in L.SIGMAS] == official  # as the official pipeline compares them


def test_low_disk_stops_before_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(L.shutil, "disk_usage", lambda p: type("U", (), {"free": 10e9})())
    monkeypatch.setattr(L.os, "environ", {})
    with pytest.raises(SystemExit, match="only 10 GB free"):
        L.download()


def test_children_run_this_script(tmp_path, monkeypatch):
    seen = []

    class Proc:
        stdout = []
        returncode = 0

        def __init__(self, cmd, **kwargs):
            seen.append(cmd)

        def wait(self):
            return 0

    monkeypatch.setattr(g.subprocess, "Popen", Proc)
    g.run_children("decode", {"work": str(tmp_path)}, [[1]], [], script=L.__file__)
    g.run_children("decode", {"work": str(tmp_path)}, [[1]], [])
    assert [Path(c[1]).name for c in seen] == ["gen_ltx.py", "gen_wan22.py"]


def test_sampler_step_is_the_official_one():
    """x0 = x - t * v, then fresh noise for the next time. LTXConditionPipeline passes -v with per-token times."""
    torch = pytest.importorskip("torch")
    diffusers_or_skip()
    from diffusers import FlowMatchEulerDiscreteScheduler

    x, v = torch.randn(1, 6, 4), torch.randn(1, 6, 4)

    def step(scheduler, **kwargs):
        scheduler.set_timesteps(timesteps=[1000 * s for s in L.SIGMAS])
        t = scheduler.timesteps[5]
        return scheduler.step(-v, t, x, per_token_timesteps=t.expand(1, 6), return_dict=False, **kwargs)[0]

    ours = L.make_scheduler()
    ours.noise_generator = torch.Generator().manual_seed(3)
    out = step(ours)
    now, after = L.SIGMAS[5], L.SIGMAS[6]
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(3))
    official = (1 - after) * (x - now * v) + after * noise
    assert torch.allclose(out, official, atol=1e-6) and out.dtype == torch.float32
    # the stock scheduler gets this wrong, which is why make_scheduler exists; if this ever fails, look at it again
    stock = step(FlowMatchEulerDiscreteScheduler(stochastic_sampling=True), generator=torch.Generator().manual_seed(3))
    assert not torch.allclose(stock, official, atol=1e-2)


def test_embeddings_and_mask_go_to_the_pipeline_device(tmp_path):
    """"meta" stands in for a GPU. Also the fixed sampling options and the CPU generator that fixes the noise."""
    torch = pytest.importorskip("torch")
    job = {"out": str(tmp_path), "work": str(tmp_path), "width": 64, "height": 64, "frames": 49}
    torch.save({"embeds": torch.ones(1, 4, 2), "mask": torch.ones(1, 4, dtype=torch.bool)}, tmp_path / "embeds_003.pt")
    seen = {}

    class Pipe:
        _execution_device = torch.device("meta")
        scheduler = SimpleNamespace(noise_generator=None, sigmas=torch.tensor([*L.SIGMAS, 0.0]))

        def __call__(self, **kwargs):
            seen.update(kwargs)
            return (torch.ones(2),)

    pipe = Pipe()
    latents, state = L.denoise_one(pipe, job, 3)
    assert seen["prompt_embeds"].device.type == seen["prompt_attention_mask"].device.type == "meta"
    assert (seen["num_inference_steps"], seen["guidance_scale"], seen["frame_rate"]) == (8, 1.0, 24)
    assert pipe.scheduler.noise_generator is seen["generator"] and seen["generator"].initial_seed() == 2003
    assert torch.equal(state, seen["generator"].get_state())
    pipe.scheduler.sigmas = torch.linspace(1, 0, 9)  # other times than the official ones must not pass
    with pytest.raises(AssertionError, match="official"):
        L.denoise_one(pipe, job, 3)


def test_decode_noise_and_timestep():
    torch = pytest.importorskip("torch")
    diffusers_or_skip()
    seen = {}

    class Vae:
        device, dtype = torch.device("cpu"), torch.float32
        latents_mean, latents_std = torch.full((4,), 0.5), torch.full((4,), 2.0)
        config = SimpleNamespace(scaling_factor=1.0)
        spatial_compression_ratio = 32

        def decode(self, z, t, return_dict=False):
            seen.update(z=z, t=t)
            return (torch.zeros(1, 3, 1, 8, 8),)

    latents = torch.randn(1, 4, 2, 2, 2)
    state = torch.Generator().manual_seed(5).get_state()
    video, tiled = L.decode_latents(Vae(), {"latents": latents, "generator": state})
    noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(5), dtype=torch.bfloat16)
    expected = (1 - 0.025) * (latents * 2 + 0.5).to(torch.bfloat16) + 0.025 * noise
    assert torch.allclose(seen["z"], expected.float(), atol=0.05) and seen["z"].dtype == torch.float32
    assert abs(float(seen["t"]) - 0.05) < 1e-3 and video.shape == (1, 8, 8, 3) and not tiled


def test_outputs_pass_m3_check(tmp_path, capsys):
    pytest.importorskip("cv2")
    pytest.importorskip("imageio_ffmpeg")
    import m3_ingest

    x = np.linspace(0, 200, 128)
    frames = np.stack([np.tile(x + i, (96, 1)) for i in range(49)]).astype(np.uint8)
    frames = np.stack([frames] * 3, axis=-1)
    for pid in (1, 2):
        g.write_video(tmp_path / f"ltx_{pid:03d}.mp4", np.roll(frames, pid * 40, axis=2))
    (tmp_path / "info").mkdir()
    for pid in (1, 2, 3):  # 3 has no video, so it must not be listed
        (tmp_path / "info" / f"ltx_{pid:03d}.json").write_text(json.dumps({
            "prompt_id": pid, "width": 128, "height": 96, "frames": 49, "tiled": False, "libs": "torch 0",
            "version": "2B 0.9.6-distilled, revision 8984fa25", "date": "2026-12-28", "gpu": "cpu",
            "denoise_seconds": 30.0, "decode_seconds": 6.0}))
    assert L.write_tables(tmp_path) == [1, 2]
    rows, problems = m3_ingest.read_folder(tmp_path, PROMPTS)
    assert not problems
    assert [r["prompt_id"] for r in rows] == [1, 2]
    assert rows[0]["generator"] == "LTX-Video" and rows[0]["seed"].startswith("2001; 128x96, 49 frames")
    assert "LTX-Video Open Weights License" in rows[0]["terms"]
    L.print_projection(tmp_path, 2)
    assert "36 s per clip" in capsys.readouterr().out
    assert g.finish(tmp_path, [1, 2], [1, 2], prefix="ltx") == 0 and (tmp_path / "ltx_videos.zip").is_file()
    assert g.finish(tmp_path, [1, 2, 3], [1, 2], prefix="ltx") == 1


def test_notebook():
    nb = json.loads((REPO / "kaggle" / "gen_ltx.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse(c)
    assert all(not c["outputs"] for c in nb["cells"] if c["cell_type"] == "code")
    assert 'PROMPT_IDS = "1-7"' in code[0] and "1216, 704" in code[0] and "FRAMES = 97" in code[0]
    assert f"diffusers=={L.DIFFUSERS}" in code[1]
    test, real = code[2], code[3]  # the self-test runs before the real run, with the same settings
    assert "/tmp/ltx_selftest" in test and "raise SystemExit" in test
    for name in ("str(WIDTH)", "str(HEIGHT)", "str(FRAMES)"):
        assert name in test and name in real
