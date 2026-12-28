"""The pure parts of kaggle/gen_wan22.py. No diffusers, no GPU, no model."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "kaggle"))
sys.path.insert(0, str(REPO / "tools"))
import gen_wan22 as g  # noqa: E402

PROMPTS = g.read_prompts()


def test_parse_ids():
    assert g.parse_ids("1-7") == [1, 2, 3, 4, 5, 6, 7]
    assert g.parse_ids(" 9, 3,3-4 ") == [3, 4, 9]
    for bad in ("", "a", "5-3"):
        with pytest.raises(ValueError):
            g.parse_ids(bad)


def test_validate():
    g.validate(1280, 704, 81, 30, [1, 100], PROMPTS)
    for args in ((1280, 720, 81, 30, [1]), (1280, 704, 80, 30, [1]), (1280, 704, 45, 30, [1]),
                 (1280, 704, 149, 30, [1]), (1280, 704, 81, 0, [1]), (1280, 704, 81, 30, [101])):
        with pytest.raises(ValueError):
            g.validate(*args, PROMPTS)


def test_split_disk_seed():
    assert g.split([1, 2, 3, 4, 5], 2) == [[1, 3, 5], [2, 4]]
    assert g.split([1], 2) == [[1]]
    assert g.enough_disk(50e9, 0) and g.enough_disk(11e9, 34.2e9) and not g.enough_disk(40e9, 0)
    assert g.seed_of(7) == 1007


def test_low_disk_stops_before_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(g.shutil, "disk_usage", lambda p: type("U", (), {"free": 10e9})())
    monkeypatch.setattr(g.os, "environ", {})
    with pytest.raises(SystemExit, match="only 10 GB free"):
        g.download()


def test_one_failing_clip_does_not_stop_the_others():
    pytest.importorskip("torch")
    seen = []

    def one(pid):
        if pid == 2:
            raise RuntimeError("boom")
        seen.append(pid)

    assert g.each_clip([1, 2, 3], one) == [2]
    assert seen == [1, 3]


def test_decode_retries_with_tiling():
    torch = pytest.importorskip("torch")

    class Vae:
        use_tiling = False

        def decode(self, z, return_dict=False):
            if not self.use_tiling:
                raise torch.OutOfMemoryError("full")
            return (z,)

        def clear_cache(self):
            pass

        def enable_tiling(self):
            self.use_tiling = True

    vae = Vae()
    for _ in range(2):  # every clip is first tried without tiling
        out, tiled = g.decode_with_fallback(vae, torch.ones(2))
        assert tiled and out.sum() == 2


def test_embeddings_go_to_the_pipeline_device(tmp_path):
    """The pipeline does not move embeddings passed in, and the transformer follows their device (first Kaggle failure).
    "meta" stands in for a GPU."""
    torch = pytest.importorskip("torch")
    job = {"out": str(tmp_path), "work": str(tmp_path), "width": 64, "height": 64, "frames": 49, "steps": 2,
           "guidance": 5.0}
    for name in ("embeds_001.pt", "embeds_negative.pt"):
        torch.save(torch.ones(2), tmp_path / name)
    seen = []

    class Pipe:
        _execution_device = torch.device("meta")

        def __call__(self, prompt_embeds, negative_prompt_embeds, **kwargs):
            seen.extend([prompt_embeds.device.type, negative_prompt_embeds.device.type])
            return (torch.ones(2),)

    g.denoise_one(Pipe(), job, 1)
    assert seen == ["meta", "meta"]


def test_out_of_memory_switches_to_group_offload_once(monkeypatch):
    torch = pytest.importorskip("torch")
    calls, offload = [], []

    class Pipe:
        offloaded = False

        class transformer:
            @staticmethod
            def enable_group_offload(**kwargs):
                offload.append(kwargs["offload_type"])

    def denoise(pipe, job, pid, on_step):
        calls.append(pid)
        if len(calls) != 2:  # the first attempt of clip 1 and, after the switch, clip 3 run out
            if pid in (1, 3):
                raise torch.OutOfMemoryError("full")
        return "latents"

    monkeypatch.setattr(g, "denoise_one", denoise)
    pipe = Pipe()
    assert g.denoise_with_fallback(pipe, {}, 1, "cpu")[0] == "latents"
    assert pipe.offloaded and offload == ["block_level"] and calls == [1, 1]
    with pytest.raises(torch.OutOfMemoryError):  # already offloaded: nothing left to try
        g.denoise_with_fallback(pipe, {}, 3, "cpu")
    assert calls == [1, 1, 3] and offload == ["block_level"]


def test_peak_memory_line(monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 10 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 12 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: type("P", (), {"total_memory": 15 * 2 ** 30})())
    g.print_peak_memory()
    assert "10.0 GiB allocated, 12.0 GiB reserved, of 15.0 GiB" in capsys.readouterr().out


def test_outputs_pass_m3_check(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("imageio_ffmpeg")
    import cv2
    import m3_ingest

    x = np.linspace(0, 200, 128)
    frames = np.stack([np.tile(x + i, (96, 1)) for i in range(49)]).astype(np.uint8)
    frames = np.stack([frames] * 3, axis=-1)
    for pid in (1, 2):
        g.write_video(tmp_path / f"wan22_{pid:03d}.mp4", np.roll(frames, pid * 40, axis=2))
        g.contact_sheet(tmp_path / "previews" / f"wan22_{pid:03d}.jpg", frames)
    (tmp_path / "info").mkdir()
    for pid in (1, 2, 3):  # 3 has no video, so it must not be listed
        (tmp_path / "info" / f"wan22_{pid:03d}.json").write_text(json.dumps({
            "prompt_id": pid, "width": 128, "height": 96, "frames": 49, "steps": 3, "guidance": 5.0, "tiled": False,
            "offload": False, "scheduler": "UniPCMultistepScheduler", "flow_shift": 5.0, "libs": "torch 0", "version": "2.2 TI2V-5B",
            "date": "2026-12-23", "gpu": "cpu", "denoise_seconds": 1.0, "decode_seconds": 1.0}))
    assert g.write_tables(tmp_path) == [1, 2]
    rows, problems = m3_ingest.read_folder(tmp_path, PROMPTS)
    assert not problems
    assert [r["prompt_id"] for r in rows] == [1, 2]
    assert rows[0]["generator"] == "Wan" and rows[0]["seed"].startswith("1001; 128x96, 49 frames")
    assert m3_ingest.check([tmp_path]) == 0

    cap = cv2.VideoCapture(str(tmp_path / "wan22_001.mp4"))
    ok, first = cap.read()
    cap.release()
    assert ok and np.abs(first[:, :, ::-1].astype(int) - np.roll(frames, 40, axis=2)[0]).mean() < 3


def test_notebook():
    nb = json.loads((REPO / "kaggle" / "gen_wan22.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse(c)
    assert all(not c["outputs"] for c in nb["cells"] if c["cell_type"] == "code")
    assert 'PROMPT_IDS = "1-7"' in code[0]
    test, real = code[2], code[3]  # the self-test runs before the real run, at the same size
    assert '"--steps", "2"' in test and "/tmp/wan22_selftest" in test and "raise SystemExit" in test
    for name in ("str(WIDTH)", "str(HEIGHT)", "str(FRAMES)"):
        assert name in test and name in real
