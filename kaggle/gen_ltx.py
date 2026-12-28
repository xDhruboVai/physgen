"""Task G4: generate test clips with LTX-Video 2B 0.9.6-distilled on Kaggle (2 x T4, or 1 GPU). Run it from gen_ltx.ipynb.

    python kaggle/gen_ltx.py --prompt-ids 1-7

Three phases, each in its own process so that GPU memory is really released: `encode` (T5-XXL text encoder), `denoise`
(transformer, one process per GPU) and `decode` (VAE, one process per GPU). A clip that already has the output of a
phase is skipped, so running again after an error continues. Outputs go to --out: ltx_001.mp4 ..., metadata.csv
(for tools/m3_ingest.py), timing.csv, previews/ and ltx_videos.zip. The general helpers are those of gen_wan22.py.

Sampling follows configs/ltxv-2b-0.9.6-distilled.yaml of github.com/Lightricks/LTX-Video: 8 fixed steps, guidance 1
(no negative prompt), stochastic sampling, decode timestep 0.05 and decode noise scale 0.025. The prompts are used as
written: the official script's prompt enhancement is left out.
"""
import argparse
import contextlib
import csv
import datetime
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import gen_wan22 as g

MODEL = "Lightricks/LTX-Video"
REVISION = "8984fa25007f376c1a299016d0957a37a2f797bb"
CHECKPOINT = "ltxv-2b-0.9.6-distilled-04-25.safetensors"  # transformer and VAE, stored in bf16
FILES = [CHECKPOINT, "text_encoder/*", "tokenizer/*"]
# The transformer/ and vae/ folders of MODEL belong to version 0.9.0. The 0.9.5 repository has the configs of the
# architecture that 0.9.6 uses; only these two small files are taken from it.
CONFIGS = "Lightricks/LTX-Video-0.9.5"
CONFIGS_REVISION = "e58e28c39631af4d1468ee57a853764e11c1d37e"
CONFIG_FILES = ["transformer/config.json", "vae/config.json"]
HF_HOME = "/tmp/hf_home_ltx"  # /kaggle/working is capped at 20 GB, the download is about 26 GB
NEED_BYTES = 32e9
FPS = g.FPS
# allowed_inference_steps of the checkpoint, the schedule of its 8 steps
SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875)
DECODE_TIMESTEP = 0.05
DECODE_NOISE_SCALE = 0.025
MAX_TOKENS = 256  # the official pipeline's text_encoder_max_tokens
DIFFUSERS = "0.43.0"  # see make_scheduler


# ---- plain helpers (no torch or diffusers) ----

def validate(width, height, frames, ids, prompts):
    if width % 32 or height % 32 or width < 32 or height < 32:
        raise ValueError(f"width and height must be divisible by 32, got {width}x{height}")
    if (frames - 1) % 8:
        raise ValueError(f"frames - 1 must be divisible by 8 (for example 97), got {frames}")
    if not 2 <= frames / FPS <= 6:
        raise ValueError(f"{frames} frames at {FPS} fps is {frames / FPS:.2f} s; clips must be 2 to 6 s")
    unknown = [i for i in ids if i not in prompts]
    if unknown:
        raise ValueError(f"prompt ids not in docs/test_ai/prompts.csv: {unknown}")


def seed_of(pid):
    return 2000 + pid


def paths(job, pid):
    out, work = Path(job["out"]), Path(job["work"])
    return {"video": out / f"ltx_{pid:03d}.mp4", "preview": out / "previews" / f"ltx_{pid:03d}.jpg",
            "info": out / "info" / f"ltx_{pid:03d}.json", "embeds": work / f"embeds_{pid:03d}.pt",
            "latents": work / f"latents_{pid:03d}.pt", "denoise": work / f"denoise_{pid:03d}.json"}


def settings_text(info):
    return (f"{seed_of(info['prompt_id'])}; {info['width']}x{info['height']}, {info['frames']} frames at {FPS} fps, "
            f"{len(SIGMAS)} steps (official distilled schedule), guidance 1 (no negative prompt), stochastic sampling, "
            f"decode timestep {DECODE_TIMESTEP}, decode noise {DECODE_NOISE_SCALE}, {MAX_TOKENS} text tokens, "
            f"no prompt enhancement, text encoder bf16, transformer bf16 (attention in fp32), VAE fp32, "
            f"tiled VAE {'yes' if info['tiled'] else 'no'}; {info['libs']}")


def write_tables(out):
    return g.write_tables(out, prefix="ltx", generator="LTX-Video", describe=settings_text,
                          terms=f"LTX-Video Open Weights License ({MODEL}, LTX-Video 2B 0.9.6-distilled)",
                          columns=("prompt_id", "gpu", "denoise_seconds", "decode_seconds", "tiled"))


def print_projection(out, workers):
    with open(Path(out) / "timing.csv", newline="") as f:
        seconds = [float(r["denoise_seconds"]) + float(r["decode_seconds"]) for r in csv.DictReader(f)]
    if seconds:
        mean = sum(seconds) / len(seconds)
        print(f"PROJECTION: {mean:.0f} s per clip (denoise + decode, mean of {len(seconds)}); 100 clips on {workers} "
              f"GPU(s) take about {mean * 100 / workers / 3600:.1f} h (downloading, loading and text encoding come on top)")


# ---- phases (child processes) ----

def phase_encode(job, ids, device):
    import torch
    from diffusers import LTXConditionPipeline
    from sentencepiece import SentencePieceProcessor
    from transformers import T5EncoderModel, T5Tokenizer

    print("loading the text encoder (bf16)")
    encoder = T5EncoderModel.from_pretrained(job["model"], subfolder="text_encoder", dtype=torch.bfloat16,
                                             device_map=device)
    want = torch.device(device).type
    assert all(p.device.type == want for p in encoder.parameters()), f"the text encoder is not all on {device}"
    # the checkpoint stores one embedding table; if it were not tied, the other would be left random or zero
    assert torch.equal(encoder.encoder.embed_tokens.weight, encoder.shared.weight), "T5 embedding table not tied"
    assert encoder.shared.weight.abs().sum() > 0, "T5 embedding table is all zero"
    tokenizer = T5Tokenizer.from_pretrained(job["model"], subfolder="tokenizer")
    # the SentencePiece model is the file the tokenizer was published with; transformers converts it in its own way
    reference = SentencePieceProcessor(model_file=str(Path(job["model"]) / "tokenizer" / "spiece.model"))
    pipe = LTXConditionPipeline(scheduler=None, vae=None, text_encoder=encoder, tokenizer=tokenizer, transformer=None)
    assert pipe._execution_device.type == want, f"the pipeline would run on {pipe._execution_device}, not on {device}"
    prompts = g.read_prompts()

    def one(pid):
        tokens = tokenizer(prompts[pid]).input_ids
        assert tokens == reference.encode(prompts[pid]) + [tokenizer.eos_token_id], "the tokenizer splits the text otherwise"
        length = len(tokens)
        if length > MAX_TOKENS:
            print(f"WARNING prompt {pid}: {length} tokens, everything after {MAX_TOKENS} is cut off")
        with torch.no_grad():
            embeds, mask = pipe.encode_prompt(prompts[pid], do_classifier_free_guidance=False,
                                              max_sequence_length=MAX_TOKENS, device=torch.device(device))[:2]
        assert torch.isfinite(embeds).all(), "text embeddings are not finite"
        saved = {"embeds": embeds.cpu(), "mask": mask.cpu()}
        g.save_atomic(paths(job, pid)["embeds"], lambda p: torch.save(saved, p))
        print(f"prompt {pid} encoded")

    return g.each_clip(ids, one)


def make_scheduler():
    """The official sampler: at every step, take the model's estimate of the clean clip and add fresh noise for the next
    time. Two things in LTXConditionPipeline of diffusers 0.43.0 need correcting for that:

    1. It passes the model output with its sign flipped together with per-token timesteps. The deterministic step is
       written for that, the stochastic step is not and would move away from the clip. All tokens have the same time here
       (there is no conditioning image), so the sign is flipped back and the ordinary, correct step is used.
    2. It passes no random generator to the step. `noise_generator` supplies it, so that a seed fixes the clip.
    """
    import diffusers
    from diffusers import FlowMatchEulerDiscreteScheduler

    assert diffusers.__version__ == DIFFUSERS, (f"diffusers {diffusers.__version__} is installed; the sampler was checked "
                                                f"with {DIFFUSERS} only")

    class OfficialStochastic(FlowMatchEulerDiscreteScheduler):
        noise_generator = None

        def step(self, model_output, timestep, sample, *args, per_token_timesteps=None, generator=None, **kwargs):
            if per_token_timesteps is not None:
                assert bool((per_token_timesteps == timestep).all()), "tokens at different times: not supported"
                model_output = -model_output
            return super().step(model_output.float(), timestep, sample, *args,
                                generator=self.noise_generator or generator, **kwargs)

    return OfficialStochastic(stochastic_sampling=True)  # shift 1, no resolution-dependent shifting


def load_denoise_pipe(model, configs, device):
    import torch
    from diffusers import LTXConditionPipeline, LTXVideoTransformer3DModel
    from diffusers.utils import logging

    transformer = LTXVideoTransformer3DModel.from_single_file(str(Path(model) / CHECKPOINT), config=configs,
                                                              subfolder="transformer", torch_dtype=torch.bfloat16)
    transformer.to(device)
    # The pipeline passes times without sigmas and the scheduler warns at every clip; denoise_one checks the result.
    logging.get_logger("diffusers.schedulers.scheduling_flow_match_euler_discrete").setLevel(logging.ERROR)
    pipe = LTXConditionPipeline(scheduler=make_scheduler(), vae=None, text_encoder=None, tokenizer=None,
                                transformer=transformer)
    # without a VAE the pipeline assumes LTX's factors (32 spatial, 8 temporal); it still reads vae.dtype in a call
    pipe.vae = SimpleNamespace(dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    g.check_on_device(pipe, device)
    return pipe


@contextlib.contextmanager
def float32_attention(device):
    """Inside this block, attention on bf16 tensors is computed in float32 and returned in bf16; the weights stay bf16.

    On GPUs older than Ampere, such as the T4, PyTorch's memory-efficient kernel takes only float16 and float32, so bf16
    falls back to the math kernel, which builds the whole attention matrix (14 GiB at 1216x704x97). On CUDA the math
    kernel is switched off here, so that such a fallback is an error. diffusers looks the function up in
    torch.nn.functional at every call, which is why replacing it there is enough."""
    import torch
    real = torch.nn.functional.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, *args, **kwargs):
        dtype = query.dtype
        if dtype != torch.bfloat16:
            return real(query, key, value, attn_mask, *args, **kwargs)
        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.float()
        return real(query.float(), key.float(), value.float(), attn_mask, *args, **kwargs).to(dtype)

    kernels = contextlib.nullcontext()
    if torch.device(device).type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        kernels = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])
    torch.nn.functional.scaled_dot_product_attention = attention
    try:
        with kernels:
            yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = real


def denoise_one(pipe, job, pid, on_step=None):
    """Returns (latents, state of the random generator after them: the decode noise comes from it next)."""
    import torch
    # The pipeline does not move embeddings or masks that are passed in.
    saved = torch.load(paths(job, pid)["embeds"], weights_only=True)
    embeds, mask = (saved[k].to(pipe._execution_device) for k in ("embeds", "mask"))
    generator = torch.Generator("cpu").manual_seed(seed_of(pid))
    pipe.scheduler.noise_generator = generator

    def callback(_pipe, step, _t, kwargs):
        if on_step:
            on_step(step + 1)
        return kwargs

    with float32_attention(pipe._execution_device):
        latents = pipe(prompt_embeds=embeds, prompt_attention_mask=mask, width=job["width"], height=job["height"],
                       num_frames=job["frames"], frame_rate=FPS, num_inference_steps=len(SIGMAS), guidance_scale=1.0,
                       generator=generator, output_type="latent", callback_on_step_end=callback, return_dict=False)[0]
    used = pipe.scheduler.sigmas.tolist()
    assert len(used) == len(SIGMAS) + 1 and all(abs(a - b) < 1e-5 for a, b in zip(used, (*SIGMAS, 0.0))), (
        f"the pipeline used other times than the official ones: {used}")
    assert torch.isfinite(latents).all(), "latents contain NaN or infinity"
    return latents.cpu(), generator.get_state()


def phase_denoise(job, ids, device):
    import torch
    print("loading the transformer (bf16)")
    pipe = load_denoise_pipe(job["model"], job["configs"], device)

    def one(pid):
        start = time.time()
        latents, state = denoise_one(pipe, job, pid,
                                     lambda n: print(f"prompt {pid}: step {n}/{len(SIGMAS)}, {time.time() - start:.0f} s"))
        seconds = time.time() - start
        record = {"denoise_seconds": round(seconds, 1), "gpu": job["gpu_name"], "libs": g.library_versions(),
                  "date": datetime.date.today().isoformat(), **{k: job[k] for k in ("version", "width", "height", "frames")}}
        g.save_atomic(paths(job, pid)["denoise"], lambda p: p.write_text(json.dumps(record)))
        g.save_atomic(paths(job, pid)["latents"], lambda p: torch.save({"latents": latents, "generator": state}, p))
        print(f"prompt {pid}: denoised in {seconds:.0f} s")

    return g.each_clip(ids, one)


def load_vae(model, configs, device, dtype):
    from diffusers import AutoencoderKLLTXVideo

    vae = AutoencoderKLLTXVideo.from_single_file(str(Path(model) / CHECKPOINT), config=configs, subfolder="vae",
                                                 torch_dtype=dtype)
    vae.encoder = None  # only decoding here; the encoder would take GPU memory for nothing
    return vae.to(device).eval()


def decode_latents(vae, saved):
    """Latents and generator state -> (frames as floats in 0..1, shape (T, H, W, 3); tiled yes/no). The steps before
    vae.decode are those at the end of LTXConditionPipeline, in bf16 as there."""
    import torch
    from diffusers import LTXConditionPipeline
    from diffusers.utils.torch_utils import randn_tensor
    from diffusers.video_processor import VideoProcessor

    latents = saved["latents"].to(vae.device)
    latents = LTXConditionPipeline._denormalize_latents(latents, vae.latents_mean, vae.latents_std,
                                                        vae.config.scaling_factor).to(torch.bfloat16)
    generator = torch.Generator("cpu")
    generator.set_state(saved["generator"])
    noise = randn_tensor(latents.shape, generator=generator, device=latents.device, dtype=latents.dtype)
    timestep = torch.tensor([DECODE_TIMESTEP], device=latents.device, dtype=latents.dtype)
    scale = torch.tensor([DECODE_NOISE_SCALE], device=latents.device, dtype=latents.dtype)[:, None, None, None, None]
    latents = (1 - scale) * latents + scale * noise
    video, tiled = g.decode_with_fallback(vae, latents.to(vae.dtype), timestep.to(vae.dtype))
    processor = VideoProcessor(vae_scale_factor=vae.spatial_compression_ratio)
    return processor.postprocess_video(video, output_type="np")[0], tiled


def phase_decode(job, ids, device):
    import numpy as np
    import torch

    print("loading the VAE (fp32)")
    # fp32 holds the published bf16 weights exactly; a T4 has no bf16 convolutions of its own
    vae = load_vae(job["model"], job["configs"], device, torch.float32)

    def one(pid):
        start = time.time()
        p = paths(job, pid)
        video, tiled = decode_latents(vae, torch.load(p["latents"], weights_only=True))
        assert np.isfinite(video).all(), "decoded frames contain NaN or infinity"
        frames = (video * 255).round().astype(np.uint8)
        if frames.std() < 2:
            print(f"WARNING prompt {pid}: the clip is almost one colour; look at it")
        g.contact_sheet(p["preview"], frames)
        info = {**json.loads(p["denoise"].read_text()), "prompt_id": pid, "tiled": tiled,
                "decode_seconds": round(time.time() - start, 1)}
        g.save_atomic(p["info"], lambda q: q.write_text(json.dumps(info)))
        g.save_atomic(p["video"], lambda q: g.write_video(q, frames))  # last: the video marks the clip as finished
        print(f"prompt {pid}: {p['video'].name} written, {info['denoise_seconds'] + info['decode_seconds']:.0f} s in all")

    return g.each_clip(ids, one)


PHASES = {"encode": phase_encode, "denoise": phase_denoise, "decode": phase_decode}


# ---- parent ----

def download():
    """Returns (folder with the checkpoint, text encoder and tokenizer; folder with the two configs)."""
    os.environ["HF_HOME"] = HF_HOME
    os.environ["HF_XET_CACHE"] = f"{HF_HOME}/xet"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    Path(HF_HOME).mkdir(parents=True, exist_ok=True)
    have, free = g.folder_bytes(HF_HOME), shutil.disk_usage(HF_HOME).free
    if free + have < NEED_BYTES:
        raise SystemExit(f"STOP: only {free / 1e9:.0f} GB free in {HF_HOME}, about {NEED_BYTES / 1e9:.0f} GB are needed "
                         "for the model. Start a fresh Kaggle session and run again.")
    from huggingface_hub import snapshot_download
    done = threading.Event()

    def report():
        while not done.wait(30):
            print(f"downloading: {g.folder_bytes(HF_HOME) / 1e9:.1f} GB of about 26 GB", flush=True)

    threading.Thread(target=report, daemon=True).start()
    print("downloading the model (about 26 GB, only the first time in a session)", flush=True)
    try:
        return tuple(snapshot_download(repo, revision=revision, allow_patterns=files, cache_dir=f"{HF_HOME}/hub")
                     for repo, revision, files in ((MODEL, REVISION, FILES), (CONFIGS, CONFIGS_REVISION, CONFIG_FILES)))
    except Exception as e:
        raise SystemExit(f"STOP: the model download failed: {e}\nIs Internet switched On in the notebook settings? "
                         "Then run again; the download continues where it stopped.")
    finally:
        done.set()


def generate(a):
    ids = g.parse_ids(a.prompt_ids)
    validate(a.width, a.height, a.frames, ids, g.read_prompts())
    out = Path(a.out).resolve()
    work = out.parent / (out.name + "_work")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    version = f"2B 0.9.6-distilled, {'local model' if a.model else f'revision {REVISION[:8]}'}"
    settings = {"version": version, "width": a.width, "height": a.height, "frames": a.frames}
    g.check_settings(out, work, settings)

    gpus, workers, gpu_name = g.find_gpus(a.device, a.workers)
    job = {**settings, "out": str(out), "work": str(work), "device": a.device, "workers": workers, "gpu_name": gpu_name}
    todo = [i for i in ids if not paths(job, i)["video"].is_file()]
    print(f"{len(ids)} clip(s) asked for, {len(ids) - len(todo)} already done; {workers} worker(s) on {gpu_name}",
          flush=True)
    if todo:
        job["model"], job["configs"] = (a.model, a.model) if a.model else download()
        (work / "job.json").write_text(json.dumps(job))

        def have(i, what):
            return paths(job, i)[what].is_file()

        def run(phase, shares, pinned):
            g.run_children(phase, job, shares, pinned, script=__file__)

        to_encode = [i for i in todo if not (have(i, "latents") or have(i, "embeds"))]
        if to_encode:
            run("encode", [to_encode], gpus[:1])
        to_denoise = [i for i in todo if have(i, "embeds") and not have(i, "latents")]
        if to_denoise:
            run("denoise", g.split(to_denoise, workers), gpus)
        to_decode = [i for i in todo if have(i, "latents")]
        if to_decode:
            run("decode", g.split(to_decode, workers), gpus)

    done = write_tables(out)
    if done:
        print_projection(out, workers)
    return g.finish(out, ids, done, prefix="ltx")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-ids", default="1-7")
    ap.add_argument("--width", type=int, default=1216)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--frames", type=int, default=97)
    ap.add_argument("--out", default="/kaggle/working/ltx")
    ap.add_argument("--model", help="local folder with the checkpoint, text_encoder/, tokenizer/ and the two configs "
                                    "instead of the download (for testing)")
    ap.add_argument("--device", default="cuda", help="cuda, or cpu / mps for testing")
    ap.add_argument("--workers", type=int, default=1, help="number of processes without cuda (for testing)")
    ap.add_argument("--phase", choices=PHASES, help=argparse.SUPPRESS)
    ap.add_argument("--job", help=argparse.SUPPRESS)
    ap.add_argument("--ids", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.phase:
        return g.run_phase(PHASES, a)
    try:
        return generate(a)
    except ValueError as e:
        raise SystemExit(f"STOP: {e}")


if __name__ == "__main__":
    sys.exit(main())
