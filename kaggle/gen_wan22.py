"""Task D2: generate test clips with Wan 2.2 TI2V-5B on Kaggle (2 x T4, or 1 GPU). Run it from gen_wan22.ipynb.

    python kaggle/gen_wan22.py --prompt-ids 1-7

Three phases, each in its own process so that GPU memory is really released: `encode` (UMT5 text encoder), `denoise`
(transformer, one process per GPU) and `decode` (VAE, one process per GPU). A clip that already has the output of a
phase is skipped, so running again after an error continues. Outputs go to --out: wan22_001.mp4 ..., metadata.csv
(for tools/m3_ingest.py), timing.csv, previews/ and wan22_videos.zip.
"""
import argparse
import csv
import datetime
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"
FILES = ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"]
HF_HOME = "/tmp/hf_home"  # /kaggle/working is capped at 20 GB, the download is about 34 GB
NEED_BYTES = 45e9
FPS = 24
# wan_shared_cfg.sample_neg_prompt, verbatim from github.com/Wan-Video/Wan2.2 wan/configs/shared_config.py
NEGATIVE = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"


# ---- plain helpers (no torch or diffusers) ----

def parse_ids(text):
    """"1-7" or "1,3,8-10" -> sorted list of ids."""
    ids = set()
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        try:
            first, last = int(a), int(b or a)
        except ValueError:
            raise ValueError(f"PROMPT_IDS: cannot read {part!r}; write for example 1-7 or 1,3,8") from None
        if last < first:
            raise ValueError(f"PROMPT_IDS: {part!r} runs backwards")
        ids.update(range(first, last + 1))
    return sorted(ids)


def read_prompts():
    with open(REPO / "docs" / "test_ai" / "prompts.csv", encoding="utf-8", newline="") as f:
        return {int(r["prompt_id"]): r["prompt"] for r in csv.DictReader(f)}


def validate(width, height, frames, steps, ids, prompts):
    if width % 32 or height % 32 or width < 32 or height < 32:
        raise ValueError(f"width and height must be divisible by 32, got {width}x{height}")
    if (frames - 1) % 4:
        raise ValueError(f"frames - 1 must be divisible by 4 (for example 81), got {frames}")
    if not 2 <= frames / FPS <= 6:
        raise ValueError(f"{frames} frames at {FPS} fps is {frames / FPS:.2f} s; clips must be 2 to 6 s")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    unknown = [i for i in ids if i not in prompts]
    if unknown:
        raise ValueError(f"prompt ids not in docs/test_ai/prompts.csv: {unknown}")


def seed_of(pid):
    return 1000 + pid


def split(ids, n):
    """Round-robin over n workers; empty shares are dropped."""
    return [ids[i::n] for i in range(n) if ids[i::n]]


def enough_disk(free, already_downloaded):
    return free + already_downloaded >= NEED_BYTES


def paths(job, pid):
    out, work = Path(job["out"]), Path(job["work"])
    return {"video": out / f"wan22_{pid:03d}.mp4", "preview": out / "previews" / f"wan22_{pid:03d}.jpg",
            "info": out / "info" / f"wan22_{pid:03d}.json", "embeds": work / f"embeds_{pid:03d}.pt",
            "negative": work / "embeds_negative.pt", "latents": work / f"latents_{pid:03d}.pt",
            "denoise": work / f"denoise_{pid:03d}.json"}


def save_atomic(path, write):
    """A half-written file must not look finished on the next run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    os.replace(tmp, path)


def settings_text(info):
    return (f"{seed_of(info['prompt_id'])}; {info['width']}x{info['height']}, {info['frames']} frames at {FPS} fps, "
            f"{info['steps']} steps, guidance {info['guidance']}, {info['scheduler']} flow_shift {info['flow_shift']}, "
            f"text encoder bf16, transformer fp16, VAE fp32, negative prompt: Wan official default, "
            f"tiled VAE {'yes' if info['tiled'] else 'no'}, group offload {'yes' if info['offload'] else 'no'}; {info['libs']}")


def write_tables(out, prefix="wan22", generator="Wan", describe=settings_text,
                 terms=f"Apache 2.0 (open weights, {MODEL})",
                 columns=("prompt_id", "gpu", "denoise_seconds", "decode_seconds", "tiled", "offload")):
    """metadata.csv and timing.csv for the videos that exist in `out`. Returns their ids.
    The arguments are for gen_ltx.py; the defaults are Wan's."""
    sys.path.insert(0, str(REPO / "tools"))
    from m3_ingest import META
    out = Path(out)
    infos = [json.loads(p.read_text()) for p in (out / "info").glob(f"{prefix}_*.json")]
    infos = sorted((i for i in infos if (out / f"{prefix}_{i['prompt_id']:03d}.mp4").is_file()), key=lambda i: i["prompt_id"])
    with open(out / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(META)
        for i in infos:
            row = {"original_name": f"{prefix}_{i['prompt_id']:03d}.mp4", "generator": generator, "version": i["version"],
                   "prompt_id": i["prompt_id"], "date": i["date"], "seed": describe(i), "terms": terms}
            w.writerow([row[c] for c in META])
    with open(out / "timing.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows([i[c] for c in columns] for i in infos)
    return [i["prompt_id"] for i in infos]


def write_video(path, frames):
    """frames: uint8 array (T, H, W, 3), RGB. H.264, CRF 12, yuv420p, no audio."""
    import imageio_ffmpeg
    h, w = frames.shape[1:3]
    writer = imageio_ffmpeg.write_frames(str(path), (w, h), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
                                         quality=None, macro_block_size=1, output_params=["-crf", "12"])
    writer.send(None)
    for frame in frames:
        writer.send(frame.tobytes())
    writer.close()


def contact_sheet(path, frames):
    """8 evenly spaced frames, 4 x 2, in one JPG."""
    import numpy as np
    from PIL import Image
    w = 400
    h = round(w * frames.shape[1] / frames.shape[2])
    sheet = Image.new("RGB", (4 * w, 2 * h))
    for n, i in enumerate(np.linspace(0, len(frames) - 1, 8).round().astype(int)):
        sheet.paste(Image.fromarray(frames[i]).resize((w, h)), ((n % 4) * w, (n // 4) * h))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


# ---- phases (child processes) ----

def load_tokenizer(model):
    """Built from tokenizer.json, the file the model was published with, so that the installed transformers version
    cannot rebuild the tokenizer in its own way."""
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_file=str(Path(model) / "tokenizer" / "tokenizer.json"),
                                   pad_token="<pad>", eos_token="</s>", unk_token="<unk>")


def phase_encode(job, ids, device):
    import torch
    from diffusers import WanPipeline
    from transformers import UMT5EncoderModel

    print("loading the text encoder (bf16)")
    encoder = UMT5EncoderModel.from_pretrained(job["model"], subfolder="text_encoder", dtype=torch.bfloat16,
                                               device_map=device)
    # a known failure with some transformers versions: the embedding table is left random or zero
    assert torch.equal(encoder.encoder.embed_tokens.weight, encoder.shared.weight), "UMT5 embedding table not tied"
    assert encoder.shared.weight.abs().sum() > 0, "UMT5 embedding table is all zero"
    tokenizer = load_tokenizer(job["model"])
    assert tokenizer("a ball").input_ids[-1] == tokenizer.eos_token_id, "the tokenizer does not add the end token"
    pipe = WanPipeline.from_pretrained(job["model"], text_encoder=encoder, tokenizer=tokenizer,
                                       transformer=None, vae=None)
    prompts = read_prompts()

    def encode(text, path):
        with torch.no_grad():
            embeds = pipe.encode_prompt(text, do_classifier_free_guidance=False, max_sequence_length=512,
                                        device=torch.device(device))[0].cpu()
        assert torch.isfinite(embeds).all(), "text embeddings are not finite"
        save_atomic(path, lambda p: torch.save(embeds, p))

    encode(NEGATIVE, paths(job, ids[0])["negative"])
    for pid in ids:
        encode(prompts[pid], paths(job, pid)["embeds"])
        print(f"prompt {pid} encoded")


def load_denoise_pipe(model, device):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel

    transformer = WanTransformer3DModel.from_pretrained(model, subfolder="transformer", torch_dtype=torch.float16,
                                                        device_map=device)
    # The pipeline reads the VAE's scale factors (spatial 16 here, 8 without a VAE) when it is built, so build it with
    # an empty VAE (no memory) and remove that afterwards.
    with init_empty_weights():
        vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(model, subfolder="vae"))
    pipe = WanPipeline.from_pretrained(model, transformer=transformer, vae=vae, text_encoder=None, tokenizer=None)
    pipe.register_modules(vae=None)
    assert pipe.vae_scale_factor_spatial == vae.config.scale_factor_spatial and pipe.config.expand_timesteps
    pipe.set_progress_bar_config(disable=True)
    check_on_device(pipe, device)
    pipe.offloaded = False  # see denoise_with_fallback
    return pipe


def check_on_device(pipe, device):
    """Fail right after loading, with a clear message, if the pipeline would not run where it should."""
    import torch
    want = torch.device(device).type
    model = pipe.transformer
    stray = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device.type != want]
    assert not stray, f"{len(stray)} transformer weights are not on {device} after loading, for example {stray[:3]}"
    assert pipe._execution_device.type == want, f"the pipeline would run on {pipe._execution_device}, not on {device}"


def denoise_one(pipe, job, pid, on_step=None):
    import torch
    p = paths(job, pid)
    # The pipeline does not move embeddings that are passed in, and the transformer follows their device.
    embeds, negative = (torch.load(p[k], weights_only=True).to(pipe._execution_device) for k in ("embeds", "negative"))

    def callback(_pipe, step, _t, kwargs):
        if on_step:
            on_step(step + 1)
        return kwargs

    latents = pipe(prompt_embeds=embeds, negative_prompt_embeds=negative, width=job["width"], height=job["height"],
                   num_frames=job["frames"], num_inference_steps=job["steps"], guidance_scale=job["guidance"],
                   generator=torch.Generator("cpu").manual_seed(seed_of(pid)), output_type="latent",
                   callback_on_step_end=callback, return_dict=False)[0]
    assert torch.isfinite(latents).all(), "latents contain NaN or infinity (fp16 overflow?)"
    return latents.cpu()


def denoise_with_fallback(pipe, job, pid, device, on_step=None):
    """Denoise one clip; if the GPU runs out of memory, keep the transformer's blocks in host RAM from then on, move them
    to the GPU one at a time (same computation) and try the clip again. Sets `pipe.offloaded`.
    Returns (latents, seconds of the attempt that worked)."""
    import torch
    start = time.time()
    try:
        return denoise_one(pipe, job, pid, on_step), time.time() - start
    except torch.OutOfMemoryError:
        if pipe.offloaded:
            raise
        print(f"prompt {pid}: out of GPU memory; switching to block-level group offload (slower) and trying again. "
              "Later clips use it too.")
    # outside the except block, so that the traceback no longer holds GPU tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.transformer.enable_group_offload(onload_device=torch.device(device), offload_device=torch.device("cpu"),
                                          offload_type="block_level", num_blocks_per_group=1)  # no pinned memory
    pipe.offloaded = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    start = time.time()
    return denoise_one(pipe, job, pid, on_step), time.time() - start


def library_versions():
    from importlib.metadata import version
    return ", ".join(f"{n} {version(n)}" for n in ("torch", "diffusers", "transformers", "accelerate"))


def phase_denoise(job, ids, device):
    import torch
    print("loading the transformer (fp16), this takes a few minutes")
    pipe = load_denoise_pipe(job["model"], device)
    first = True

    def one(pid):
        nonlocal first
        start = time.time()

        def on_step(n):
            if n == 1 or n % 5 == 0 or n == job["steps"]:
                print(f"prompt {pid}: step {n}/{job['steps']}, {time.time() - start:.0f} s")

        latents, seconds = denoise_with_fallback(pipe, job, pid, device, on_step)
        record = {"denoise_seconds": round(seconds, 1), "offload": pipe.offloaded, "gpu": job["gpu_name"], "libs": library_versions(),
                  "date": datetime.date.today().isoformat(), "version": job["version"],
                  "scheduler": type(pipe.scheduler).__name__, "flow_shift": pipe.scheduler.config.flow_shift,
                  **{k: job[k] for k in ("width", "height", "frames", "steps", "guidance")}}
        save_atomic(paths(job, pid)["denoise"], lambda p: p.write_text(json.dumps(record)))
        save_atomic(paths(job, pid)["latents"], lambda p: torch.save(latents, p))
        print(f"prompt {pid}: denoised in {seconds:.0f} s")
        if first and job["steps"] >= 10:  # with very few steps (the self-test) it would mislead
            first = False
            hours = seconds * 100 / job["workers"] / 3600
            print(f"PROJECTION: {seconds / 60:.1f} min per clip; 100 clips on {job['workers']} GPU(s) take about "
                  f"{hours:.1f} h of denoising (loading and decoding come on top)")

    return each_clip(ids, one)


def decode_latents(vae, latents):
    """Latents -> (frames as floats in 0..1, shape (T, H, W, 3); tiled yes/no). De-normalisation as in WanPipeline."""
    import torch
    from diffusers.video_processor import VideoProcessor

    latents = latents.to(vae.device, dtype=vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
    video, tiled = decode_with_fallback(vae, latents / std + mean)
    processor = VideoProcessor(vae_scale_factor=vae.config.scale_factor_spatial)
    return processor.postprocess_video(video, output_type="np")[0], tiled


def decode_with_fallback(vae, latents, *args):
    """Decode without tiling; if the GPU runs out of memory, once more with tiling. `args` go to vae.decode (gen_ltx.py
    passes the decode timestep)."""
    import torch
    vae.use_tiling = False
    try:
        with torch.no_grad():
            return vae.decode(latents, *args, return_dict=False)[0], False
    except torch.OutOfMemoryError:
        print("out of GPU memory, decoding again with tiling")
    # outside the except block, so that the traceback no longer holds GPU tensors
    if hasattr(vae, "clear_cache"):  # Wan's VAE keeps a feature cache, LTX's has none
        vae.clear_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vae.enable_tiling()
    with torch.no_grad():
        return vae.decode(latents, *args, return_dict=False)[0], True


def phase_decode(job, ids, device):
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan

    print("loading the VAE (fp32)")
    vae = AutoencoderKLWan.from_pretrained(job["model"], subfolder="vae", torch_dtype=torch.float32).to(device)

    def one(pid):
        start = time.time()
        p = paths(job, pid)
        video, tiled = decode_latents(vae, torch.load(p["latents"], weights_only=True))
        assert np.isfinite(video).all(), "decoded frames contain NaN or infinity"
        frames = (video * 255).round().astype(np.uint8)
        if frames.std() < 2:
            print(f"WARNING prompt {pid}: the clip is almost one colour; look at it")
        contact_sheet(p["preview"], frames)
        info = {**json.loads(p["denoise"].read_text()), "prompt_id": pid, "tiled": tiled,
                "decode_seconds": round(time.time() - start, 1)}
        save_atomic(p["info"], lambda q: q.write_text(json.dumps(info)))
        save_atomic(p["video"], lambda q: write_video(q, frames))  # last: the video marks the clip as finished
        print(f"prompt {pid}: {p['video'].name} written")

    return each_clip(ids, one)


def each_clip(ids, one):
    """One failing clip does not stop the others."""
    import torch
    failed = []
    for pid in ids:
        try:
            one(pid)
        except Exception:
            traceback.print_exc()
            failed.append(pid)
            print(f"FAILED prompt {pid}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return failed


PHASES = {"encode": phase_encode, "denoise": phase_denoise, "decode": phase_decode}


def print_peak_memory():
    """Shows how close this process came to the limit of its GPU."""
    import torch
    gib = 2 ** 30
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / gib:.1f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / gib:.1f} GiB reserved, of "
          f"{torch.cuda.get_device_properties(0).total_memory / gib:.1f} GiB on the card", flush=True)


# ---- parent ----

def run_children(phase, job, shares, gpus, script=None):
    """One child per share, each pinned to one GPU; their output is printed with a GPU prefix. `script` is the file the
    children run (this one unless another generator passes its own)."""
    procs, readers = [], []

    def relay(proc, prefix):
        for line in proc.stdout:
            print(prefix + line.rstrip(), flush=True)

    for n, ids in enumerate(shares):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[n]
        cmd = [sys.executable, str(Path(script or __file__).resolve()), "--phase", phase,
               "--job", str(Path(job["work"]) / "job.json"), "--ids", ",".join(map(str, ids))]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        procs.append(proc)
        name = f"GPU{gpus[n]}" if gpus else f"worker{n}"
        readers.append(threading.Thread(target=relay, args=(proc, f"[{name} {phase}] ")))
        readers[-1].start()
    for proc, reader in zip(procs, readers):
        reader.join()
        if proc.wait():
            hint = " (-9 usually means the machine ran out of RAM)" if proc.returncode == -9 else ""
            print(f"the {phase} process stopped with exit code {proc.returncode}{hint}; see its messages above")


def folder_bytes(path):
    total = 0
    for p in Path(path).rglob("*"):
        try:
            total += 0 if p.is_symlink() or not p.is_file() else p.stat().st_size
        except OSError:  # the downloader renames files while we look
            pass
    return total


def download():
    os.environ["HF_HOME"] = HF_HOME
    os.environ["HF_XET_CACHE"] = f"{HF_HOME}/xet"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    Path(HF_HOME).mkdir(parents=True, exist_ok=True)
    have, free = folder_bytes(HF_HOME), shutil.disk_usage(HF_HOME).free
    if not enough_disk(free, have):
        raise SystemExit(f"STOP: only {free / 1e9:.0f} GB free in {HF_HOME}, about {NEED_BYTES / 1e9:.0f} GB are needed "
                         "for the model. Start a fresh Kaggle session and run again.")
    from huggingface_hub import snapshot_download
    done = threading.Event()

    def report():
        while not done.wait(30):
            print(f"downloading: {folder_bytes(HF_HOME) / 1e9:.1f} GB of about 34 GB", flush=True)

    threading.Thread(target=report, daemon=True).start()
    print("downloading the model (about 34 GB, only the first time in a session)", flush=True)
    try:
        return snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, cache_dir=f"{HF_HOME}/hub")
    except Exception as e:
        raise SystemExit(f"STOP: the model download failed: {e}\nIs Internet switched On in the notebook settings? "
                         "Then run again; the download continues where it stopped.")
    finally:
        done.set()


def find_gpus(device, workers):
    """GPU ids to pin the children to ([] on CPU), number of workers, a name for the timing table."""
    if device != "cuda":
        return [], workers, device
    import torch
    n = torch.cuda.device_count()
    if not n:
        raise SystemExit("STOP: no GPU. In the notebook settings set Accelerator to GPU T4 x2, then run again.")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = (visible.split(",") if visible else [str(i) for i in range(n)])[:n]
    return gpus, len(gpus), torch.cuda.get_device_name(0)


def check_settings(out, work, settings):
    """Both folders remember the settings, so that deleting only one of them cannot mix settings."""
    for saved in (out / "settings.json", work / "settings.json"):
        if saved.is_file() and json.loads(saved.read_text()) != settings:
            raise SystemExit(f"STOP: {saved.parent} was made with other settings ({saved.read_text()}). Clips with different "
                             f"settings must not be mixed: delete the folders {out} and {work}, or choose another --out.")
    for saved in (out / "settings.json", work / "settings.json"):
        saved.write_text(json.dumps(settings))


def finish(out, ids, done, prefix="wan22"):
    """Zip the clips that exist (`done`), run m3_ingest.py check on them and report failed ones. Returns the exit code."""
    failed = [i for i in ids if i not in done]
    check_failed = False
    if done:
        with zipfile.ZipFile(out / f"{prefix}_videos.zip", "w") as z:  # videos are already compressed: stored as they are
            for name in [f"{prefix}_{i:03d}.mp4" for i in done] + ["metadata.csv", "timing.csv"]:
                z.write(out / name, name)
        print(f"\n{len(done)} clip(s) in {out}; download {out / f'{prefix}_videos.zip'}")
        print("\n--- m3_ingest.py check ---", flush=True)
        check = subprocess.run([sys.executable, str(REPO / "tools" / "m3_ingest.py"), "check", str(out)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        check_failed = check.returncode != 0
        print(check.stdout + (check.stderr if check_failed else ""))
        if check_failed:
            print("m3_ingest.py check reported a problem (above)")
    if failed:
        print(f"FAILED clips (prompt ids): {failed}. Read the error above; running again retries only these.")
    return 1 if failed or check_failed else 0


def run_phase(phases, a):
    """What a child process does: one phase for the ids it was given."""
    job = json.loads(Path(a.job).read_text())
    import diffusers.utils.logging
    import transformers.utils.logging
    diffusers.utils.logging.disable_progress_bar()  # they would fill the notebook with thousands of lines
    transformers.utils.logging.disable_progress_bar()
    try:
        return 1 if phases[a.phase](job, parse_ids(a.ids), job["device"]) else 0
    finally:  # also after a crash, such as running out of memory while loading
        if job["device"] == "cuda":
            print_peak_memory()


def generate(a):
    ids = parse_ids(a.prompt_ids)
    validate(a.width, a.height, a.frames, a.steps, ids, read_prompts())
    out = Path(a.out).resolve()
    work = out.parent / (out.name + "_work")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    version = "2.2 TI2V-5B, local model" if a.model else f"2.2 TI2V-5B, revision {REVISION[:8]}"
    settings = {"version": version, "width": a.width, "height": a.height, "frames": a.frames, "steps": a.steps,
                "guidance": a.guidance}
    check_settings(out, work, settings)

    gpus, workers, gpu_name = find_gpus(a.device, a.workers)
    job = {**settings, "out": str(out), "work": str(work), "device": a.device, "workers": workers, "gpu_name": gpu_name}
    todo = [i for i in ids if not paths(job, i)["video"].is_file()]
    print(f"{len(ids)} clip(s) asked for, {len(ids) - len(todo)} already done; {workers} worker(s) on {gpu_name}",
          flush=True)
    if todo:
        job["model"] = a.model or download()
        (work / "job.json").write_text(json.dumps(job))

        def have(i, what):
            return paths(job, i)[what].is_file()

        to_encode = [i for i in todo if not (have(i, "latents") or (have(i, "embeds") and have(i, "negative")))]
        if to_encode:
            run_children("encode", job, [to_encode], gpus[:1])
        to_denoise = [i for i in todo if have(i, "embeds") and not have(i, "latents")]
        if to_denoise:
            run_children("denoise", job, split(to_denoise, workers), gpus)
        to_decode = [i for i in todo if have(i, "latents")]
        if to_decode:
            run_children("decode", job, split(to_decode, workers), gpus)

    return finish(out, ids, write_tables(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-ids", default="1-7")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--out", default="/kaggle/working/wan22")
    ap.add_argument("--model", help="local model folder instead of the download (for testing)")
    ap.add_argument("--device", default="cuda", help="cuda, or cpu / mps for testing")
    ap.add_argument("--workers", type=int, default=1, help="number of processes without cuda (for testing)")
    ap.add_argument("--phase", choices=PHASES, help=argparse.SUPPRESS)
    ap.add_argument("--job", help=argparse.SUPPRESS)
    ap.add_argument("--ids", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.phase:
        return run_phase(PHASES, a)
    try:
        return generate(a)
    except ValueError as e:
        raise SystemExit(f"STOP: {e}")


if __name__ == "__main__":
    sys.exit(main())
