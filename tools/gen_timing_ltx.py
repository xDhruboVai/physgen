"""Timing test for LTX-Video 2B (distilled) on a small GPU. Makes a few clips from prompts in docs/test_ai/prompts.csv
and reports the time of each step. Weights are read from a Hugging Face cache on another drive.

    set HF_HOME=D:\\physgen_gen\\hf
    python tools/guarded.py --name ltx_timing --gpu-pause 70 --gpu-resume 62 --gpu-only -- <python> -u tools/gen_timing_ltx.py \
        --out D:/physgen_gen/ltx_timing --prompts 1,2,3

Not part of the test set: these clips only measure speed. The text encoder is the 8-bit float T5-XXL file of the ComfyUI
flux_text_encoders repository (stored as fp8, computed in bf16), because the official 19 GB encoder does not fit.
"""
import argparse
import csv
import json
import os
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--prompts", default="1,2,3", help="prompt_id values from docs/test_ai/prompts.csv")
p.add_argument("--width", type=int, default=704)
p.add_argument("--height", type=int, default=480)
p.add_argument("--frames", type=int, default=97, help="8k+1; 97 frames = 4.0 s at 24 fps")
p.add_argument("--steps", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

from diffusers import AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXPipeline, LTXVideoTransformer3DModel  # noqa: E402
from diffusers.hooks import apply_layerwise_casting  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, T5EncoderModel, T5Tokenizer  # noqa: E402

dev = "cuda"
os.makedirs(a.out, exist_ok=True)
cap = os.environ.get("PHYSGEN_VRAM_GB")
if cap:
    torch.cuda.set_per_process_memory_fraction(float(cap) / (torch.cuda.get_device_properties(0).total_memory / 2**30))
T = {}


def tick(name, t0):
    torch.cuda.synchronize()
    T[name] = round(time.time() - t0, 1)
    print(f"{name}: {T[name]} s  (peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)", flush=True)


repo = snapshot_download("Lightricks/LTX-Video", allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "*/config.json"])
rows = {r["prompt_id"]: r for r in csv.DictReader(open("docs/test_ai/prompts.csv", encoding="utf-8"))}
prompts = [rows[i.strip()] for i in a.prompts.split(",")]

# 1. text encoder (fp8 storage, bf16 compute), encode all prompts once, then free it
t0 = time.time()
tok = T5Tokenizer.from_pretrained(os.path.join(repo, "tokenizer"))
cfg = AutoConfig.from_pretrained(os.path.join(repo, "text_encoder"))
with torch.device("meta"):
    enc = T5EncoderModel(cfg).to(torch.bfloat16)
sd = {}
with safe_open(hf_hub_download("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn.safetensors"), framework="pt", device=dev) as f:
    for k in f.keys():  # one tensor at a time straight to the GPU: system RAM is tight on this machine
        if not k.startswith("scaled_fp8"):
            sd[k] = f.get_tensor(k)
missing, unexpected = enc.load_state_dict(sd, strict=False, assign=True)
print("text encoder: missing", len(missing), missing[:3], "unexpected", len(unexpected), unexpected[:3], flush=True)
sd.clear()  # the parameters hold the tensors now; drop the dict so converted layers free their fp8 originals
for n, b in enc.named_buffers():  # buffers left on the meta device
    if b.is_meta:
        raise SystemExit(f"buffer {n} is on meta")
enc.encoder.embed_tokens = enc.shared
for n, q in enc.named_parameters():
    if q.dtype != torch.float8_e4m3fn or any(w in n for w in ("layer_norm", "relative_attention_bias", "shared", "embed_tokens", ".wo.")):
        q.data = q.data.to(torch.bfloat16)  # norms and position bias are computed directly, so they stay in bf16
torch.cuda.empty_cache()
apply_layerwise_casting(enc, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16,
                        skip_modules_pattern=("layer_norm", "final_layer_norm", "relative_attention_bias", "embed_tokens", "shared", r"\.wo$"))
enc.eval()
tick("text_encoder_load", t0)
t0 = time.time()
embeds, masks = [], []
with torch.no_grad():
    for r in prompts:
        ti = tok(r["prompt"], padding="max_length", max_length=128, truncation=True, return_tensors="pt").to(dev)
        embeds.append(enc(ti.input_ids)[0].to(torch.bfloat16))
        masks.append(ti.attention_mask)
tick("encode_prompts", t0)
del enc
import gc  # noqa: E402
gc.collect()
torch.cuda.empty_cache()
print(f"GPU memory after freeing the text encoder: {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)

# system RAM and commit are nearly full on this machine, so diffusers must not read the 6 GB file into RAM: tensors go straight to the GPU
import safetensors.torch as _st  # noqa: E402
import diffusers.models.model_loading_utils as _mlu  # noqa: E402
_DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64}


_ONLY = None  # when set, only tensors whose name starts with this prefix are read


def _gpu_load(path, device="cpu"):
    """safetensors file -> {name: tensor on the GPU}, read with plain file reads (no memory map), one tensor at a time."""
    out = {}
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
        base = 8 + n
        for k, v in header.items():
            if k == "__metadata__":
                continue
            if _ONLY and not k.startswith(_ONLY):
                continue
            a0, a1 = v["data_offsets"]
            fh.seek(base + a0)
            buf = bytearray(fh.read(a1 - a0))
            out[k] = torch.frombuffer(buf, dtype=_DT[v["dtype"]]).reshape(v["shape"]).to(dev)
    return out


_st.load_file = _gpu_load
_mlu.safetensors.torch.load_file = _gpu_load

# 2. transformer (bf16 file, stored as fp8 on the GPU), VAE, scheduler
t0 = time.time()
ckpt = hf_hub_download("Lightricks/LTX-Video", "ltxv-2b-0.9.6-distilled-04-25.safetensors")
_ONLY = "model.diffusion_model."
with torch.device(dev):  # build the weights on the GPU: system RAM cannot hold a second copy
    transformer = LTXVideoTransformer3DModel.from_single_file(ckpt, torch_dtype=torch.bfloat16)
_ONLY = "vae."  # the VAE needs only its own tensors; the transformer is on the GPU already
with torch.device(dev):
    vae = AutoencoderKLLTXVideo.from_single_file(ckpt, torch_dtype=torch.bfloat16)
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(repo, "scheduler"))
transformer.to(dev)  # diffusers builds on the CPU (4.4 GB of RAM): move to the GPU first, then shrink to fp8 there
vae.to(dev)
gc.collect()
transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
print(f"GPU memory after loading the video models: {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
vae.enable_tiling(tile_sample_min_height=256, tile_sample_min_width=256, tile_sample_stride_height=224, tile_sample_stride_width=224)
vae.enable_slicing()
pipe = LTXPipeline(scheduler=sched, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
tick("transformer_vae_load", t0)

# 3. generate
clips = []
for r, e, m in zip(prompts, embeds, masks):
    t0 = time.time()
    g = torch.Generator(dev).manual_seed(a.seed)
    video = pipe(prompt_embeds=e, prompt_attention_mask=m.to(dev), width=a.width, height=a.height, num_frames=a.frames,
                 num_inference_steps=a.steps, guidance_scale=1.0, generator=g, output_type="pil").frames[0]
    torch.cuda.synchronize()
    sec = round(time.time() - t0, 1)
    path = os.path.join(a.out, f"prompt{int(r['prompt_id']):03d}_seed{a.seed}.mp4")
    export_to_video(video, path, fps=24)
    clips.append(dict(prompt_id=int(r["prompt_id"]), seconds=sec, frames=len(video), file=path))
    print(f"prompt {r['prompt_id']}: {sec} s for {len(video)} frames", flush=True)

res = dict(model="ltxv-2b-0.9.6-distilled-04-25", width=a.width, height=a.height, frames=a.frames, steps=a.steps, seed=a.seed,
           load_seconds=T, clips=clips, peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
json.dump(res, open(os.path.join(a.out, "timing.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
