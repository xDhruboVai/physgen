"""Job 10 (task A8b): LoRA fine-tuning of Qwen3-VL-2B on the M2 subset (baseline/vlm_finetune.py), on two T4s.

Needs the job 7 dataset (m2_subset.pack) attached as input. Mode: the JOB10_MODE variable, "smoke" (default) or
"full <seed> [mean|decision]" (the loss, default mean); the job10_vlm_lora*_s<seed>.py wrappers set it for
`push.py --job`.
smoke: one shard each of train, val and test_id; 20 scenes, 1 epoch, 8 val and 8 test clips. Prints seconds per
       training step and per scored clip, peak memory and a projection for the full run; fails unless the loss is finite,
       the adapter changed and the reloaded adapter gives the same score.
full <seed>: 2000 scenes, 3 epochs. After --max-minutes it pauses; to resume, attach this run's output (as a
       dataset) as a second input and run the same job again. With decision (vlm-finetune --loss decision) the output
       folder is vlm_lora_dec_s<seed> instead of vlm_lora_s<seed>.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working/physgen")
ROOT = Path("/tmp/m2")
PINS = "transformers==5.27.1 peft==0.22.0"  # the versions the code was tested with
EPOCHS, SCENES, ACCUM = 3, 2000, 8
cfg = (os.environ.get("JOB10_MODE") or "smoke").split()
mode = cfg[0]
SEED = int(cfg[1]) if mode == "full" else 0
LOSS = cfg[2] if mode == "full" and len(cfg) > 2 else "mean"
assert mode in ("smoke", "full") and len(cfg) <= 3 and LOSS in ("mean", "decision"), cfg


def sh(cmd, check=True):
    t = time.time()
    print(f"$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=W).returncode
    print(f"[{time.time() - t:.0f}s rc={rc}]", flush=True)
    if rc and check:
        sys.exit(f"FAILED: {cmd}")
    return rc


sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip install -q -r requirements.txt 2>&1 | tail -3")
sh(f"pip install -q {PINS} 2>&1 | tail -3")
packs = sorted(Path("/kaggle/input").rglob("m2_subset.pack"))
assert len(packs) == 1, f"expected m2_subset.pack in the input, found {packs}"
sh(f"python kaggle/m2_pack.py unpack '{packs[0]}' /tmp > /tmp/unpack.log")
assert list(ROOT.glob("shards/test_renderer/*.tar")), "the Blender split was not unpacked"
gpus = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout)
launch = (f"torchrun --standalone --nproc_per_node={gpus} -m baseline" if gpus > 1 else "python -u -m baseline")
print(f"{gpus} GPU(s)", flush=True)

if mode == "smoke":
    data, out = Path("/tmp/smoke"), Path("/kaggle/working/smoke_vlm_lora")
    for split in ("train", "val", "test_id"):
        part = sorted(ROOT.glob(f"manifest/parts/{split}-*.parquet"))[0]
        (data / "manifest/parts").mkdir(parents=True, exist_ok=True)
        (data / "shards" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(part, data / "manifest/parts" / part.name)
        name = "shard-" + part.stem[len(split) + 1:] + ".tar"
        os.symlink(ROOT / "shards" / split / name, data / "shards" / split / name)
    flags = "--epochs 1 --max-train-scenes 20 --per-class 2 --check-reload"
else:
    name = f"vlm_lora_dec_s{SEED}" if LOSS == "decision" else f"vlm_lora_s{SEED}"
    data, out = ROOT, Path("/kaggle/working") / name
    old = sorted(Path("/kaggle/input").rglob(f"{name}/ckpt.pt"))
    if old and not out.exists():
        assert len(old) == 1, old
        shutil.copytree(old[0].parent, out)
        print(f"resuming from {old[0].parent}", flush=True)
    (out / "PAUSED").unlink(missing_ok=True)  # one copied from the earlier run would hide a failure
    flags = f"--epochs {EPOCHS} --max-train-scenes {SCENES} --max-minutes 540 --check-reload"
    if LOSS == "decision":
        flags += " --loss decision"

rc = sh(f"{launch} vlm-finetune --root {data} --out {out} --seed {SEED} --accum {ACCUM} {flags}", check=False)
paused = (out / "PAUSED").exists()  # torchrun does not pass exit code 3 on
if rc and not paused:
    sys.exit("FAILED: vlm-finetune")
run = json.loads((out / "run.json").read_text())
print(json.dumps(run, indent=1))
if mode == "smoke":
    step, clip = run["sec_per_step"], run["sec_per_scored_clip"]
    loss = run["history"][0]["loss"]
    assert loss is not None and math.isfinite(loss), f"loss {loss}"
    assert run["adapter_max_change"] > 0, "the adapter did not change"
    assert run["reload_score_diff"] < 1e-2, f"reloaded adapter: score differs by {run['reload_score_diff']}"
    steps = EPOCHS * math.ceil(SCENES / ACCUM)
    clips = (EPOCHS + 1) * 100 + 7 * 100  # val before and after each epoch; six test splits and test_id zero-shot
    print(f"{step:.1f} s per training step ({ACCUM} clips, {gpus} GPU), {clip:.1f} s per scored clip, "
          f"peak memory {run['peak_gpu_gb']} GB per GPU, {run['nonfinite_steps']} non-finite step(s)")
    print(f"projected full run: {steps} steps {steps * step / 3600:.1f} h + {clips} scored clips "
          f"{clips * clip / 3600:.1f} h = {(steps * step + clips * clip) / 3600:.1f} h")
else:
    print("JOB10 PAUSED, resume from this output" if paused else f"JOB10 s{SEED} TRAINING AND SCORING COMPLETE")
sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
os.chdir("/kaggle/working")
shutil.rmtree(W)
print(f"JOB10 {mode.upper()} DONE", flush=True)
