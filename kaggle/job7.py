"""Job 7 on Kaggle: fine-tuning on the M2 subset. kaggle/job7_mode.txt says "smoke" (LoRA time/memory trial) or "full".

Needs the dataset with m2_subset.pack (public: xdhrubo/purple-yak-teapot-x7q2) (kaggle/m2_pack.py pack --train-scenes 2000) attached as input.
smoke: one shard each of train, val, test_id; LoRA on all blocks vs LoRA on the last 4 blocks vs 4-block fine-tuning,
       1 epoch on 20 scenes each, to measure time per step and peak memory (plan: LoRA may not be faster).
full <setup> <seed>: one setup (lora8_all, lora8_last4, unfreeze4) on 2000 scenes; exit code 3 = paused, rerun.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working/physgen")
ROOT = Path("/tmp/m2")
cfg = (os.environ.get("JOB7_MODE") or (W / "kaggle" / "job7_mode.txt").read_text()).split()  # "smoke" or "full <setup> <seed>"
mode = cfg[0]
SEED = int(cfg[2]) if mode == "full" else 0
SETUPS = {"lora8_all": "--lora 8", "lora8_last4": "--lora 8 --lora-blocks 4", "unfreeze4": "--unfreeze 4"}


def sh(cmd, ok=(0,)):
    t = time.time()
    print(f"$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=W).returncode
    print(f"[{time.time() - t:.0f}s rc={rc}]", flush=True)
    if rc not in ok:
        sys.exit(f"FAILED: {cmd}")
    return rc


sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip install -q -r requirements.txt 2>&1 | tail -3")
packs = sorted(Path("/kaggle/input").rglob("m2_subset.pack"))
assert len(packs) == 1, f"expected m2_subset.pack in the input, found {packs}"
sh(f"python kaggle/m2_pack.py unpack '{packs[0]}' /tmp > /tmp/unpack.log")
assert list(ROOT.glob("shards/test_renderer/*.tar")), "the Blender split was not unpacked"

if mode == "smoke":
    small = Path("/tmp/smoke")
    for split in ("train", "val", "test_id"):
        part = sorted(ROOT.glob(f"manifest/parts/{split}-*.parquet"))[0]
        (small / "manifest/parts").mkdir(parents=True, exist_ok=True)
        (small / "shards" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(part, small / "manifest/parts" / part.name)
        name = "shard-" + part.stem[len(split) + 1:] + ".tar"
        os.symlink(ROOT / "shards" / split / name, small / "shards" / split / name)
    for name, flags in SETUPS.items():
        sh(f"python -u -m baseline finetune --root {small} --out /kaggle/working/smoke_{name} {flags} "
           "--epochs 1 --max-train-scenes 20")
        sh(f"cat /kaggle/working/smoke_{name}/run.json")
else:  # one setup and seed per kernel run: three setups in one run would pass Kaggle's 12 h session limit
    name = cfg[1]
    aug = os.environ.get("JOB7_AUG") == "1"  # job 9: colour/blur/noise/JPEG augmentation (baseline/augment.py)
    tag = "_aug" if aug else ""
    rc = sh(f"python -u -m baseline finetune --root {ROOT} --out /kaggle/working/m2_{name}{tag}_s{SEED} {SETUPS[name]} "
            f"--epochs 6 --max-train-scenes 2000 --seed {SEED} --max-minutes 540{' --augment' if aug else ''}", ok=(0, 3))
    print("JOB7 PAUSED, rerun to resume" if rc == 3 else f"JOB7 {name} s{SEED} TRAINING AND SCORING COMPLETE")
sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
os.chdir("/kaggle/working")
shutil.rmtree(W)
print(f"JOB7 {mode.upper()} DONE", flush=True)
