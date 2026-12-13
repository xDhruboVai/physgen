"""Job 2 (6B) on Kaggle: encoder fine-tuning ablation. kaggle/job2_mode.txt says "smoke" or "full".

Needs the private dataset with job2_pilot.pack and job1_test_renderer.pack attached as input.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working/physgen")
ROOT = Path("/tmp/pilot")
mode = (W / "kaggle" / "job2_mode.txt").read_text().strip()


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
packs = sorted(Path("/kaggle/input").rglob("*.pack"))
assert len(packs) == 2, f"expected 2 packs in the input, found {packs}"
for p in packs:
    sh(f"python kaggle/job2_pack.py unpack '{p}' /tmp > /tmp/unpack.log")
assert list(ROOT.glob("shards/test_renderer/*.tar")), "the Blender split was not unpacked"

if mode == "smoke":  # one shard each of train, val, test_id: measures speed and memory without scoring everything
    small = Path("/tmp/smoke")
    for split in ("train", "val", "test_id"):
        part = sorted(ROOT.glob(f"manifest/parts/{split}-*.parquet"))[0]
        (small / "manifest/parts").mkdir(parents=True, exist_ok=True)
        (small / "shards" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(part, small / "manifest/parts" / part.name)
        name = "shard-" + part.stem[len(split) + 1:] + ".tar"
        os.symlink(ROOT / "shards" / split / name, small / "shards" / split / name)
    sh(f"python -u -m baseline finetune --root {small} --out /kaggle/working/ft_smoke --unfreeze 4 "
       "--epochs 1 --max-train-scenes 40")
    sh("cat /kaggle/working/ft_smoke/run.json")
else:  # exit code 3 = stopped at the time limit with a checkpoint saved
    rc = sh(f"python -u -m baseline finetune --root {ROOT} --out /kaggle/working/pilot_ft_u4 --unfreeze 4 "
            "--epochs 6 --max-minutes 540", ok=(0, 3))
    print("JOB2 PAUSED, resume needed" if rc == 3 else "JOB2 TRAINING AND SCORING COMPLETE")
sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
os.chdir("/kaggle/working")
shutil.rmtree(W)  # keep the notebook output to the results
print(f"JOB2 {mode.upper()} DONE", flush=True)
