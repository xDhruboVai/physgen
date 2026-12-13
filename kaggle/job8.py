"""Job 8 on Kaggle: frozen-backbone heads (independent and pairwise, seeds 0-2) on the 2,000-scene M2 subset.

Needs the private dataset with m2_subset.pack (kaggle/m2_pack.py pack --train-scenes 2000) attached as input.
Exports VideoMAE v2 features at stride 8 into /tmp (too large for the output), trains the heads and aggregates them.
This is the frozen-head comparison for the fine-tuning runs of job 7 (docs/job7_m2_finetune.md).
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working/physgen")
ROOT = Path("/tmp/m2")
FEATURES = "OpenGVLab__VideoMAEv2-Base-w16-s8"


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

sh(f"python -u -m physgen export-features --root {ROOT} --stride 8 --batch 16")
for seed in (0, 1, 2):
    sh(f"python -u -m baseline train --root {ROOT} --seed {seed} --features {FEATURES} --max-train-scenes 2000 "
       f"--out /kaggle/working/m2sub_s8_head_s{seed}")
    sh(f"python -u -m baseline train --root {ROOT} --seed {seed} --features {FEATURES} --max-train-scenes 2000 --pairwise "
       f"--out /kaggle/working/m2sub_s8_pairwise_s{seed}")
sh('python -m baseline.aggregate --out /kaggle/working/m2sub_s8_summary.md '
   '"M2 subset 2000 scenes, independent=/kaggle/working/m2sub_s8_head_s?" '
   '"M2 subset 2000 scenes, pairwise=/kaggle/working/m2sub_s8_pairwise_s?"')
os.chdir("/kaggle/working")
shutil.rmtree(W)
print("JOB8 DONE", flush=True)
