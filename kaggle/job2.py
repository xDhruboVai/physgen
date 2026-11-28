"""Kaggle job 2: setup, fetch assets, time raster generation (llvmpipe/EGL), run pipeline tests."""
import os, subprocess, sys, time
W = "/kaggle/working"
def sh(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"$ {cmd}  [{time.time()-t:.0f}s rc={r.returncode}]\n{(r.stdout+r.stderr).strip()[-1200:]}\n", flush=True)
    return r.returncode
sh("apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglx-mesa0 libgl1-mesa-dri libosmesa6 libglu1-mesa >/dev/null 2>&1; echo apt done")
sh(f"cd {W}/physgen && pip install -q -r requirements.txt pybullet 2>&1 | tail -2")
os.chdir(f"{W}/physgen")
sh("python -m physgen fetch-assets 2>&1 | tail -8")
sh("python -m physgen generate --config configs/pilot.yaml --split test_id --num-scenes 6 --workers 4 --out /kaggle/working/t6 2>&1 | tail -8")
sh("python -m physgen validate --root /kaggle/working/t6 2>&1 | tail -6")
sh("du -sh /kaggle/working/t6; ls /kaggle/working/t6")
sh("python -m pytest -x -q tests/test_pipeline.py 2>&1 | tail -6")
print("JOB2 DONE")
