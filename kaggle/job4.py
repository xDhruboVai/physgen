"""Kaggle job 4 (6A): self-contained (for Save & Run All): pilot test_id (raster) + test_renderer (Blender, 30 scenes)."""
import os, subprocess, time
W = "/kaggle/working/physgen"
R = "/kaggle/working/pilot"
def sh(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"$ {cmd}  [{time.time()-t:.0f}s rc={r.returncode}]\n{(r.stdout+r.stderr).strip()[-1500:]}\n", flush=True)
    return r.returncode
os.chdir(W)
sh("apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglx-mesa0 libgl1-mesa-dri libosmesa6 libglu1-mesa >/dev/null 2>&1; echo gl apt ok")
sh(f"cd {W} && pip install -q -r requirements.txt pybullet 2>&1 | tail -2")
sh("python -m physgen fetch-assets 2>&1 | tail -2")
sh("apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libgl1 libxext6 >/dev/null 2>&1; echo apt ok")
if not os.path.exists("/kaggle/working/blender/blender"):
    sh("mkdir -p /kaggle/working/blender && cd /kaggle/working && curl -sL https://download.blender.org/release/Blender4.2/blender-4.2.23-linux-x64.tar.xz | tar -xJ -C /kaggle/working/blender --strip-components=1")
sh("/kaggle/working/blender/blender --version | head -2")
# default.yaml expects third_party/blender-4.2.23-windows-x64/blender.exe: point it at the Linux binary (no code/config change)
sh(f"mkdir -p {W}/third_party/blender-4.2.23-windows-x64 && ln -sf /kaggle/working/blender/blender {W}/third_party/blender-4.2.23-windows-x64/blender.exe")
# 2) real thing: pilot test_id (200 scenes, raster/llvmpipe, ~80 min) then test_renderer (30 scenes)
sh(f"python -m physgen generate --config configs/pilot.yaml --split test_id --num-scenes 200 --workers 4 --out {R} 2>&1 | tail -4")
sh(f"python -m physgen generate --config configs/pilot.yaml --split test_renderer --renderer blender --num-scenes 30 --workers 1 --out {R} 2>&1 | tail -6")
sh("nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader")
sh(f"python -m physgen validate --root {R} 2>&1 | tail -8; du -sh {R}")
sh("rm -rf /kaggle/working/blender /kaggle/working/physgen /kaggle/working/t6 /kaggle/working/t1 /kaggle/working/t6g; du -sh /kaggle/working")
print("JOB4 DONE")
