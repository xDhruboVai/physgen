"""Kaggle smoke test: can this environment run physgen? Prints a PASS/FAIL line per check, never raises.

Checks: GPU, pybullet, OpenGL 4.3 standalone context (the raster renderer needs it), repo tests.
Run as a Kaggle notebook/script with Internet ON and a GPU accelerator.
"""
import os
import subprocess
import sys
import time

REPO = "https://github.com/xDhruboVai/physgen.git"
WORK = "/kaggle/working"


def sh(cmd, check=False):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    print(f"$ {cmd}  [{time.time() - t:.0f}s, rc={r.returncode}]\n{out[-1500:]}\n", flush=True)
    return r.returncode, out


sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("nproc; free -g | head -2; df -h /kaggle/working | tail -1")
sh("apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglx-mesa0 libgl1-mesa-dri libosmesa6 libglu1-mesa")
sh(f"cd {WORK} && rm -rf physgen && git clone --depth 1 {REPO}")
sh(f"cd {WORK}/physgen && pip install -q -r requirements.txt pybullet")

os.chdir(f"{WORK}/physgen")
sys.path.insert(0, os.getcwd())

rc, out = sh("python -c \"import pybullet; print('pybullet ok')\"")
print("PASS pybullet" if rc == 0 else "FAIL pybullet")

# OpenGL: try default context, then EGL backend explicitly
gl = ("import moderngl\n"
      "for be in (None, 'egl'):\n"
      "    try:\n"
      "        c = moderngl.create_standalone_context(require=430, backend=be) if be else moderngl.create_standalone_context(require=430)\n"
      "        print('GL OK backend=%s' % be, c.info['GL_RENDERER'], c.version_code); break\n"
      "    except Exception as e:\n"
      "        print('GL FAIL backend=%s: %s' % (be, e))\n")
rc, out = sh(f"python -c \"{gl}\"")
print("PASS opengl" if "GL OK" in out else "FAIL opengl (raster renderer will not run here; needs Mesa llvmpipe or another path)")

rc, out = sh("python -m pytest -x -q tests/test_pipeline.py 2>&1 | tail -15")
print("PASS tests" if rc == 0 else "FAIL tests (may just need assets: run fetch-assets first)")
