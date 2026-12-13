"""Kaggle job 3: is there a GPU-backed EGL (NVIDIA)? If so, re-time raster generation with it."""
import os, subprocess, time, glob, json
W = "/kaggle/working/physgen"
def sh(cmd, env=None):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env={**os.environ, **(env or {})})
    print(f"$ {cmd}  [{time.time()-t:.0f}s rc={r.returncode}]\n{(r.stdout+r.stderr).strip()[-1500:]}\n", flush=True)
    return (r.stdout + r.stderr)
sh("nvidia-smi | head -4; find / -xdev \( -name 'libEGL_nvidia*' -o -name 'libnvidia-egl*' -o -name '10_nvidia.json' -o -name 'libnvidia-glcore*' \) 2>/dev/null | head")
sh("ls /usr/share/glvnd/egl_vendor.d /etc/glvnd/egl_vendor.d 2>&1; ls /usr/lib/x86_64-linux-gnu | grep -i -E 'nvidia|libEGL' | head -20")
gl = ("import moderngl\n"
      "c=moderngl.create_standalone_context(require=430, backend='egl')\n"
      "print('GL', c.info['GL_RENDERER'], c.info['GL_VENDOR'])\n")
open("/tmp/gl.py", "w").write(gl)
out = sh("python /tmp/gl.py")
# try forcing the NVIDIA vendor ICD if a json exists or can be made from a found lib
libs = [l for l in subprocess.run("find / -xdev -name 'libEGL_nvidia.so*' 2>/dev/null", shell=True, capture_output=True, text=True).stdout.split() if l]
if libs:
    json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": libs[0]}}, open("/tmp/10_nvidia.json", "w"))
    out = sh("python /tmp/gl.py", {"__EGL_VENDOR_LIBRARY_FILENAMES": "/tmp/10_nvidia.json"})
    if "NVIDIA" in out or "Tesla" in out:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/tmp/10_nvidia.json"
        os.chdir(W)
        sh("python -m physgen generate --config configs/pilot.yaml --split test_id --num-scenes 6 --workers 4 --out /kaggle/working/t6g 2>&1 | tail -4")
else:
    print("no libEGL_nvidia found: GPU-backed EGL not available in this container")
print("JOB3 DONE")
