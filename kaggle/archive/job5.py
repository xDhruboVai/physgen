"""Kaggle job 5: why is Blender slow? List Cycles devices (OPTIX/CUDA), time 1 scene with a timeout."""
import os, subprocess, time
W = "/kaggle/working/physgen"
os.chdir(W)
def sh(cmd, timeout=None):
    t = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out, rc = (r.stdout + r.stderr), r.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"TIMEOUT after {timeout}s\n{(e.stdout or b'')[-800:]}", -9
    print(f"$ {cmd}  [{time.time()-t:.0f}s rc={rc}]\n{str(out).strip()[-1800:]}\n", flush=True)
subprocess.run("pkill -f blender; pkill -f 'physgen generate'", shell=True)
probe = ("import bpy\n"
 "p=bpy.context.preferences.addons['cycles'].preferences\n"
 "for t in ('OPTIX','CUDA'):\n"
 "    try:\n"
 "        p.compute_device_type=t; p.get_devices()\n"
 "        print('DEV', t, [(d.name,d.type,d.use) for d in p.devices])\n"
 "    except Exception as e: print('DEV', t, 'ERR', e)\n")
open("/tmp/probe.py", "w").write(probe)
sh("/kaggle/working/blender/blender -b --factory-startup -noaudio -P /tmp/probe.py 2>&1 | grep -E 'DEV|ERR|Error' | head")
sh("rm -rf /kaggle/working/t1 && cp -r /kaggle/working/t6 /kaggle/working/t1 && rm -rf /kaggle/working/t1/*test_renderer* 2>/dev/null; ls /kaggle/working/t1 | head")
sh("python -m physgen generate --config configs/pilot.yaml --split test_renderer --renderer blender --num-scenes 1 --workers 1 --out /kaggle/working/t1 2>&1 | tail -6", timeout=900)
sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader")
print("JOB5 DONE")
