"""Run a command under a thermal/power guard: python tools/guarded.py [options] -- <command ...>

The job runs at BELOW_NORMAL priority. If the CPU or GPU gets hot, mains power is lost, or RAM is nearly full, the whole
process tree is SUSPENDED (not killed) and resumed once everything is back in the safe range, so any job can simply
continue. The hard limit is 88 C; the pause thresholds are lower on purpose because CPU temperature rises within seconds.
Writes tools/.guard.json for the dashboard. Exit code = the job's exit code.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensors import Sensors  # noqa: E402

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".guard.json")


def tree(p):
    try:
        return [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-pause", type=float, default=86.0)
    ap.add_argument("--cpu-resume", type=float, default=78.0)
    ap.add_argument("--gpu-pause", type=float, default=83.0)
    ap.add_argument("--gpu-resume", type=float, default=74.0)
    ap.add_argument("--ram-pause", type=float, default=88.0)
    ap.add_argument("--cores", type=int, default=6, help="limit the job to the first N logical CPUs (0 = all)")
    ap.add_argument("--name", default="job")
    ap.add_argument("--allow-battery", action="store_true", help="do not pause on battery (temperature limits stay)")
    ap.add_argument("--gpu-only", action="store_true",
                    help="machines without a readable CPU thermal sensor: guard on GPU temperature, RAM and power only")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("usage: guarded.py [options] -- command ...")

    s = Sensors()
    t0 = time.time()
    ok = "gpu_fresh" if a.gpu_only else "fresh"
    while not s.read()[ok] and time.time() - t0 < 30:
        time.sleep(0.5)
    if not s.read()[ok]:
        sys.exit("sensors unavailable: refusing to start the job unguarded")

    job = subprocess.Popen(cmd, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    root = psutil.Process(job.pid)
    if a.cores:
        try:
            root.cpu_affinity(list(range(a.cores)))  # children inherit it
        except psutil.Error:
            pass
    paused, pauses, why, start, peak = False, 0, "", time.time(), [0.0, 0.0]

    def write(status):
        r = s.read()
        json.dump(dict(name=a.name, cmd=" ".join(cmd), status=status, why=why, pauses=pauses,
                       started=start, t=time.time(), cpu_temp=r["cpu_temp"], gpu_temp=r["gpu_temp"]),
                  open(STATE, "w"))

    try:
        while job.poll() is None:
            time.sleep(0.5)
            r = s.read()
            peak = [max(x or 0, y or 0) for x, y in zip(peak, (r["cpu_temp"], r["gpu_temp"]))]
            reasons = []
            if not r[ok]:
                reasons.append("sensor data stale")
            if r["cpu_temp"] is not None and r["cpu_temp"] >= (a.cpu_resume if paused else a.cpu_pause):
                reasons.append(f"CPU {r['cpu_temp']:.0f}C")
            if r["gpu_temp"] is not None and r["gpu_temp"] >= (a.gpu_resume if paused else a.gpu_pause):
                reasons.append(f"GPU {r['gpu_temp']:.0f}C")
            if r["ac"] is False and not a.allow_battery:
                reasons.append("on battery")
            if r["ram_pct"] >= a.ram_pause:
                reasons.append(f"RAM {r['ram_pct']:.0f}%")
            if reasons and not paused:
                for p in tree(root):
                    try:
                        p.suspend()
                    except psutil.Error:
                        pass
                paused, pauses, why = True, pauses + 1, ", ".join(reasons)
                print(f"[guard] PAUSED ({why})", flush=True)
            elif not reasons and paused:
                for p in tree(root):
                    try:
                        p.resume()
                    except psutil.Error:
                        pass
                paused, why = False, ""
                print("[guard] resumed", flush=True)
            elif paused:
                why = ", ".join(reasons)
            write("paused" if paused else "running")
    except KeyboardInterrupt:
        for p in tree(root):
            try:
                p.resume()
                p.terminate()
            except psutil.Error:
                pass
        write("stopped")
        raise
    write("finished")
    print(f"[guard] finished in {(time.time() - start) / 60:.1f} min, peak CPU {peak[0]:.0f}C GPU {peak[1]:.0f}C, "
          f"paused {pauses}x", flush=True)
    sys.exit(job.returncode)


if __name__ == "__main__":
    main()
