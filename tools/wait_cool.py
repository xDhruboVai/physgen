"""Block until CPU and GPU are both cool (default < 68 C) for 30 s in a row: python tools/wait_cool.py [limit]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensors import Sensors
lim = float(sys.argv[1]) if len(sys.argv) > 1 else 68.0
s = Sensors(); ok_since = None; last = 0
while True:
    time.sleep(2); r = s.read()
    if not r["fresh"]:
        continue
    cool = r["cpu_temp"] < lim and r["gpu_temp"] < lim
    ok_since = (ok_since or time.time()) if cool else None
    if time.time() - last > 60:
        print(f"CPU {r['cpu_temp']:.0f}C GPU {r['gpu_temp']:.0f}C", flush=True); last = time.time()
    if ok_since and time.time() - ok_since >= 30:
        print(f"COOL: CPU {r['cpu_temp']:.0f}C GPU {r['gpu_temp']:.0f}C", flush=True); break
