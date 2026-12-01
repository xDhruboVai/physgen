"""Block until CPU and GPU are really cool: python tools/wait_cool.py [target_C=58]
Done when both stay below target for 60 s, OR both have settled (moved < 1.5 C over the last 4 min) at their idle floor.
"""
import collections, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensors import Sensors
tgt = float(sys.argv[1]) if len(sys.argv) > 1 else 58.0
s = Sensors(); hist = collections.deque(); cool_since = None; last = 0
while True:
    time.sleep(3); r = s.read()
    if not r["fresh"]:
        continue
    now, c, g = time.time(), r["cpu_temp"], r["gpu_temp"]
    hist.append((now, c, g))
    while hist and now - hist[0][0] > 240:
        hist.popleft()
    cool_since = (cool_since or now) if (c < tgt and g < tgt) else None
    if now - last > 60:
        print(f"CPU {c:.0f}C GPU {g:.0f}C  util cpu {r['cpu_util']:.0f}% gpu {r['gpu_util']:.0f}%", flush=True); last = now
    if cool_since and now - cool_since >= 60:
        print(f"COOL (below {tgt:.0f}C): CPU {c:.0f}C GPU {g:.0f}C", flush=True); break
    if len(hist) > 60 and now - hist[0][0] > 230:
        cs, gs = [h[1] for h in hist], [h[2] for h in hist]
        if max(cs) - min(cs) < 1.5 and max(gs) - min(gs) < 1.5 and r["cpu_util"] < 20 and r["gpu_util"] < 10:
            print(f"SETTLED at idle floor: CPU {c:.0f}C GPU {g:.0f}C (target {tgt:.0f}C not reachable)", flush=True); break
