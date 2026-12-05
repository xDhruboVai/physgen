# Blender test_renderer in 10-scene batches, 3 workers. A batch that crashes is retried scene by scene, so one scene failing
# a validator does not stop the run; such scenes are listed at the end (never committed, validators untouched).
import subprocess, sys, time, os
saved = lambda i: os.path.exists(f"datasets/m2/configs/test_renderer/s{200000000+i}.json")
def run(start, n, workers):
    count = lambda: sum(saved(i) for i in range(start, start+n))
    before, t = count(), time.time()
    p = subprocess.Popen([sys.executable,"-u","-m","physgen","generate","--config","configs/full.yaml","--split","test_renderer",
        "--renderer","blender","--start",str(start),"--num-scenes",str(n),"--workers",str(workers),"--out","datasets/m2"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    cpu = False
    for line in p.stdout:
        print(line, end="", flush=True)
        if "blender device" in line and "OPTIX [" not in line: cpu = True
    p.wait()
    k = count() - before
    print(f"== batch to {start+n}, workers {workers}: {k} scenes, {k/max(time.time()-t,1)*3600:.1f} scenes/h, exit {p.returncode}", flush=True)
    if cpu: sys.exit("stopping: GPU not used")
    return p.returncode
bad = []
for lo in range(0, 200, 10):
    if all(saved(i) for i in range(lo, lo+10)): continue
    if run(lo, 10, 3):
        for i in range(lo, lo+10):
            if not saved(i) and run(i, 1, 1):
                bad.append(i); print(f"== scene index {i} FAILED", flush=True)
                if len(bad) > 10: sys.exit(f"stopping: too many failing scenes {bad}")
print(f"== finished: {sum(saved(i) for i in range(200))}/200 scenes, failed indices {bad}", flush=True)
