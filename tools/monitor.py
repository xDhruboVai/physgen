"""Health dashboard: python tools/monitor.py  ->  http://127.0.0.1:8765  (localhost only)."""
import collections
import glob
import http.server
import json
import os
import re
import sys
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sensors import Sensors  # noqa: E402

PORT = 8765
LIMIT = 92.0  # CPU hard limit (GPU stays under 88)
S = Sensors()
HIST = collections.deque(maxlen=900)  # 30 minutes at 2 s


def sampler():
    while True:
        r = S.read()
        if r["fresh"]:
            HIST.append({k: r[k] for k in ("t", "cpu_temp", "gpu_temp", "cpu_util", "gpu_util")})
        time.sleep(2.0)


ROOT = os.path.dirname(HERE)
FIRST = {}  # job id -> (time, done) when first seen running, for ETA


# Manual pause of job 5: suspend the guard's child processes (not the guard). Windows counts suspensions, so the guard's own
# heat pause/resume cannot undo a manual pause. The suspended PIDs are saved so a restarted dashboard can still resume them.
PAUSABLE = "job5"
PAUSE_FILE = os.path.join(HERE, ".pause.json")
LOCK = threading.Lock()


def paused_procs():
    out = []
    try:
        for pid, born in json.load(open(PAUSE_FILE)):
            try:
                p = psutil.Process(pid)
                if p.create_time() == born:
                    out.append(p)
            except psutil.Error:
                pass
    except Exception:
        pass
    return out


def job_procs():
    for g in psutil.process_iter(["cmdline"]):
        c = g.info["cmdline"] or []
        if any(x.endswith("guarded.py") for x in c) and any(x.startswith(PAUSABLE) for x in c):
            # only the job's own tree: the guard's sensor reader is also its child and must keep running
            return [p for c in g.children() if c.name().lower().startswith("python") for p in [c] + c.children(recursive=True)]
    return []


def pause():
    with LOCK:
        if paused_procs():
            return
        done = {}
        for _ in range(3):  # rescan: a child may start while its parents are being suspended
            for p in job_procs():
                if p.pid not in done:
                    try:
                        born = p.create_time()
                        p.suspend()
                        done[p.pid] = born
                        json.dump(list(done.items()), open(PAUSE_FILE, "w"))
                    except psutil.Error:
                        pass


def resume():
    with LOCK:
        for p in reversed(paused_procs()):
            try:
                p.resume()
            except psutil.Error:
                pass
        if os.path.exists(PAUSE_FILE):
            os.remove(PAUSE_FILE)


def batch_eta(jid, globs, left):
    """Seconds left for jobs that save in batches (their driver logs "== batch ...: N scenes, R scenes/h").
    Uses the measured batch speeds, minus the time already spent on the batch in progress. None before the first batch."""
    try:
        text = open(os.path.join(HERE, "logs", jid + ".log"), encoding="utf-8", errors="replace").read()
        b = [(int(n), float(r)) for n, r in re.findall(r"== batch to \d+, workers \d+: (\d+) scenes, ([\d.]+) scenes/h", text)]
        b = [(n, r) for n, r in b if n and r][-5:]
        per_scene = sum(n / r for n, r in b) * 3600 / sum(n for n, _ in b)
        last = max(os.path.getmtime(f) for g in globs for f in glob.glob(os.path.join(ROOT, g)))
        return max(0.0, left * per_scene - min(time.time() - last, b[-1][0] * per_scene))
    except (OSError, ValueError, ZeroDivisionError, IndexError):
        return None


def jobs_state(guard):
    out = []
    try:
        jobs = json.load(open(os.path.join(HERE, "jobs.json")))
    except Exception:
        return out
    for j in jobs:
        if j.get("globs"):
            done = sum(len(glob.glob(os.path.join(ROOT, g))) for g in j["globs"])
            note = ""
        else:
            try:
                m = json.load(open(os.path.join(HERE, "progress", j["id"] + ".json")))
                done, note = m.get("done", 0), m.get("note", "")
            except Exception:
                done, note = 0, ""
        total = j["total"]
        running = bool(guard.get("active")) and str(guard.get("name", "")).startswith(j["id"])
        status = "done" if done >= total else "running" if running else "partial" if done > 0 else "pending"
        if running and guard.get("status") == "paused":
            status = "paused"
        held = running and j["id"] == PAUSABLE and bool(paused_procs())
        if held:
            status = "paused"
        eta = None
        if running and not held:
            t0, d0 = FIRST.setdefault(j["id"], (time.time(), done))
            if done > d0 and time.time() > t0:
                eta = (total - done) / ((done - d0) / (time.time() - t0))
        else:
            FIRST.pop(j["id"], None)
        if running and j["id"] == PAUSABLE:  # the count rises in steps of 10, so a since-first-seen rate misleads
            eta = batch_eta(j["id"], j["globs"], total - done)
        out.append(dict(id=j["id"], title=j["title"], estimate=j["estimate"], unit=j["unit"], total=total, done=done,
                        status=status, eta=eta, note=note,
                        control=("resume" if held else "pause") if running and j["id"] == PAUSABLE else None))
    return out


def guard_state():
    try:
        g = json.load(open(os.path.join(HERE, ".guard.json")))
        g["active"] = time.time() - g["t"] < 10 and g["status"] in ("running", "paused")
        return g
    except Exception:
        return {"active": False}


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        # the custom header and Host check stop other web pages from pausing the job
        action = {"/api/pause": pause, "/api/resume": resume}.get(self.path)
        ok = self.headers.get("X-Dashboard") == "1" and self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")
        if action and ok:
            action()
        self.send_response(204 if action and ok else 403)
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/api/stats"):
            G = guard_state()
            body = json.dumps(dict(now=S.read(), hist=list(HIST), guard=G, jobs=jobs_state(G), limit=LIMIT)).encode()
            ctype = "application/json"
        else:
            body = open(os.path.join(HERE, "dashboard.html"), "rb").read()
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    threading.Thread(target=sampler, daemon=True).start()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"dashboard on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()
