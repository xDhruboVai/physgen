"""Health dashboard: python tools/monitor.py  ->  http://127.0.0.1:8765  (localhost only)."""
import collections
import glob
import http.server
import json
import os
import sys
import threading
import time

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
        eta = None
        if running:
            t0, d0 = FIRST.setdefault(j["id"], (time.time(), done))
            if done > d0 and time.time() > t0:
                eta = (total - done) / ((done - d0) / (time.time() - t0))
        else:
            FIRST.pop(j["id"], None)
        out.append(dict(id=j["id"], title=j["title"], estimate=j["estimate"], unit=j["unit"], total=total, done=done,
                        status=status, eta=eta, note=note))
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
