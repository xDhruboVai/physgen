"""Health dashboard: python tools/monitor.py  ->  http://127.0.0.1:8765  (localhost only)."""
import collections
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
LIMIT = 88.0
S = Sensors()
HIST = collections.deque(maxlen=900)  # 30 minutes at 2 s


def sampler():
    while True:
        r = S.read()
        if r["fresh"]:
            HIST.append({k: r[k] for k in ("t", "cpu_temp", "gpu_temp", "cpu_util", "gpu_util")})
        time.sleep(2.0)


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
            body = json.dumps(dict(now=S.read(), hist=list(HIST), guard=guard_state(), limit=LIMIT)).encode()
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
