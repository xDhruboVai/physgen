"""Local PC-health and progress dashboard. Serves http://127.0.0.1:8765 and refreshes every 3 seconds.

    python tools/dashboard.py [--progress progress.json] [--watch D:/physgen_gen] [--port 8765]

Reads GPU numbers from nvidia-smi and the rest from psutil. Nothing is sent anywhere: the server listens on 127.0.0.1 only.
--progress is a JSON list of {"task": str, "state": "done"|"running"|"todo"|"blocked", "note": str}.
--logs is a folder of job logs (default tools/logs): the newest one written in the last 3 minutes is shown as the running job.
--watch is a folder whose *.incomplete files (a running download) and total size are shown.
"""
import argparse
import ctypes
import glob
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import psutil

p = argparse.ArgumentParser()
p.add_argument("--progress", default=None)
p.add_argument("--watch", default=None)
p.add_argument("--port", type=int, default=8765)
p.add_argument("--logs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"))
a = p.parse_args()
HIST = []
PROCS = {}  # pid -> psutil.Process kept between refreshes, so cpu_percent has a previous sample
LAST = dict(t=time.time(), disk=psutil.disk_io_counters(), net=psutil.net_io_counters())
THROTTLE = {1: "idle", 2: "app clocks", 4: "software power cap", 8: "hardware slowdown", 16: "hardware power brake", 32: "software thermal", 64: "hardware thermal"}


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                ("ae", ctypes.c_ulonglong)]


def commit():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return dict(total_gb=m.tpf / 2**30, free_gb=m.apf / 2**30)


def gpu():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,clocks_throttle_reasons.active,fan.speed,pcie.link.gen.current,pcie.link.width.current,power.limit",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
        return dict(name=o[0], temp=float(o[1]), util=float(o[2]), mem_used=float(o[3]) / 1024, mem_total=float(o[4]) / 1024,
                    power=float(o[5]), clock=float(o[6]),
                    throttle=[v for k, v in THROTTLE.items() if int(o[7], 16) & k and k not in (1, 2)], fan=o[8], pcie=f"gen {o[9]} x{o[10]}", power_limit=o[11])
    except Exception as e:
        return dict(error=str(e))


def job():
    """The newest job log written in the last 3 minutes: progress from '[i/total]' lines, the guard's last line, stage lines."""
    logs = [f for f in glob.glob(os.path.join(a.logs, "*.log")) if time.time() - os.path.getmtime(f) < 180]
    if not logs:
        return None
    f = max(logs, key=os.path.getmtime)
    with open(f, encoding="utf-8", errors="replace") as fh:
        fh.seek(max(0, os.path.getsize(f) - 6000))
        tail = fh.read()
    prog = re.findall(r"\[(\d+)/(\d+)\]", tail)
    guard = [l for l in tail.splitlines() if l.startswith("[guard]")]
    stage = [l for l in tail.splitlines() if re.match(r"^(prompt \d+|text_encoder|encode_prompts|transformer_vae|GPU memory)", l)]
    d = dict(name=os.path.basename(f), age=int(time.time() - os.path.getmtime(f)), guard=guard[-1] if guard else "", stage=stage[-3:])
    if prog:
        d["done"], d["total"] = int(prog[-1][0]), int(prog[-1][1])
    return d


def state():
    vm = psutil.virtual_memory()
    d = dict(time=time.strftime("%H:%M:%S"), gpu=gpu(), cpu=psutil.cpu_percent(), ram=dict(used=vm.used / 2**30, total=vm.total / 2**30, pct=vm.percent),
             commit=commit(), disks={}, procs=[])
    for l in "CDEF":
        try:
            u = psutil.disk_usage(l + ":\\")
            d["disks"][l] = dict(free=u.free / 2**30, total=u.total / 2**30)
        except Exception:
            pass
    agg = {}
    live = set()
    for pid in psutil.pids():
        try:
            pr = PROCS.get(pid) or PROCS.setdefault(pid, psutil.Process(pid))
            name = pr.name()
            if name == "System Idle Process":
                continue
            mi, cpu = pr.memory_info(), pr.cpu_percent(None) / (psutil.cpu_count() or 1)
        except (psutil.Error, OSError):
            PROCS.pop(pid, None)
            continue
        live.add(pid)
        e = agg.setdefault(name, dict(name=name, n=0, mb=0.0, cpu=0.0))
        e["n"] += 1
        e["mb"] += mi.rss / 2**20
        e["cpu"] += cpu
    for pid in set(PROCS) - live:
        PROCS.pop(pid, None)
    d["procs"] = sorted(agg.values(), key=lambda x: -x["mb"])[:8]
    d["cpu_top"] = sorted(agg.values(), key=lambda x: -x["cpu"])[:3]
    d["cores"] = psutil.cpu_percent(percpu=True)
    now, dio, nio = time.time(), psutil.disk_io_counters(), psutil.net_io_counters()
    dt = max(now - LAST["t"], 0.1)
    d["io"] = dict(read=(dio.read_bytes - LAST["disk"].read_bytes) / dt / 2**20, write=(dio.write_bytes - LAST["disk"].write_bytes) / dt / 2**20,
                   down=(nio.bytes_recv - LAST["net"].bytes_recv) / dt / 2**20, up=(nio.bytes_sent - LAST["net"].bytes_sent) / dt / 2**20)
    LAST.update(t=now, disk=dio, net=nio)
    d["uptime_h"] = (time.time() - psutil.boot_time()) / 3600
    d["job"] = job()
    if a.watch and os.path.isdir(a.watch):
        inc, total = [], 0
        for r, _, fs in os.walk(a.watch):
            for f in fs:
                s = os.path.getsize(os.path.join(r, f))
                total += s
                if f.endswith(".incomplete"):
                    inc.append(dict(file=f[:18], gb=s / 2**30))
        d["watch"] = dict(folder=a.watch, total_gb=total / 2**30, incomplete=inc)
    if a.progress and os.path.exists(a.progress):
        d["progress"] = json.load(open(a.progress, encoding="utf-8"))
    if "temp" in d["gpu"]:
        HIST.append(d["gpu"]["temp"])
        del HIST[:-60]
    d["hist"] = HIST
    return d


PAGE = """<!doctype html><meta charset=utf-8><title>PC health</title><style>
body{font:14px system-ui;background:#0f1419;color:#e6e6e6;margin:0;padding:20px}h1{font-size:18px;margin:0 0 14px}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}.c{background:#1a212b;border-radius:10px;padding:14px}
.c h2{font-size:12px;color:#8a97a6;margin:0 0 8px;font-weight:600;text-transform:uppercase;letter-spacing:.05em}
.big{font-size:30px;font-weight:600}.bar{height:8px;background:#2b3542;border-radius:4px;margin-top:8px;overflow:hidden}.bar i{display:block;height:100%}
.ok{color:#4cc38a}.warn{color:#f0b429}.bad{color:#ff6b6b}.sm{color:#8a97a6;font-size:12px;margin-top:6px}
table{width:100%;border-collapse:collapse}td{padding:3px 0}.s{font-size:11px;padding:1px 8px;border-radius:9px}
.done{background:#173b2b;color:#4cc38a}.running{background:#3b3217;color:#f0b429}.todo{background:#2b3542;color:#8a97a6}.blocked{background:#3b1c1c;color:#ff6b6b}
svg{width:100%;height:60px}</style><h1>PC health &amp; progress <span id=t class=sm></span></h1><div class=g id=g></div>
<script>
const col=(v,w,b)=>v>=b?'bad':v>=w?'warn':'ok',cv=c=>c=='ok'?'#4cc38a':c=='warn'?'#f0b429':'#ff6b6b';
const card=(h,v,pct,c,sub)=>`<div class=c><h2>${h}</h2><div class="big ${c}">${v}</div><div class=bar><i style="width:${Math.min(pct,100)}%;background:${cv(c)}"></i></div><div class=sm>${sub||''}</div></div>`;
async function f(){const d=await (await fetch('/api')).json(),g=d.gpu;let h='';
if(g.temp!==undefined){const c=col(g.temp,65,70);h+=card('GPU temperature',g.temp+' °C',g.temp,c,`limit 70 °C &middot; ${g.name} &middot; ${g.power.toFixed(0)} W &middot; ${g.clock.toFixed(0)} MHz`);
h+=card('GPU memory',g.mem_used.toFixed(1)+' / '+g.mem_total.toFixed(1)+' GB',g.mem_used/g.mem_total*100,col(g.mem_used,6,7),'job cap 7 GB');
h+=card('GPU load',g.util+' %',g.util,'ok',`fan ${g.fan} % &middot; PCIe ${g.pcie} &middot; power limit ${g.power_limit} W<br>throttle: ${g.throttle.length?g.throttle.join(', '):'none'}`);
const hs=d.hist,pts=hs.map((v,i)=>`${i*(300/59)},${60-(v-30)/50*60}`).join(' ');
h+=`<div class=c><h2>GPU temperature, last 3 min</h2><svg viewBox="0 0 300 60" preserveAspectRatio=none><line x1=0 x2=300 y1=${60-40/50*60} y2=${60-40/50*60} stroke="#ff6b6b" stroke-dasharray=3 /><polyline fill=none stroke="#4cc38a" stroke-width=2 points="${pts}"/></svg><div class=sm>red line = 70 °C pause limit</div></div>`}
h+=card('System RAM',d.ram.used.toFixed(1)+' / '+d.ram.total.toFixed(1)+' GB',d.ram.pct,col(d.ram.pct,80,88),'guard pauses at 88 %');
const cm=d.commit,cu=(1-cm.free_gb/cm.total_gb)*100;
h+=card('Memory commit (RAM + page file)',cm.free_gb.toFixed(1)+' GB free',cu,col(cu,75,90),'model loading fails below about 3 GB free');
h+=card('CPU',d.cpu+' %',d.cpu,col(d.cpu,80,95),'busiest: '+d.cpu_top.map(x=>x.name+' '+x.cpu.toFixed(0)+'%').join(', ')+' &middot; up '+d.uptime_h.toFixed(1)+' h');
h+=`<div class=c><h2>CPU cores</h2><svg viewBox="0 0 ${d.cores.length*14} 50" preserveAspectRatio=none style="height:50px">`+d.cores.map((v,i)=>`<rect x=${i*14+1} y=${50-v/2} width=12 height=${v/2} fill="${cv(col(v,80,95))}"/>`).join('')+`</svg><div class=sm>${d.cores.length} logical cores</div></div>`;
h+=`<div class=c><h2>Disk and network (MB/s)</h2><table><tr><td>disk read</td><td>${d.io.read.toFixed(1)}</td></tr><tr><td>disk write</td><td>${d.io.write.toFixed(1)}</td></tr><tr><td>download</td><td>${d.io.down.toFixed(2)}</td></tr><tr><td>upload</td><td>${d.io.up.toFixed(2)}</td></tr></table></div>`;
h+=`<div class=c><h2>Disk free</h2><table>`+Object.entries(d.disks).map(([k,v])=>`<tr><td>${k}:</td><td class="${v.free<10?'bad':v.free<30?'warn':'ok'}">${v.free.toFixed(0)} GB free</td><td class=sm>of ${v.total.toFixed(0)}</td></tr>`).join('')+`</table></div>`;
h+=`<div class=c><h2>Biggest programs by RAM</h2><table>`+d.procs.map(p=>`<tr><td>${p.name} <span class=sm>x${p.n}</span></td><td class=sm>${p.mb.toFixed(0)} MB</td><td class=sm>${p.cpu.toFixed(0)}% CPU</td></tr>`).join('')+`</table></div>`;
if(d.job){const j=d.job,pc=j.total?j.done/j.total*100:0;h+=`<div class=c style="grid-column:1/-1"><h2>Running job: ${j.name} (log updated ${j.age} s ago)</h2>${j.total?`<div class=big>${j.done} / ${j.total} <span class=sm>${pc.toFixed(0)} %</span></div><div class=bar><i style="width:${pc}%;background:#4cc38a"></i></div>`:''}<div class=sm>${j.stage.join('<br>')}</div><div class=sm>${j.guard}</div></div>`}
if(d.watch){h+=`<div class=c><h2>Downloads (${d.watch.folder})</h2><div class=big>${d.watch.total_gb.toFixed(2)} GB</div><div class=sm>`+(d.watch.incomplete.length?d.watch.incomplete.map(i=>`downloading ${i.file}… ${i.gb.toFixed(2)} GB`).join('<br>'):'no download running')+`</div></div>`}
if(d.progress){const n=d.progress.filter(x=>x.state=='done').length;h+=`<div class=c style="grid-column:1/-1"><h2>Progress (${n} of ${d.progress.length} done)</h2><div class=bar><i style="width:${n/d.progress.length*100}%;background:#4cc38a"></i></div><table>`+d.progress.map(x=>`<tr><td><span class="s ${x.state}">${x.state}</span></td><td>${x.task}</td><td class=sm>${x.note||''}</td></tr>`).join('')+`</table></div>`}
document.getElementById('g').innerHTML=h;document.getElementById('t').textContent=d.time}
f();setInterval(f,3000)</script>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body, kind = (json.dumps(state()).encode(), "application/json") if self.path.startswith("/api") else (PAGE.encode(), "text/html; charset=utf-8")
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


psutil.cpu_percent()
print(f"dashboard on http://127.0.0.1:{a.port}", flush=True)
HTTPServer(("127.0.0.1", a.port), H).serve_forever()
