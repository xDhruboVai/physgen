"""Hardware sensors for this laptop (Windows, no admin needed).

CPU temperature: ACPI thermal zone via the `Thermal Zone Information` performance counter (the hot zone, `_tz.thrm`;
measured to follow CPU load). GPU: nvidia-smi. CPU/RAM load and AC state: psutil.
"""
import subprocess
import threading
import time

import psutil

_PS_LOOP = (
    "while($true){ try { $s=(Get-Counter '\\Thermal Zone Information(*)\\Temperature' -ErrorAction Stop).CounterSamples;"
    " ($s | ForEach-Object { '{0}={1}' -f $_.InstanceName, $_.CookedValue }) -join ';' } catch { 'ERR' };"
    " Start-Sleep -Milliseconds 300 }"
)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Sensors:
    def __init__(self):
        self.lock = threading.Lock()
        self.cpu_temp = None
        self.gpu = {}
        self.cpu_pct = 0.0
        self.t_cpu = 0.0
        self.t_gpu = 0.0
        psutil.cpu_percent(None)
        for fn in (self._thermal_loop, self._gpu_loop, self._cpu_loop):
            threading.Thread(target=fn, daemon=True).start()

    def _thermal_loop(self):
        p = subprocess.Popen(["powershell", "-NoProfile", "-Command", _PS_LOOP], stdout=subprocess.PIPE, text=True,
                             creationflags=_NO_WINDOW)
        for line in p.stdout:
            temps = []
            for part in line.strip().split(";"):
                if "=" in part:
                    try:
                        temps.append(float(part.split("=")[1]) - 273.15)
                    except ValueError:
                        pass
            temps = [t for t in temps if t > 25]  # ignore constant dummy zone (19.85 C)
            if temps:
                with self.lock:
                    self.cpu_temp, self.t_cpu = max(temps), time.time()

    def _gpu_loop(self):
        q = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm"
        while True:
            try:
                o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW).stdout
                v = [float(x) if x.strip() not in ("", "[N/A]") else 0.0 for x in o.strip().split(",")]
                with self.lock:
                    self.gpu = dict(temp=v[0], util=v[1], mem_used=v[2], mem_total=v[3], power=v[4], clock=v[5])
                    self.t_gpu = time.time()
            except Exception:
                pass
            time.sleep(1.0)

    def _cpu_loop(self):
        while True:
            self.cpu_pct = psutil.cpu_percent(interval=1.0)

    def read(self):
        b = psutil.sensors_battery()
        now = time.time()
        with self.lock:
            return dict(
                t=now,
                cpu_temp=self.cpu_temp,
                gpu_temp=self.gpu.get("temp"),
                gpu_util=self.gpu.get("util"),
                gpu_mem_used=self.gpu.get("mem_used"),
                gpu_mem_total=self.gpu.get("mem_total"),
                gpu_power=self.gpu.get("power"),
                gpu_clock=self.gpu.get("clock"),
                cpu_util=self.cpu_pct,
                ram_pct=psutil.virtual_memory().percent,
                ac=None if b is None else bool(b.power_plugged),
                battery=None if b is None else b.percent,
                fresh=(now - self.t_cpu < 10) and (now - self.t_gpu < 10),
                gpu_fresh=now - self.t_gpu < 10,
            )
