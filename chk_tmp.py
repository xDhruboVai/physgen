import sys, time, psutil
sys.path.insert(0, "tools"); import monitor
time.sleep(4)
ps = monitor.job_procs()
print("held:", len(monitor.paused_procs()), "| statuses:", sorted({(p.name(), p.status()) for p in ps}), "| cpu %", psutil.cpu_percent(5))
