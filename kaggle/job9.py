"""Job 9: job 7 (same data, same epochs) with appearance augmentation switched on. Seeds 0 and 1 run on Kaggle,
seed 2 locally. Usage: set JOB9_MODE="<setup> <seed>" (default "lora8_last4 0"), then run this file."""
import os
import runpy

setup, seed = (os.environ.get("JOB9_MODE") or "lora8_last4 0").split()
os.environ["JOB7_MODE"] = f"full {setup} {seed}"
os.environ["JOB7_AUG"] = "1"
runpy.run_path("/kaggle/working/physgen/kaggle/job7.py", run_name="__main__")
