"""Job 7 on Maidul's account: 4-block fine-tuning, seed 1 (replicate for the 3-seed comparison)."""
import os
import runpy

os.environ["JOB7_MODE"] = "full unfreeze4 1"
runpy.run_path("/kaggle/working/physgen/kaggle/job7.py", run_name="__main__")
