"""Job 7 on a second Kaggle account: 4-block fine-tuning, seed 0 (the comparison for the LoRA run in job7_mode.txt)."""
import os
import runpy

os.environ["JOB7_MODE"] = "full unfreeze4 0"
runpy.run_path("/kaggle/working/physgen/kaggle/job7.py", run_name="__main__")
