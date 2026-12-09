"""Job 7 on Gourob's account: LoRA on the last 4 blocks, seed 2 (replicate for the 3-seed comparison)."""
import os
import runpy

os.environ["JOB7_MODE"] = "full lora8_last4 2"
runpy.run_path("/kaggle/working/physgen/kaggle/job7.py", run_name="__main__")
