"""Job 9 (augmented): LoRA on the last 4 blocks, seed 0."""
import os
import runpy

os.environ["JOB9_MODE"] = "lora8_last4 0"
runpy.run_path("/kaggle/working/physgen/kaggle/job9.py", run_name="__main__")
