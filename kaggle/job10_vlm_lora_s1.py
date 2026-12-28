"""Job 10 (A8b), full run, seed 1. push.py --job job10_vlm_lora_s1.py"""
import os
import runpy

os.environ["JOB10_MODE"] = "full 1"
runpy.run_path("/kaggle/working/physgen/kaggle/job10_vlm_lora.py", run_name="__main__")
