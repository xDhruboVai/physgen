"""Job 10 (A8b), full run, seed 0. push.py --job job10_vlm_lora_s0.py"""
import os
import runpy

os.environ["JOB10_MODE"] = "full 0"
runpy.run_path("/kaggle/working/physgen/kaggle/job10_vlm_lora.py", run_name="__main__")
