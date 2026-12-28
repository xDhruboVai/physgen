"""Job 10 (A8b), full run, seed 2. push.py --job job10_vlm_lora_s2.py"""
import os
import runpy

os.environ["JOB10_MODE"] = "full 2"
runpy.run_path("/kaggle/working/physgen/kaggle/job10_vlm_lora.py", run_name="__main__")
