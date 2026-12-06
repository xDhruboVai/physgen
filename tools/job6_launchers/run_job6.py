#!/usr/bin/env python3
"""Job 6 orchestrator: M2 features and baseline training"""
import subprocess
import os
import json
from pathlib import Path

root = Path(r"C:\Users\araf4\Desktop\Dhrubo\physgen")
dataset_m2 = root / "datasets" / "m2"
results = root / "results"
guarded_py = root / "tools" / "guarded.py"
progress_file = root / "tools" / "progress" / "job6.json"

os.chdir(root)

def update_progress(step, note=""):
    """Write progress to file for dashboard"""
    data = {"done": step, "note": note}
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_file, "w") as f:
        json.dump(data, f)

print("\n" + "=" * 40)
print("JOB 6 (FAST): M2 FEATURES & BASELINES")
print("=" * 40 + "\n")

# Thermal guard settings
# GPU naturally runs at 85-90°C during feature export
# Pause at 90°C (safe max), resume at 70°C (20°C gap prevents oscillation)
thermal_args = [
    "--cpu-pause", "82",
    "--gpu-pause", "90",
    "--cpu-resume", "70",    # Lower from 72 to 70 for more margin
    "--gpu-resume", "70",    # CHANGED from 80 to 70 (20°C gap to prevent oscillation)
    "--ram-pause", "90",
]

# Step 1-2: Already done
print("[DONE] Step 1-2: Audit and card already complete\n")
update_progress(2, "Audit and card complete")

# Step 3: Export features
print("Step 3: Export M2 features (stride 8)")
feature_dir = dataset_m2 / "features_s8"
if feature_dir.exists():
    print("  [DONE] Features already exported, skipping\n")
    update_progress(3, "Features already exported")
else:
    print("  Exporting features with thermal guard...")
    update_progress(2.5, "Exporting features...")
    cmd = [
        "python", str(guarded_py), "--name", "job6-step3",
        *thermal_args, "--",
        "python", "-m", "physgen", "export-features",
        "--root", str(dataset_m2), "--stride", "8", "--batch", "16"
    ]
    result = subprocess.run(cmd)
    if result.returncode == 3:
        print("  [PAUSED] Rerun to continue")
        update_progress(2.5, "Paused - rerun to continue")
        exit(3)
    elif result.returncode != 0:
        print("  [ERROR] Feature export failed")
        exit(1)
    print("  [OK] Features exported\n")
    update_progress(3, "Features exported")

# Step 4-9: Train heads
heads = [
    ("4", "head", "0", []),
    ("5", "head", "1", []),
    ("6", "head", "2", []),
    ("7", "pairwise", "0", ["--pairwise"]),
    ("8", "pairwise", "1", ["--pairwise"]),
    ("9", "pairwise", "2", ["--pairwise"]),
]

for idx, (step, htype, seed, extra_args) in enumerate(heads, start=1):
    outdir = results / f"m2_s8_{htype}_s{seed}"
    progress_step = 3 + idx
    
    print(f"Step {step}: Train {htype} head (seed {seed})")
    
    if outdir.exists():
        print("  [DONE] Already trained, skipping\n")
        update_progress(progress_step, f"{htype} seed {seed} already done")
        continue
    
    print("  Training with thermal guard...")
    update_progress(progress_step - 0.5, f"Training {htype} seed {seed}...")
    
    cmd = [
        "python", str(guarded_py), "--name", f"job6-step{step}",
        *thermal_args, "--",
        "python", "-m", "baseline", "train",
        "--root", str(dataset_m2),
        "--features", "OpenGVLab__VideoMAEv2-Base-w16-s8",
        "--out", str(outdir),
        "--seed", seed,
        *extra_args
    ]
    result = subprocess.run(cmd)
    
    if result.returncode == 3:
        print("  [PAUSED] Rerun to continue")
        update_progress(progress_step - 0.5, f"Paused - {htype} seed {seed}")
        exit(3)
    elif result.returncode != 0:
        print("  [ERROR] Training failed")
        exit(1)
    
    print("  [OK] Training complete\n")
    update_progress(progress_step, f"{htype} seed {seed} done")

# Step 10: Aggregate
print("Step 10: Aggregate results")
update_progress(9.5, "Aggregating...")
result = subprocess.run(["python", str(root / "aggregate_results.py")])
if result.returncode != 0:
    print("  [ERROR] Aggregation failed")
    exit(1)

print("\n" + "=" * 40)
print("JOB 6 COMPLETE!")
print("=" * 40 + "\n")

update_progress(10, "Complete!")

print("Results:")
for d in sorted(results.glob("m2_s8_*")):
    if d.is_dir():
        print(f"  {d.name}")
