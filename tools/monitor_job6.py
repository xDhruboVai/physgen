#!/usr/bin/env python3
"""Monitor Job 6 progress and update dashboard in real-time"""
import json
import time
from pathlib import Path

root = Path(r"C:\Users\araf4\Desktop\Dhrubo\physgen")
progress_file = root / "tools" / "progress" / "job6.json"
results = root / "results"
dataset_m2 = root / "datasets" / "m2"

def get_current_progress():
    """Estimate current step based on completed outputs"""
    # Steps 1-2: Already complete (audit + card)
    
    # Step 3: Feature export - check if output directory exists
    features_dir = dataset_m2 / "features_s8"
    
    if not features_dir.exists():
        # Still exporting features
        # Estimate based on directory activity - look for checkpoint files
        feature_progress = 2.5  # Base estimate
        
        # Check if export created any intermediate files
        log_file = dataset_m2 / "features_s8_progress.log"
        if log_file.exists():
            try:
                with open(log_file) as f:
                    lines = f.readlines()
                    # Estimate progress from log
                    if len(lines) > 0:
                        feature_progress = 2.6
            except:
                pass
        
        return feature_progress, "Step 3: Exporting features (in progress)..."
    
    # Features exist! Move to training
    # Steps 4-9: Check for trained head outputs
    trained_heads = []
    
    # Check 3 independent heads
    for seed in range(3):
        head_dir = results / f"m2_s8_head_s{seed}"
        if head_dir.exists() and (head_dir / "model.pt").exists():
            trained_heads.append(f"head-{seed}")
    
    # Check 3 pairwise heads
    for seed in range(3):
        pair_dir = results / f"m2_s8_pairwise_s{seed}"
        if pair_dir.exists() and (pair_dir / "model.pt").exists():
            trained_heads.append(f"pair-{seed}")
    
    if len(trained_heads) == 0:
        # Features done, training hasn't started yet
        return 3.1, "Step 3: Complete · Starting training..."
    
    # Training in progress: map completed heads to step count
    # Step 4 = head-0, Step 5 = head-1, Step 6 = head-2
    # Step 7 = pair-0, Step 8 = pair-1, Step 9 = pair-2
    step_num = 3 + len(trained_heads)
    
    if len(trained_heads) == 6:
        # All training done
        return 9.5, "Steps 1-9: Complete · Aggregating results..."
    elif len(trained_heads) > 0:
        heads_str = ", ".join(sorted(trained_heads))
        return float(step_num), f"Training: {len(trained_heads)}/6 heads complete ({heads_str})"
    
    return 2.5, "Starting export..."

def update_progress():
    """Update progress file every 30 seconds"""
    while True:
        try:
            done, note = get_current_progress()
            # Cap at 9.9 so it doesn't show complete before job finishes
            done = min(done, 9.9)
            data = {"done": done, "note": note}
            with open(progress_file, "w") as f:
                json.dump(data, f)
            print(f"[{time.strftime('%H:%M:%S')}] Progress: {done:.1f}/8 - {note}")
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Error: {e}")
        
        time.sleep(30)  # Update every 30 seconds

if __name__ == "__main__":
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] Monitoring Job 6 progress (updates every 30s)")
    update_progress()
