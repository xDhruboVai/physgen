#!/usr/bin/env python

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = HERE
DATASETS = os.path.join(ROOT, "datasets", "m2")
RESULTS = os.path.join(ROOT, "results")
FEATURES_DIR = os.path.join(DATASETS, "features", "OpenGVLab__VideoMAEv2-Base-w16-s8")

STEPS = [
    {
        "id": 1,
        "title": "Shortcut audit on M2",
        "cmd": f"cd {ROOT} && python -m physgen audit --root {DATASETS}",
        "checkpoint": os.path.join(DATASETS, "stats", "probes.csv")
    },
    {
        "id": 2,
        "title": "M2 dataset card",
        "cmd": f"cd {ROOT} && python -m physgen card --root {DATASETS}",
        "checkpoint": os.path.join(DATASETS, "README.md")
    },
    {
        "id": 3,
        "title": "Export M2 features (stride 8)",
        "cmd": f"cd {ROOT} && python -m physgen export-features --root {DATASETS} --stride 8 --batch 16",
        "checkpoint": FEATURES_DIR
    },
    {
        "id": 4,
        "title": "Train frozen independent head (seed 0)",
        "cmd": f"cd {ROOT} && python -m baseline train --root {DATASETS} --seed 0 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out {os.path.join(RESULTS, 'm2_s8_head_s0')}",
        "checkpoint": os.path.join(RESULTS, "m2_s8_head_s0")
    },
    {
        "id": 5,
        "title": "Train frozen independent head (seed 1)",
        "cmd": f"cd {ROOT} && python -m baseline train --root {DATASETS} --seed 1 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out {os.path.join(RESULTS, 'm2_s8_head_s1')}",
        "checkpoint": os.path.join(RESULTS, "m2_s8_head_s1")
    },
    {
        "id": 6,
        "title": "Train frozen independent head (seed 2)",
        "cmd": f"cd {ROOT} && python -m baseline train --root {DATASETS} --seed 2 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out {os.path.join(RESULTS, 'm2_s8_head_s2')}",
        "checkpoint": os.path.join(RESULTS, "m2_s8_head_s2")
    },
    {
        "id": 7,
        "title": "Train frozen pairwise head (seed 0)",
        "cmd": f"cd {ROOT} && python -m baseline train --root {DATASETS} --seed 0 --pairwise --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out {os.path.join(RESULTS, 'm2_s8_pairwise_s0')}",
        "checkpoint": os.path.join(RESULTS, "m2_s8_pairwise_s0")
    },
    {
        "id": 8,
        "title": "Train frozen pairwise head (seed 1)",
        "cmd": f"cd {ROOT} && python -m baseline train --root {DATASETS} --seed 1 --pairwise --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out {os.path.join(RESULTS, 'm2_s8_pairwise_s1')}",
        "checkpoint": os.path.join(RESULTS, "m2_s8_pairwise_s1")
    },
    {
        "id": 9,
        "title": "Train frozen pairwise head (seed 2)",
        "cmd": f"cd {ROOT} && python -m baseline train --root {DATASETS} --seed 2 --pairwise --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out {os.path.join(RESULTS, 'm2_s8_pairwise_s2')}",
        "checkpoint": os.path.join(RESULTS, "m2_s8_pairwise_s2")
    },
    {
        "id": 10,
        "title": "Aggregate results (all runs)",
        "cmd": f"cd {ROOT} && python -m baseline.aggregate --out {os.path.join(RESULTS, 'm2_s8_summary.md')} 'M2 stride 8 independent=results/m2_s8_head_s?' 'M2 stride 8 pairwise=results/m2_s8_pairwise_s?'",
        "checkpoint": os.path.join(RESULTS, "m2_s8_summary.md")
    },
]

ESTIMATES = [
    "1. Audit: ~5-10 min (CPU, single-threaded)",
    "2. Card: ~2-3 min (from manifest)",
    "3. Features: ~1.5-2 h (GPU, all M2 clips)",
    "4-6. Independent heads: ~15-30 min each (3 seeds, GPU, training + eval)",
    "7-9. Pairwise heads: ~15-30 min each (3 seeds, GPU, training + eval)",
    "10. Aggregate: ~1 min (summarize results)",
    "",
    "TOTAL ESTIMATE: 3-6 h (mostly feature export and head training)",
]


def print_plan():
    """Display the job plan."""
    print("\n" + "=" * 80)
    print("JOB 6: M2 FEATURES, BASELINES, AND WRITE-UP")
    print("=" * 80)
    print()
    for step in STEPS:
        cmd_str = " ".join(step["cmd"])
        print(f"Step {step['id']}: {step['title']}")
        print(f"  $ {cmd_str}")
        print()
    
    print("TIME ESTIMATES:")
    for est in ESTIMATES:
        print(f"  {est}")
    print()
    print("=" * 80)
    print()


def checkpoint_exists(path):
    """Check if a checkpoint exists (file or directory)."""
    return os.path.exists(path)


def run_step(step, dry_run=False, use_guard=False):
    """Run a single step, optionally with thermal guard."""
    print(f"\n>>> Step {step['id']}: {step['title']}")
    print(f"    Checkpoint: {step['checkpoint']}")
    
    if checkpoint_exists(step['checkpoint']):
        print(f"    [OK] Already done (checkpoint exists)")
        return True
    
    cmd_str = step["cmd"]
    
    # Wrap with guarded.py if requested
    if use_guard:
        # Optimize CPU cores for long-running GPU tasks
        # Use 6 cores (half of 12) to leave headroom for system
        cores_to_use = 6 if step['id'] == 3 else 0  # Only limit cores for feature export (step 3)
        
        guard_cmd = ["python", os.path.join(TOOLS, "guarded.py"),
                     "--name", f"job6-step{step['id']}",
                     "--cpu-pause", "84", "--gpu-pause", "82",  # More aggressive pause
                     "--cpu-resume", "75", "--gpu-resume", "72",  # Tighter resume range
                     "--ram-pause", "85"]  # Pause if RAM hits 85%
        
        if cores_to_use > 0:
            guard_cmd.extend(["--cores", str(cores_to_use)])
        
        guard_cmd.append("--")
        cmd_str = " ".join(guard_cmd) + " " + cmd_str
    
    print(f"    $ {cmd_str}")
    
    if dry_run:
        return True
    
    # Run the command using shell=True for string commands
    try:
        result = subprocess.run(cmd_str, cwd=ROOT, shell=True, check=False)
        if result.returncode == 3:
            # Exit code 3 = paused by guard (resumed, rerun to continue)
            print(f"    [PAUSED] Paused by thermal guard. Rerun this job to continue.")
            return False
        elif result.returncode == 0:
            # Mark checkpoint by touching a file or creating a marker
            if step["checkpoint"].endswith(".md") or step["checkpoint"].endswith("m2"):
                # Card and features dirs will be created by the commands
                pass
            print(f"    [OK] Done")
            return True
        else:
            print(f"    [FAILED] Failed with exit code {result.returncode}")
            return False
    except Exception as e:
        print(f"    [ERROR] Error: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(
        description="Job 6: M2 features, baselines, write-up.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python job6.py                    # Show the plan\n"
               "  python job6.py --dry-run          # Show what would run\n"
               "  python job6.py --go               # Run with thermal guard\n"
               "  python job6.py --go --start 4     # Resume from step 4\n"
    )
    ap.add_argument("--dry-run", action="store_true", help="Show commands without running")
    ap.add_argument("--go", action="store_true", help="Run with thermal guard (default: show plan only)")
    ap.add_argument("--start", type=int, default=1, help="Start from step N (1-10)")
    ap.add_argument("--no-guard", action="store_true", help="Run without thermal guard (dangerous!)")
    args = ap.parse_args()
    
    print_plan()
    
    if not args.go:
        print("Review the plan above.")
        print("To run:  python job6.py --go")
        print()
        sys.exit(0)
    
    if args.start < 1 or args.start > len(STEPS):
        sys.exit(f"Invalid --start {args.start} (must be 1-{len(STEPS)})")
    
    print(f"Starting from step {args.start}...")
    if args.dry_run:
        print("(dry-run mode: commands shown but not executed)")
    if not args.no_guard:
        print("(thermal guard enabled: will pause if CPU/GPU get hot)")
    print()
    
    use_guard = args.go and not args.no_guard
    start_idx = args.start - 1
    
    for step in STEPS[start_idx:]:
        success = run_step(step, dry_run=args.dry_run, use_guard=use_guard)
        
        if args.dry_run:
            continue
        
        if not success:
            if step['id'] < len(STEPS):
                print(f"\nJob paused at step {step['id']}.")
                print(f"To resume: python job6.py --go --start {step['id']}")
            sys.exit(1)
        
        # Small delay between steps
        if step['id'] < len(STEPS):
            time.sleep(2)
    
    print("\n" + "=" * 80)
    print("[SUCCESS] JOB 6 COMPLETE")
    print("=" * 80)
    print()
    print("Next steps:")
    print("  1. Review results/m2_s8_summary.md")
    print("  2. Update results/README.md with M2 results")
    print("  3. Proceed with domain generalisation steps (see docs/execution_plan.md)")
    print()


if __name__ == "__main__":
    main()