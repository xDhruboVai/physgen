# JOB 6 EXECUTION PLAN

## Summary

**Job 6** implements the first step of the domain generalisation execution plan (from docs/execution_plan.md):
1. Shortcut audit on M2
2. M2 dataset card
3. Train frozen baselines (M2 features + 6 heads with 3 seeds)

**Total time estimate:** 3-6 hours (mostly GPU feature export and head training)

## Script: `job6.py`

A Python script that orchestrates the entire job with:
- Checkpoint tracking (skips already-completed steps)
- Thermal guard integration (auto-pauses if CPU/GPU get hot)
- Resumable execution (can pause and resume from any step)
- Clear progress reporting

## Commands to Run

### 1. Review the plan (no execution):
```bash
python tools/job6.py
```

### 2. Dry-run (show commands without executing):
```bash
python tools/job6.py --dry-run
```

### 3. Execute with thermal guard (RECOMMENDED):
```bash
python tools/job6.py --go
```

### 4. Resume from a specific step (if paused):
```bash
python tools/job6.py --go --start 4
```

### 5. Execute WITHOUT guard (dangerous on shared laptop):
```bash
python tools/job6.py --go --no-guard
```

## The 10 Steps

| Step | Task | Time | GPU | Checkpoint |
|------|------|------|-----|------------|
| 1 | Shortcut audit (validate M2) | 5-10 min | No | `datasets/m2/stats/probes.csv` |
| 2 | Dataset card (M2 metadata) | 2-3 min | No | `datasets/m2/README.md` |
| 3 | Export features (stride 8) | 1.5-2 h | Yes | `datasets/m2/features/OpenGVLab__VideoMAEv2-Base-w16-s8/` |
| 4 | Train head (independent, seed 0) | 15-30 min | Yes | `results/m2_s8_head_s0/` |
| 5 | Train head (independent, seed 1) | 15-30 min | Yes | `results/m2_s8_head_s1/` |
| 6 | Train head (independent, seed 2) | 15-30 min | Yes | `results/m2_s8_head_s2/` |
| 7 | Train head (pairwise, seed 0) | 15-30 min | Yes | `results/m2_s8_pairwise_s0/` |
| 8 | Train head (pairwise, seed 1) | 15-30 min | Yes | `results/m2_s8_pairwise_s1/` |
| 9 | Train head (pairwise, seed 2) | 15-30 min | Yes | `results/m2_s8_pairwise_s2/` |
| 10 | Aggregate results | 1 min | No | `results/m2_s8_summary.md` |

## Thermal Guard Settings

The script uses `tools/guarded.py` with these safe thresholds:
- **Pause at:** CPU 86°C / GPU 83°C
- **Resume at:** CPU 78°C / GPU 74°C
- **Hard limit:** 88°C (emergency stop)

The guard will automatically:
- Suspend all processes when temps are reached
- Resume automatically when cool
- Write progress to `tools/.guard.json` (visible in dashboard)
- Exit code 3 means paused → rerun the same command to continue

## Expected Output

After completion:
- `results/m2_s8_head_s0/`, `m2_s8_head_s1/`, `m2_s8_head_s2/` (independent heads)
- `results/m2_s8_pairwise_s0/`, `m2_s8_pairwise_s1/`, `m2_s8_pairwise_s2/` (pairwise heads)
- `results/m2_s8_summary.md` (aggregate metrics: mean ± std over 3 seeds)
- Each run folder contains:
  - `metrics.md` (detailed per-split results)
  - `run.json` (hyperparameters, training time, peak memory)
  - `model.pt` (trained head checkpoint)

## Monitoring

**While running:**
1. Keep the dashboard open: http://127.0.0.1:8765
2. Watch the thermal graph and job progress
3. If paused by guard, it will resume automatically when cool

**Expected temps during feature export & training:**
- CPU: 70-80°C (expected, within safe range)
- GPU: 70-77°C (expected, within safe range)
- Pause threshold: 86°C CPU / 83°C GPU (plenty of headroom)

## Next Steps After Job 6 Complete

1. Review `results/m2_s8_summary.md` for frozen baseline metrics
2. Update `results/README.md` with M2 results section
3. Proceed to domain generalisation work (see `docs/execution_plan.md` step 2):
   - Build video scoring tool
   - Prepare real video dataset (WISA-80K)
   - Score real/AI video with frozen models

---

## Safety Notes

✓ Checkpoints prevent re-running completed steps
✓ Thermal guard auto-pauses if laptop gets hot
✓ Resumable: `--go --start N` picks up where you left off
✓ All output goes to `results/` (not in git)
✓ Dashboard tracks progress in real-time

