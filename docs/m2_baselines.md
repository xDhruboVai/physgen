# M2 frozen baselines (job 6): results and caveats

Verified on 6 December 2026. Numbers: `results/m2_s8_summary.md` (mean ± std over seeds 0-2); per-run tables in
`results/m2_s8_head_s?/` (independent) and `results/m2_s8_pairwise_s?/` (pairwise loss). Frozen VideoMAE V2-Base,
window 16, stride 8, temporal head, 60 epochs, best epoch and thresholds chosen on `val`.

## Data checked before training

- Revalidated: 29,476 clips, 20,581 pairs, 0 errors (`tools/logs/job6_validate_m2.log`). Earlier figures (29,118 / 20,330) were
  from a validation run before the last Blender scenes were added.
- Feature index has 29,476 rows, equal to the manifest.
- `test_renderer` is Blender, 195 scenes (indices 89, 104, 123, 165, 175 failed V5 and are excluded; not rerun by decision).
- Shortcut probes (`datasets/m2/stats/probes.csv`): all binary probes at chance (0.500). Four-class probes are slightly above
  chance: motion energy 0.314 (chance 0.25), onset position 0.371 (chance 0.333). Motion differing between violation types is
  expected and not by itself a shortcut; no probe separates compliant from violating clips. Checked against the manifest: violating-clip onset (fraction of the 64 frames) averages 0.46 / 0.49 / 0.45 for classes 1 / 2 / 3, and
  duration averages 0.42 / 0.25 / 0.16. Class 3 is always a short "event" by construction, and class 2 mixes event, persistent and
  transient timing, so the weak onset and duration signals come from how each class is defined, not from a rendering artefact.
  They only help to tell violation classes apart, never compliant from violating clips (binary probes at 0.500).
- Limitation to state in the thesis: the hard compliant clips (fast, bouncy or heavy objects) planned in the
  [shortcut audit](supervisor/03_shortcut_audit.md#6-what-i-will-change-for-the-next-dataset-m2) were not added to M2. The
  compliant-versus-violating probes are at chance (0.500, `datasets/m2/stats/probes.csv`), but they are simple models.
- The six run folders first held only `model.pt` and `run.json`; `baseline evaluate` was run on 6 December to create the metrics.

## Headline numbers (AUROC / 4-class F1, three seeds)

| split | independent | pairwise |
|---|---|---|
| val | 0.739 / 0.569 | 0.747 / 0.570 |
| test_id | 0.744 / 0.570 | 0.757 / 0.581 |
| test_ood_env | 0.746 / 0.572 | 0.753 / 0.557 |
| test_ood_scenario | 0.737 / 0.435 | 0.699 / 0.436 |
| test_ood_objects | 0.769 / 0.558 | 0.755 / 0.563 |
| test_ood_subtype | 0.672 / 0.342 | 0.685 / 0.380 |
| test_renderer (Blender) | 0.727 / 0.549 | 0.739 / 0.552 |

## Reading

- In-distribution detection is moderate (AUROC about 0.74-0.76). Pairwise training improves ranking accuracy clearly
  (0.80-0.83 vs 0.72-0.77) but not AUROC much, and costs temporal localisation (mean tIoU, segment F1@0.5), as in the pilot.
- Unseen subtypes are the weakest case: AUROC 0.67-0.69, 4-class F1 0.34-0.38. Unseen scenarios lose 4-class F1 (about 0.43)
  while AUROC stays near 0.70-0.74; pairwise is worse there (0.699 vs 0.737).
- The unseen renderer costs little (AUROC 0.73-0.74 vs 0.74-0.76 in-distribution), so these frozen features do not collapse
  across the raster/Blender gap on synthetic video. This says nothing yet about real or AI-generated video.
- Versus the pilot (`results/pilot_s8_summary.md`): M2 is about equal in-distribution (pilot test_id 0.739 / 0.773) and higher on
  `test_ood_objects` (0.769 vs 0.662) and `test_ood_scenario` independent (0.737 vs 0.672). The splits are different clips,
  generated at a larger scale with new object sets and moving cameras, so this is a descriptive comparison, not a controlled one.

## Not covered

No score on real or AI-generated video yet (plan step 2), no fine-tuning or LoRA on M2 (plan step 1), no significance tests beyond
the seed standard deviations.
