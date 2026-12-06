# Execution plan: domain generalisation on M2

**Date:** 5 December 2026 (proposal for the team)

**Goal of the domain generalisation work:** a lightweight detector of physics violations, trained on synthetic data
(optionally mixed with real video), that still works on video it has never seen, especially AI-generated video.
"Plan step" below refers to the steps of the domain generalisation plan: 0 scope, 1 LoRA, 2 "before" figures on real and
AI video, 3 augmentation, 4 real-video preparation, 5 real/synthetic mixing, 6 larger dataset, 7 final evaluation, 8 writing.

The data of plan step 6 now exists, so job 6 comes next and the rest of the plan runs on M2 instead of the pilot.

## 1. Where things stand

- **M2 is generated:** 29,476 clips and 20,581 pairs with 0 validation errors (revalidated 6 December, `tools/logs/job6_validate_m2.log`; the earlier 29,118 / 20,330 figures came from a 4 December run made before the last Blender scenes were added), including moving cameras and YCB objects.
- **Blender test set:** 195 of 200 scenes. Scene indices 89, 104, 123, 165 and 175 failed the V5 check ("frames differ
  before onset") even when retried alone (`tools/logs/job5.log`). Report this; do not rerun.
- **Missing code:** scoring ordinary video files, augmentation, training with real clips. The LoRA adapter option is
  written but not yet committed.

## 2. What to repeat

| Job | Repeat? | Why |
|---|---|---|
| 1, 3 | No | M2 replaces the pilot Blender set; the subtype balancing is done |
| 2 (fine-tuning) | **Yes, on M2** | Otherwise later gains could come just from having more data |
| 4, 5 (M2 data) | Only if the shortcut check fails | No record in the repository that `python -m physgen audit` was run on M2 |

## 3. Order of work

| Order | Work | Plan step | New code |
|---|---|---|---|
| 1 | Shortcut check and dataset card for M2, then job 6: features and frozen baselines, 3 seeds | 6 | Run script |
| 2 | Alongside 1: video scoring tool, WISA preparation, get Physion-Eval | 4 | Yes |
| 3 | Short LoRA trial, then LoRA and 4-block fine-tuning on M2 | 1 | Little |
| 4 | Score real and AI video with the unchanged models: the "before" figures | 2 | No |
| 5 | LoRA with augmentation | 3 | Yes |
| 6 | Mix in real clips | 5 | Yes |
| 7 | Final evaluation and writing | 7, 8 | Tables |

Agreeing the scope with the supervisor (plan step 0) comes before anything that trains on real video.

## 4. Changes to the domain generalisation plan

- **Prepare real clips earlier.** The "before" figures measure false alarms on real video, so the clips are needed then.
  Set the real test portion aside before anything trains on real data, and keep the source videos of Physion-Eval out of
  training.
- **Compare on a subset.** Four setups x 3 seeds is 12 runs: roughly 170 GPU-hours of training on full M2, roughly 50 on
  2,000 M2 training scenes. Both are estimates scaled from the pilot's 4.3 hours per run on a Kaggle T4. Use full M2 only
  for the final model and its "before" version.
- **LoRA may not train faster.** By default the adapters go on all 12 encoder blocks, so it may be slower than 4-block
  fine-tuning. The trial will show this; `--lora-blocks 4` is the fallback.
- **Keep Blender for testing only.** All M2 training clips use one rendering style. Adding Blender clips would cost days of
  rendering and lose the unseen-renderer test, so rely on augmentation and state the limitation.

## 5. Real video (WISA-80K)

The first video zip lists 636 videos; 138 are labelled rigid body motion, collision or elastic motion, and 114 of those are
annotated as having no camera movement. About 1,000 such clips would need around 9 zips (about 33 GB).

## 6. To confirm with the team and supervisor

- May real video be used in training?
- What is the thesis deadline? If it is close: keep scope, "before" figures, augmentation, the LoRA comparison, final
  evaluation and writing, and present real-data mixing as future work.
- Who runs job 6 and the M2 training, and how is M2 shared?
- Who annotates the team's own real and AI-generated test set?
