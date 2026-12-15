# M4 audit: augmented LoRA, seed 1 (job 9)

Run folder: `m2_lora8_last4_aug_s1/`. Kaggle kernel `maidul619/physgen-job9-lora4-aug-s1`, submitted from `main` at 391fd65,
dataset `xdhrubo/purple-yak-teapot-x7q2` (`m2_subset.pack`), Tesla T4. Checked on 15 December 2026.

## Audit

| Check | Result |
|---|---|
| Log ends | `JOB7 lora8_last4 s1 TRAINING AND SCORING COMPLETE`, then `JOB7 FULL DONE`; no `PAUSED` |
| Command | `finetune --lora 8 --lora-blocks 4 --epochs 6 --max-train-scenes 2000 --seed 1 --max-minutes 540 --augment` |
| `run.json` | `"augment": true`, `"aug_strength": 1.0`, seed 1, LoRA 8 on 4 blocks, 6 epochs, fp16, 443,904 trainable parameters |
| Training time | 247 min (6 epochs of 37 min), peak GPU memory 1.7 GB |
| Files | `best.pt`, `ckpt.pt`, `metrics.json`, `metrics.md`, `run.json`, 7 prediction files: same set as the job 7 runs. Weights and predictions are not in git |
| Best epoch | 5, the highest validation 0.5 × AUROC + 0.5 × segment F1@0.5 (`baseline/train.py` `_val_metric`): epoch 5 0.593, epoch 4 0.590. Validation AUROC alone peaks at epoch 4 (0.775 vs 0.774) |
| AUROC | recomputed from the prediction files (violating = class ≠ 0 vs `score`): equal to `metrics.json` to 4 decimals on all 7 splits |
| Clips scored | val 1,692, test_id 1,699, ood_objects 972, ood_env 1,016, ood_scenario 877, ood_subtype 817, renderer 653; the same clip IDs as the 4-block seed 1 run (checked on val, test_id, test_renderer) |
| Weights | release `weights-m2_lora8_last4_aug_s1` (`best.pt` 8,952,624 bytes, SHA-256 `8ea3a459…e470a`; `run.json` `4b450521…46a54`) |

## Training curve (validation)

| Epoch | Loss | AUROC | Seg F1@0.5 | Mean tIoU |
|---|---|---|---|---|
| 0 | 1.040 | 0.612 | 0.178 | 0.334 |
| 1 | 0.810 | 0.720 | 0.304 | 0.404 |
| 2 | 0.689 | 0.751 | 0.338 | 0.433 |
| 3 | 0.615 | 0.755 | 0.379 | 0.465 |
| 4 | 0.557 | 0.775 | 0.404 | 0.464 |
| **5** | 0.522 | 0.774 | 0.412 | 0.461 |

## Comparison (provisional: augmented side has 2 seeds)

Same 2,000 training scenes, 6 epochs, all splits. Mean ± std over seeds (population std, as `baseline.aggregate` and
`m2_sub_comparison.md`; the LoRA and 4-block rows reproduce that file). Augmented rows: Aman's A6 (seed 2, local RTX 5060)
and this run (seed 1, Kaggle T4). Gourob's seed 0 (G5) is still missing; the three-seed table is G7
(`results/m2_aug_comparison.md`). A6's `--aug-strength` is not recorded (HANDOFF section 6); this run used 1.0.

**val**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.769 ± 0.003 | 0.779 ± 0.007 | 0.590 ± 0.005 | 0.481 ± 0.002 | 0.398 ± 0.015 | 6.9 ± 0.2 |
| 4-block (3) | 0.783 ± 0.002 | 0.790 ± 0.011 | 0.618 ± 0.005 | 0.482 ± 0.003 | 0.453 ± 0.017 | 6.8 ± 0.4 |
| LoRA last 4 + aug, seed 2 (A6) | 0.776 | 0.794 | 0.597 | 0.485 | 0.429 | 6.4 |
| LoRA last 4 + aug, seed 1 (M4) | 0.774 | 0.790 | 0.592 | 0.488 | 0.416 | 6.4 |
| LoRA last 4 + aug (2) | 0.775 ± 0.001 | 0.792 ± 0.002 | 0.594 ± 0.002 | 0.486 ± 0.001 | 0.423 ± 0.007 | 6.4 ± 0.0 |

**test_id**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.779 ± 0.002 | 0.796 ± 0.006 | 0.608 ± 0.009 | 0.479 ± 0.001 | 0.424 ± 0.018 | 6.5 ± 0.4 |
| 4-block (3) | 0.804 ± 0.002 | 0.802 ± 0.004 | 0.635 ± 0.008 | 0.483 ± 0.004 | 0.464 ± 0.004 | 6.2 ± 0.4 |
| LoRA last 4 + aug, seed 2 (A6) | 0.783 | 0.809 | 0.598 | 0.486 | 0.432 | 6.0 |
| LoRA last 4 + aug, seed 1 (M4) | 0.784 | 0.820 | 0.606 | 0.485 | 0.422 | 6.1 |
| LoRA last 4 + aug (2) | 0.784 ± 0.001 | 0.814 ± 0.005 | 0.602 ± 0.004 | 0.486 ± 0.001 | 0.427 ± 0.005 | 6.0 ± 0.0 |

**test_ood_env**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.786 ± 0.008 | 0.804 ± 0.014 | 0.619 ± 0.008 | 0.489 ± 0.005 | 0.435 ± 0.016 | 7.1 ± 0.4 |
| 4-block (3) | 0.803 ± 0.005 | 0.807 ± 0.008 | 0.634 ± 0.013 | 0.484 ± 0.001 | 0.442 ± 0.022 | 6.9 ± 0.4 |
| LoRA last 4 + aug, seed 2 (A6) | 0.797 | 0.797 | 0.597 | 0.493 | 0.433 | 6.6 |
| LoRA last 4 + aug, seed 1 (M4) | 0.791 | 0.823 | 0.612 | 0.489 | 0.423 | 6.7 |
| LoRA last 4 + aug (2) | 0.794 ± 0.003 | 0.810 ± 0.013 | 0.604 ± 0.007 | 0.491 ± 0.002 | 0.428 ± 0.005 | 6.7 ± 0.1 |

**test_ood_scenario**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.760 ± 0.007 | 0.754 ± 0.010 | 0.479 ± 0.002 | 0.503 ± 0.020 | 0.448 ± 0.010 | 7.4 ± 0.3 |
| 4-block (3) | 0.786 ± 0.006 | 0.783 ± 0.001 | 0.488 ± 0.009 | 0.479 ± 0.019 | 0.422 ± 0.017 | 7.9 ± 0.3 |
| LoRA last 4 + aug, seed 2 (A6) | 0.752 | 0.726 | 0.476 | 0.540 | 0.473 | 7.1 |
| LoRA last 4 + aug, seed 1 (M4) | 0.752 | 0.728 | 0.468 | 0.521 | 0.438 | 7.4 |
| LoRA last 4 + aug (2) | 0.752 ± 0.000 | 0.727 ± 0.001 | 0.472 ± 0.004 | 0.530 ± 0.009 | 0.455 ± 0.018 | 7.2 ± 0.1 |

**test_ood_objects**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.794 ± 0.002 | 0.780 ± 0.009 | 0.602 ± 0.007 | 0.454 ± 0.004 | 0.401 ± 0.012 | 6.9 ± 0.3 |
| 4-block (3) | 0.801 ± 0.008 | 0.793 ± 0.024 | 0.599 ± 0.019 | 0.453 ± 0.011 | 0.416 ± 0.011 | 7.0 ± 0.3 |
| LoRA last 4 + aug, seed 2 (A6) | 0.798 | 0.795 | 0.583 | 0.451 | 0.391 | 6.8 |
| LoRA last 4 + aug, seed 1 (M4) | 0.786 | 0.783 | 0.581 | 0.449 | 0.398 | 6.5 |
| LoRA last 4 + aug (2) | 0.792 ± 0.006 | 0.789 ± 0.006 | 0.582 ± 0.001 | 0.450 ± 0.001 | 0.395 ± 0.004 | 6.7 ± 0.1 |

**test_ood_subtype**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.681 ± 0.005 | 0.700 ± 0.026 | 0.377 ± 0.006 | 0.492 ± 0.015 | 0.309 ± 0.015 | 8.4 ± 0.3 |
| 4-block (3) | 0.683 ± 0.010 | 0.672 ± 0.015 | 0.388 ± 0.011 | 0.465 ± 0.035 | 0.340 ± 0.012 | 8.3 ± 0.1 |
| LoRA last 4 + aug, seed 2 (A6) | 0.694 | 0.691 | 0.356 | 0.470 | 0.286 | 8.4 |
| LoRA last 4 + aug, seed 1 (M4) | 0.703 | 0.712 | 0.370 | 0.492 | 0.290 | 8.1 |
| LoRA last 4 + aug (2) | 0.699 ± 0.005 | 0.701 ± 0.011 | 0.363 ± 0.007 | 0.481 ± 0.011 | 0.288 ± 0.002 | 8.2 ± 0.1 |

**test_renderer**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 | Onset MAE (frames) |
|---|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.741 ± 0.000 | 0.750 ± 0.008 | 0.567 ± 0.006 | 0.462 ± 0.004 | 0.378 ± 0.026 | 7.3 ± 0.4 |
| 4-block (3) | 0.754 ± 0.011 | 0.740 ± 0.019 | 0.586 ± 0.020 | 0.471 ± 0.006 | 0.407 ± 0.009 | 7.2 ± 0.3 |
| LoRA last 4 + aug, seed 2 (A6) | 0.761 | 0.769 | 0.572 | 0.457 | 0.389 | 6.8 |
| LoRA last 4 + aug, seed 1 (M4) | 0.765 | 0.762 | 0.576 | 0.472 | 0.395 | 6.6 |
| LoRA last 4 + aug (2) | 0.763 ± 0.002 | 0.765 ± 0.003 | 0.574 ± 0.002 | 0.465 ± 0.008 | 0.392 ± 0.003 | 6.7 ± 0.1 |

### Same seed, augmented minus not augmented

| split | AUROC s1 / s2 | Ranking acc s1 / s2 | 4-class F1 s1 / s2 | Mean tIoU s1 / s2 | Seg F1@0.5 s1 / s2 |
|---|---|---|---|---|---|
| val | +0.009 / +0.003 | +0.010 / +0.008 | +0.010 / +0.003 | +0.007 / +0.006 | +0.039 / +0.018 |
| test_id | +0.005 / +0.002 | +0.032 / +0.008 | +0.010 / -0.019 | +0.008 / +0.007 | +0.018 / -0.016 |
| test_ood_env | +0.011 / +0.000 | +0.032 / -0.027 | +0.004 / -0.025 | +0.006 / +0.004 | +0.009 / -0.020 |
| test_ood_scenario | -0.004 / -0.001 | -0.021 / -0.019 | -0.008 / -0.005 | -0.009 / +0.058 | +0.004 / +0.020 |
| test_ood_objects | -0.008 / +0.002 | +0.004 / +0.003 | -0.011 / -0.024 | -0.003 / +0.001 | +0.014 / -0.022 |
| test_ood_subtype | +0.026 / +0.006 | +0.015 / -0.043 | -0.003 / -0.016 | -0.007 / -0.002 | -0.002 / -0.023 |
| test_renderer | +0.023 / +0.020 | +0.000 / +0.024 | +0.012 / +0.010 | +0.016 / -0.009 | +0.054 / -0.014 |

## Reading

- Detection (AUROC) improves on `test_renderer` (Blender) in both seeds, +0.023 and +0.020, and on `test_ood_subtype`
  (+0.026 / +0.006). With augmentation LoRA reaches 0.763 on `test_renderer`, above the 4-block mean (0.754 ± 0.011).
- `val`, `test_id` and `test_ood_env` move up by 0.000 to 0.011. `test_ood_scenario` and `test_ood_objects` stay at or
  slightly below the plain LoRA mean. The 4-block model stays ahead on every split except `test_ood_subtype` and
  `test_renderer`.
- Localisation and class metrics do not move consistently. Segment F1@0.5 goes up for one seed and down for the other on
  most test splits. 4-class F1 is lower for both seeds on `test_ood_scenario`, `test_ood_objects` and `test_ood_subtype`.
  Onset error is 0.2 to 0.6 frames lower on every split.
- Two seeds per side are not enough for a claim (project rule: three seeds). Wait for G5 and G7.
