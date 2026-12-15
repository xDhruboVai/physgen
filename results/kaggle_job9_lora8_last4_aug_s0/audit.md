# G5 audit: augmented LoRA, seed 0 (job 9)

Run folder: `m2_lora8_last4_aug_s0/`.
- Kaggle kernel: `gourobg/physgen-job9-lora4-aug-s0`, Tesla T4.
- Dataset: `gourobg/physgen-m2-subset` (`m2_subset.pack`, see "Input data" below).
- Checked on 15 December 2026.

## Audit

| Check | Result |
|---|---|
| Log ends | `JOB7 lora8_last4 s0 TRAINING AND SCORING COMPLETE`, then `JOB7 FULL DONE`. Every step `rc=0`; no `PAUSED`, no Traceback |
| Command | `finetune --lora 8 --lora-blocks 4 --epochs 6 --max-train-scenes 2000 --seed 0 --max-minutes 540 --augment` |
| `run.json` | `"augment": true`, `"aug_strength": 1.0`, seed 0. These settings are identical to plain LoRA seed 0 (`results/kaggle_job7_lora8_last4_s0/m2_lora8_last4_s0/run.json`): features, LoRA 8 on 4 blocks, learning rates, 6 epochs, window 16, stride 8, 2 scenes per step, accum 2, fp16, 443,904 trainable parameters |
| Code | The training code is the same as for A6 (`results/m2_lora_aug_s2`). Since then the only code change is that `run.json` records `augment` / `aug_strength` |
| Training time | 263 min (6 epochs of about 39.5 min; plain seed 0: 254 min). Peak GPU memory 1.7 GB |
| Files | `best.pt`, `ckpt.pt`, `metrics.json`, `metrics.md`, `run.json`, and 7 prediction files: the same set as the job 7 runs. Weights and predictions are not in git |
| Best epoch | 5. It has the highest validation 0.5 × AUROC + 0.5 × segment F1@0.5, recomputed from `run.json` `history`: epoch 5 0.575, epoch 4 0.574 |
| AUROC | Recomputed from the prediction files (violating = class ≠ 0 vs `score`). It equals `metrics.json` to 4 decimals on all 7 splits, and `metrics.md` shows the same values |
| Clips scored | val 1,692, test_id 1,699, ood_objects 972, ood_env 1,016, ood_scenario 877, ood_subtype 817, renderer 653. On every split the clip IDs are identical to plain LoRA seed 2 |
| Weights | Release `weights-m2_lora8_last4_aug_s0`: `best.pt` 8,952,624 bytes, SHA-256 `0ecfc228…b8b4b2ce`; `run.json` 1,549 bytes, `2dfdefbc…dc0069b0`. GitHub's SHA-256 equals the local file's |

## Input data

The task file names the public dataset (`xdhrubo/purple-yak-teapot-x7q2`). This run used the private copy
`gourobg/physgen-m2-subset`, the same `m2_subset.pack` that plain LoRA seeds 0, 1 and 2 read (see their logs). The augmented
seed 0 and its unaugmented control therefore share the same input file. Earlier notebooks on the public dataset stayed
queued for more than 3 hours (G1/G2).

The two packs are not byte-identical. `kaggle datasets files` gives 3,535,698,361 bytes for the private pack and
3,535,700,545 for the public one; the public one was repacked on 13 December. Evidence that the content is the same:
- the same clip counts on all 7 splits
- 500 steps per epoch in runs on either pack (4-block seeds 1 and 2 used the public pack)
- M4, which ran on the public pack, has the same clip counts

Per-clip training-set hashes were not compared.

## Training curve (validation)

| Epoch | Loss | AUROC | Seg F1@0.5 |
|---|---|---|---|
| 0 | 1.040 | 0.619 | 0.191 |
| 1 | 0.821 | 0.728 | 0.261 |
| 2 | 0.702 | 0.738 | 0.315 |
| 3 | 0.625 | 0.762 | 0.356 |
| 4 | 0.560 | 0.772 | 0.376 |
| **5** | 0.525 | 0.773 | 0.377 |

## Same-seed comparison (AUROC / Seg F1@0.5)

Values are from each run's `metrics.json`. The plain seed 0 run is `results/kaggle_job7_lora8_last4_s0`.

| Split | aug s0 (this run) | plain LoRA s0 | difference |
|---|---|---|---|
| val | 0.773 / 0.382 | 0.769 / 0.407 | +0.004 / −0.025 |
| test_id | 0.785 / 0.408 | 0.776 / 0.421 | +0.009 / −0.013 |
| test_ood_objects | 0.792 / 0.384 | 0.791 / 0.408 | +0.001 / −0.024 |
| test_ood_env | 0.787 / 0.414 | 0.781 / 0.438 | +0.006 / −0.024 |
| test_ood_scenario | 0.771 / 0.446 | 0.770 / 0.457 | +0.001 / −0.011 |
| test_ood_subtype | 0.697 / 0.310 | 0.678 / 0.328 | +0.019 / −0.018 |
| test_renderer | 0.766 / 0.389 | 0.741 / 0.389 | +0.025 / 0.000 |

For this seed, AUROC rises on every split and most on `test_renderer`, the appearance shift that augmentation targets.
Segment F1@0.5 falls on 6 of 7 splits.

The provisional three-seed check, built with the G7 version of `baseline.aggregate` from this run, M4 (PR #4) and A6, does
not confirm the drop in segment F1. The augmented mean is within the seed spread of plain LoRA, and the difference goes both
ways: renderer 0.378 → 0.391, ood_subtype 0.309 → 0.295, test_id 0.424 → 0.420. It does confirm two AUROC gains:

| Split | plain, 3 seeds | augmented, 3 seeds |
|---|---|---|
| test_renderer | 0.741 ± 0.000 | 0.764 ± 0.002 |
| test_ood_subtype | 0.681 ± 0.005 | 0.698 ± 0.004 |

The final table is G7 (`results/m2_aug_comparison.md`), after M4 is merged and A6's `--aug-strength` is confirmed.
