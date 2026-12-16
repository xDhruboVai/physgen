# Augmentation comparison: LoRA last 4 with and without appearance augmentation (G7)

Three seeds each, same 2,000 training scenes, LoRA rank 8 on the last 4 encoder blocks, 6 epochs.
Mean ± population std over seeds (as `baseline.aggregate`).
Augmented runs use `--augment --aug-strength 1.0` (seed 2: the default, confirmed by Aman in the A5/A6 PR).

| run | folder | where it ran | data |
|---|---|---|---|
| plain s0 | `results/kaggle_job7_lora8_last4_s0` | Kaggle T4 | private `gourobg/physgen-m2-subset` |
| plain s1 | `results/kaggle_job7_lora8_last4_s1` | Kaggle T4 | private `gourobg/physgen-m2-subset` |
| plain s2 | `results/kaggle_job7_lora8_last4_s2` | Kaggle T4 | private `gourobg/physgen-m2-subset` |
| aug s0 (G5) | `results/kaggle_job9_lora8_last4_aug_s0` | Kaggle T4 | private `gourobg/physgen-m2-subset` |
| aug s1 (M4) | `results/kaggle_job9_lora8_last4_aug_s1` | Kaggle T4 | public `xdhrubo/purple-yak-teapot-x7q2` |
| aug s2 (A6) | `results/m2_lora_aug_s2` | RTX 5060 (Aman) | full M2, `m2_full_xz.pack` from public `xdhrubo/purple-yak-teapot-x7q2` (Aman, 16 December) |

The private and public `m2_subset.pack` hold identical data (`results/m2_subset_pack_compare.md`, G7a), so the Kaggle runs are
comparable. A6 read the full M2 set; `finetune --max-train-scenes 2000` keeps the first 2,000 train scene seeds in sorted order,
the same rule `kaggle/m2_pack.py` used to build the subset, and val and the test splits are complete in both (same clip counts:
test_id 1,699, ood_objects 972, ood_env 1,016, ood_scenario 877, ood_subtype 817, renderer 653). So all six runs trained on the
same 2,000 scenes and were scored on the same clips. A6's `run.json` does not record `max_train_scenes`; this rests on its
command line (A5/A6 PR) and the code.

Made with:

```bash
python -m baseline.aggregate --out results/m2_aug_comparison.md "LoRA last 4=results/kaggle_job7_lora8_last4_s?/m2_lora8_last4_s?" "LoRA last 4 + aug=results/kaggle_job9_lora8_last4_aug_s?/m2_lora8_last4_aug_s?" "LoRA last 4 + aug=results/m2_lora_aug_s2"
```

**val**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.769 ± 0.003 | 0.779 ± 0.007 | 0.590 ± 0.005 | 0.481 ± 0.002 | 0.398 ± 0.015 |
| LoRA last 4 + aug (3) | 0.774 ± 0.001 | 0.793 ± 0.002 | 0.593 ± 0.003 | 0.485 ± 0.003 | 0.409 ± 0.020 |

**test_id**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.779 ± 0.002 | 0.796 ± 0.006 | 0.608 ± 0.009 | 0.479 ± 0.001 | 0.424 ± 0.018 |
| LoRA last 4 + aug (3) | 0.784 ± 0.001 | 0.812 ± 0.006 | 0.604 ± 0.005 | 0.483 ± 0.004 | 0.420 ± 0.010 |

**test_ood_env**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.786 ± 0.008 | 0.804 ± 0.014 | 0.619 ± 0.008 | 0.489 ± 0.005 | 0.435 ± 0.016 |
| LoRA last 4 + aug (3) | 0.792 ± 0.004 | 0.809 ± 0.010 | 0.607 ± 0.007 | 0.489 ± 0.004 | 0.423 ± 0.008 |

**test_ood_scenario**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.760 ± 0.007 | 0.754 ± 0.010 | 0.479 ± 0.002 | 0.503 ± 0.020 | 0.448 ± 0.010 |
| LoRA last 4 + aug (3) | 0.758 ± 0.009 | 0.735 ± 0.012 | 0.472 ± 0.003 | 0.529 ± 0.008 | 0.452 ± 0.015 |

**test_ood_objects**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.794 ± 0.002 | 0.780 ± 0.009 | 0.602 ± 0.007 | 0.454 ± 0.004 | 0.401 ± 0.012 |
| LoRA last 4 + aug (3) | 0.792 ± 0.005 | 0.787 ± 0.005 | 0.588 ± 0.009 | 0.453 ± 0.004 | 0.391 ± 0.006 |

**test_ood_subtype**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.681 ± 0.005 | 0.700 ± 0.026 | 0.377 ± 0.006 | 0.492 ± 0.015 | 0.309 ± 0.015 |
| LoRA last 4 + aug (3) | 0.698 ± 0.004 | 0.698 ± 0.010 | 0.373 ± 0.015 | 0.490 ± 0.016 | 0.295 ± 0.011 |

**test_renderer**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| LoRA last 4 (3) | 0.741 ± 0.000 | 0.750 ± 0.008 | 0.567 ± 0.006 | 0.462 ± 0.004 | 0.378 ± 0.026 |
| LoRA last 4 + aug (3) | 0.764 ± 0.002 | 0.782 ± 0.023 | 0.582 ± 0.011 | 0.465 ± 0.006 | 0.391 ± 0.003 |

