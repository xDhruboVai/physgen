# Results

Text results of every run. Weights and prediction files are not in git (see [../docs/HANDOFF.md](../docs/HANDOFF.md), section 6).
Each run folder holds `metrics.json` and `metrics.md` (per split and per breakdown) and `run.json` (settings and chosen
thresholds). Summary tables are made with `python -m baseline.aggregate` (mean ± population std over seeds).

## Summary files

| File | Holds |
|---|---|
| `pilot_s8_summary.md` | M1 pilot, frozen encoder, stride 8 (3 seeds) and stride 16 (old PC), independent and pairwise heads. |
| `pilot_ft_summary.md` | M1 pilot: frozen vs fine-tuned (last 4 blocks) encoder, 3 seeds. |
| `m2_s8_summary.md` | M2, frozen encoder, stride 8, independent and pairwise heads, 3 seeds, full training set. |
| `m2sub_s8_summary.md` | M2, frozen heads trained on the same 2,000 scenes as the fine-tuning runs, 3 seeds. |
| `m2_sub_comparison.md` | Frozen vs LoRA vs 4-block fine-tuning, 2,000 scenes, 3 seeds, all splits and metrics. |
| `m2_aug_comparison.md` | LoRA last 4 with and without appearance augmentation, 3 seeds each (G7). |
| `m2_subset_pack_compare.md` | Check that the private and the public `m2_subset.pack` hold identical data (G7a). |
| `m2_aug_probes.csv` | Shortcut probes P1-P6 on original and augmented frames (A5). |
| `m2_aug_probes_check.csv` | Re-run of those probes by `tools/a5_aug_probes.py`, to check the committed values. |
| `a4_before_summary.md`, `a4_before.csv` | "Before" figures on real (WISA) and AI-generated (Physion-Eval) video (A4); the CSV has the same numbers. |
| `a6b_aug_summary.md`, `a6b_aug.csv` | Plain vs augmented LoRA runs scored on real and AI video (A6b); the CSV has the same numbers. |
| `a8a_vlm_zero_shot_summary.md` | Zero-shot VLM baseline (Qwen3-VL-2B) on synthetic subsets, real and AI video (A8a); runs in `vlm0_v1_*`, prompt choice in `vlm_tune_val_*`. |
| `a8b_vlm_lora_summary.md` | LoRA fine-tuned VLM, seed 0, two loss versions, on synthetic subsets (A8b); runs in `vlm_lora_s0/` and `vlm_lora_dec_s0/`. |
| `ltx_timing_5060.json` | Measured LTX-Video 2B generation time on the RTX 5060 (used in `docs/compute_plan.md`). |

## Run folders

| Folders | Holds |
|---|---|
| `pilot_head`, `pilot_head_pairwise` | M1 pilot, frozen encoder, stride 16, single run: independent and pairwise heads. |
| `pilot_s8_head_s*`, `pilot_s8_pairwise_s*` | M1 pilot, frozen encoder, stride 8, seeds 0-2. |
| `pilot_ft_u4`, `pilot_ft_u4_s1`, `pilot_ft_u4_s2` | M1 pilot, last 4 encoder blocks fine-tuned, seeds 0-2. |
| `m2_s8_head_s*`, `m2_s8_pairwise_s*` | M2, frozen encoder, stride 8, full training set, seeds 0-2. |
| `m2sub_s8_head_s*`, `m2sub_s8_pairwise_s*` | M2, frozen encoder, 2,000 training scenes, seeds 0-2. |
| `kaggle_job7_*` | Job 7 on Kaggle (2,000 scenes): LoRA last 4 (`lora8_last4_s*`), 4-block (`unfreeze4_s*`), and a smoke test. |
| `kaggle_job9_*` | Job 9 on Kaggle: LoRA last 4 with appearance augmentation, seeds 0 and 1. |
| `m2_lora_aug_s2` | Augmented LoRA last 4, seed 2, run locally (A6). |
| `score_real_*` | Scores of runs on the 295 held-out real WISA clips (`python -m baseline score`). |
| `score_ai_*` | Scores of runs on the sampled Physion-Eval AI-generated clips. |

## Pilot results (M1)

Dataset: `docs/pilot/dataset_card.md`. 1,900 train scenes (4,934 pairs), 200 val, 200 test_id,
150 per OOD split, 30 Blender scenes (`test_renderer`); free fall, ramp slide and billiards;
static camera; procedural primitives. Generated at commit 59bfd1e (Blender subset at 666f303,
same generator code). Validation: 10,290 clips, 0 errors (pre-onset frames byte-identical).

Model: frozen VideoMAE V2-Base (16-frame windows, stride 16, one feature per 2 frames) +
2-layer transformer head predicting {normal, c1, c2, c3} per time step. Thresholds tuned on val.
Full tables: `pilot_head/metrics.md` (cross-entropy only) and `pilot_head_pairwise/metrics.md`
(+ ranking loss: violating clip above its c0 partner).

### Main numbers (test_id)

| Metric | Independent | + pairwise loss |
|---|---|---|
| AUROC (c0 vs violating) | 0.698 | **0.751** |
| Pairwise ranking accuracy | 0.717 | **0.805** |
| 4-class macro F1 | 0.526 | **0.577** |
| Mean temporal IoU | **0.405** | 0.359 |
| Onset error (frames, localised clips) | **7.2** | 8.3 |
| Segment F1 @ IoU 0.3 / 0.5 / 0.7 | **0.475 / 0.379 / 0.168** | 0.468 / 0.291 / 0.142 |

### Generalisation (AUROC / segment F1@0.5, independent head)

| Split | AUROC | Seg F1@0.5 |
|---|---|---|
| test_id | 0.698 | 0.379 |
| test_ood_env (unseen textures, HDRIs) | 0.709 | 0.353 |
| test_ood_scenario (projectile into bin) | 0.687 | 0.360 |
| test_renderer (Blender Cycles) | 0.671 | 0.333 |
| test_ood_objects (unseen shape family) | 0.640 | 0.241 |
| test_ood_subtype (S1.5, S2.7 zero-shot) | 0.623 | 0.171 |

### Observations

- The task is learnable but far from solved with a frozen encoder: train AUROC 0.92-0.98 vs val
  0.72-0.74, and val stops improving around epoch 27-46. Fine-tuning the encoder (doc 10 ablation)
  does not fit on a 4 GB GPU.
- Difficulty follows the severity levels (test_id ranking accuracy, independent head): strong 0.83,
  clear 0.73, subtle 0.59.
- By class: causality (c3) and shadows (c1) are easier than mechanics (c2). Hardest subtypes: S2.2
  instantaneous kick (3-frame interval) and S2.6 mass inconsistency (class accuracy 0, as the design
  doc anticipated: masses are rarely observable before the collision).
- The pairwise loss helps detection and classification (+5 AUROC, +9 ranking) but blurs temporal
  boundaries (-9 points segment F1@0.5): a trade-off worth reporting in the ablation.
- OOD drops are largest for unseen objects and zero-shot subtypes. On the same 30 scenes rendered both
  ways there is no clear renderer gap (independent head AUROC 0.63 raster vs 0.67 Cycles; pairwise 0.70
  vs 0.68), but with 84 pairs the uncertainty is about plus or minus 0.1.
- Shortcut probes stay at chance for c0-vs-violating (`docs/pilot/probes.csv`). The 4-class motion
  probe (0.35 vs 0.25) stays above chance even within one scenario: violations add image change after the
  onset, which a crude statistic can pick up. See `docs/supervisor/03_shortcut_audit.md`.

### Pilot at the doc's stride 8 (new PC, 3 seeds)

Same dataset regenerated from the same seeds on the RTX machine (`validate`: 0 errors; clip counts match the
dataset card to within one clip per cell; shortcut probes unchanged, all at chance). Features at stride 8
(`export-features --stride 8`, 30 min for 10,176 clips), heads trained with seeds 0, 1, 2. Full tables per
split with standard deviations: `pilot_s8_summary.md`; per-run tables: `pilot_s8_head_s*/`, `pilot_s8_pairwise_s*/`.
The `test_renderer` (Blender) split was regenerated on Kaggle (`docs/archive/NEXT_STEPS.md` 6A). On it (3 seeds): AUROC 0.719 ± 0.018
(independent) / 0.727 ± 0.011 (pairwise), segment F1@0.5 0.375 ± 0.018 / 0.259 ± 0.032.

test_id, mean ± std over 3 seeds (stride 16 = the single-seed numbers above):

| Model | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| independent, stride 8 | 0.739 ± 0.014 | 0.762 ± 0.028 | 0.577 ± 0.014 | 0.423 ± 0.018 | 0.385 ± 0.018 |
| pairwise, stride 8 | 0.773 ± 0.008 | 0.834 ± 0.011 | 0.601 ± 0.005 | 0.375 ± 0.002 | 0.301 ± 0.014 |
| independent, stride 16 | 0.698 | 0.717 | 0.526 | 0.405 | 0.379 |
| pairwise, stride 16 | 0.751 | 0.805 | 0.577 | 0.359 | 0.291 |

Observations: stride 8 gives +4 AUROC for the independent head and +2 for the pairwise head over stride 16
(the stride-16 numbers are single runs, so the gain is only a rough guide), and the earlier conclusion holds: the pairwise loss improves detection and ranking (+3 AUROC, +7 ranking) and
costs localisation (-8 points segment F1@0.5). The OOD ordering is unchanged (objects and zero-shot subtypes
are hardest).

### Encoder fine-tuning ablation (JOB2)

Last 4 encoder blocks and the temporal head trained end to end, independent (cross-entropy) variant, 6 epochs,
seeds 0, 1, 2 (best epoch 3, 4, 4, counting from 0), Kaggle T4, 3.7 to 4.3 h of training per seed. Files:
`pilot_ft_u4*/`; all metrics with std: `pilot_ft_summary.md`. `test_renderer` was not in the data pack used, so it is
not scored.

| Split (AUROC / seg F1@0.5, mean of 3 seeds) | Frozen, stride 8 | Fine-tuned |
|---|---|---|
| test_id | 0.739 / 0.385 | **0.852 / 0.540** |
| test_ood_env | 0.727 / 0.402 | **0.811 / 0.516** |
| test_ood_scenario | 0.672 / 0.321 | **0.808 / 0.415** |
| test_ood_objects | 0.662 / 0.314 | **0.789 / 0.469** |
| test_ood_subtype | 0.636 / 0.236 | **0.688 / 0.340** |

Mechanics (c2) improved little: class accuracy on test_id 0.35 frozen, 0.38 fine-tuned. On the zero-shot subtypes the
fine-tuned AUROC (0.688) is close to the frozen pairwise model (0.676), whose ranking accuracy is higher (0.757 against
0.692).

### Reproduce

```bash
.venv/Scripts/python -m physgen generate --config configs/pilot.yaml --split train --num-scenes 1900 --out datasets/pilot
# ... val/test_id 200, OOD splits 150, test_renderer 30 with --renderer blender (see README)
.venv/Scripts/python -m physgen export-features --root datasets/pilot --stride 16 --batch 12
.venv/Scripts/python -m baseline train --root datasets/pilot --out results/pilot_head [--pairwise]
.venv/Scripts/python -m baseline evaluate --root datasets/pilot --run results/pilot_head
```
