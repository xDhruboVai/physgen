# Job 7: fine-tuning on M2 (plan step 1) — done (14 December 2026)

All runs are in. The 3-seed comparison and its reading are at the end of this file
([Final comparison](#final-comparison-3-seeds-2000-train-scenes-14-december-2026)); the full table is `results/m2_sub_comparison.md`.

Why: `docs/execution_plan.md` says job 2 must be repeated on M2, otherwise later gains could come only from having more data.
Compare on a subset: 2,000 train scenes (6,674 clips) instead of all 6,500, plus every val/test split.

## Size check (done, `kaggle/m2_pack.py pack --train-scenes 2000 --list`)

26 of 85 train shards, 95 shards in total, 22.5 GB before xz compression. Estimate for the pack: several GB, long to compress.
Expect `test_renderer` to need 39 shards because its clips are spread over many small runs.

## Steps (need a person: compression is heavy, the upload publishes data)

1. On this laptop, only when nobody needs it (shared machine, watch temperatures, `tools/guarded.py` limits CPU 75 C, GPU 83 C):
   `python kaggle/m2_pack.py pack --train-scenes 2000` writes `datasets/m2_subset.pack`.
2. Upload it as a **private** Kaggle dataset from the CLI-token account only (never a public link).
3. Kaggle notebook, GPU T4, as in `kaggle/archive/JOB2.md`, then
   `python kaggle/m2_pack.py unpack m2_subset.pack /tmp` and use `--root /tmp/m2`.
4. Short LoRA trial first (measures time per epoch and memory; default puts adapters on all 12 blocks, `--lora-blocks 4` is the fallback):
   `python -m baseline finetune --root /tmp/m2 --out /kaggle/working/m2_lora_smoke --lora 8 --epochs 1 --max-train-scenes 20`
5. Real runs, three seeds each, always with the same `--max-train-scenes 2000`:
   - LoRA: `--lora 8 --epochs 6 --max-minutes 540 --max-train-scenes 2000`
   - 4-block: `--unfreeze 4 --epochs 6 --max-minutes 540 --max-train-scenes 2000`
   Exit code 3 means paused: rerun the same line.
6. Compare with the frozen M2 baselines in `results/m2_s8_summary.md`, trained on all 6,500 scenes. For a fair comparison also
   train a frozen head on the same 2,000 scenes.

Estimates (from the pilot's 4.3 hours per run on a T4): about 50 GPU-hours for the four-setup comparison on the subset.

## Smoke run result (Kaggle T4, 6 December 2026, account gourobg, private dataset `gourobg/physgen-m2-subset`)

One epoch on 20 train scenes each (`results/kaggle_job7_smoke/`, log `physgen-job7.log`). AUROC about 0.5 is meaningless at this size.

| setup | train time (1 epoch, 20 scenes) | peak GPU memory | trainable parameters |
|---|---|---|---|
| LoRA rank 8, all 12 blocks | 0.7 min | 2.5 GB | 1.33 M |
| LoRA rank 8, last 4 blocks | 0.4 min | 1.6 GB | 0.44 M |
| 4-block fine-tuning | 0.4 min | 2.0 GB | 28.3 M |

All-block LoRA is the slowest and heaviest, so the fallback `--lora-blocks 4` is the sensible LoRA setup. Scaled to 2,000 scenes
(x100) this is roughly 40-70 min of training per epoch, plus scoring. Each full run is one setup and seed per kernel
(`kaggle/job7_mode.txt` = `full <setup> <seed>`).

## First full run: LoRA rank 8 on the last 4 blocks, seed 0 (Kaggle T4, finished 7 December 2026)

2,000 train scenes, 6 epochs, one seed. Training took 37.5 min per epoch (3.75 h in total), peak GPU memory 1.7 GB. Validation AUROC rose
from 0.628 (epoch 0) to 0.769 (epoch 5) and was still rising slowly. Output: `results/kaggle_job7_lora8_last4_s0/` (checkpoints and
predictions are not committed). Comparison with the frozen independent head (all 6,500 scenes, mean of 3 seeds):
`results/kaggle_job7_lora8_last4_s0/comparison.md`.

| split | LoRA AUROC | frozen AUROC | LoRA 4-class F1 | frozen 4-class F1 |
|---|---|---|---|---|
| val | 0.769 | 0.739 | 0.593 | 0.569 |
| test_id | 0.776 | 0.744 | 0.612 | 0.570 |
| test_ood_objects | 0.791 | 0.769 | 0.608 | 0.558 |
| test_ood_env | 0.781 | 0.746 | 0.626 | 0.572 |
| test_ood_scenario | 0.770 | 0.737 | 0.480 | 0.435 |
| test_ood_subtype | 0.678 | 0.672 | 0.386 | 0.342 |
| test_renderer | 0.741 | 0.727 | 0.574 | 0.549 |

Caveats: one seed against a 3-seed mean (frozen seed spread is about 0.003-0.02 AUROC, so the gap of 0.02-0.03 is larger than that
but a single LoRA seed is not conclusive); segment F1@0.5 is about equal; the gain is smallest on unseen subtypes (0.678 vs 0.672),
so fine-tuning does not fix that case. The frozen head on the same 2,000 scenes is still missing for a like-for-like comparison. *(Superseded: see the final comparison below.)*

## Final comparison (3 seeds, 2,000 train scenes, 14 December 2026)

Every model saw the same 2,000 train scenes (`--max-train-scenes 2000`, the first 2,000 scene seeds) and was scored on all of
M2's val and test splits. Mean ± population std over seeds 0-2 (as `baseline.aggregate`). Full table with all metrics: `results/m2_sub_comparison.md`
(`python -m baseline.aggregate`, command at the end of this section).

| Run | Where | Folders |
|---|---|---|
| frozen heads, independent and pairwise (A2) | Aman, RTX 5060 | `results/m2sub_s8_{head,pairwise}_s{0,1,2}/` |
| LoRA rank 8, last 4 blocks | Kaggle T4, `gourobg` | `results/kaggle_job7_lora8_last4_s{0,1,2}/` |
| 4-block fine-tuning | Kaggle T4, `maidul619` | `results/kaggle_job7_unfreeze4_s{0,1,2}/` |
| LoRA last 4 + appearance augmentation, seed 2 only (A6) | Aman, RTX 5060 | `results/m2_lora_aug_s2/` |

AUROC (violation detection):

| split | frozen indep. | frozen pairwise | LoRA last 4 | 4-block | LoRA + aug (s2) | frozen, all 6,500 scenes |
|---|---|---|---|---|---|---|
| val | 0.683 ± 0.004 | 0.694 ± 0.006 | 0.769 ± 0.003 | **0.783 ± 0.002** | 0.776 | 0.739 ± 0.005 |
| test_id | 0.683 ± 0.002 | 0.702 ± 0.007 | 0.779 ± 0.002 | **0.804 ± 0.002** | 0.783 | 0.744 ± 0.003 |
| test_ood_objects | 0.710 ± 0.005 | 0.724 ± 0.005 | 0.794 ± 0.002 | **0.801 ± 0.008** | 0.798 | |
| test_ood_env | 0.677 ± 0.009 | 0.695 ± 0.003 | 0.786 ± 0.008 | **0.803 ± 0.005** | 0.797 | |
| test_ood_scenario | 0.677 ± 0.003 | 0.668 ± 0.016 | 0.760 ± 0.007 | **0.786 ± 0.006** | 0.752 | |
| test_ood_subtype | 0.632 ± 0.007 | 0.646 ± 0.005 | 0.681 ± 0.005 | 0.683 ± 0.010 | **0.694** | |
| test_renderer | 0.677 ± 0.005 | 0.675 ± 0.007 | 0.741 ± 0.000 | 0.754 ± 0.011 | **0.761** | |

4-class F1 on test_id: frozen 0.484 ± 0.016, LoRA 0.608 ± 0.009, 4-block 0.635 ± 0.008. Segment F1@0.5 on test_id: 0.299,
0.424, 0.464.

Cost on a Kaggle T4 (6 epochs): LoRA 219-254 min of training, 4-block 235-244 min; trainable parameters 0.44 M vs 28.3 M; peak GPU
memory 1.7 GB vs 2.0 GB (smoke run). LoRA is not faster here, only smaller.

### Reading

1. **Fine-tuning is worth it, and it is not just more data.** On the same 2,000 scenes, fine-tuning raises test_id AUROC from 0.683
   (frozen) to 0.779 (LoRA) and 0.804 (4-block). Both fine-tuned models trained on 2,000 scenes also beat the frozen head trained on
   all 6,500 scenes (0.744). The gap to the frozen head is more than ten times the seed spread on every split.
2. **4-block fine-tuning beats LoRA, by a small margin.** 0.025 AUROC on test_id and val, 0.026 on unseen scenarios, 0.007-0.017 on
   unseen objects, environments and the Blender renderer. Both cost about the same training time; LoRA's advantage is a 64x smaller
   set of trained weights.
3. **Unseen subtypes are not helped by the choice of fine-tuning.** LoRA and 4-block are equal there (0.681 vs 0.683), only about 0.05
   above the frozen head, and it stays the weakest split by far. The model learns the trained violation types, not a general notion
   of "physically wrong". This is a limitation to state in the thesis, and the case augmentation is least likely to fix.
4. **The renderer gap remains.** 4-block loses 0.050 AUROC from test_id (raster) to test_renderer (Blender), LoRA 0.038.
5. **Augmentation, one seed only.** Against LoRA seed 2 without augmentation (same seed, same scenes), the augmented run is equal on
   the synthetic raster splits (test_id 0.783 vs 0.781) and better on the Blender renderer (0.761 vs 0.741) and unseen subtypes
   (0.694 vs 0.688). The renderer gain fits what appearance augmentation should do, but one seed is not evidence: wait for job 9
   seeds 0 and 1 before claiming it.
6. **Pairwise loss:** for frozen heads it raises ranking accuracy (0.795 vs 0.699 on test_id) and AUROC slightly, and lowers temporal
   localisation (segment F1 0.226 vs 0.299), as on the pilot.

Reproduce the table:

```bash
python -m baseline.aggregate --out results/m2_sub_comparison.md "frozen independent=results/m2sub_s8_head_s?" "frozen pairwise=results/m2sub_s8_pairwise_s?" "LoRA last 4=results/kaggle_job7_lora8_last4_s?/m2_lora8_last4_s?" "4-block=results/kaggle_job7_unfreeze4_s?/m2_unfreeze4_s?" "LoRA last 4 + augmentation=results/m2_lora_aug_s?"
```

## Augmentation, 3 seeds (G7, 16 December 2026)

Table: `results/m2_aug_comparison.md` (it lists which run read which pack). Plain LoRA last 4, seeds 0-2, against the same
model trained with appearance augmentation (`--augment`, strength 1.0), seeds 0 (G5), 1 (M4) and 2 (A6). Same 2,000 scenes.
Mean ± population std over seeds (as `baseline.aggregate`); "within one std" below means the larger of the two groups' stds.
Changes are computed from the unrounded means.

| split | AUROC plain | AUROC aug | change | Seg F1@0.5 plain | Seg F1@0.5 aug |
|---|---|---|---|---|---|
| test_id | 0.779 ± 0.002 | 0.784 ± 0.001 | +0.005 | 0.424 ± 0.018 | 0.420 ± 0.010 |
| test_renderer | 0.741 ± 0.000 | 0.764 ± 0.002 | +0.022 | 0.378 ± 0.026 | 0.391 ± 0.003 |
| test_ood_subtype | 0.681 ± 0.005 | 0.698 ± 0.004 | +0.017 | 0.309 ± 0.015 | 0.295 ± 0.011 |
| test_ood_env | 0.786 ± 0.008 | 0.792 ± 0.004 | +0.006 | 0.435 ± 0.016 | 0.423 ± 0.008 |
| test_ood_objects | 0.794 ± 0.002 | 0.792 ± 0.005 | −0.002 | 0.401 ± 0.012 | 0.391 ± 0.006 |
| test_ood_scenario | 0.760 ± 0.007 | 0.758 ± 0.009 | −0.001 | 0.448 ± 0.010 | 0.452 ± 0.015 |

### Reading

1. **Augmentation helps on the Blender renderer.** AUROC 0.741 → 0.764 (+0.022), more than nine times the seed std of either
   group; every augmented seed (0.766, 0.765, 0.761) beats every plain seed (0.741-0.742). Ranking accuracy rises too (0.750 →
   0.782, std 0.023). This is the appearance shift augmentation targets. It closes about 45 % of LoRA's raster-to-Blender gap
   (0.037 → 0.020), not all of it.
2. **It also helps on unseen subtypes,** 0.681 → 0.698 (+0.017, about 3-4 std). Unexpected, since augmentation only changes
   appearance; a likely reading is that it stops the model leaning on look-based cues of the trained subtypes. It remains the
   weakest split.
3. **No cost on test_id.** AUROC 0.779 → 0.784 (+0.005, small but above one std); 4-class F1 0.608 → 0.604, within one std.
4. **Unseen environments, objects and scenarios: no clear AUROC change, some signs of a cost elsewhere.** All AUROC differences
   (+0.006, −0.002, −0.001) are within one std. 4-class F1 is lower on unseen objects (−0.014), environments (−0.012) and
   scenarios (−0.008), by 1.5 to 2.3 std, and ranking accuracy is lower on unseen scenarios (−0.019, 1.6 std). With 3 seeds
   these are not firm effects.
5. **Temporal localisation is unchanged.** Segment F1@0.5 differs by at most 0.014 on any split, inside one std everywhere. The
   drop seen for seed 0 alone (G5 audit) does not hold over three seeds.

In short: appearance augmentation is worth keeping. It buys a clear gain on the renderer shift and on unseen subtypes at no
cost on the training distribution. It does not carry over to real and AI video (A6b, `results/a6b_aug_summary.md`, same six
runs): AI AUROC 0.574 ± 0.009 plain vs 0.570 ± 0.011 augmented, real clean clips flagged 0.412 vs 0.364, both within the seed
spread (A6b's ± is the sample sd, n-1, so do not compare it directly with the population std above). The synthetic renderer gap it closes is not the gap to real or generated video.
