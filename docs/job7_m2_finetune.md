# Job 7: fine-tuning on M2 (plan step 1) — in progress

Remaining runs and who does them: `docs/kaggle_work_split.md`.

Why: `docs/execution_plan.md` says job 2 must be repeated on M2, otherwise later gains could come only from having more data.
Compare on a subset: 2,000 train scenes (6,674 clips) instead of all 6,500, plus every val/test split.

## Size check (done, `kaggle/m2_pack.py pack --train-scenes 2000 --list`)

26 of 85 train shards, 95 shards in total, 22.5 GB before xz compression. Estimate for the pack: several GB, long to compress.
Expect `test_renderer` to need 39 shards because its clips are spread over many small runs.

## Steps (need a person: compression is heavy, the upload publishes data)

1. On this laptop, only when nobody needs it (shared machine, watch temperatures, `tools/guarded.py` limits CPU 75 C, GPU 83 C):
   `python kaggle/m2_pack.py pack --train-scenes 2000` writes `datasets/m2_subset.pack`.
2. Upload it as a **private** Kaggle dataset from the CLI-token account only (never a public link).
3. Kaggle notebook, GPU T4, as in `kaggle/JOB2.md`, then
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
so fine-tuning does not fix that case. The frozen head on the same 2,000 scenes is still missing for a like-for-like comparison.
