# A8b: LoRA fine-tuning of the VLM baseline, seed 0 (Qwen3-VL-2B-Instruct, 16 frames, prompt v1)

Code: `baseline/vlm_finetune.py` (`python -m baseline vlm-finetune`, Kaggle job `kaggle/job10_vlm_lora_s0.py`). Run folder:
`vlm_lora_s0` (29 December 2026). One seed. Zero-shot result: [a8a_vlm_zero_shot_summary.md](a8a_vlm_zero_shot_summary.md).

## Setup (from `vlm_lora_s0/run.json`)

LoRA rank 8, alpha 16, on the language model's attention and MLP layers (8,716,288 trainable parameters), vision tower frozen;
2,000 train scenes, 3 epochs, learning rate 1e-4, weight decay 0.01, 50 warm-up steps, 8 clips per optimiser step, fp16,
two GPUs, no augmentation. Training took 150 minutes, peak GPU memory 4.8 GB, 0 non-finite steps.

| Epoch (from 0) | Loss | Synthetic val AUROC | False alarms | Detection |
|---|---|---|---|---|
| before training | - | 0.501 | - | - |
| 0 (best, kept) | 0.275 | 0.529 | 0.80 | 0.77 |
| 1 | 0.244 | 0.511 | 1.00 | 1.00 |
| 2 | 0.237 | 0.522 | 0.44 | 0.52 |

## Synthetic test splits (fixed subsets, 25 clips per class)

Folders `vlm_lora_s0/eval/<split>/`. `test_id_zero_shot` is the same model without the adapter in the same precision (fp16),
on the same clips; they are also the A8a subset (A8a, in bfloat16, gave AUROC 0.545).

| Split | Clips (clean) | AUROC | False alarms | Detection |
|---|---|---|---|---|
| test_id, zero-shot | 100 (25) | 0.527 | 0.04 | 0.013 |
| test_id | 100 (25) | 0.515 | 0.64 | 0.88 |
| test_renderer | 100 (25) | 0.457 | 0.92 | 0.91 |
| test_ood_subtype | 100 (25) | 0.580 | 0.80 | 0.83 |
| test_ood_scenario | 75 (25) | 0.468 | 0.72 | 0.74 |
| test_ood_objects | 100 (25) | 0.560 | 0.84 | 0.91 |
| test_ood_env | 100 (25) | 0.559 | 0.84 | 0.83 |

The metric files hold no confidence intervals.

**Finding:** after training the model is at chance on physics violations. It now answers "violation" for most clips, violation-free
ones included, and its ranking score did not improve (test_id 0.527 without the adapter, 0.515 with it).

For comparison, VideoMAE on test_id (3 seeds, same 2,000 train scenes): LoRA on the last 4 blocks AUROC 0.779 ± 0.002, 4-block
fine-tuning 0.804 ± 0.002 ([m2_sub_comparison.md](m2_sub_comparison.md)). Those are on the full test_id split; the VLM figures
are on a 100-clip subset of it.

## Check of the training code (diagnostic, 28-29 December 2026, one T4 each)

Two small tasks in fp16 with the same training code. The diagnostic notebook is not committed.

- It learned to find a red square in clips it had not seen: AUROC 0.48 before training, 1.00 after 60 steps.
- It memorised 16 clips from different scenes: AUROC 0.48 before training, 1.00 by step 20.
- Logits in train mode and eval mode are identical; real frames and black frames give different logits; the LoRA matrices get
  gradients (at the first step all `lora_B` matrices; `lora_A` has none yet because `lora_B` starts at zero).

So the pipeline can learn from the pixels.

## Limits and next step

- One seed; 100 clips per split (75 for test_ood_scenario).
- Half of the training clips train the JSON answer, whose loss is a mean over its tokens, so it gives the yes/no decision little weight.
- Frozen vision tower, 16 frames, fp16.

Next: a second version of seed 0 with the loss weighted on the decision. The two versions are chosen between by best synthetic
val AUROC only (never on test, real or AI clips); then seeds 1 and 2 of the chosen version. Not yet done: scoring Physion-Eval
and WISA with the adapter. The adapter weights are not released yet.
