# A6b: augmentation, real and AI video (3 seeds each)

Scored with `python -m baseline score` (thresholds from synthetic validation, stored in each run.json; nothing tuned on these videos). Real = the 295 held-out WISA clips, all treated as violation-free; AI = 1,000 Physion-Eval clips (`tools/a4_prepare_eval.py`). Every run uses 2,000 training scenes, LoRA rank 8 on the last 4 blocks, 6 epochs.

| Run | Real false alarms | AI false alarms | AI detection | AI AUROC |
|---|---|---|---|---|
| lora8_last4_s0 | 0.393 | 0.496 | 0.606 | 0.570 |
| lora8_last4_s1 | 0.410 | 0.374 | 0.446 | 0.567 |
| lora8_last4_s2 | 0.434 | 0.446 | 0.582 | 0.584 |
| lora8_last4_aug_s0 | 0.427 | 0.396 | 0.478 | 0.558 |
| lora8_last4_aug_s1 | 0.342 | 0.252 | 0.362 | 0.569 |
| lora_aug_s2 | 0.322 | 0.286 | 0.388 | 0.581 |

Mean +- sample sd (n-1) over 3 seeds:

| Setup | Real false alarms | AI false alarms | AI detection | AI AUROC |
|---|---|---|---|---|
| LoRA last 4 (no augmentation) | 0.412 +- 0.020 | 0.439 +- 0.061 | 0.545 +- 0.086 | 0.574 +- 0.009 |
| LoRA last 4 + augmentation (strength 1.0) | 0.364 +- 0.056 | 0.311 +- 0.075 | 0.409 +- 0.061 | 0.570 +- 0.011 |

Difference (augmentation minus plain), and whether it is larger than the seed spread (sample sd (n-1) of either group):

| Figure | Difference | Larger than both sample sds (n-1)? |
|---|---|---|
| real_false_alarm | -0.049 | no |
| ai_false_alarm | -0.127 | yes |
| ai_detection | -0.135 | yes |
| ai_auroc | -0.004 | no |

AI AUROC by generator, mean over 3 seeds:

| Generator | plain | augmentation |
|---|---|---|
| Hailuo 2.3 | 0.601 | 0.607 |
| Kling 2.5 | 0.616 | 0.595 |
| Sora 2 | 0.521 | 0.500 |
| Veo 3.1 Fast | 0.633 | 0.634 |
| Wan 2.2 | 0.495 | 0.508 |

## Reading

- Real clean clips flagged: 0.412 without and 0.364 with augmentation (difference -0.049; not larger than the seed spread, sample sd (n-1)).
- AI AUROC: 0.574 without and 0.570 with augmentation (difference -0.004; not larger than the seed spread, sample sd (n-1)). AUROC does not depend on the threshold, so it is the fairer figure for detection.
- AI false alarms (-0.127) and AI detection (-0.135) move in the same direction, which is what a change of the effective threshold does; they do not show a better or worse detector on their own.
- Three seeds per setup and one training subset (2,000 scenes): the differences are indications, not proof.
- The augmented seeds 0 and 1 were trained on Kaggle (`results/kaggle_job9_*`), seed 2 locally (`results/m2_lora_aug_s2`); the plain runs were trained on Kaggle (`results/kaggle_job7_lora8_last4_s?`).
