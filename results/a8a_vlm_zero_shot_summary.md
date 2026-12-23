# A8a: zero-shot VLM baseline (Qwen3-VL-2B-Instruct, 16 frames, prompt v1)

Code: `baseline/vlm.py` (`python -m baseline vlm-score`). Run on an RTX 5060 under `tools/guarded.py` (pause 70 C, 7 GB cap).
Score = logit(yes) - logit(no) of the first answer token; the flag, class and segment come from a JSON answer (greedy).
No threshold is trained: the flag is the model's own answer.

| Set | Folder | Clips | AUROC | False alarms | Detection |
|---|---|---|---|---|---|
| Synthetic val, prompt tuning only | `vlm_tune_val_v1`, `vlm_tune_val_v2` | 40 (10 per class) | v1 0.49, v2 0.49 | v1 0.00, v2 0.30 | v1 0.07, v2 0.60 |
| Synthetic test_id (fixed subset, seed 0, 25 per class) | `vlm0_v1_synth_test_id` | 100 | 0.545 | 0.08 | 0.013 |
| Real WISA held-out (all clean) | `vlm0_v1_real_wisa` | 295 | - | 0.000 | - |
| Physion-Eval (AI) | `vlm0_v1_ai_physion` | 1000 (500 clean) | 0.655 | 0.008 | 0.018 |

Physion-Eval per generator (AUROC): Veo 3.1 Fast 0.693, Wan 2.2 0.687, Kling 2.5 0.659, Hailuo 2.3 0.651, Sora 2 0.592.

Reading: the VLM's own flag almost never fires, so only the ranking score is informative. For the same reason 0 false alarms on real
video is not a strength: it answers "no violation" to almost everything. Class accuracy means nothing on Physion-Eval, whose labels only
say glitch or no glitch. It ranks AI-video
violations above clean clips (0.655, above the VideoMAE models' 0.56-0.58) but not the synthetic ones (0.49 on val, 0.545 on test_id).
Prompt v2 flags more clips but not more selectively (same AUROC), so v1 was kept; wording was tuned on 40 synthetic val clips only.
The subsets are listed in each folder's `subset.csv` (synthetic) or `scores.csv`. Physion-Eval AUROC, 95% bootstrap interval over clips: 0.621 to 0.688
(1,000 resamples of `scores.csv`, seed 0); no interval for the smaller synthetic subsets yet. Segment F1 and onset/offset error are near zero because the flag almost never fires.
