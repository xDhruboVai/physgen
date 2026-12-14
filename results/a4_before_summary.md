# A4: "before" figures on real and AI video

Scored with `python -m baseline score`; thresholds come from synthetic validation (stored in each run.json), nothing is tuned on these videos. No video failed or was padded.

- **Real**: the 295 held-out WISA clips (`docs/a3/split.csv`, split == test), all treated as violation-free, so the only figure is the false-alarm rate (lower is better).
- **AI**: 1,000 Physion-Eval clips (100 glitchy + 100 clean per generator, seed 0, `tools/a4_prepare_eval.py`). Physion only says glitch or no glitch, so only detection figures are meaningful.

| Run | Real false alarms | AI false alarms | AI detection | AI AUROC |
|---|---|---|---|---|
| head_s0 | 0.349 | 0.434 | 0.498 | 0.560 |
| head_s1 | 0.383 | 0.528 | 0.590 | 0.556 |
| head_s2 | 0.275 | 0.428 | 0.520 | 0.579 |
| lora8_last4_s0 | 0.393 | 0.496 | 0.606 | 0.570 |
| frozen heads, mean +- sd (3 seeds) | 0.336 +- 0.055 | 0.463 +- 0.056 | 0.536 +- 0.048 | 0.565 +- 0.012 |

AI AUROC by generator:

| Generator | head_s0 | head_s1 | head_s2 | lora8_last4_s0 |
|---|---|---|---|---|
| Hailuo 2.3 | 0.588 | 0.557 | 0.581 | 0.595 |
| Kling 2.5 | 0.516 | 0.530 | 0.554 | 0.623 |
| Sora 2 | 0.509 | 0.534 | 0.531 | 0.513 |
| Veo 3.1 Fast | 0.645 | 0.619 | 0.669 | 0.628 |
| Wan 2.2 | 0.550 | 0.544 | 0.563 | 0.495 |

## Reading

- On clean real clips every run raises a false alarm on roughly a quarter to two fifths of clips. This is the figure the augmentation and real-mixing work should bring down.
- On AI video, detection is close to chance (AUROC about 0.56 to 0.58). Only Veo 3.1 Fast is clearly above chance (about 0.62 to 0.67); Sora 2 is near 0.5. The LoRA run is not better than the frozen heads here, even though it is better on the synthetic splits.
- The seed spread in real false alarms is large (0.27 to 0.38 across three heads), so differences of a few points between single runs mean little.
- Physion glitches are not our three classes, so class accuracy and localisation are not reported.
- Missing: Maidul's 4-block seed 0 run (no weights here). Score it with the same commands once its best.pt is available, then rerun this script with its tag added.
