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
| unfreeze4_s0 | 0.492 | 0.430 | 0.540 | 0.571 |
| frozen heads, mean +- sd (3 seeds) | 0.336 +- 0.055 | 0.463 +- 0.056 | 0.536 +- 0.048 | 0.565 +- 0.012 |

AI AUROC by generator:

| Generator | head_s0 | head_s1 | head_s2 | lora8_last4_s0 | unfreeze4_s0 |
|---|---|---|---|---|---|
| Hailuo 2.3 | 0.588 | 0.557 | 0.581 | 0.595 | 0.588 |
| Kling 2.5 | 0.516 | 0.530 | 0.554 | 0.623 | 0.595 |
| Sora 2 | 0.509 | 0.534 | 0.531 | 0.513 | 0.531 |
| Veo 3.1 Fast | 0.645 | 0.619 | 0.669 | 0.628 | 0.621 |
| Wan 2.2 | 0.550 | 0.544 | 0.563 | 0.495 | 0.522 |

## Reading

- On clean real clips the runs raise a false alarm on 0.27 to 0.49 of clips (`Real false alarms` column). This is the figure the augmentation and real-mixing work should bring down.
- On AI video the AUROC is 0.556 to 0.579, close to chance (0.5). Per generator the best is Veo 3.1 Fast (mean 0.636) and the worst is Sora 2 (mean 0.524).
- Seeds differ a lot in real false alarms (see the frozen-head rows), so a few points between single runs mean little.
- Physion glitches are not our three classes, so class accuracy and localisation are not reported.
