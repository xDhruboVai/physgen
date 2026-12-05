# Objective, Timeline and Current Position

**Date:** 3 December 2026
**Thesis:** Synthetic Supervised Temporal Localization of Physics Violations in AI-Generated Video

## 1. Main Objective

To detect physics violations in video, identify their type and **locate them in time**, using a model trained on synthetic data with exact labels. The intended application is checking AI-generated video.

The three violation families have stayed the same throughout: shadow and lighting, rigid-body mechanics, and causality (called "temporal inversion" in the Pre-Thesis 2 report).

## 2. Where We Are

- The new generator (**physgen**) and a pilot dataset are complete: 10,290 clips and 7,360 pairs, with 0 validation errors.
- Fine-tuning part of the encoder raised test AUROC from **0.739 to 0.852** (0.50 is chance; means of three runs).
- The full dataset has not been generated, and **nothing has yet been tested on real or AI-generated video**.

## 3. Timeline

| Period | Aim | What we did | What we found | Problem that came next |
|---|---|---|---|---|
| **Proposal** | Propose a detector that localises violations in time | Literature review. Planned 3,000 Blender pairs, a frozen VideoMAE-Large encoder, a small neural-network head, and comparison with AI chat models and human annotators | Existing methods are costly or cannot say *when* a violation occurs | No training data existed in the required form |
| **Pre-Thesis 2** (report dated September 2026) | Build the data and choose the model | Generated 3,000 PyBullet pairs; compared three frozen encoders and several heads | VideoMAE2 ranked best. The planned neural-network heads flagged almost everything; a simpler head was chosen (balanced accuracy 0.790) | 87% of alarms were false; localisation not yet measured; single run on validation data only |
| **physgen build** (24 to 25 October) | Data that is controlled, reproducible and checkable | Rebuilt the generator; added automatic validation and shortcut checks; produced the pilot and first baselines | Detection works above chance (AUROC 0.70 to 0.75) | Rare violation subtypes; hardware too small for fine-tuning |
| **Stronger baselines** (27 to 28 November) | Reliable numbers | Moved to a stronger laptop; three runs per model; wrote the fine-tuning code | AUROC 0.74 to 0.77; large gap between training and test scores | Is the frozen encoder the limit? |
| **Preparing for scale** (29 November to 2 December) | Ready the larger dataset | Balanced the subtypes; added the Blender test set; divided the work | Pilot milestone completed | Fine-tuning untested; full data not generated |
| **Fine-tuning** (3 December) | Answer the encoder question | Trained the last 4 encoder blocks on Kaggle | AUROC 0.852; shadow and causality improved | Mechanics and unseen violation types remain weak |

### How the central question changed

1. Can this be done at all?
2. Which model should we use?
3. Can we trust the data and the scores?
4. Is the frozen encoder holding us back?
5. **Now:** does it work on mechanics, on unseen violations and on video that our generator did not make?

## 4. What physgen Improves

| Aspect | Pre-Thesis 2 | physgen |
|---|---|---|
| Violation variety | Three classes with several injected effects | 16 subtypes in the pilot (2 held out for testing), each at three severity levels |
| Paired clips | Same starting world | Identical frames up to the violation, checked automatically |
| Shortcut checks | None reported | Simple probes; correct versus violating stays at chance |
| Test data | Validation results only | Separate test sets, including unseen objects, environments, scenario and subtypes |
| Renderer transfer | Not tested | Small Blender test set (30 scenes) |
| Repeats | One run | Three runs for the frozen baselines |
| Time localisation | Planned | Measured (segment F1 0.385 frozen, 0.540 fine-tuned) |
| Encoder training | Frozen | Partial fine-tuning tested |

**The old and new scores must not be compared directly.** Pre-Thesis 2 reports ROC-AUC up to 0.893, which looks higher than 0.852. It was measured on different data, on 16-frame segments of which 4.34% were violations, whereas the new figure is measured on whole clips. A higher or lower number does not show that either model is better.

One observation agrees across both: causality is the easiest class to detect, and the spatial or mechanical violations are harder.

Pre-Thesis 2 used longer clips (5 to 10 seconds) than the physgen pilot (2.7 seconds).

## 5. Current Problems (apart from GPU access for data generation)

**Most serious**

1. **No real or AI-generated test videos.** The title refers to AI-generated video, but all results are on simulations. Collection has no owner and no second annotator.
2. **Mechanics violations are weak.** Fine-tuning helped little: the right class is given to 38% of these clips.
3. **Unseen violation types are weak.** AUROC is 0.688; for the unseen mechanics subtype only 3% of clips get the right class.

**Strength of evidence**

4. Only the independent variant has been fine-tuned.
5. The fine-tuned model has not been tested on the Blender set, which itself is small.
6. When predicting the violation class, motion statistics alone score 0.36 against a chance level of 0.25, so a weak shortcut remains.
7. The pilot is simple: static camera, basic shapes, three training scenarios.

**Commitments and writing**

8. **Promised work not yet done:** the AI-model and human-annotator comparisons, the mAP measure and probability calibration. Their scope needs a decision.
9. **The thesis report is out of date.** It describes the earlier generator and results. The method and results chapters need rewriting for physgen.
10. **False alarms have not been re-measured** on physgen in the way Pre-Thesis 2 measured them, so we cannot say the 87% problem is solved.

**Logistics**

11. The full dataset (about 45 GB) has no agreed place to be shared.

## 6. Decisions Needed

1. Should the final thesis be based entirely on physgen, with Pre-Thesis 2 presented as the earlier stage?
2. Are the AI-model and human comparisons still required?
3. Is a small real and AI-generated test set essential, and who will annotate it?

*Sources: the Pre-Thesis 2 report and poster, and the physgen repository. The proposal period is described as recorded in the report, which gives no dates for it.*
