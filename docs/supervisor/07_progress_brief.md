# Progress Brief: Physics-Violation Video Dataset

*A detailed version is available in [08_progress_report.md](08_progress_report.md).*

**Date:** 3 December 2026
**Prepared for:** Thesis Supervisor
**Prepared by:** Thesis team (Dhrubo, Gourob, Maidul, Aman)

## 1. Summary

- We built a generator that produces synthetic videos with controlled, precisely labelled violations of physics.
- The pilot dataset (milestone M1) is complete: 10,290 clips and 7,360 pairs, with no validation errors.
- Baseline models with a fixed, pre-trained video encoder reach a test AUROC of up to **0.77** (0.50 is chance).
- Training part of the encoder (fine-tuning) raises this to **0.85** (mean of three runs). The task is still not solved.
- Simple shortcut tests cannot separate correct clips from violating clips.
- The larger dataset (milestone M2) has not yet been generated. The generator is prepared for it.

## 2. Objective

To create a video dataset for testing whether a model can detect physically impossible events, identify their type, and locate them in time.

## 3. The Dataset

Each scene is produced as one physically correct clip (c0) and up to three violating clips. A violating clip is identical to the correct one until the violation begins.

| Class | Violation type | Example |
|---|---|---|
| c0 | None | Physically correct motion |
| c1 | Shadow and lighting | The shadow points in the wrong direction |
| c2 | Rigid-body mechanics | Gravity changes during the clip |
| c3 | Causality | An object moves before it is hit |

![One scene in its four versions](demo_still.png)

*One scene in its four versions. Red marks the labelled violation interval.*

**Pipeline:** scene sampling, physics simulation (PyBullet), violation injection, rendering, automatic validation, shortcut audit, baseline evaluation.

### Pilot dataset

| Item | Value |
|---|---|
| Scenes / clips / pairs | 2,930 / 10,290 / 7,360 |
| Training set | 1,900 scenes, 4,934 pairs |
| Clip format | 64 frames, 24 fps, 224 × 224 pixels |
| Scenarios | Free fall, ramp slide, billiards; projectile into a bin (held out for testing) |
| Camera and objects | Static camera, simple geometric shapes |
| Labels | Class, subtype, severity, start and end frame, per-frame labels |

In addition to the standard validation and test sets, separate test sets cover unseen objects, environments, scenarios, violation subtypes and a second renderer (Blender).

## 4. Data Quality

- **Validation:** 0 errors. Frames before each violation are byte-identical to the correct clip.
- **Shortcut audit:** simple models using single frames, early frames, motion, metadata or image statistics score 0.50 (chance) when separating correct from violating clips.
- **Reproducibility:** the complete pilot, including the Blender test set, was regenerated on other machines. Totals are unchanged; a few detailed counts differ by one or two clips.
- **Known weakness:** when predicting *which* violation class a clip shows, motion statistics score 0.36 against a chance level of 0.25. The violations themselves add visible change, which a crude measure can detect.

## 5. Baseline Results

**Model:** a frozen, pre-trained video encoder (VideoMAE V2-Base) with a small trainable layer that predicts the class at each point in time. Two training variants were compared:

- **Independent:** each clip is learned on its own.
- **Pairwise:** the model is also trained to score a violating clip above its correct counterpart.

### Main test set (mean ± standard deviation, 3 runs)

| Metric | Independent | Pairwise |
|---|---|---|
| Detection (AUROC) | 0.739 ± 0.014 | **0.773 ± 0.008** |
| Violating clip ranked above its correct pair | 0.762 ± 0.028 | **0.834 ± 0.011** |
| Four-class accuracy (macro F1) | 0.577 ± 0.014 | **0.601 ± 0.005** |
| Time localisation (segment F1 at 50% overlap) | **0.385 ± 0.018** | 0.301 ± 0.014 |

### Generalisation (detection AUROC)

| Test set | Independent | Pairwise |
|---|---|---|
| Same distribution as training | 0.739 | 0.773 |
| Unseen environments | 0.727 | 0.734 |
| Unseen scenario | 0.672 | 0.711 |
| Unseen object shapes | 0.662 | 0.673 |
| Unseen violation subtypes | 0.636 | 0.676 |
| Second renderer (Blender, 30 scenes) | 0.719 | 0.727 |

### Key findings

1. The pairwise method improves detection but locates violations less precisely.
2. Difficulty follows severity. Ranking accuracy (independent model) is 0.86 for strong, 0.76 for clear and 0.66 for subtle violations.
3. Mechanics violations (c2) are the hardest class: 0.68, compared with 0.79 for shadows and 0.84 for causality (same measure).
4. Unseen object shapes and unseen violation types cause the largest drops.
5. Training scores (AUROC 0.88 to 0.98) are well above test scores. The fine-tuning result below suggests the frozen encoder was one limit; the effect of more data is not yet tested.

(These findings refer to the frozen-encoder baselines.)

**Renderer transfer:** the Blender set contains only 30 of the main test scenes, so its scores cannot be compared directly with the first row. A same-scene comparison on the earlier single-run models showed no clear gap; it has not been repeated for the current models. The sample is too small for a firm conclusion.

### Fine-tuning the encoder (new)

The last 4 blocks of the encoder were trained together with the small layer. This run uses the independent method, so it is compared with the independent baseline.

| Test set (detection AUROC) | Frozen (3 runs) | Fine-tuned (3 runs) |
|---|---|---|
| Same distribution as training | 0.739 | **0.852** |
| Unseen environments | 0.727 | **0.811** |
| Unseen scenario | 0.672 | **0.808** |
| Unseen object shapes | 0.662 | **0.789** |
| Unseen violation subtypes | 0.636 | **0.688** |

On the main test set, time localisation (segment F1 at 50% overlap) also improved, from 0.385 to 0.540.

- Shadow and causality violations improved clearly; mechanics violations (c2) improved little.
- Unseen violation types remain the hardest case.
- The three runs agree closely. The fine-tuned model has not been tested on the Blender set.

## 6. Work Since the Pilot

- **Blender test set completed.** It was regenerated on Kaggle, and all six baseline models were evaluated on it.
- **Class balance improved.** Some violation subtypes were much rarer than others. After calibration, the largest ratio between subtype counts is 1.25× for shadows and 1.96× for mechanics (target: within about 2×).
- **Test coverage checked.** The unseen-subtype test set now includes causality cases. The unseen-scenario set has none, because that scenario has no cause-and-effect event.
- **Fine-tuning experiment completed.** Three runs of about 4.5 hours each on Kaggle (results in section 5).

## 7. Milestone Status

| Milestone | Scope | Status |
|---|---|---|
| M1 | Pilot dataset and baselines | **Complete** |
| M2 | All scenarios and violation subtypes, about 20,000 pairs | Generator ready; data not generated |
| M3 | Real-world object models, moving camera, Blender test set | Implemented; full-scale data not generated |
| M4 | Full evaluation, including real and AI-generated videos | Labelling protocol drafted; no videos collected |
| M5 | Documentation and release | Started (pilot dataset card) |

## 8. Next Steps

| Order | Task | Owner | Depends on |
|---|---|---|---|
| 1 | Test the fine-tuned model on the Blender set | Not yet assigned | Blender data |
| 2 | Generate the M2 dataset | Dhrubo | Class balancing (done) |
| 3 | Generate the M2 Blender test set (about 27 hours) | Aman | M2 dataset; GPU check |
| 4 | Run M2 baselines and write up results | Dhrubo | Tasks above |

Before step 3, we need to confirm that Blender uses the GPU on Kaggle; this was not verified in the pilot run. Collecting the real and AI-generated test videos does not yet have an owner.

## 9. Limitations

- All current data is synthetic.
- The pilot uses a static camera, simple shapes and only a few scenarios.
- Swapped-mass violations may be impossible to detect if no earlier collision reveals the masses.
- The shortcut audit uses simple models; a deep network could find cues that they miss.

## 10. Points for Your Guidance

1. Should four-class results also be reported separately for each scenario?
2. May the real test set include videos from commercial AI generators, if the model, version and prompt are recorded?
3. Who could serve as the second annotator for the real test set?
4. Is about 20,000 pairs sufficient for M2, or should we aim for 50,000 or more?
