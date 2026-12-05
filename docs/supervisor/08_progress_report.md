# Detailed Progress Report: Physics-Violation Video Dataset

**Date:** 3 December 2026
**Prepared for:** Thesis Supervisor
**Prepared by:** Thesis team (Dhrubo, Gourob, Maidul, Aman)

---

## 1. Executive Summary

We are building a synthetic video dataset to test whether a model can detect physically impossible events, identify their type and locate them in time.

| Area | Position |
|---|---|
| Dataset generator | Implemented, with automatic validation and shortcut checks |
| Pilot dataset (M1) | Complete: 10,290 clips, 7,360 pairs, 0 validation errors |
| Baselines (frozen encoder) | Complete: six runs; best test AUROC 0.773 (0.50 is chance) |
| Encoder fine-tuning | Complete: test AUROC 0.852 against 0.739 for the matching frozen baseline (means of three seeds) |
| Full dataset (M2) | Not yet generated |
| Real and AI-generated test set | Labelling protocol drafted; no videos collected |

The main conclusion so far is that the task is learnable but not solved. Training part of the encoder helps considerably, but not for mechanics violations.

## 2. Work to Date, from the Start

### Phase 1: Building the generator and first pilot (24 to 25 October 2026)

- Implemented the generator from the design document: scene sampling, simulation, the three violation classes with exact frame labels, two renderers, data writing, validation and shortcut checks.
- Made the assets and every clip reproducible, and added the baseline model and a draft labelling protocol for real videos.
- Generated the pilot on a GTX 1050 Ti (4 GB): 10,290 clips with no validation errors.
- Obtained first baseline results (single run): test AUROC 0.70 (independent) and 0.75 (pairwise).
- Audited for shortcuts and wrote the first supervisor materials: dataset card, results, shortcut audit and roadmap.

### Phase 2: Moving to a stronger machine (27 to 28 November)

- Moved to an RTX 5070 laptop (8 GB) and measured its performance.
- Regenerated the seven fast-rendered splits of the pilot.
- Repeated the baselines at the design document's window setting with three runs each: test AUROC 0.74 and 0.77.
- Wrote and tested the fine-tuning code, and documented the remaining work.

### Phase 3: Preparing for scale and sharing the work (29 November to 2 December)

- Tested what free Kaggle machines can run.
- Added safeguards against overheating during long jobs on the laptop.
- Divided the remaining work into jobs with owners.
- Calibrated the subtype balance and checked the held-out test sets.
- Generated the pilot's Blender test set on Kaggle and evaluated the baselines on it, completing M1.
- Packaged the pilot data privately for the fine-tuning experiment.

### Phase 4: Fine-tuning experiment (3 December)

- Ran a short trial on Kaggle, then the full run, which completed with all available test sets scored.

## 3. Objective and Approach

For each video clip, a model is asked three questions:

1. Does the clip contain a physics violation?
2. If so, which type?
3. During which frames does it occur?

We generate the data synthetically so that every label is exact. The central design choice is **paired clips**: the same scene is produced once correctly and again with a single violation. Both share objects, appearance, lighting and camera, and are identical until the violation begins. This limits the opportunity for a model to rely on unrelated cues.

## 4. The Generator

### 4.1 Pipeline

| Step | Description |
|---|---|
| 1. Scene sampling | A seed fixes the scenario, objects, materials, floor, environment, light and camera |
| 2. Simulation | PyBullet simulates the physically correct motion (240 Hz) |
| 3. Violation injection | One violation is introduced |
| 4. Rendering | A fast GPU rasteriser; Blender Cycles for the renderer-transfer test set |
| 5. Labelling | The onset is the first frame whose pixels differ from the correct clip |
| 6. Validation | Unsuitable scenes are rejected and redrawn |

Any clip can be regenerated from its seed, the generator code version and the asset list.

### 4.2 Violation types

| Class | Code | Violation | Pilot pairs |
|---|---|---|---|
| c1 Shadow and lighting | S1.1 | Shadow points in the wrong direction | 725 |
| | S1.2 | Shadow drifts away from the object | 675 |
| | S1.3 | Shadow freezes | 474 |
| | S1.4 | Shadow length inconsistent with the light | 670 |
| | S1.5 | Shadow moves in reverse (held out) | 113 |
| | S1.6 | Shadow softness inconsistent with the light | 203 |
| c2 Mechanics | S2.1 | Objects pass through each other | 374 |
| | S2.2 | Sudden push with no contact | 750 |
| | S2.3 | Gravity changes | 736 |
| | S2.4 | Object stops in mid-air | 149 |
| | S2.5 | Object bounces higher than possible | 201 |
| | S2.6 | Masses behave as if swapped | 181 |
| | S2.7 | Object spins with no torque (held out) | 113 |
| | S2.8 | Friction changes abnormally | 261 |
| c3 Causality | S3.1 | Target moves before it is hit | 851 |
| | S3.4 | Object moves before it is released | 884 |

Two further causality types, for dominoes (S3.2) and stacked objects (S3.3), are implemented but absent from the pilot because those scenarios were not enabled.

Each violation has three severity levels. The pilot contains 2,417 subtle, 2,962 clear and 1,981 strong pairs.

![One scene in its four versions](demo_still.png)

*One scene in its four versions. Red marks the labelled violation interval.*

### 4.3 Scenarios

Seven scenarios are implemented: free fall, ramp slide, rolling, billiards, stack, dominoes and projectile into a bin. The pilot uses free fall, ramp slide and billiards, and reserves projectile into a bin for testing.

### 4.4 Configurability

Every design decision (renderer, clip length and resolution, severity mix, camera motion, object models, storage format) is a configuration setting, so alternatives can be tried without changing code.

## 5. Pilot Dataset (M1)

**Clip format:** 64 frames at 24 fps (2.7 seconds), 224 × 224 pixels.

| Split | Correct | c1 | c2 | c3 | Purpose |
|---|---|---|---|---|---|
| Training | 1,900 | 1,877 | 1,816 | 1,240 | Learning |
| Validation | 200 | 196 | 193 | 128 | Tuning |
| Test | 200 | 200 | 192 | 141 | New scenes |
| Unseen objects | 150 | 147 | 139 | 103 | New shape family (capsules) |
| Unseen environments | 150 | 147 | 141 | 99 | New floors and backgrounds |
| Unseen scenario | 150 | 150 | 141 | 0 | Projectile into a bin |
| Unseen subtypes | 150 | 113 | 113 | 0 | S1.5 and S2.7 |
| Second renderer | 30 | 30 | 30 | 24 | Test scenes rendered in Blender |

## 6. Quality Assurance

### 6.1 Validation

Automatic checks cover simulation stability, object overlap, object visibility and size, minimum motion, identical frames before onset, visibility of each violation, physical energy behaviour, label consistency, near-duplicate scenes and class counts.

The final pilot has **0 errors**. It has 2 warnings about uneven subtype counts, which are addressed in section 9.

### 6.2 Shortcut audit

Simple classifiers were given limited information. If one succeeded, a model could score well without understanding physics.

| Information given | Correct vs violating (chance 0.50) | Four classes (chance 0.25) |
|---|---|---|
| One frame | 0.50 | 0.28 |
| First 8 frames | 0.50 | 0.27 |
| Motion statistics | 0.50 | 0.36 |
| Scene description (metadata) | 0.50 | 0.26 |
| Image sharpness and file statistics | 0.50 | 0.31 |

A further check using only the onset time, to predict the violation class, scored 0.34 against a chance level of 0.33.

**Interpretation:** the detection question shows no shortcut. The four-class question is partly exposed through motion statistics, because the violations add visible change. A further analysis on the first version of the pilot found the same effect within individual scenarios.

### 6.3 Problems found and corrected during development

- **Onset timing:** causality violations originally occurred early, which revealed the class. The timing was spread to match the other classes.
- **Global lighting change:** moving one object slightly altered the whole floor. The effect was restricted to the object's surroundings.
- **Renderer comparison:** an initial comparison used different scene sets. It was repeated on the same scenes.

## 7. Baseline Experiments

### 7.1 Method

- **Encoder:** VideoMAE V2-Base, pre-trained and kept frozen.
- **Input:** 16-frame windows, moved 8 frames at a time.
- **Trainable part:** a small two-layer transformer that predicts normal, c1, c2 or c3 for every 2 frames.
- **Thresholds:** chosen on the validation set only.
- **Variants:** *independent* (clips learned separately) and *pairwise* (additionally scores a violating clip above its correct partner).
- **Repeats:** three random seeds per variant.

### 7.2 Measures

| Measure | Meaning |
|---|---|
| AUROC | How well violating clips are separated from correct ones (0.50 is chance) |
| Ranking accuracy | How often a violating clip scores above its correct partner |
| Macro F1 | Quality of the four-class prediction |
| Mean temporal IoU | Overlap between predicted and true time intervals |
| Segment F1@0.5 | Combined precision and recall of predicted intervals that overlap the true one by at least 50% |

### 7.3 Results on all test sets (mean of 3 runs)

**Independent**

| Test set | AUROC | Ranking | Macro F1 | IoU | Seg. F1@0.5 |
|---|---|---|---|---|---|
| Test | 0.739 | 0.762 | 0.577 | 0.423 | 0.385 |
| Unseen environments | 0.727 | 0.757 | 0.564 | 0.433 | 0.402 |
| Unseen scenario | 0.672 | 0.686 | 0.421 | 0.412 | 0.321 |
| Unseen objects | 0.662 | 0.680 | 0.482 | 0.379 | 0.314 |
| Unseen subtypes | 0.636 | 0.646 | 0.289 | 0.393 | 0.236 |
| Second renderer | 0.719 | 0.734 | 0.546 | 0.426 | 0.375 |

**Pairwise**

| Test set | AUROC | Ranking | Macro F1 | IoU | Seg. F1@0.5 |
|---|---|---|---|---|---|
| Test | 0.773 | 0.834 | 0.601 | 0.375 | 0.301 |
| Unseen environments | 0.734 | 0.805 | 0.553 | 0.360 | 0.285 |
| Unseen scenario | 0.711 | 0.757 | 0.432 | 0.393 | 0.271 |
| Unseen objects | 0.673 | 0.763 | 0.501 | 0.349 | 0.271 |
| Unseen subtypes | 0.676 | 0.757 | 0.333 | 0.391 | 0.269 |
| Second renderer | 0.727 | 0.794 | 0.503 | 0.396 | 0.259 |

The unseen-scenario and unseen-subtype sets contain no causality clips, which lowers their macro F1.

### 7.4 Breakdown on the test set (ranking accuracy)

| Group | Pairs | Independent | Pairwise |
|---|---|---|---|
| c1 Shadow and lighting | 200 | 0.79 | 0.87 |
| c2 Mechanics | 192 | 0.68 | 0.75 |
| c3 Causality | 141 | 0.84 | 0.90 |
| Strong severity | 154 | 0.86 | 0.91 |
| Clear severity | 223 | 0.76 | 0.85 |
| Subtle severity | 156 | 0.66 | 0.74 |

Among individual violations (independent model), an object moving before release (0.89) and a wrong shadow length (0.88) are easiest. Swapped masses (0.56) and objects passing through each other (0.58) are hardest. Some subtypes have very few test pairs (as few as 6), so their individual scores are unreliable.

### 7.5 Interpretation

1. **Learnable but unsolved.** Scores are clearly above chance and well below reliable performance.
2. **Severity behaves as designed.** Weaker violations are harder.
3. **Trade-off between variants.** Pairwise training improves detection and ranking but locates intervals less precisely.
4. **Generalisation.** New environments matter little; new objects and new violation types matter most.
5. **Overfitting.** Training AUROC is 0.88 to 0.98, far above test scores. Section 8 shows that the frozen encoder was one limit; the effect of data size is still to be tested with M2.
6. **Renderer.** The Blender set covers only 30 test scenes, and the current models have not been compared on identical scenes in both renderers. No firm conclusion is possible.

## 8. Encoder Fine-tuning

**Question:** does training part of the encoder improve on the frozen baseline?

| Setting | Value |
|---|---|
| Trained part | Last 4 encoder blocks and the temporal head |
| Trainable encoder parameters | About 28.3 million |
| Epochs | 6 |
| Variant and seeds | Independent, three seeds |
| Hardware | Kaggle, Tesla T4 |

**Trial run (completed):** one epoch on 40 scenes confirmed that the code runs on real data. Peak GPU memory was 2.0 GB. Its scores (AUROC about 0.51) come from far too little training and **are not results**.

**Full runs (completed):** three seeds, each taking 3.7 to 4.3 hours of training, with peak GPU memory of 2.1 GB. Each model kept is the best of six epochs on the validation set (the fourth or fifth).

### 8.1 Results against the frozen independent baseline

Each cell reads *frozen → fine-tuned*, both means of three runs.

| Test set | AUROC | Ranking | Macro F1 | IoU | Seg. F1@0.5 |
|---|---|---|---|---|---|
| Test | 0.739 → **0.852** | 0.762 → **0.853** | 0.577 → **0.723** | 0.423 → **0.505** | 0.385 → **0.540** |
| Unseen environments | 0.727 → **0.811** | 0.757 → **0.820** | 0.564 → **0.677** | 0.433 → **0.495** | 0.402 → **0.516** |
| Unseen scenario | 0.672 → **0.808** | 0.686 → **0.811** | 0.421 → **0.506** | 0.412 → **0.485** | 0.321 → **0.415** |
| Unseen objects | 0.662 → **0.789** | 0.680 → **0.797** | 0.482 → **0.644** | 0.379 → **0.467** | 0.314 → **0.469** |
| Unseen subtypes | 0.636 → **0.688** | 0.646 → **0.692** | 0.289 → **0.349** | 0.393 → **0.445** | 0.236 → **0.340** |

On the main test set, the fine-tuned AUROC (0.852) is also above the pairwise frozen baseline (0.773). Ranking accuracy is higher too (0.853 against 0.834). On unseen subtypes the pairwise frozen model is close in AUROC (0.676) and better in ranking (0.757).

### 8.2 Where it helped, and where it did not

Share of violating test clips assigned the correct class:

| Group | Pairs | Frozen | Fine-tuned |
|---|---|---|---|
| c1 Shadow and lighting | 200 | 0.55 | **0.77** |
| c2 Mechanics | 192 | 0.35 | 0.38 |
| c3 Causality | 141 | 0.66 | **0.87** |
| Subtle severity | 156 | 0.34 | **0.50** |
| Clear severity | 223 | 0.50 | **0.68** |
| Strong severity | 154 | 0.68 | **0.79** |

- **Mechanics improved little.** For the unseen mechanics subtype (spin without torque, S2.7), only 3% of clips receive the correct class.
- **Unseen violation types remain hard.** The unseen shadow subtype improved (ranking accuracy 0.76 to 0.85); the unseen mechanics subtype did not change (0.53).

A possible reason for the mechanics result, not yet tested, is that these violations are brief changes in motion that the 2-frame prediction steps and 224-pixel input capture poorly.

### 8.3 Caveats

- Only the independent variant was fine-tuned.
- The Blender test set was not in the data available to these runs, so renderer transfer is untested for this model.
- Training loss was still falling at the last epoch, while validation AUROC had levelled off.

## 9. Preparation for the Full Dataset

- **Subtype balance.** Some violations are often infeasible in a given scene and were under-represented. After four calibration rounds, the largest ratio between subtype counts fell from 3.4× to 1.25× (shadows) and from 9.1× to 1.96× (mechanics), within the target of about 2×.
- **Test coverage.** A trial with the full settings confirmed that the held-out sets contain the expected classes. The unseen-scenario set has no causality clips by design.
- **Features ready.** Moving cameras, realistic object models (YCB) and all seven scenarios are implemented.

## 10. Computing Resources

| Task | Measured performance |
|---|---|
| Fast rendering, laptop (RTX 5070) | About 12,300 pairs per hour |
| Fast rendering, Kaggle | About 450 pairs per hour |
| Blender rendering, Kaggle | About 490 seconds per scene |
| Encoder fine-tuning, Kaggle T4 | About 41 minutes per epoch; 4.5 hours in total with scoring |
| Feature extraction for the pilot, laptop | About 30 minutes |

Consequences: M2 should be generated on the laptop, and the M2 Blender set (200 scenes, about 27 hours) on Kaggle. It is not confirmed that Blender used the Kaggle GPU; this should be checked first. M2 is estimated at 45 GB, and where to share it is undecided.

## 11. Milestones and Plan

| Milestone | Scope | Status |
|---|---|---|
| M1 | Pilot dataset and baselines | **Complete** |
| M2 | All scenarios and subtypes, about 20,000 pairs | Generator ready; data not generated |
| M3 | Realistic objects, moving camera, Blender test set | Implemented; full-scale data not generated |
| M4 | Full evaluation including real and AI-generated videos | Protocol drafted; no videos |
| M5 | Documentation and release | Started |

| Order | Task | Owner | Depends on |
|---|---|---|---|
| 1 | Test the fine-tuned model on the Blender set | Not yet assigned | Blender data |
| 2 | Generate M2 | Dhrubo | Class balance (done) |
| 3 | M2 Blender test set | Aman | M2 data and GPU check |
| 4 | M2 baselines and write-up | Dhrubo | Tasks above |
| Open | Collect and label real and AI-generated videos | Not assigned | Second annotator |

**Real test set protocol (draft):** clips of 2 to 6 seconds with rigid objects; two independent annotators; a third resolves disagreements; agreement is reported.

## 12. Limitations and Risks

- All current data is synthetic.
- The pilot has a static camera, simple shapes and few scenarios.
- Causality violations occur only in some scenarios, so the scenario hints at the possible class.
- In causality clips, the striking object still reacts at the true contact time.
- Swapped masses may be impossible to detect if nothing earlier reveals the masses.
- The shortcut checks use simple models; a deep network may find cues they miss.
- The real test set depends on people and is the part most likely to be delayed.

## 13. Points for Your Guidance

1. Should four-class results also be reported separately for each scenario?
2. May the real test set include videos from commercial AI generators, if model, version and prompt are recorded?
3. Who could serve as the second annotator?
4. Is about 20,000 pairs sufficient for M2, or should we aim for 50,000 or more?
