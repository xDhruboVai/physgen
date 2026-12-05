# Plan: Lightweight, Domain-Generalised Detection of Physics Violations

**Date:** 3 December 2026 (draft for team and supervisor review)

## 1. Goal

A **lightweight** model that detects physics violations, names their type and locates them in time, trained on **synthetic data mixed with real-world physics video**, and still working on video it has never seen, especially AI-generated video.

**On bias:** no study can guarantee zero bias. This plan aims to *identify, reduce, measure and report* each bias we can find.

## 2. What We Already Have

| Item | State |
|---|---|
| physgen pilot | 10,290 clips, 7,360 pairs, 0 validation errors |
| Frozen baseline | Test AUROC 0.739 (independent), 0.773 (pairwise) |
| Fine-tuned, last 4 blocks | Test AUROC 0.852, mean of three seeds (done) |
| LoRA adapter option | Written; 5 unit tests passed on a tiny model; never run on real data or a GPU; not committed |
| Real video | WISA-80K annotations downloaded; one video zip partly downloaded, not verified |
| AI-generated video | Physion-Eval identified; not downloaded |
| Documents | Brief, detailed report, objective and timeline (files 07 to 09) |

## 3. Data: Who Is Used for What

| Source | Role | Violation labels | Notes |
|---|---|---|---|
| physgen (simulated) | Training and testing | Exact | Main source of labelled violations |
| physgen Blender set | Test only | Exact | Renderer change; small (30 scenes) |
| Real video (WISA-80K first) | Training | None | Licence of original footage unclear; check that clips are really camera footage |
| Real video (held-out part) | Test only | Assumed clean, spot-checked | Measures false alarms |
| Physion-Eval (AI-generated) | **Test only, never trained on** | Human | No shadow or lighting class; research-only terms to be read |
| Own small AI/real set | Test only | Two annotators and a third to settle | Needed for shadow and lighting |

**Leakage rule:** Physion-Eval videos were generated from frames of real WISA and EPIC-KITCHENS videos. Those source videos must be removed from training. If they cannot be identified, do not train and test on overlapping sources.

## 4. The Main Bias Risk of Mixing Data

Real video has no violations. If every real clip is labelled "no violation", the model can learn **"looks real = correct"** and **"looks simulated = possibly wrong"**. It would then call realistic AI video clean, which is the opposite of what we want.

**Therefore, in order of preference:**

1. Use real clips **without class labels**, only to teach the encoder adapters that appearance changes should not change the answer.
2. If real clips are used as "no violation", also create violations **from real clips** (for example reversed or frozen motion), so real video appears in both classes. Check that editing traces do not give the answer away.
3. Always test whether the model can tell real from simulated using its own features. If it easily can, record it as a risk.

## 5. Bias Checklist

| Bias | How we reduce it | How we measure it |
|---|---|---|
| Real against simulated appearance | Section 4 | Real-versus-simulated probe; false alarms on real clips |
| Renderer style | Train with more than one rendering style | Blender test |
| Shortcut cues | Paired clips; same augmentation for both | Existing shortcut probes, rerun on every new data mix |
| Class and subtype imbalance | Calibrated subtype weights | Results per class and subtype |
| Scenario hints at the class | Spread violation types across scenarios where possible | Results per scenario |
| Appearance (colour, background, shape) | Augmentation, realistic objects, many environments | Unseen-object and unseen-environment tests |
| Camera | Moving as well as static cameras | Results per camera type |
| Real-data topic mix (WISA covers many non-rigid effects) | Select rigid body, collision and elastic motion; sample evenly | Report the category mix used |
| Editing artefacts | Several editing methods; hold one out | Test on the held-out method |
| Annotator opinion | Two annotators plus adjudicator | Agreement score |
| Lucky random seed | Three seeds | Mean and spread |

## 6. The Lightweight Model

- **Start:** VideoMAE V2 Base, fully frozen, with small LoRA adapters (rank 8) and the existing small head.
- **Compare:** frozen; LoRA; LoRA with augmentation; the current 4-block fine-tuning.
- **If speed matters:** LoRA reduces the parameters we train, **not** the running cost. A smaller encoder would have to be tested separately.
- **Report:** trained parameters, total parameters, memory and time per clip.

## 7. Steps

Each step has a check that must pass before the next one.

| Step | Work | Check before moving on |
|---|---|---|
| 0 | Agree scope and title with the supervisor (the three seeds are done) | Scope written down |
| 1 | Short LoRA trial on Kaggle, then a full run | Runs on real data; compared with frozen and fine-tuned |
| 2 | Baseline of the gap: current models on real clips and Physion-Eval | False-alarm and detection figures recorded **before** any change |
| 3 | Add augmentation (colour, blur, noise, compression), identical within a pair | No violation created or hidden; probes still at chance |
| 4 | Finish the WISA download; filter, spot-check and format clips (about 2.7 s, 224 × 224); remove overlaps | A written list of clips used and excluded |
| 5 | Mix real and synthetic data (Section 4); test several ratios | Real-versus-simulated probe and unseen tests do not get worse |
| 6 | Generate a larger, more varied physgen set; rerun baselines | Validation 0 errors; probes pass |
| 7 | Final evaluation on all unseen sets, three seeds | One table for every model and test set |
| 8 | Write the thesis | Method and results rebuilt around physgen |

**Order matters:** step 2 gives the "before" picture. Without it we cannot show that anything improved.

## 8. How We Will Judge Success

Choose model settings using synthetic validation data only, never the unseen test sets. Success means, compared with step 2:

- better detection on Physion-Eval for the matching categories;
- no more false alarms on unseen real clips;
- no loss on the synthetic test set beyond the variation between seeds;
- bias checks reported, including the ones that fail.

AI-generated video may remain difficult. A well-measured negative result is still a valid finding.

## 9. Resources and Roles

- **GPU:** about 21 hours of Kaggle quota remained at the time of writing, with two runs still using it; it refreshes on 5 December. A full run of the 4-block kind took about 4.5 hours.
- **Storage:** the full WISA-80K videos are about 454 GB and will not fit; use a selected subset.
- **People:** owners are needed for the real-data filtering, the annotation (two people and a third) and the thesis chapters.

## 10. If Time Runs Short

Keep steps 0, 2, 3, 7 and 8, plus the LoRA comparison. Present real-data mixing and the full dataset as future work.

## 11. Other Outstanding Items

- Send `metrics.json`, `metrics.md` and `run.json` to Dhrubo.
- Test the fine-tuned model on the Blender set (needs `job1_test_renderer.pack`).
- Prepare answers for thesis readings: real AI video is untested; why the dataset and model changed; why mechanics is weak.
- Update the literature review (Physion-Eval, PhysTrace, IntPhys 2, LikePhys, PhyProbe, Spotlight). Do not claim to be first to localise violations in time.
- Decide on the promised comparisons with AI chat models and humans, mAP and calibration.
- Nothing from today is committed. The repository is public, so agree what to publish first.

## 12. Questions for the Supervisor

1. Is "domain generalisation" to unseen AI video the main contribution?
2. May real video be used in training, given the title says "synthetic supervised"?
3. Which promised comparisons can be dropped?
4. What is the deadline for the final thesis?
