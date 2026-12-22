# Synthetic Supervised Temporal Localization of Physics Violations in AI-Generated Video

*physgen: a generator of paired physics-violation video clips with exact frame-level labels, and the baselines trained on it.*

[![PR check](https://github.com/xDhruboVai/physgen/actions/workflows/pr-check.yml/badge.svg)](https://github.com/xDhruboVai/physgen/actions/workflows/pr-check.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

![One scene: the physically correct clip c0 and three violating versions](docs/supervisor/demo_still.png)

*One scene, its physically correct clip c0 and three violating versions (c1, c2, c3); the red bar marks the labelled violation interval.*

## Abstract

Generative video models often produce clips that break basic physics: shadows that disagree with the light, objects that
stop in mid-air, effects that precede their causes. We study how to detect such violations, name their type (shadow/lighting,
rigid-body mechanics, causality) and localise them in time, with the intended use of checking AI-generated video. Real and
generated video has no frame-level labels, so we train on synthetic data: a PyBullet simulator and a GPU rasteriser or
Blender renderer produce paired clips, a physically correct clip and violating versions of the same scene, with exact onset
and offset frames. A VideoMAE V2 Base encoder (frozen, adapted with LoRA, or partly fine-tuned) feeds a small temporal head.
On held-out synthetic scenes, fine-tuning raises test AUROC from 0.683 (frozen) to 0.779 (LoRA) and 0.804 (last four blocks),
and every model is weakest on unseen violation subtypes. Applied without adaptation to AI-generated clips, the models are close
to chance (AUROC 0.556 to 0.579). Evaluation on real and AI-generated video, including our own annotated test set, is in progress.

## Contributions

- A scene generator that yields, for each scene, a physics-compliant clip (c0) and up to three violating clips from the same
  seed, with exact frame-level onset and offset labels and frames before the onset identical to c0.
- A taxonomy of three violation classes with named subtypes, three severity levels, and a second renderer (Blender Cycles) for
  testing transfer between renderers.
- A validation suite (V1-V10) and a shortcut audit with probes P1-P6, to check that compliant and violating clips cannot be told
  apart without looking at the physics.
- Two datasets (M1 pilot, M2) with eight splits that hold out objects, environments, scenarios, subtypes and the renderer.
- Baselines and a controlled comparison of a frozen encoder, LoRA, partial fine-tuning and appearance augmentation, with three seeds each.

## Method overview

```mermaid
flowchart LR
    A["Scene sampler"] --> B["PyBullet simulation"]
    B --> C["Violation injection<br/>c1 shadow/lighting<br/>c2 mechanics<br/>c3 causality"]
    C --> D["Rendering<br/>raster / Blender Cycles"]
    D --> E["Validators V1-V10<br/>+ shortcut audit"]
    E --> F["WebDataset shards<br/>+ manifest"]
    F --> G["VideoMAE V2 encoder"]
    G --> H["Temporal head"]
    H --> I["Per-time-step label<br/>normal / c1 / c2 / c3"]
```

The head sees one feature per two frames over the whole 64-frame clip, assembled from 16-frame encoder windows. Details:
[docs/generator.md](docs/generator.md).

## Violation taxonomy

| Class | Subtypes | Description |
|---|---|---|
| c1 shadow / lighting | S1.1 to S1.6 | Edits only the shadow light (direction, elevation, softness) or the shadow-caster poses; the visible trajectories are those of c0. Examples: shadow direction mismatch (S1.1), detached shadow (S1.2), frozen shadow (S1.3). |
| c2 rigid-body mechanics | S2.1 to S2.8 | Edits the simulation at the injection step and lets it continue. Examples: phase through an object (S2.1), spontaneous impulse (S2.2), gravity change (S2.3), mid-air stop (S2.4), super-elastic bounce (S2.5), mass inconsistency (S2.6). |
| c3 causality | S3.1 to S3.4 | Time-advances the effect (and everything it touches later), so the effect precedes its cause. Subtypes: early reaction (S3.1), early domino fall (S3.2), early toppling (S3.3), early release (S3.4). |

Each violation has a severity (subtle, clear, strong) and a timing (persistent, transient or event). Subtype names and parameter
ranges are in [physgen/violations.py](physgen/violations.py).

## Datasets

| | M1 pilot | M2 |
|---|---|---|
| Scenes | 1,900 train, 200 val, 200 test_id, 150 per OOD split, 30 Blender (`test_renderer`) | Seven raster splits, plus the Blender `test_renderer` split (195 scenes) |
| Clips and pairs | 10,290 clips; the 1,900 train scenes give 4,934 pairs | 29,476 clips, 20,581 pairs, 0 validation errors |
| Content | free fall, ramp slide, billiards; static camera; procedural primitives | includes moving cameras and YCB objects |
| Documentation | [docs/pilot/dataset_card.md](docs/pilot/dataset_card.md) | [docs/m2_baselines.md](docs/m2_baselines.md), [docs/HANDOFF.md](docs/HANDOFF.md) |

Clips are 64 frames at 24 fps and 224 px, stored as JPEG frames in WebDataset shards. The eight splits are disjoint by scene seed:

| Split | What it holds out |
|---|---|
| `train`, `val` | Training and model selection (thresholds are tuned on `val`). |
| `test_id` | Nothing: same distribution as training. |
| `test_ood_objects` | Unseen shape family and held-out meshes. |
| `test_ood_env` | Unseen textures and HDRIs. |
| `test_ood_scenario` | A scenario never seen in training (projectile into a bin). |
| `test_ood_subtype` | Violation subtypes never seen in training (zero-shot). |
| `test_renderer` | The `test_id` scenes re-rendered with Blender Cycles. |

Large data is never in git. M2, its features and the model weights are in the public Kaggle dataset
[`xdhrubo/purple-yak-teapot-x7q2`](https://www.kaggle.com/datasets/xdhrubo/purple-yak-teapot-x7q2) (download commands:
[docs/HANDOFF.md](docs/HANDOFF.md), section 4). Weights of the fine-tuned runs are also published as GitHub releases named
`weights-<run>` ([releases](https://github.com/xDhruboVai/physgen/releases)).

## Results

### Synthetic test splits

Setting: the first 2,000 training scenes of M2, VideoMAE V2 Base with a temporal head, 3 seeds (0, 1, 2); mean ± population std
over seeds. "LoRA last 4" is rank-8 LoRA on the last four encoder blocks; "4-block" unfreezes the last four blocks; the last column
adds appearance augmentation to the LoRA run. Sources: [results/m2_sub_comparison.md](results/m2_sub_comparison.md) and
[results/m2_aug_comparison.md](results/m2_aug_comparison.md).

AUROC (compliant vs violating clip):

| Split | Frozen encoder, independent head | LoRA last 4 | 4-block | LoRA last 4 + augmentation |
|---|---|---|---|---|
| test_id | 0.683 ± 0.002 | 0.779 ± 0.002 | 0.804 ± 0.002 | 0.784 ± 0.001 |
| test_ood_env | 0.677 ± 0.009 | 0.786 ± 0.008 | 0.803 ± 0.005 | 0.792 ± 0.004 |
| test_ood_scenario | 0.677 ± 0.003 | 0.760 ± 0.007 | 0.786 ± 0.006 | 0.758 ± 0.009 |
| test_ood_objects | 0.710 ± 0.005 | 0.794 ± 0.002 | 0.801 ± 0.008 | 0.792 ± 0.005 |
| test_ood_subtype | 0.632 ± 0.007 | 0.681 ± 0.005 | 0.683 ± 0.010 | 0.698 ± 0.004 |
| test_renderer | 0.677 ± 0.005 | 0.741 ± 0.000 | 0.754 ± 0.011 | 0.764 ± 0.002 |

Temporal localisation, segment F1 at IoU 0.5:

| Split | Frozen encoder, independent head | LoRA last 4 | 4-block | LoRA last 4 + augmentation |
|---|---|---|---|---|
| test_id | 0.299 ± 0.011 | 0.424 ± 0.018 | 0.464 ± 0.004 | 0.420 ± 0.010 |
| test_ood_env | 0.306 ± 0.016 | 0.435 ± 0.016 | 0.442 ± 0.022 | 0.423 ± 0.008 |
| test_ood_scenario | 0.308 ± 0.008 | 0.448 ± 0.010 | 0.422 ± 0.017 | 0.452 ± 0.015 |
| test_ood_objects | 0.275 ± 0.016 | 0.401 ± 0.012 | 0.416 ± 0.011 | 0.391 ± 0.006 |
| test_ood_subtype | 0.217 ± 0.025 | 0.309 ± 0.015 | 0.340 ± 0.012 | 0.295 ± 0.011 |
| test_renderer | 0.275 ± 0.014 | 0.378 ± 0.026 | 0.407 ± 0.009 | 0.391 ± 0.003 |

![AUROC by split for the four settings](docs/figures/m2_auroc_by_split.png)

*Mean AUROC over three seeds; error bars are the population standard deviation. Regenerate with `python tools/make_figures.py`.*

### Real and AI-generated video (preliminary)

These are "before" figures: models trained on synthetic data only, scored with thresholds from synthetic validation, nothing tuned
on these videos. Real video: the 295 held-out WISA clips, all treated as violation-free, so only the false-alarm rate is
meaningful. AI video: 1,000 Physion-Eval clips (100 glitchy and 100 clean per generator); Physion marks only glitch or no glitch,
so only detection figures are meaningful. **Annotation of our own real and AI-generated test set is in progress**; no
violation-level results on real video exist yet. Source: [results/a4_before_summary.md](results/a4_before_summary.md).

| Run | Real false alarms | AI false alarms | AI detection | AI AUROC |
|---|---|---|---|---|
| Frozen heads, mean ± sd (3 seeds) | 0.336 ± 0.055 | 0.463 ± 0.056 | 0.536 ± 0.048 | 0.565 ± 0.012 |
| LoRA last 4, seed 0 | 0.393 | 0.496 | 0.606 | 0.570 |
| 4-block, seed 0 | 0.492 | 0.430 | 0.540 | 0.571 |

### Findings

- Fine-tuning the encoder helps: test_id AUROC rises from 0.683 (frozen) to 0.779 (LoRA last 4) and 0.804 (4-block). On AUROC the
  4-block model is better than LoRA, and LoRA better than frozen, on every split except unseen subtypes, where LoRA and 4-block are equal
  ([results/m2_sub_comparison.md](results/m2_sub_comparison.md), reading in [docs/job7_m2_finetune.md](docs/job7_m2_finetune.md)).
- Unseen violation subtypes are the hardest case for every model (AUROC 0.632 frozen, 0.683 for 4-block)
  ([results/m2_sub_comparison.md](results/m2_sub_comparison.md)).
- Appearance augmentation raises AUROC on `test_renderer` (0.741 ± 0.000 to 0.764 ± 0.002) and `test_ood_subtype`
  (0.681 ± 0.005 to 0.698 ± 0.004); the other OOD splits and the segment F1 are within one std
  ([results/m2_aug_comparison.md](results/m2_aug_comparison.md)).
- In the M1 pilot, a pairwise ranking loss raises frozen-encoder AUROC from 0.739 ± 0.014 to 0.773 ± 0.008 and ranking accuracy from
  0.762 ± 0.028 to 0.834 ± 0.011, and lowers segment F1@0.5 from 0.385 ± 0.018 to 0.301 ± 0.014
  ([results/README.md](results/README.md)).
- On AI-generated video the AUROC is 0.556 to 0.579, close to chance, and the runs raise a false alarm on 0.27 to 0.49 of clean
  real clips ([results/a4_before_summary.md](results/a4_before_summary.md)). Closing this gap is the open problem.

All other tables (pilot, per-split breakdowns, augmentation on real and AI video, pack checks) are indexed in
[results/README.md](results/README.md).

## Repository structure

```
physgen/     scene generator: sampler, PyBullet physics, violation injection, renderers, validators, audit, CLI
baseline/    VideoMAE V2 + temporal head: training, fine-tuning (LoRA / last blocks), augmentation, evaluation, scoring video files
configs/     generator presets (pilot, full, Blender evaluation, alternative backbone input size)
kaggle/      Kaggle launcher and job scripts, dataset pack and unpack tools
tools/       PR checks, analysis scripts, machine guards for long jobs, figure script
tests/       unit and integration tests
results/     text results of every run (metrics, run records, summary tables); weights and predictions are not in git
docs/        technical reference, protocols, supervisor reports, task files, archive
assets/      manifest of downloaded textures, HDRIs and meshes (the files themselves are fetched, not in git)
```

## Getting started

```bash
git clone https://github.com/xDhruboVai/physgen.git && cd physgen
python3.11 -m venv .venv && source .venv/bin/activate     # Windows: py -3.11 -m venv .venv
pip install torch                                         # pick the build for your GPU from pytorch.org
pip install -r requirements.txt && pip install pybullet   # on Windows pybullet needs a special route, see the reference
python -m physgen fetch-assets                            # restores the assets listed in assets/manifest.json
```

```bash
python -m physgen generate --config configs/pilot.yaml --split train --workers 6 --out datasets/pilot
python -m physgen validate --root datasets/pilot
python -m physgen export-features --root datasets/pilot --stride 8 --batch 16
python -m baseline train --root datasets/pilot --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out results/head
python -m baseline evaluate --root datasets/pilot --run results/head
```

Full technical reference: [docs/generator.md](docs/generator.md).

## Documentation

- [docs/README.md](docs/README.md): index of all documents.
- [docs/generator.md](docs/generator.md): technical reference (options, splits, output format, validation, performance, baseline).
- [docs/real_test_protocol.md](docs/real_test_protocol.md): annotation protocol for the real and AI-generated test set.
- [docs/supervisor/](docs/supervisor/): reports written for the supervisor (dataset card, results, shortcut audit, roadmap, progress, plan).
- [docs/HANDOFF.md](docs/HANDOFF.md): project status, where the data is, how to run jobs.
- [results/README.md](results/README.md): index of all results.

## Project status

Done: the generator, the M1 and M2 datasets (validated), frozen baselines, the three-seed comparison of LoRA, 4-block fine-tuning
and appearance augmentation, and the "before" figures on real (WISA) and AI-generated (Physion-Eval) video. Next, after the supervisor meeting of 20 December 2026: 300
AI-generated test clips from three generators (100 each, natural prompts; final choice of generators under review) plus 100 real clips selected from Physics-IQ, all annotated blind by two people, a vision-language model as an extra baseline,
and a final evaluation that reports every metric per generator to test domain generalisation, including timestamps. Training stays
synthetic only. Details: [docs/HANDOFF.md](docs/HANDOFF.md),
[docs/tasks/README.md](docs/tasks/README.md).

## Team

[xDhruboVai](https://github.com/xDhruboVai), [fatinaman](https://github.com/fatinaman),
[gourobgupta-05](https://github.com/gourobgupta-05), [maidulislam2-arch](https://github.com/maidulislam2-arch).
Contribution workflow: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

## Acknowledgements and third-party licences

- VideoMAE V2 weights: CC BY-NC 4.0; features and fine-tuned weights derived from them inherit this licence.
- Poly Haven textures and HDRIs: CC0.
- YCB object meshes (Calli et al., *The YCB Object and Model Set*): CC BY 4.0, attribution required.
- PyBullet: physics engine used for all simulations.
- Blender 4.2 LTS (Cycles): used for the second renderer.
- Physion-Eval (`PhysionLabs/Physion-Eval`): AI-generated test clips, test only, research and non-commercial use; never used for training.
- WISA-80K (`qihoo360/WISA-80K`): source of the real clips; the footage was crawled online and its licence is unclear, so research use only
  ([docs/a3/README.md](docs/a3/README.md)).
- Physics-IQ (Google DeepMind, 2025; Motamed et al., *Do generative video models understand physical principles?*): CC BY 4.0, attribution
  required; source of the 100 real clips of our own test set (not selected yet), test only.
