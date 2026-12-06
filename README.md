# physgen: physics-violation video dataset generator

Implements *Physics-Violation Dataset Generator: Design and Data Documentation* (draft v0.1).
Every scene yields a physics-compliant clip (c0) and up to three violating clips from the same
seed (c1 shadow/lighting, c2 rigid-body mechanics, c3 causality), with exact frame-level onset
and offset labels.

All tools, assets and Python packages live in the project folder (`.venv`, `third_party/`, `assets/`).

## Project status

| Milestone | State |
|---|---|
| M1 pilot (static camera, primitives, 3 scenarios, ~5k pairs) | Done, regenerated and validated on a second machine, including the Blender `test_renderer` split (regenerated on Kaggle, see `NEXT_STEPS.md` 6A); the six stride-8 baselines are evaluated on it |
| Pilot baselines at the doc's stride 8 (frozen VideoMAE V2, 3 seeds) | Done: pilot test_id AUROC 0.74 (independent) / 0.77 (pairwise) |
| Encoder fine-tuning ablation (pilot) | Done (3 seeds): test_id AUROC 0.85 against 0.74 frozen, see `results/README.md`; `test_renderer` not yet scored. LoRA / 4-block variants on the M2 subset: Kaggle smoke runs only (job 7), not yet a result |
| M2 data (all scenarios, subtype balancing) | Generated and validated locally (29,476 clips, 20,581 pairs, 0 errors; 195 Blender `test_renderer` scenes), not committed to git. Calibrated weights in `configs/full.yaml`, OOD classes checked |
| M2 frozen baselines (stride 8, 3 seeds, all splits) | Done, written up in `docs/m2_baselines.md`: test_id AUROC 0.744 (independent) / 0.757 (pairwise); hardest split is `test_ood_subtype` at 0.67 / 0.69 |
| M4 real / AI-generated test set | Annotation protocol drafted, no videos yet |

**What is left, and exactly how to do it: `NEXT_STEPS.md`** (original plan: `step2.md`).

## Data downloads

Large data is never in git (`datasets/` is ignored); every dataset can be regenerated from its configs and the generator commit.
Shared copies:

- Google Drive folder "thesis p3" (private: ask the owner for access; do not put share links in this public repository).
  It holds `job2_pilot.zip` (1.15 GB): the pilot shards job 2 needs, packed with `kaggle/job2_pack.py`.
- Private Kaggle dataset [`xdhrubo/physgen-pilot-job2`](https://www.kaggle.com/datasets/xdhrubo/physgen-pilot-job2) (access on
  request): the same pilot data for job 2, to add as notebook input on Kaggle. Instructions: `kaggle/JOB2.md`.

The packs are not ordinary zips: each shard is stored xz-compressed, and because clips of one scene share their frames before the
onset, about 16 GB of shards pack into about 1.2 GB. Unpack with `python kaggle/job2_pack.py unpack <file> <dest>`, not with unzip.
That Drive has only 4 GB in total (checked 2026-12-02); where the M2 data (about 45 GB unpacked) will be shared is not decided yet.

## Setup on a new machine

```bash
git clone https://github.com/xDhruboVai/physgen.git && cd physgen
python3.11 -m venv .venv            # Windows: py -3.11 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 20xx-50xx
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m physgen fetch-assets          # restores exactly the assets in assets/manifest.json
```

- pybullet: on Linux `pip install pybullet`. On Windows there are no wheels and building needs MSVC;
  instead extract `pybullet-3.25-py311*.conda` from conda-forge (win-64) and copy its
  `Lib/site-packages/*` into `.venv/Lib/site-packages`, plus `zlib.dll` from conda-forge `libzlib`
  (or install MSVC Build Tools and `pip install pybullet`).
- Blender 4.2 LTS (only for the Blender backend): unpack the portable build to
  `third_party/blender-4.2.23-windows-x64/` or set `renderer.blender.executable`.
- GTX 10xx (Pascal) GPUs need a cu126 torch build (`torch==2.7.1`, index `.../whl/cu126`).

## Quick start

```bash
.venv/Scripts/python -m physgen fetch-assets            # Poly Haven CC0 textures + HDRIs, procedural patterns
.venv/Scripts/python -m physgen fetch-assets --ycb 35   # optional: YCB meshes (D7 = B)
.venv/Scripts/python -m physgen preview --split train --index 0 --scenario billiards --out previews
.venv/Scripts/python -m physgen generate --config configs/pilot.yaml --split train --workers 6 --out dataset_root
.venv/Scripts/python -m physgen generate --config configs/pilot.yaml --split val --num-scenes 200 --out dataset_root
.venv/Scripts/python -m physgen validate --root dataset_root
.venv/Scripts/python -m physgen audit --root dataset_root
.venv/Scripts/python -m physgen export-features --root dataset_root --model MCG-NJU/videomae-base
.venv/Scripts/python -m physgen balance --root dataset_root --config configs/full.yaml --out weights.yaml   # subtype weights from a batch
.venv/Scripts/python tests/test_pipeline.py
```

The commands use `.venv/Scripts/python`; a global Python 3.12 with the same packages also works (the RTX 5070 Laptop
run used no venv, see `NEXT_STEPS.md`).

`generate` resumes: rerunning the same command skips scenes whose shard was committed.
Disjoint `--start` ranges can run on several machines and be merged into one `dataset_root`.

## Running long jobs on a shared laptop

`tools/guarded.py` runs any command under a thermal/power guard (suspends the process tree when the CPU or GPU is hot, on battery
or when RAM is nearly full, resumes when safe; hard limit 88 C): `python tools/guarded.py --name job1-<label> -- <command>`.
`tools/monitor.py` serves a live dashboard (GPU/CPU temperature and usage, per-job progress from `tools/jobs.json`) on
http://127.0.0.1:8765. `tools/wait_cool.py` blocks until the machine is cool. `kaggle/` holds the earlier Kaggle launcher and jobs.

## Options (every decision in the doc is a config switch)

Defaults are in `physgen/default.yaml`; a config file overrides only what it names.
Presets: `configs/pilot.yaml` (M1), `configs/full.yaml` (M2-M4), `configs/blender_eval.yaml`
(renderer transfer), `configs/vjepa2_256.yaml` (another backbone's input size).

| Doc | Choice implemented (default) | Alternatives | Config key |
|---|---|---|---|
| D1 renderer | GPU rasterizer (moderngl, own shadow pass) | Blender Cycles / EEVEE | `renderer.backend: raster \| blender` |
| D2 physics | PyBullet DIRECT, 240 Hz, 4 internal substeps | new engines plug into `physics.BACKENDS` | `physics.*` |
| D3 pairs | up to three pairs per scene | one random violation per scene | `dataset.pairs: compatible_all \| one_random` |
| D4 clip | 64 frames, 24 fps, 224 px | any frames/fps/resolution (e.g. 16 frames, 256 px) | `dataset.clip` |
| D5 timing | mixed persistent/transient per subtype | any mix | `violations.timing` |
| D6 storage | JPEG q95 frames in WebDataset tars | PNG, NPY, MP4 (+ backbone features) | `output.format`, `export-features` |
| D7 assets | procedural primitives | + YCB meshes (`mesh_fraction` 0.4) | `assets.meshes`, `assets.mesh_fraction` |
| D8 severity | subtle/clear/strong 0.3/0.4/0.3 | any mix; ranges in `violations.SEVERITY` | `violations.severity` |
| D9 camera | static (pilot) | slow orbit/pan for a fraction of scenes | `camera.moving_fraction` |
| D10 scale | `num_scenes` | | `dataset.num_scenes`, `--num-scenes` |
| D11 augmentation | motion blur + exposure baked | blur off with `motion_blur_samples: 1` | `renderer.motion_blur_samples`, `renderer.exposure_ev` |

Changing the backbone needs no regeneration when its input fits the stored frames: windows and
stride are chosen at training or feature-export time, and `export-features --model <any HF id>`
writes features to their own folder. Only a different resolution or frame rate needs `dataset.clip`.

Other switches: scenario weights (`scenarios`), subtype weights (`violations.subtypes`, 0 disables),
held-out shapes/scenarios/subtypes for the OOD splits (`splits`), onset window (`violations.onset_range`),
visibility thresholds (`validation.visibility_threshold`).

## Splits (doc 5.6)

`--split` is one of `train, val, test_id, test_ood_objects, test_ood_env, test_ood_scenario,
test_ood_subtype, test_renderer`. Seeds are disjoint per split; held-out assets are 15% of
textures, HDRIs and meshes (stable hash of the asset id). `test_renderer` uses the `test_id` seeds
and, when `configs/test_id/` exists in the same root, replays exactly the stored violations with
the configured renderer (it refuses if the regenerated scene differs from the stored one).

## Output (doc 5.5)

```
dataset_root/
  shards/<split>/shard-<run>-<k>.tar   <clip_id>.000.jpg ... <clip_id>.063.jpg, <clip_id>.json
  manifest/clips.parquet               one row per clip (all metadata; nested fields as JSON)
  manifest/pairs.parquet               one row per (c0, violating) pair
  configs/<split>/s<seed>.json         full scene config incl. chosen violations
  config-<split>.json                  the resolved generator config of each `generate` run
  splits/heldout.json                  held-out asset ids, shapes, scenarios and subtypes
  stats/                               balance tables, probes.csv
  features/<model>-w<W>-s<S>/          optional backbone features + index.parquet
  logs/                                rejected attempts and errors per run
```

Clip metadata follows doc 5.4 (`clip_id, pair_id, class, subtype, severity, timing, onset_frame,
offset_frame, frame_labels, frame_classes, involved_objects, objects, environment, light, camera,
violation_params, ...`). Intervals are half-open `[onset_frame, offset_frame)`.
Ids are `s<seed>_c<class>` and `s<seed>_c0_c<class>`; `test_renderer` ids carry the renderer
(`s<seed>_blender_c1`) because they share seeds with `test_id`.
`onset_frame` is the first frame whose pixels differ from c0; frames before it are byte-identical
to c0 (copied, and checked by V5 in `validate`).

## Violations (doc 6.3)

- c1 (`S1.1`-`S1.6`) edits only the shadow light (direction, elevation, softness) or the
  shadow-caster poses; the visible trajectories are the c0 ones.
- c2 (`S2.1`-`S2.8`) edits the simulation at the injection step and lets it continue.
  `S2.2` is an instantaneous velocity kick (a force spread over frames is absorbed by static friction).
  `S2.5` uses the velocity-boost fallback for restitution above 1.
- c3 (`S3.1`-`S3.4`) time-advances the effect trajectory (and everything it touches later) by
  delta = 4-14 frames; the interval is `[t_c - delta, t_c]`.

Scenario compatibility follows doc 6.4. Infeasible choices (e.g. no airborne object for S2.4)
are retried with other parameters or subtypes; each attempt is logged in `logs/`.

## Validation and audit (doc 9)

At generation: V1 stability, V2 penetration (5 mm), V3 visibility and readable size (14 px median),
V4 minimum motion, V5 pre-onset identity, V6 visibility per severity, V7 energy, V8 labels.
`validate` re-checks V5/V8 on the stored files, near-duplicates (V9), orphan shards and prints
class/subtype counts (V10; it warns when the subtype counts of a class differ by more than 2x, held-out subtypes and class 3 excluded). `audit` writes balance tables and runs probes P1-P6 (logistic
regression, grouped by scene) and P5b (interval duration, informational).

## Measured performance (GTX 1050 Ti PC: Ryzen 5 5600, 4 GB; RTX 5070 Laptop PC: Ryzen AI 9 HX 370, 8 GB)

Measured with `tests/benchmark.py` and the generation logs:

| Stage | Metric | GTX 1050 Ti PC | RTX 5070 Laptop PC | Kaggle (T4 x2, 4 CPU cores) |
|---|---|---|---|---|
| Simulation | c0 simulations per second, one core (64+16 frames, 960 Hz solver) | 5.3 | 8.4 | not measured |
| Rendering (raster) | frames per second, 224 px, 4 motion-blur samples | 66 | 117 | not measured |
| Rendering (Blender Cycles, 32 spp, OptiX, per-pass OIDN) | seconds per frame (+~1 s per call) | 1.5 | not yet measured | not measured |
| Writing (JPEG q95) | clips per second, one core | 44 | 76.9 | not measured |
| End to end (raster) | pairs per hour | ~6,300 (6 workers, 150 scenes in 216 s) | ~12,300 (4 workers, 1,900 train scenes in 24 min) | ~452 (llvmpipe CPU rendering, 4 workers, 200 test_id scenes in 71 min) |
| End to end (Blender, 1 worker) | seconds per scene (c0 + 3 violations) | ~245 | not yet measured | ~490 (30 scenes in 4.1 h; GPU use not verified) |
| Storage (JPEG q95) | MB per clip, frames only (on disk with tar and JSON: about 1.6) | 1.44 | 1.43 | not measured |

So the M1 pilot (~5k pairs) takes about an hour on the GTX 1050 Ti PC (2,900 raster scenes in 62 minutes, 1.28 s per scene)
and about 0.76 s per scene on the RTX 5070 Laptop (1,900 train scenes in 24 minutes), and ~26 GB per 5k scenes.

## Baseline (doc section 10)

Frozen VideoMAE V2 encoder + trainable temporal head (`baseline/`). Features are exported once per
backbone; the head sees one feature per 2 frames (tubelet) over the whole clip, assembled from the
16-frame windows, and predicts {normal, c1, c2, c3} per time step.

The first pilot export (GTX 1050 Ti) used stride 16 (non-overlapping windows) instead of the doc's stride 8: the encoder
ran at ~3.8 windows/s there, and the per-2-frame timeline keeps the same temporal resolution either way. On the
RTX 5070 Laptop the stride-8 export of the pilot (10,176 clips) took 30 minutes. Windows that end before a violating clip's
onset are copied from its c0 clip (identical frames, identical features).

```bash
.venv/Scripts/python -m physgen export-features --root datasets/pilot --stride 8 --batch 16   # VideoMAE V2-Base (--stride 16 for the first pilot numbers)
.venv/Scripts/python -m baseline train --root datasets/pilot --features OpenGVLab__VideoMAEv2-Base-w16-s8 --out results/head [--pairwise] [--seed N]
.venv/Scripts/python -m baseline evaluate --root datasets/pilot --run results/head
```

`evaluate` reports, per split: clip AUROC and accuracy, pairwise ranking accuracy (violating clip
scored above its c0 partner), 4-class macro F1, onset/offset error in frames, mean temporal IoU and
segment F1 at IoU 0.3/0.5/0.7, plus breakdowns by class, subtype, severity, scenario, timing and
camera mode. Thresholds are tuned on val. VideoMAE V2 weights (CC BY-NC 4.0) are loaded into the
built-in transformers VideoMAE model without running repository code (`tests/test_videomaev2.py`
checks the mapping against an independent reference). Fine-tuning the encoder does not fit on a 4 GB GPU.

End-to-end fine-tuning of the encoder (frozen vs fine-tuned ablation) is `baseline/finetune.py`: the last N ViT blocks
are trained in bf16 with gradient checkpointing on frames read from the shards, same head, splits and metrics. It resumes
from a checkpoint and can pause after a time limit (exit code 3):

```bash
.venv/Scripts/python -m baseline finetune --root datasets/pilot --out results/pilot_ft_u4 --unfreeze 4 --epochs 6 --max-minutes 80
.venv/Scripts/python -m baseline.aggregate --out results/summary.md "frozen=results/pilot_s8_head_s?" "fine-tuned=results/pilot_ft_u4"
```

`baseline.aggregate` prints mean ± std over seeds per split. `tests/test_finetune.py` checks the split forward against the
plain model, which blocks get gradients, the sharing of pre-onset windows, and that a training step reduces the loss.

The real / AI-generated test set needs data collected by hand; see `docs/real_test_protocol.md`.

## Pilot results

The M1 pilot dataset (`docs/pilot/dataset_card.md`) and baseline results (`results/README.md`). The pilot was first built on
a GTX 1050 Ti (stride 16, single seed) and then regenerated on an RTX 5070 Laptop (same seeds, `validate` 0 errors, counts
within one clip per cell, probes at chance). Frozen VideoMAE V2 + temporal head at the doc's stride 8, 3 seeds, test_id:

| Head | AUROC | Ranking acc | 4-class F1 | Segment F1@0.5 |
|---|---|---|---|---|
| independent | 0.739 ± 0.014 | 0.762 ± 0.028 | 0.577 ± 0.014 | 0.385 ± 0.018 |
| + pairwise loss | 0.773 ± 0.008 | 0.834 ± 0.011 | 0.601 ± 0.005 | 0.301 ± 0.014 |

The pairwise loss improves detection and ranking and costs temporal localisation. Among the OOD splits, unseen objects and
zero-shot subtypes are the hardest. Per-class, per-subtype and per-severity breakdowns are in each run's `metrics.md`; details
in `results/README.md` and `results/pilot_s8_summary.md`.

## Known limits and open items

- Physics backends: only PyBullet is implemented; the operations c2 needs are isolated in
  `physics.PyBulletBackend` so MuJoCo can be added as another class.
- S2.6 (mass inconsistency) is only detectable when the masses were observable earlier in the clip;
  results per subtype will show this. c3 strikers still react at `t_c` (doc 13, open item).
- Some subtypes are rarely feasible in some scenarios (S2.4, S2.5, S2.6); check `validate` counts
  and run `python -m physgen balance --root <batch> --config <cfg> --out weights.yaml`, which suggests updated
  `violations.subtypes` weights from the counts of a generated batch (calibrate on 300-400 scenes, repeat 2-3 times).
- `audit` P3 (4-class) and P5b sit above chance because c3 exists only in some scenarios and its
  interval is short by definition; P5 (onset only) should stay near chance.
- The Blender backend approximates S1.6 by changing the light size per frame; with EEVEE, c1
  direction edits use a negative light and are approximate.
- pybullet has no Windows pip wheels; it was copied into `.venv` from the conda-forge build.
