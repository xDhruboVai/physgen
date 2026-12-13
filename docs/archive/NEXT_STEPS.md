# Next steps: hand-off for whoever continues the thesis dataset work

Read this together with `README.md` (how the tool works), `step2.md` (the original stage plan, still valid), `results/README.md`
(numbers) and `docs/pilot/dataset_card.md`. This file says what is **done**, what is **not**, and exactly how to do each remaining
piece. State of the repo when this was written: branch `main`, everything described as "done" is pushed.

## 1. Status at a glance

| Stage (from `step2.md`) | Status | Notes |
|---|---|---|
| 1. Setup of the new machine | **Done** | RTX 5070 Laptop (8 GB). Tests pass, benchmark in README. |
| 2. Reproduce the pilot (M1) | **Done** | 7 raster splits regenerated and validated; the Blender `test_renderer` split (30 scenes) was regenerated on Kaggle on 2026-12-02 (6A). Baselines evaluated on `test_renderer`. |
| 3. Pilot baselines at stride 8, 3 seeds | **Done** | Independent and pairwise heads, `results/pilot_s8_*`, summary in `results/README.md`. |
| 4. Encoder fine-tuning ablation | **Done** (3 seeds, `test_renderer` not scored) | `results/pilot_ft_u4*`, `results/pilot_ft_summary.md`. On a Kaggle T4: about 40 min per epoch, peak GPU memory 2.1 GB. |
| 5. Generator improvements (subtype balance, OOD classes) | **Done (job 3)** | Calibrated weights are in `configs/full.yaml`; OOD classes checked. Results in section 6C. |
| 6. Milestone M2 data | **Generated locally** (audit + card done; data not committed) | `datasets/m2`, see `docs/job6_plan.md` |
| 7. M2 baselines and write-up | **Baselines done and written up** (3 seeds, stride 8, all splits): `docs/m2_baselines.md` | `results/m2_s8_*`, `results/m2_s8_summary.md` |
| 7b. Fine-tuning on M2 (job 7) | **In progress** (Kaggle) | Smoke run done (`results/kaggle_job7_smoke/`). Full runs on a 2,000-scene subset: LoRA last 4 blocks seed 0 (`gourobg/physgen-job7`) and 4-block seed 0 (`maidul619/physgen-job7-u4`) queued/running as of 6 December. LoRA seed 0 finished 7 December. Seeds 1-2 and the frozen head on the same subset (job 8) are assigned to Gourob and Maidul in `docs/kaggle_work_split.md`. See `docs/job7_m2_finetune.md`. The private datasets and tokens are never committed (`.env*` is ignored). |
| Real / AI-generated test set | **Not started** | Needs people: `docs/real_test_protocol.md`. |

## 1b. Work plan: rounds, owners, dependencies

**Jobs 1 and 3 are done and closed (2026-12-02); job 2 is done (2026-12-03) except scoring `test_renderer`. Open: jobs 4, 5 and 6.**

The six jobs of section 6 (6A-6E, and 6F as a separate item), in the order they can run. Jobs in the same round do not depend
on each other and can run at the same time on different machines. K = Kaggle, C = Colab (a T4 GPU), PC = the laptop.
Kaggle/Colab facts are in `docs/` notes and the Kaggle launcher `kaggle/`; Colab was not measured, it is inferred from Kaggle.

| Round | Job | What | Owner | Where | Depends on |
|---|---|---|---|---|---|
| 1 | 1 | Blender `test_renderer` split on the pilot (30 scenes, 6A). **Done** 2026-12-02 | Gourob | K/C | pilot `configs/test_id/` |
| 1 | 2 | Encoder fine-tuning ablation (6B) | Maidul | K/C | [private Kaggle dataset](https://www.kaggle.com/datasets/xdhrubo/physgen-pilot-job2), see `kaggle/JOB2.md` (copy as `job2_pilot.zip` in the shared Drive folder, README "Data downloads") |
| 1 | 3 | Generator fixes: subtype balance + OOD classes (6C) | Dhrubo | PC | nothing |
| 2 | 4 | M2 raster generation, all splits except Blender (6D) | Dhrubo | PC | **3** (final weights pushed in `configs/full.yaml`) |
| 3 | 5 | M2 Blender `test_renderer` split, 200 scenes (6D) | Aman | K/C | **4** (its `test_id` split: Blender replays the stored `test_id` scenes) and 3 |
| 4 | 6 | M2 features, baselines, write-up (6E) | Dhrubo | PC | **4** and **5** (data); **2** (fine-tuning code, if the fine-tuned model is retrained on M2) |

Why these places: raster generation needs a fast local GPU (Kaggle measured about 445 pairs/h, the laptop about 12,500/h), so
job 4 cannot run on Kaggle/Colab. Blender renders on Kaggle's T4 machines (about 490 s per scene, GPU use not verified, see 6A; so 200 scenes are about
27 h; split them into `--start` ranges across sessions), so job 5 belongs there. The M2 shards (about 45 GB) do not fit
Kaggle's 20 GB output, so job 6 stays on the PC.

Unassigned and independent of every job: the real / AI-generated test set (6F, needs people, protocol in `docs/real_test_protocol.md`),
and the final documentation (6G, after round 4).

Rules for the laptop only: the thermal guard and dashboard (section 3) apply to the PC. They are not needed on Kaggle or Colab.
Do not edit `physgen/` on the PC while a generation run is going (section 3); jobs 1, 2, 5 on K/C are not affected.

## 2. What was done and measured

### Machine and software (the machine this was run on)

- Laptop: Ryzen AI 9 HX 370 (12 cores / 24 threads), 31 GB RAM, RTX 5070 Laptop GPU 8 GB, Windows 11.
- **No venv was used.** Global Python 3.12.10 with: torch 2.11.0+cu128, transformers 5.24.1, numpy 2.5.5, pandas 3.1.1,
  scikit-learn 1.9.1, pyarrow 26. Installed for this project (wheels only): moderngl, opencv-python-headless, imageio,
  imageio-ffmpeg, trimesh, zstandard, tabulate. The code needed **no changes** for Python 3.12 / transformers 5 / pandas 3
  (only `tests/test_baseline.py` was fixed: it now creates `third_party/tmp` itself).
- pybullet has no Windows wheel. It was taken from conda-forge (`pybullet-3.25-np2py312h0629aa4_6.conda`, win-64, numpy-2 build)
  plus `zlib.dll` from `libzlib-1.3.2-hfd05255_3.conda`; the `.conda` files are zip archives holding a `pkg-*.tar.zst`; the
  contents of `Lib/site-packages/` and `zlib.dll` were copied next to the other packages. On Python 3.11 / Linux just
  `pip install pybullet`. `python -c "import pybullet"` must print the build line.
- Blender 4.2.23 LTS portable (sha256 of the zip `82e791475779a7342424a480bdde9a20b43710da9264c60346125aa16cd910cb`, from
  download.blender.org) unpacked to `third_party/blender-4.2.23-windows-x64/` (git-ignored). It starts (`--version` works), but a
  Cycles/OptiX render on this GPU has **not been tried**.
- Assets: `python -m physgen fetch-assets` restored all 243 manifest entries (Poly Haven textures/HDRIs, procedural patterns,
  35 YCB meshes with VHACD collision hulls). Slow part: downloading and convex-decomposing the YCB meshes, one mesh at a time on a single core (tens of minutes in total; it can be sped up by running `physgen.meshes.ycb_one` for different meshes in parallel processes).
- VideoMAE V2 weights are downloaded by the code into `third_party/hf-cache/` (safetensors only, no repository code).

### Tests (all pass)

`tests/test_pipeline.py`, `tests/test_baseline.py`, `tests/test_videomaev2.py` (max abs difference to the reference forward
4.8e-7 on transformers 5), `tests/test_finetune.py` (new, CPU, tiny random VideoMAE). Run all four before every push.

### Benchmark (`tests/benchmark.py`, table in `README.md`)

Simulation 8.4 c0 sims/s per core (old PC 5.3), raster 117 frames/s (66), JPEG encoding 76.9 clips/s (44), 1.43 MB/clip.
Blender speed and end-to-end numbers on this GPU were not measured.

### Pilot reproduction (stage 2)

- Generated from commit `349f059` (every clip records it; `physgen/` has not changed since `7458069`), 4 workers,
  about 12,500 pairs/hour. `python -m physgen validate`: **10,176 clips, 7,276 pairs, 0 errors, 0 warnings**.
- Counts vs `docs/pilot/dataset_card.md`: identical except two cells off by one clip (train class 2: 1,816 vs 1,817;
  test_ood_scenario class 2: 141 vs 140); `step2.md` expects such small differences, because whether a subtle violation passes the V6 visibility check depends on rendered pixels (not investigated further). The missing 114 clips of
  the card's 10,290 are exactly the Blender `test_renderer` split.
- `python -m physgen audit`: all binary probes (P1-P6) at 0.4998-0.5011, 4-class probes within 0.011 of the old values
  (`datasets/pilot/stats/probes.csv` vs `docs/pilot/probes.csv`). No shortcut found.
- Data live in `datasets/pilot` (16 GB, not in git). It is a pure function of (seed, generator code, asset manifest), so it can
  be regenerated with the commands in `step2.md` stage 2.

### Stride-8 baselines (stage 3)

- `export-features --stride 8 --batch 16`: 10,176 clips in about 30 minutes, features 838 MB in
  `datasets/pilot/features/OpenGVLab__VideoMAEv2-Base-w16-s8/`.
- Six heads (independent and `--pairwise`, seeds 0-2) trained and evaluated in about 8 minutes in total. Results (mean ± std
  over 3 seeds, test_id): independent AUROC 0.739 ± 0.014, segment F1@0.5 0.385 ± 0.018; pairwise AUROC 0.773 ± 0.008,
  ranking accuracy 0.834 ± 0.011, segment F1@0.5 0.301 ± 0.014. Same conclusions as at stride 16: the pairwise loss helps
  detection/ranking and hurts temporal boundaries. All splits and std: `results/pilot_s8_summary.md`.

### Code added

- `baseline/finetune.py` + `python -m baseline finetune ...` (stage 4, see 6B), `tests/test_finetune.py`.
- `baseline/aggregate.py`: `python -m baseline.aggregate --out FILE "label=results/glob*" ...` (mean ± std per split).
- `baseline/train.py` refactored: `tune_thresholds()` and `report()` are shared by the frozen and fine-tuned models.

## 3. Working on a laptop: protect the hardware

This was run on a shared laptop, and the GPU reached 76-79 °C under feature export and head training. If you use a
laptop (or share the machine):

- Run heavy jobs **on AC power only**; keep RAM under about 80% and the GPU under 79 °C (stop, wait until it is below
  about 66 °C, resume). Never let one GPU job run more than about 90 minutes without a pause if the machine is shared.
- All long jobs here resume: `generate` skips committed scenes, `export-features` skips finished shards, `baseline finetune`
  resumes from `out/ckpt.pt` and has `--max-minutes` / `--stop-file` (exit code 3 means "paused, rerun the same command").
  So the pattern is: run, stop on heat or time, cool down, rerun the identical command.
- Use `tools/guarded.py` (see README, "Running long jobs on a shared laptop") and the dashboard `tools/monitor.py`; limits used: pause CPU 75 C / GPU 83-84 C, resume CPU 70 C / GPU 74-76 C, hard limit 88 C. CPU boost was disabled (`powercfg ... PERFBOOSTMODE 0`) because it made the CPU spike 15 C in seconds; the original value was 2.
- The older, manual version of such a guard: a bash loop that starts the job in the background, polls
  `nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits` every 10-15 s, and `taskkill //F //T //PID <pid>` at
  79 °C or when `(Get-CimInstance Win32_Battery).BatteryStatus` is not 2 (AC), then waits for < 66 °C and restarts.
- Use at most about 4-6 raster workers. During generation total CPU load was 70-97% (shared with another job), `nvidia-smi` showed almost no GPU use for the raster renderer, yet the GPU temperature still rose to 69-76 °C.
- Do not commit changes under `physgen/` while a generation run is in progress: each clip records the generator commit and
  adds `-dirty` if `physgen/` has uncommitted changes. Changes elsewhere (baseline/, docs) do not matter.

## 4. Rules from `step2.md` that still apply

- Commit as the repository owner's git identity, no "Co-Authored-By" lines; push to `origin main` after each stage.
- Never `trust_remote_code`; VideoMAE V2 goes through `physgen.features.load_videomaev2`.
- Do not change defaults taken from the design doc: add options as config switches.
- Generate data only from a clean, pushed commit. Large outputs (`datasets/`, `*.pt`, predictions) stay out of git.
- Ask before deleting things you did not create or before a single step of more than about 24 hours of compute.

## 5. Practical notes and pitfalls

- Console output on Windows can mangle "±" unless `PYTHONUTF8=1`; the files themselves are UTF-8.
- The Hugging Face cache warns about symlinks on Windows; harmless.
- `baseline train --features` defaults to the stride-16 export name; for stride 8 pass
  `--features OpenGVLab__VideoMAEv2-Base-w16-s8` (the folder name under `datasets/<root>/features/`).
- `python -m physgen audit` rebuilds the manifests and takes a few minutes of CPU; `validate` a few minutes.
- Probe numbers must stay near 0.5 for c0-vs-violating. If one does not, fix the generator and regenerate before training.

## 6. Remaining work, in order

### 6A. Finish the pilot: Blender renderer split (done on Kaggle, 2026-12-02: about 5.4 h)

Generated on Kaggle on 2026-12-02 and merged on the laptop (results below). Needs the pilot root (or regenerate it, commands below). The split replays the stored `test_id` violations
with Cycles, so `datasets/pilot/configs/test_id/` must exist.

```bash
python -m physgen generate --config configs/pilot.yaml --split test_renderer --renderer blender --num-scenes 30 --workers 1 --out datasets/pilot
python -m physgen validate --root datasets/pilot
python -m physgen export-features --root datasets/pilot --stride 8 --batch 16        # only the new shards are exported
# then re-evaluate every run so test_renderer appears:
python -m baseline evaluate --root datasets/pilot --run results/pilot_s8_head_s0     # also _s1, _s2 and the 3 pairwise runs
python -m baseline.aggregate --out results/pilot_s8_summary.md "stride 8, independent=results/pilot_s8_head_s?" "stride 8, pairwise=results/pilot_s8_pairwise_s?" "stride 16, independent (old PC)=results/pilot_head" "stride 16, pairwise (old PC)=results/pilot_head_pairwise"
```

First run 1-2 scenes (`--num-scenes 2`) to measure seconds per scene (old PC about 245 s per scene with 3 violations) and check that
OptiX works (`renderer.blender.device: OPTIX` in `physgen/default.yaml`; fall back to `CUDA` if the driver/Blender combination
rejects it, and note that in the README). Regenerate `docs/pilot/dataset_card.md` with
`python -m physgen card --root datasets/pilot` and compare with the committed card. Expected: 30/30/30/24 clips in
`test_renderer` as in the original card (small differences are acceptable; report them).

**Running it on Kaggle.** The job file is `kaggle/job4.py` (named before the job numbering of section 1b; `kaggle/CURRENT` points to it).
Push it with the local helper `kaggle/push.py`, for example `python kaggle/push.py --account ~/.kaggle-gourob --user NAME push`, then
`... status`, `... logs -f` and `... output --out results/kaggle`. A teammate's token goes in its own folder as `access_token`
(chmod 600); the helper refuses to push if the token resolves to a different account than `--user`. Measured runtime: 71 min
for test_id plus 4.1 h for 30 Blender scenes at about 490 s/scene on a T4. The account must be phone-verified (GPU and internet).

**Result (Kaggle, 2026-12-02).** Notebook `gourobg/physgen-6a` (Gourob's account), pushed with `kaggle/push.py`, T4 x2 accelerator,
`kaggle/job4.py`, generator commit `b467847` (clean). Setup about 6.5 min (apt, pip, fetch-assets 243/243, Blender 4.2.23 download).
`test_id` (200 scenes, raster on the Kaggle CPU, Mesa llvmpipe, 4 workers): 733 clips, 0 failed, 4,244 s (71 min), about 452 pairs/h.
`test_renderer` (30 scenes, Cycles, 1 worker): 114 clips, 0 failed, 14,715 s (4.1 h), about 490 s per scene. Total about 5.4 h;
output 1.3 GB (3 test_id shards and 1 test_renderer shard of 160 MB). `validate`: 847 clips, 617 pairs, 0 errors, 2 warnings (V10 subtype
balance, class 1 4.0x, class 2 9.9x; expected, the pilot uses the old `pilot.yaml` subtype weights and V10 is meant for `full.yaml`
train batches). Clips per class: test_id 200/200/192/141, test_renderer 30/30/30/24, identical to `docs/pilot/dataset_card.md`. Every
`test_renderer` scene seed is one of the `test_id` seeds; subtype, severity, scenario and offset match the raster clip of the same scene
and class for all 114 clips; all clips have 64 frames; shards and manifest list the same 847 clips.

Two differences from the raster split:
1. `onset_frame` is the first frame whose rendered pixels differ from the c0 clip (`physgen/pipeline.py`, about lines 243-246), so it
   depends on the renderer. In 13 of 114 Blender clips it is earlier than in the raster clip of the same scene: by 1-2 frames for 11
   clips (S3.1, S2.6, S2.1, S1.3 transient) and by 15 and 27 frames for two persistent S1.3 clips (Cycles soft shadows change pixels
   earlier). Renderer-gap comparisons must therefore use each clip's own labels, not the `test_id` labels.
2. The card lists asset manifest hash `f54d6907c8ea`; these clips record `15d8792e5de9`, the sha1[:12] of the committed
   `assets/manifest.json` (unchanged since the first commit 8890b78). The card's hash is that of the same file with Windows line
   endings (verified on the laptop: converting CRLF to LF turns `f54d6907c8ea` into `15d8792e5de9`). The assets are identical (fetch-assets restored all 243 entries).

Not verified: whether Cycles used the T4. `physgen/render/blender_worker.py` (lines 34-39) enables only devices of the configured type
(OPTIX) and sets `cycles.device = "GPU"`; if no OptiX device is found Cycles renders on the CPU without a message, and the log does not
say which. 490 s per scene on a T4 against about 245 s on the old GTX 1050 Ti PC suggests a CPU fallback or the per-pass OIDN denoise on
Kaggle's 4 CPU cores. The worker now prints the device it used, or why it
fell back to the CPU (commit `9922817`, added after this run). Still open: confirm it on a Kaggle run before job 5.

**Finished on the laptop (2026-12-02).** The Kaggle files were merged into `datasets/pilot`; `validate`: 10,290 clips, 7,360
pairs, 0 errors, 2 warnings (V10, as above). Features exported and the six stride-8 runs re-evaluated; `test_renderer` AUROC
0.719 ± 0.018 (independent) / 0.727 ± 0.011 (pairwise), all splits in `results/pilot_s8_summary.md`. `docs/pilot/dataset_card.md`
was regenerated (a few cells differ by one or two clips from the old PC's card). **Job 1 is closed.**

### 6B. Encoder fine-tuning ablation (stage 4)  (estimate 2-4 GPU hours, not measured)

**Update 2026-12-03:** the runs (`--unfreeze 4 --epochs 6`, seeds 0, 1, 2, Kaggle T4) completed without code changes:
3.7 to 4.3 h of training per seed, peak GPU memory 2.1 GB. Results: `results/README.md` and `results/pilot_ft_u4*/`.
Still open: scoring `test_renderer`, which needs `job1_test_renderer.pack` and a saved checkpoint. The text below is the
original hand-off, written before those runs.

Pilot data for this job: uploaded to the private Kaggle dataset https://www.kaggle.com/datasets/xdhrubo/physgen-pilot-job2 (ask the owner for access).
Step-by-step instructions: `kaggle/JOB2.md`.

`baseline/finetune.py` is implemented but has **only been tested on a tiny random model on CPU**. Expect to debug on the first
real run (VRAM, speed). Design: frames are read from the WebDataset shards, 16-frame windows at stride 8, the frozen first
`12 - unfreeze` ViT blocks run in bf16 without gradients, the last `--unfreeze` blocks (default 4) and the final norm are trained
with bf16 autocast and gradient checkpointing, windows identical between a violating clip and its c0 partner (before the onset)
are encoded once, the same `TemporalHead` is on top, thresholds are tuned on val, and metrics are written by the same
`report()` as the frozen model.

```bash
# 1. smoke test, minutes: one epoch on 20 scenes, check memory (nvidia-smi) and seconds per step
python -m baseline finetune --root datasets/pilot --out results/ft_smoke --unfreeze 4 --epochs 1 --max-train-scenes 20
# 2. real run, resumable; exit code 3 = paused, rerun the same line to continue
python -m baseline finetune --root datasets/pilot --out results/pilot_ft_u4 --unfreeze 4 --epochs 6 --max-minutes 80
# optional ablations: --unfreeze 2 | 12, --pairwise, --lr-backbone 1e-5, --seed 1 and 2 for error bars
```

If it runs out of memory: `--scenes-per-step 1 --accum 4`, then `--unfreeze 2`. Report what was actually used
(`run.json` stores unfreeze, lrs, epochs, training minutes, trainable parameter count). Epoch time is probably dominated by JPEG decoding
(4 threads) plus up to 7 encoder windows per clip (not measured); if a single epoch takes more than about 40 minutes, train on a subset of
scenes (`--max-train-scenes`) and say so. Compare frozen vs fine-tuned with `baseline.aggregate` (same splits, same metrics).
Things not yet verified in this code: the resume path after a mid-epoch pause, `--eval-only`, and scoring all splits at the end
(it is not resumable; budget the time). Add a short section to `results/README.md` with the side-by-side table.

### 6C. Generator improvements (stage 5)

1. **Subtype balance.** In the pilot, per-class subtype counts differ up to about 5x (counts over all splits of the pilot; c2: S2.2 742 / S2.3 726 vs S2.4 148 /
   S2.5 201 / S2.6 179; c1: S1.1 721 vs S1.6 201; S1.5 and S2.7 are held-out subtypes that exist only in
   `test_ood_subtype`, so leave them out of this comparison). Required: per-class subtype counts within about 2x of each other. Mechanism in
   the code: `pipeline.generate_scene` draws, per class, a weighted random order of the allowed subtypes
   (`violations.subtypes` weights) and gives each subtype up to three tries, so subtypes that are often infeasible (S2.4 needs an
   airborne object, S2.5, S2.6, S1.6) lose. **Done:** `physgen/balance.py`, the command
   `python -m physgen balance --root <dir with a generated batch> [--target-ratio 2]` that reads the per-class subtype counts of
   the manifest and prints/writes updated `violations.subtypes` weights (multiplicative update, w <- w * (target/observed)^0.7,
   clipped to [0.1, 20]), then generate a 300-400 scene batch with `configs/full.yaml`, recalibrate, repeat 2-3 times, and put the
   final weights in `configs/full.yaml`. The unit tests (`test_balance_*` in `tests/test_pipeline.py`) and the V10 warning in `validate` exist. **Calibration result (4 batches of 350 `full.yaml` train scenes, 2026-12-02):** class 1 / class 2 subtype-count ratio 3.4x / 9.1x
   (pilot weights) -> 1.46x / 3.95x -> 1.27x / 2.30x -> **1.25x / 1.96x** (batch 4, both within the 2x target; `validate` 0 errors, 0
   warnings). The weights that produced batch 4 are the final ones in `configs/full.yaml`. Each batch took about 11 min on the laptop.
   The V10 warning can still fire on small OOD batches (40 scenes per split, scenarios restricted); it is meant for the train split. Notes: c3 has exactly one subtype per scenario (`sampler.SCENARIOS`), so c3 balance is controlled by the
   scenario weights; held-out subtypes (S1.5, S2.7, S3.3) appear only in `test_ood_subtype`; keep defaults of `default.yaml`
   unchanged (the new weights go in `full.yaml`).
2. **OOD classes.** In the pilot `test_ood_subtype` had no c3 because stack (the S3.3 scenario) was disabled; `configs/full.yaml`
   enables it. Generate ~40 scenes of every OOD split with `configs/full.yaml` and confirm each split has all classes the design
   allows. Known by design: `projectile_bin` (held out for `test_ood_scenario`) has no c3 pair, so `test_ood_scenario` has c1/c2
   only; document that in the card.

**OOD check result (40 scenes per OOD split, `full.yaml`, `validate` 0 errors):** pairs per class c1 / c2 / c3: test_ood_env 39 / 34 / 24,
   test_ood_objects 40 / 28 / 20, test_ood_scenario 40 / 37 / **0** (by design: only `projectile_bin`, which has no c3), test_ood_subtype
   34 / 30 / 11 (S1.5, S2.7 and S3.3; c3 now exists because stack is enabled). Document the missing c3 in `test_ood_scenario` in the M2 card.

Do not edit `physgen/` while a generation run is going (section 3). Commit and push stage 5 before generating M2.

### 6D. Milestone M2 data (stage 6)  (estimate: raster 2-4 h, Blender several hours, mostly unattended)

Follow `step2.md` stage 6. Concretely:

```bash
# preview first (contact-sheet PNGs in previews/): a few scenes per scenario, check moving cameras keep objects in view
python -m physgen preview --config configs/full.yaml --scenario billiards --index 0 --out previews     # repeat for all 7 scenarios and several indices
R=datasets/m2; C=configs/full.yaml
python -m physgen generate --config $C --split train             --num-scenes 6500 --workers 4 --out $R
python -m physgen generate --config $C --split val               --num-scenes 500  --workers 4 --out $R
python -m physgen generate --config $C --split test_id           --num-scenes 500  --workers 4 --out $R
python -m physgen generate --config $C --split test_ood_objects  --num-scenes 300  --workers 4 --out $R
python -m physgen generate --config $C --split test_ood_env      --num-scenes 300  --workers 4 --out $R
python -m physgen generate --config $C --split test_ood_scenario --num-scenes 300  --workers 4 --out $R
python -m physgen generate --config $C --split test_ood_subtype  --num-scenes 300  --workers 4 --out $R
python -m physgen generate --config $C --split test_renderer --renderer blender --num-scenes 200 --workers 1 --out $R   # last, slowest
python -m physgen validate --root $R        # must report 0 errors
python -m physgen audit --root $R           # c0-vs-violating probes near 0.5; if one is not, fix the generator and regenerate
python -m physgen card --root $R            # then copy card, stats/probes.csv, stats/balance.md, the config and splits/heldout.json into docs/m2/
```

Throughput on the laptop used so far (pilot scenes): about 12,500 pairs/hour with 4 workers; YCB meshes and moving cameras will
slow it down, so measure on the first few hundred scenes. Run each split in a separate command (they resume). M2 is about 20k
pairs, roughly 30,000+ clips and on the order of 45 GB of shards (estimate from the pilot's 1.56 MB per clip on disk), so check free disk first. Do not start M2 before 6C is pushed.

### 6E. M2 baselines and write-up (stage 7)  (estimate 3-6 h)

Features at stride 8 for M2 (the pilot took 30 minutes for 10,176 clips; expect about 1.5-2 h), frozen heads independent and pairwise with 3 seeds, the
fine-tuned model from 6B (retrain on M2 if time allows; otherwise say it was the pilot's), all evaluated on every M2 split. Write
in `results/README.md`: tables per split, breakdowns by class, subtype, severity, scenario, camera mode, short observations (what
is hard, OOD and renderer gaps, effect of each ablation); turn the README "Pilot results" section into a general results
summary. `python -m baseline.aggregate` produces the mean ± std tables.

### 6F. Real / AI-generated test set (outside the code)

`docs/real_test_protocol.md` has the annotation protocol; it needs videos collected by hand and two annotators. The roadmap
(`docs/supervisor/06_roadmap.md`) lists questions for the supervisor that are still open: report 4-class results per scenario
too (c3 exists only where there is a cause and an effect), whether commercial AI-generated videos are acceptable if model,
version and prompt are recorded, who the second annotator is, and whether ~20k pairs is the right M2 size (the design doc's
option C is 50k+).

### 6G. Final documentation

Update `README.md` (results summary, performance table with Blender numbers), regenerate the dataset card for M2, update
`docs/supervisor/*` numbers, and keep `results/README.md` reproducible (commands at the bottom).

## 7. Where things are

| Path | What |
|---|---|
| `physgen/` | generator, validators, audit, features export, CLI (`python -m physgen ...`) |
| `baseline/` | frozen head (`train.py`), fine-tuning (`finetune.py`), metrics, aggregation (`aggregate.py`) |
| `configs/` | `pilot.yaml` (M1), `full.yaml` (M2-M4), `blender_eval.yaml`, `vjepa2_256.yaml` |
| `datasets/pilot/` | regenerated pilot (not in git; 16 GB incl. 838 MB of features) |
| `results/` | `pilot_head*` (old PC, stride 16), `pilot_s8_*` (new PC, stride 8, three seeds), `README.md`, `pilot_s8_summary.md` |
| `docs/pilot/`, `docs/supervisor/` | pilot dataset card, probes, supervisor materials, roadmap |
| `third_party/` | Blender, Hugging Face cache (git-ignored) |
