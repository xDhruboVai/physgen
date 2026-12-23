# Aman's tasks (RTX 5060 locally, Kaggle as spare)

Read [../HANDOFF.md](../HANDOFF.md) first. Run things on the 5060; use Kaggle only if the machine is busy or too slow.

Hand in every task as a pull request: follow [../CONTRIBUTING.md](../CONTRIBUTING.md) (branch, `tools/check_pr.py`, PR template).

## A1. Set up and get the data — DONE

Python 3.11 or 3.12. RTX 50 cards need a CUDA 12.8 build of torch.

```bash
git clone https://github.com/xDhruboVai/physgen.git && cd physgen
python -m venv .venv
.venv/Scripts/activate                       # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt kaggle psutil pytest
pytest tests/test_baseline.py tests/test_finetune.py tests/test_score.py tests/test_videomaev2.py
```

Then download and unpack as in section 4 of the handoff. You need about 65 GB free (14 GB download, 46 GB unpacked).
If disk is short, `m2_subset.pack` is enough for fine-tuning on 2,000 scenes (A6), but A2 and A9 need the full set.
You do not need `pybullet` or Blender unless you generate new data.

For long runs on a laptop use the thermal guard: `python tools/guarded.py --name <label> -- <command>`.

## A2. Frozen heads on the same 2,000 scenes (short: the features are already in `m2_extras.pack`) — DONE

```bash
python -m baseline train --root datasets/m2 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --max-train-scenes 2000 --seed 0 --out results/m2sub_s8_head_s0
python -m baseline train --root datasets/m2 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --max-train-scenes 2000 --seed 0 --pairwise --out results/m2sub_s8_pairwise_s0
```

Repeat for seeds 1 and 2. `train` only saves the model: score each run (this writes `metrics.json`), then aggregate:

```bash
python -m baseline evaluate --root datasets/m2 --run results/m2sub_s8_head_s0     # likewise for the other five runs
python -m baseline.aggregate --out results/m2sub_s8_summary.md "independent=results/m2sub_s8_head_s?" "pairwise=results/m2sub_s8_pairwise_s?"
```

Run this on the restored full `datasets/m2` (not the subset root). Push the text results. This replaced the Kaggle `job8.py` (now in `kaggle/archive/`).

## A3. Real and AI-generated video — DONE

- Real: WISA-80K. Keep rigid body, collision and elastic motion with a static camera; spot-check that clips are real camera
  footage; cut to about 2.7 s. In the first video zip 138 of 636 videos were in those categories, 114 with no camera motion,
  so about 1,000 clips needs around 9 zips (about 33 GB). Check the licence.
- AI: Physion-Eval (test only, never trained on; read its terms). Find the WISA / EPIC-KITCHENS videos its clips were
  generated from and exclude them from training.
- Split the real clips into a training part and a held-out test part **before** anything trains on them. Write down which
  clips are used and excluded.

## A4. "Before" figures (no changes to the models) — DONE

Result: `results/a4_before_summary.md` (table), `results/score_{real,ai}_<run>/` (`summary.json`, `scores.csv`). Maidul's 4-block seed 0 is the last row: real false alarms 0.492, AI AUROC 0.571 (`results/score_*_unfreeze4_s0/summary.json`). Folders were built with `tools/a4_prepare_eval.py`; the table with `tools/a4_summary.py`.

Maidul's 4-block seed 0 weights are in release `weights-m2_unfreeze4_s0`:
`gh release download weights-m2_unfreeze4_s0 -D results/kaggle_job7_unfreeze4_s0/m2_unfreeze4_s0/`. Score it like the rows
below and add it to the summary.

```bash
python -m baseline score --run results/m2_s8_head_s0 --videos <real test folder> --out results/score_real_head_s0 --all-clean
python -m baseline score --run results/m2_s8_head_s0 --videos <ai folder> --labels <ai folder>/labels.csv --out results/score_ai_head_s0
```

Do it for the frozen heads (3 seeds) and the LoRA run (`results/kaggle_job7_lora8_last4_s0/m2_lora8_last4_s0`, weights from
`m2_extras.pack`), plus Maidul's 4-block seed 0. Record these before changing anything about training: without them no
improvement can be shown.

## A5. Augmentation (needs new code) — DONE; two things only you can answer

1. ~~Probe settings~~ DONE. The original script was never committed; Dhrubo rebuilt it as `tools/a5_aug_probes.py`. The settings
   of `results/m2_aug_probes.csv` are: train split, 2,000 clips, seed 0 (also the augmentation seed, epoch 0), strength 1.0.
   With them the script reproduces 23 of the 24 values (every non-empty cell of the four metric columns) exactly
   (`results/m2_aug_probes_check.csv`). The 24th, the augmented P6 four-class value, is 0.2614 instead of 0.2645: the original took P6's byte sizes from the stored, unaugmented JPEGs;
   the rebuilt script re-encodes the augmented frames. Dhrubo may decide whether to keep the rebuilt script (done here) or
   add the original.
2. ~~Write down the `--aug-strength` used for A6~~ DONE: A6 (`results/m2_lora_aug_s2`) used `--aug-strength` 1.0. The command had
   `--augment` and no `--aug-strength`, and the option's default has been 1.0 since the commit that added it (`eff8dfa`,
   `baseline/__main__.py`). Its `run.json` predates the `augment` / `aug_strength` fields, so it does not show this.

```bash
python tools/a5_aug_probes.py --root datasets/m2 --split train --max-clips 2000 --seed 0 --strength 1.0 --out results/m2_aug_probes_check.csv
```

Colour, blur, noise and compression augmentation in `baseline/finetune.py`, behind an option, **identical for the violating
clip and its compliant partner** and never creating or hiding a violation. Check that the encoding shared between the two
clips before the onset still holds. Add a test, run the shortcut probes, add `kaggle/job9*.py` files for seeds 0 and 1
(copy `job7_lora4_s1.py` and `job7.py`), push, and tell Gourob and Maidul the file names.

## A6. Augmented LoRA run, seed 2 (locally) — DONE

```bash
python -m baseline finetune --root datasets/m2 --out results/m2_lora_aug_s2 --lora 8 --lora-blocks 4 --epochs 6 --max-train-scenes 2000 --seed 2 --augment
```

Run with `--aug-strength` 1.0 (the default). The run was done in chunks of `--max-minutes 80` with `PHYSGEN_VRAM_GB=6.5`.

Stop and resume with `--max-minutes 80` (exit code 3 means paused: run the same line again). Peak GPU memory of LoRA on a T4
was 1.7 GB; speed on the 5060 is unmeasured.

## A6b. Score the augmented runs on real and AI video — DONE

Result: `results/a6b_aug_summary.md` (table and reading), `results/a6b_aug.csv`; per-run figures in `results/score_{real,ai}_<run>/summary.json`. Plain LoRA vs LoRA + augmentation, 3 seeds each: real clean clips flagged 0.412 vs 0.364, AI AUROC 0.574 vs 0.570; neither difference is larger than the seed spread (sample sd, n-1). Made with `tools/a6b_summary.py`.

Job 9 seeds 0 and 1 are merged and their weights are published:

```bash
gh release download weights-m2_lora8_last4_aug_s0 -D results/kaggle_job9_lora8_last4_aug_s0/m2_lora8_last4_aug_s0/
gh release download weights-m2_lora8_last4_aug_s1 -D results/kaggle_job9_lora8_last4_aug_s1/m2_lora8_last4_aug_s1/
```

Same commands as A4 with `--run results/m2_lora_aug_s2`, `results/kaggle_job9_lora8_last4_aug_s0/m2_lora8_last4_aug_s0` and the
seed 1 folder, then rerun `tools/a4_summary.py` with their tags. This is the "after" figure for augmentation: compare with the
unaugmented LoRA seeds (score `results/kaggle_job7_lora8_last4_s{1,2}` too, so both sides have 3 seeds; their weights are in
the GitHub release [weights-m2-lora8-last4-s1-s2](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2-lora8-last4-s1-s2)).
Maidul's 4-block seed 0 for A4 is in `weights-m2_unfreeze4_s0` (see A4).

## A7. Adjudicate the test-set labels

Resolve Gourob's and Maidul's disagreements (protocol section 2), report Cohen's kappa and onset difference.

Runs on the 400 clips (300 AI + 100 real) (after G6 and M5); you are the third person who resolves disagreements. The tool is ready (`tools/a7_adjudicate.py`, tested in `tests/test_a7_adjudicate.py`); it needs the two `labels.csv` files (G6 and M5).

```bash
python tools/a7_adjudicate.py compare labels_gourob.csv labels_maidul.csv --out results/a7
# fill class / onset_frame / offset_frame in results/a7/disagreements.csv for every row and save it as results/a7/resolved.csv
python tools/a7_adjudicate.py finalize labels_gourob.csv labels_maidul.csv --resolution results/a7/resolved.csv --out results/a7
```

`compare` writes `agreement.md` / `agreement.json` (Cohen's kappa for the class and for violation yes/no, mean absolute onset and offset difference, with a 6-frame tolerance) and `disagreements.csv`. `finalize` writes `final_labels.csv` and stops if a disagreement has no resolution or a clip was labelled by only one annotator. Resolve the disagreements blind to any model output.
## A8. VLM baseline (new, 20 December 2026; can start now, in parallel with collection)

The old A8 (mixing real clips into training) was dropped by the supervisor on 20 December 2026; training stays synthetic only.
The new A8 adds a vision-language model (VLM, a multimodal LLM) as another model next to the VideoMAE models.
It is an extra baseline next to them, not a replacement (confirmed by the supervisor on 22 December 2026). Model choice, output format
and zero-shot before fine-tuning are assumed until confirmed (see `docs/tasks/README.md`).

**A8a. Zero-shot — DONE (23 December 2026).** Result: `results/a8a_vlm_zero_shot_summary.md`; Qwen3-VL-2B-Instruct, 16 frames, prompt v1 (v2 tried on synthetic val, same AUROC). Physion-Eval AUROC 0.655, synthetic test_id subset 0.545, real WISA false alarms 0 of 295; the model's own flag almost never fires. Folders `results/vlm0_v1_*`, `results/vlm_tune_val_v{1,2}`. A8b not started.

**A8a (task text).** Choose a small open VLM that fits the compute (Kaggle T4 x2, your RTX 5060; for example Qwen2.5-VL 3B or 7B).
Give it the clip frames and ask for JSON `{violation, class, onset_frame, offset_frame}`. Evaluate on a fixed subset of the
synthetic test splits (write the subset down), the 295 held-out WISA real clips and Physion-Eval, with the same metrics as
`baseline/`: AUROC where a score exists, class F1, onset and offset error, segment F1.

**A8b. Fine-tune with LoRA** on the same 2,000 M2 training scenes as the other runs. Model selection on synthetic val only.

Code in its own module (proposal: `baseline/vlm.py`), tests, and results folders with `run.json` and `metrics.json` like the other
runs. Fix the prompt wording on synthetic val before touching any AI clip.

## G4. Generate AI test videos on generator 1 (moved from Gourob, 23 December 2026)

Follow `docs/real_test_protocol.md`, section 1. Can start now, with the pilot. Generator 1: LTX-Video 2B, version
`2b-0.9.6-distilled` (the one timed in `results/ltx_timing_5060.json`), open weights, run on your RTX 5060. Pilot (7 clips first) and rules for the
settings: [Generator choice](README.md#generator-choice-final-23-december-2026). It makes 100 clips from all 100 prompts. For every clip
record generator, exact version, `prompt_id`, date, seed or settings and the generator's terms-of-use note. Do not force or select
violations. The three clips of the timing test are not part of the test set. Keep the videos out of git, on a private Kaggle dataset or
a shared drive, and say which in the PR. Do not show them to Gourob or Maidul: they annotate. Write a `metadata.csv` next to them (columns as in
`tools/m3_ingest.py`) and run `python tools/m3_ingest.py check <folder>`. Do not run the ingest yourself: it is one common run, see
[Ingest and blinding](README.md#ingest-and-blinding).

Done when: the 100 generator 1 clips exist, and the PR contains your `metadata.csv` and the pasted output of `m3_ingest.py check` and
says where the raw videos are kept (no `sources.csv`).

## A8r. Record 25 real clips — DROPPED (22 December 2026)

Nobody films real clips any more: the real part of the test set is selected from Physics-IQ (D3, Dhrubo).

## A9. Final evaluation

Every model (frozen, LoRA last 4, 4-block, LoRA + augmentation, VLM zero-shot, VLM fine-tuned) on all synthetic splits, the 295 held-out
WISA real clips, Physion-Eval, our 300 AI clips and our 100 real clips. Three seeds where a model is trained, one table. Full-M2 training only for the final
model and its "before" version (roughly 4 times the subset's training time).

Report our 100 real clips as their own group: false-alarm rate overall and per scene type (`free_fall`, `rolling`, `billiards`, `dominoes`; scene type and scenario are in Dhrubo's
selection list, D3). They come from Physics-IQ and are not matched to our prompts, so there is no per-prompt comparison; compare them
with AI clips of the same four types only. Report the number of scenarios (18 by the dataset's descriptions, before D3's checks) with the
clip count, and treat the clips of one scenario as a cluster in any uncertainty estimate, because its views and takes are not
independent. Limitations to state: `docs/real_test_protocol.md`, section 7. A real clip labelled as violating by both annotators is a
finding to note, not an error to fix.

Domain generalisation (supervisor decision D5): report every metric per generator (the three generators), including timestamps
(onset and offset error, segment F1). Thresholds come from synthetic val only. If anything (a threshold, the VLM prompt wording) is
ever tuned on AI clips, use leave-one-generator-out: tune on two generators, test on the third, for each of the three.

## Writing

Generalisation, real/AI evaluation and discussion.
