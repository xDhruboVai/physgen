# Maidul's tasks (Kaggle)

Read [../HANDOFF.md](../HANDOFF.md) first (sections 4 to 6). Kaggle account used so far: `maidul619`. Token folder in the
commands: `~/.kaggle-maidul`.

Hand in every task as a pull request: follow [../CONTRIBUTING.md](../CONTRIBUTING.md) (branch, `tools/check_pr.py`, PR template).

## M0. Check the 4-block run for seed 0 — DONE (14 December)

Weights published (15 December): `best.pt` and `run.json` of seeds 0, 1 and 2 as GitHub releases
[weights-m2_unfreeze4_s0](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_unfreeze4_s0), [weights-m2_unfreeze4_s1](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_unfreeze4_s1), [weights-m2_unfreeze4_s2](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_unfreeze4_s2).
Each release holds the files of `results/kaggle_job7_unfreeze4_s{0,1,2}/m2_unfreeze4_s{0,1,2}/` (SHA-256 of every uploaded
asset checked against the local file). Aman can now score seed 0 for A4:
`gh release download weights-m2_unfreeze4_s0 -D results/kaggle_job7_unfreeze4_s0/m2_unfreeze4_s0/`.

If the files are no longer on your computer, fetch them again (the Kaggle output is kept):

```bash
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4 output --out results/kaggle_job7_unfreeze4_s0
```

## M1, M2. 4-block fine-tuning, seeds 1 and 2 — DONE (test_id AUROC 0.804 ± 0.002 over seeds 0-2)

About 4-5 GPU-hours each (estimate).

```bash
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4-s1 push --job job7_u4_s1.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4-s1 output --out results/kaggle_job7_unfreeze4_s1
```

For seed 2 replace `s1` with `s2`.

## M3a. Ingest tool — DONE (22 December 2026)

`tools/m3_ingest.py`, tests in `tests/test_m3_ingest.py`. How to use it: [../test_ai/README.md](../test_ai/README.md). Each person runs
`check` on their own clips; `ingest` runs once, on the folders of all four. The task as it was set:

`tools/m3_ingest.py` with tests in `tests/`. Input: raw generator outputs and their metadata. It:

- checks the length is 2-6 s: trims to the first 6 s if longer, rejects if shorter than 2 s;
- converts to H.264 MP4 at the native frame rate;
- renames to random ids `v0001.mp4` ... in shuffled order, so annotators do not see the generator;
- flags near-duplicates by perceptual hash (protocol section 6); it only flags and never rejects them automatically, because flags are
  expected between Physics-IQ views and takes of the same scenario;
- writes `sources.csv` with columns `clip_file,generator,version,prompt_id,prompt,date,seed,original_name,terms`, and a private
  mapping file (random id to original name) that is never committed.

For real clips (generator `real`, version `Physics-IQ`; D3) `prompt_id` and `prompt` may be empty; the tool must accept that.

## M3. Generate AI test videos on generator 2

Needs the supervisor's OK for the proposed generators; do not generate anything before it. Generator 2 (proposal): CogVideoX-5B, open
weights, run on a free Kaggle GPU. Model version, pilot (7 clips first) and rules for the settings:
[Generator choice](README.md#generator-choice-proposed-22-december-2026). It makes 100 clips from all 100 prompts, so you only need to run one
generator. Same rules as G4: record generator, exact version, `prompt_id`, date, seed or settings and the
terms-of-use note for every clip, do not force violations, keep videos out of git. Write a `metadata.csv` and run
`python tools/m3_ingest.py check <folder>`. Nobody runs their own ingest: it is one common run, and not by you, because you are an annotator
(see [Ingest and blinding](README.md#ingest-and-blinding)).

No real clips to record any more (22 December 2026): the 100 real clips come from Physics-IQ (D3, Dhrubo).

Done when: the 100 generator 2 clips exist, and the PR contains your `metadata.csv` and the pasted output of `m3_ingest.py check` and
says where the raw videos are kept (no `sources.csv`).

## M4. Augmented LoRA run, seed 1 (job 9) — DONE (15 December, test_id AUROC 0.784)

Results: `results/kaggle_job9_lora8_last4_aug_s1/`; audit and comparison with plain LoRA and 4-block: its `audit.md`.
`run.json` shows `"augment": true`, strength 1.0; best epoch 5. Weights: release [weights-m2_lora8_last4_aug_s1](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_lora8_last4_aug_s1)
(SHA-256 of both assets checked against the local files). Aman can score it for A6b:
`gh release download weights-m2_lora8_last4_aug_s1 -D results/kaggle_job9_lora8_last4_aug_s1/m2_lora8_last4_aug_s1/`.

```bash
git pull
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job9-lora4-aug-s1 push --job job9_lora4_aug_s1.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job9-lora4-aug-s1 status
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job9-lora4-aug-s1 output --out results/kaggle_job9_lora8_last4_aug_s1
```

The commands above are kept for reference; the release is published (see above).

## M5. Annotate the test videos as annotator 2

Annotate all 400 clips (300 AI + 100 real; same rules as G6), after they have been renamed and shuffled in the common ingest. Do not open `sources.csv` before both label files are in. `docs/real_test_protocol.md` sections 2-5. Label without seeing Gourob's labels or any model output. Send your file to Aman.

## Writing

Model and fine-tuning experiments. Sources: `docs/m2_baselines.md`, `docs/job7_m2_finetune.md`, `results/`.
