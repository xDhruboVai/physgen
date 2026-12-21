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

## M3a. Ingest tool (do first)

`tools/m3_ingest.py` with tests in `tests/`. Input: raw generator outputs and their metadata. It:

- checks the length is 2-6 s: trims to the first 6 s if longer, rejects if shorter than 2 s;
- converts to H.264 MP4 at the native frame rate;
- renames to random ids `v0001.mp4` ... in shuffled order, so annotators do not see the generator;
- flags near-duplicates by perceptual hash (protocol section 6);
- writes `sources.csv` with columns `clip_file,generator,version,prompt_id,prompt,date,seed,original_name,terms`, and a private
  mapping file (random id to original name) that is never committed.

## M3b. Review Dhrubo's prompts (stage 1, small) — DONE

Done: reviewed by an independent Claude Opus agent at Dhrubo's request, in place of Maidul, on 21 December 2026 (review is a comment on PR #21; 23 prompts were replaced after it). Nothing left for Maidul here.

When Dhrubo's D1 PR with `docs/test_ai/prompts.csv` is open, review it in the PR: 100 rows, ids 1-100, ordinary rigid-object scenes, static
camera, nothing that asks for a violation (no impossible, glitch, magic, wrong, floating). Approve or request changes in the PR, so
generation can start.

## M3. Generate AI test videos on generator 2

Needs D1 (prompts, written by Dhrubo; you review them first) and M3a. Generator 2 (proposal: Kling 2.5) makes 100 clips from all 100
prompts, so you only need one generator account. **Real clips (D6).** Also record real clips for prompts 51-75 (25 clips; Dhrubo records
1-25, Gourob 26-50, Aman 76-100): same setup as in G4 (phone on a tripod, static camera, 1080p, 2-6 s, a lamp, own recordings,
generator `real`, device recorded). Same rules as G4: record generator, version, `prompt_id`, date, seed or settings and the
terms-of-use note for every clip, do not force violations, keep videos out of git. Run the clips through `tools/m3_ingest.py` (M3a).

Done when: the 100 generator 2 clips and your 25 real clips are ingested, `sources.csv` has one row per clip, and the PR says where the
raw videos are kept.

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

Annotate all 400 clips (300 AI + 100 real; same rules as G6), after they have been renamed and shuffled by M3a. `docs/real_test_protocol.md` sections 2-5. Label without seeing Gourob's labels or any model output. Send your file to Aman.

## Writing

Model and fine-tuning experiments. Sources: `docs/m2_baselines.md`, `docs/job7_m2_finetune.md`, `results/`.
