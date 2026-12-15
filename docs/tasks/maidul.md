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

## M3. Collect test videos (with Gourob)

See G4 in [gourob.md](gourob.md): agree who collects which violation classes, and do not use sources used for training.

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

The run folder inside is `m2_lora8_last4_aug_s1/`; its `run.json` must show `"augment": true`. Commit the text results only.
Then publish the weights as a GitHub release (CONTRIBUTING section 4), release name `weights-m2_lora8_last4_aug_s1`:
Aman downloads it from there to score it on real and AI video (A6b). PR: results text files + task file + HANDOFF row.
The run should take about 4 h of training; if the log ends with `JOB7 PAUSED`, push it again (it starts over).

## M5. Annotate the test videos as annotator 2

`docs/real_test_protocol.md` sections 2-5. Label without seeing Gourob's labels or any model output. Send your file to Aman.

## Writing

Model and fine-tuning experiments. Sources: `docs/m2_baselines.md`, `docs/job7_m2_finetune.md`, `results/`.
