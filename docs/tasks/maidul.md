# Maidul's tasks (Kaggle)

Read [../HANDOFF.md](../HANDOFF.md) first (sections 4 to 6). Kaggle account used so far: `maidul619`. Token folder in the
commands: `~/.kaggle-maidul`.

## M0. Check the 4-block run for seed 0 (do this first, it may already be finished)

It was pushed on 7 December. Nobody has checked it since.

```bash
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4 status
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4 output --out results/kaggle_job7_unfreeze4_s0
```

If it failed or does not exist, push it again with `push --job job7_u4_s0.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200`.

## M1, M2. 4-block fine-tuning, seeds 1 and 2

About 4-5 GPU-hours each (estimate).

```bash
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4-s1 push --job job7_u4_s1.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4-s1 output --out results/kaggle_job7_unfreeze4_s1
```

For seed 2 replace `s1` with `s2`. Commit only the text results, push, and tell Gourob (who makes the comparison table).
Send Aman the `best.pt` and `run.json` of seed 0 (needed for A4).

## M3. Collect test videos (with Gourob)

See G4 in [gourob.md](gourob.md): agree who collects which violation classes, and do not use sources used for training.

## M4. Augmented LoRA run, seed 1 (after Aman's A5 is pushed)

Aman will give the job file name. Same commands as M1.

## M5. Annotate the test videos as annotator 2

`docs/real_test_protocol.md` sections 2-5. Label without seeing Gourob's labels or any model output. Send your file to Aman.

## Writing

Model and fine-tuning experiments. Sources: `docs/m2_baselines.md`, `docs/job7_m2_finetune.md`, `results/`.
