# Gourob's tasks (Kaggle)

Read [../HANDOFF.md](../HANDOFF.md) first (sections 4 to 6). Kaggle account used so far: `gourobg`. Token folder in the
commands: `~/.kaggle-gourob`.

## G1, G2. LoRA rank 8 on the last 4 blocks, seeds 1 and 2 — DONE

Both finished on Kaggle; Dhrubo fetched the outputs on 14 December (`results/kaggle_job7_lora8_last4_s{1,2}/`, test_id AUROC
0.779 / 0.781). Their weights (`best.pt` + `run.json`) are in the GitHub release [weights-m2-lora8-last4-s1-s2](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2-lora8-last4-s1-s2). Nothing left to do here. The commands below are kept for reference.

About 4-5 GPU-hours each (seed 0 took 3.75 h of training on a T4, plus scoring).

```bash
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job7-lora4-s1 push --job job7_lora4_s1.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job7-lora4-s1 status
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job7-lora4-s1 output --out results/kaggle_job7_lora8_last4_s1
```

For seed 2 replace `s1` with `s2` in the slug, job file and folder. Before pushing, check that nobody already started these
(`status` on the slug, and look in `results/`).

## G3. The fine-tuning comparison table — DONE (by Dhrubo, 14 December)

Table: `results/m2_sub_comparison.md`; reading: end of `docs/job7_m2_finetune.md`. Please check the numbers against the
`metrics.json` files when you write the chapter.

```bash
python -m baseline.aggregate --out results/m2_sub_comparison.md "frozen=results/m2sub_s8_head_s?" "LoRA last 4=results/kaggle_job7_lora8_last4_s?/m2_lora8_last4_s?" "4-block=results/kaggle_job7_unfreeze4_s?/m2_unfreeze4_s?"
```

Put the table and a short reading into `docs/job7_m2_finetune.md`:
mean ± std over 3 seeds per split, and whether unseen subtypes improve (with seed 0 they barely did).

## G4. Collect test videos (with Maidul)

Follow `docs/real_test_protocol.md`, section 1: 2-6 s clips, rigid objects only, about equal numbers with and without a
violation, all three classes. Between you aim for 50-100 clips (a proposal). Record model, version, prompt and date for AI
clips. Do not use sources that Aman uses for training. Keep the videos out of git.

## G5. Augmented LoRA run, seed 0 (job 9) — do this now

Same setup as G1 with `--augment` (colour, blur, noise, JPEG; `baseline/augment.py`). About 4-5 GPU-hours.

```bash
git pull
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job9-lora4-aug-s0 push --job job9_lora4_aug_s0.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job9-lora4-aug-s0 status
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job9-lora4-aug-s0 output --out results/kaggle_job9_lora8_last4_aug_s0
```

The run folder inside is `m2_lora8_last4_aug_s0/`; its `run.json` must show `"augment": true`. Commit the text results only.
Then send Aman the `best.pt` and `run.json` of that folder (a drive link, not git): he scores it on real and AI video (A6b).
The run should take about 4 h of training; if the log ends with `JOB7 PAUSED`, push it again (it starts over).

## G6. Annotate the test videos as annotator 1

Protocol sections 2-5. Label without seeing Maidul's labels or any model output. Send your `labels` file to Aman.

## Writing

Data generator and dataset chapter. Sources: `README.md`, `docs/pilot/dataset_card.md`, the M2 `stats/` in `m2_extras.pack`.
