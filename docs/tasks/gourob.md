# Gourob's tasks (Kaggle)

Read [../HANDOFF.md](../HANDOFF.md) first (sections 4 to 6). Kaggle account used so far: `gourobg`. Token folder in the
commands: `~/.kaggle-gourob`.

Hand in every task as a pull request: follow [../CONTRIBUTING.md](../CONTRIBUTING.md) (branch, `tools/check_pr.py`, PR template).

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

## G4a. Prompt list — moved to Dhrubo (21 December 2026)

Now task D1 in [dhrubo.md](dhrubo.md). The list is done and reviewed. G4 uses it.

## G4. Generate AI test videos on generator 1

Follow `docs/real_test_protocol.md`, section 1. Needs the supervisor's OK for the proposed
generators; do not generate anything before it. Generator 1 (proposal): LTX-Video 2B, open weights, run on a free Kaggle GPU. Model version,
pilot (7 clips first) and rules for the settings: [Generator choice](README.md#generator-choice-proposed-22-december-2026). It makes 100 clips from all 100 prompts, so you
only need to run one generator. For every clip record generator,
exact version, `prompt_id`, date, seed or settings and the generator's terms-of-use note. Do not force or select violations. Keep the
videos out of git: use a private Kaggle dataset or a shared drive, and say which in the PR. Write a
`metadata.csv` next to them (columns as in `tools/m3_ingest.py`) and run `python tools/m3_ingest.py check <folder>`. Do not run the ingest
yourself: it is one common run, see [Ingest and blinding](README.md#ingest-and-blinding).

No real clips to record any more (22 December 2026): the 100 real clips come from Physics-IQ (D3, Dhrubo).

Done when: the 100 generator 1 clips exist, and the PR contains your `metadata.csv` and the pasted output of `m3_ingest.py check` and
says where the raw videos are kept (no `sources.csv`).

## G5. Augmented LoRA run, seed 0 (job 9) — DONE (15 December)

Ran on Kaggle (T4, 263 min of training, 6 epochs, best epoch 5); results in `results/kaggle_job9_lora8_last4_aug_s0/`,
`run.json` shows `"augment": true, "aug_strength": 1.0`. test_id AUROC 0.785 (plain LoRA seed 0: 0.776). Weights
(`best.pt` + `run.json`) in the GitHub release
[weights-m2_lora8_last4_aug_s0](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_lora8_last4_aug_s0) for A6b.
Input was `m2_subset.pack` from the private Kaggle dataset `gourobg/physgen-m2-subset`, the same file plain LoRA seeds 0-2
used (the public copy queued for hours, see G1/G2); same split clip counts and 500 steps per epoch as the public pack.
The commands below are kept for reference.

Same setup as G1 with `--augment` (colour, blur, noise, JPEG; `baseline/augment.py`). About 4-5 GPU-hours.

```bash
git pull
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job9-lora4-aug-s0 push --job job9_lora4_aug_s0.py --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job9-lora4-aug-s0 status
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job9-lora4-aug-s0 output --out results/kaggle_job9_lora8_last4_aug_s0
```

The run folder inside is `m2_lora8_last4_aug_s0/`; its `run.json` must show `"augment": true`. Commit the text results only.
Then publish the weights as a GitHub release (CONTRIBUTING section 4), release name `weights-m2_lora8_last4_aug_s0`:
Aman downloads it from there to score it on real and AI video (A6b). PR: results text files + task file + HANDOFF row.
The run should take about 4 h of training; if the log ends with `JOB7 PAUSED`, push it again (it starts over).

## G7a. Check that the private and public `m2_subset.pack` hold the same data (before G7) — DONE (15 December)

Result: `results/m2_subset_pack_compare.md`. All 199 members (95 shards, 95 manifests, 9 split/config files) have the
same name, size and CRC-32 in both packs, so the data is identical. The 2,184-byte file size difference is zip header
extra fields only. Runs on either pack can be mixed in G7. Script: `tools/compare_packs.py`, test
`tests/test_compare_packs.py`.

G5 and the plain LoRA seeds read your private copy (`gourobg/physgen-m2-subset`); M4 and 4-block seeds 1-2 read the public
one (`xdhrubo/purple-yak-teapot-x7q2`). The file sizes differ (HANDOFF section 2, G7a row). G7 mixes runs from both, so check first.

1. Make a Kaggle notebook **without GPU** (CPU only; no training). Attach both datasets.
2. Open each `m2_subset.pack` with Python's `zipfile` (it is a zip). Reading the central directory is enough; do not extract.
3. For every member compare name, uncompressed size and CRC-32 (`ZipInfo.filename`, `file_size`, `CRC`).
4. Write the result to `results/m2_subset_pack_compare.md`: number of members in each pack, members only in one pack,
   members with a different size or CRC, and the conclusion.
5. Commit the short script that made it as `tools/compare_packs.py` (takes the two pack paths, prints or writes the markdown).
   Put the exact command in the PR.

If they differ only in members that are not training/val/test shards or manifests (e.g. a README or card), say so. If any
shard or manifest differs, list them and stop: G7 must not mix runs from the two packs without Dhrubo's decision.
Hand in as its own PR.

## G7. Augmentation comparison table (after G5 and M4 are merged) — DONE (16 December)

Done: `results/m2_aug_comparison.md` (with the pack each run read) and the reading at the end of `docs/job7_m2_finetune.md`.
Augmentation raises AUROC on test_renderer (+0.022) and ood_subtype (+0.017), no cost on test_id; segment F1 unchanged.
The caption and the reading name the std (population), as Dhrubo asked after the merge.


Three augmented LoRA seeds: s0 (yours), s1 (Maidul), s2 (Aman, `results/m2_lora_aug_s2`). Compare with the three plain LoRA
seeds on every split. `baseline.aggregate` keeps only the last glob of a repeated label, and seed 2 sits in another folder
layout, so first make repeated labels add up (in `main()`: `groups.setdefault(label, []).extend(load(pattern))`, plus a test
in `tests/`), then:

```bash
python -m baseline.aggregate --out results/m2_aug_comparison.md "LoRA last 4=results/kaggle_job7_lora8_last4_s?/m2_lora8_last4_s?" "LoRA last 4 + aug=results/kaggle_job9_lora8_last4_aug_s?/m2_lora8_last4_aug_s?" "LoRA last 4 + aug=results/m2_lora_aug_s2"
```

Write a short reading at the end of `docs/job7_m2_finetune.md`: does augmentation help on `test_renderer` and the OOD splits
over three seeds (mean ± std), and does it cost anything on `test_id`? Say plainly if the difference is within one std.
Report mean ± population std, as `baseline.aggregate` does (same as `results/m2_sub_comparison.md`), and say so in the table
caption. A6b (`results/a6b_aug_summary.md`) uses the sample sd (n-1), so do not compare its ± with G7's directly.
Seed 2 (`results/m2_lora_aug_s2`) used `--aug-strength` 1.0 (the default; Aman, PR for A5/A6), the same as seeds 0 and 1, so all three augmented seeds are comparable.

## G6a. Annotation page (before annotation starts) — DONE (22 December 2026)

`tools/annotate.html`, tests in `tests/test_annotate_html.py`. How to use it: open the file in a browser, type your annotator id,
open the clips, label them, save `labels.csv`. The browser also keeps a backup of unsaved labels per annotator id. To continue on
another day, load your own `labels.csv` first; the page refuses a file with another annotator's id. The task as it was set:

An offline HTML page, `tools/annotate.html`: one file, no internet, no libraries. It opens a local clip, steps frame by frame,
lets the annotator pick class 0-3 and `artefact`, mark the onset and offset frames, write notes, and saves or appends rows in the
`labels.csv` format of `docs/real_test_protocol.md`, section 5. Describe how you checked it (open it in a browser, label two clips)
in the PR. Label-format rules (22 December 2026): frames are converted to 24 fps units as in protocol section 4, and each
annotator's own file leaves `source`, `generator` and `annotator_b` empty as in protocol section 5.

## G6. Annotate the test videos as annotator 1

Annotate all 400 clips (300 AI + 100 real), after they have been renamed and shuffled in the common ingest. Do not open `sources.csv` before both label files are in. Protocol sections 2-5. Label without seeing Maidul's labels or
any model output. Send your `labels` file to Aman.

## Writing

Data generator and dataset chapter. Sources: `docs/generator.md`, `docs/pilot/dataset_card.md`, the M2 `stats/` in `m2_extras.pack`.
