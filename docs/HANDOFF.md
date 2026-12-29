# Handoff: start here (updated 29 December 2026)

For **Aman, Gourob, Maidul and Dhrubo**, and for the Claude (or other assistant) each of you works with. This file and your task file
are all you need:

| Person | Compute | Task file |
|---|---|---|
| Aman | own RTX 5060 (main), Kaggle (spare) | [docs/tasks/aman.md](tasks/aman.md) |
| Gourob | Kaggle | [docs/tasks/gourob.md](tasks/gourob.md) |
| Maidul | Kaggle | [docs/tasks/maidul.md](tasks/maidul.md) |
| Dhrubo | own computer, Kaggle (spare) | [docs/tasks/dhrubo.md](tasks/dhrubo.md) |

Order, dependencies and shared decisions: [docs/tasks/README.md](tasks/README.md).

**Prompt to give your Claude:** "Clone https://github.com/xDhruboVai/physgen, read `docs/HANDOFF.md` and `docs/tasks/<my name>.md`,
then work through my tasks in order, handing each one in as a PR as `docs/CONTRIBUTING.md` says. Check the real state (git log, results folders, Kaggle run status) before trusting any
status written in a document."

## 1. The project in three lines

Detect physics violations in video, name the type (shadow/lighting, mechanics, causality) and locate them in time. Training
data is synthetic (our generator, `physgen/`). The model is a VideoMAE V2 Base encoder (frozen, LoRA or partly fine-tuned)
with a small temporal head (`baseline/`). The goal is that it also works on real and AI-generated video.

## 2. What is done

Checked against the files on 16 December (after merging PRs #6-#10), not copied from older notes.

| Item | State | Evidence |
|---|---|---|
| Pilot data and baselines, pilot fine-tuning (3 seeds) | done | `results/pilot_*`; fine-tuned test_id AUROC 0.852, frozen 0.739 |
| M2 dataset: 29,476 clips, 20,581 pairs, 8 splits | done | restored from backup and revalidated: 0 errors, 0 warnings |
| M2 shortcut audit | done | compliant-vs-violating probes at 0.500-0.501 (`stats/probes.csv` in `m2_extras.pack`) |
| M2 frozen baselines, independent and pairwise, 3 seeds | done | `results/m2_s8_summary.md`, reproduces from the metric files; test_id AUROC 0.744 / 0.757 |
| LoRA rank 8 on the last 4 blocks, 2,000 scenes, seeds 0-2 (G1, G2) | done | `results/kaggle_job7_lora8_last4_s{0,1,2}/`; test_id AUROC 0.779 ± 0.002 |
| 4-block fine-tuning (last 4 encoder blocks unfrozen), 2,000 scenes, seeds 0-2 (M0-M2) | done | `results/kaggle_job7_unfreeze4_s{0,1,2}/`; test_id AUROC 0.804 ± 0.002; weights: releases [weights-m2_unfreeze4_s0](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_unfreeze4_s0), [weights-m2_unfreeze4_s1](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_unfreeze4_s1), [weights-m2_unfreeze4_s2](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_unfreeze4_s2) |
| Frozen heads on the same 2,000 scenes (A2), 3 seeds, independent and pairwise | done | `results/m2sub_s8_summary.md`; test_id AUROC 0.683 / 0.702 |
| Fine-tuning comparison (G3): frozen vs LoRA vs 4-block, 3 seeds, same 2,000 scenes | done | `results/m2_sub_comparison.md`, reading in `docs/job7_m2_finetune.md` (end): 4-block > LoRA > frozen on every split except unseen subtypes (LoRA = 4-block) |
| Appearance augmentation code (A5): `baseline/augment.py`, `--augment`, `kaggle/job9*.py` | done; augmented runs done (seeds 0 and 1 on Kaggle, seed 2 locally) | `tests/test_augment.py`; probes unchanged by augmentation, `results/m2_aug_probes.csv` |
| Augmented LoRA-4 run, seed 2 (A6): `results/m2_lora_aug_s2/` | done | 2,000 scenes, 6 epochs, best epoch 4, `--augment`, strength 1.0 (the default; the command had no `--aug-strength`; this `run.json` predates the fields that record it), so comparable with job 9 seeds 0 and 1; test_id AUROC 0.783, renderer 0.761, ood_subtype 0.694 (same seed without augmentation: 0.781, 0.741, 0.688; one seed, not yet evidence); 214 min on RTX 5060, peak GPU 70 C |
| Augmented LoRA-4 run, seed 0 (G5, job 9): `results/kaggle_job9_lora8_last4_aug_s0/` | done | 2,000 scenes, 6 epochs, best epoch 5, `augment: true`, strength 1.0; test_id AUROC 0.785, renderer 0.766, ood_subtype 0.697 (same seed without augmentation: 0.776, 0.741, 0.678); weights: release [weights-m2_lora8_last4_aug_s0](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_lora8_last4_aug_s0); 263 min on a Kaggle T4 |
| Augmented LoRA-4 run, seed 1 (M4, job 9): `results/kaggle_job9_lora8_last4_aug_s1/` | done | `augment` true, strength 1.0, best epoch 5; test_id AUROC 0.784, renderer 0.765, ood_subtype 0.703 (same seed without augmentation: 0.779, 0.742, 0.678); audit and 2-seed comparison in its `audit.md`; weights: release [weights-m2_lora8_last4_aug_s1](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2_lora8_last4_aug_s1) |
| Private vs public `m2_subset.pack` (G7a): `tools/compare_packs.py` | done | `results/m2_subset_pack_compare.md`: 199 of 199 members identical (name, size, CRC-32; 95 shards, 95 manifests, 9 split/config); the 2,184-byte size difference is zip header extra fields only, so runs on either pack can be compared. G5 and the three plain LoRA seeds read Gourob's private copy (`gourobg/physgen-m2-subset`, 3,535,698,361 bytes); M4 and 4-block seeds 1-2 read the public pack (`xdhrubo/purple-yak-teapot-x7q2`, 3,535,700,545 bytes, repacked 13 December) |
| Augmentation comparison, 3 seeds (G7): LoRA last 4 with and without `--augment` (strength 1.0) | done | `results/m2_aug_comparison.md`, reading in `docs/job7_m2_finetune.md` (end): AUROC test_renderer 0.741 ± 0.000 → 0.764 ± 0.002, ood_subtype 0.681 ± 0.005 → 0.698 ± 0.004, test_id 0.779 → 0.784; other OOD splits and segment F1 within one std |
| Real and AI video (A3): `tools/a3_real_select.py`, `docs/a3/` | done | 1,000 real WISA clips (705 train / 295 test, split by name hash before training); Physion-Eval 9,569 AI clips downloaded, test only; 1,499 Physion source videos excluded; clips and zip not in git |
| "Before" figures (A4): `results/a4_before_summary.md`, `results/score_{real,ai}_*` | done (frozen heads 3 seeds, LoRA seed 0, 4-block seed 0) | real clean-clip false alarms 0.27-0.49 (4-block seed 0 is the highest: 0.492); AI AUROC 0.556-0.579 (frozen heads 0.565 +- 0.012, LoRA seed 0 0.570, 4-block 0.571); frames.json not in git |
| Augmentation on real and AI video (A6b): `results/a6b_aug_summary.md`, `results/score_{real,ai}_*` | done | 3 seeds each, plain LoRA vs LoRA + augmentation: real clean clips flagged 0.412 vs 0.364, AI AUROC 0.574 vs 0.570, both within the seed spread (sample sd, n-1); AI false alarms and detection both drop (0.439 to 0.311, 0.545 to 0.409), which looks like a threshold shift |
| Scoring ordinary video files | done, used for A4 | `python -m baseline score`, `tests/test_score.py` |
| Real / AI test set annotation protocol | updated 22 December for the 400-clip set (300 AI from three generators, 100 real from Physics-IQ) | `docs/real_test_protocol.md`; meeting record and the email answers of 22 December: `docs/supervisor/11_meeting_2026-12-20.md` |
| Label agreement and adjudication tool (A7) | done (tool only; no labels yet) | `tools/a7_adjudicate.py`, `tests/test_a7_adjudicate.py`; needs Gourob's and Maidul's `labels.csv` |
| VLM zero-shot (A8a) | done | `results/a8a_vlm_zero_shot_summary.md` |
| VLM LoRA fine-tune (A8b), seed 0 | done, two versions; `--loss decision` chosen, its seeds 1 and 2 running (started 29 December 2026) | `results/a8b_vlm_lora_summary.md`, `results/vlm_lora_s0/`, `results/vlm_lora_dec_s0/`; at chance on physics violations: synthetic test_id subset AUROC 0.515 and 0.502 (without the adapter, same precision: 0.527) |
| LTX-Video test clips (G4, generator 1) | done, 29 December 2026 (100 of 100) | `docs/test_ai/metadata_ltx.csv`; `tools/m3_ingest.py check`: 100 ok, 0 rejected; videos not in git |
| Annotation page (G6a) | done | `tools/annotate.html`, `tests/test_annotate_html.py`; writes each annotator's `labels.csv` as in protocol sections 4 and 5 |

## 3. What is left

| Item | Who | Blocked by |
|---|---|---|
| ~~Prompt list (D1, 100 natural prompts)~~ done, `docs/test_ai/prompts.csv`, checked by `tools/check_prompts.py`; reviewed by an independent Claude Opus agent, 21 December 2026. ~~Ingest tool (M3a)~~ done, `tools/m3_ingest.py`, how to use it in `docs/test_ai/README.md`. ~~Annotation page (G6a)~~ done, `tools/annotate.html`, 22 December 2026 | Maidul, Gourob | done |
| Our own test set, AI part: 300 clips from three generators, 100 each, one generator per person, all 100 prompts (G4 generator 1 and D2 generator 3 Dhrubo, M3 generator 2 Maidul) | Dhrubo, Maidul | LTX-Video: 100 of 100 done. Wan 2.2: clips 1-67 done, 68-100 after the Kaggle hours reset on 2 January 2027. CogVideoX: waiting for Maidul's pilot ([tasks/README.md](tasks/README.md#generator-choice-final-23-december-2026)) |
| ~~Our own test set, real part (D3)~~ done: 100 clips selected from Physics-IQ, `docs/test_ai/physics_iq_selection.csv` | Dhrubo | done |
| One common ingest of everyone's folders (`tools/m3_ingest.py ingest`). `sources.csv` shows the generators, so it is committed only after both label files are in; the private mapping never | one person who is not an annotator (proposal: Dhrubo, not decided) | the 300 AI clips and the 100 real clips, each folder checked with `m3_ingest.py check` |
| Annotate all 400 clips (G6, M5), adjudicate (A7) | Gourob, Maidul, Aman | the common ingest |
| Old A8 (mixing real clips into training) | dropped by the supervisor, 20 December 2026 | training stays synthetic only |
| VLM baseline (new A8: zero-shot, then LoRA fine-tune; `baseline/vlm.py`) | Aman (A8a), Dhrubo (A8b) | A8a zero-shot done: `results/a8a_vlm_zero_shot_summary.md`, `baseline/vlm.py`; A8b seed 0 done in two versions: `results/a8b_vlm_lora_summary.md`; seeds 1 and 2 of the decision-loss version running |
| Final evaluation (A9): every model including the VLMs, on synthetic splits, WISA real test clips, Physion-Eval, the 300 AI clips (every metric per generator: domain generalisation) and the 100 real clips (own group) | Aman | the rows above |
| Thesis writing | all four | results |

On 22 December 2026 the supervisor approved the generators, Physics-IQ as the real part and the VLM as an extra baseline. Still open or
assumed (who runs the common ingest, VLM output format and order of work, compute, deadline): [tasks/README.md](tasks/README.md).

## 4. Where everything is

**Code, docs, text results:** https://github.com/xDhruboVai/physgen, branch `main`.

**Data and weights:** public Kaggle dataset
[`xdhrubo/purple-yak-teapot-x7q2`](https://www.kaggle.com/datasets/xdhrubo/purple-yak-teapot-x7q2) (the odd name is on purpose).

| File | Contents | Size |
|---|---|---|
| `m2_subset.pack` | first 2,000 train scenes' shards plus every val and test split (what the Kaggle jobs use) | 3.5 GB |
| `m2_full_xz.pack` | all 8 splits, complete | 7.2 GB (about 46 GB unpacked) |
| `m2_extras.pack` | VideoMAE V2 features (stride 8) for all of M2, stats, dataset card, model weights (frozen heads, LoRA seed 0) | 3.2 GB |
| `SHA256SUMS` | checksums | |

LoRA seeds 1 and 2 (`best.pt` + `run.json`, 9 MB each) are not in the Kaggle dataset: they are in the GitHub release
[weights-m2-lora8-last4-s1-s2](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2-lora8-last4-s1-s2). Put each
`best.pt` back next to its `run.json` in `results/kaggle_job7_lora8_last4_s{1,2}/m2_lora8_last4_s{1,2}/`.

The `.pack` files are zip archives; inside the two data packs every shard is xz-compressed, so unpack with the script below.

```bash
pip install kaggle      # token: kaggle.com > Settings > API > Create New Token
kaggle datasets download -d xdhrubo/purple-yak-teapot-x7q2 -p downloads          # everything, about 14 GB
cd downloads && unzip -o "*.zip"; cd ..                                          # only if the CLI delivered a .zip
(cd downloads && sha256sum -c SHA256SUMS)
python kaggle/m2_pack.py unpack downloads/m2_full_xz.pack datasets               # -> datasets/m2/
python -m zipfile -e downloads/m2_extras.pack .                                  # -> features, stats, weights
python -m physgen validate --root datasets/m2   # 29476 clips, 20581 pairs, 0 errors
```

On Kaggle you do not download anything: attach the dataset with `--dataset xdhrubo/purple-yak-teapot-x7q2`.

## 5. Running a job on Kaggle

One-time: clone the repo, `pip install kaggle`, create your own token and save it as the only content of a file called
`access_token` in its own folder, for example `~/.kaggle-me/access_token`. Never commit or send a token. The account must be
phone-verified (needed for GPU and internet). Check the weekly GPU quota with `kaggle quota`.

```bash
git pull    # the Kaggle notebook clones GitHub, so job files must be pushed
python kaggle/push.py --account ~/.kaggle-me --user <kaggle name> --slug <slug> push --job <job file> --dataset xdhrubo/purple-yak-teapot-x7q2 --timeout 43200
python kaggle/push.py --account ~/.kaggle-me --user <kaggle name> --slug <slug> status
python kaggle/push.py --account ~/.kaggle-me --user <kaggle name> --slug <slug> logs -f
python kaggle/push.py --account ~/.kaggle-me --user <kaggle name> --slug <slug> output --out results/<folder>
```

A training run that ends with `JOB7 PAUSED` cannot resume on Kaggle: push it again.

## 6. Rules

- Every change reaches `main` through a pull request: authors follow [CONTRIBUTING.md](CONTRIBUTING.md), reviewers
  [MERGING.md](MERGING.md). Run `python tools/check_pr.py --tests` before opening one.
- Commit only text results (`metrics.*`, `run.json`, `*.md`, logs). Weights and predictions are git-ignored; share weights
  as a GitHub release, one per run folder (CONTRIBUTING section 4), for example (LoRA seeds 1 and 2:
  [weights-m2-lora8-last4-s1-s2](https://github.com/xDhruboVai/physgen/releases/tag/weights-m2-lora8-last4-s1-s2)).
- Commit with your own git identity, no "Co-Authored-By" lines.
- Choose model settings on synthetic validation data only, never on the real or AI test sets.
- Physion-Eval is test only, and the source videos it was generated from must not be used in training.
- Three seeds (0, 1, 2) for anything reported as a comparison.
- This repository is public: no tokens, no private links, no personal data.

## 7. Not verified

- `tests/test_pipeline.py`: 5 pass, 3 could not run on the machine used (no `pybullet` for Python 3.13 on Windows). The other
  test files pass. Only data generation needs `pybullet`; training and evaluation do not.
- RTX 5060 (Aman): A2 and A6 ran there (A6: 214 min, peak GPU 70 C); A3/A4 tools ran there too.
- The real WISA split is by file-name hash; Aman saw two near-identical clips in a spot-check, so near-duplicates may sit in both
  the real train and test parts (`docs/a3/README.md`). Real clips are no longer used in training (decision of 20 December 2026), so this only matters for how the real test result is read.
- `results/m2_aug_probes.csv` (probes with augmentation): the original script was never committed. `tools/a5_aug_probes.py`
  (15 December) rebuilds it from `physgen/audit.py` and `baseline/augment.py`. Settings of the committed file, confirmed by
  Aman: train split, 2,000 clips, seed 0, strength 1.0 (now the script's defaults). Run on the full `datasets/m2` it
  reproduces 23 of the 24 values (every non-empty cell of the four metric columns) exactly
  (`results/m2_aug_probes_check.csv`); the augmented P6 four-class value is 0.2614 instead of 0.2645, because the original used the stored JPEG sizes for P6 and this script re-encodes the augmented frames.

Older notes (history, measurements, pitfalls) are in [docs/archive/](archive/).
