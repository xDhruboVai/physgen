# Handoff: start here (13 December 2026)

For **Aman, Gourob and Maidul**, and for the Claude (or other assistant) each of you works with. This file and your task file
are all you need:

| Person | Compute | Task file |
|---|---|---|
| Aman | own RTX 5060 (main), Kaggle (spare) | [docs/tasks/aman.md](tasks/aman.md) |
| Gourob | Kaggle | [docs/tasks/gourob.md](tasks/gourob.md) |
| Maidul | Kaggle | [docs/tasks/maidul.md](tasks/maidul.md) |

Order, dependencies and shared decisions: [docs/tasks/README.md](tasks/README.md).

**Prompt to give your Claude:** "Clone https://github.com/xDhruboVai/physgen, read `docs/HANDOFF.md` and `docs/tasks/<my name>.md`,
then work through my tasks in order. Check the real state (git log, results folders, Kaggle run status) before trusting any
status written in a document."

## 1. The project in three lines

Detect physics violations in video, name the type (shadow/lighting, mechanics, causality) and locate them in time. Training
data is synthetic (our generator, `physgen/`). The model is a VideoMAE V2 Base encoder (frozen, LoRA or partly fine-tuned)
with a small temporal head (`baseline/`). The goal is that it also works on real and AI-generated video.

## 2. What is done

Checked against the files on 13 December, not copied from older notes.

| Item | State | Evidence |
|---|---|---|
| Pilot data and baselines, pilot fine-tuning (3 seeds) | done | `results/pilot_*`; fine-tuned test_id AUROC 0.852, frozen 0.739 |
| M2 dataset: 29,476 clips, 20,581 pairs, 8 splits | done | restored from backup and revalidated: 0 errors, 0 warnings |
| M2 shortcut audit | done | compliant-vs-violating probes at 0.500-0.501 (`stats/probes.csv` in `m2_extras.pack`) |
| M2 frozen baselines, independent and pairwise, 3 seeds | done | `results/m2_s8_summary.md`, reproduces from the metric files; test_id AUROC 0.744 / 0.757 |
| LoRA rank 8, last 4 blocks, 2,000 scenes, seed 0 | done | `results/kaggle_job7_lora8_last4_s0/`; test_id AUROC 0.776 |
| Last 4 blocks fine-tuned, 2,000 scenes, seeds 0-2 | done | `results/kaggle_job7_unfreeze4_s{0,1,2}/`; test_id AUROC 0.805 / 0.802 / 0.806 (mean 0.804 ± 0.002) |
| Frozen heads on the same 2,000 scenes (A2), 3 seeds, independent and pairwise | done | `results/m2sub_s8_summary.md`; test_id AUROC 0.683 / 0.702 |
| Appearance augmentation code (A5): `baseline/augment.py`, `--augment`, `kaggle/job9*.py` | done (augmented runs pending) | `tests/test_augment.py`; probes unchanged by augmentation, `results/m2_aug_probes.csv` |
| Augmented LoRA-4 run, seed 2 (A6): `results/m2_lora_aug_s2/` | done | 2,000 scenes, 6 epochs, best epoch 4; test_id AUROC 0.783 (unaugmented seed 0: 0.776); ood_subtype 0.694, renderer 0.761; 214 min on RTX 5060, peak GPU 70 C |
| Real and AI video (A3): `tools/a3_real_select.py`, `docs/a3/` | done | 1,000 real WISA clips (705 train / 295 test, split by name hash before training); Physion-Eval 9,569 AI clips downloaded, test only; 1,499 Physion source videos excluded; clips and zip not in git |
| "Before" figures (A4): `results/a4_before_summary.md`, `results/score_{real,ai}_*` | done except Maidul's 4-block seed 0 | real clean-clip false alarms 0.27-0.39; AI AUROC 0.56-0.58 (frozen heads 0.565 +- 0.012, LoRA 0.570); frames.json not in git |
| Scoring ordinary video files | code and tests done, never run on real or AI video | `python -m baseline score`, `tests/test_score.py` |
| Real / AI test set annotation protocol | draft | `docs/real_test_protocol.md` |

## 3. What is left

| Item | Who |
|---|---|
| Fine-tuning comparison: LoRA seeds 1-2, frozen head on the same 2,000 scenes | Gourob, Aman |
| Real video preparation (WISA-80K), AI-generated video (Physion-Eval) | Aman |
| "Before" figures: score real and AI video with the current models | Aman |
| Augmentation (code not written), then augmented runs | Aman writes, all three run |
| Mixing real clips into training (code not written; needs a supervisor answer) | Aman |
| Our own real / AI test set: collect, annotate (two annotators + one adjudicator) | all three |
| Final evaluation, thesis writing | all three |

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

- Commit only text results (`metrics.*`, `run.json`, `*.md`, logs). Weights and predictions are git-ignored; share weights
  through your own private Kaggle dataset or a drive.
- Commit with your own git identity, no "Co-Authored-By" lines.
- Choose model settings on synthetic validation data only, never on the real or AI test sets.
- Physion-Eval is test only, and the source videos it was generated from must not be used in training.
- Three seeds (0, 1, 2) for anything reported as a comparison.
- This repository is public: no tokens, no private links, no personal data.

## 7. Not verified

- `tests/test_pipeline.py`: 5 pass, 3 could not run on the machine used (no `pybullet` for Python 3.13 on Windows). The other
  test files pass. Only data generation needs `pybullet`; training and evaluation do not.
- Nothing has been run on an RTX 5060.

Older notes (history, measurements, pitfalls) are in [docs/archive/](archive/).
