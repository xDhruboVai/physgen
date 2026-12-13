# Handoff: where everything is (7 December 2026)

Written when the project left the RTX 5070 laptop. Everything needed to continue on another machine is either in git or in the
private Kaggle datasets below. Nothing secret is in git.

## 1. Code, docs and small results: git

`https://github.com/xDhruboVai/physgen`, branch `main`. Contains the generator, baselines, Kaggle job scripts, all docs and the
text results (`results/*/metrics.*`, `results/*/run.json`, summaries). Read in this order: `NEXT_STEPS.md`,
`docs/execution_plan.md`, `docs/m2_baselines.md`, `docs/job7_m2_finetune.md`.

## 2. Data and weights: private Kaggle datasets (never make them public)

| what | where | size | restore |
|---|---|---|---|
| Full M2 shards, manifests, configs, logs (all 8 splits) | `gourobg/physgen-m2-full-backup`, file `m2_full.pack` (a zip) | 29 GB | `unzip m2_full.pack -d datasets/` gives `datasets/m2/` |
| M2 features (VideoMAE V2, stride 8), stats tables, dataset card, every model weight in `results/` (frozen heads, pilot fine-tuning, Kaggle smoke) | `gourobg/physgen-m2-extras`, file `m2_extras.pack` (a zip) | 3.2 GB | `unzip m2_extras.pack -d .` from the repo root |
| Training subset (2,000 scenes + all eval splits) for Kaggle runs | `gourobg/physgen-m2-subset` and `maidul619/physgen-m2-subset`, file `m2_subset.pack` | 3.5 GB | `python kaggle/m2_pack.py unpack m2_subset.pack <dest>` |
| Pilot data (older) | `xdhrubo/physgen-pilot-job2` per `kaggle/JOB2.md`; not re-checked | 1.1 GB | `python kaggle/job2_pack.py unpack ...` |

Download: `kaggle datasets download -d gourobg/physgen-m2-full-backup` (needs a token of an account that can see it: gourobg).
Verify after restoring: `python -m physgen validate --root datasets/m2` should print `29476 clips, 20581 pairs, 0 errors`.
The 4 `.part` shards listed as orphans by validate are harmless leftovers.

## 3. Kaggle runs (job 7), results stay on Kaggle until downloaded

| run | account / notebook | state on 7 December |
|---|---|---|
| smoke (3 setups, 1 epoch) | `gourobg/physgen-job7` v1 | done, results in git |
| LoRA rank 8, last 4 blocks, seed 0 | `gourobg/physgen-job7` | done, metrics in git (`results/kaggle_job7_lora8_last4_s0/`), checkpoints in the extras dataset only if copied (see below) |
| 4-block fine-tuning, seed 0 | `maidul619/physgen-job7-u4` | queued; fetch with `python kaggle/push.py --account <token folder> --user maidul619 --slug physgen-job7-u4 output --out results/kaggle_job7_unfreeze4_s0` |

To start another run: edit `kaggle/job7_mode.txt` (`full <lora8_all|lora8_last4|unfreeze4> <seed>`) or use `push.py --job`, push to
GitHub (the notebook clones the repo), then `python kaggle/push.py --account <dir> --user <name> --slug <slug> push --dataset <owner>/physgen-m2-subset --timeout 43200`.

## 4. Not backed up on purpose

- `assets/`, `third_party/`, `.venv/`: rebuilt by the README setup (`fetch-assets` restores the exact files in `assets/manifest.json`).
- `datasets/pilot/`, `datasets/calib*/`, `datasets/ood_check/`, `previews/`: older or scratch data, regenerable; the pilot results are in git.
- Kaggle API tokens and `.env.local`: secrets. Do not upload them. Copy `.env.local` yourself (USB or a password manager) or
  create new tokens at kaggle.com > Settings > API for each account. Folders `~/.kaggle-gourob` and `~/.kaggle-maidul` hold an
  `access_token` file each (the format `kaggle/push.py --account` expects).

## 5. What is left (details in `docs/execution_plan.md`)

**Kaggle runs are split between Gourob and Maidul in `docs/kaggle_work_split.md` (9 December 2026)**: each runs the remaining job 7
seeds on their own account, Gourob also runs job 8 (frozen heads on the same 2,000 scenes).

Finish the job 7 comparison (4-block run, seeds 1-2, frozen head on the same 2,000 scenes), then the "before" figures on real and
AI-generated video (needs real clips and supervisor answers), augmentation, optional real-clip mixing, final evaluation and writing.

## 6. Local compressed backup (7 December 2026)

`datasets/transfer/` on the old laptop holds `m2_full_xz.pack` (7.2 GB, all splits, xz) and `m2_extras.pack` (3.2 GB, features,
stats, card, weights) plus `RESTORE.txt`. Both were verified byte for byte against the source (`tools/verify_pack.py`: 317 members,
0 mismatches). Checksums: `docs/transfer_SHA256SUMS.txt` (`sha256sum -c` after copying). The Kaggle copies listed in section 2
for `physgen-m2-full-backup` / `physgen-m2-extras` were NOT uploaded (stopped on request); only the `physgen-m2-subset` datasets exist.
