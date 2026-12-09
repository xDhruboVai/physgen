# Kaggle work split: Gourob and Maidul (from 9 December 2026)

What is left of job 7 (fine-tuning on the 2,000-scene M2 subset, `docs/job7_m2_finetune.md`), split so each person runs it on
their own Kaggle account with their own copy of the private subset dataset. Nobody needs another person's token: each person
pushes their own runs. Dhrubo has no Kaggle account token for Maidul.

## Who runs what

| # | Owner | Job file (`--job`) | Notebook slug | What | Estimate on a T4 |
|---|---|---|---|---|---|
| G1 | Gourob | `job7_lora4_s1.py` | `physgen-job7-lora4-s1` | LoRA rank 8, last 4 blocks, seed 1 | about 4-5 h (seed 0: 3.75 h training + scoring) |
| G2 | Gourob | `job7_lora4_s2.py` | `physgen-job7-lora4-s2` | same, seed 2 | about 4-5 h |
| G3 | Gourob | `job8.py` | `physgen-job8` | frozen heads on the same 2,000 scenes: stride-8 features, then independent and pairwise heads, seeds 0-2 | not measured; feature export is most of it (guess 2-4 h) |
| M0 | Maidul | `job7_u4_s0.py` | `physgen-job7-u4` | 4-block fine-tuning, seed 0. **Already pushed on 7 December: only fetch the output** | done or running |
| M1 | Maidul | `job7_u4_s1.py` | `physgen-job7-u4-s1` | 4-block fine-tuning, seed 1 | about 4-5 h |
| M2 | Maidul | `job7_u4_s2.py` | `physgen-job7-u4-s2` | 4-block fine-tuning, seed 2 | about 4-5 h |

Totals: Gourob about 11-14 GPU-hours, Maidul about 9-10 more. Both fit in one week of Kaggle's weekly GPU quota (check the
remaining quota on kaggle.com before pushing). Each run is its own notebook slug, so runs never overwrite each other. Run them one
after another on one account unless Kaggle lets you start a second GPU session.

The runs do not depend on each other. Order inside each person's list does not matter; if quota is short, do G3 and M0 first
(they complete the like-for-like seed-0 comparison), then seeds 1-2.

## How to run (both people)

One-time setup on your own computer: clone the repo, `pip install kaggle`, create a token at kaggle.com > Settings > API, and put it
in its own folder as `access_token` (e.g. `~/.kaggle-me/access_token`, `chmod 600`). Never commit or send the token.

```bash
git pull                                   # the notebook clones GitHub, so the job files must be on GitHub (they are)
python kaggle/push.py --account ~/.kaggle-me --user <your kaggle name> --slug <slug> push --job <job file> --dataset <your kaggle name>/physgen-m2-subset --timeout 43200
python kaggle/push.py --account ~/.kaggle-me --user <your kaggle name> --slug <slug> status
python kaggle/push.py --account ~/.kaggle-me --user <your kaggle name> --slug <slug> logs -f
```

Example, Gourob's G1:

```bash
python kaggle/push.py --account ~/.kaggle-gourob --user gourobg --slug physgen-job7-lora4-s1 push --job job7_lora4_s1.py --dataset gourobg/physgen-m2-subset --timeout 43200
```

Example, Maidul fetching M0 (and later M1, M2 the same way with their slugs):

```bash
python kaggle/push.py --account ~/.kaggle-maidul --user maidul619 --slug physgen-job7-u4 output --out results/kaggle_job7_unfreeze4_s0
```

If a run ends with `JOB7 PAUSED`, push the same command again (training resumes only within one session, so a paused run on Kaggle
restarts; the 540-minute limit is set so this should not happen).

## When a run finishes

1. Fetch the output into `results/` with the folder names below (`output --out ...`).
2. Commit only the text results: `metrics.*`, `run.json`, `*.md`, the log. Do **not** commit checkpoints (`*.pt`) or predictions;
   keep them on Kaggle or in your own storage and say where in the commit message.
3. Push to GitHub, and post in the team chat which run is done.

| Run | Results folder |
|---|---|
| G1, G2 | `results/kaggle_job7_lora8_last4_s1`, `..._s2` |
| G3 | `results/kaggle_job8_m2sub` (holds `m2sub_s8_head_s0..2`, `m2sub_s8_pairwise_s0..2`, `m2sub_s8_summary.md`) |
| M0, M1, M2 | `results/kaggle_job7_unfreeze4_s0`, `..._s1`, `..._s2` |

When all six are in, Dhrubo writes the comparison (mean ± std over 3 seeds per setup, `python -m baseline.aggregate`) into
`docs/job7_m2_finetune.md`.

## Not on Kaggle (needs people or code first)

- "Before" figures on real and AI-generated video: needs the real clips (WISA-80K preparation, Physion-Eval) and the supervisor's
  answers (`docs/execution_plan.md` section 6).
- Augmentation and real/synthetic mixing: the code is not written yet; they become Kaggle runs once it is.
- Real / AI-generated test set: annotation by people (`docs/real_test_protocol.md`).
