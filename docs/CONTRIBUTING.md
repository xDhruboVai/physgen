# How to hand in work (for Aman, Gourob, Maidul and Dhrubo)

Dhrubo reviews and merges (his own PRs are reviewed by another team member). Every change reaches `main` through a pull request (PR) that can be checked without asking
you anything. If a reviewer has to guess, the PR is sent back. Give this file to your Claude together with your task file.

## 1. The workflow

```bash
git checkout main && git pull
git checkout -b <your name>/<task id>-<short name>      # e.g. gourob/g5-job9-s0, aman/a6b-score-aug
# ... do the task, commit as you go (your own git identity, no "Co-Authored-By" lines) ...
git fetch && git rebase origin/main                    # always start the PR from the current main
python tools/check_pr.py --tests                       # must print PASS; fix every FAIL before opening the PR
git push -u origin HEAD
gh pr create --fill                                     # then fill in the template that opens
```

- **One task per PR** (G5, A6b, ...). Two tasks means two branches, unless one cannot be checked without the other.
- **`main` is protected:** pushes to it are refused; a PR merges only after Dhrubo approves it, the `check` job is green
  and the branch is up to date with `main`.  Never force-push a branch after someone has started reviewing it; add commits instead.
- If `main` moves while your PR is open and GitHub reports a conflict, rebase again and push with
  `git push --force-with-lease` (only before review has started) or merge `origin/main` into your branch.
- GitHub runs the same check (`.github/workflows/pr-check.yml`) on every PR. A red check is not merged.

## 2. What a PR must contain

Fill in every part of `.github/pull_request_template.md`. In particular:

1. **Task id and what changed**, in two or three lines.
2. **Evidence for every number.** Each number in the PR text or in a doc must come from a file in the PR or on `main`, and
   you name that file (`results/<folder>/metrics.json`, key `test_id.auroc`). Copy numbers, do not retype them.
3. **The command that produced each result**, copied from your terminal, with every option. A result whose command is not
   in the PR, or a result made by a script that is not in the repo, is not merged. Put new scripts in `tools/` (or
   `baseline/`, `physgen/` if they belong there) in the same PR.
4. **Run settings recorded.** Every training run folder has `run.json` and `metrics.json`. Fine-tuning `run.json` files
   record `seed`, `augment` and `aug_strength` (the code does this since 14 December; older runs do not).
5. **Docs updated in the same PR:** mark the task done in your task file (`docs/tasks/<you>.md`) with the result and the
   file it is in, and update the matching row of `docs/HANDOFF.md` (sections 2 and 3). Write only what you checked.
6. **Open questions and anything you did not check**, said plainly ("seed 1 only", "not run on the full set").

## 3. What never goes into git

- Weights (`*.pt`), predictions (`*.parquet`), videos, frames, `*.npz` / `*.npy`, archives, datasets. `.gitignore` catches most
  of them; `tools/check_pr.py` catches the rest.
- Tokens, `kaggle.json`, `access_token`, private links, e-mail addresses, personal data. The repository is public.
- Files with a BOM or Windows line endings. In VS Code: bottom bar, choose "UTF-8" (not "UTF-8 with BOM") and "LF".
  Git can do the line endings for you: `git config core.autocrlf input`.

## 4. Sharing weights

You all have write access, so weights go into a GitHub release, one release per run folder:

```bash
gh release create weights-<run folder name> --title "Weights: <run folder name>" \
  --notes "<task id>, <setup>, seed <n>, test_id AUROC <value from metrics.json>. Results: results/<folder>/" \
  results/<folder>/<run folder>/best.pt results/<folder>/<run folder>/run.json
```

Example run folder name: `m2_lora8_last4_aug_s0`. Put the release link in the PR and in your task file. Whoever needs the
weights downloads them with `gh release download weights-<run folder name> -D results/<folder>/<run folder>/`.

## 5. Results from Kaggle

`python kaggle/push.py ... output --out results/<folder>` downloads everything, weights and predictions included. Commit
only the text files (`git add results/<folder>/**/*.json results/<folder>/**/*.md results/<folder>/*.log`); `.gitignore` keeps
`*.pt` and predictions out. Check that the log ends with `TRAINING AND SCORING COMPLETE`, not `PAUSED`.

## 6. Rules that also apply (from `docs/HANDOFF.md`, section 6)

- Choose model settings on synthetic validation data only, never on the real or AI test sets.
- Physion-Eval is test only; its source videos must not be used in training.
- Three seeds (0, 1, 2) for anything reported as a comparison.
