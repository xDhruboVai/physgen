# Reviewing and merging PRs (for Dhrubo and his Claude)

Our only job is to merge. The authors follow `docs/CONTRIBUTING.md`; this file is the review side. Give it to your Claude
with: "Review and merge the open PRs following `docs/MERGING.md`."

## 1. Every PR, in this order

```bash
gh pr list                                   # what is open
gh pr view <n>                               # read the description: task id, evidence, commands, open questions
gh pr checks <n>                             # the "PR check" workflow must be green
gh pr checkout <n>
python tools/check_pr.py --base origin/main --tests     # same check locally; every line PASS (WARN: read it)
git diff origin/main...HEAD --stat           # does the list of files match what the PR says it does?
```

Send it back (comment with `gh pr comment <n> --body "..."`, then wait) if any of these hold:

- the check is red, or `check_pr.py` prints a FAIL;
- the template is not filled in, or a number has no file behind it;
- a result has no command, or comes from a script that is not in the repo;
- the PR mixes unrelated tasks, or changes files the task does not need;
- weights, predictions, videos, tokens or personal data are in the diff.

## 2. Checks by kind of PR

**Results** (new `results/` folders):

- Open `run.json`: setup, seed, epochs, `max_train_scenes` (via the command), `augment`, `aug_strength` match the task file.
- Open `metrics.json`: the numbers quoted in the PR and in the docs are exactly the ones there.
- The Kaggle log, if included, ends with `COMPLETE`, not `PAUSED`.
- Comparisons have three seeds, or say clearly that they do not. Reproduce any table they add:
  `python -m baseline.aggregate --out /tmp/check.md "<label>=results/<glob>"` and compare with theirs.
- No model setting was chosen on a real or AI test set.

**Code** (`baseline/`, `physgen/`, `tools/`, `kaggle/`):

- Tests were added or changed for the new behaviour, and the whole suite passes (CI runs it).
- New options are recorded in `run.json` (or wherever the result says how it was made), with a default that keeps old runs
  reproducible.
- Kaggle job files: run `python kaggle/push.py --slug <slug> push --job <file> --dataset xdhrubo/purple-yak-teapot-x7q2 --dry-run`
  and read the metadata. Never push a real Kaggle run while reviewing.

**Docs**:

- Every "done" claim points at a file on `main` or in the PR. Every number matches that file.
- The author's task file and `docs/HANDOFF.md` (sections 2 and 3) agree with each other and with the PR.
- Nothing private (tokens, e-mail addresses, private links).

## 3. Merging

`main` is protected (since 15 December): no direct pushes, no force pushes, and a PR merges only with one approval, a green
`check` job, the branch up to date with `main`, and every review conversation resolved. Authors cannot approve their own
PR. Dhrubo (admin) can still push to `main` in an emergency; keep that for fixes to the process itself.

```bash
gh pr review <n> --approve                   # main is protected: one approval + green "check" + up to date with main
gh pr merge <n> --merge --delete-branch      # a merge commit keeps each author's own commits and identity
git checkout main && git pull
```

- Merge the oldest ready PR first. After each merge, re-run the checks of the next PR (GitHub re-runs CI when you click
  "Update branch", or ask the author to rebase).
- **Conflicts in `docs/HANDOFF.md` or `docs/tasks/README.md`** are normal: two PRs edit the same tables. Keep both sides'
  rows, check the result reads as one table, run `python tools/check_pr.py` again. Conflicts in code or `results/`: send it
  back to the author to rebase; do not resolve them for them.
- After merging, check `main`: `python -m pytest -q tests --ignore=tests/test_pipeline.py` passes.

## 4. After the merge

- Status table in `docs/tasks/README.md`: strike through the finished task if the author did not.
- If the PR unblocks someone (job 9 weights released, so Aman can score them), tell that person.
- A follow-up the review found that the author should fix: open a GitHub issue assigned to them
  (`gh issue create --assignee <github name> --title "..." --body "..."`) instead of fixing it yourself.

GitHub names: Aman `fatinaman`, Gourob `gourobgupta-05`, Maidul `maidulislam2-arch`, Dhrubo `xDhruboVai`.
