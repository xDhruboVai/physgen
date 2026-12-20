# Who does what, and in which order

Status on 20 December 2026: stages 1-3 done except collecting test videos (stage 3: augmented runs, A4, A5 probe settings, A6, A6b, G7a, G7; PRs #6-#11). A7 adjudication tool done (PR #15), labels pending. Next: collecting and annotating test videos (G4/M3, G6/M5, A7). A8 waits for the supervisor. All work comes in as PRs.

| Stage | Aman (RTX 5060) | Gourob (Kaggle) | Maidul (Kaggle) | Needs |
|---|---|---|---|---|
| 1. Done | ~~A1 setup and data~~, ~~A2 frozen heads on 2,000 scenes~~, ~~A3 real and AI video~~ | ~~G1 LoRA seed 1~~, ~~G2 LoRA seed 2~~ | ~~M0 4-block seed 0~~, ~~M1 seed 1~~, ~~M2 seed 2~~ | |
| 2 | ~~A4 "before" figures~~, ~~A5 augmentation code~~ (probe settings confirmed) | ~~G3 comparison table~~ (done by Dhrubo), G4 collect test videos | M3 collect test videos; ~~send 4-block seed 0 `best.pt` + `run.json` to Aman~~ (release `weights-m2_unfreeze4_s0`) | |
| 3. Now | ~~A6 augmented run seed 2~~; ~~A6b score augmented runs on real/AI video~~ | ~~G5 augmented run seed 0, weights as a release~~; then ~~G7a pack check~~, ~~G7 augmentation table~~ | ~~M4 augmented run seed 1, weights as a release~~; ~~4-block weights as releases~~ | job 9 files are on `main` |
| 4 | A7 adjudicate labels, A8 real mixing, A9 final evaluation | G6 annotate (annotator 1) | M5 annotate (annotator 2) | videos collected; supervisor answers |
| 5 | writing | writing | writing | results |

Writing split (proposal, change it if you agree on another): Gourob: data generator and dataset chapter. Maidul: model and
fine-tuning experiments. Aman: generalisation, real/AI evaluation and discussion. Everyone checks the others' numbers against
the `metrics.json` files. The older report describes a previous generator, so method and results need rewriting.

## Questions for the supervisor (team, ask early)

1. May real video be used in training, given the title says "synthetic supervised"? (blocks A8)
2. What is the deadline? If it is close, drop A8 and present real mixing as future work.
3. Are the promised comparisons with AI chat models and human annotators, mAP and calibration still required?
4. Is domain generalisation to unseen AI video the main contribution?
5. May commercial AI-generated videos be used in our test set if model, version and prompt are recorded?

## If time runs short

Keep: the fine-tuning comparison, the "before" figures, augmentation, final evaluation, writing. Drop: real mixing (A8).

## Reporting

When a task is done: open a pull request as described in [../CONTRIBUTING.md](../CONTRIBUTING.md) (one task per PR, `tools/check_pr.py`
must pass, your task file and the `docs/HANDOFF.md` tables updated in the same PR). Dhrubo reviews and merges following
[../MERGING.md](../MERGING.md); nobody pushes to `main` directly.
