# Who does what, and in which order

| Stage | Aman (RTX 5060) | Gourob (Kaggle) | Maidul (Kaggle) | Needs |
|---|---|---|---|---|
| 1. Now | A1 setup and data, A2 frozen heads on 2,000 scenes, A3 real and AI video | G1 LoRA seed 1, G2 LoRA seed 2 | M0 check 4-block seed 0, M1 seed 1, M2 seed 2 | nothing |
| 2 | A4 "before" figures, A5 augmentation code | G3 comparison table, G4 collect test videos | M3 collect test videos | A3; all job 7 runs for G3 |
| 3 | A6 augmented run seed 2 | G5 augmented run seed 0 | M4 augmented run seed 1 | A5 merged and pushed |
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

When a task is done: commit the text results, push, and tell the team. Update the "What is done" table in `docs/HANDOFF.md`.
