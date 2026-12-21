# Who does what, and in which order

Status on 21 December 2026: stages 1-3 done except collecting test videos (stage 3: augmented runs, A4, A5 probe settings, A6, A6b, G7a, G7; PRs #6-#11). A7 adjudication tool done (PR #15), labels pending. After the supervisor meeting of 20 December ([../supervisor/11_meeting_2026-12-20.md](../supervisor/11_meeting_2026-12-20.md)) the plan changed: our own test set is 300 AI clips from three generators (100 each, natural prompts) plus 100 real violation-free clips recorded by the team (D6), real video is not mixed into training (old A8 dropped), a VLM baseline (new A8) is added, and the final evaluation reports every metric per generator. Next (stages split across all four members on 21 December): D1 (Dhrubo) and M3b (review by an independent Claude Opus agent in place of Maidul) are done; remaining stage 1: M3a (Maidul), G6a (Gourob), A8 (Aman). Stage 2 generation can start once M3a is in (D1 is done). All work comes in as PRs.

Updated 21 December 2026: stages 1 and 2 split across all four members (table rows 4 and 5; Dhrubo now has tasks: [dhrubo.md](dhrubo.md)).

Task files: [aman.md](aman.md), [gourob.md](gourob.md), [maidul.md](maidul.md), [dhrubo.md](dhrubo.md).

| Stage | Aman (RTX 5060) | Gourob (Kaggle) | Maidul (Kaggle) | Dhrubo | Needs |
|---|---|---|---|---|---|
| 1. Done | ~~A1 setup and data~~, ~~A2 frozen heads on 2,000 scenes~~, ~~A3 real and AI video~~ | ~~G1 LoRA seed 1~~, ~~G2 LoRA seed 2~~ | ~~M0 4-block seed 0~~, ~~M1 seed 1~~, ~~M2 seed 2~~ | | |
| 2. Done | ~~A4 "before" figures~~, ~~A5 augmentation code~~ (probe settings confirmed) | ~~G3 comparison table~~ (done by Dhrubo) | ~~send 4-block seed 0 `best.pt` + `run.json` to Aman~~ (release `weights-m2_unfreeze4_s0`) | | |
| 3. Done | ~~A6 augmented run seed 2~~; ~~A6b score augmented runs on real/AI video~~ | ~~G5 augmented run seed 0, weights as a release~~; ~~G7a pack check~~, ~~G7 augmentation table~~ | ~~M4 augmented run seed 1, weights as a release~~; ~~4-block weights as releases~~ | | job 9 files are on `main` |
| 4. Now (in parallel; "stage 1" of the four-way split) | A8 VLM baseline (A8a zero-shot, A8b LoRA fine-tune) | G6a annotation page | M3a ingest tool; ~~M3b review of Dhrubo's prompts~~ done | ~~D1 prompt list~~ done, reviewed (M3b) | nothing |
| 5. Next ("stage 2": generate and record, one generator per person) | A8r record 25 real clips (prompts 76-100; must not block A8); A7 adjudicate labels (400 clips) | G4 generate all 100 prompts on generator 1, record 25 real clips (prompts 26-50), then G6 annotate all 400 | M3 generate all 100 prompts on generator 2, record 25 real clips (prompts 51-75), ingest, then M5 annotate all 400 | D2 generate all 100 prompts on generator 3; D3 record 25 real clips (prompts 1-25) | D1 prompts, M3a tool, G6a page; order: generation, ingest, annotation, adjudication |
| 6 | A9 final evaluation (every model, per generator) | writing | writing | | A7 final labels, A8 results |
| 7 | writing | writing | writing | writing | results |

Totals stay 300 AI clips (100 per generator) and 100 real clips (25 per person).

Writing split (proposal, change it if you agree on another; Dhrubo has none assigned yet): Gourob: data generator and dataset chapter. Maidul: model and
fine-tuning experiments. Aman: generalisation, real/AI evaluation and discussion. Everyone checks the others' numbers against
the `metrics.json` files. The older report describes a previous generator, so method and results need rewriting.

## Questions for the supervisor (team, ask early)

Answered on 20 December 2026 (see [../supervisor/11_meeting_2026-12-20.md](../supervisor/11_meeting_2026-12-20.md)): real video in training is not necessary, so it is not mixed in (old A8 dropped).

1. What is the deadline? If it is close, drop A8b (VLM fine-tune) and keep the zero-shot VLM.
2. Are the promised comparisons with AI chat models and human annotators, mAP and calibration still required?
3. Is domain generalisation to unseen AI video the main contribution? (The meeting added a per-generator test, but not the answer to this.)
4. May commercial AI-generated videos be used in our test set if model, version and prompt are recorded? (Needed for the three generators.)

Assumed until confirmed (the supervisor has not said otherwise; ask at the next meeting):

- Which three generators: Veo 3.1, Kling 2.5 and Wan 2.2 (proposal; Wan because its open weights run free).
- The VLM is in addition to the VideoMAE models (compared in A9), not a replacement.
- The VLM outputs violation yes/no, class and onset/offset.
- The VLM is tried zero-shot first, then fine-tuned.
- Compute is Kaggle T4 x2 and Aman's RTX 5060, so a small open VLM (for example Qwen2.5-VL 3B or 7B).

## If time runs short

Keep: the fine-tuning comparison, the "before" figures, augmentation, the 400-clip test set (300 AI + 100 real), final evaluation, writing. Drop first: A8b (VLM fine-tune), then fewer clips per generator.

## Reporting

When a task is done: open a pull request as described in [../CONTRIBUTING.md](../CONTRIBUTING.md) (one task per PR, `tools/check_pr.py`
must pass, your task file and the `docs/HANDOFF.md` tables updated in the same PR). Dhrubo reviews and merges following
[../MERGING.md](../MERGING.md); nobody pushes to `main` directly.
