# Who does what, and in which order

Status on 23 December 2026: stages 1-3 done except collecting test videos (stage 3: augmented runs, A4, A5 probe settings, A6, A6b, G7a, G7; PRs #6-#11). A7 adjudication tool done (PR #15), labels pending. After the supervisor meeting of 20 December ([../supervisor/11_meeting_2026-12-20.md](../supervisor/11_meeting_2026-12-20.md)) the plan changed: our own test set is 300 AI clips from three generators (100 each, natural prompts) plus 100 real violation-free clips (D6), real video is not mixed into training (old A8 dropped), a VLM baseline (new A8) is added, and the final evaluation reports every metric per generator. Next (stages split across all four members on 21 December): D1 (Dhrubo, reviewed by an independent Claude Opus agent) is done; G6a (Gourob) and M3a (Maidul) are done; A8a (Aman, zero-shot VLM) is done; A8b (VLM fine-tune; Dhrubo since 28 December): two versions of seed 0 run ([result](../../results/a8b_vlm_lora_summary.md)); seeds 1 and 2 of the decision-loss version are running (started 29 December). G4 (100 LTX-Video clips) is done (29 December); D2 (Wan 2.2): clips 1-67 done, 68-100 after the Kaggle hours reset on 2 January 2027. Stage 2 generation can start with the pilot of 7 clips per generator (below). All work comes in as PRs.

Updated 22 December 2026, after the supervisor's email answers ([record](../supervisor/11_meeting_2026-12-20.md#email-answers-22-december-2026)): Veo 3.1, Kling 2.5 and Wan 2.2 are approved, 100 clips each, but the team wants to generate for free. The supervisor left the choice to the team, which uses [three open models](#generator-choice-final-23-december-2026) (final, 23 December 2026). The 100 real clips come from the existing dataset Physics-IQ, so nobody films real clips any more. Dhrubo selected them (D3, done 28 December 2026).

Updated 21 December 2026: stages 1 and 2 split across all four members (table rows 4 and 5; Dhrubo now has tasks: [dhrubo.md](dhrubo.md)).

Task files: [aman.md](aman.md), [gourob.md](gourob.md), [maidul.md](maidul.md), [dhrubo.md](dhrubo.md).

| Stage | Aman (RTX 5060) | Gourob (Kaggle) | Maidul (Kaggle) | Dhrubo | Needs |
|---|---|---|---|---|---|
| 1. Done | ~~A1 setup and data~~, ~~A2 frozen heads on 2,000 scenes~~, ~~A3 real and AI video~~ | ~~G1 LoRA seed 1~~, ~~G2 LoRA seed 2~~ | ~~M0 4-block seed 0~~, ~~M1 seed 1~~, ~~M2 seed 2~~ | | |
| 2. Done | ~~A4 "before" figures~~, ~~A5 augmentation code~~ (probe settings confirmed) | ~~G3 comparison table~~ (done by Dhrubo) | ~~send 4-block seed 0 `best.pt` + `run.json` to Aman~~ (release `weights-m2_unfreeze4_s0`) | | |
| 3. Done | ~~A6 augmented run seed 2~~; ~~A6b score augmented runs on real/AI video~~ | ~~G5 augmented run seed 0, weights as a release~~; ~~G7a pack check~~, ~~G7 augmentation table~~ | ~~M4 augmented run seed 1, weights as a release~~; ~~4-block weights as releases~~ | | job 9 files are on `main` |
| 4. Now (in parallel; "stage 1" of the four-way split) | A8 VLM baseline (~~A8a zero-shot~~ done; A8b LoRA fine-tune moved to Dhrubo, 28 December; seeds 1 and 2 running) | ~~G6a annotation page~~ done | ~~M3a ingest tool~~ done | ~~D1 prompt list~~ done, reviewed by an independent Claude Opus agent | nothing |
| 5. Next ("stage 2": generate, one generator per person, and select the real clips) | A7 adjudicate labels (400 clips) | G6 annotate all 400 | M3 generate all 100 prompts on generator 2, then M5 annotate all 400 | ~~G4 (from Aman, 28 December): all 100 prompts on generator 1~~ done 29 December; D2: all 100 prompts on generator 3, clips 1-67 done, 68-100 after 2 January 2027; ~~D3 select 100 real clips from Physics-IQ~~ done; one common ingest (proposal: Dhrubo, not decided) | pilot of 7 clips before each generator's 100; order: generation and selection, one common ingest, annotation, adjudication |
| 6 | A9 final evaluation (every model, per generator) | writing | writing | | A7 final labels, A8 results |
| 7 | writing | writing | writing | writing | results |

Totals stay 300 AI clips (100 per generator) and 100 real clips (from Physics-IQ, D3).

Writing split (proposal, change it if you agree on another; Dhrubo has none assigned yet): Gourob: data generator and dataset chapter. Maidul: model and
fine-tuning experiments. Aman: generalisation, real/AI evaluation and discussion. Everyone checks the others' numbers against
the `metrics.json` files. The older report describes a previous generator, so method and results need rewriting.

## Generator choice (final, 23 December 2026)

On 22 December 2026 the supervisor approved Veo 3.1, Kling 2.5 and Wan 2.2, 100 clips each. The team wants to generate for free, and the
supervisor then left the choice to the team (23 December 2026). We use three models with open weights, run on free Kaggle GPUs or our own RTX 5060. Nobody
pays for a plan. LTX-Video and CogVideoX replace Veo and Kling, and Wan 2.2 is used in its small open version. **The pilot can start now.**

| Generator | Who | Model | Hugging Face | Licence |
|---|---|---|---|---|
| 1 | Dhrubo (G4, on Aman's Kaggle account) | LTX-Video 2B (Lightricks), version `2b-0.9.6-distilled` | `Lightricks/LTX-Video` | LTX-Video Open Weights License |
| 2 | Maidul (M3) | CogVideoX-5B (Zhipu AI) | `zai-org/CogVideoX-5b` | CogVideoX License, free for academic research |
| 3 | Dhrubo (D2) | Wan 2.2 TI2V-5B (Alibaba) | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Apache 2.0 |
| Backup, if one fails the pilot | | Kandinsky 5.0 T2V Lite | | MIT |

**Pilot first.** Nobody has tested these models on our hardware and their speed there is unknown (the CogVideoX-5B model card says that
quantised inference can run on a free T4 Colab). Before the 100 clips, each generator makes 7 pilot clips, one per scene type (prompt
ids 1-7). Check that it runs on a Kaggle T4, the time per clip, and that the clips are usable and not mostly warped.

**Then the 100 clips.** Three generators, 100 clips each, the same 100 prompts. Fix one set of settings per model after the pilot and use
it for all 100 prompts. Never pick or regenerate a clip by whether it shows a violation. Record the exact model version, the settings
and the seed of every clip in `metadata.csv`.

**Limitation.** CogVideoX-5B makes 6 s clips at 8 fps, so one native frame is 3 frames at 24 fps. Its onsets and offsets are coarser than
those of the other generators, but still inside the 6-frame tolerance of the protocol (section 2).

## Ingest and blinding

`sources.csv` shows which generator made each clip, so it is not committed or shown to the annotators before both label files are in.

- Each person's PR (G4, M3, D2, D3) contains their `metadata.csv` and the pasted output of `python tools/m3_ingest.py check <folder>`, and
  says where the raw videos are kept. Nobody runs their own ingest.
- The ingest is one common run over everyone's folders ([how to](../test_ai/README.md#from-raw-videos-to-the-blind-test-set-m3a)). Whoever
  runs it must not be an annotator, so not Gourob or Maidul. Proposal: Dhrubo; not decided yet.
- `sources.csv` is committed after both label files are in, the private mapping never.
- Dhrubo makes the clips of generators 1 and 3 and neither annotates nor adjudicates; Gourob and Aman should not look at any generated
  clips before the labels are in. Limitation that remains, to be stated in the thesis: Maidul makes the generator 2 clips and also
  annotates them.

## Questions for the supervisor (team, ask early)

Answered on 20 December 2026 (see [../supervisor/11_meeting_2026-12-20.md](../supervisor/11_meeting_2026-12-20.md)): real video in training is not necessary, so it is not mixed in (old A8 dropped).

Answered by email on 22 December 2026 (same record):

- Physics-IQ is our real violation-free set, instead of filming 100 clips ourselves.
- Veo 3.1, Kling 2.5 and Wan 2.2 are approved, 100 clips each. Commercial AI video in the test set is accepted for these generators (question 4).
- The VLM is an extra baseline next to the current models, not a replacement.

Questions 1-3 are still open:

1. What is the deadline? If it is close, drop A8b (VLM fine-tune) and keep the zero-shot VLM.
2. Are the promised comparisons with AI chat models and human annotators, mAP and calibration still required?
3. Is domain generalisation to unseen AI video the main contribution? (The meeting added a per-generator test, but not the answer to this.)
4. ~~May commercial AI-generated videos be used in our test set if model, version and prompt are recorded?~~ Yes, for the three approved generators (22 December 2026).

Decided by Dhrubo, 29 December 2026:

- A clip in which the event of its prompt does not happen is not a violation for that reason
  ([protocol section 3](../real_test_protocol.md#3-what-counts-as-a-violation)).

Assumed until confirmed (the supervisor has not said otherwise; ask at the next meeting):

- The VLM outputs violation yes/no, class and onset/offset.
- The VLM is tried zero-shot first, then fine-tuned.
- Compute is Kaggle T4 x2 and Aman's RTX 5060, so a small open VLM (for example Qwen2.5-VL 3B or 7B).

## If time runs short

Keep: the fine-tuning comparison, the "before" figures, augmentation, the 400-clip test set (300 AI + 100 real), final evaluation, writing. Drop first: A8b (VLM fine-tune), then fewer clips per generator.

## Reporting

When a task is done: open a pull request as described in [../CONTRIBUTING.md](../CONTRIBUTING.md) (one task per PR, `tools/check_pr.py`
must pass, your task file and the `docs/HANDOFF.md` tables updated in the same PR). Dhrubo reviews and merges following
[../MERGING.md](../MERGING.md); nobody pushes to `main` directly.
