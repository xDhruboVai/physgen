# Dhrubo's tasks

Read [../HANDOFF.md](../HANDOFF.md) first. Dhrubo owns the repository (GitHub handle `xDhruboVai`) and, until 21 December 2026, only
reviewed and merged. From now on he also has the tasks below. Generator 3 is his only generator.

Hand in every task as a pull request: follow [../CONTRIBUTING.md](../CONTRIBUTING.md) (branch, `tools/check_pr.py`, PR template).

## D1. Prompt list (stage 1, do first, small PR) — DONE

Moved here from Gourob (was G4a). Write 100 natural prompts in `docs/test_ai/prompts.csv`, columns `prompt_id,scenario,prompt` (ids 1-100).
Supervisor decision of 20 December 2026: the prompts describe ordinary scenes and never ask for a violation.

- Our scope only: rigid objects, static camera, 2-6 s, scenarios like ours: ball dropped or bouncing, block sliding down a ramp,
  billiard or marble collisions, dominoes, a stack of blocks toppling, and a few other everyday rigid-object scenes.
- A light source may be described so that shadows are visible.
- Never use words like impossible, glitch, magic, wrong or floating.
- The same 100 prompts are used for all three generators, so the generators can be compared on the same scenes. The same prompt ids
  were also meant to decide who films which real clip; nobody films any more (22 December 2026, see D3).

The list was reviewed by an independent Claude Opus agent on 21 December 2026 (review is a comment on PR #21; 23 prompts were replaced after it).

Done: `docs/test_ai/prompts.csv` (100 prompts, 7 scenarios, interleaved), description in `docs/test_ai/README.md`, checker
`tools/check_prompts.py` (prints OK), test `tests/test_check_prompts.py`. Reviewed by an independent Claude Opus agent (see above); the checker also requires "shadow" in every prompt.

Done when: `docs/test_ai/prompts.csv` has exactly 100 rows with ids 1-100 and no forbidden word, the independent review is done, and
`tools/check_pr.py` passes.

## D2. Generate AI test videos on generator 3 (stage 2)

Follow `docs/real_test_protocol.md`, section 1. Can start now, with the
pilot. Generator 3: Wan 2.2 TI2V-5B, open weights, run on a free Kaggle GPU. Model version,
pilot (7 clips first) and rules for the settings: [Generator choice](README.md#generator-choice-final-23-december-2026). It makes 100 clips from all 100 prompts, so you
only need to run one generator. For every clip record generator,
exact version, `prompt_id`, date, seed or settings and the generator's terms-of-use note. Do not force or select violations. Keep the
videos out of git: use a private Kaggle dataset or a shared drive, and say which in the PR. Write a
`metadata.csv` next to them (columns as in `tools/m3_ingest.py`) and run `python tools/m3_ingest.py check <folder>`. Do not run the ingest
yourself: it is one common run, see [Ingest and blinding](README.md#ingest-and-blinding).

Notebook: [../../kaggle/gen_wan22.ipynb](../../kaggle/gen_wan22.ipynb) (import it on the Kaggle website, GPU T4 x2, Internet On, Run All).
Its default is the pilot (prompts 1-7). Settings: 1280x704, 81 frames at 24 fps, seed 1000 + prompt id; about 21 minutes per clip
on T4 x2. Status, 29 December 2026: clips 1-67 done, 68-100 after the Kaggle hours reset on 2 January 2027.

Done when: the 100 generator 3 clips exist, and the PR contains your `metadata.csv` and the pasted output of `m3_ingest.py check` and
says where the raw videos are kept (no `sources.csv`).

## G4. Generate AI test videos on generator 1 (from Aman, 28 December 2026) — DONE (29 December 2026)

LTX-Video 2B, version `2b-0.9.6-distilled`, same rules and "done when" as D2, with a pilot of 7 clips first. Runs on Aman's Kaggle account, with
Aman's agreement. Notebook: `kaggle/gen_ltx.ipynb` (1216x704, 97 frames at 24 fps,
seed 2000 + prompt id). The first Kaggle run (T4 x2) stopped in the self-test: out of memory in attention. Fixed by computing
attention in fp32 (weights stay bf16), verified on a T4.

Done: 100 clips, 1216x704, 97 frames at 24 fps. `python tools/m3_ingest.py check` on the folder: 100 ok, 0 rejected. Metadata:
`docs/test_ai/metadata_ltx.csv`. The raw videos are on Dhrubo's computer and in the output of the private Kaggle notebooks, not
in git. The clips were checked by still frames only. Aman does not need to look at the clips: Aman resolves the labelling disagreements (A7).

## A8b. Fine-tune the VLM (from Aman, 28 December 2026)

Task text and commands: [aman.md](aman.md), A8b. Runs on Aman's Kaggle account. Seed 0 is done (29 December 2026):
[results/a8b_vlm_lora_summary.md](../../results/a8b_vlm_lora_summary.md). A second version with the loss weighted on the decision
(`--loss decision`) is done and was chosen by synthetic val AUROC; its seeds 1 and 2 are running (started 29 December 2026).

## D3. Select 100 real clips from Physics-IQ — DONE (28 December 2026)

Result: `docs/test_ai/physics_iq_selection.csv` and `docs/test_ai/metadata_real.csv`; counts and exclusions in
[../test_ai/README.md](../test_ai/README.md). 17 scenarios, 100 clips, including one `stack` scenario that the descriptions had not shown. The videos are on
Dhrubo's computer in `datasets/physics_iq/raw` (not in git) and can be downloaded again from the public bucket. The task as it was set:

The real half of the test set (D6). Changed on 22 December 2026: the supervisor accepted the existing dataset Physics-IQ as our real
violation-free set, so nobody films real clips any more. Physics-IQ (Google DeepMind, 2025; Motamed et al., *Do generative video models
understand physical principles?*) is licensed CC-BY 4.0 (attribution required) and filmed with static cameras. The selection does not
depend on the generators.

By the dataset's text descriptions, 18 of its 66 scenarios match our scene types. With 3 views and 2 takes each that is about 108 clips:

| Our scene type | Physics-IQ scenarios |
|---|---|
| `free_fall` | 4 |
| `rolling` | 6 |
| `billiards` | 5 |
| `dominoes` | 3 |
| `ramp_slide`, `stack`, `projectile_bin` | 0 |

1. **Watch every matching clip.** The count comes from descriptions, not from watching. Keep a clip only if the objects are rigid, the
   camera is static, the event matches the scene type and no people or hands are in the scenario. The about 8 spare clips allow for
   rejections; if fewer than 100 pass, say so in the PR.
2. **Check the length.** The clips are 8 s long and the ingest keeps only the first 6 s of a longer clip. Check that the event is inside the
   kept part; if it is not, cut a 2-6 s window around it before ingest.
3. **Commit the selection as a text list**, never the videos: `docs/test_ai/physics_iq_selection.csv` (proposal) with the original file
   name, Physics-IQ scenario, our scene type, view and take. Keep the dataset source and the CC-BY 4.0 attribution in
   `docs/test_ai/README.md`.
4. **Write `metadata.csv`** for the 100 clips (columns as in `tools/m3_ingest.py`): `original_name` the dataset file name, generator `real`,
   version `Physics-IQ`, `prompt_id` empty, `date` the download date, `terms` CC-BY 4.0 with the attribution. Run
   `python tools/m3_ingest.py check <folder>`. The ingest itself is one common run, see
   [Ingest and blinding](README.md#ingest-and-blinding). Near-duplicate flags between views or
   takes of one scenario are expected; do not reject a clip for that alone.

The clips are expected to be violation-free but are annotated like every other clip.

Done when: the selection list is committed, and the PR contains your `metadata.csv` and the pasted output of `m3_ingest.py check` and
says where the raw videos are kept (no `sources.csv`).

## Review and merge

Reviewing and merging the other PRs continues as in [../MERGING.md](../MERGING.md).

## Writing

Not assigned yet; propose a chapter at the next team meeting. Everyone checks the others' numbers against the `metrics.json` files.
