# Dhrubo's tasks

Read [../HANDOFF.md](../HANDOFF.md) first. Dhrubo owns the repository (GitHub handle `xDhruboVai`) and, until 21 December 2026, only
reviewed and merged. From now on he also has the tasks below. Generator 3 is his only generator account.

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

Follow `docs/real_test_protocol.md`, section 1. Needs D1 (prompts) and, for ingest, M3a (tool). Generator 3 was approved as Wan 2.2 by the supervisor on
22 December 2026, but the team wants to generate for free, so the final choice is under review: do not start generating and do not pay
for a plan before it is made, see [Generator choice](README.md#generator-choice-under-review). The generator makes 100 clips from all 100 prompts, so you only need one generator account. For every clip record generator,
version, `prompt_id`, date, seed or settings and the generator's terms-of-use note. Do not force or select violations. Keep the
videos out of git: use a private Kaggle dataset or a shared drive, and say which in the PR. Then run the clips through
`tools/m3_ingest.py` (M3a).

Done when: the 100 generator 3 clips are ingested, `sources.csv` has one row per clip, and the PR says where the raw videos are kept.

## D3. Select 100 real clips from Physics-IQ (stage 2; selection can start now)

The real half of the test set (D6). Changed on 22 December 2026: the supervisor accepted the existing dataset Physics-IQ as our real
violation-free set, so nobody films real clips any more. Physics-IQ (Google DeepMind, 2025; Motamed et al., *Do generative video models
understand physical principles?*) is licensed CC-BY 4.0 (attribution required) and filmed with static cameras. The selection does not
depend on the generators; the ingest needs M3a.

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
2. **Check the length.** The clips are 8 s long and M3a keeps only the first 6 s of a longer clip. Check that the event is inside the
   kept part; if it is not, cut a 2-6 s window around it before ingest.
3. **Commit the selection as a text list**, never the videos: `docs/test_ai/physics_iq_selection.csv` (proposal) with the original file
   name, Physics-IQ scenario, our scene type, view and take. Keep the dataset source and the CC-BY 4.0 attribution in
   `docs/test_ai/README.md`.
4. **Ingest** the 100 clips with `tools/m3_ingest.py` (M3a). In `sources.csv`: generator `real`, version `Physics-IQ`, `prompt_id` and
   `prompt` empty, `original_name` the dataset file name, `terms` CC-BY 4.0 with the attribution. Near-duplicate flags between views or
   takes of one scenario are expected; do not reject a clip for that alone.

The clips are expected to be violation-free but are annotated like every other clip.

Done when: the selection list is committed, the 100 clips are ingested, `sources.csv` has one row per clip, and the PR says where the
videos are kept.

## Review and merge

Reviewing and merging the other PRs continues as in [../MERGING.md](../MERGING.md).

## Writing

Not assigned yet; propose a chapter at the next team meeting. Everyone checks the others' numbers against the `metrics.json` files.
