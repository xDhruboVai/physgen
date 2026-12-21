# Dhrubo's tasks

Read [../HANDOFF.md](../HANDOFF.md) first. Dhrubo owns the repository (GitHub handle `xDhruboVai`) and, until 21 December 2026, only
reviewed and merged. From now on he also has the tasks below. Generator 3 is his only generator account.

Hand in every task as a pull request: follow [../CONTRIBUTING.md](../CONTRIBUTING.md) (branch, `tools/check_pr.py`, PR template).

## D1. Prompt list (stage 1, do first, small PR) — DONE, reviewed by an independent Claude Opus agent at Dhrubo's request, in place of Maidul, on 21 December 2026

Moved here from Gourob (was G4a). Write 100 natural prompts in `docs/test_ai/prompts.csv`, columns `prompt_id,scenario,prompt` (ids 1-100).
Supervisor decision of 20 December 2026: the prompts describe ordinary scenes and never ask for a violation.

- Our scope only: rigid objects, static camera, 2-6 s, scenarios like ours: ball dropped or bouncing, block sliding down a ramp,
  billiard or marble collisions, dominoes, a stack of blocks toppling, and a few other everyday rigid-object scenes.
- A light source may be described so that shadows are visible.
- Never use words like impossible, glitch, magic, wrong or floating.
- The same 100 prompts are used for all three generators, so the generators can be compared on the same scenes. The same prompt ids
  also decide who records which real clip (D3).

The list was reviewed before generation (task M3b, see above; 23 prompts replaced afterwards).

Done: `docs/test_ai/prompts.csv` (100 prompts, 7 scenarios, interleaved), description in `docs/test_ai/README.md`, checker
`tools/check_prompts.py` (prints OK), test `tests/test_check_prompts.py`. Reviewed (M3b) by an independent Claude Opus agent, 21 December 2026; the checker also requires "shadow" in every prompt.

Done when: `docs/test_ai/prompts.csv` has exactly 100 rows with ids 1-100 and no forbidden word, the M3b review is done, and
`tools/check_pr.py` passes.

## D2. Generate AI test videos on generator 3 (stage 2)

Follow `docs/real_test_protocol.md`, section 1. Needs D1 (prompts) and, for ingest, M3a (tool). Generator 3 (proposal: Wan 2.2, whose open
weights run free) makes 100 clips from all 100 prompts, so you only need one generator account. For every clip record generator,
version, `prompt_id`, date, seed or settings and the generator's terms-of-use note. Do not force or select violations. Keep the
videos out of git: use a private Kaggle dataset or a shared drive, and say which in the PR. Then run the clips through
`tools/m3_ingest.py` (M3a).

Done when: the 100 generator 3 clips are ingested, `sources.csv` has one row per clip, and the PR says where the raw videos are kept.

## D3. Record 25 real clips (stage 2, prompts 1-25)

Part of the real half of the test set (D6): 100 real clips in total, 25 from each of the four team members (Dhrubo prompts 1-25, Gourob
26-50, Maidul 51-75, Aman 76-100). One real recording per prompt where practical, so each prompt has a real version and three AI
versions of the same scene. Phone on a tripod, static camera, 1080p at 24 or 30 fps, 2-6 s, rigid objects, a lamp so shadows are
visible. Own recordings only (no internet clips unless the licence clearly allows research use). In `sources.csv` use generator `real`
and record the device. Real clips are expected to be violation-free but are annotated like every other clip.

Done when: 25 clips for prompts 1-25 are ingested, `sources.csv` has one row per clip, and the PR says where the raw videos are kept.

## Review and merge

Reviewing and merging the other PRs continues as in [../MERGING.md](../MERGING.md).

## Writing

Not assigned yet; propose a chapter at the next team meeting. Everyone checks the others' numbers against the `metrics.json` files.
