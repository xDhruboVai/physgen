# Prompts for the AI test set (D1)

`prompts.csv` holds 100 natural text-to-video prompts. The same 100 prompts go to all three generators
([final choice](../tasks/README.md#generator-choice-final-23-december-2026)), so every scene has three AI versions. The prompts are no longer filmed as real clips (22 December 2026): the 100
real clips are selected from Physics-IQ (end of this file).

Columns: `prompt_id` (1-100), `scenario`, `prompt`.

## Scenarios and counts

The 7 scenario names are the ones our synthetic generator uses: `free_fall` 15, `ramp_slide` 15, `rolling` 14, `billiards` 14,
`stack` 14, `dominoes` 14, `projectile_bin` 14. Real-world versions: objects dropped and bouncing, sliding (not rolling) down a
tilted board, rolling on a flat surface, a rolling ball hitting resting balls, a stack that topples, a row of dominoes (or
upright cards, books, blocks) that falls in a chain, and an object tossed in an arc into a bin or box.

## Interleaved order

Scenarios cycle in the order above by id (1 free_fall, 2 ramp_slide, ... 7 projectile_bin, 8 free_fall, ...), then 99 is
free_fall and 100 is ramp_slide. The order was chosen when each person was to film a block of 25 ids, so that
every block has all 7 scenario types; nobody films them any more.

## Rules for the prompts

- Everyday household objects only; nothing fragile or dangerous, no faces, no animals, no vehicles except toys.
- Recordable at home by one person with a phone on a tripod: tabletop or floor scale, action of 2-6 seconds.
  (The prompts were written under this rule; they are no longer filmed.)
- 1-2 sentences naming the action, objects and surface, with "static camera" and a viewpoint, and a light that casts
  visible shadows.
- Rigid objects only (no cloth, plush toys, bean bags or sock balls), matching docs/real_test_protocol.md section 1.
- Rolling objects are balls or cylinders (cans, bottles, tubes), not wheeled toys, matching the synthetic rolling scenario.
- Ordinary physical events only: no prompt asks for or hints at a violation. Words such as impossible, glitch, magic, wrong,
  floating (and the others listed in `tools/check_prompts.py`) are not allowed.
- No duplicates, each under 400 characters.

## From raw videos to the blind test set (M3a)

1. **Everyone:** put your raw videos in one folder per generator (and one for real clips) with a `metadata.csv`:

   ```
   original_name,generator,version,prompt_id,date,seed,terms
   cog_007.mp4,CogVideoX,5B,7,2026-12-28,"1234; <settings>","CogVideoX License, academic research"
   clip_0412.mp4,real,Physics-IQ,,2026-12-29,,"dataset licence, as stated by the authors"
   ```

   For AI clips `seed` holds the seed and the settings, as in the example. For real clips the generator is `real`, `version`
   is the dataset, and `prompt_id` and `seed` may stay empty.
2. **Everyone:** run `python tools/m3_ingest.py check <folder> ...` and fix what it reports (missing metadata, clips under 2 s, HDR or
   uneven frame times). It changes nothing. Then share the folder with the person who ingests.
3. **One person, once, with the folders of all four:** `python tools/m3_ingest.py ingest <all folders> --out datasets/own_test`. Separate
   runs would repeat the ids `v0001`, ... and show the generator by their order.
4. The annotators get `clips/` only. `private/` (`sources.csv`, the id mapping, near-duplicates, rejected videos) stays closed until
   both label files are in; `sources.csv` is committed after that, the mapping never.

Sound is removed as well, because not every generator makes sound.

## Checking the prompt list

Check the file with `python tools/check_prompts.py` (prints OK or the problems); it also checks that every prompt contains "static camera" and "shadow". The list was reviewed under D1 by an independent Claude Opus agent on 21 December 2026.

## Generator 1 clips (G4)

`metadata_ltx.csv`: the `metadata.csv` of the 100 LTX-Video clips (`2b-0.9.6-distilled`), one per prompt id 1-100, with version,
date, seed (2000 + prompt id), settings and licence; copy it next to the videos under that name. The videos (`ltx_001.mp4` to
`ltx_100.mp4`) stay out of git.

## Real clips (D3)

The 100 real clips come from Physics-IQ (Google DeepMind, 2025; Motamed et al., *Do generative video models understand physical
principles?*), licence CC-BY 4.0, attribution required. They are not matched to the prompts. The videos stay out of git.

- `physics_iq_selection.csv`: the 100 clips with scenario, our scene type, view, take, MD5 and path. Download one from
  `https://storage.googleapis.com/physics-iq-benchmark/<bucket_path>` (30 fps files, 8 s, 3840x2160; about 0.7 GB in all) and compare the MD5.
- `metadata_real.csv`: the `metadata.csv` for the ingest; copy it next to the videos under that name.

| Scene type | Scenarios | Clips |
|---|---|---|
| `rolling` | ball-hits-nothing, ball-rolls-off, roll-behind-box, roll-front-box, roll-in-box, two-balls-pass | 36 |
| `billiards` | ball-train, balls-collide, ball-hits-duck, weight-protects-duck | 23 |
| `dominoes` | block-domino, dominos-with-space, duck-and-dominos | 18 |
| `free_fall` | ball-and-block-fall, ball-in-basket, duck-falls-in-box | 17 |
| `stack` | unstable-block-stack | 6 |

27 scenarios were looked at in preview frames (one per second over the whole clip; for the selected ones also five per second from 2.8 s to
4.2 s). Left out, by scene and not by any model output:

- two exact copies (same MD5 as another clip): ball-hits-duck right take 2, duck-falls-in-box center take 2;
- mug-breaks (the mug shatters), ball-in-sand (the sand deforms);
- ball-rolls-on-glass (a clear sheet, so the ball seems to roll on air), rolling-reflection (a mirror shows everything twice);
- ball-ramp (rolls past or against a cardboard ramp, fits no type), stable-blocks (a gripper places a block, nothing falls),
  single-cradle and double-cradle (balls on strings), marble-run-x and marble-run-y (marble hardly visible).

In ball-and-block-fall the objects land on soft cushions, and the ducks are rubber.

Task: [../tasks/dhrubo.md](../tasks/dhrubo.md), D3.
