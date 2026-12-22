# Prompts for the AI and real test set (D1)

`prompts.csv` holds 100 natural text-to-video prompts. The same 100 prompts go to all three generators (proposed: Veo 3.1,
Kling 2.5, Wan 2.2) and are also filmed as real clips, so every scene has one real version and three AI versions.

Columns: `prompt_id` (1-100), `scenario`, `prompt`.

## Scenarios and counts

The 7 scenario names are the ones our synthetic generator uses: `free_fall` 15, `ramp_slide` 15, `rolling` 14, `billiards` 14,
`stack` 14, `dominoes` 14, `projectile_bin` 14. Real-world versions: objects dropped and bouncing, sliding (not rolling) down a
tilted board, rolling on a flat surface, a rolling ball hitting resting balls, a stack that topples, a row of dominoes (or
upright cards, books, blocks) that falls in a chain, and an object tossed in an arc into a bin or box.

## Interleaved order

Scenarios cycle in the order above by id (1 free_fall, 2 ramp_slide, ... 7 projectile_bin, 8 free_fall, ...), then 99 is
free_fall and 100 is ramp_slide. Each person films one block of ids (Dhrubo 1-25, Gourob 26-50, Maidul 51-75, Aman 76-100), so
the interleaving gives every block all 7 scenario types.

## Rules for the prompts

- Everyday household objects only; nothing fragile or dangerous, no faces, no animals, no vehicles except toys.
- Recordable at home by one person with a phone on a tripod: tabletop or floor scale, action of 2-6 seconds.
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
   kling_007.mp4,Kling,2.5,7,2026-12-28,1234,"paid plan, research use allowed (terms of 2026-12-01)"
   clip_0412.mp4,real,Physics-IQ,,2026-12-29,,"dataset licence, as stated by the authors"
   ```

   `seed` may hold the settings if the generator shows no seed. For real clips the generator is `real`, `version`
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
