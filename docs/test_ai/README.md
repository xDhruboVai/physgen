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

Check the file with `python tools/check_prompts.py` (prints OK or the problems); it also checks that every prompt contains "static camera" and "shadow". The list was reviewed in task M3b by an independent Claude Opus agent at Dhrubo's request, in place of Maidul, on 21 December 2026.
