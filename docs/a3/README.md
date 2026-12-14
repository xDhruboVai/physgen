# A3: real and AI-generated video

## Real clips (WISA-80K)
- Source: `qihoo360/WISA-80K`, revision `dddbd5683581c2ebf0b463e2b1c3342b2094bfb3`. Card says Apache-2.0, but the README says the footage was crawled online, so the licence of the original footage is unclear. Research use only.
- Candidates: labels rigid body motion / collision / elastic motion, motion_score <= 0.1 (or missing), not a source video of any Physion-Eval clip: 2,492 downloaded (single files read out of the zips, 8.9 GB).
- Skipped for speed: 556 videos wider than 1920 px (`scan_skipped_large.txt`).
- Screened (`tools/a3_real_select.py scan`): 1,936 scanned; 1,384 static, 415 too short, 121 camera motion, 14 unreadable, 2 scene cut.
- Kept: 1,000 of the 1,384 (random by hash, seed 0), each cut to 2.7 s starting at 0.5 s: `datasets/real_wisa/` (not in git).
- Split by file-name hash **before any training**: 705 train, 295 test. Lists: `split.csv` (used), `excluded.csv` (screened out, with reason; the 384 static videos not picked are simply unused).
- Spot-check: 24 random clips viewed; all real camera footage with a static camera. About a third are domino/marble-run videos; some have watermarks. Two sampled clips looked near-identical, so near-duplicate videos may sit in both train and test. Treat the real test result with that in mind.

## AI clips (Physion-Eval, test only)
- Source: `PhysionLabs/Physion-Eval` (licence "other": research, non-commercial). Never trained on.
- 9,569 clips: 8,745 with glitches, 824 without. Generators: Sora 2, Wan 2.2, Kling 2.5, Veo 3.1 Fast, Hailuo 2.3.
- Exclusion list: `physion_wisa_sources.txt` has 1,499 WISA videos that Physion clips were generated from; none of them is in the real set. 2,346 clips come from EPIC-KITCHENS, which we do not use.
