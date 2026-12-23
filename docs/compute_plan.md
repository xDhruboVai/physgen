# Compute plan: time left, and what runs on Kaggle or locally (Aman, 23 December 2026)

Written after the first measured generation test on the RTX 5060. **Measured** means I ran it and the number is in a file or log named
below. **Estimate** means I computed it from a measured number or a published figure, and it has to be checked by a short pilot
before anyone plans around it. This is a proposal for the team: the generator assignment in `docs/tasks/README.md` stays as it is
until Gourob, Maidul and Dhrubo agree to a change.

## 1. What was measured

| What | Result | Where it comes from |
|---|---|---|
| LTX-Video 2B distilled, text to video, 704x480, 97 frames (4.0 s at 24 fps), 8 steps, fp8 weights | **10.0 s per clip** warm (13.7 s for the first clip) | `results/ltx_timing_5060.json`, prompts 1 and 3. Prompt 2 took 165 s because the guard paused the job for RAM; it is left out |
| Same, loading before the first clip | text encoder 7 s, prompts 3 s, video models 10 s | same file, `load_seconds` |
| Same, peak GPU memory and temperature | 5.96 GB, 59 C, no pause for the GPU | same file; guard line of the run |
| Zero-shot VLM (Qwen3-VL-2B), 16 frames, yes/no plus JSON answer | **4.3 to 4.4 s per clip** (295 real clips in 21.5 min, 100 synthetic clips in 7.1 min) | guard lines of the A8a runs (`tools/logs`, not committed) |
| VideoMAE LoRA training on the 5060, 2,000 scenes, 6 epochs | **214.6 min** | `results/m2_lora_aug_s2/run.json`, `train_minutes` |

Two limits of this machine decide a lot: **8 GB of GPU memory** (the guard caps jobs at 7 GB) and **16 GB of system RAM**. With a browser,
Discord and a game launcher open, RAM sits at 90 percent and the guard pauses every job (it did, many times, on 23 December).
Closing them brought it to 35 to 47 percent. Plan local jobs for a clean machine.

LTX was run with `ltxv-2b-0.9.6-distilled-04-25`, not `2b-0.9.8-distilled` as `docs/tasks/README.md` names it. The 0.9.8 file in the
8 GB format is a ComfyUI file that diffusers cannot load; the 0.9.8 bf16 file is 6.3 GB and was not tried. If the team keeps 0.9.8, the
speed has to be measured again.

## 2. Time still to spend

| Task | Who | Local 5060 | Kaggle T4 | Basis |
|---|---|---|---|---|
| Generator 1: 100 LTX clips (plus 7 pilot clips) | Gourob (G4) | **about 20 min** (107 x 10 s, plus load) | not needed | measured |
| Generator 2: 100 CogVideoX-5B clips | Maidul (M3) | not realistic: 31 GB of weights, 8 GB card, 16 GB RAM | **about 25 to 50 h** for 100 clips (15 to 30 min each) | estimate: no CogVideoX run exists yet |
| Generator 3: 100 Wan 2.2 TI2V-5B clips | Dhrubo (D2) | about 15 to 25 h (8 to 15 min each) | **about 10 to 40 h** | estimate from the model card's 9 min for a 5 s 720p clip on an RTX 4090; not measured |
| Repeating clips after a technical failure (crash, unreadable or blank file) | all | small | same | never remake or drop a clip because it looks bad, is warped or shows a violation: that would bias the test set |
| Annotation of 400 clips | Gourob, Maidul | human time | none | not computed |
| A7 adjudication | Aman | 1 to 2 h by hand | none | estimate: 40 to 80 disagreements at 1 to 2 min each; the tool is ready |
| A8a leftovers: VLM on our 400 clips | Aman | **about 30 min** (400 x 4.4 s) | not needed | measured speed |
| A8b: LoRA fine-tune of the VLM | Aman | see below | see below | estimate |
| A9: VLM zero-shot on every set again | Aman | about 2.5 h (Physion 75 min, WISA 22 min, synthetic splits about 45 min, own 400 clips 30 min) | not needed | measured speed |
| A9: VLM fine-tuned on every set | Aman | about 2.5 h | not needed | same |
| A9: VideoMAE models scored on every set | Aman | minutes per run, as in A4 | not needed | not re-measured here |
| A9: full-M2 training of the final model and its "before" version | Gourob, Maidul | about 14 h per run (4 x 215 min), six runs for three seeds = about 86 h | **yes**, in parallel on three or four accounts | the factor 4 is `docs/tasks/aman.md` A9; the rest is arithmetic |
| Writing | all | | | human time |

**A8b in detail (estimate, to be confirmed by a 20-step pilot before committing hours).** A forward pass over 16 frames costs about
2.2 s (half of the 4.4 s per clip, which is two passes). Training with gradient checkpointing costs roughly three times that, so
about 7 s per clip. The 2,000 M2 scenes hold about 6,700 clips, so one epoch over all clips is about **13 h**. One randomly chosen clip
per scene (2,000 clips, balanced over the classes) is about **4 h per epoch**. Memory is the open question: 4.3 GB of weights plus
activations for 16 images may not fit in 7 GB; fall back to 8 frames. If it does not fit, run it on Kaggle (T4 has 16 GB but no
bf16, so expect it to be about two to three times slower there). Drop A8b first if time runs short, as `docs/tasks/README.md` says.

## 3. Proposed split: Kaggle or local

**Run locally on the 5060** (one person, GPU guard on, other programs closed):

- LTX-Video generation (measured: about 20 min for generator 1). If Gourob agrees, this is a reason not to spend Kaggle quota on it.
- All VLM inference (A8a leftovers, A9): 4.4 s per clip, about 5.5 h in total over the whole project.
- A8b, if the pilot fits in 7 GB; run it overnight in chunks.
- Scoring in A9, adjudication in A7, everything interactive.

**Run on Kaggle** (free T4 x2, sessions of up to 12 h; check the weekly GPU quota of each account before planning):

- CogVideoX-5B and Wan 2.2 generation (they need more than 8 GB or 16 GB of RAM). The people assigned to them (Maidul, Dhrubo) already run on Kaggle.
- The six full-M2 training runs of A9, split over accounts so they finish in parallel. Use the pause and resume flags the code already
  has, because a session ends after 12 h.
- A8b only if it does not fit locally.

**Do not run on Kaggle:** anything that needs the blinded test-set mapping (`sources.csv`, the prompt log), and anything that needs a
fast loop of small changes, because every Kaggle turn takes minutes of queueing and upload.

## 4. Critical path

Generation (about 2 to 4 days of GPU time on Kaggle, set by CogVideoX, if the estimates hold and the weekly quota allows it), then one
common ingest, then annotation, then A7, then the test-set parts of A9. The local work (A8b, VLM evaluation, the final VideoMAE
scoring) does not wait for the clips and can run meanwhile; only the last A9 table needs everything. The long jobs are CogVideoX, Wan
and the full-M2 trainings, so start those first.

## 5. Open points

- No CogVideoX or Wan 2.2 run has been timed on a T4. The pilot of seven clips per generator (`docs/tasks/README.md`) gives the real
  numbers; replace the estimates above with them.
- LTX version: 0.9.6 was tested, 0.9.8 is in the plan (section 1).
- Estimates of A8b and A9 depend on the VLM prompt and on how many synthetic clips the team wants scored; both are decisions for A9.
