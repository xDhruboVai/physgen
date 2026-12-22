# Annotation protocol for the real / AI-generated test set (`test_real`)

Draft for doc section 10 ("The real set needs a written annotation protocol"). Updated 20 December 2026 (section 1 assignments 21 December 2026; label-format rules, supervisor's answers on the generators and Physics-IQ as the real part 22 December 2026) after the supervisor meeting ([supervisor/11_meeting_2026-12-20.md](supervisor/11_meeting_2026-12-20.md)).

## 1. What goes in the set

- **AI-generated clips, 300 in total:** three video generators, 100 clips each. The supervisor approved Veo 3.1, Kling 2.5 and Wan 2.2 on
  22 December 2026; the team proposes free open models instead (LTX-Video 2B, CogVideoX-5B, Wan 2.2 TI2V-5B), which
  need the supervisor's OK before anyone generates ([tasks/README.md](tasks/README.md#generator-choice-proposed-22-december-2026)).
  All three use the same 100 prompts, so the generators can be compared on the same scenes. Prompt list: `docs/test_ai/prompts.csv` (D1, Dhrubo). Each person uses one generator for all 100 prompts: Gourob generator 1 (G4), Maidul generator 2 (M3), Dhrubo generator 3 (D2).
- **Natural prompts.** The prompts describe ordinary scenes and never ask for a violation. Violations are whatever the generators produce.
  Class balance is not forced; we report the natural violation rate per generator.
- Clips of 2-6 s with rigid objects and a static camera (no fluids, cloth, people or animals; same scope as the synthetic data).
- Metadata for every AI clip: generator, exact version, `prompt_id`, prompt, date, seed or settings, and the generator's terms-of-use note
  (each person's `metadata.csv`; the common ingest with `tools/m3_ingest.py` turns them into `sources.csv`).
- **Real part (D6): 100 real clips selected from Physics-IQ** (D3, Dhrubo; Google DeepMind, 2025, licence CC-BY 4.0, attribution required,
  static cameras). Accepted by the supervisor on 22 December 2026 instead of filming our own clips. By the dataset's descriptions 18 of its
  66 scenarios match our scene types (`free_fall` 4, `rolling` 6, `billiards` 5, `dominoes` 3; none for `ramp_slide`, `stack` or
  `projectile_bin`), each with 3 views and 2 takes, about 108 clips. Each selected clip is watched and checked: rigid objects, static
  camera, event matches the scene type, no people or hands in the scenario. The clips are 8 s long and ingest keeps the first 6 s, so a
  2-6 s window is cut beforehand if the event is not in that part. The selection is committed as a text list, never the videos.
  In `metadata.csv`: generator `real`, version `Physics-IQ`, `prompt_id` empty, `original_name` the dataset file name, `date` the download
  date, `terms` CC-BY 4.0 with the attribution. The clips are expected to be violation-free and measure false alarms on real video.
- The 295 held-out WISA real clips (A3) stay as the second real test. Own test set in total: 400 clips (300 AI + 100 real).
- Store each clip as MP4 plus one row in `labels.csv` (below). Keep the original resolution;
  resizing to the model input happens at evaluation time. Videos stay out of git.

## 2. Who labels

- All 400 clips (real ones included) are renamed to random ids and shuffled before annotation (`tools/m3_ingest.py`, M3a), so the annotators are not told the generator or which clips are real (they may still recognise real clips by their look, section 7). A real clip labelled as violating by both annotators is a finding to note, not an error to fix.
- The ingest is one common run over everyone's folders, by a person who is not an annotator. `sources.csv` shows the generator of each clip: it is not committed or shown to the annotators before both label files are in; the private mapping is never committed ([tasks/README.md](tasks/README.md#ingest-and-blinding)).
- Two annotators label every clip independently, without seeing each other's labels or any model output.
- A third person resolves disagreements (class differs, or onset/offset differ by more than 6 frames at 24 fps).
- Where the two agree, the final onset and offset are the mean of their two frames, rounded half up (`tools/a7_adjudicate.py`, compare/finalize).
- Report agreement: Cohen's kappa for class, mean absolute onset difference in frames.

## 3. What counts as a violation

Label only what a careful viewer can see at normal playback speed (rewatching is allowed).

| Class | Counts | Does not count |
|---|---|---|
| 1 shadow / lighting | shadow points the wrong way for the visible light, detached or frozen shadow, shadow length or blur inconsistent with the light | soft or missing shadows under diffuse light, reflections |
| 2 mechanics | objects passing through each other, motion starting or changing with no contact, floating or falling up, impossible bounces, sudden stops or speed-ups while sliding | camera shake, motion blur, plausible but unusual motion (very bouncy or very heavy objects) |
| 3 causality | an effect that starts before its cause (a target moves before it is hit, a domino falls before it is touched) | the effect starting a few frames late |

If a clip shows several violations, label the first one and note the others in `notes`.
Rendering artefacts (texture flicker, morphing shapes, objects appearing from nowhere) go into
`artefact = 1` and are reported separately; they are not one of the three classes.

## 4. How onset and offset are marked

- Ingest keeps each clip's native frame rate (no resampling). Work frame by frame on the clip's native frames.
- **Frame units in the file.** `onset_frame` and `offset_frame` are stored in frames at 24 fps, converted from the native frame
  number as `floor(native_frame * 24 / fps + 0.5)` (halves round up, the same half-up rule as A7 finalize; in JavaScript
  `Math.floor(native_frame * 24 / fps + 0.5)`). `offset_frame` stays exclusive and is converted the same way. The `fps` column
  holds the clip's native fps. An 8 fps clip (CogVideoX-5B, proposed) has 3 stored frames per native frame, so its onsets are coarser but
  still inside the 6-frame tolerance of section 2; state this as a limitation. Example: a 30 fps clip with native onset 25 and offset 45 is stored as 20 and 36.
- `onset_frame`: first frame in which the violation is visible. For class 3, the first frame in which the
  effect moves.
- `offset_frame`: first frame after which the violation is no longer visible (exclusive, like the synthetic
  labels). For class 3, the frame of the true contact plus one. Use the last frame + 1 if it lasts to the end.

## 5. File format

`labels.csv`, one row per clip:

```
clip_file,source,generator,class,onset_frame,offset_frame,fps,artefact,annotator_a,annotator_b,notes
v0001.mp4,ai,ModelX v2 (2026-09),2,31,52,24,0,ab,cd,"ball rises without contact"
v0002.mp4,real,real,0,,,30,0,ab,cd,
```

The merged, adjudicated `labels.csv` (A7) has both annotator ids and `source` / `generator` filled.

**Each annotator's own labels file** has the same columns in the same order, with `source` and `generator` left empty
(annotation is blind; A7 fills them from `sources.csv` when merging), the annotator's own id in `annotator_a` and `annotator_b`
empty. Example row (a 30 fps clip, native frames 25 and 45, stored at 24 fps as in section 4):

```
clip_file,source,generator,class,onset_frame,offset_frame,fps,artefact,annotator_a,annotator_b,notes
v0003.mp4,,,2,20,36,30,0,ab,,"box slides on after it stops"
```

## 6. Checks before use

- No clip appears in two splits or twice in the set (check by perceptual hash). Flags between Physics-IQ views
  or takes of the same scenario are expected: look at them, do not reject them automatically.
- Class balance and source balance are reported with the results.
- Keep the raw annotations of both annotators alongside the resolved labels.

## 7. Domain-generalisation evaluation

Supervisor decision D5 (20 December 2026): test whether a model detects the violations, and their timestamps, in videos from a generator
it has not seen. Every metric (violation detection, class, onset and offset error, segment F1) is reported per generator. Thresholds
come from synthetic validation data only. If anything (a threshold, the prompt wording of the VLM) is ever tuned on AI clips, use
leave-one-generator-out: tune on two generators, test on the third, for each of the three, and report the third generator only.

**Real clips.** The 100 real clips are reported as their own group: false-alarm rate overall and per scene type. They are not matched to
the prompts, so there is no per-prompt comparison; compare them with AI clips of the same four scene types only (`free_fall`, `rolling`,
`billiards`, `dominoes`). Limitations to state with the results:

- Our set has no real clips of ramp sliding, stacks or throwing.
- Views and takes of one scenario are not independent. Report the number of scenarios (18 by the dataset's descriptions, before the D3
  checks) with the clip count, and treat the clips of a scenario as a cluster in any uncertainty estimate.
- Annotators may recognise real clips by their look, which limits the blinding. The frame rate and resolution can also hint at the
  generator, because ingest keeps both native (CogVideoX-5B, if used, makes 8 fps clips).
