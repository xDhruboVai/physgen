# Annotation protocol for the real / AI-generated test set (`test_real`)

Draft for doc section 10 ("The real set needs a written annotation protocol"). Updated 20 December 2026 after the supervisor meeting ([supervisor/11_meeting_2026-12-20.md](supervisor/11_meeting_2026-12-20.md)).

## 1. What goes in the set

- **AI-generated clips only, 300 in total:** three video generators, 100 clips each (proposal: Veo 3.1, Kling 2.5, Wan 2.2; not yet confirmed).
  All three use the same 100 prompts, so the generators can be compared on the same scenes. Prompt list: `docs/test_ai/prompts.csv` (G4a).
- **Natural prompts.** The prompts describe ordinary scenes and never ask for a violation. Violations are whatever the generators produce.
  Class balance is not forced; we report the natural violation rate per generator.
- Clips of 2-6 s with rigid objects and a static camera (no fluids, cloth, people or animals; same scope as the synthetic data).
- Metadata for every clip: generator, version, `prompt_id`, prompt, date, seed or settings, and the generator's terms-of-use note
  (`sources.csv`, written by `tools/m3_ingest.py`).
- The real-video false-alarm test is the 295 held-out WISA real clips (A3). We make no recordings of our own.
- Store each clip as MP4 plus one row in `labels.csv` (below). Keep the original resolution;
  resizing to the model input happens at evaluation time. Videos stay out of git.

## 2. Who labels

- Clips are renamed to random ids and shuffled before annotation (`tools/m3_ingest.py`, M3a), so the annotators do not know which generator made a clip.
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

- Work frame by frame at the clip's native frame rate (convert timestamps to frames at 24 fps for the file).
- `onset_frame`: first frame in which the violation is visible. For class 3, the first frame in which the
  effect moves.
- `offset_frame`: first frame after which the violation is no longer visible (exclusive, like the synthetic
  labels). For class 3, the frame of the true contact plus one. Use the last frame + 1 if it lasts to the end.

## 5. File format

`labels.csv`, one row per clip:

```
clip_file,source,generator,class,onset_frame,offset_frame,fps,artefact,annotator_a,annotator_b,notes
v0001.mp4,ai,ModelX v2 (2026-09),2,31,52,24,0,ab,cd,"ball rises without contact"
v0002.mp4,real,own recording,0,,,30,0,ab,cd,
```

## 6. Checks before use

- No clip appears in two splits or twice in the set (check by perceptual hash).
- Class balance and source balance are reported with the results.
- Keep the raw annotations of both annotators alongside the resolved labels.

## 7. Domain-generalisation evaluation

Supervisor decision D5 (20 December 2026): test whether a model detects the violations, and their timestamps, in videos from a generator
it has not seen. Every metric (violation detection, class, onset and offset error, segment F1) is reported per generator. Thresholds
come from synthetic validation data only. If anything (a threshold, the prompt wording of the VLM) is ever tuned on AI clips, use
leave-one-generator-out: tune on two generators, test on the third, for each of the three, and report the third generator only.
