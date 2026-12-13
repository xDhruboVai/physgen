# Aman's tasks (RTX 5060 locally, Kaggle as spare)

Read [../HANDOFF.md](../HANDOFF.md) first. Run things on the 5060; use Kaggle only if the machine is busy or too slow.

## A1. Set up and get the data

Python 3.11 or 3.12. RTX 50 cards need a CUDA 12.8 build of torch.

```bash
git clone https://github.com/xDhruboVai/physgen.git && cd physgen
python -m venv .venv
.venv/Scripts/activate                       # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt kaggle psutil pytest
pytest tests/test_baseline.py tests/test_finetune.py tests/test_score.py tests/test_videomaev2.py
```

Then download and unpack as in section 4 of the handoff. You need about 65 GB free (14 GB download, 46 GB unpacked).
If disk is short, `m2_subset.pack` is enough for fine-tuning on 2,000 scenes (A6), but A2 and A9 need the full set.
You do not need `pybullet` or Blender unless you generate new data.

For long runs on a laptop use the thermal guard: `python tools/guarded.py --name <label> -- <command>`.

## A2. Frozen heads on the same 2,000 scenes (short: the features are already in `m2_extras.pack`)

```bash
python -m baseline train --root datasets/m2 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --max-train-scenes 2000 --seed 0 --out results/m2sub_s8_head_s0
python -m baseline train --root datasets/m2 --features OpenGVLab__VideoMAEv2-Base-w16-s8 --max-train-scenes 2000 --seed 0 --pairwise --out results/m2sub_s8_pairwise_s0
```

Repeat for seeds 1 and 2. `train` only saves the model: score each run (this writes `metrics.json`), then aggregate:

```bash
python -m baseline evaluate --root datasets/m2 --run results/m2sub_s8_head_s0     # likewise for the other five runs
python -m baseline.aggregate --out results/m2sub_s8_summary.md "independent=results/m2sub_s8_head_s?" "pairwise=results/m2sub_s8_pairwise_s?"
```

Run this on the restored full `datasets/m2` (not the subset root). Push the text results. This replaces the Kaggle `job8.py`.

## A3. Real and AI-generated video

- Real: WISA-80K. Keep rigid body, collision and elastic motion with a static camera; spot-check that clips are real camera
  footage; cut to about 2.7 s. In the first video zip 138 of 636 videos were in those categories, 114 with no camera motion,
  so about 1,000 clips needs around 9 zips (about 33 GB). Check the licence.
- AI: Physion-Eval (test only, never trained on; read its terms). Find the WISA / EPIC-KITCHENS videos its clips were
  generated from and exclude them from training.
- Split the real clips into a training part and a held-out test part **before** anything trains on them. Write down which
  clips are used and excluded.

## A4. "Before" figures (no changes to the models)

```bash
python -m baseline score --run results/m2_s8_head_s0 --videos <real test folder> --out results/score_real_head_s0 --all-clean
python -m baseline score --run results/m2_s8_head_s0 --videos <ai folder> --labels <ai folder>/labels.csv --out results/score_ai_head_s0
```

Do it for the frozen heads (3 seeds) and the LoRA run (`results/kaggle_job7_lora8_last4_s0/m2_lora8_last4_s0`, weights from
`m2_extras.pack`), plus Maidul's 4-block seed 0. Record these before changing anything about training: without them no
improvement can be shown.

## A5. Augmentation (needs new code)

Colour, blur, noise and compression augmentation in `baseline/finetune.py`, behind an option, **identical for the violating
clip and its compliant partner** and never creating or hiding a violation. Check that the encoding shared between the two
clips before the onset still holds. Add a test, run the shortcut probes, add `kaggle/job9*.py` files for seeds 0 and 1
(copy `job7_lora4_s1.py` and `job7.py`), push, and tell Gourob and Maidul the file names.

## A6. Augmented LoRA run, seed 2 (locally)

```bash
python -m baseline finetune --root datasets/m2 --out results/m2_lora_aug_s2 --lora 8 --lora-blocks 4 --epochs 6 --max-train-scenes 2000 --seed 2 <augmentation option>
```

Stop and resume with `--max-minutes 80` (exit code 3 means paused: run the same line again). Peak GPU memory of LoRA on a T4
was 1.7 GB; speed on the 5060 is unmeasured.

## A7. Adjudicate the test-set labels

Resolve Gourob's and Maidul's disagreements (protocol section 2), report Cohen's kappa and onset difference.

## A8. Mix real clips into training (only if the supervisor allows it; needs new code)

Do not simply label real clips "no violation": the model can learn "looks real = correct". Prefer using real clips without
class labels (teach that appearance changes do not change the answer). If used as compliant, also make violations from real
clips (reversed or frozen motion). Always probe whether real and synthetic can be told apart from the features.
Details: `docs/supervisor/10_domain_generalisation_plan.md`, section 4.

## A9. Final evaluation

Every model on every synthetic split, the held-out real clips, Physion-Eval and our own test set, three seeds, one table.
Full-M2 training only for the final model and its "before" version (roughly 4 times the subset's training time).

## Writing

Generalisation, real/AI evaluation and discussion.
