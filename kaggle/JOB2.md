# Job 2: encoder fine-tuning ablation (NEXT_STEPS.md section 6B)

The code is in this repository. The pilot data is in a **private** Kaggle dataset, [`xdhrubo/physgen-pilot-job2`](https://www.kaggle.com/datasets/xdhrubo/physgen-pilot-job2)
(one file, `job2_pilot.pack`, about 1.2 GB; about 16 GB once unpacked): ask the owner to add you as a viewer. Do not
re-share it. The fine-tuning code has not been run on real data yet, so expect some debugging.

## Kaggle (free GPU)

New notebook, Accelerator = GPU T4, Internet on, Add Input = `physgen-pilot-job2`, then run:

```
!git clone https://github.com/xDhruboVai/physgen.git /kaggle/working/physgen
%cd /kaggle/working/physgen
!pip install -q -r requirements.txt
!python kaggle/job2_pack.py unpack "$(find /kaggle/input -name job2_pilot.pack)" /tmp
```

Smoke test first (check memory and time per step):

```
!python -m baseline finetune --root /tmp/pilot --out /kaggle/working/ft_smoke --unfreeze 4 --epochs 1 --max-train-scenes 20
```

Real run (exit code 3 means paused: run the same line again). Keep the limit high: an unfinished epoch restarts from its
beginning, and on a T4 one epoch may take hours (not yet measured with the current code):

```
!python -m baseline finetune --root /tmp/pilot --out /kaggle/working/pilot_ft_u4 --unfreeze 4 --epochs 6 --max-minutes 540
```

`/kaggle/working` is lost when an interactive session ends: download `pilot_ft_u4` (it holds `ckpt.pt`) and copy it back
before resuming, or use Save Version > Save & Run All. `/tmp/pilot` has to be unpacked again in each new session.

## Your own PC (GPU with 8 GB or more)

Download the dataset, run `python kaggle/job2_pack.py unpack job2_pilot.pack datasets`, set up as in the README, and use
`--root datasets/pilot`.

## Notes

- Out of memory: add `--scenes-per-step 1 --accum 4`, then `--unfreeze 2`.
- When done, send back `metrics.json`, `metrics.md` and `run.json` from the output folder.
