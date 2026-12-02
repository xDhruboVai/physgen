# Job 2: encoder fine-tuning ablation (NEXT_STEPS.md section 6B)

Everything needed is in this repository: the code, and the pilot data (about 16 GB) under
Releases > `pilot-data`. The code has not been run on real data yet, so expect some debugging.

You need a GPU with 8 GB or more. No such GPU: use Kaggle (free T4, 16 GB). New notebook,
Accelerator = GPU T4, Internet on, then in a cell:

```
!git clone https://github.com/xDhruboVai/physgen.git /kaggle/working/physgen
%cd /kaggle/working/physgen
!pip install -q -r requirements.txt
!python kaggle/job2_data.py fetch --out /tmp/pilot
```

Smoke test first (check memory and time per step):

```
!python -m baseline finetune --root /tmp/pilot --out /kaggle/working/ft_smoke --unfreeze 4 --epochs 1 --max-train-scenes 20
```

Real run (exit code 3 means paused: run the same line again to continue):

```
!python -m baseline finetune --root /tmp/pilot --out /kaggle/working/pilot_ft_u4 --unfreeze 4 --epochs 6 --max-minutes 80
```

- Out of memory: add `--scenes-per-step 1 --accum 4`, then `--unfreeze 2`.
- `/kaggle/working` is lost when an interactive session ends. Download `pilot_ft_u4` (it holds `ckpt.pt`) and copy it
  back before resuming, or use Save Version > Save & Run All for unattended runs. `/tmp/pilot` is downloaded again
  in each new session.
- On your own PC use `--out datasets/pilot` for `fetch` and `--root datasets/pilot` for training.

When done, send back (or commit under `results/pilot_ft_u4/`): `metrics.json`, `metrics.md`, `run.json`.
