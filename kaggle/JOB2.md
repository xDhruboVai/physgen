# Job 2: encoder fine-tuning ablation (NEXT_STEPS.md section 6B)

The code is in this repository. The pilot data (`job2_pilot.zip`, small download, about 16 GB once unpacked) is shared privately through Google
Drive: ask the repository owner. Do not re-share it. The fine-tuning code has not been run on real data yet, so expect
some debugging. It needs a GPU with 8 GB or more.

## Google Colab (free T4)

In Drive, find the shared zip under "Shared with me", then Organize > Add shortcut > My Drive.
In Colab choose Runtime > Change runtime type > T4 GPU, then run:

```
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/xDhruboVai/physgen.git /content/physgen
%cd /content/physgen
!pip install -q -r requirements.txt
!python kaggle/job2_pack.py unpack /content/drive/MyDrive/job2_pilot.zip /content
```

Smoke test first (check memory and time per step):

```
!python -m baseline finetune --root /content/pilot --out /content/ft_smoke --unfreeze 4 --epochs 1 --max-train-scenes 20
```

Real run, with checkpoints saved to your Drive so they survive a disconnect:

```
!python -m baseline finetune --root /content/pilot --out /content/drive/MyDrive/pilot_ft_u4 --unfreeze 4 --epochs 6 --max-minutes 80
```

Exit code 3 means paused: run the same line again. In a new session, run the setup cell again first.

## Your own PC

Run `python kaggle/job2_pack.py unpack job2_pilot.zip datasets` (a plain unzip is not enough), set up as in the README, and use `--root datasets/pilot`.

## Notes

- Out of memory: add `--scenes-per-step 1 --accum 4`, then `--unfreeze 2`.
- When done, send back `metrics.json`, `metrics.md` and `run.json` from the output folder.
