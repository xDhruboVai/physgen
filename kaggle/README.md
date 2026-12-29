# Kaggle launcher and jobs

Training jobs run on Kaggle GPUs. The notebook clones the public GitHub repository and runs the job named in `CURRENT`, so push
your commits before launching. Step-by-step instructions: [../docs/HANDOFF.md](../docs/HANDOFF.md), section 5.

| Item | What it is |
|---|---|
| `push.py` | Pushes `run.ipynb` as a private GPU notebook to a chosen Kaggle account, then checks status, logs and output (`push`, `status`, `logs`, `output`). Standard library only. |
| `run.ipynb` | The notebook that is pushed: clones the repository and runs the job named in `CURRENT`. |
| `CURRENT` | Name of the job file `run.ipynb` runs (currently `job7.py`). |
| `job7.py` | Job 7: fine-tuning on the M2 subset (setups `lora8_all`, `lora8_last4`, `unfreeze4`). The mode comes from `job7_mode.txt` or the `JOB7_MODE` variable; exit code 3 means paused. |
| `job7_mode.txt` | Default mode for `job7.py` (`smoke` or `full <setup> <seed>`). |
| `job7_lora4_s1.py`, `job7_lora4_s2.py` | Job 7 wrappers: LoRA on the last 4 blocks, seeds 1 and 2. |
| `job7_u4_s0.py`, `job7_u4_s1.py`, `job7_u4_s2.py` | Job 7 wrappers: 4-block fine-tuning, seeds 0, 1 and 2. |
| `job9.py` | Job 9: job 7 with appearance augmentation switched on (`JOB9_MODE="<setup> <seed>"`). |
| `job9_lora4_aug_s0.py`, `job9_lora4_aug_s1.py` | Job 9 wrappers: augmented LoRA on the last 4 blocks, seeds 0 and 1. |
| `job10_vlm_lora.py` | Job 10 (task A8b): LoRA fine-tuning of the VLM on the M2 subset, both T4s; same dataset as job 7. Default mode is `smoke`; `JOB10_MODE="full <seed>"` for a full run. Seed 0 was run on 29 December 2026. |
| `job10_vlm_lora_s0.py`, `job10_vlm_lora_s1.py`, `job10_vlm_lora_s2.py` | Job 10 wrappers: full runs, seeds 0, 1 and 2. |
| `job10_vlm_lora_dec_s0.py` | Job 10 wrapper: full run, seed 0, with the loss weighted on the violation decision (`--loss decision`). |
| `m2_pack.py` | Packs and unpacks the part of M2 that the Kaggle runs need (`m2_subset.pack`, `m2_full_xz.pack`); shards are xz-compressed inside the zip. |
| `gen_wan22.ipynb`, `gen_wan22.py` | Task D2: test clips with Wan 2.2 TI2V-5B. Import the notebook on the Kaggle website (GPU T4 x2, Internet On) and Run All; not pushed by `push.py`. |
| `gen_ltx.ipynb`, `gen_ltx.py` | Task G4: test clips with LTX-Video 2B distilled; general helpers come from `gen_wan22.py`. Import the notebook on the Kaggle website (GPU T4 x2, Internet On) and Run All; not pushed by `push.py`. |
| `job2_pack.py` | Packs and unpacks the part of the pilot dataset that job 2 needs (`job2_pilot.zip`). |
| `archive/` | Finished or superseded jobs (jobs 2 to 5 and 8, smoke test, work split); see [archive/README.md](archive/README.md). |
