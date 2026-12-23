# Tools

Run from the repository root.

## Pull-request checks

| File | What it does |
|---|---|
| `check_pr.py` | Pre-PR and CI checks against `origin/main` (`--tests` also runs the tests); prints PASS, WARN or FAIL. See [../docs/CONTRIBUTING.md](../docs/CONTRIBUTING.md). |

## Analysis scripts (one per task)

| File | What it does |
|---|---|
| `a3_real_select.py` | A3: screens WISA videos for a static camera and cuts the real clips. |
| `a4_prepare_eval.py` | A4: builds the real and AI folders that `python -m baseline score` reads. |
| `a4_summary.py` | A4: collects the scoring summaries into `results/a4_before_summary.md` and `results/a4_before.csv`. |
| `a5_aug_probes.py` | A5: shortcut probes on original and augmented frames, writes `results/m2_aug_probes.csv`. |
| `a6b_summary.py` | A6b: compares plain and augmented runs on real and AI video, writes `results/a6b_aug_summary.md`. |
| `compare_packs.py` | Compares two `m2_pack` archives member by member (name, size, CRC-32). |
| `m3_ingest.py` | M3a: checks raw test videos (`check`) and turns them into the blind, shuffled test set with `sources.csv` (`ingest`). See [../docs/test_ai/README.md](../docs/test_ai/README.md). |
| `gen_timing_ltx.py` | Times LTX-Video 2B on an 8 GB GPU, result in `results/ltx_timing_5060.json`; its clips are not part of the test set. |
| `make_figures.py` | Draws `docs/figures/m2_auroc_by_split.png` from the metrics files (needs matplotlib). |
| `verify_pack.py` | Checks that a `m2_pack` archive decompresses to exactly the files of the source tree. |

## Annotation

| File | What it does |
|---|---|
| `annotate.html` | G6a: offline page for labelling test clips. Open it in a browser (double-click), type your annotator id, open the clips, label, save `labels.csv`. Native frames are converted to 24 fps on saving, see [../docs/real_test_protocol.md](../docs/real_test_protocol.md) sections 4 and 5. Checked by `tests/test_annotate_html.py`. |

## Machine guards for long jobs

| File | What it does |
|---|---|
| `guarded.py` | Runs a command under a thermal, power and RAM guard; suspends and resumes the process tree. |
| `monitor.py` | Serves a live dashboard on localhost (uses `dashboard.html` and `jobs.json`). |
| `dashboard.py` | Local page (127.0.0.1, Windows) with GPU, RAM, disk and job progress for watching a guarded job (needs psutil). |
| `sensors.py` | CPU and GPU temperature, load and AC state, used by the guard and the dashboard. |
| `wait_cool.py` | Blocks until CPU and GPU are cool. |
| `dashboard.html`, `jobs.json` | Page and job list for the dashboard. |

## Logs and archive

| Item | What it holds |
|---|---|
| `logs/` | Logs and launcher scripts of the M1 and M2 generation, validation and packing jobs (job 3 to job 7). |
| `archive/` | Superseded tools (job 6 launchers, compression benchmark, handout preparation); see [archive/README.md](archive/README.md). |
