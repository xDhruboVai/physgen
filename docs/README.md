# Documentation index

Start with [HANDOFF.md](HANDOFF.md) for the current project status. The project overview is in the [root README](../README.md).

## Research documentation

| File | Contents |
|---|---|
| [generator.md](generator.md) | Technical reference: setup, commands, configuration switches, splits, output format, violations, validation, measured performance, baseline, known limits. |
| [real_test_protocol.md](real_test_protocol.md) | Annotation protocol for the real / AI-generated test set (300 AI clips from three generators, 100 real clips from Physics-IQ) and the domain-generalisation evaluation (`test_real`). |
| [execution_plan.md](execution_plan.md) | Plan for the domain-generalisation work on M2 (5 December 2026): what to repeat and in which order. |
| [compute_plan.md](compute_plan.md) | Time left per task and what runs on Kaggle or locally (Aman, 23 December 2026); a proposal, with measured and estimated times marked. |
| [m2_baselines.md](m2_baselines.md) | Frozen-encoder baselines on M2 (job 6): data checks, headline numbers, caveats. |
| [job7_m2_finetune.md](job7_m2_finetune.md) | Fine-tuning on M2 (job 7): setup, runs and the three-seed comparison of frozen, LoRA and 4-block fine-tuning. |
| [pilot/](pilot/) | M1 pilot dataset: card ([dataset_card.md](pilot/dataset_card.md)), balance report, probes, config and held-out asset list. |
| [a3/](a3/README.md) | Real (WISA-80K) and AI-generated (Physion-Eval) video: selection, split, exclusion lists. |

## Supervisor reports

Reports written for the supervisor, in order. Items 04 and 05 (demo video, architecture figure) exist only as media files,
described in [supervisor/README.txt](supervisor/README.txt).

| File | Contents |
|---|---|
| [supervisor/01_pilot_dataset_card.md](supervisor/01_pilot_dataset_card.md) | Pilot dataset card (milestone M1). |
| [supervisor/02_pilot_results.md](supervisor/02_pilot_results.md) | Pilot results (milestone M1): setup and baseline results. |
| [supervisor/03_shortcut_audit.md](supervisor/03_shortcut_audit.md) | Shortcut audit of the pilot dataset. |
| [supervisor/06_roadmap.md](supervisor/06_roadmap.md) | Roadmap and milestones (status of 25 October 2026). |
| [supervisor/07_progress_brief.md](supervisor/07_progress_brief.md) | Progress brief (3 December 2026); short version of item 08. |
| [supervisor/08_progress_report.md](supervisor/08_progress_report.md) | Detailed progress report (3 December 2026). |
| [supervisor/09_objective_timeline_status.md](supervisor/09_objective_timeline_status.md) | Objective, timeline and current position (3 December 2026). |
| [supervisor/10_domain_generalisation_plan.md](supervisor/10_domain_generalisation_plan.md) | Plan for lightweight, domain-generalised detection of physics violations (draft). |
| [supervisor/11_meeting_2026-12-20.md](supervisor/11_meeting_2026-12-20.md) | Supervisor meeting of 20 December 2026: six decisions, the email answers of 22 December and the resulting task changes. |

## Team process

| File | Contents |
|---|---|
| [HANDOFF.md](HANDOFF.md) | Project status, where the data and weights are, how to run a Kaggle job, rules. |
| [tasks/](tasks/README.md) | Who does what and in which order; one task file per person ([aman.md](tasks/aman.md), [gourob.md](tasks/gourob.md), [maidul.md](tasks/maidul.md)). |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to hand in work as a pull request. |
| [MERGING.md](MERGING.md) | How pull requests are reviewed and merged. |

## Archive

[archive/](archive/README.md): superseded notes kept for the record (earlier handoffs, job 6 plan, Kaggle work split, step 2 plan).
Paths and commands inside may no longer run.
