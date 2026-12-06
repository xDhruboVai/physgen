LoRA rank 8 on the last 4 blocks (2,000 train scenes, 6 epochs, seed 0, one run) vs frozen independent head (all 6,500 scenes, mean of 3 seeds)

| split | LoRA AUROC | frozen AUROC | LoRA 4-class F1 | frozen 4-class F1 | LoRA Seg F1@0.5 | frozen Seg F1@0.5 |
|---|---|---|---|---|---|---|
| val | 0.769 | 0.739 | 0.593 | 0.569 | 0.407 | 0.421 |
| test_id | 0.776 | 0.744 | 0.612 | 0.570 | 0.421 | 0.423 |
| test_ood_objects | 0.791 | 0.769 | 0.608 | 0.558 | 0.408 | 0.408 |
| test_ood_env | 0.781 | 0.746 | 0.626 | 0.572 | 0.438 | 0.436 |
| test_ood_scenario | 0.770 | 0.737 | 0.480 | 0.435 | 0.457 | 0.409 |
| test_ood_subtype | 0.678 | 0.672 | 0.386 | 0.342 | 0.328 | 0.249 |
| test_renderer | 0.741 | 0.727 | 0.574 | 0.549 | 0.389 | 0.407 |
