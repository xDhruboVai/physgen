**val**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| frozen, independent (3) | 0.752 ± 0.001 | 0.761 ± 0.008 | 0.595 ± 0.009 | 0.427 ± 0.015 | 0.406 ± 0.030 |
| frozen, pairwise (3) | 0.763 ± 0.009 | 0.833 ± 0.018 | 0.588 ± 0.004 | 0.362 ± 0.012 | 0.322 ± 0.003 |
| fine-tuned (last 4 blocks), independent (3) | 0.834 ± 0.003 | 0.852 ± 0.008 | 0.699 ± 0.011 | 0.495 ± 0.011 | 0.530 ± 0.006 |

**test_id**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| frozen, independent (3) | 0.739 ± 0.014 | 0.762 ± 0.028 | 0.577 ± 0.014 | 0.423 ± 0.018 | 0.385 ± 0.018 |
| frozen, pairwise (3) | 0.773 ± 0.008 | 0.834 ± 0.011 | 0.601 ± 0.005 | 0.375 ± 0.002 | 0.301 ± 0.014 |
| fine-tuned (last 4 blocks), independent (3) | 0.852 ± 0.001 | 0.853 ± 0.008 | 0.723 ± 0.012 | 0.505 ± 0.003 | 0.540 ± 0.006 |

**test_ood_env**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| frozen, independent (3) | 0.727 ± 0.011 | 0.757 ± 0.014 | 0.564 ± 0.007 | 0.433 ± 0.010 | 0.402 ± 0.041 |
| frozen, pairwise (3) | 0.734 ± 0.011 | 0.805 ± 0.021 | 0.553 ± 0.008 | 0.360 ± 0.003 | 0.285 ± 0.011 |
| fine-tuned (last 4 blocks), independent (3) | 0.811 ± 0.006 | 0.820 ± 0.010 | 0.677 ± 0.012 | 0.495 ± 0.005 | 0.516 ± 0.022 |

**test_ood_scenario**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| frozen, independent (3) | 0.672 ± 0.015 | 0.686 ± 0.020 | 0.421 ± 0.003 | 0.412 ± 0.019 | 0.321 ± 0.009 |
| frozen, pairwise (3) | 0.711 ± 0.016 | 0.757 ± 0.007 | 0.432 ± 0.014 | 0.393 ± 0.006 | 0.271 ± 0.024 |
| fine-tuned (last 4 blocks), independent (3) | 0.808 ± 0.006 | 0.811 ± 0.006 | 0.506 ± 0.008 | 0.485 ± 0.031 | 0.415 ± 0.029 |

**test_ood_objects**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| frozen, independent (3) | 0.662 ± 0.003 | 0.680 ± 0.010 | 0.482 ± 0.008 | 0.379 ± 0.029 | 0.314 ± 0.030 |
| frozen, pairwise (3) | 0.673 ± 0.011 | 0.763 ± 0.004 | 0.501 ± 0.008 | 0.349 ± 0.009 | 0.271 ± 0.015 |
| fine-tuned (last 4 blocks), independent (3) | 0.789 ± 0.005 | 0.797 ± 0.002 | 0.644 ± 0.024 | 0.467 ± 0.005 | 0.469 ± 0.010 |

**test_ood_subtype**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| frozen, independent (3) | 0.636 ± 0.003 | 0.646 ± 0.004 | 0.289 ± 0.007 | 0.393 ± 0.052 | 0.236 ± 0.015 |
| frozen, pairwise (3) | 0.676 ± 0.007 | 0.757 ± 0.044 | 0.333 ± 0.008 | 0.391 ± 0.024 | 0.269 ± 0.021 |
| fine-tuned (last 4 blocks), independent (3) | 0.688 ± 0.010 | 0.692 ± 0.022 | 0.349 ± 0.005 | 0.445 ± 0.019 | 0.340 ± 0.021 |

