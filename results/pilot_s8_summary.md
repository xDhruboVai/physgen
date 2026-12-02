**val**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.752 ± 0.001 | 0.761 ± 0.008 | 0.595 ± 0.009 | 0.427 ± 0.015 | 0.406 ± 0.030 |
| stride 8, pairwise (3) | 0.763 ± 0.009 | 0.833 ± 0.018 | 0.588 ± 0.004 | 0.362 ± 0.012 | 0.322 ± 0.003 |
| stride 16, independent (old PC) (1) | 0.722 | 0.727 | 0.540 | 0.405 | 0.346 |
| stride 16, pairwise (old PC) (1) | 0.735 | 0.820 | 0.569 | 0.333 | 0.272 |

**test_id**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.739 ± 0.014 | 0.762 ± 0.028 | 0.577 ± 0.014 | 0.423 ± 0.018 | 0.385 ± 0.018 |
| stride 8, pairwise (3) | 0.773 ± 0.008 | 0.834 ± 0.011 | 0.601 ± 0.005 | 0.375 ± 0.002 | 0.301 ± 0.014 |
| stride 16, independent (old PC) (1) | 0.698 | 0.717 | 0.526 | 0.405 | 0.379 |
| stride 16, pairwise (old PC) (1) | 0.751 | 0.805 | 0.577 | 0.359 | 0.291 |

**test_ood_env**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.727 ± 0.011 | 0.757 ± 0.014 | 0.564 ± 0.007 | 0.433 ± 0.010 | 0.402 ± 0.041 |
| stride 8, pairwise (3) | 0.734 ± 0.011 | 0.805 ± 0.021 | 0.553 ± 0.008 | 0.360 ± 0.003 | 0.285 ± 0.011 |
| stride 16, independent (old PC) (1) | 0.709 | 0.726 | 0.510 | 0.408 | 0.353 |
| stride 16, pairwise (old PC) (1) | 0.700 | 0.734 | 0.520 | 0.342 | 0.269 |

**test_ood_scenario**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.672 ± 0.015 | 0.686 ± 0.020 | 0.421 ± 0.003 | 0.412 ± 0.019 | 0.321 ± 0.009 |
| stride 8, pairwise (3) | 0.711 ± 0.016 | 0.757 ± 0.007 | 0.432 ± 0.014 | 0.393 ± 0.006 | 0.271 ± 0.024 |
| stride 16, independent (old PC) (1) | 0.687 | 0.666 | 0.434 | 0.453 | 0.360 |
| stride 16, pairwise (old PC) (1) | 0.651 | 0.710 | 0.413 | 0.411 | 0.253 |

**test_ood_objects**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.662 ± 0.003 | 0.680 ± 0.010 | 0.482 ± 0.008 | 0.379 ± 0.029 | 0.314 ± 0.030 |
| stride 8, pairwise (3) | 0.673 ± 0.011 | 0.763 ± 0.004 | 0.501 ± 0.008 | 0.349 ± 0.009 | 0.271 ± 0.015 |
| stride 16, independent (old PC) (1) | 0.640 | 0.632 | 0.419 | 0.385 | 0.241 |
| stride 16, pairwise (old PC) (1) | 0.650 | 0.692 | 0.464 | 0.317 | 0.240 |

**test_ood_subtype**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.636 ± 0.003 | 0.646 ± 0.004 | 0.289 ± 0.007 | 0.393 ± 0.052 | 0.236 ± 0.015 |
| stride 8, pairwise (3) | 0.676 ± 0.007 | 0.757 ± 0.044 | 0.333 ± 0.008 | 0.391 ± 0.024 | 0.269 ± 0.021 |
| stride 16, independent (old PC) (1) | 0.623 | 0.593 | 0.262 | 0.368 | 0.171 |
| stride 16, pairwise (old PC) (1) | 0.670 | 0.712 | 0.309 | 0.379 | 0.190 |

**test_renderer**

| model (runs) | AUROC | Ranking acc | 4-class F1 | Mean tIoU | Seg F1@0.5 |
|---|---|---|---|---|---|
| stride 8, independent (3) | 0.719 ± 0.018 | 0.734 ± 0.015 | 0.546 ± 0.012 | 0.426 ± 0.016 | 0.375 ± 0.018 |
| stride 8, pairwise (3) | 0.727 ± 0.011 | 0.794 ± 0.024 | 0.503 ± 0.031 | 0.396 ± 0.014 | 0.259 ± 0.032 |
| stride 16, independent (old PC) (1) | 0.671 | 0.667 | 0.492 | 0.430 | 0.333 |
| stride 16, pairwise (old PC) (1) | 0.683 | 0.714 | 0.478 | 0.411 | 0.299 |

