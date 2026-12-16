Paired loop-level bootstrap of loop-AUC differences (positive pairs resampled by loop, negatives i.i.d., B = 2000, seed 0; all signals scored on the same replicate). Equivalence margin ±0.05 (TOST: 90% CI inside the margin); higher/lower: 95% CI excludes 0. Decision rules fixed before running. Jacobian matrices recomputed on the CPU.

| Dataset   | Signal                  | Reference                            | loop-AUC signal / reference   |      Δ | 95% CI           | 90% CI           | Verdict      |
|:----------|:------------------------|:-------------------------------------|:------------------------------|-------:|:-----------------|:-----------------|:-------------|
| HAI 21.03 | GRU cosine, uploads     | raw data |corr|                      | 0.674 / 0.671                 |  0.003 | [-0.110, +0.110] | [-0.092, +0.098] | inconclusive |
| HAI 21.03 | GRU cosine, uploads     | name heuristic (number + letter)     | 0.674 / 0.580                 |  0.094 | [-0.079, +0.274] | [-0.049, +0.252] | inconclusive |
| HAI 21.03 | MLP cosine, uploads     | raw data |corr|                      | 0.672 / 0.671                 |  0.001 | [-0.097, +0.130] | [-0.084, +0.113] | inconclusive |
| HAI 21.03 | MLP cosine, uploads     | name heuristic (number + letter)     | 0.672 / 0.580                 |  0.092 | [-0.098, +0.295] | [-0.062, +0.259] | inconclusive |
| HAI 21.03 | GRU Jacobian, aggregate | raw data |corr|                      | 0.681 / 0.671                 |  0.011 | [-0.058, +0.085] | [-0.048, +0.070] | inconclusive |
| HAI 21.03 | GRU Jacobian, aggregate | name heuristic (number + letter)     | 0.681 / 0.580                 |  0.101 | [-0.043, +0.222] | [-0.018, +0.202] | inconclusive |
| HAI 21.03 | MLP Jacobian, aggregate | raw data |corr|                      | 0.714 / 0.671                 |  0.043 | [-0.040, +0.167] | [-0.033, +0.146] | inconclusive |
| HAI 21.03 | MLP Jacobian, aggregate | name heuristic (number + letter)     | 0.714 / 0.580                 |  0.134 | [-0.044, +0.313] | [-0.019, +0.285] | inconclusive |
| HAI 23.05 | GRU cosine, uploads     | raw data |corr|                      | 0.696 / 0.701                 | -0.006 | [-0.128, +0.093] | [-0.116, +0.081] | inconclusive |
| HAI 23.05 | GRU cosine, uploads     | name heuristic (number + letter)     | 0.696 / 0.657                 |  0.039 | [-0.093, +0.172] | [-0.071, +0.144] | inconclusive |
| HAI 23.05 | MLP cosine, uploads     | raw data |corr|                      | 0.720 / 0.701                 |  0.018 | [-0.131, +0.142] | [-0.115, +0.127] | inconclusive |
| HAI 23.05 | MLP cosine, uploads     | name heuristic (number + letter)     | 0.720 / 0.657                 |  0.063 | [-0.071, +0.194] | [-0.049, +0.168] | inconclusive |
| HAI 23.05 | GRU Jacobian, aggregate | raw data |corr|                      | 0.642 / 0.701                 | -0.059 | [-0.201, +0.053] | [-0.180, +0.039] | inconclusive |
| HAI 23.05 | GRU Jacobian, aggregate | name heuristic (number + letter)     | 0.642 / 0.657                 | -0.015 | [-0.174, +0.149] | [-0.147, +0.125] | inconclusive |
| HAI 23.05 | MLP Jacobian, aggregate | raw data |corr|                      | 0.730 / 0.701                 |  0.028 | [-0.046, +0.112] | [-0.034, +0.097] | inconclusive |
| HAI 23.05 | MLP Jacobian, aggregate | name heuristic (number + letter)     | 0.730 / 0.657                 |  0.073 | [-0.024, +0.229] | [-0.012, +0.200] | inconclusive |
| BATADAL   | GRU cosine, uploads     | raw data |corr|                      | 0.647 / 0.582                 |  0.065 | [-0.084, +0.224] | [-0.078, +0.199] | inconclusive |
| BATADAL   | GRU cosine, uploads     | name heuristic (tag-number distance) | 0.647 / 0.686                 | -0.038 | [-0.117, +0.034] | [-0.107, +0.023] | inconclusive |
| BATADAL   | MLP cosine, uploads     | raw data |corr|                      | 0.651 / 0.582                 |  0.068 | [-0.048, +0.184] | [-0.032, +0.170] | inconclusive |
| BATADAL   | MLP cosine, uploads     | name heuristic (tag-number distance) | 0.651 / 0.686                 | -0.035 | [-0.104, +0.055] | [-0.091, +0.040] | inconclusive |
| BATADAL   | GRU Jacobian, aggregate | raw data |corr|                      | 0.687 / 0.582                 |  0.105 | [+0.036, +0.213] | [+0.047, +0.188] | higher       |
| BATADAL   | GRU Jacobian, aggregate | name heuristic (tag-number distance) | 0.687 / 0.686                 |  0.002 | [-0.104, +0.188] | [-0.090, +0.141] | inconclusive |
| BATADAL   | MLP Jacobian, aggregate | raw data |corr|                      | 0.727 / 0.582                 |  0.145 | [+0.091, +0.225] | [+0.099, +0.205] | higher       |
| BATADAL   | MLP Jacobian, aggregate | name heuristic (tag-number distance) | 0.727 / 0.686                 |  0.042 | [-0.074, +0.202] | [-0.056, +0.175] | inconclusive |