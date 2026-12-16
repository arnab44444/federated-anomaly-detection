Diagnosis of the calibration failures (site = seed x client; failing = point-wise FPR > 0.2 on normal test rows at the site's validation threshold). Extrapolation = mean over sensors of the fraction of normal test rows outside the client's training/validation range. Median score/threshold > 1: the whole normal test period lies above the threshold (level shift). Spearman over the 14 HAI clients (client-mean FPR). Hypothesis stated before the analysis.

| config         | output layer   | residual   | HAI sites failing (seeds 0-2)   | HAI sites failing (seeds 3-7)   | median score/threshold at failing sites   |   Spearman rho (client extrapolation vs FPR) |     p |
|:---------------|:---------------|:-----------|:--------------------------------|:--------------------------------|:------------------------------------------|---------------------------------------------:|------:|
| gru_fedavg     | shared         | False      | 0/42                            | 0/70                            | –                                         |                                        0.319 | 0.267 |
| mlp_fedavg     | shared         | False      | 0/42                            | –                               | –                                         |                                       -0.398 | 0.159 |
| gdn_fedavg     | shared         | False      | 1/42                            | –                               | 0.92                                      |                                        0.578 | 0.030 |
| gru_fedpg_full | private        | False      | 14/42                           | 27/70                           | 1.34                                      |                                        0.358 | 0.208 |
| gru_local      | local          | False      | 20/42                           | 31/70                           | 1.29                                      |                                        0.099 | 0.737 |
| gdn_fedpg      | private        | False      | 28/42                           | –                               | 0.95                                      |                                        0.490 | 0.075 |
| stgnn_fedavg   | shared         | True       | 0/42                            | –                               | –                                         |                                        0.002 | 0.994 |
| stgnn_fedpg    | private        | True       | 0/42                            | 0/70                            | –                                         |                                       -0.068 | 0.817 |
| hybrid_fedavg  | shared         | True       | 0/42                            | –                               | –                                         |                                       -0.187 | 0.523 |
| hybrid_fedpg   | private        | True       | 0/42                            | 0/70                            | –                                         |                                       -0.226 | 0.436 |
| hybrid_local   | local          | True       | 0/42                            | –                               | –                                         |                                        0.033 | 0.911 |

Private GRU (gru_fedpg_full), per client, all seeds:

| dataset   |   client |   extrapolation |   mean_shift |   fails |   sites |   mean_fpr |   rank of extrapolation within dataset |
|:----------|---------:|----------------:|-------------:|--------:|--------:|-----------:|---------------------------------------:|
| HAI 21.03 |        0 |           0.025 |        0.356 |       0 |       8 |      0.102 |                                      5 |
| HAI 21.03 |        1 |           0.011 |        0.384 |       0 |       8 |      0.006 |                                      6 |
| HAI 21.03 |        2 |           0.060 |        0.297 |       0 |       8 |      0.001 |                                      1 |
| HAI 21.03 |        3 |           0.046 |        0.635 |       8 |       8 |      0.783 |                                      2 |
| HAI 21.03 |        4 |           0.026 |        0.225 |       8 |       8 |      0.845 |                                      3 |
| HAI 21.03 |        5 |           0.025 |        0.263 |       0 |       8 |      0.008 |                                      4 |
| HAI 23.05 |        0 |           0.059 |        0.373 |       1 |       8 |      0.141 |                                      6 |
| HAI 23.05 |        1 |           0.032 |        0.435 |       0 |       8 |      0.117 |                                      8 |
| HAI 23.05 |        2 |           0.062 |        0.232 |       7 |       8 |      0.734 |                                      4 |
| HAI 23.05 |        3 |           0.062 |        0.363 |       8 |       8 |      0.265 |                                      3 |
| HAI 23.05 |        4 |           0.109 |        0.350 |       0 |       8 |      0.117 |                                      2 |
| HAI 23.05 |        5 |           0.123 |        0.339 |       8 |       8 |      0.748 |                                      1 |
| HAI 23.05 |        6 |           0.053 |        0.419 |       1 |       8 |      0.161 |                                      7 |
| HAI 23.05 |        7 |           0.060 |        0.425 |       0 |       8 |      0.117 |                                      5 |