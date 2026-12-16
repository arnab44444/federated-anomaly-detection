Confirmatory replication on new seeds 3-7 (pre-specified in experiments/run_confirmatory.py): 15 two-sided tests on AUC-PR, Holm-corrected. Same architecture: paired t-test; different architectures: Welch t-test.

| Dataset   | Test                                          | Type   | seeds   | AUC-PR a / b   |      Δ | 95% CI           |       p |   p (Holm, 15 tests) | significant (Holm)   |
|:----------|:----------------------------------------------|:-------|:--------|:---------------|-------:|:-----------------|--------:|---------------------:|:---------------------|
| HAI 21.03 | C1 GRU: cost of privacy (FedAvg − FedPG)      | paired | 5/5     | 0.554 / 0.396  |  0.158 | [+0.141, +0.175] | 1.4e-05 |              9.9e-05 | yes                  |
| HAI 21.03 | C2 GRU: gain from federation (FedAvg − local) | paired | 5/5     | 0.554 / 0.348  |  0.206 | [+0.192, +0.220] | 2.1e-06 |              2.5e-05 | yes                  |
| HAI 21.03 | C3 Private ST-GNN FedPG − private GRU FedPG   | welch  | 5/5     | 0.407 / 0.396  |  0.011 | [-0.008, +0.029] | 0.22    |              0.67    | no                   |
| HAI 21.03 | C4 Private Hybrid FedPG − private GRU FedPG   | welch  | 5/5     | 0.447 / 0.396  |  0.051 | [+0.036, +0.066] | 0.00022 |              0.0013  | yes                  |
| HAI 21.03 | C5 Shared GRU − private ST-GNN FedPG          | welch  | 5/5     | 0.554 / 0.407  |  0.147 | [+0.129, +0.165] | 7.9e-08 |              1e-06   | yes                  |
| HAI 23.05 | C1 GRU: cost of privacy (FedAvg − FedPG)      | paired | 5/5     | 0.326 / 0.215  |  0.111 | [+0.101, +0.121] | 5.8e-06 |              5.8e-05 | yes                  |
| HAI 23.05 | C2 GRU: gain from federation (FedAvg − local) | paired | 5/5     | 0.326 / 0.215  |  0.111 | [+0.100, +0.122] | 9.3e-06 |              8.4e-05 | yes                  |
| HAI 23.05 | C3 Private ST-GNN FedPG − private GRU FedPG   | welch  | 5/5     | 0.222 / 0.215  |  0.007 | [-0.010, +0.024] | 0.32    |              0.67    | no                   |
| HAI 23.05 | C4 Private Hybrid FedPG − private GRU FedPG   | welch  | 5/5     | 0.232 / 0.215  |  0.017 | [+0.008, +0.026] | 0.005   |              0.02    | yes                  |
| HAI 23.05 | C5 Shared GRU − private ST-GNN FedPG          | welch  | 5/5     | 0.326 / 0.222  |  0.104 | [+0.087, +0.121] | 4.6e-06 |              5e-05   | yes                  |
| BATADAL   | C1 GRU: cost of privacy (FedAvg − FedPG)      | paired | 5/5     | 0.706 / 0.702  |  0.004 | [-0.018, +0.025] | 0.66    |              0.67    | no                   |
| BATADAL   | C2 GRU: gain from federation (FedAvg − local) | paired | 5/5     | 0.706 / 0.649  |  0.057 | [+0.041, +0.072] | 0.00053 |              0.0026  | yes                  |
| BATADAL   | C3 Private ST-GNN FedPG − private GRU FedPG   | welch  | 5/5     | 0.480 / 0.702  | -0.222 | [-0.236, -0.209] | 2.9e-10 |              4e-09   | yes                  |
| BATADAL   | C4 Private Hybrid FedPG − private GRU FedPG   | welch  | 5/5     | 0.644 / 0.702  | -0.058 | [-0.072, -0.044] | 1.2e-05 |              9.5e-05 | yes                  |
| BATADAL   | C5 Shared GRU − private ST-GNN FedPG          | welch  | 5/5     | 0.706 / 0.480  |  0.226 | [+0.213, +0.239] | 2e-10   |              3e-09   | yes                  |

Calibration on the new seeds:

| Dataset   | Configuration   | sites FPR > 0.2   | failing clients (seeds failing)                                                          |
|:----------|:----------------|:------------------|:-----------------------------------------------------------------------------------------|
| HAI 21.03 | gru_fedavg      | 0/30              | –                                                                                        |
| HAI 21.03 | gru_fedpg_full  | 10/30             | train2_part2 (5), train3_part1 (5)                                                       |
| HAI 21.03 | gru_local       | 14/30             | train2_part2 (4), train3_part1 (5), train3_part2 (5)                                     |
| HAI 21.03 | hybrid_fedpg    | 0/30              | –                                                                                        |
| HAI 21.03 | stgnn_fedpg     | 0/30              | –                                                                                        |
| HAI 23.05 | gru_fedavg      | 0/40              | –                                                                                        |
| HAI 23.05 | gru_fedpg_full  | 17/40             | train1_part1 (1), train2_part1 (5), train2_part2 (5), train3_part2 (5), train4_part1 (1) |
| HAI 23.05 | gru_local       | 17/40             | train2_part1 (5), train2_part2 (5), train3_part1 (2), train3_part2 (5)                   |
| HAI 23.05 | hybrid_fedpg    | 0/40              | –                                                                                        |
| HAI 23.05 | stgnn_fedpg     | 0/40              | –                                                                                        |
| BATADAL   | gru_fedavg      | 0/20              | –                                                                                        |
| BATADAL   | gru_fedpg_full  | 0/20              | –                                                                                        |
| BATADAL   | gru_local       | 0/20              | –                                                                                        |
| BATADAL   | hybrid_fedpg    | 0/20              | –                                                                                        |
| BATADAL   | stgnn_fedpg     | 0/20              | –                                                                                        |