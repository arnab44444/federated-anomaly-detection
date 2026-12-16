Validation-tuned comparisons on all three datasets (selection on HAI 21.03 only; BATADAL keeps its a-priori window/epochs). Paired t-test over 3 seeds, * p < 0.05.

| Metric         | Comparison (validation-tuned)                        | HAI 21.03                              | HAI 23.05                               | BATADAL                                  |
|:---------------|:-----------------------------------------------------|:---------------------------------------|:----------------------------------------|:-----------------------------------------|
| AUC-PR         | GRU: cost of private input + output weights          | 0.547 vs 0.407 (Δ +0.140, p=0.00648) * | 0.318 vs 0.222 (Δ +0.096, p=0.00202) *  | 0.704 vs 0.700 (Δ +0.004, p=0.598)       |
| AUC-PR         | GRU: gain from federation                            | 0.547 vs 0.348 (Δ +0.199, p=0.00471) * | 0.318 vs 0.215 (Δ +0.103, p=0.000535) * | 0.704 vs 0.649 (Δ +0.055, p=0.0199) *    |
| AUC-PR         | ST-GNN: cost of a private graph                      | 0.422 vs 0.404 (Δ +0.018, p=0.0836)    | 0.207 vs 0.205 (Δ +0.002, p=0.71)       | 0.514 vs 0.497 (Δ +0.016, p=0.188)       |
| AUC-PR         | Topology private: ST-GNN FedPG vs GRU FedPG (in+out) | 0.404 vs 0.407 (Δ -0.003, p=0.766)     | 0.205 vs 0.222 (Δ -0.017, p=0.144)      | 0.497 vs 0.700 (Δ -0.203, p=0.00659) *   |
| AUC-PR         | Topology private: Hybrid FedPG vs GRU FedPG (in+out) | 0.439 vs 0.407 (Δ +0.032, p=0.162)     | 0.228 vs 0.222 (Δ +0.006, p=0.671)      | 0.649 vs 0.700 (Δ -0.051, p=0.0205) *    |
| AUC-PR         | Topology private: Hybrid local vs GRU FedPG (in+out) | 0.448 vs 0.407 (Δ +0.041, p=0.0223) *  | 0.255 vs 0.222 (Δ +0.033, p=0.0588)     | 0.560 vs 0.700 (Δ -0.140, p=7.12e-05) *  |
| AUC-PR         | Best shared detector vs private ST-GNN               | 0.547 vs 0.404 (Δ +0.143, p=0.0089) *  | 0.318 vs 0.205 (Δ +0.113, p=0.00311) *  | 0.704 vs 0.497 (Δ +0.207, p=0.00819) *   |
| event recall   | GRU: cost of private input + output weights          | 0.832 vs 0.850 (Δ -0.018, p=0.00388) * | 0.428 vs 0.597 (Δ -0.169, p=0.00351) *  | 0.762 vs 0.798 (Δ -0.036, p=0.0742)      |
| event recall   | GRU: gain from federation                            | 0.832 vs 0.913 (Δ -0.081, p=0.00131) * | 0.428 vs 0.615 (Δ -0.187, p=0.0189) *   | 0.762 vs 0.798 (Δ -0.036, p=0.0742)      |
| event recall   | ST-GNN: cost of a private graph                      | 0.660 vs 0.618 (Δ +0.042, p=0.0129) *  | 0.345 vs 0.349 (Δ -0.003, p=0.383)      | 0.696 vs 0.667 (Δ +0.030, p=0.37)        |
| event recall   | Topology private: ST-GNN FedPG vs GRU FedPG (in+out) | 0.618 vs 0.850 (Δ -0.232, p=0.00235) * | 0.349 vs 0.597 (Δ -0.248, p=0.000385) * | 0.667 vs 0.798 (Δ -0.131, p=0.115)       |
| event recall   | Topology private: Hybrid FedPG vs GRU FedPG (in+out) | 0.679 vs 0.850 (Δ -0.171, p=0.00407) * | 0.390 vs 0.597 (Δ -0.207, p=0.000315) * | 0.833 vs 0.798 (Δ +0.036, p=0.184)       |
| event recall   | Topology private: Hybrid local vs GRU FedPG (in+out) | 0.651 vs 0.850 (Δ -0.199, p=0.0032) *  | 0.400 vs 0.597 (Δ -0.197, p=0.00242) *  | 0.792 vs 0.798 (Δ -0.006, p=0.808)       |
| event recall   | Best shared detector vs private ST-GNN               | 0.832 vs 0.618 (Δ +0.214, p=0.00331) * | 0.428 vs 0.349 (Δ +0.079, p=0.0326) *   | 0.762 vs 0.667 (Δ +0.095, p=0.135)       |
| false alarms/h | GRU: cost of private input + output weights          | 1.564 vs 1.168 (Δ +0.396, p=0.659)     | 1.974 vs 2.455 (Δ -0.481, p=0.58)       | 16.131 vs 28.201 (Δ -12.070, p=0.235)    |
| false alarms/h | GRU: gain from federation                            | 1.564 vs 6.073 (Δ -4.510, p=0.187)     | 1.974 vs 1.809 (Δ +0.165, p=0.871)      | 16.131 vs 34.236 (Δ -18.105, p=0.0104) * |
| false alarms/h | ST-GNN: cost of a private graph                      | 0.561 vs 0.539 (Δ +0.022, p=0.846)     | 0.592 vs 0.589 (Δ +0.003, p=0.852)      | 28.088 vs 35.251 (Δ -7.163, p=0.438)     |
| false alarms/h | Topology private: ST-GNN FedPG vs GRU FedPG (in+out) | 0.539 vs 1.168 (Δ -0.629, p=0.132)     | 0.589 vs 2.455 (Δ -1.867, p=0.0255) *   | 35.251 vs 28.201 (Δ +7.050, p=0.713)     |
| false alarms/h | Topology private: Hybrid FedPG vs GRU FedPG (in+out) | 1.761 vs 1.168 (Δ +0.593, p=0.426)     | 0.570 vs 2.455 (Δ -1.885, p=0.0226) *   | 32.375 vs 28.201 (Δ +4.174, p=0.765)     |
| false alarms/h | Topology private: Hybrid local vs GRU FedPG (in+out) | 1.749 vs 1.168 (Δ +0.581, p=0.362)     | 0.579 vs 2.455 (Δ -1.876, p=0.0189) *   | 35.025 vs 28.201 (Δ +6.825, p=0.508)     |
| false alarms/h | Best shared detector vs private ST-GNN               | 1.564 vs 0.539 (Δ +1.025, p=0.187)     | 1.974 vs 0.589 (Δ +1.386, p=0.088)      | 16.131 vs 35.251 (Δ -19.120, p=0.219)    |