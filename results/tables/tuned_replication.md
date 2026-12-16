Comparisons between validation-tuned models on both datasets. Paired t-test over 3 seeds (* p < 0.05).

| Comparison (tuned, AUC-PR)                           | HAI 21.03                              | HAI 23.05                               | Replicates?       |
|:-----------------------------------------------------|:---------------------------------------|:----------------------------------------|:------------------|
| GRU: cost of private input + output weights          | 0.547 vs 0.407 (Δ +0.140, p=0.00648) * | 0.318 vs 0.222 (Δ +0.096, p=0.00202) *  | yes (both p<0.05) |
| GRU: gain from federation                            | 0.547 vs 0.348 (Δ +0.199, p=0.00471) * | 0.318 vs 0.215 (Δ +0.103, p=0.000535) * | yes (both p<0.05) |
| GRU FedPG (private in+out) vs GRU local              | 0.407 vs 0.348 (Δ +0.059, p=0.0318) *  | 0.222 vs 0.215 (Δ +0.007, p=0.0844)     | same sign         |
| ST-GNN: cost of a private graph                      | 0.422 vs 0.404 (Δ +0.018, p=0.0836)    | 0.207 vs 0.205 (Δ +0.002, p=0.71)       | same sign         |
| Hybrid: cost of a private graph                      | 0.470 vs 0.439 (Δ +0.031, p=0.0365) *  | 0.227 vs 0.228 (Δ -0.001, p=0.843)      | NO (sign flips)   |
| Topology private: ST-GNN FedPG vs GRU FedPG (in+out) | 0.404 vs 0.407 (Δ -0.003, p=0.766)     | 0.205 vs 0.222 (Δ -0.017, p=0.144)      | same sign         |
| Topology private: Hybrid FedPG vs GRU FedPG (in+out) | 0.439 vs 0.407 (Δ +0.032, p=0.162)     | 0.228 vs 0.222 (Δ +0.006, p=0.671)      | same sign         |
| Topology private: Hybrid local vs GRU FedPG (in+out) | 0.448 vs 0.407 (Δ +0.041, p=0.0223) *  | 0.255 vs 0.222 (Δ +0.033, p=0.0588)     | same sign         |
| Topology private: ST-GNN FedPG vs GRU local          | 0.404 vs 0.348 (Δ +0.056, p=0.00296) * | 0.205 vs 0.215 (Δ -0.010, p=0.229)      | NO (sign flips)   |
| Topology private: Hybrid FedPG vs GRU local          | 0.439 vs 0.348 (Δ +0.091, p=0.0022) *  | 0.228 vs 0.215 (Δ +0.013, p=0.329)      | same sign         |
| Local only: Hybrid vs GRU                            | 0.448 vs 0.348 (Δ +0.100, p=0.0025) *  | 0.255 vs 0.215 (Δ +0.040, p=0.0333) *   | yes (both p<0.05) |
| Best shared detector vs private ST-GNN               | 0.547 vs 0.404 (Δ +0.143, p=0.0089) *  | 0.318 vs 0.205 (Δ +0.113, p=0.00311) *  | yes (both p<0.05) |
| Best shared detector vs private Hybrid               | 0.547 vs 0.439 (Δ +0.108, p=0.0215) *  | 0.318 vs 0.228 (Δ +0.090, p=0.0132) *   | yes (both p<0.05) |