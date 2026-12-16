Every comparison behind a claim on all three datasets (default configurations; paired t-test over 3 seeds, * p < 0.05). HAI 21.03 hybrid rows: validation-tuned runs (same configuration as on the other datasets).

| Comparison (default configs, AUC-PR)                 | HAI 21.03                               | HAI 23.05                               | BATADAL                                 |
|:-----------------------------------------------------|:----------------------------------------|:----------------------------------------|:----------------------------------------|
| GRU: gain from federation (FedAvg − local)           | 0.547 vs 0.345 (Δ +0.202, p=0.00193) *  | 0.318 vs 0.207 (Δ +0.111, p=0.00353) *  | 0.704 vs 0.654 (Δ +0.050, p=0.00228) *  |
| GRU: cost of a private output layer                  | 0.547 vs 0.331 (Δ +0.216, p=0.00308) *  | 0.318 vs 0.210 (Δ +0.108, p=0.000432) * | 0.704 vs 0.704 (Δ -0.000, p=0.894)      |
| GRU: cost of private input + output weights          | 0.547 vs 0.375 (Δ +0.172, p=0.00494) *  | 0.318 vs 0.211 (Δ +0.107, p=0.0026) *   | 0.704 vs 0.698 (Δ +0.006, p=0.0521)     |
| GRU FedPG (private head) vs GRU local                | 0.331 vs 0.345 (Δ -0.013, p=0.0518)     | 0.210 vs 0.207 (Δ +0.003, p=0.545)      | 0.704 vs 0.654 (Δ +0.051, p=0.00235) *  |
| GRU FedPG (private in+out) vs GRU local              | 0.375 vs 0.345 (Δ +0.031, p=0.0296) *   | 0.211 vs 0.207 (Δ +0.004, p=0.235)      | 0.698 vs 0.654 (Δ +0.044, p=0.00143) *  |
| ST-GNN: cost of a private graph                      | 0.421 vs 0.407 (Δ +0.014, p=0.0189) *   | 0.214 vs 0.222 (Δ -0.008, p=0.0743)     | 0.487 vs 0.500 (Δ -0.012, p=0.00223) *  |
| ST-GNN FedPG vs ST-GNN local                         | 0.407 vs 0.414 (Δ -0.007, p=0.54)       | 0.222 vs 0.240 (Δ -0.018, p=0.0701)     | 0.500 vs 0.474 (Δ +0.025, p=0.0419) *   |
| GDN: cost of a private graph                         | 0.427 vs 0.255 (Δ +0.173, p=0.00754) *  | 0.239 vs 0.173 (Δ +0.066, p=0.0831)     | 0.521 vs 0.524 (Δ -0.003, p=0.487)      |
| Hybrid: cost of a private graph                      | 0.470 vs 0.439 (Δ +0.031, p=0.0365) *   | 0.227 vs 0.228 (Δ -0.001, p=0.843)      | 0.661 vs 0.649 (Δ +0.012, p=0.0476) *   |
| Hybrid FedPG vs Hybrid local                         | 0.439 vs 0.448 (Δ -0.009, p=0.426)      | 0.228 vs 0.255 (Δ -0.027, p=0.0268) *   | 0.649 vs 0.560 (Δ +0.088, p=0.00503) *  |
| GRU-PG: cost of private sensor maps                  | 0.304 vs 0.273 (Δ +0.031, p=0.00369) *  | 0.226 vs 0.224 (Δ +0.003, p=0.0898)     | 0.624 vs 0.597 (Δ +0.027, p=0.0292) *   |
| Topology private: ST-GNN FedPG vs GRU local          | 0.407 vs 0.345 (Δ +0.062, p=0.00969) *  | 0.222 vs 0.207 (Δ +0.015, p=0.173)      | 0.500 vs 0.654 (Δ -0.154, p=0.000533) * |
| Topology private: ST-GNN FedPG vs GRU FedPG (in+out) | 0.407 vs 0.375 (Δ +0.031, p=0.0902)     | 0.222 vs 0.211 (Δ +0.011, p=0.228)      | 0.500 vs 0.698 (Δ -0.198, p=0.000491) * |
| Topology private: Hybrid FedPG vs GRU FedPG (in+out) | 0.439 vs 0.375 (Δ +0.064, p=0.0142) *   | 0.228 vs 0.211 (Δ +0.017, p=0.163)      | 0.649 vs 0.698 (Δ -0.049, p=0.0544)     |
| Topology private: Hybrid FedPG vs GRU local          | 0.439 vs 0.345 (Δ +0.095, p=0.00573) *  | 0.228 vs 0.207 (Δ +0.021, p=0.17)       | 0.649 vs 0.654 (Δ -0.005, p=0.737)      |
| Local only: ST-GNN vs GRU                            | 0.414 vs 0.345 (Δ +0.069, p=0.035) *    | 0.240 vs 0.207 (Δ +0.033, p=0.0145) *   | 0.474 vs 0.654 (Δ -0.179, p=0.00153) *  |
| Local only: Hybrid vs GRU                            | 0.448 vs 0.345 (Δ +0.104, p=0.00175) *  | 0.255 vs 0.207 (Δ +0.048, p=0.014) *    | 0.560 vs 0.654 (Δ -0.093, p=0.00622) *  |
| Best detector vs private ST-GNN                      | 0.547 vs 0.407 (Δ +0.140, p=0.000459) * | 0.318 vs 0.222 (Δ +0.096, p=0.0139) *   | 0.704 vs 0.500 (Δ +0.204, p=0.00078) *  |
| Best detector vs private Hybrid                      | 0.547 vs 0.439 (Δ +0.108, p=0.0215) *   | 0.318 vs 0.228 (Δ +0.090, p=0.0132) *   | 0.704 vs 0.649 (Δ +0.055, p=0.0531)     |